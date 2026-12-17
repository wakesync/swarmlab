"""Exclusive owner of a dedicated, pre-provisioned Linux thin pool.

Initialize once against an empty pool. Keep the journal on durable private storage.
Startup is a fencing boundary: the previous launcher must no longer start guests.
"""

import fcntl
import json
import os
import re
import stat
import subprocess
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import RLock
from typing import Any

from swarmlab.core.thin_storage import RETIRING, Device, State, advance

type Runner = Callable[[list[str]], str]


def run(argv: list[str]) -> str:
    return subprocess.run(argv, check=True, capture_output=True, text=True, timeout=120).stdout


@dataclass(frozen=True)
class ThinPoolConfig:
    pool: str
    journal: Path
    data_watermark_pct: int = 85
    meta_watermark_pct: int = 75

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", self.pool):
            raise ValueError("bad pool name")
        if not all(0 < n <= 100 for n in (self.data_watermark_pct, self.meta_watermark_pct)):
            raise ValueError("bad threshold")


def pressure(status: str, c: ThinPoolConfig) -> bool:
    fields = status.split()
    if (
        len(status.strip().splitlines()) != 1
        or len(fields) < 10
        or fields[0] != "0"
        or int(fields[1]) <= 0
        or fields[2] != "thin-pool"
        or not fields[3].isdigit()
        or fields[7] != "rw"
        or fields[8] not in ("discard_passdown", "no_discard_passdown")
        or fields[9] not in ("queue_if_no_space", "error_if_no_space")
        or fields[10:11] not in ([], ["-"])
        or len(fields) > 12
        or (len(fields) == 12 and not fields[11].isdigit())
        or not re.fullmatch(r"-|[0-9]+", fields[6])
    ):
        raise ValueError("unsafe thin status")
    high = False
    for ratio, limit in zip(fields[4:6], (c.meta_watermark_pct, c.data_watermark_pct), strict=True):
        if not re.fullmatch("[0-9]+/[0-9]+", ratio):
            raise ValueError("bad usage")
        used, total = map(int, ratio.split("/"))
        if not 0 <= used <= total or not total:
            raise ValueError("invalid usage")
        high |= used * 100 >= total * limit
    return high


def expose(device: Path, target: Path, uid: int, gid: int) -> None:
    info = device.stat()
    if not stat.S_ISBLK(info.st_mode):
        raise ValueError("not a block device")
    os.mknod(target, stat.S_IFBLK | 0o600, info.st_rdev)
    os.chown(target, uid, gid, follow_symlinks=False)


class DmThinPool:
    def __init__(
        self, config: ThinPoolConfig, runner: Runner = run, *, initialize: bool = False
    ) -> None:
        self.config = config
        self.run = runner
        self.lock = RLock()
        self.path = config.journal.absolute()
        self.pool = config.pool
        self.guard = self.path.with_suffix(self.path.suffix + ".lock").open("a")
        self.failed = False
        self.confirmed: set[int] = set()
        self.sizes: dict[int, int] = {}
        self.nodes: dict[int, str] = {}
        self.state = State()
        try:
            fcntl.flock(self.guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.identity = self.dm("info", "-c", "--noheadings", "-o", "uuid", self.pool).strip()
            if not re.fullmatch("[A-Za-z0-9_.-]{1,90}", self.identity):
                raise ValueError("dedicated pool UUID required")
            self.high()
            if initialize:
                if self.path.exists():
                    raise FileExistsError(self.path)
                self.save(State())
            else:
                raw: dict[str, Any] = json.loads(self.path.read_text())
                if raw["identity"] != self.identity or raw["pool"] != self.pool:
                    raise ValueError("pool changed")
                self.state = State(raw["next_id"], tuple(Device(**d) for d in raw["devices"]))
                self.confirmed = set(raw["confirmed"])
                self.sizes = {int(k): v for k, v in raw["sizes"].items()}
                self.nodes = {int(k): v for k, v in raw["nodes"].items()}
            self.inventory()
            for i in self.state.recovery():
                self._release(i)
        except BaseException:
            self.guard.close()
            raise

    def close(self) -> None:
        with self.lock:
            self.guard.close()

    def dm(self, *args: str) -> str:
        if self.failed or self.guard.closed:
            raise RuntimeError("pool offline")
        return self.run(["dmsetup", *args])

    def high(self) -> bool:
        return pressure(self.dm("status", self.pool), self.config)

    def name(self, i: int) -> str:
        return f"swl-{self.pool}-{i}"

    def inventory(self) -> set[str]:
        names = {line.split()[0] for line in self.dm("ls").splitlines() if line.strip()}
        known = {self.name(d.id) for d in self.state.devices if d.phase != "ready"}
        if self.pool not in names or any(
            n.startswith(f"swl-{self.pool}-") and n not in known for n in names
        ):
            raise RuntimeError("unaccounted mapper")
        return names

    def save(self, s: State) -> None:
        tmp = self.path.with_suffix(self.path.suffix + ".new")
        try:
            with tmp.open("w") as f:
                json.dump(
                    dict(
                        **asdict(s),
                        identity=self.identity,
                        confirmed=sorted(self.confirmed),
                        pool=self.pool,
                        sizes=self.sizes,
                        nodes=self.nodes,
                    ),
                    f,
                )
                f.flush()
                os.fsync(f.fileno())
            tmp.replace(self.path)
            fd = os.open(self.path.parent, os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
            self.state = s
        except BaseException:
            self.failed = True
            raise

    def message(self, text: str) -> None:
        self.dm("message", self.pool, "0", text)

    def activate(self, i: int) -> Path:
        self.confirmed.add(i)
        self.save(advance(self.state, "map", i))
        self.dm(
            "create",
            self.name(i),
            "--uuid",
            f"swl-{self.identity}-{i}",
            "--table",
            f"0 {self.sizes[i]} thin /dev/mapper/{self.pool} {i}",
        )
        return Path("/dev/mapper") / self.name(i)

    def remove(self, i: int) -> None:
        name = self.name(i)
        if name in self.inventory():
            if (
                self.dm("info", "-c", "--noheadings", "-o", "uuid", name).strip()
                != f"swl-{self.identity}-{i}"
            ):
                raise RuntimeError("foreign mapping")
            self.dm("remove", name)
        if self.state.get(i).mapped:
            self.save(advance(self.state, "unmap", i))

    def import_base(self, image: Path) -> int:
        """Import an operator-owned, immutable ext4 file."""
        with self.lock:
            info = image.stat()
            if not stat.S_ISREG(info.st_mode) or not info.st_size or info.st_size % 512:
                raise ValueError("invalid image")
            i = self.state.next_id
            intent = advance(self.state, "base", high=self.high())
            self.sizes[i] = info.st_size // 512
            self.save(intent)
            try:
                self.message(f"create_thin {i}")
                path = self.activate(i)
                self.run(["dd", f"if={image}", f"of={path}", "bs=4M", "conv=fsync", "status=none"])
                self.remove(i)
                self.save(advance(self.state, "finish", i))
                return i
            except Exception:
                if not self.failed:
                    self._release(i)
                raise

    def snapshot(self, base: int, owner: str, target: Path, uid: int, gid: int) -> int:
        with self.lock:
            if (
                uid <= 0
                or gid <= 0
                or not target.is_absolute()
                or target.name != "work.ext4"
                or os.path.lexists(target)
                or str(target) in self.nodes.values()
            ):
                raise ValueError("unsafe jail target")
            i = self.state.next_id
            intent = advance(self.state, "snap", base, owner, self.high())
            self.sizes[i] = self.sizes[base]
            self.nodes[i] = str(target)
            self.save(intent)
            try:
                self.message(f"create_snap {i} {base}")
                device = self.activate(i)
                expose(device, target, uid, gid)
                self.save(advance(self.state, "finish", i))
                return i
            except Exception:
                if not self.failed:
                    self._release(i)
                raise

    def release(self, i: int) -> bool:
        with self.lock:
            return self._release(i)

    def _release(self, i: int) -> bool:
        if self.guard.closed or self.failed:
            raise RuntimeError("pool offline")
        if self.state.get(i).phase not in RETIRING:
            self.save(advance(self.state, "teardown", i))
        # Lost create acknowledgement could also mean an existing foreign ID.
        # Pin the intent and parent until offline operator reconciliation.
        if i not in self.confirmed:
            return False
        try:
            if i in self.nodes:
                node = Path(self.nodes[i])
                if os.path.lexists(node):
                    if not stat.S_ISBLK(node.lstat().st_mode):
                        raise RuntimeError("unexpected jail entry")
                    node.unlink()
            self.remove(i)
            after = advance(self.state, "delete", i)
            self.message(f"delete {i}")
        except (OSError, subprocess.SubprocessError):
            d = self.state.get(i)
            if not self.failed and d.phase == "tearing_down" and d.mapped:
                self.save(advance(self.state, "busy", i))
            return False
        self.nodes.pop(i, None)
        self.sizes.pop(i)
        self.confirmed.remove(i)
        self.save(after)
        return True

    def sweep(self) -> tuple[int, ...]:
        with self.lock:
            return tuple(
                d.id for d in self.state.devices if d.phase in RETIRING and self._release(d.id)
            )
