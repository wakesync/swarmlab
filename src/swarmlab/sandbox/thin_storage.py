"""Exclusive owner of a dedicated, pre-provisioned Linux thin pool.

Initialize once against an empty pool. Keep the journal on durable private storage.
Startup is a fencing boundary: the previous launcher must no longer start guests.
Keep jails on tmpfs: host reboot drops mapper identities. Persistent orphan nodes
cannot be verified after reboot and pin their snapshots until an operator removes
them offline. Never reuse stale nodes, even if a minor number matches.
"""

import fcntl
import json
import logging
import os
import re
import stat
import subprocess
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import RLock, Thread, get_ident
from typing import Any

from swarmlab.core.thin_storage import RETIRING, Device, State, ThinUnavailable, advance

type Runner = Callable[[list[str]], str]


_deadline = ContextVar[float | None]("thin_deadline", default=None)


@contextmanager
def maintenance_budget(seconds: float = 10) -> Generator[None]:
    prev = _deadline.get()
    end = time.monotonic() + seconds
    token = _deadline.set(end if prev is None else min(prev, end))
    try:
        yield
    finally:
        _deadline.reset(token)


def _remaining() -> float:
    deadline = _deadline.get()
    if deadline is None:
        return 120
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("thin maintenance deadline")
    return min(left, 120)


def run(argv: list[str]) -> str:
    return subprocess.run(
        argv, check=True, capture_output=True, text=True, timeout=_remaining()
    ).stdout


@dataclass(frozen=True)
class ThinPoolConfig:
    pool: str
    journal: Path
    data_watermark_pct: int = 85
    meta_watermark_pct: int = 75
    import_timeout_s: int = 900

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", self.pool):
            raise ValueError("bad pool name")
        if not all(0 < n <= 100 for n in (self.data_watermark_pct, self.meta_watermark_pct)):
            raise ValueError("bad threshold")


def pressure(status: str, c: ThinPoolConfig) -> bool:
    fields = status.split()
    if (
        not status.isascii()
        or not re.fullmatch("[0-9]+", fields[1] if len(fields) > 1 else "")
        or len(status.strip().splitlines()) != 1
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


def valid_node(value: str) -> bool:
    path = Path(value)
    return (
        path.is_absolute()
        and str(path) == value
        and not value.startswith("//")
        and ".." not in path.parts
        and chr(0) not in value
        and path.name == "work.ext4"
    )


def block_id(path: Path) -> int:
    info = path.stat()
    if not stat.S_ISBLK(info.st_mode):
        raise ValueError("not a block device")
    return info.st_rdev


class _TrackedRLock:
    """Publish one immutable lease per outer acquisition, including recursive users."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._owner: int | None = None
        self._depth = 0
        self._epoch = 0
        self._lease: tuple[int | None, int] = (None, 0)

    @property
    def lease(self) -> tuple[int | None, int]:
        return self._lease

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        if not self._lock.acquire(blocking, timeout):
            return False
        if not self._depth:
            self._epoch += 1
            self._owner = get_ident()
            self._lease = (self._owner, self._epoch)
        self._depth += 1
        return True

    def release(self) -> None:
        if self._owner != get_ident():
            self._lock.release()  # Raise without changing the actual owner's lease.
            return
        if self._depth == 1:
            self._epoch += 1
            self._lease = (None, self._epoch)
            self._owner = None
        self._depth -= 1
        self._lock.release()

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(self, *args: object) -> None:
        self.release()


class DmThinPool:
    def __init__(
        self, config: ThinPoolConfig, runner: Runner = run, *, initialize: bool = False
    ) -> None:
        self.config = config
        self.run = runner
        self.lock = _TrackedRLock()
        self._maintenance_ident: int | None = None
        self._last_attempt = 0
        self._pending_lock = RLock()
        self._pending: set[int] = set()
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
            if not initialize:
                self.restore()
            identity = self.dm("info", "-c", "--noheadings", "-o", "uuid", self.pool).strip()
            if not re.fullmatch("[A-Za-z0-9_.-]{1,90}", identity):
                raise ValueError("dedicated pool UUID required")
            if not initialize and identity != self.identity:
                raise ValueError("pool changed")
            self.identity = identity
            self.high()
            if initialize:
                if self.path.exists():
                    raise FileExistsError(self.path)
                self.save(State())
            self.inventory()
            for i in self.state.recovery():
                self._release(i)
        except BaseException:
            self.guard.close()
            raise

    def restore(self) -> None:
        fd = os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as f:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError("regular journal required")
            self.identity, self.state, self.confirmed, self.sizes, self.nodes = self.decode(
                f.read()
            )

    def decode(self, payload: bytes) -> tuple[str, State, set[int], dict[int, int], dict[int, str]]:
        def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            if len(dict(pairs)) != len(pairs):
                raise ValueError("duplicate key")
            return dict(pairs)

        def is_record(value: Any) -> bool:
            return type(value) is dict

        raw: dict[str, Any] = json.loads(payload, object_pairs_hook=unique)
        schema = dict(
            identity=str,
            pool=str,
            next_id=int,
            devices=list,
            confirmed=list,
            sizes=dict,
            nodes=dict,
        )
        if (
            not is_record(raw)
            or {k: type(v) for k, v in raw.items()} != schema
            or raw["pool"] != self.pool
            or not re.fullmatch("[A-Za-z0-9_.-]{1,90}", raw["identity"])
        ):
            raise ValueError("invalid journal")
        identity = raw["identity"]
        shape = dict(id=int, parent=int, owner=str, phase=str, mapped=bool, mounted=bool, refs=int)
        if any(
            not is_record(row) or {k: type(v) for k, v in row.items()} != shape
            for row in raw["devices"]
        ):
            raise ValueError("invalid device")
        state = State(raw["next_id"], tuple(Device(**row) for row in raw["devices"]))
        devices = state.devices
        ids = {d.id for d in devices}
        children = [d for d in devices if d.parent]
        if (
            len(ids) != len(devices)
            or not 1 <= state.next_id <= 2**24
            or any(not 0 < i < state.next_id for i in ids)
            or any(type(i) is not int or i not in ids for i in raw["confirmed"])
            or len(set(raw["confirmed"])) != len(raw["confirmed"])
            or set(raw["sizes"]) != {str(i) for i in ids}
            or any(type(n) is not int or n <= 0 for n in raw["sizes"].values())
            or set(raw["nodes"]) != {str(d.id) for d in children}
            or any(type(v) is not str or not valid_node(v) for v in raw["nodes"].values())
            or len(set(raw["nodes"].values())) != len(children)
            or len({d.owner for d in children}) != len(children)
        ):
            raise ValueError("invalid metadata")
        confirmed = set(raw["confirmed"])
        sizes = {int(k): v for k, v in raw["sizes"].items()}
        nodes = {int(k): v for k, v in raw["nodes"].items()}
        for d in devices:
            known = d.id in confirmed
            if d.mounted or (d.mapped and not known):
                raise ValueError("invalid mapping")
            if d.parent:
                if (
                    not d.owner.strip()
                    or d.refs
                    or d.parent not in ids
                    or d.parent >= d.id
                    or state.get(d.parent).phase != "ready"
                    or sizes[d.parent] != sizes[d.id]
                    or d.phase not in ("creating", "active", "tearing_down", "quarantined")
                    or (d.phase == "creating" and known != d.mapped)
                    or (d.phase == "active" and not d.mapped)
                    or (d.phase == "quarantined" and not known)
                ):
                    raise ValueError("invalid child")
            elif (
                d.owner
                or d.phase not in ("creating", "ready", "deleting")
                or d.refs != sum(c.parent == d.id for c in children)
                or (d.phase == "ready" and (d.mapped or not known))
            ):
                raise ValueError("invalid base")

        return identity, state, confirmed, sizes, nodes

    def set_maintenance_thread(self, ident: int | None) -> None:
        self._maintenance_ident = ident

    def check_maintenance_progress(self, timeout: float = 0.5) -> None:
        maint = self._maintenance_ident
        before = self.lock.lease
        if maint is None or before[0] != maint:
            return
        if self.lock.acquire(timeout=timeout):
            self.lock.release()
        elif self.lock.lease == before:
            raise ThinUnavailable("thin pool maintenance stalled")

    @contextmanager
    def _work_lock(self, stall_timeout: float = 0.5) -> Generator[None]:
        # Maintenance can take the lock after admission. Only time out a single
        # uninterrupted maintenance lease, never an import or a progressing queue.
        while True:
            before = self.lock.lease
            if self.lock.acquire(timeout=stall_timeout):
                break
            after = self.lock.lease
            maint = self._maintenance_ident
            if maint is not None and after[0] == maint and after == before:
                raise ThinUnavailable("thin pool maintenance stalled")
        try:
            yield
        finally:
            self.lock.release()

    @contextmanager
    def maintenance_lock(self) -> Generator[None]:
        if not self.lock.acquire(timeout=_remaining()):
            raise TimeoutError("thin maintenance lock deadline")
        try:
            yield
        finally:
            self.lock.release()

    def close(self, timeout: float | None = 2) -> None:
        if timeout is None:
            self._deferred_close()
            return
        if not self.lock.acquire(timeout=max(0, timeout)):
            # Retain the flock until the current command and journal update finish.
            Thread(target=self._deferred_close, name="thin-guard", daemon=True).start()
            return
        try:
            self.guard.close()
        finally:
            self.lock.release()

    def _deferred_close(self) -> None:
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
            re.fullmatch(rf"swl-{re.escape(self.pool)}-[0-9]+", n) and n not in known for n in names
        ):
            raise RuntimeError("unaccounted mapper")
        return names

    def save(self, s: State) -> None:
        tmp = self.path.with_suffix(self.path.suffix + ".new")
        try:
            payload = json.dumps(
                dict(
                    **asdict(s),
                    identity=self.identity,
                    confirmed=sorted(self.confirmed),
                    pool=self.pool,
                    sizes=self.sizes,
                    nodes=self.nodes,
                ),
            ).encode()
            self.decode(payload)
            with tmp.open("wb") as f:
                f.write(payload)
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

    def verify_mapper(self, i: int, path: Path) -> int:
        dev = block_id(path)
        fields = self.dm(
            "info", "-c", "--noheadings", "--separator", ":", "-o", "uuid,major,minor", self.name(i)
        ).strip()
        if fields != f"swl-{self.identity}-{i}:{os.major(dev)}:{os.minor(dev)}":
            raise ValueError("mapper mismatch")
        return dev

    def import_base(self, image: Path) -> int:
        """Import an operator-owned, immutable ext4 file."""
        with self._work_lock():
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
                dev = self.verify_mapper(i, path)
                args = ["dd", f"if={image}", f"of={path}", "bs=4M", "conv=nocreat,fsync"]
                if self.run is run:
                    report = subprocess.run(
                        args,
                        check=True,
                        capture_output=True,
                        text=True,
                        env=dict(os.environ, LC_ALL="C"),
                        timeout=self.config.import_timeout_s,
                    ).stderr
                else:
                    report = self.run(args)
                if (
                    not re.search(rf"^{info.st_size} bytes ", report, re.MULTILINE)
                    or self.verify_mapper(i, path) != dev
                ):
                    raise ValueError("incomplete import")
                self.remove(i)
                self.save(advance(self.state, "finish", i))
                return i
            except Exception:
                if not self.failed:
                    self._release(i)
                raise

    def snapshot(self, base: int, owner: str, target: Path, uid: int, gid: int) -> int:
        with self._work_lock():
            if (
                type(base) is not int
                or type(uid) is not int
                or type(gid) is not int
                or uid <= 0
                or gid <= 0
                or not valid_node(str(target))
                or type(owner) is not str
                or not owner.strip()
                or target.name != "work.ext4"
                or os.path.lexists(target)
                or str(target) in self.nodes.values()
            ):
                raise ValueError("unsafe jail target")
            i = self.state.next_id
            try:
                high = self.high()
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                raise ThinUnavailable("thin pool unavailable") from exc
            intent = advance(self.state, "snap", base, owner, high)
            self.sizes[i] = self.sizes[base]
            self.nodes[i] = str(target)
            self.save(intent)
            try:
                self.message(f"create_snap {i} {base}")
                device = self.activate(i)
                dev = self.verify_mapper(i, device)
                expose(device, target, uid, gid)
                entry = target.lstat()
                if not stat.S_ISBLK(entry.st_mode) or entry.st_rdev != dev:
                    raise ValueError("jail device mismatch")
                self.save(advance(self.state, "finish", i))
                return i
            except Exception:
                if not self.failed:
                    self._release(i)
                raise

    def enqueue_retirement(self, i: int) -> None:
        # Durable active snapshots pin ID and parent even across a crash.
        with self._pending_lock:
            self._pending.add(i)

    def retire(self, i: int) -> None:
        with self.lock:
            if self.guard.closed or self.failed:
                raise RuntimeError("pool offline")
            d = self.state.get(i)
            if not d.parent:
                raise ValueError("snapshot required")
            if d.phase not in RETIRING:
                self.save(advance(self.state, "teardown", i))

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
                try:
                    os.lstat(node)
                except FileNotFoundError:
                    pass  # Any other error keeps the mapping for a later sweep.
                else:
                    entry = node.lstat()
                    if not stat.S_ISBLK(entry.st_mode) or entry.st_rdev != self.verify_mapper(
                        i, Path("/dev/mapper") / self.name(i)
                    ):
                        raise OSError("unexpected jail entry")
                    node.unlink()
            self.remove(i)
            after = advance(self.state, "delete", i)
            self.message(f"delete {i}")
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            if self.failed:
                raise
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
        with self._pending_lock:
            pending = tuple(self._pending)
        for i in pending:
            with self.maintenance_lock():
                _remaining()
                try:
                    self.retire(i)
                except (KeyError, ValueError):
                    logging.getLogger(__name__).exception("invalid queued retirement %s", i)
                with self._pending_lock:
                    self._pending.discard(i)
            time.sleep(0)
        released: list[int] = []
        with self.maintenance_lock():
            ids = [d.id for d in self.state.devices if d.phase in RETIRING]
            # Resume after the last attempt, even when it consumed the entire tick.
            ids.sort(key=lambda i: (i <= self._last_attempt, i))
        for i in ids:
            _remaining()
            with self.maintenance_lock():
                try:
                    device = self.state.get(i)
                except KeyError:
                    continue
                if device.phase not in RETIRING:
                    continue
                self._last_attempt = i
                if self._release(i):
                    released.append(i)
            time.sleep(0)
        return tuple(released)
