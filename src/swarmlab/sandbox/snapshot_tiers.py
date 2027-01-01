"""Exclusive worker store. Roots are dedicated, operator-attested volatile filesystems.

The worker supplies a stable secret outside the store. Never point this at persistent
plaintext storage. Only a provisioned ZRAM filesystem is supported for L2. A single
writer serializes mutations independently of worker admission/session locks.
"""

import errno
import fcntl
import hashlib
import hmac
import json
import os
import re
import shutil
import stat
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from swarmlab.core import snapshot_tiers as core
from swarmlab.core.snapshot_tiers import Tier
from swarmlab.sandbox import _bounded as bounds

SPACE_ERRNOS = frozenset({errno.ENOSPC, errno.EDQUOT})
TRANSIENT_ERRNOS = frozenset(
    {
        errno.EMFILE,
        errno.ENFILE,
        errno.ENOMEM,
        errno.EAGAIN,
        errno.EWOULDBLOCK,
        errno.EINTR,
    }
)


class CheckpointError(Exception):
    pass


class QuotaExceededError(CheckpointError):
    pass


class IntegrityError(CheckpointError):
    pass


class PinInUseError(CheckpointError):
    pass


class CrossTenantAccessError(CheckpointError):
    pass


class StorageSpaceError(CheckpointError):
    pass


MAX_QUOTA_BYTES = (1 << 63) - 1
# A missing row is a KeyError, which the transaction reports as invalid metadata.
_ERRORS: dict[str, type[Exception]] = {
    "pinned": PinInUseError,
    "integrity": IntegrityError,
    "quota": QuotaExceededError,
    "missing": KeyError,
}


def accept[T](outcome: T | core.Refusal) -> T:
    if isinstance(outcome, core.Refusal):
        raise _ERRORS[outcome.kind](outcome.text)
    return outcome


@dataclass(frozen=True)
class Limits:
    capacity: int
    attempt: int
    tenant: int
    memory: int
    disk: int
    scratch: int = 65536


@dataclass
class Entry:
    tenant: str
    attempt: str
    tier: str
    digest: str
    parent: str
    charge: int
    touched: int
    mappings: int = 0
    leases: dict[str, str] = field(default_factory=dict[str, str])
    staging: bool = False
    moving: bool = False
    deleting: bool = False
    fenced: bool = False
    cache_owner: str = ""

    def row(self) -> core.Row:
        return core.Row(
            self.tenant,
            self.attempt,
            self.tier,
            self.digest,
            self.parent,
            self.charge,
            self.touched,
            self.mappings,
            frozenset(self.leases),
            self.staging,
            self.moving,
            self.deleting,
            self.fenced,
            self.cache_owner,
        )

    def adopt(self, row: core.Row) -> None:
        """Take over what a decision may change. Leases only ever end here."""
        self.tier = row.tier
        self.touched = row.touched
        self.mappings = row.mappings
        self.leases = {t: o for t, o in self.leases.items() if t in row.leases}
        self.staging = row.staging
        self.moving = row.moving
        self.deleting = row.deleting
        self.cache_owner = row.cache_owner


def encode(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def secure_dir(path: Path) -> None:
    if not path.is_absolute() or path.resolve() != path or ".." in path.parts:
        raise IntegrityError("unsafe path")
    s = path.lstat()
    if not stat.S_ISDIR(s.st_mode) or s.st_uid != os.geteuid() or s.st_mode & 0o077:
        raise IntegrityError("unsafe directory")


def _open(path: Path, flags: int) -> int:
    secure_dir(path.parent)
    return bounds.open_file(path, flags)


def read(path: Path, limit: int = bounds.MAX_FILE_BYTES) -> bytes:
    with os.fdopen(_open(path, os.O_RDONLY | os.O_NONBLOCK), "rb") as f:
        s = os.fstat(f.fileno())
        if (
            not stat.S_ISREG(s.st_mode)
            or s.st_uid != os.geteuid()
            or s.st_nlink != 1
            or stat.S_IMODE(s.st_mode) != 0o600
        ):
            raise IntegrityError("unsafe file")
        if s.st_size > limit:
            raise IntegrityError("oversized snapshot")
        data = f.read(s.st_size + 1)
        if len(data) != s.st_size:
            raise IntegrityError("snapshot size changed")
        return data


def write(path: Path, data: bytes) -> None:
    secure_dir(path.parent)
    bounds.publish(path, data, 0o600, durable=True)


def sync(path: Path) -> None:
    fd = os.open(path, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def noop(edge: str) -> None:
    pass


class SnapshotStore:
    def __init__(
        self,
        root: Path,
        limits: Limits,
        key: bytes,
        *,
        verify_volatile: Callable[[Path], bool],
        initialize: bool = False,
        zram: Path | None = None,
        verify_zram: Callable[[Path], bool] | None = None,
        fault: Callable[[str], None] = noop,
    ):
        secure_dir(root)
        if not verify_volatile(root):
            raise IntegrityError("unverified volatile store")
        if len(key) < 32 or any(
            type(v) is not int or not 0 < v <= MAX_QUOTA_BYTES for v in asdict(limits).values()
        ):
            raise ValueError("invalid key or limits")
        self.root = root
        self.limits = limits
        self.key = key
        self.fault = fault
        self.roots = {Tier.L1: root / "hot", Tier.L3: root / "pristine"}
        if zram is not None:
            secure_dir(zram)
            if not verify_zram or not verify_zram(zram) or zram == root:
                raise IntegrityError("unverified L2")
            self.roots[Tier.L2] = zram / "cold"
        self.entries: dict[str, Entry] = {}
        # Bumped under the ledger lock by every save. Readable without it to detect changes.
        self.revision = 0
        self.ledger = root / "ledger"
        self.tmp = root / "ledger.new"
        if initialize:
            if any(bounds.entries(root)):
                raise IntegrityError("not empty")
            for p in self.roots.values():
                p.mkdir(0o700)
                sync(p.parent)
            self.save()

    @contextmanager
    def transaction(self, *, wait: bool = True) -> Generator[None]:
        """Hold the exclusive ledger lock. ``wait=False`` raises BlockingIOError if it is held."""
        try:
            secure_dir(self.root)
            fd = os.open(self.root, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
                for path in self.roots.values():
                    secure_dir(path)
                raw = read(self.ledger, bounds.MAX_JSON_BYTES + 32)
                if not hmac.compare_digest(raw[:32], hmac.digest(self.key, raw[32:], "sha256")):
                    raise IntegrityError("ledger authentication")
                data: dict[str, Any] = bounds.loads(raw[32:])
                if len(data) > bounds.MAX_ENTRIES:
                    raise IntegrityError("ledger entry limit")
                self.entries = {k: Entry(**v) for k, v in data.items()}
                for k, e in self.entries.items():
                    if (
                        not re.fullmatch("[a-f0-9]{64}", k)
                        or type(e.mappings) is not int
                        or type(e.charge) is not int
                        or type(e.touched) is not int
                        or e.mappings < 0
                        or e.charge <= 0
                        or e.tier not in self.roots
                        or (e.parent and e.parent not in self.entries)
                    ):
                        raise IntegrityError("ledger invariant")
                for entry in self.entries.values():
                    ancestor = entry
                    for _ in range(bounds.MAX_DEPTH):
                        if not ancestor.parent:
                            break
                        ancestor = self.entries[ancestor.parent]
                    else:
                        raise IntegrityError("invalid snapshot ancestry")
                self.tmp.unlink(missing_ok=True)
                for orphan in bounds.entries(self.root):
                    if orphan.name.startswith(".pending-") and orphan.is_file():
                        orphan.unlink()
                yield
            finally:
                os.close(fd)
        except OSError as exc:
            if exc.errno in SPACE_ERRNOS:
                raise StorageSpaceError("pool full") from exc
            if exc.errno in TRANSIENT_ERRNOS:
                raise
            raise IntegrityError("storage IO") from exc
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise IntegrityError("invalid metadata") from exc

    def save(self) -> None:
        payload = encode({k: asdict(e) for k, e in self.entries.items()})
        if len(payload) > bounds.MAX_JSON_BYTES or len(self.entries) > bounds.MAX_ENTRIES:
            raise IntegrityError("ledger limit")
        write(self.tmp, hmac.digest(self.key, payload, "sha256") + payload)
        # Before the rename, so no reader can pair a new ledger with an old revision.
        self.revision += 1
        os.replace(self.tmp, self.ledger)
        sync(self.root)

    def path(self, k: str) -> Path:
        return self.roots[Tier(self.entries[k].tier)] / k

    def rows(self) -> core.Ledger:
        return {k: e.row() for k, e in self.entries.items()}

    def adopt(self, rows: core.Ledger) -> None:
        for k in self.entries.keys() - rows.keys():
            del self.entries[k]
        for k, row in rows.items():
            self.entries[k].adopt(row)

    def erase(self, k: str) -> None:
        # Include an obsolete copy left by an interrupted demotion.
        for root in self.roots.values():
            path = root / k
            if path.exists():
                secure_dir(path)
                shutil.rmtree(path)
            sync(root)

    def pins(self, k: str) -> int:
        return core.pins(self.rows(), k)

    def check_unmapped(self, k: str, *, ignore_lease: tuple[str, str] | None = None) -> None:
        if core.mapped(self.rows(), k, ignore=ignore_lease):
            raise PinInUseError(k)

    @contextmanager
    def operation(self, *, sweep: bool = False) -> Generator[None]:
        # Shared stage lifetime guard. Only crash cleanup needs exclusivity.
        try:
            fd = os.open(self.roots[Tier.L1], os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX if sweep else fcntl.LOCK_SH)
                yield
            finally:
                os.close(fd)
        except OSError as exc:
            if exc.errno in SPACE_ERRNOS:
                raise StorageSpaceError("pool full") from exc
            if exc.errno in TRANSIENT_ERRNOS:
                raise
            raise IntegrityError("storage IO") from exc

    def remove(self, k: str, *, attested: bool = False) -> None:
        self.adopt(accept(core.condemn(self.rows(), k, attested=attested)))
        self.save()
        self.fault("mid-delete")
        self.erase(k)
        self.adopt(core.forget(self.rows(), k))
        self.save()

    def reserve(
        self,
        tier: Tier,
        tenant: str,
        attempt: str,
        size: int,
        protect: str = "",
        *,
        move: bool = False,
    ) -> None:
        if tier not in self.roots:
            raise StorageSpaceError("tier unavailable")
        quota = core.Quota(
            self.limits.capacity, self.limits.attempt, self.limits.tenant, self.limits.scratch
        )
        rows = self.rows()
        if tenant and not move and not core.within_quota(rows, tenant, attempt, size, quota):
            raise QuotaExceededError("private quota")
        root = self.roots[tier]
        idle = core.evictable(rows, tenant, protect)
        while True:
            usage = shutil.disk_usage(root)
            devices = {t: path.stat().st_dev for t, path in self.roots.items()}
            room = core.Room(usage.free, usage.total, devices[tier], devices)
            if not accept(core.make_room(self.rows(), size, room, quota, idle, move=move)):
                return
            self.remove(idle.pop(0))

    def prepare(
        self,
        k: str,
        entry: Entry,
        base: str,
        *,
        release_lease: tuple[str, str] | None = None,
    ) -> None:
        with self.transaction():
            moving = k in self.entries
            refusal = core.admit(self.rows(), k, entry.row(), base, release_lease)
            if refusal is not None:
                accept(refusal)
            self.reserve(
                Tier(entry.tier),
                entry.tenant,
                entry.attempt,
                entry.charge,
                entry.parent,
                move=moving,
            )
            rows = core.reserve(self.rows(), k, entry.row(), release_lease)
            if not moving:
                self.entries[k] = entry
            self.adopt(rows)
            self.save()

    def publish(self, k: str, entry: Entry, files: dict[str, bytes]) -> None:
        root = self.roots[Tier(entry.tier)]
        stage = root / ("stage-" + k)
        dest = root / k
        moving = entry.tier == Tier.L2
        if not re.fullmatch("[a-f0-9]{64}", k) or set(files) != {
            "mem",
            "vmstate",
            "work",
            "manifest",
        }:
            raise IntegrityError("invalid publish")
        self.fault("pre-write")
        stage.mkdir(0o700)
        try:
            for name, data in files.items():
                write(stage / name, data)
                self.fault("mid-write")
                if digest(read(stage / name)) != digest(data):
                    raise IntegrityError("copy")
            if sum(p.lstat().st_blocks * 512 for p in bounds.entries(stage)) > entry.charge:
                raise QuotaExceededError("allocation exceeded")
            sync(stage)
            self.fault("pre-rename")
            stage.rename(dest)
            sync(root)
            self.fault("pre-commit")
            with self.transaction():
                self.adopt(accept(core.publish(self.rows(), k, entry.row())))
                self.save()
            self.fault("post-rename")
            if moving:
                old = self.roots[Tier.L1] / k
                if old.exists():
                    secure_dir(old)
                    shutil.rmtree(old)
                sync(old.parent)
        finally:
            if stage.exists():
                shutil.rmtree(stage)

    def stage(
        self,
        k: str,
        entry: Entry,
        files: dict[str, bytes],
        *,
        release_lease: tuple[str, str] | None = None,
    ) -> None:
        # Caller holds a shared operation guard until rollback/commit.
        self.prepare(k, entry, bounds.loads(files["manifest"])["base"], release_lease=release_lease)
        try:
            self.publish(k, entry, files)
        except BaseException:
            with self.transaction():
                undo = core.undo(self.rows(), k, entry.tier)
                if undo is not None:
                    # Free space before saving, so that this works even under real ENOSPC.
                    dest = self.roots[Tier(entry.tier)] / k
                    if undo.everywhere:
                        self.erase(k)
                    elif dest.exists():
                        secure_dir(dest)
                        shutil.rmtree(dest)
                        sync(dest.parent)
                    self.adopt(undo.rows)
                    self.save()
            raise

    def sweep(self) -> None:
        rows = self.rows()
        for tier, root in self.roots.items():
            for path in bounds.entries(root):
                if accept(core.orphaned(rows, tier, path.name)):
                    secure_dir(path)
                    shutil.rmtree(path)
            sync(root)
