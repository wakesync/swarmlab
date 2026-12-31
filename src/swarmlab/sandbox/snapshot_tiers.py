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
from enum import StrEnum
from pathlib import Path
from typing import Any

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


class Tier(StrEnum):
    L1 = "L1"
    L2 = "L2"
    L3 = "L3"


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

    def pins(self, k: str) -> int:
        return self.entries[k].mappings + sum(e.parent == k for e in self.entries.values())

    def check_unmapped(self, k: str, *, ignore_lease: tuple[str, str] | None = None) -> None:
        target = self.entries[k]
        for eid, mapped in self.entries.items():
            count = mapped.mappings
            if ignore_lease and ignore_lease[0] == eid and ignore_lease[1] in mapped.leases:
                count -= 1
            if count <= 0:
                continue
            ancestor = mapped
            while ancestor is not target and ancestor.parent:
                ancestor = self.entries[ancestor.parent]
            if ancestor is target:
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
        e = self.entries[k]
        if self.pins(k) or e.staging or e.moving or (e.fenced and not attested):
            raise PinInUseError(k)
        e.deleting = True
        self.save()
        self.fault("mid-delete")
        # Include an obsolete copy left by an interrupted demotion.
        for root in self.roots.values():
            path = root / k
            if path.exists():
                secure_dir(path)
                shutil.rmtree(path)
            sync(root)
        del self.entries[k]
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
        limits = self.limits
        if tenant and not move:
            owned = [e for e in self.entries.values() if e.tenant == tenant]
            if sum(e.charge for e in owned) + size > limits.tenant or (
                attempt
                and sum(e.charge for e in owned if e.attempt == attempt) + size > limits.attempt
            ):
                raise QuotaExceededError("private quota")
        root = self.roots[tier]
        same = root.stat().st_dev == self.roots[Tier.L3].stat().st_dev
        candidates = sorted(
            (e.cache_owner != tenant, e.touched, k)
            for k, e in self.entries.items()
            if e.tier == Tier.L3
            and not self.pins(k)
            and not (e.fenced or e.staging or e.deleting)
            and k != protect
        )
        while True:
            usage = shutil.disk_usage(root)
            pending = sum(
                e.charge
                for e in self.entries.values()
                if (e.staging or e.moving)
                and self.roots[Tier.L2 if e.moving else Tier(e.tier)].stat().st_dev
                == root.stat().st_dev
            )
            needed_free = size + pending + limits.scratch + min(limits.capacity, usage.total) // 5
            short = usage.free < needed_free
            total = sum(e.charge * (1 + int(e.moving)) for e in self.entries.values()) + size
            cap_limit = (limits.capacity * 4 // 5) - limits.scratch
            if not move:
                cap_limit = min(cap_limit, (7 * limits.capacity) // 10)
            if not short and total <= cap_limit:
                return
            evictable = sum(self.entries[k].charge for _, _, k in candidates)
            if (
                not candidates
                or (short and not same)
                or (short and usage.free + evictable < needed_free)
                or total - evictable > cap_limit
            ):
                raise QuotaExceededError("host or filesystem reserve")
            self.remove(candidates.pop(0)[2])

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
            if not moving and entry.tier == Tier.L2:
                raise IntegrityError("demotion source disappeared")
            if moving:
                current = self.entries[k]
                if (
                    current.moving
                    or current.deleting
                    or current.fenced
                    or current.tier != Tier.L1
                    or entry.tier != Tier.L2
                    or current.digest != entry.digest
                ):
                    raise PinInUseError(k)
                self.check_unmapped(k, ignore_lease=release_lease)
            if entry.parent:
                parent = self.entries[entry.parent]
                if parent.fenced or parent.deleting or parent.staging or parent.digest != base:
                    raise IntegrityError("parent unavailable")
                anc = parent
                while anc.parent:
                    anc = self.entries[anc.parent]
                    if anc.fenced or anc.deleting or anc.staging:
                        raise IntegrityError("parent unavailable")
            self.reserve(
                Tier(entry.tier),
                entry.tenant,
                entry.attempt,
                entry.charge,
                entry.parent,
                move=moving,
            )
            if release_lease is not None:
                gid, tok = release_lease
                leased_entry = self.entries.get(gid)
                if leased_entry and tok in leased_entry.leases:
                    del leased_entry.leases[tok]
                    leased_entry.mappings -= 1
            if moving:
                self.entries[k].moving = True
            else:
                entry.staging = True
                self.entries[k] = entry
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
                current = self.entries[k]
                if current.parent:
                    ancestor = self.entries[current.parent]
                    if ancestor.fenced or ancestor.deleting:
                        raise IntegrityError("parent fenced")
                    ancestor.touched = entry.touched
                    if ancestor.tier == Tier.L3:
                        ancestor.cache_owner = entry.tenant
                if moving:
                    if current.fenced or not current.moving:
                        raise IntegrityError("move invalidated")
                    self.check_unmapped(k)
                current.tier = entry.tier
                current.staging = current.moving = False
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
                current = self.entries.get(k)
                if current and (current.staging or current.moving):
                    dest = self.roots[Tier(entry.tier)] / k
                    if dest.exists():
                        secure_dir(dest)
                        shutil.rmtree(dest)
                        sync(dest.parent)
                    if current.staging:
                        del self.entries[k]
                    else:
                        current.moving = False
                    self.save()
                elif current and current.fenced and entry.tier == Tier.L1 and not self.pins(k):
                    # No teardown has been requested yet. Free dest before saving so
                    # rollback succeeds even under real ENOSPC.
                    for root in self.roots.values():
                        path = root / k
                        if path.exists():
                            secure_dir(path)
                            shutil.rmtree(path)
                        sync(root)
                    del self.entries[k]
                    self.save()
            raise

    def sweep(self) -> None:
        live = {self.path(k) for k in self.entries}
        for root in self.roots.values():
            for path in bounds.entries(root):
                if path not in live:
                    if not re.fullmatch("(?:stage-)?[a-f0-9]{64}", path.name):
                        raise IntegrityError("unexpected artifact")
                    secure_dir(path)
                    shutil.rmtree(path)
            sync(root)
