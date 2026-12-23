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
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any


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
    directory = os.open(path.parent, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY)
    try:
        return os.open(path.name, flags | os.O_NOFOLLOW, 0o600, dir_fd=directory)
    finally:
        os.close(directory)


def read(path: Path) -> bytes:
    with os.fdopen(_open(path, os.O_RDONLY | os.O_NONBLOCK), "rb") as f:
        s = os.fstat(f.fileno())
        if (
            not stat.S_ISREG(s.st_mode)
            or s.st_uid != os.geteuid()
            or s.st_nlink != 1
            or stat.S_IMODE(s.st_mode) != 0o600
        ):
            raise IntegrityError("unsafe file")
        return f.read()


def write(path: Path, data: bytes) -> None:
    with os.fdopen(_open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY), "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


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
        if len(key) < 32 or min(asdict(limits).values()) <= 0:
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
        self.ledger = root / "ledger"
        self.tmp = root / "ledger.new"
        if initialize:
            if any(root.iterdir()):
                raise IntegrityError("not empty")
            for p in self.roots.values():
                p.mkdir(0o700)
                sync(p.parent)
            self.save()

    @contextmanager
    def transaction(self) -> Generator[None]:
        try:
            secure_dir(self.root)
            fd = os.open(self.root, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                for path in self.roots.values():
                    secure_dir(path)
                raw = read(self.ledger)
                if not hmac.compare_digest(raw[:32], hmac.digest(self.key, raw[32:], "sha256")):
                    raise IntegrityError("ledger authentication")
                data: dict[str, Any] = json.loads(raw[32:])
                self.entries = {k: Entry(**v) for k, v in data.items()}
                for k, e in self.entries.items():
                    if (
                        not re.fullmatch("[a-f0-9]{64}", k)
                        or e.mappings < 0
                        or e.charge <= 0
                        or e.tier not in self.roots
                        or (e.parent and e.parent not in self.entries)
                    ):
                        raise IntegrityError("ledger invariant")
                self.tmp.unlink(missing_ok=True)
                yield
            finally:
                os.close(fd)
        except OSError as exc:
            if exc.errno in (errno.ENOSPC, errno.EDQUOT):
                raise StorageSpaceError("pool full") from exc
            raise IntegrityError("storage IO") from exc
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise IntegrityError("invalid metadata") from exc

    def save(self) -> None:
        payload = encode({k: asdict(e) for k, e in self.entries.items()})
        write(self.tmp, hmac.digest(self.key, payload, "sha256") + payload)
        os.replace(self.tmp, self.ledger)
        sync(self.root)

    def path(self, k: str) -> Path:
        return self.roots[Tier(self.entries[k].tier)] / k

    def pins(self, k: str) -> int:
        return self.entries[k].mappings + sum(e.parent == k for e in self.entries.values())

    def remove(self, k: str) -> None:
        if self.pins(k) or self.entries[k].fenced:
            raise PinInUseError(k)
        path = self.path(k)
        secure_dir(path)
        del self.entries[k]
        self.save()
        shutil.rmtree(path)
        sync(path.parent)

    def check(self, tenant: str, attempt: str, extra: int) -> None:
        limits = self.limits
        total = owned = private = extra
        for e in self.entries.values():
            total += e.charge
            if e.tenant == tenant:
                owned += e.charge
                if e.attempt == attempt:
                    private += e.charge
        if (
            total * 10 > 7 * limits.capacity
            or total + limits.scratch > limits.capacity * 4 // 5
            or owned > limits.tenant
            or private > limits.attempt
        ):
            raise QuotaExceededError("quota")

    def reserve(self, tier: Tier, tenant: str, attempt: str, size: int, protect: str = "") -> None:
        if tier not in self.roots:
            raise StorageSpaceError("tier unavailable")
        candidates = sorted(
            (e.cache_owner != tenant, e.touched, k)
            for k, e in self.entries.items()
            if e.tier == Tier.L3 and not self.pins(k) and not e.fenced and k != protect
        )
        while True:
            try:
                self.check(tenant, attempt, size)
                if (
                    shutil.disk_usage(self.roots[tier]).free
                    < size + self.limits.scratch + self.limits.capacity // 5
                ):
                    raise QuotaExceededError("free reserve")
                return
            except QuotaExceededError:
                if not candidates:
                    raise
                self.remove(candidates.pop(0)[2])

    def publish(self, k: str, entry: Entry, files: dict[str, bytes]) -> None:
        root = self.roots[Tier(entry.tier)]
        stage = root / ("stage-" + k)
        dest = root / k
        old = self.path(k) if k in self.entries else None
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
            if sum(p.stat().st_blocks * 512 for p in stage.iterdir()) + 8192 > entry.charge:
                raise QuotaExceededError("allocation exceeded")
            sync(stage)
            self.fault("pre-rename")
            stage.rename(dest)
            sync(root)
            self.fault("pre-commit")
            self.entries[k] = entry
            self.save()
            self.fault("post-rename")
            if old is not None:
                shutil.rmtree(old)
                sync(old.parent)
        except Exception:
            # Resolve ambiguous fsync against the authenticated pointer, not RAM.
            raw = read(self.ledger)
            if hmac.compare_digest(raw[:32], hmac.digest(self.key, raw[32:], "sha256")):
                committed: dict[str, Any] = json.loads(raw[32:])
                if dest.exists() and committed.get(k, {}).get("tier") != entry.tier:
                    shutil.rmtree(dest)
                    sync(root)
            raise
        finally:
            if stage.exists():
                shutil.rmtree(stage)

    def sweep(self) -> None:
        live = {self.path(k) for k in self.entries}
        for root in self.roots.values():
            for path in root.iterdir():
                if path not in live:
                    if not re.fullmatch("(?:stage-)?[a-f0-9]{64}", path.name):
                        raise IntegrityError("unexpected artifact")
                    secure_dir(path)
                    shutil.rmtree(path)
            sync(root)
