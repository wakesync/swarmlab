"""Host-side transports for the golden oneshot and jailed vsockd Firecracker guests."""

from __future__ import annotations

import base64
import contextlib
import ctypes
import errno
import fcntl
import hashlib
import hmac
import http.client
import io
import json
import os
import re
import secrets
import select
import shlex
import shutil
import signal
import socket
import stat
import struct
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Generator, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Self, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from swarmlab.contracts.models import HostTelemetry, SandboxKind
from swarmlab.core.firecracker_thin_handoff import Handoff, advance, retirement
from swarmlab.sandbox.openswarm import HOST_PATH, ZERO_CHUNK, read_sparse, scrub_credentials
from swarmlab.sandbox.protocol import ExecutionOutput, ExecutionRequest
from swarmlab.sandbox.storage_hygiene import ScratchRule, SweepReport, sweep_stale_artifacts
from swarmlab.sandbox.thin_storage import DmThinPool


def _detach_staging(stale: Path) -> bool:
    # Only detach our tmpfs, never traverse foreign or stacked mounts.
    target = stale if stale.name.startswith("checkout-") else stale / "tree"
    if target.is_symlink():
        return False
    root = stale.resolve()
    mounts: list[tuple[Path, list[str]]] = []
    for line in Path("/proc/self/mountinfo").read_text(errors="surrogateescape").splitlines():
        fields, _, fs = line.partition(" - ")
        point = Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), fields.split()[4]))
        if point.is_relative_to(root):
            mounts.append((point, fs.split()[:2]))
    if not mounts:
        return True
    if mounts != [(target.resolve(), ["tmpfs", "tmpfs"])]:
        return False
    subprocess.run(
        [shutil.which("umount") or "/usr/bin/umount", "-l", str(target)], check=True, timeout=10
    )
    return not target.is_mount()


def _spawn_staged(spawn: Callable[[], subprocess.Popen[bytes]]) -> subprocess.Popen[bytes]:
    # A concurrent fork can briefly retain a writable staging fd until exec.
    delays = iter((0.005, 0.010, 0.020, 0.040, 0.080))
    deadline = time.monotonic() + 0.25
    while True:
        try:
            return spawn()
        except OSError as exc:
            if exc.errno != errno.ETXTBSY:
                raise
            delay = next(delays, None)
            if delay is None or time.monotonic() + delay >= deadline:
                raise
            time.sleep(delay)
            if time.monotonic() >= deadline:
                raise


# Fixed /work size in the legacy one-shot runner without --work-mib.
LEGACY_RUNNER_WORK_MIB = 512
RAMDISK = Path("/mnt/ramdisk/openswarm")
KERNEL = RAMDISK / "vmlinux-6.1.102"
ROOTFS = RAMDISK / "flashprove-rootfs.ext4"
RUNNER = Path("/usr/local/bin/fc-flashprove-run")
FIRECRACKER = Path("/usr/local/bin/firecracker")
JAILER = Path("/usr/local/bin/jailer")
DEFAULT_JAILER_UID_BASE = 60000
DEFAULT_JAILER_GID_BASE = 60000
DEFAULT_PARENT_CGROUP = "swarmlab-fc"
THIN_POLICY = Path("/usr/local/libexec/swarmlab-thin-policy")
DEFAULT_CGROUP_ROOT = Path("/sys/fs/cgroup")
# Releasing a 24 GiB VM after cgroup.kill can take several seconds. Poll until empty.
_CGROUP_DRAIN_TIMEOUT_S = 60.0
MAX_REPLY = 8 << 20
_SNAPSHOT_FILES = ("vmstate", "mem", "work.ext4")
_VM_ID_RE = re.compile(r"^[A-Za-z0-9-]{1,64}$")
_CGROUP_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}\Z")
_SNAPSHOT_KEY_RE = re.compile(r"^[0-9a-f]{64}$")
_SNAPSHOT_GEN_RE = re.compile(r"^gen-[0-9a-f]{16}$")
_RNDADDENTROPY = 0x40085203
_RNDRESEEDCRNG = 0x5207
_COPY_CHUNK_BYTES = 65536
_MAX_TOOL_STDERR_BYTES = 4096


class GuestTimeoutError(RuntimeError):
    """Raised when a guest command exceeds the host-side execution deadline."""


class GuestTransportError(RuntimeError):
    """Raised when the guest vsock transport returns malformed or truncated data."""


class HostToolError(subprocess.CalledProcessError):
    """A host tool failed. The message includes the end of its standard error."""

    def __str__(self) -> str:
        return f"{super().__str__()} {self.stderr}".rstrip()


# Linux sun_path holds 108 bytes including the terminating NUL.
MAX_SOCKET_PATH_BYTES = 107


def validate_socket_path(path: Path) -> None:
    """Raise ``ENAMETOOLONG`` for a Unix socket path that the kernel cannot address."""
    size = len(os.fsencode(path))
    if size > MAX_SOCKET_PATH_BYTES:
        raise OSError(
            errno.ENAMETOOLONG,
            f"AF_UNIX socket path is {size} bytes, at most {MAX_SOCKET_PATH_BYTES} fit in "
            "sun_path; use a shorter chroot base",
            str(path),
        )


def _stat_identity(st: os.stat_result) -> tuple[int, ...]:
    return (
        st.st_dev,
        st.st_ino,
        st.st_size,
        st.st_mtime_ns,
        st.st_ctime_ns,
        st.st_mode,
        st.st_uid,
        st.st_gid,
    )


def _trusted_uids() -> set[int]:
    euid = os.geteuid()
    return {0} if euid == 0 else {0, euid}


def _validate_trusted_stat(
    st: os.stat_result,
    *,
    executable: bool = False,
    jailer_uid: int | None = None,
) -> None:
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("artifact must be a regular file")
    if st.st_uid not in _trusted_uids():
        raise ValueError("artifact owner not permitted")
    if (st.st_mode & 0o022) != 0:
        raise ValueError("artifact permissions must not be group or world writable")
    if jailer_uid is not None and st.st_uid == jailer_uid:
        raise ValueError("artifact must not be owned by jailer uid")
    if executable and (st.st_mode & 0o100) == 0:
        raise ValueError("executable artifact missing owner execute permission")


def _open_trusted_artifact(
    path: Path,
    *,
    executable: bool = False,
    jailer_uid: int | None = None,
) -> tuple[int, os.stat_result]:
    resolved = path.resolve(strict=True)
    fd = os.open(resolved, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        st = os.fstat(fd)
        _validate_trusted_stat(st, executable=executable, jailer_uid=jailer_uid)
        return fd, st
    except BaseException:
        os.close(fd)
        raise


def _host_tool(name: str) -> str:
    """Find a trusted program on the fixed system path, never on the caller's PATH."""
    found = shutil.which(name, path=HOST_PATH)
    if found is None:
        raise RuntimeError(f"{name}: not found in {HOST_PATH}")
    path = Path(found).resolve(strict=True)
    _validate_trusted_stat(path.stat(), executable=True)
    return str(path)


def _copy_regular_file(src: str, dst: str) -> None:
    """``copytree`` copy function. Opening a device or FIFO could block or never end."""
    if not stat.S_ISREG(os.lstat(src).st_mode):
        raise ValueError(f"{src}: not a regular file, directory or symlink")
    shutil.copy2(src, dst, follow_symlinks=False)


def _hash_fd(fd: int) -> str:
    hasher = hashlib.sha256()
    for chunk in read_sparse(fd):
        hasher.update(chunk)
    return hasher.hexdigest()


def _copy_fd_and_hash(src_fd: int, dst: Path, *, mode: int) -> str:
    """Copy to a new file and hash every byte. Holes and chunks of zeros become holes."""
    dst_fd = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        try:
            hasher = hashlib.sha256()
            total_size = 0
            for chunk in read_sparse(src_fd):
                hasher.update(chunk)
                total_size += len(chunk)
                if ZERO_CHUNK.startswith(chunk):
                    os.lseek(dst_fd, total_size, os.SEEK_SET)
                    continue
                view = memoryview(chunk)
                written = 0
                while written < len(view):
                    n = os.write(dst_fd, view[written:])
                    if n <= 0:
                        raise OSError("short write staging artifact")
                    written += n
            os.ftruncate(dst_fd, total_size)
            os.fchmod(dst_fd, mode)
        finally:
            os.close(dst_fd)
        return hasher.hexdigest()
    except BaseException:
        with contextlib.suppress(OSError):
            dst.unlink()
        raise


def _file_digest(path: Path, *, executable: bool = False) -> str:
    fd, before = _open_trusted_artifact(path, executable=executable)
    try:
        digest = _hash_fd(fd)
        after = os.fstat(fd)
        if _stat_identity(before) != _stat_identity(after):
            raise RuntimeError("artifact changed during hashing")
        return digest
    finally:
        os.close(fd)


def sha256_trusted_file(path: Path) -> str:
    """Hash a file that only root or this user can change.

    Unlike ``_file_digest`` this ignores ctime, which moves whenever another VM links or
    unlinks the same image.
    """

    def identity(st: os.stat_result) -> tuple[int, ...]:
        return (st.st_size, st.st_mtime_ns, st.st_mode, st.st_uid, st.st_gid)

    fd, before = _open_trusted_artifact(path)
    try:
        digest = _hash_fd(fd)
        if identity(before) != identity(os.fstat(fd)):
            raise RuntimeError("artifact changed during hashing")
        return digest
    finally:
        os.close(fd)


def validate_kernel(path: Path, sha256: str) -> None:
    """Check an operator's guest kernel: a trusted regular file with the expected digest."""
    if not _SHA256_RE.fullmatch(sha256):
        raise ValueError("kernel SHA-256 must be 64 lowercase hex characters")
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("kernel must be an absolute path without '..'")
    if path.is_symlink() or not path.is_file():
        raise ValueError("kernel must be an existing regular file, not a symlink")
    actual = sha256_trusted_file(path)
    if not hmac.compare_digest(actual, sha256):
        raise ValueError(f"kernel SHA-256 is {actual}, expected {sha256}")


def _sha256_file(path: Path) -> str:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError("hashed path must be a regular file")
        return _hash_fd(fd)
    finally:
        os.close(fd)


def _digest(
    files: tuple[Path, ...],
    config: tuple[object, ...],
    *,
    executable_indices: frozenset[int] = frozenset(),
) -> str:
    parts = [
        _file_digest(path, executable=(idx in executable_indices)) for idx, path in enumerate(files)
    ]
    return hashlib.sha256(json.dumps([parts, config], separators=(",", ":")).encode()).hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, object], *, mode: int = 0o600) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    data = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    tmp_name = f".{path.name}.{uuid.uuid4().hex[:8]}.tmp"
    tmp_path = path.parent / tmp_name
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode)
    try:
        view = memoryview(data)
        written = 0
        while written < len(view):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError("short write")
            written += n
        os.fchmod(fd, mode)
        os.fsync(fd)
    except BaseException:
        os.close(fd)
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        raise
    os.close(fd)
    os.replace(tmp_path, path)


def _read_proc_starttime(pid: int) -> int | None:
    if pid <= 1:
        return None
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except OSError:
        return None
    rparen = raw.rfind(")")
    if rparen < 0:
        return None
    fields = raw[rparen + 2 :].split()
    if len(fields) <= 19:
        return None
    if fields[0] in ("Z", "X"):
        return None
    try:
        return int(fields[19])
    except ValueError:
        return None


def _is_process_same(pid: int, expected_starttime: int | None) -> bool:
    if pid <= 1 or expected_starttime is None:
        return False
    actual = _read_proc_starttime(pid)
    return actual is not None and actual == expected_starttime


def _read_cgroup_procs(cgroup_dir: Path) -> list[int] | None:
    if cgroup_dir.is_symlink() or not cgroup_dir.is_dir():
        return None
    procs_file = cgroup_dir / "cgroup.procs"
    if procs_file.is_symlink():
        return None
    try:
        fd = os.open(procs_file, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError:
        return None
    try:
        chunks: list[bytes] = []
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            chunks.append(chunk)
        text = b"".join(chunks).decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    finally:
        os.close(fd)
    pids: list[int] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            pid = int(line)
        except ValueError:
            return None
        if pid > 1:
            pids.append(pid)
    return pids


def _read_cgroup_populated(cgroup_dir: Path) -> bool | None:
    """Return True if populated 1, False if populated 0, or None if unavailable/indeterminate."""
    if cgroup_dir.is_symlink() or not cgroup_dir.is_dir():
        return None
    events_file = cgroup_dir / "cgroup.events"
    if events_file.is_symlink():
        return None
    try:
        fd = os.open(events_file, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError:
        return None
    try:
        chunks: list[bytes] = []
        while True:
            chunk = os.read(fd, 4096)
            if not chunk:
                break
            chunks.append(chunk)
        text = b"".join(chunks).decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    finally:
        os.close(fd)
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == "populated":
            if parts[1] == "0":
                return False
            if parts[1] == "1":
                return True
            return None
    return None


def _is_cgroup_empty(cgroup_dir: Path | None) -> bool:
    """Confirm empty cgroup subtree via cgroup.events (populated 0) and empty cgroup.procs."""
    if cgroup_dir is None:
        return True
    if cgroup_dir.is_symlink():
        return False
    if not cgroup_dir.exists():
        return True
    populated = _read_cgroup_populated(cgroup_dir)
    if populated is not False:
        return False
    procs = _read_cgroup_procs(cgroup_dir)
    return procs is not None and len(procs) == 0


def _remove_empty_cgroup(cgroup_dir: Path | None, *, strict: bool = False) -> bool:
    """Confirm empty subtree (populated 0) and remove the cgroup directory before UID release."""
    if cgroup_dir is None:
        return not strict
    if cgroup_dir.is_symlink():
        return False
    if not cgroup_dir.exists():
        return not strict
    if not _is_cgroup_empty(cgroup_dir):
        return False
    try:
        os.rmdir(cgroup_dir)
        return True
    except FileNotFoundError:
        return not strict
    except OSError:
        return False


def _validate_vm_cgroup_path(
    cgroup_path: Path, cgroup_root: Path, parent_cgroup: str, vm_id: str
) -> bool:
    if not _CGROUP_NAME_RE.fullmatch(parent_cgroup) or not _VM_ID_RE.fullmatch(vm_id):
        return False
    parent = cgroup_root / parent_cgroup
    expected = parent / vm_id
    if cgroup_path != expected:
        return False
    return not (parent.is_symlink() or cgroup_path.is_symlink())


def reclaim_vm(
    cgroup_root: Path,
    parent_cgroup: str,
    vm_id: str,
    *,
    timeout: float = _CGROUP_DRAIN_TIMEOUT_S,
    require_observed_empty: bool = False,
) -> bool:
    """Kill whatever is left in a VM's cgroup and remove it. True once nothing remains."""
    cgroup = cgroup_root / parent_cgroup / vm_id
    return (
        _validate_vm_cgroup_path(cgroup, cgroup_root, parent_cgroup, vm_id)
        and _kill_cgroup(cgroup, timeout=timeout)
        and (not require_observed_empty or _read_cgroup_populated(cgroup) is False)
        and _remove_empty_cgroup(cgroup, strict=require_observed_empty)
    )


def _validate_vm_jail_dir(
    jail_dir_raw: str,
    runs: Path,
    firecracker_name: str,
    vm_id: str,
    *,
    allow_unjailed: bool = False,
) -> Path | None:
    """Validate canonical jail_dir structure without allowing .. traversal or symlinks."""
    if "\x00" in jail_dir_raw or not _VM_ID_RE.fullmatch(vm_id):
        return None
    if not firecracker_name or "/" in firecracker_name or firecracker_name in (".", ".."):
        return None
    candidate = Path(jail_dir_raw)
    if ".." in candidate.parts:
        return None
    if runs.is_symlink():
        return None
    expected_paths = [runs / firecracker_name / vm_id]
    if allow_unjailed:
        expected_paths.append(runs / vm_id)
    matched: Path | None = None
    for expected in expected_paths:
        if jail_dir_raw == str(expected):
            matched = expected
            break
    if matched is None:
        return None
    if matched.parent.is_symlink() or matched.is_symlink():
        return None
    if matched.exists() and matched.resolve() != matched:
        return None
    return matched


def _ensure_private_dir(path: Path, *, label: str) -> None:
    """Ensure directory exists, is not a symlink, is daemon-owned, and has mode & 0o077 == 0."""
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        st = os.fstat(fd)
        if not stat.S_ISDIR(st.st_mode):
            raise RuntimeError(f"{label} must be a directory")
        if st.st_uid != os.geteuid():
            raise RuntimeError(f"{label} owner not permitted")
        if (st.st_mode & 0o077) != 0:
            raise RuntimeError(f"{label} permissions too permissive")
    finally:
        os.close(fd)


def is_memory_backed_fs(path: Path, *, tmpfs_only: bool = False) -> bool:
    """Return True if path resides on a tmpfs or ramfs mount."""
    try:
        resolved = path.resolve()
        mountinfo = Path("/proc/self/mountinfo").read_text(encoding="utf-8")
    except OSError:
        return False
    best_len = -1
    best_fstype = ""
    for line in mountinfo.splitlines():
        head, sep, tail = line.partition(" - ")
        if not sep:
            continue
        head_fields = head.split()
        tail_fields = tail.split()
        if len(head_fields) < 5 or not tail_fields:
            continue
        mountpoint = (
            head_fields[4]
            .replace("\\040", " ")
            .replace("\\011", "\t")
            .replace("\\012", "\n")
            .replace("\\134", "\\")
        )
        fstype = tail_fields[0]
        mp_path = Path(mountpoint)
        if (resolved == mp_path or resolved.is_relative_to(mp_path)) and len(mountpoint) > best_len:
            best_len = len(mountpoint)
            best_fstype = fstype
    return best_fstype == "tmpfs" or (not tmpfs_only and best_fstype == "ramfs")


def _kill_cgroup(cgroup_dir: Path, *, timeout: float = _CGROUP_DRAIN_TIMEOUT_S) -> bool:
    """Terminate all tasks strictly via cgroup v2 cgroup.kill; never enumerate/kill raw PIDs."""
    if cgroup_dir.is_symlink():
        return False
    if not cgroup_dir.exists():
        return True
    if not cgroup_dir.is_dir():
        return False
    if _is_cgroup_empty(cgroup_dir):
        return True
    kill_file = cgroup_dir / "cgroup.kill"
    if kill_file.is_symlink():
        return False
    try:
        fd = os.open(kill_file, os.O_WRONLY | os.O_NOFOLLOW)
    except OSError:
        return False
    try:
        written = os.write(fd, b"1")
        if written != 1:
            return False
    except OSError:
        return False
    finally:
        os.close(fd)
    deadline = time.monotonic() + max(0.0, timeout)
    while not _is_cgroup_empty(cgroup_dir) and time.monotonic() < deadline:
        time.sleep(0.02)
    return _is_cgroup_empty(cgroup_dir)


def reseed_guest_crng_ioctl(
    seed: bytes,
    *,
    open_fn: Callable[[str, int], int] = os.open,
    ioctl_fn: Callable[..., object] = fcntl.ioctl,
    close_fn: Callable[[int], None] = os.close,
) -> None:
    """Inject entropy and force kernel CRNG reseed via privileged ioctls only.

    Never falls back to an unprivileged /dev/urandom write.
    """
    if len(seed) < 32:
        raise ValueError("CRNG seed must be at least 32 bytes")
    fd = open_fn("/dev/urandom", os.O_WRONLY)
    try:
        ioctl_fn(fd, _RNDADDENTROPY, struct.pack("ii", len(seed) * 8, len(seed)) + seed)
        ioctl_fn(fd, _RNDRESEEDCRNG, 0)
    finally:
        close_fn(fd)


@dataclass(frozen=True)
class PinnedArtifactGeneration:
    root: Path
    files: dict[str, Path]
    file_digests: dict[str, str]
    executable_roles: frozenset[str]
    digest: str

    def verify_intact(self) -> None:
        for role, path in self.files.items():
            expected = self.file_digests[role]
            try:
                fd, _ = _open_trusted_artifact(path, executable=(role in self.executable_roles))
            except (OSError, ValueError) as exc:
                raise RuntimeError("execution artifacts changed during run") from exc
            try:
                actual = _hash_fd(fd)
            finally:
                os.close(fd)
            if not hmac.compare_digest(actual, expected):
                raise RuntimeError("execution artifacts changed during run")


def _kernel_matches(generation: PinnedArtifactGeneration, path: Path, expected: str | None) -> bool:
    return expected is None or (
        not path.is_symlink() and hmac.compare_digest(generation.file_digests["kernel"], expected)
    )


class RestoreMiss(RuntimeError):
    """A lightweight reservation cannot service this request."""


class _VerifiedFiles:
    """Daemon-local digest memo for private read-only inodes, never path names."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.entries: dict[tuple[int, ...], str] = {}
        self._watch: io.FileIO | None = None
        self._libc = ctypes.CDLL(None)

    def close(self) -> None:
        with self.lock:
            self.entries.clear()
            if self._watch is not None:
                self._watch.close()
                self._watch = None

    def watch(self, path: Path) -> bool:
        # ctime can collide within one filesystem clock tick, especially just
        # after unlink. Also watch writes (not link-count changes) on the inode.
        with self.lock:
            if not hasattr(self._libc, "inotify_init1"):
                return False
            if self._watch is None:
                fd = self._libc.inotify_init1(os.O_CLOEXEC | os.O_NONBLOCK)
                if fd < 0:
                    return False
                self._watch = io.FileIO(fd, "rb")
            return (
                self._libc.inotify_add_watch(self._watch.fileno(), os.fsencode(path), 0x2 | 0x8)
                >= 0
            )

    def _invalidate_writes(self) -> None:
        # Any event, including watch loss or overflow, invalidates every proof.
        if self._watch is not None and self._watch.read(65536):
            self.entries.clear()

    def remember(self, st: os.stat_result, digest: str) -> None:
        if (
            stat.S_ISREG(st.st_mode)
            and stat.S_IMODE(st.st_mode) in (0o444, 0o500)
            and st.st_uid in _trusted_uids()
        ):
            with self.lock:
                if len(self.entries) >= 512:
                    self.entries.clear()
                self.entries[_stat_identity(st)] = digest

    def lookup(self, st: os.stat_result) -> str | None:
        with self.lock:
            self._invalidate_writes()
            return self.entries.get(_stat_identity(st))

    def change_link(self, fd: int, operation: Callable[[], None], delta: int) -> None:
        # link/unlink bump ctime. Carry a proof across our own namespace
        # operation only on an already verified, daemon-owned readonly inode.
        with self.lock:
            before = os.fstat(fd)
            operation()
            after = os.fstat(fd)
            old, new = _stat_identity(before), _stat_identity(after)
            digest = self.entries.pop(old, None)
            if (
                digest is not None
                and before.st_nlink + delta == after.st_nlink
                and old[:4] == new[:4]
                and old[5:] == new[5:]
            ):
                self.entries[new] = digest

    def digest(self, path: Path) -> str:
        before = path.lstat()
        cached = self.lookup(before)
        if cached is not None:
            return cached
        watched = self.watch(path)
        actual = _sha256_file(path)
        if watched and _stat_identity(before) == _stat_identity(path.lstat()):
            self.remember(before, actual)
        return actual


class ArtifactCache:
    """Shared, refcounted, digest-keyed immutable artifact cache with non-blocking I/O."""

    def __init__(self, artifacts_dir: Path) -> None:
        self.artifacts_dir = artifacts_dir
        self._lock = threading.Lock()
        self._pins: dict[str, int] = {}
        self._current_by_scope: dict[str, str] = {}
        self._inflight: dict[str, threading.Event] = {}
        self._cached_identities: dict[str, tuple[tuple[int, ...], ...]] = {}
        self.verified = _VerifiedFiles()
        self._memo: dict[str, tuple[object, PinnedArtifactGeneration, tuple[str, ...], bool]] = {}
        self._active_trash: set[Path] = set()

    def close(self) -> None:
        self.verified.close()

    def _retire_locked(self, digest: str) -> Path | None:
        """Atomically move a retired canonical digest dir to a unique trash path under self._lock."""
        src = self.artifacts_dir / digest
        if src.is_symlink() or not src.is_dir():
            return None
        trash = self.artifacts_dir / f".retire-{digest}-{secrets.token_hex(8)}"
        try:
            src.rename(trash)
        except OSError:
            return None
        self._active_trash.add(trash)
        return trash

    def _delete_trash(self, trash: Path) -> None:
        try:
            if not trash.is_symlink():
                shutil.rmtree(trash, ignore_errors=True)
        finally:
            with self._lock:
                self._active_trash.discard(trash)

    def _dir_usage_bytes(self) -> int:
        if not self.artifacts_dir.is_dir() or self.artifacts_dir.is_symlink():
            return 0
        total = 0
        for p in self.artifacts_dir.rglob("*"):
            with contextlib.suppress(OSError):
                if p.is_file() and not p.is_symlink():
                    total += p.stat().st_size
        return total

    def disk_usage_bytes(self) -> int:
        return self._dir_usage_bytes()

    def disk_usage_mib(self) -> int:
        total = self._dir_usage_bytes()
        return ((total + (1 << 20) - 1) >> 20) if total > 0 else 0

    def pending_stage_mib(
        self, specs: tuple[tuple[str, Path, bool, str], ...], *, scope: str
    ) -> int:
        """Return MiB that pinning specs would need to stage, or 0 if already cached."""
        identities: list[tuple[int, ...]] = []
        total_bytes = 0
        for _, src, _, _ in specs:
            try:
                st = os.stat(src)
            except OSError:
                return 0
            identities.append(_stat_identity(st))
            total_bytes += st.st_size
        id_tuple = tuple(identities)
        with self._lock:
            cur_digest = self._current_by_scope.get(scope)
            cur_id = self._cached_identities.get(cur_digest) if cur_digest is not None else None
        if (
            cur_digest is not None
            and cur_id == id_tuple
            and (self.artifacts_dir / cur_digest).is_dir()
            and not (self.artifacts_dir / cur_digest).is_symlink()
        ):
            return 0
        return ((total_bytes + (1 << 20) - 1) >> 20) if total_bytes > 0 else 0

    def pin(
        self,
        specs: tuple[tuple[str, Path, bool, str], ...],
        config_tag: tuple[object, ...],
        *,
        scope: str,
        cached_only: bool = False,
    ) -> tuple[PinnedArtifactGeneration, list[str]]:
        """Pin immutable copies outside self._lock; returns (generation, ordered_file_hashes)."""
        opened: list[tuple[str, int, os.stat_result, bool, str]] = []
        try:
            file_digests: dict[str, str] = {}
            ordered_hashes: list[str] = []
            identities: list[tuple[int, ...]] = []
            for role, src, is_exec, dst_name in specs:
                fd, st = _open_trusted_artifact(src, executable=is_exec)
                opened.append((role, fd, st, is_exec, dst_name))
                identities.append(_stat_identity(st))
            watched = all(
                self.verified.watch(Path(f"/proc/self/fd/{fd}")) for _, fd, _, _, _ in opened
            )
            key = (specs, config_tag, tuple(identities))
            with self._lock:
                memo = self._memo.get(scope)
                if watched and memo and memo[3] and memo[0] == key:
                    _, previous, hashes, _ = memo
                    if (
                        self._current_by_scope.get(scope) == previous.digest
                        and previous.digest not in self._inflight
                        and not previous.root.is_symlink()
                    ):
                        try:
                            intact = all(
                                self.verified.lookup(path.lstat()) == previous.file_digests[role]
                                for role, path in previous.files.items()
                            )
                            intact = intact and all(
                                _stat_identity(os.fstat(fd)) == _stat_identity(st)
                                for _, fd, st, _, _ in opened
                            )
                        except OSError:
                            intact = False
                        if intact:
                            self._pins[previous.digest] = self._pins.get(previous.digest, 0) + 1
                            return previous, list(hashes)
            if cached_only:
                raise RestoreMiss("artifact generation changed")
            for role, fd, st, _, _ in opened:
                h = _hash_fd(fd)
                after = os.fstat(fd)
                if _stat_identity(st) != _stat_identity(after):
                    raise RuntimeError("artifact changed during hashing")
                file_digests[role] = h
                ordered_hashes.append(h)
            art_digest = hashlib.sha256(
                json.dumps([ordered_hashes, config_tag], separators=(",", ":")).encode()
            ).hexdigest()
            exec_roles = frozenset(role for role, _, _, is_exec, _ in opened if is_exec)
            target = self.artifacts_dir / art_digest
            files = {role: target / dst_name for role, _, _, _, dst_name in opened}
            gen = PinnedArtifactGeneration(
                root=target,
                files=files,
                file_digests=file_digests,
                executable_roles=exec_roles,
                digest=art_digest,
            )

            while True:
                with self._lock:
                    waiter = self._inflight.get(art_digest)
                    if waiter is None:
                        ev = threading.Event()
                        self._inflight[art_digest] = ev
                        break
                waiter.wait()

            retire_trash: Path | None = None
            try:
                self.artifacts_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
                need_stage = True
                if target.is_dir() and not target.is_symlink():
                    try:
                        gen.verify_intact()
                        need_stage = False
                    except RuntimeError:
                        corrupt_trash: Path | None = None
                        with self._lock:
                            if self._pins.get(art_digest, 0) > 0:
                                raise
                            corrupt_trash = self._retire_locked(art_digest)
                        if corrupt_trash is not None:
                            self._delete_trash(corrupt_trash)
                if need_stage:
                    stage = self.artifacts_dir / f".stage-{art_digest[:16]}-{uuid.uuid4().hex[:8]}"
                    stage.mkdir(mode=0o700)
                    try:
                        for role, fd, before_st, is_exec, dst_name in opened:
                            mode = 0o500 if is_exec else 0o444
                            copied_hash = _copy_fd_and_hash(fd, stage / dst_name, mode=mode)
                            after_st = os.fstat(fd)
                            if _stat_identity(before_st) != _stat_identity(
                                after_st
                            ) or not hmac.compare_digest(copied_hash, file_digests[role]):
                                raise RuntimeError("artifact changed during pinning")
                        try:
                            stage.rename(target)
                        except OSError:
                            shutil.rmtree(stage, ignore_errors=True)
                            gen.verify_intact()
                    except BaseException:
                        shutil.rmtree(stage, ignore_errors=True)
                        raise
                for r, path in files.items():
                    info = path.lstat()
                    if (
                        not stat.S_ISREG(info.st_mode)
                        or info.st_uid not in _trusted_uids()
                        or stat.S_IMODE(info.st_mode) != (0o500 if r in exec_roles else 0o444)
                    ):
                        raise RuntimeError("untrusted pinned artifact")
                    if self.verified.watch(path):
                        self.verified.remember(info, file_digests[r])
                with self._lock:
                    self._memo[scope] = (key, gen, tuple(ordered_hashes), watched)
                    self._pins[art_digest] = self._pins.get(art_digest, 0) + 1
                    self._cached_identities[art_digest] = tuple(identities)
                    prev = self._current_by_scope.get(scope)
                    self._current_by_scope[scope] = art_digest
                    if (
                        prev is not None
                        and prev != art_digest
                        and prev not in self._current_by_scope.values()
                        and self._pins.get(prev, 0) == 0
                        and prev not in self._inflight
                    ):
                        self._cached_identities.pop(prev, None)
                        retire_trash = self._retire_locked(prev)
            finally:
                with self._lock:
                    done = self._inflight.pop(art_digest, None)
                    if done is not None:
                        done.set()
                if retire_trash is not None:
                    self._delete_trash(retire_trash)

            return gen, ordered_hashes
        finally:
            for _, fd, _, _, _ in opened:
                os.close(fd)

    def add_pin(self, digest: str) -> None:
        with self._lock:
            self._pins[digest] = self._pins.get(digest, 0) + 1

    def unpin(self, digest: str) -> None:
        retire_trash: Path | None = None
        with self._lock:
            remaining = self._pins.get(digest, 0) - 1
            if remaining > 0:
                self._pins[digest] = remaining
            else:
                self._pins.pop(digest, None)
                if digest not in self._current_by_scope.values() and digest not in self._inflight:
                    self._cached_identities.pop(digest, None)
                    retire_trash = self._retire_locked(digest)
        if retire_trash is not None:
            self._delete_trash(retire_trash)

    def sweep_retired(self, *, keep_digests: set[str] | None = None) -> int:
        """Remove stale .stage-* and .retire-* directories and retired unpinned generations."""
        to_remove: list[Path] = []
        with self._lock:
            if not self.artifacts_dir.is_dir() or self.artifacts_dir.is_symlink():
                return 0
            keep = set(self._pins) | set(self._current_by_scope.values()) | set(self._inflight)
            if keep_digests:
                keep |= keep_digests
            has_inflight = bool(self._inflight)
            for entry in list(self.artifacts_dir.iterdir()):
                if entry.is_symlink() or not entry.is_dir():
                    continue
                if (entry.name.startswith(".stage-") and not has_inflight) or entry.name.startswith(
                    ".retire-"
                ):
                    if entry not in self._active_trash:
                        self._active_trash.add(entry)
                        to_remove.append(entry)
                elif _SNAPSHOT_KEY_RE.fullmatch(entry.name) and entry.name not in keep:
                    self._cached_identities.pop(entry.name, None)
                    trash = self._retire_locked(entry.name)
                    if trash is not None:
                        to_remove.append(trash)
        try:
            for path in to_remove:
                self._delete_trash(path)
        finally:
            if to_remove:
                with self._lock:
                    for path in to_remove:
                        self._active_trash.discard(path)
        return len(to_remove)


class CommandResult(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)
    exit_code: int
    stdout: str
    stderr: str
    elapsed_ms: float = Field(ge=0)
    guest_uid: int | None = None


class _CrngReseedReply(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    ok: Literal[True]
    nonce: str = Field(min_length=32)
    privileged: Literal[True]
    ioctl: Literal["RNDADDENTROPY+RNDRESEEDCRNG"]


class RunReceipt(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)
    run_id: str = Field(min_length=1)
    node: str = Field(min_length=1)
    exit_code: int
    stdout: str
    stderr: str
    vm_wall_ms: float = Field(ge=0)
    total_ms: float = Field(ge=0)
    timed_out: bool
    network_mode: Literal["none"]
    rootfs_read_only: bool
    guest_uid: int
    network_interfaces: int
    firecracker_rc: int
    host_telemetry: HostTelemetry | None = None

    @model_validator(mode="after")
    def isolated(self) -> Self:
        if not self.rootfs_read_only or self.guest_uid != 1000 or self.network_interfaces != 0:
            raise ValueError("invalid isolation receipt")
        if self.firecracker_rc and not self.timed_out:
            raise ValueError("VMM reported a host failure")
        if self.timed_out and self.exit_code != 124:
            raise ValueError("inconsistent timeout receipt")
        return self


@dataclass
class FirecrackerBackend:
    """Execute under a trusted host runner. Never fall back to a host process."""

    runner_bin: Path = RUNNER
    kernel_path: Path = KERNEL
    rootfs_path: Path = ROOTFS
    vcpus: int = 2
    mem_mib: int = 2048
    kill_grace_seconds: float = 240.0
    artifact_cache_dir: Path | None = None
    # Guest /work size forwarded as --work-mib only when the installed runner supports it.
    work_mib: int | None = None
    # Every pinned kernel must have this digest. None accepts whatever kernel_path holds.
    kernel_sha256: str | None = None
    artifact_cache: ArtifactCache | None = field(default=None, repr=False, compare=False)
    uses_custom_artifact_cache: bool = field(init=False, default=False, repr=False, compare=False)
    # Per-request backend copies only. None means a custom runner supplied no launch signal.
    runner_started: bool | None = field(init=False, default=None, repr=False, compare=False)
    sandbox_kind: SandboxKind = field(init=False, default=SandboxKind.OPENSWARM_FIRECRACKER)
    # Guest isolation fields do not attest host jailer execution.
    security_acceptance: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        self.uses_custom_artifact_cache = (
            self.artifact_cache is not None or self.artifact_cache_dir is not None
        )
        if self.artifact_cache is None:
            cache_dir = (
                self.artifact_cache_dir
                if self.artifact_cache_dir is not None
                else self.rootfs_path.parent / "artifacts"
            )
            self.artifact_cache = ArtifactCache(cache_dir)

    def _artifact_specs(self) -> tuple[tuple[str, Path, bool, str], ...]:
        return (
            ("runner", self.runner_bin, True, f"runner-{self.runner_bin.name}"),
            ("kernel", self.kernel_path, False, f"kernel-{self.kernel_path.name}"),
            ("rootfs", self.rootfs_path, False, f"rootfs-{self.rootfs_path.name}"),
        )

    def pending_artifact_stage_mib(self) -> int:
        assert self.artifact_cache is not None
        return self.artifact_cache.pending_stage_mib(self._artifact_specs(), scope="oneshot")

    def is_available(self) -> bool:
        return all(
            p.is_file() for p in (self.runner_bin, self.kernel_path, self.rootfs_path)
        ) and os.access(self.runner_bin, os.X_OK)

    def _shape_key(self) -> tuple[object, ...]:
        base: tuple[object, ...] = ("oneshot", self.vcpus, self.mem_mib)
        return base if self.work_mib is None else (*base, "work_mib", self.work_mib)

    def environment_digest(self) -> str:
        return _digest(
            (self.runner_bin, self.kernel_path, self.rootfs_path),
            self._shape_key(),
            executable_indices=frozenset({0}),
        )

    @contextlib.contextmanager
    def pin_generation(self) -> Generator[PinnedArtifactGeneration]:
        """Pin immutable, daemon-owned artifact copies in the shared exec-capable cache."""
        assert self.artifact_cache is not None
        cached_gen, ordered_hashes = self.artifact_cache.pin(
            self._artifact_specs(),
            ("oneshot-artifacts-v2",),
            scope="oneshot",
        )
        if not _kernel_matches(cached_gen, self.kernel_path, self.kernel_sha256):
            self.artifact_cache.unpin(cached_gen.digest)
            raise RuntimeError("guest kernel is a symlink or differs from the expected SHA-256")
        env_digest = hashlib.sha256(
            json.dumps(
                [ordered_hashes, self._shape_key()],
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        pinned = PinnedArtifactGeneration(
            root=cached_gen.root,
            files=cached_gen.files,
            file_digests=cached_gen.file_digests,
            executable_roles=cached_gen.executable_roles,
            digest=env_digest,
        )
        try:
            yield pinned
        finally:
            self.artifact_cache.unpin(cached_gen.digest)

    def _exec_pinned_receipt(
        self, request: ExecutionRequest, pinned: PinnedArtifactGeneration
    ) -> RunReceipt:
        if not request.network_disabled:
            raise RuntimeError("isolated runner or images unavailable")
        if not request.command or not request.workdir.is_dir() or request.timeout_seconds <= 0:
            raise ValueError("invalid execution request")
        # The installed runner takes one shell program after --. It supports no NIC
        # configuration and no --network option. Do not leak host env to the guest.
        guest_env = [
            f"{k}={v}"
            for k, v in sorted(request.env.items())
            if k in ("LANG", "LC_ALL", "TZ") and scrub_credentials(v) == v
        ]
        cmd = shlex.join(("env", *guest_env, *request.command))
        argv = (
            pinned.files["runner"],
            "--json",
            "--kernel",
            pinned.files["kernel"],
            "--rootfs",
            pinned.files["rootfs"],
            "--workspace-dir",
            request.workdir.resolve(),
            "--vcpus",
            str(self.vcpus),
            "--mem-mib",
            str(self.mem_mib),
            *(("--work-mib", str(self.work_mib)) if self.work_mib is not None else ()),
            "--timeout",
            str(request.timeout_seconds),
            "--",
            cmd,
        )
        proc = _spawn_staged(
            lambda: subprocess.Popen(
                argv,
                cwd="/",
                env={"PATH": "/usr/sbin:/usr/bin:/sbin:/bin", "PYTHONSAFEPATH": "1"},
                start_new_session=True,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        )

        self.runner_started = True

        def terminate() -> None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)

        timer = threading.Timer(request.timeout_seconds + self.kill_grace_seconds, terminate)
        try:
            timer.start()
            assert proc.stdout is not None
            with proc.stdout:
                raw = proc.stdout.read(MAX_REPLY + 1)
            if len(raw) > MAX_REPLY:
                raise RuntimeError("runner reply too large")
            rc = proc.wait()
            if rc < 0:
                raise RuntimeError("runner terminated without a completed receipt")
            receipt = RunReceipt.model_validate_json(raw)
            if rc != (receipt.exit_code & 255):
                raise RuntimeError("runner status disagrees with receipt")
            pinned.verify_intact()
            return receipt
        finally:
            timer.cancel()
            terminate()
            proc.wait()
            timer.join()

    def run_receipt(
        self,
        request: ExecutionRequest,
        *,
        pinned: PinnedArtifactGeneration | None = None,
    ) -> RunReceipt:
        if not self.is_available() or not request.network_disabled:
            raise RuntimeError("isolated runner or images unavailable")
        if pinned is not None:
            return self._exec_pinned_receipt(request, pinned)
        with self.pin_generation() as local_pinned:
            return self._exec_pinned_receipt(request, local_pinned)

    def run_verified_receipt(self, request: ExecutionRequest) -> tuple[RunReceipt, str]:
        self.runner_started = False
        if not self.is_available() or not request.network_disabled:
            raise RuntimeError("isolated runner or images unavailable")
        with self.pin_generation() as pinned:
            receipt = self._exec_pinned_receipt(request, pinned)
            return receipt, pinned.digest

    def run(self, request: ExecutionRequest) -> ExecutionOutput:
        result, digest = self.run_verified_receipt(request)
        return ExecutionOutput(
            result.exit_code,
            scrub_credentials(result.stdout),
            scrub_credentials(result.stderr),
            result.total_ms / 1000,
            result.timed_out,
            self.sandbox_kind,
            False,
            None,
            digest,
            result.host_telemetry,
        )


class _UnixHTTP(http.client.HTTPConnection):
    def __init__(self, path: Path) -> None:
        super().__init__("localhost", timeout=120)
        self.path = path

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(120)
        self.sock.connect(str(self.path))


class _GatewayBridge:
    """Bounded stream relays to the configured inference service, never arbitrary ports."""

    def __init__(
        self,
        path: Path,
        destination: int,
        *,
        uid: int | None = None,
        gid: int | None = None,
    ) -> None:
        self.stop = threading.Event()
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.workers: list[threading.Thread] = []
        self.destination = destination
        try:
            self.listener.bind(str(path))
            if uid is not None and gid is not None:
                os.chown(path, uid, gid)
                os.chmod(path, 0o600)
            self.listener.listen(8)
            self.listener.settimeout(0.2)
            self.thread = threading.Thread(target=self._listen, daemon=True)
            self.thread.start()
        except BaseException:
            self.listener.close()
            raise

    def _listen(self) -> None:
        while not self.stop.is_set():
            try:
                conn, _ = self.listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            self.workers = [t for t in self.workers if t.is_alive()]
            if len(self.workers) >= 8:
                conn.close()
                continue
            t = threading.Thread(target=self._relay, args=(conn,), daemon=True)
            self.workers.append(t)
            t.start()

    def _relay(self, conn: socket.socket) -> None:
        with (
            conn,
            contextlib.suppress(OSError),
            socket.create_connection(("127.0.0.1", self.destination), timeout=2) as up,
        ):
            conn.settimeout(2)
            peers = {conn: up, up: conn}
            while peers and not self.stop.is_set():
                for src in select.select(list(peers), [], [], 0.2)[0]:
                    data = src.recv(65536)
                    if data:
                        peers[src].sendall(data)
                    else:
                        peers.pop(src).shutdown(socket.SHUT_WR)

    def close(self) -> None:
        self.stop.set()
        self.listener.close()
        self.thread.join()
        for worker in self.workers:
            worker.join()


def _format_ext4(argv: list[str], *, pass_fds: tuple[int, ...] = ()) -> None:
    with tempfile.TemporaryFile() as errors:
        done = subprocess.run(
            argv,
            pass_fds=pass_fds,
            check=False,
            timeout=120,
            stdout=subprocess.DEVNULL,
            stderr=errors,
        )
        if done.returncode:
            size = errors.seek(0, os.SEEK_END)
            errors.seek(max(0, size - _MAX_TOOL_STDERR_BYTES))
            tail = errors.read(_MAX_TOOL_STDERR_BYTES).decode(errors="replace").strip()
            raise HostToolError(done.returncode, argv, stderr=tail)


class FirecrackerAPIError(RuntimeError):
    """Definite HTTP rejection, as distinct from an unknown transport outcome."""


class FirecrackerInteractiveSession:
    """One jailed Firecracker VM. Device paths resolve inside the chroot root."""

    stage_mib: int = 0

    def __init__(
        self,
        vm_id: str,
        chroot_base: Path,
        firecracker: Path,
        kernel: Path,
        rootfs: Path,
        vcpus: int,
        mem_mib: int,
        base_sha: str | None,
        *,
        work_mib: int = 512,
        stage_mib: int = 0,
        jailer: Path | None = JAILER,
        jailer_uid: int = DEFAULT_JAILER_UID_BASE,
        jailer_gid: int = DEFAULT_JAILER_GID_BASE,
        parent_cgroup: str = DEFAULT_PARENT_CGROUP,
        cgroup_root: Path = DEFAULT_CGROUP_ROOT,
        launcher: Callable[[FirecrackerInteractiveSession], subprocess.Popen[bytes]] | None = None,
        exec_grace_seconds: float = 5.0,
        on_close: Callable[[bool], None] | None = None,
        record_path: Path | None = None,
        owner_id: str | None = None,
        namespace_root: Path | None = None,
        artifact_digest: str | None = None,
        snapshot_memory: bool = False,
    ) -> None:
        if type(stage_mib) is not int or (stage_mib != 0 and not 32 <= stage_mib <= 65536):
            raise ValueError("invalid stage_mib")
        if not _VM_ID_RE.fullmatch(vm_id):
            raise ValueError("invalid vm identifier")
        if not _CGROUP_NAME_RE.fullmatch(parent_cgroup):
            raise ValueError("invalid parent cgroup name")
        self.vm_id = vm_id
        self.guest_lock = threading.RLock()
        self.guest_fenced = False
        self.guest_sequence = 0
        self.thin_work = False
        self._thin_pool: DmThinPool | None = None
        self._thin = Handoff()
        self.chroot_base = chroot_base.resolve()
        self.firecracker = firecracker.resolve(strict=True)
        self.kernel = kernel.resolve(strict=True)
        self.rootfs = rootfs.resolve(strict=True)
        self.vcpus = vcpus
        self.mem_mib = mem_mib
        self.work_mib = work_mib
        self.stage_mib = stage_mib
        self.base_sha = base_sha
        self.jailer_uid = jailer_uid
        self.jailer_gid = jailer_gid
        self.pinned_cpu: int | None = None
        self.parent_cgroup = parent_cgroup
        self.cgroup_root = cgroup_root
        self._launcher = launcher
        self._exec_grace_seconds = exec_grace_seconds
        self.verified_files = _VerifiedFiles()
        self._links: dict[str, tuple[int, int]] = {}
        self._on_close = on_close
        self._record_path = record_path
        self._owner_id = owner_id
        self._namespace_root = namespace_root
        self.artifact_digest = artifact_digest

        if launcher is None:
            if jailer is None or not jailer.is_file() or not os.access(jailer, os.X_OK):
                raise RuntimeError("jailer binary unavailable")
            if jailer_uid <= 0 or jailer_gid <= 0 or jailer_uid == os.geteuid():
                raise RuntimeError("jailer uid must be unprivileged and distinct from daemon uid")
            self.jailer: Path | None = jailer.resolve(strict=True)
            self.jail_dir = self.chroot_base / self.firecracker.name / self.vm_id
            self.run_dir = self.jail_dir / "root"
            self.cgroup_dir: Path | None = self.cgroup_root / self.parent_cgroup / self.vm_id
            self.jailed = True
        else:
            self.jailer = None
            self.jail_dir = self.chroot_base / self.vm_id
            self.run_dir = self.jail_dir / "root"
            self.run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            self.cgroup_dir = None
            self.jailed = False

        # Unlike kernel vhost-vsock, each FC UDS has an independent CID namespace.
        self.guest_cid = 3
        self.guest_uid: int | None = None
        self.snapshot_memory = snapshot_memory
        self.restored_from_snapshot = False
        self.boot_ms = 0.0
        self._proc: subprocess.Popen[bytes] | None = None
        self._vmm_pid: int | None = None
        self._vmm_starttime: int | None = None
        self._bridge: _GatewayBridge | None = None
        self._closed = False
        self.teardown_clean = False
        self.cgroup_reclaimed = False
        self.pre_cgroup_exit = False
        self._cleanup_lock = threading.Lock()
        self._shutdown_clean = False
        self.recover_uid: Callable[[], None] | None = None

    @property
    def spawned(self) -> bool:
        return self._proc is not None

    @property
    def closed(self) -> bool:
        """Whether the one-shot close has been invoked, even if teardown was unclean."""
        return self._closed

    @property
    def telemetry_target(self) -> tuple[int, int, Path, Path, str, str] | None:
        pid, start, cg = self._vmm_pid, self._vmm_starttime, self.cgroup_dir
        root, parent = self.cgroup_root, self.parent_cgroup
        if (
            not self.jailed
            or self._closed
            or not pid
            or start is None
            or cg is None
            or not _validate_vm_cgroup_path(cg, root, parent, self.vm_id)
            or not _is_process_same(pid, start)
        ):
            return None
        return pid, start, cg, root, parent, self.vm_id

    def _persist_record(self) -> None:
        if self._record_path is None or self._owner_id is None or self._namespace_root is None:
            return
        record: dict[str, object] = {
            "version": 1,
            "owner_id": self._owner_id,
            "owner_pid": os.getpid(),
            "owner_starttime": _read_proc_starttime(os.getpid()),
            "vm_id": self.vm_id,
            "namespace_root": str(self._namespace_root),
            "jail_dir": str(self.jail_dir),
            "run_dir": str(self.run_dir),
            "cgroup_path": str(self.cgroup_dir) if self.cgroup_dir is not None else None,
            "jailer_uid": self.jailer_uid,
            "jailer_gid": self.jailer_gid,
            "vmm_pid": self._vmm_pid,
            "vmm_starttime": self._vmm_starttime,
        }
        _atomic_write_json(self._record_path, record, mode=0o600)

    def jailer_argv(self) -> list[str]:
        if self.jailer is None:
            raise RuntimeError("jailer is not configured")
        tmpfs_work_mib = (
            (self.work_mib + self.stage_mib)
            if not self.thin_work and is_memory_backed_fs(self.chroot_base)
            else 0
        )
        # Admission reserves mem_mib + mem_overhead_mib and budgets tmpfs snapshot
        # disk separately. Cache/restore memcgs can charge snapshot file pages
        # alongside guest RAM or private COW pages; this ceiling is not a reservation.
        guest_mib = self.mem_mib * (2 if self.snapshot_memory else 1)
        mem_limit_bytes = (guest_mib + tmpfs_work_mib + 512) * 1024 * 1024
        pids_limit = max(64, self.vcpus * 4 + 32)
        cpu_quota = self.vcpus * 100000
        return [
            str(self.jailer),
            "--id",
            self.vm_id,
            "--exec-file",
            str(self.firecracker),
            "--uid",
            str(self.jailer_uid),
            "--gid",
            str(self.jailer_gid),
            "--chroot-base-dir",
            str(self.chroot_base),
            "--cgroup-version",
            "2",
            "--parent-cgroup",
            self.parent_cgroup,
            "--cgroup",
            f"memory.max={mem_limit_bytes}",
            "--cgroup",
            f"pids.max={pids_limit}",
            "--cgroup",
            f"cpu.max={cpu_quota} 100000",
            *(
                ["--cgroup", f"cpuset.cpus={self.pinned_cpu}"]
                if self.pinned_cpu is not None
                else []
            ),
            "--new-pid-ns",
            "--",
            "--api-sock",
            "api.sock",
        ]

    def _read_vmm_pid(self) -> int | None:
        if self._vmm_pid is not None:
            return self._vmm_pid
        if self.cgroup_dir is not None:
            procs = _read_cgroup_procs(self.cgroup_dir)
            if procs:
                pid_file = self.run_dir / "firecracker.pid"
                candidate: int | None = None
                if pid_file.is_file() and not pid_file.is_symlink():
                    with contextlib.suppress(OSError, ValueError):
                        parsed = int(pid_file.read_text(encoding="utf-8").strip())
                        if parsed in procs:
                            candidate = parsed
                pid = candidate if candidate is not None else procs[0]
                self._vmm_pid = pid
                self._vmm_starttime = _read_proc_starttime(pid)
                self._persist_record()
                return pid
            return None
        if self._proc is not None and self._proc.pid > 1:
            self._vmm_pid = self._proc.pid
            self._vmm_starttime = _read_proc_starttime(self._proc.pid)
            self._persist_record()
            return self._vmm_pid
        return None

    def _is_alive(self) -> bool:
        if self.cgroup_dir is not None and self.cgroup_dir.exists():
            populated = _read_cgroup_populated(self.cgroup_dir)
            if populated is not None:
                if populated:
                    return True
                procs = _read_cgroup_procs(self.cgroup_dir)
                return procs is None or len(procs) > 0
            procs = _read_cgroup_procs(self.cgroup_dir)
            if procs is not None:
                return len(procs) > 0
            return True
        pid = self._read_vmm_pid()
        if pid is not None and self._vmm_starttime is not None:
            return _is_process_same(pid, self._vmm_starttime)
        if self._proc is not None:
            return self._proc.poll() is None
        return False

    def resident_mem_mib(self) -> int:
        """Return currently resident memory in MiB for this VM (0 if unknown)."""
        if self.cgroup_dir is not None and not self.cgroup_dir.is_symlink():
            mem_cur = self.cgroup_dir / "memory.current"
            if mem_cur.is_file() and not mem_cur.is_symlink():
                with contextlib.suppress(OSError, ValueError):
                    return int(mem_cur.read_text(encoding="utf-8").strip()) >> 20
        pid = self._vmm_pid
        if pid is not None and _is_process_same(pid, self._vmm_starttime):
            with contextlib.suppress(OSError, ValueError, IndexError):
                parts = Path(f"/proc/{pid}/statm").read_text(encoding="utf-8").split()
                rss_pages = int(parts[1])
                page_size = os.sysconf("SC_PAGE_SIZE")
                return (rss_pages * page_size) >> 20
        return 0

    def work_disk_allocated_mib(self) -> int:
        """Return actual allocated blocks in MiB for work.ext4 (0 if sparse/missing)."""
        disk = self.run_dir / "work.ext4"
        with contextlib.suppress(OSError):
            st = os.lstat(disk)
            if stat.S_ISREG(st.st_mode):
                return (st.st_blocks * 512) >> 20
        return 0

    def stage_readonly(self, src: Path, name: str, *, restore_only: bool = False) -> Path:
        jail_uid = self.jailer_uid if self.jailed else None
        fd, before = _open_trusted_artifact(src, jailer_uid=jail_uid)
        dst = self.run_dir / name
        try:
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            resolved_src = src.resolve(strict=True)
            try:
                self.verified_files.change_link(fd, lambda: os.link(resolved_src, dst), 1)
                self._links[name] = (before.st_dev, before.st_ino)
                dst_st = os.lstat(dst)
                if (dst_st.st_dev, dst_st.st_ino) != (before.st_dev, before.st_ino):
                    dst.unlink()
                    raise RuntimeError("artifact changed during hardlink staging")
            except OSError as exc:
                if exc.errno not in (errno.EXDEV, errno.EPERM, errno.EACCES):
                    raise
                if restore_only:
                    raise RestoreMiss("readonly copy requires full admission") from exc
                tmp = self.run_dir / f".{name}.{uuid.uuid4().hex[:8]}.tmp"
                _copy_fd_and_hash(fd, tmp, mode=0o444)
                try:
                    os.replace(tmp, dst)
                except BaseException:
                    with contextlib.suppress(OSError):
                        tmp.unlink()
                    raise
        finally:
            os.close(fd)
        return dst

    def stage_work_disk_private(self, snapshot_disk: Path) -> tuple[Path, str]:
        """Copy snapshot work disk into a daemon-private staging file and return (path, sha256)."""
        jail_uid = self.jailer_uid if self.jailed else None
        fd, before = _open_trusted_artifact(snapshot_disk, jailer_uid=jail_uid)
        staging = self.run_dir / f".work.ext4.{uuid.uuid4().hex[:8]}.staging"
        try:
            watched = self.verified_files.watch(Path(f"/proc/self/fd/{fd}"))
            cached = self.verified_files.lookup(before) if watched else None
            if cached is None:
                digest = _copy_fd_and_hash(fd, staging, mode=0o600)
            else:
                digest = cached
                dst = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                with os.fdopen(dst, "wb") as out, os.fdopen(fd, "rb", closefd=False) as source:
                    shutil.copyfileobj(source, out, length=_COPY_CHUNK_BYTES)
                    if out.tell() != before.st_size:
                        raise OSError("short snapshot copy")
                if self.verified_files.lookup(before) != cached:
                    raise RuntimeError("snapshot work disk invalidated during staging")
            after = os.fstat(fd)
            if _stat_identity(before) != _stat_identity(after):
                raise RuntimeError("snapshot work disk changed during staging")
            if watched:
                self.verified_files.remember(after, digest)
            return staging, digest
        except BaseException:
            with contextlib.suppress(OSError):
                staging.unlink()
            raise
        finally:
            os.close(fd)

    def handoff_work_disk(self, staging_path: Path) -> Path:
        """Promote verified work disk staging file and grant jailer access only after verification."""
        disk = self.run_dir / "work.ext4"
        os.replace(staging_path, disk)
        if self.jailed:
            os.chown(disk, self.jailer_uid, self.jailer_gid)
            os.chmod(disk, 0o600)
        return disk

    def stage_work_disk_thin(self, pool: DmThinPool, base: int) -> Path:
        """Opt in after jail creation, instead of copy staging, before boot.

        One owner calls stage, allow, boot and close one after another. A failed stage is
        final: the session then refuses to boot and can only be closed.
        """
        if not self.jailed or self._closed:
            raise RuntimeError("thin disk requires a fresh jail")
        self._thin = staging = advance(self._thin, "stage")
        target = self.run_dir / "work.ext4"
        disk = pool.snapshot(base, self.vm_id, target, self.jailer_uid, self.jailer_gid)
        try:
            self._thin_pool, self._thin = pool, advance(staging, "bind", disk)
        except BaseException:
            # The pool holds an active snapshot that close() would not know about.
            pool.enqueue_retirement(disk)
            raise
        return target

    @staticmethod
    def validate_thin_policy() -> None:
        for path in (*reversed(THIN_POLICY.parents), THIN_POLICY):
            info = path.lstat()
            valid = (
                stat.S_ISDIR(info.st_mode)
                if path != THIN_POLICY
                else (stat.S_ISREG(info.st_mode) and os.access(path, os.X_OK))
            )
            if not valid or info.st_uid != 0 or info.st_mode & 0o022:
                raise RuntimeError("untrusted thin device policy path")

    def allow_thin_disk(self, disk: Path) -> None:
        allowed = advance(self._thin, "allow")
        if disk != self.run_dir / "work.ext4":
            raise RuntimeError("thin device policy is limited to this session's work disk")
        cg = self.cgroup_dir
        if (
            cg is None
            or not _validate_vm_cgroup_path(cg, self.cgroup_root, self.parent_cgroup, self.vm_id)
            or self._vmm_pid is None
            or self._vmm_pid not in (_read_cgroup_procs(cg) or [])
        ):
            raise RuntimeError("thin disk requires verified VMM cgroup")
        entry = disk.lstat()
        if not stat.S_ISBLK(entry.st_mode):
            raise RuntimeError("thin device missing")
        self.validate_thin_policy()
        dev = entry.st_rdev
        subprocess.run(
            [str(THIN_POLICY), str(cg), str(os.major(dev)), str(os.minor(dev))],
            check=True,
            timeout=10,
        )
        self._thin = allowed

    def populate_thin_workspace(self, workspace: Path, *, timeout_s: float = 300) -> None:
        # Never mount guest filesystems on the host. Stream a bounded chunk per
        # RPC and unpack as the guest user before publishing the session.
        deadline = time.monotonic() + timeout_s

        def remaining() -> float:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("thin workspace transfer deadline")
            return left

        transferred = 0
        archive = f"/tmp/.stage-{uuid.uuid4().hex}"
        with subprocess.Popen(
            ["tar", "-czf", "-", "-C", str(workspace), "."],
            stdout=subprocess.PIPE,
            env={"PATH": os.defpath},
            start_new_session=True,
        ) as proc:
            assert proc.stdout is not None
            try:
                while True:
                    if not select.select([proc.stdout], [], [], remaining())[0]:
                        raise TimeoutError("thin workspace transfer deadline")
                    chunk = os.read(proc.stdout.fileno(), 32768)
                    if not chunk:
                        break
                    transferred += len(chunk)
                    if transferred > 8 << 20:
                        raise RuntimeError("thin workspace transfer exceeds overlay limit")
                    data = base64.b64encode(chunk).decode("ascii")
                    if self.exec(
                        f"echo {data} | base64 -d >> {archive}", rpc_limit=remaining()
                    ).exit_code:
                        raise RuntimeError("thin workspace transfer failed")
                if (
                    proc.wait(timeout=remaining())
                    or self.exec(
                        f"tar -xzf {archive} && rm {archive}", rpc_limit=remaining()
                    ).exit_code
                ):
                    raise RuntimeError("thin workspace unpack failed")
                remaining()
            except BaseException:
                if proc.returncode is None:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(proc.pid, signal.SIGKILL)
                if transferred:
                    with contextlib.suppress(Exception):
                        self.exec(f"rm -f {archive}", rpc_limit=2)
                raise

    def prepare_stage_disk(self) -> None:
        # Format only the exclusively created inode. The VM run directory owns
        # its lifetime, including failed boots.
        if not self.jailed or type(self.stage_mib) is not int or not 32 <= self.stage_mib <= 65536:
            raise ValueError("invalid jailed stage disk")
        fd = os.open(
            str(self.run_dir / "stage.ext4"),
            os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
        )
        try:
            os.fchmod(fd, 0o600)
            os.ftruncate(fd, self.stage_mib << 20)
            _format_ext4(
                [_host_tool("mke2fs"), "-q", "-F", "-t", "ext4", f"/proc/self/fd/{fd}"],
                pass_fds=(fd,),
            )
            os.fchown(fd, self.jailer_uid, self.jailer_gid)
        finally:
            os.close(fd)

    def prepare_work_disk(self, snapshot_disk: Path | None, workspace: Path | None) -> Path:
        if snapshot_disk is not None:
            staging, _ = self.stage_work_disk_private(snapshot_disk)
            return self.handoff_work_disk(staging)
        disk = self.run_dir / "work.ext4"
        with tempfile.TemporaryDirectory(dir=self.chroot_base, prefix="workpack-") as tmp:
            repo = Path(tmp) / "repo"
            if workspace:
                shutil.copytree(workspace, repo, symlinks=True, copy_function=_copy_regular_file)
            else:
                repo.mkdir()
            # -d preserves the packing tree's ownership. The golden guest init recursively
            # chowns /work/repo to 1000:1000 before starting vsockd. The jailer chown
            # below grants access to the disk file only, not to the Git index inside it.
            argv = [
                _host_tool("mke2fs"),
                "-q",
                "-t",
                "ext4",
                "-b",
                "4096",
                "-O",
                "^has_journal",
                "-d",
                tmp,
                str(disk),
                f"{self.work_mib}M",
            ]
            _format_ext4(argv)
        if self.jailed:
            os.chown(disk, self.jailer_uid, self.jailer_gid)
            os.chmod(disk, 0o600)
        return disk

    def api(self, method: str, path: str, payload: dict[str, object]) -> None:
        with contextlib.closing(_UnixHTTP(self.run_dir / "api.sock")) as api:
            api.request(method, path, json.dumps(payload), {"Content-Type": "application/json"})
            with api.getresponse() as response:
                if response.status != 204:
                    raise FirecrackerAPIError(
                        f"Firecracker {method} {path}: HTTP {response.status}"
                    )

    def vm_config(self) -> object:
        """Return the configuration the VMM reports, for isolation checks."""
        limit = 64 * 1024
        with contextlib.closing(_UnixHTTP(self.run_dir / "api.sock")) as api:
            api.request("GET", "/vm/config")
            with api.getresponse() as response:
                raw = response.read(limit + 1)
                if response.status != 200 or len(raw) > limit:
                    raise RuntimeError("VM configuration unavailable")
        config: object = json.loads(raw)
        return config

    def _rpc(self, request: dict[str, object], timeout: float) -> bytes:
        with self.guest_lock:
            if self.guest_fenced:
                raise GuestTransportError("guest fenced")
            self.guest_sequence += 1
            return self._exchange(request, timeout, control=False)

    def vsock_exchange(self, request: dict[str, object], timeout: float, *, control: bool) -> bytes:
        """One fresh connection for a barrier action, never an arbitrary command."""
        allowed = (
            ("idle_barrier", "hold_barrier", "set_clock", "barrier_clock", "reseed_crng", "rebind")
            if control
            else ("bridge_probe",)
        )
        if request.get("action") not in allowed:
            raise ValueError("invalid hibernation action")
        with self.guest_lock:
            return self._exchange(request, timeout, control=control)

    def _exchange(self, request: dict[str, object], timeout: float, *, control: bool) -> bytes:
        data = json.dumps(request).encode() + b"\n"
        if len(data) > 65536:
            raise ValueError("guest request too large")
        # Outside the try block, which would turn it into a transport error worth retrying.
        validate_socket_path(self.run_dir / "vsock.sock")
        timed_out = threading.Event()
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                sock.settimeout(timeout)
                sock.connect(str(self.run_dir / "vsock.sock"))

                def cutoff() -> None:
                    timed_out.set()
                    with contextlib.suppress(OSError):
                        sock.shutdown(socket.SHUT_RDWR)

                timer = threading.Timer(timeout, cutoff)
                timer.start()
                try:
                    with sock.makefile("rb") as f:
                        sock.sendall(b"CONNECT 5001\n" if control else b"CONNECT 5000\n")
                        handshake = f.readline(64)
                        if timed_out.is_set():
                            raise GuestTimeoutError("guest command timed out")
                        if not re.fullmatch(rb"OK [0-9]+\n", handshake):
                            raise GuestTransportError("vsock handshake failed")
                        sock.sendall(data)
                        raw = f.readline(MAX_REPLY + 1)
                        if timed_out.is_set():
                            raise GuestTimeoutError("guest command timed out")
                        if len(raw) > MAX_REPLY or not raw.endswith(b"\n"):
                            raise GuestTransportError("oversized or truncated guest reply")
                        return raw
                finally:
                    timer.cancel()
                    timer.join()
        except TimeoutError as exc:
            raise GuestTimeoutError("guest command timed out") from exc
        except OSError as exc:
            if timed_out.is_set():
                raise GuestTimeoutError("guest command timed out") from exc
            raise GuestTransportError("guest vsock transport error") from exc

    def exec(
        self,
        cmd: str,
        cwd: str = "/work/repo",
        timeout_s: int = 120,
        *,
        rpc_limit: float | None = None,
    ) -> CommandResult:
        try:
            raw = self._rpc(
                {"cmd": cmd, "cwd": cwd, "timeout": timeout_s},
                min(
                    timeout_s + self._exec_grace_seconds,
                    rpc_limit if rpc_limit is not None else float("inf"),
                ),
            )
        except GuestTimeoutError:
            self.close()
            raise
        try:
            return CommandResult.model_validate_json(raw)
        except ValidationError as exc:
            raise GuestTransportError("invalid guest command reply") from exc

    def reseed_entropy(self) -> None:
        """Require a privileged guest CRNG reseed (RNDADDENTROPY + RNDRESEEDCRNG) after restore.

        Unprivileged /dev/urandom writes do not guarantee an immediate kernel CRNG reseed
        and are never accepted as a fallback.
        """
        seed_hex = os.urandom(64).hex()
        nonce = os.urandom(16).hex()
        try:
            raw = self._rpc(
                {"action": "reseed_crng", "seed_hex": seed_hex, "nonce": nonce},
                5.0,
            )
            reply = _CrngReseedReply.model_validate_json(raw)
        except (
            GuestTransportError,
            GuestTimeoutError,
            ValidationError,
            ValueError,
            OSError,
        ) as exc:
            raise RuntimeError("privileged guest CRNG reseed failed") from exc
        if not hmac.compare_digest(reply.nonce, nonce):
            raise RuntimeError("privileged guest CRNG reseed nonce mismatch")

    def git_diff(self) -> dict[str, object]:
        base = shlex.quote(self.base_sha) if self.base_sha else "$(git mktree </dev/null)"
        # A disposable index includes untracked files without staging user work.
        prefix = (
            'set -eu; idx=$(mktemp -d); trap \'rm -rf "$idx"\' EXIT; export GIT_INDEX_FILE="$idx/index"; git read-tree '
            + base
            + "; git add -A -- .; git diff --cached --no-ext-diff --no-textconv --no-renames "
        )

        def diff(options: str) -> str:
            result = self.exec(prefix + options + " " + base + " -- .")
            if result.exit_code:
                raise RuntimeError("guest git diff failed")
            return result.stdout

        return {
            "diff": diff("--binary"),
            "changed_files": list(filter(None, diff("--name-only -z").split("\0"))),
            "base_sha": self.base_sha,
        }

    def launch(self) -> None:
        # The longest socket path the host connects to. Check it before anything starts.
        validate_socket_path(self.run_dir / "vsock.sock")
        self._persist_record()
        cg = self.cgroup_dir
        seen = cg is not None and os.path.lexists(cg)
        if self._launcher is not None:
            self._proc = self._launcher(self)
        else:
            argv = self.jailer_argv()
            self._proc = _spawn_staged(
                lambda: subprocess.Popen(
                    argv,
                    cwd="/",
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    env={"PATH": os.defpath},
                )
            )
        end = time.monotonic() + 5
        while not (self.run_dir / "api.sock").is_socket():
            status = self._proc.poll()
            seen = seen or os.path.lexists(self.run_dir / "firecracker.pid")
            if cg is not None:
                try:
                    cg.lstat()
                except FileNotFoundError:
                    pass
                else:
                    seen = True
            if status is not None:
                if self.jailed and self._proc.returncode == 0:
                    pid = self._read_vmm_pid()
                    if pid is not None and not self._is_alive():
                        raise RuntimeError("Firecracker API unavailable")
                else:
                    self.pre_cgroup_exit = bool(
                        cg is not None and status != 0 and not seen and self._vmm_pid is None
                    )
                    raise RuntimeError("Firecracker API unavailable")
            if time.monotonic() >= end:
                raise RuntimeError("Firecracker API unavailable")
            time.sleep(0.02)
        pid = self._read_vmm_pid()
        if self.pinned_cpu is not None and (
            self.cgroup_dir is None
            or pid is None
            or pid not in (_read_cgroup_procs(self.cgroup_dir) or [])
            or (self.cgroup_dir / "cpuset.cpus.effective").read_text().strip()
            != str(self.pinned_cpu)
            or os.sched_getaffinity(pid) != {self.pinned_cpu}
        ):
            raise RuntimeError("witness cpuset not enforced")
        self._persist_record()

    def load_private_paused(self, *, track_dirty_pages: bool = False) -> None:
        """Load an already verified, complete private image into a fresh jail.

        The caller owns the work disk, mapping lease and subsequent readiness barrier.
        No resume or fallback to a cached pristine generation here.
        """
        if self.pinned_cpu is not None:
            raise RuntimeError("private restore unavailable for pinned witnesses")
        self.api(
            "PUT",
            "/snapshot/load",
            {
                "snapshot_path": "vmstate",
                "mem_backend": {"backend_type": "File", "backend_path": "mem"},
                "vsock_override": {"uds_path": "vsock.sock"},
                "resume_vm": False,
                "track_dirty_pages": track_dirty_pages,
            },
        )
        self.restored_from_snapshot = True

    def boot(self, *, track_dirty_pages: bool = False) -> None:
        # Refuse a thin disk whose device policy is not attached. For a thin disk this is
        # a one-shot intent: after a failed boot the session can only be closed.
        self._thin = advance(getattr(self, "_thin", Handoff()), "boot")
        self.stage_readonly(self.kernel, "vmlinux")
        self.stage_readonly(self.rootfs, "rootfs.ext4")
        self.api(
            "PUT",
            "/machine-config",
            {
                "vcpu_count": self.vcpus,
                "mem_size_mib": self.mem_mib,
                "smt": False,
                **({"track_dirty_pages": True} if track_dirty_pages else {}),
            },
        )
        self.api(
            "PUT",
            "/boot-source",
            {
                "kernel_image_path": "vmlinux",
                "boot_args": "console=ttyS0 reboot=k panic=1 pci=off ro quiet init=/sbin/swarm-guest-init swarm.mode=vsockd",
            },
        )
        drives = [("rootfs", "rootfs.ext4", True), ("work", "work.ext4", False)]
        if getattr(self, "stage_mib", 0):
            drives.append(("stage", "stage.ext4", False))
        for name, path, root in drives:
            self.api(
                "PUT",
                "/drives/" + name,
                {
                    "drive_id": name,
                    "path_on_host": path,
                    "is_root_device": root,
                    "is_read_only": root,
                },
            )
        self.api("PUT", "/vsock", {"guest_cid": self.guest_cid, "uds_path": "vsock.sock"})
        self.api("PUT", "/actions", {"action_type": "InstanceStart"})

    def ready(self, *, reseed: bool = False) -> None:
        end = time.monotonic() + 60
        ready_ok = False
        while self._is_alive() and time.monotonic() < end:
            try:
                raw = self._rpc(
                    {
                        "cmd": 'test "$(id -u)" = 1000 && grep -q "^/dev/vdb /work ext4 " /proc/mounts && sync'
                        + (
                            ' && grep -q "^/dev/vdc /srv/commit-benchmark-stage ext4 rw," /proc/mounts && test -w /srv/commit-benchmark-stage'
                            if getattr(self, "stage_mib", 0)
                            else ""
                        ),
                        "cwd": "/work/repo",
                        "timeout": 2,
                    },
                    4.0,
                )
                result = CommandResult.model_validate_json(raw)
                if result.exit_code or (result.guest_uid is not None and result.guest_uid != 1000):
                    raise RuntimeError("guest uid or work drive check failed")
                self.guest_uid = result.guest_uid
                ready_ok = True
                break
            except (OSError, ValueError, GuestTransportError, GuestTimeoutError) as exc:
                # No retry can shorten the socket path.
                if isinstance(exc, OSError) and exc.errno == errno.ENAMETOOLONG:
                    raise
                time.sleep(0.05)
        if not ready_ok:
            raise RuntimeError("vsock guest unavailable")
        if reseed or self.restored_from_snapshot:
            self.reseed_entropy()

    @property
    def has_gateway(self) -> bool:
        return self._bridge is not None

    def bridge(self, port: int, destination: int) -> None:
        with self.guest_lock:
            if self.guest_fenced or self.closed:
                raise GuestTransportError("guest fenced")
            uid = self.jailer_uid if self.jailed else None
            gid = self.jailer_gid if self.jailed else None
            self._bridge = _GatewayBridge(
                self.run_dir / f"vsock.sock_{port}", destination, uid=uid, gid=gid
            )

    def _try_shutdown(self) -> bool:
        if not self.guest_lock.acquire(blocking=False):
            return False
        try:
            with contextlib.suppress(OSError, ValueError, RuntimeError):
                self._exchange({"action": "shutdown"}, 0.5, control=False)
            return True
        finally:
            self.guest_lock.release()

    def close(self) -> None:
        if self._closed:
            if not self.teardown_clean and self.cleanup_ready():
                self.finish_cleanup()
            return
        self.guest_fenced = True
        self._closed = True
        clean = True
        try:
            if self._bridge:
                self._bridge.close()
                self._bridge = None
        finally:
            try:
                if self.cgroup_dir is not None:
                    if (
                        self.cgroup_dir.exists()
                        and not _is_cgroup_empty(self.cgroup_dir)
                        and self._try_shutdown()
                    ):
                        deadline = time.monotonic() + 0.5
                        while not _is_cgroup_empty(self.cgroup_dir) and time.monotonic() < deadline:
                            time.sleep(0.02)
                    if (
                        self.cgroup_dir.exists()
                        and not _is_cgroup_empty(self.cgroup_dir)
                        and not self._kill_vmm()
                    ):
                        clean = False
                    if self._proc is not None:
                        if clean:
                            with contextlib.suppress(OSError, subprocess.SubprocessError):
                                self._proc.wait(timeout=1.0)
                        else:
                            with contextlib.suppress(OSError, subprocess.SubprocessError):
                                self._proc.poll()
                else:
                    if self._is_alive() and self._try_shutdown():
                        deadline = time.monotonic() + 0.5
                        while self._is_alive() and time.monotonic() < deadline:
                            time.sleep(0.02)
                    if self._is_alive() and not self._kill_vmm():
                        clean = False
                    if self._proc is not None and self._proc.poll() is None:
                        self._proc.terminate()
                        try:
                            self._proc.wait(timeout=1.0)
                        except subprocess.TimeoutExpired:
                            self._proc.kill()
                            try:
                                self._proc.wait(timeout=1.0)
                            except subprocess.TimeoutExpired:
                                clean = False
                    elif self._proc is not None:
                        with contextlib.suppress(OSError, subprocess.SubprocessError):
                            self._proc.wait(timeout=0.2)
            except BaseException:
                clean = False
                raise
            finally:
                try:
                    if self.cgroup_dir is not None:
                        cg = self.cgroup_dir
                        if (
                            self.cgroup_reclaimed
                            or self.pre_cgroup_exit
                            or (self._proc is None and not cg.exists())
                        ):
                            clean = clean and not cg.exists()
                        elif (
                            # After an unclean stop, keep cg as evidence for the UID sweep.
                            clean
                            and _read_cgroup_populated(cg) is False
                            and _remove_empty_cgroup(cg, strict=True)
                            and not cg.exists()
                        ):
                            self.cgroup_reclaimed = True
                        else:
                            clean = False
                except OSError:
                    clean = False
                self._thin = advance(self._thin, "close" if clean else "abandon")
                disk = retirement(self._thin)
                if self._thin_pool is not None and disk is not None:
                    self._thin_pool.enqueue_retirement(disk)
                if clean:
                    self._shutdown_clean = True
                    self.finish_cleanup()
                elif self._on_close is not None:
                    release, self._on_close = self._on_close, None
                    release(False)

    def cleanup_ready(self) -> bool:
        if self.cgroup_dir is None:
            return self._shutdown_clean
        return not self.cgroup_dir.exists() and (
            self._shutdown_clean or self.cgroup_reclaimed or self.pre_cgroup_exit
        )

    def finish_cleanup(self) -> None:
        """Release leases once safe, independently of retryable filesystem work."""
        with self._cleanup_lock:
            if self.teardown_clean:
                return
            if not self.cleanup_ready():
                raise RuntimeError("unreclaimed jail")
            try:
                with contextlib.suppress(FileNotFoundError):
                    self._unlink_staged()
                with contextlib.suppress(FileNotFoundError):
                    shutil.rmtree(self.jail_dir)
                if self._record_path is not None:
                    self._record_path.unlink(missing_ok=True)
            except OSError:
                # The pool retains failed work even when create() cannot return a VM.
                pass
            else:
                self.teardown_clean = True
            release, self._on_close = self._on_close, None
            recover, self.recover_uid = self.recover_uid, None
            if release is not None:
                release(True)
            elif recover is not None:
                recover()

    def _unlink_staged(self) -> None:
        directory = os.open(self.run_dir, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
        try:
            for name, expected in self._links.items():
                with contextlib.suppress(OSError):
                    fd = os.open(
                        name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory
                    )
                    try:
                        st = os.fstat(fd)
                        if (st.st_dev, st.st_ino) == expected:
                            self.verified_files.change_link(
                                fd, lambda name=name: os.unlink(name, dir_fd=directory), -1
                            )
                    finally:
                        os.close(fd)
        finally:
            os.close(directory)

    def _kill_vmm(self) -> bool:
        if self.jailed or self.cgroup_dir is not None:
            if self.cgroup_dir is None or not _validate_vm_cgroup_path(
                self.cgroup_dir, self.cgroup_root, self.parent_cgroup, self.vm_id
            ):
                return False
            return _kill_cgroup(self.cgroup_dir)
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                try:
                    self._proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    return False
        return not self._is_alive()


@dataclass(frozen=True)
class _SnapshotPin:
    key: str
    generation_id: str
    path: Path


class FirecrackerSnapshotPool:
    def __init__(
        self,
        ramdisk: Path = RAMDISK,
        firecracker_bin: Path = FIRECRACKER,
        kernel_path: Path = KERNEL,
        rootfs_path: Path = ROOTFS,
        gateway_port: int = 18900,
        max_cached: int = 4,
        *,
        kernel_sha256: str | None = None,
        jailer_bin: Path | None = JAILER,
        jailer_uid_base: int = DEFAULT_JAILER_UID_BASE,
        jailer_gid_base: int = DEFAULT_JAILER_GID_BASE,
        uid_pool_size: int = 256,
        parent_cgroup: str = DEFAULT_PARENT_CGROUP,
        cgroup_root: Path = DEFAULT_CGROUP_ROOT,
        lock_dir: Path | None = None,
        launcher: Callable[[FirecrackerInteractiveSession], subprocess.Popen[bytes]] | None = None,
        exec_grace_seconds: float = 5.0,
    ) -> None:
        if not _CGROUP_NAME_RE.fullmatch(parent_cgroup):
            raise ValueError("invalid parent cgroup name")
        if uid_pool_size < 1:
            raise ValueError("uid_pool_size must be at least 1")
        self.ramdisk = ramdisk.resolve()
        self.snapshots = self.ramdisk / "snapshots"
        self.records = self.ramdisk / "records"
        self.artifacts_dir = self.ramdisk / "artifacts"
        self.artifact_cache = ArtifactCache(self.artifacts_dir)
        self.firecracker = firecracker_bin
        self.kernel = kernel_path
        self.kernel_sha256 = kernel_sha256
        self.rootfs = rootfs_path
        self.gateway_port = gateway_port
        self.max_cached = max_cached
        self.jailer = jailer_bin
        self.jailer_uid_base = jailer_uid_base
        self.jailer_gid_base = jailer_gid_base
        self.uid_pool_size = uid_pool_size
        self.parent_cgroup = parent_cgroup
        self.cgroup_root = cgroup_root
        if lock_dir is not None:
            self.lock_dir = lock_dir.resolve()
        elif os.geteuid() == 0:
            self.lock_dir = Path("/run/swarmlab-fc")
        else:
            self.lock_dir = Path(tempfile.gettempdir()) / f"swarmlab-fc-{os.geteuid()}"
        self._launcher = launcher
        self._exec_grace_seconds = exec_grace_seconds
        self.owner_id = uuid.uuid4().hex
        self.lock = threading.Lock()
        self._used_uids: set[int] = set()
        self._quarantined_vms: dict[int, FirecrackerInteractiveSession] = {}
        self._cleanup_pending: set[FirecrackerInteractiveSession] = set()
        self._pending_cleanup_pins: dict[FirecrackerInteractiveSession, int] = {}
        self._quarantined_uids: dict[int, Path | None] = {}
        self._dirty_pins: dict[int, frozenset[int]] = {}
        self._swept_pins: set[int] = set()
        self._pinned_snapshot_gens: dict[tuple[str, str], int] = {}
        self._deferred_delete_gens: set[tuple[str, str]] = set()
        self._inflight_snapshots: dict[str, threading.Event] = {}
        # Scratch claims, consulted by sweep_scratch while this daemon is serving.
        self._live_vms: set[str] = set()
        self._creating = 0
        self._staging: set[Path] = set()
        self._namespace_lock_fd: int | None = None
        self._cgroup_lock_fd: int | None = None
        self._uid_lease_fd: int | None = None
        self._uid_lease_path: Path | None = None

    @staticmethod
    def _open_lock_file(path: Path) -> int:
        fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise RuntimeError("namespace lock path must be a regular file")
            if st.st_uid not in _trusted_uids():
                raise RuntimeError("namespace lock file owner not permitted")
            return fd
        except BaseException:
            os.close(fd)
            raise

    @staticmethod
    def _write_lock_payload(fd: int, payload: dict[str, object]) -> None:
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        view = memoryview(raw)
        written = 0
        while written < len(view):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError("short write on lock file")
            written += n
        os.fchmod(fd, 0o600)
        os.fsync(fd)

    @staticmethod
    def _ranges_overlap(start_a: int, size_a: int, start_b: int, size_b: int) -> bool:
        return start_a < (start_b + size_b) and start_b < (start_a + size_a)

    def acquire_namespace_lock(self) -> None:
        """Exclusively lock ramdisk, parent_cgroup, and UID/GID range before serving."""
        with self.lock:
            if self._namespace_lock_fd is not None:
                return
            self.ramdisk.mkdir(mode=0o755, parents=True, exist_ok=True)
            ramdisk_fd: int | None = None
            cg_fd: int | None = None
            lease_fd: int | None = None
            lease_path: Path | None = None
            owner_meta: dict[str, object] = {
                "owner_id": self.owner_id,
                "pid": os.getpid(),
                "starttime": _read_proc_starttime(os.getpid()),
                "ramdisk": str(self.ramdisk),
                "parent_cgroup": self.parent_cgroup,
                "uid_base": self.jailer_uid_base,
                "gid_base": self.jailer_gid_base,
                "uid_pool_size": self.uid_pool_size,
            }
            try:
                ramdisk_fd = self._open_lock_file(self.ramdisk / ".namespace.lock")
                try:
                    fcntl.flock(ramdisk_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise RuntimeError("worker namespace is locked by another live daemon") from exc
                self._write_lock_payload(ramdisk_fd, owner_meta)

                _ensure_private_dir(self.lock_dir, label="host namespace lock directory")
                cg_fd = self._open_lock_file(self.lock_dir / f"cgroup-{self.parent_cgroup}.lock")
                try:
                    fcntl.flock(cg_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise RuntimeError("parent cgroup is locked by another live daemon") from exc
                self._write_lock_payload(cg_fd, owner_meta)

                reg_fd = self._open_lock_file(self.lock_dir / ".uid-registry.lock")
                try:
                    fcntl.flock(reg_fd, fcntl.LOCK_EX)
                    for entry in list(self.lock_dir.iterdir()):
                        if (
                            entry.is_symlink()
                            or not entry.name.startswith("uid-lease-")
                            or not entry.name.endswith(".lock")
                        ):
                            continue
                        try:
                            other_fd = os.open(entry, os.O_RDWR | os.O_NOFOLLOW)
                        except FileNotFoundError:
                            continue
                        except OSError as exc:
                            raise RuntimeError(
                                "unreadable uid lease in host namespace lock directory"
                            ) from exc
                        try:
                            other_st = os.fstat(other_fd)
                            if (
                                not stat.S_ISREG(other_st.st_mode)
                                or other_st.st_uid not in _trusted_uids()
                            ):
                                raise RuntimeError(
                                    "invalid uid lease in host namespace lock directory"
                                )
                            try:
                                fcntl.flock(other_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            except BlockingIOError:
                                os.lseek(other_fd, 0, os.SEEK_SET)
                                raw = os.read(other_fd, 65536)
                                try:
                                    info_obj: object = json.loads(raw.decode("utf-8"))
                                except (OSError, ValueError, UnicodeDecodeError) as exc:
                                    raise RuntimeError(
                                        "corrupt live uid lease in host namespace lock directory"
                                    ) from exc
                                if not isinstance(info_obj, dict):
                                    raise RuntimeError(
                                        "corrupt live uid lease in host namespace lock directory"
                                    ) from None
                                info = cast(dict[str, object], info_obj)
                                o_uid = info.get("uid_base")
                                o_gid = info.get("gid_base")
                                o_size = info.get("uid_pool_size")
                                o_cg = info.get("parent_cgroup")
                                if (
                                    not isinstance(o_uid, int)
                                    or not isinstance(o_gid, int)
                                    or not isinstance(o_size, int)
                                    or o_size < 1
                                ):
                                    raise RuntimeError(
                                        "corrupt live uid lease in host namespace lock directory"
                                    ) from None
                                if (
                                    o_cg == self.parent_cgroup
                                    or self._ranges_overlap(
                                        self.jailer_uid_base, self.uid_pool_size, o_uid, o_size
                                    )
                                    or self._ranges_overlap(
                                        self.jailer_gid_base, self.uid_pool_size, o_gid, o_size
                                    )
                                ):
                                    raise RuntimeError(
                                        "jailer uid range or parent cgroup overlaps another live daemon"
                                    ) from None
                            else:
                                # Lease is unlocked: previous owner exited or crashed.
                                with contextlib.suppress(OSError):
                                    entry.unlink()
                                with contextlib.suppress(OSError):
                                    fcntl.flock(other_fd, fcntl.LOCK_UN)
                        finally:
                            os.close(other_fd)

                    lease_path = self.lock_dir / f"uid-lease-{self.owner_id}.lock"
                    lease_fd = self._open_lock_file(lease_path)
                    try:
                        fcntl.flock(lease_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError as exc:
                        raise RuntimeError("uid lease contention during startup") from exc
                    self._write_lock_payload(lease_fd, owner_meta)
                finally:
                    with contextlib.suppress(OSError):
                        fcntl.flock(reg_fd, fcntl.LOCK_UN)
                    os.close(reg_fd)

                self._namespace_lock_fd = ramdisk_fd
                self._cgroup_lock_fd = cg_fd
                self._uid_lease_fd = lease_fd
                self._uid_lease_path = lease_path
            except BaseException:
                if lease_path is not None:
                    with contextlib.suppress(OSError):
                        lease_path.unlink()
                for fd in (lease_fd, cg_fd, ramdisk_fd):
                    if fd is not None:
                        with contextlib.suppress(OSError):
                            fcntl.flock(fd, fcntl.LOCK_UN)
                        with contextlib.suppress(OSError):
                            os.close(fd)
                raise

    def release_namespace_lock(self) -> None:
        with self.lock:
            ramdisk_fd = self._namespace_lock_fd
            cg_fd = self._cgroup_lock_fd
            lease_fd = self._uid_lease_fd
            lease_path = self._uid_lease_path
            self._namespace_lock_fd = None
            self._cgroup_lock_fd = None
            self._uid_lease_fd = None
            self._uid_lease_path = None
        if lease_path is not None:
            reg_fd: int | None = None
            try:
                reg_fd = self._open_lock_file(self.lock_dir / ".uid-registry.lock")
                fcntl.flock(reg_fd, fcntl.LOCK_EX)
                with contextlib.suppress(OSError):
                    lease_path.unlink()
            except OSError:
                with contextlib.suppress(OSError):
                    lease_path.unlink()
            finally:
                if reg_fd is not None:
                    with contextlib.suppress(OSError):
                        fcntl.flock(reg_fd, fcntl.LOCK_UN)
                    with contextlib.suppress(OSError):
                        os.close(reg_fd)
        for fd in (lease_fd, cg_fd, ramdisk_fd):
            if fd is not None:
                with contextlib.suppress(OSError):
                    fcntl.flock(fd, fcntl.LOCK_UN)
                with contextlib.suppress(OSError):
                    os.close(fd)

    def close(self) -> None:
        self.artifact_cache.close()
        self.release_namespace_lock()

    def _sweep_pins_locked(self, released: frozenset[int]) -> None:
        """Publish released pins that no other dirty or pending VM still holds."""
        self._swept_pins.update(
            released.difference(self._pending_cleanup_pins.values(), *self._dirty_pins.values())
        )

    def reclaim_quarantined_uids(self) -> int:
        """Release quarantined UIDs whose dedicated cgroup subtrees are confirmed empty and removed."""
        reclaimed = 0
        with self.lock:
            for uid, cg in list(self._quarantined_uids.items()):
                if (
                    cg is not None
                    and cg == self.cgroup_root / self.parent_cgroup / cg.name
                    and cg.is_dir()
                    and _is_cgroup_empty(cg)
                    and reclaim_vm(
                        self.cgroup_root,
                        self.parent_cgroup,
                        cg.name,
                        timeout=0.0,  # Never drain under the pool lock; the next sweep retries.
                        require_observed_empty=True,
                    )
                ):
                    vm = self._quarantined_vms.pop(uid, None)
                    if vm is not None:
                        vm.cgroup_reclaimed = True
                        self._cleanup_pending.add(vm)
                    del self._quarantined_uids[uid]
                    self._sweep_pins_locked(self._dirty_pins.pop(uid, frozenset()))
                    reclaimed += 1
            pending = list(self._cleanup_pending)
        # Cleanup can call back into the pool. Never hold the pool lock here.
        for vm in pending:
            vm.finish_cleanup()
            if vm.teardown_clean:
                with self.lock:
                    self._cleanup_pending.discard(vm)
                    pin = self._pending_cleanup_pins.pop(vm, None)
                    if pin is not None:
                        self._sweep_pins_locked(frozenset({pin}))
        return reclaimed

    @property
    def quarantined_uids(self) -> frozenset[int]:
        with self.lock:
            return frozenset(self._quarantined_uids)

    def _alloc_uid_gid(self, *, exclude: int | None = None) -> tuple[int, int]:
        self.acquire_namespace_lock()
        euid = os.geteuid()
        with self.lock:
            for offset in range(self.uid_pool_size):
                uid = self.jailer_uid_base + offset
                gid = self.jailer_gid_base + offset
                if (
                    uid > 0
                    and gid > 0
                    and uid != euid
                    and uid != exclude
                    and uid not in self._used_uids
                    and uid not in self._quarantined_uids
                ):
                    self._used_uids.add(uid)
                    return uid, gid
        raise RuntimeError("no available jailer uid slots")

    def orphan_pins(self, pins: tuple[int, ...]) -> frozenset[int]:
        """Recover pin ownership after the startup sweep, before opening admission."""
        with self.lock:
            for uid, cg in self._quarantined_uids.items():
                affected = set(pins)
                if cg is not None:
                    try:
                        raw = (cg / "cpuset.cpus").read_text().strip()
                        parsed: set[int] = set()
                        for part in raw.split(","):
                            if not re.fullmatch(r"[0-9]+(?:-[0-9]+)?", part):
                                raise ValueError
                            bounds = list(map(int, part.split("-")))
                            if bounds[0] > bounds[-1]:
                                raise ValueError
                            parsed.update(cpu for cpu in pins if bounds[0] <= cpu <= bounds[-1])
                        affected = parsed
                    except (OSError, ValueError):
                        pass  # Unknown or inherited cpuset: keep every pin quarantined.
                self._dirty_pins[uid] = frozenset(affected)
            return frozenset[int]().union(*self._dirty_pins.values())

    def take_swept_pins(self, quarantined: frozenset[int]) -> set[int]:
        # Retain evidence if the sweep races the daemon's release finally.
        with self.lock:
            ready = self._swept_pins.intersection(quarantined)
            self._swept_pins.difference_update(ready)
            return ready

    def _release_uid(
        self,
        uid: int,
        *,
        clean: bool = True,
        cgroup_dir: Path | None = None,
        pinned_cpu: int | None = None,
        vm: FirecrackerInteractiveSession | None = None,
    ) -> None:
        with self.lock:
            if vm is not None:
                if not clean:
                    self._quarantined_vms[uid] = vm
                elif vm.closed and vm.cleanup_ready() and not vm.teardown_clean:
                    self._cleanup_pending.add(vm)
                    if pinned_cpu is not None:
                        self._pending_cleanup_pins[vm] = pinned_cpu
            self._used_uids.discard(uid)
            if clean:
                self._quarantined_uids.pop(uid, None)
            else:
                self._quarantined_uids[uid] = cgroup_dir
                if pinned_cpu is not None:
                    self._dirty_pins[uid] = frozenset({pinned_cpu})

    def _artifact_specs(self) -> tuple[tuple[str, Path, bool, str], ...]:
        specs: list[tuple[str, Path, bool, str]] = []
        if self._launcher is None and self.jailer is not None and self.jailer.is_file():
            specs.append(("jailer", self.jailer, True, f"jailer-{self.jailer.name}"))
        specs.append(("firecracker", self.firecracker, True, self.firecracker.name))
        specs.append(("kernel", self.kernel, False, "vmlinux"))
        specs.append(("rootfs", self.rootfs, False, "rootfs.ext4"))
        return tuple(specs)

    def _artifact_files(self) -> tuple[Path, ...]:
        return tuple(src for _, src, _, _ in self._artifact_specs())

    def artifact_digest(self) -> str:
        specs = self._artifact_specs()
        exec_indices = frozenset(idx for idx, (_, _, is_exec, _) in enumerate(specs) if is_exec)
        return _digest(
            tuple(src for _, src, _, _ in specs),
            ("vsockd-artifacts-v2",),
            executable_indices=exec_indices,
        )

    @property
    def has_custom_launcher(self) -> bool:
        return self._launcher is not None

    def pending_artifact_stage_mib(self) -> int:
        return self.artifact_cache.pending_stage_mib(self._artifact_specs(), scope="vsockd")

    def artifact_disk_usage_mib(self) -> int:
        return self.artifact_cache.disk_usage_mib()

    def _pin_artifacts(self, *, cached_only: bool = False) -> PinnedArtifactGeneration:
        gen, _ = self.artifact_cache.pin(
            self._artifact_specs(),
            ("vsockd-artifacts-v2",),
            scope="vsockd",
            cached_only=cached_only,
        )
        if not _kernel_matches(gen, self.kernel, self.kernel_sha256):
            self._unpin_artifacts(gen.digest)
            raise RuntimeError("guest kernel is a symlink or differs from the expected SHA-256")
        return gen

    def _unpin_artifacts(self, digest: str) -> None:
        self.artifact_cache.unpin(digest)

    def _recover_quarantine(self, uid: int, cg: Path | None) -> None:
        with self.lock:
            if cg is not None and self._quarantined_uids.get(uid) == cg:
                vm = self._quarantined_vms.pop(uid, None)
                self._quarantined_uids.pop(uid, None)
                pins = self._dirty_pins.pop(uid, frozenset())
                if vm is not None and not vm.teardown_clean:
                    # The UID is safe, but the pool still owes the jail a cleanup retry.
                    self._cleanup_pending.add(vm)
                    if vm.pinned_cpu is not None and vm.pinned_cpu in pins:
                        self._pending_cleanup_pins[vm] = vm.pinned_cpu
                self._sweep_pins_locked(pins)  # Withholds pins that are now pending.

    def allocate_private_restore(
        self, template: FirecrackerInteractiveSession
    ) -> FirecrackerInteractiveSession:
        """Reserve the ordinary pool leases without launching or booting a VM."""
        if (
            template.thin_work
            or template.pinned_cpu is not None
            or template.stage_mib
            or not template.jailed
        ):
            raise RuntimeError("unsupported restore template")
        self.acquire_namespace_lock()
        (self.ramdisk / "run").mkdir(mode=0o755, parents=True, exist_ok=True)
        _ensure_private_dir(self.records, label="records directory")
        art = self._pin_artifacts()
        vm_id = f"vm-{uuid.uuid4().hex[:16]}"
        try:
            if art.digest != template.artifact_digest or "jailer" not in art.files:
                raise RuntimeError("private restore generation unavailable")
            uid, gid = self._alloc_uid_gid(exclude=template.jailer_uid)
        except BaseException:
            self._unpin_artifacts(art.digest)
            raise
        self._claim_vm(vm_id)
        cg = self.cgroup_root / self.parent_cgroup / vm_id

        vm: FirecrackerInteractiveSession | None = None

        def release(clean: bool) -> None:
            self._release_uid(uid, clean=clean, cgroup_dir=cg, vm=vm)
            self._unclaim_vm(vm_id)
            self._unpin_artifacts(art.digest)

        try:
            vm = FirecrackerInteractiveSession(
                vm_id,
                self.ramdisk / "run",
                art.files["firecracker"],
                art.files["kernel"],
                art.files["rootfs"],
                template.vcpus,
                template.mem_mib,
                template.base_sha,
                work_mib=template.work_mib,
                jailer=art.files["jailer"],
                jailer_uid=uid,
                jailer_gid=gid,
                parent_cgroup=self.parent_cgroup,
                cgroup_root=self.cgroup_root,
                on_close=release,
                record_path=self.records / f"{vm_id}.json",
                owner_id=self.owner_id,
                namespace_root=self.ramdisk,
                artifact_digest=art.digest,
                snapshot_memory=True,
                exec_grace_seconds=self._exec_grace_seconds,
            )
            if os.path.lexists(cg) or os.path.lexists(vm.jail_dir):
                raise RuntimeError("restore namespace already occupied")
            vm.recover_uid = lambda: self._recover_quarantine(uid, cg)
            vm.verified_files = self.artifact_cache.verified
            return vm
        except BaseException:
            # An unreturned VM never owned the colliding paths, so never clean them up.
            vm = None
            release(True)
            raise

    def _current_generation_id_locked(self, key: str) -> str | None:
        key_dir = self.snapshots / key
        pointer = key_dir / "current.json"
        if not pointer.is_file() or pointer.is_symlink():
            return None
        try:
            data: object = json.loads(pointer.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        gen_id = cast(dict[str, object], data).get("generation_id")
        if not isinstance(gen_id, str) or not _SNAPSHOT_GEN_RE.fullmatch(gen_id):
            return None
        if (key, gen_id) in self._deferred_delete_gens:
            return None
        gen_dir = key_dir / gen_id
        if not gen_dir.is_dir() or gen_dir.is_symlink():
            return None
        return gen_id

    def current_snapshot_dir(self, key: str) -> Path | None:
        with self.lock:
            gen_id = self._current_generation_id_locked(key)
            if gen_id is None:
                return None
            return self.snapshots / key / gen_id

    def cached(self) -> list[str]:
        if not self.snapshots.exists():
            return []
        with self.lock:
            keys: list[str] = []
            for p in self.snapshots.iterdir():
                if (
                    _SNAPSHOT_KEY_RE.fullmatch(p.name)
                    and p.is_dir()
                    and not p.is_symlink()
                    and self._current_generation_id_locked(p.name) is not None
                ):
                    keys.append(p.name)
            return sorted(keys)

    def snapshot_disk_usage_mib(self) -> int:
        """Return combined ramdisk usage (MiB, rounded up) of cached snapshots and pinned artifacts."""
        total = self.artifact_cache.disk_usage_bytes()
        if self.snapshots.exists() and not self.snapshots.is_symlink():
            for p in self.snapshots.rglob("*"):
                with contextlib.suppress(OSError):
                    if p.is_file() and not p.is_symlink():
                        total += p.stat().st_size
        return ((total + (1 << 20) - 1) >> 20) if total > 0 else 0

    def _read_manifest(self, gen_dir: Path) -> dict[str, object] | None:
        manifest_path = gen_dir / "manifest.json"
        if not manifest_path.is_file() or manifest_path.is_symlink():
            return None
        try:
            data: object = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        return cast(dict[str, object], data)

    def _cleanup_empty_key_dir_locked(self, key: str) -> None:
        key_dir = self.snapshots / key
        if not key_dir.is_dir() or key_dir.is_symlink():
            return
        remaining = list(key_dir.iterdir())
        if not remaining:
            with contextlib.suppress(OSError):
                key_dir.rmdir()

    def _delete_or_defer_gen_locked(self, key: str, gen_id: str) -> None:
        token = (key, gen_id)
        if self._pinned_snapshot_gens.get(token, 0) > 0:
            self._deferred_delete_gens.add(token)
            return
        self._deferred_delete_gens.discard(token)
        shutil.rmtree(self.snapshots / key / gen_id, ignore_errors=True)
        self._cleanup_empty_key_dir_locked(key)

    def _invalidate_snapshot_generation_locked(self, key: str, gen_id: str) -> None:
        key_dir = self.snapshots / key
        pointer = key_dir / "current.json"
        if pointer.is_file() and not pointer.is_symlink():
            try:
                data: object = json.loads(pointer.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                data = None
            if (
                isinstance(data, dict)
                and cast(dict[str, object], data).get("generation_id") == gen_id
            ):
                with contextlib.suppress(OSError):
                    pointer.unlink()
        self._delete_or_defer_gen_locked(key, gen_id)

    def _invalidate_snapshot_generation(self, key: str, gen_id: str) -> None:
        with self.lock:
            self._invalidate_snapshot_generation_locked(key, gen_id)

    def _pin_snapshot(self, key: str) -> _SnapshotPin | None:
        with self.lock:
            gen_id = self._current_generation_id_locked(key)
            if gen_id is None:
                return None
            token = (key, gen_id)
            self._pinned_snapshot_gens[token] = self._pinned_snapshot_gens.get(token, 0) + 1
            return _SnapshotPin(key=key, generation_id=gen_id, path=self.snapshots / key / gen_id)

    def _unpin_snapshot(self, pin: _SnapshotPin) -> None:
        with self.lock:
            token = (pin.key, pin.generation_id)
            remaining = self._pinned_snapshot_gens.get(token, 0) - 1
            if remaining > 0:
                self._pinned_snapshot_gens[token] = remaining
                return
            self._pinned_snapshot_gens.pop(token, None)
            if token in self._deferred_delete_gens:
                self._deferred_delete_gens.discard(token)
                shutil.rmtree(pin.path, ignore_errors=True)
                self._cleanup_empty_key_dir_locked(pin.key)

    def _evict_locked(self, *, reserve_slots: int = 0, current_artifact: str | None = None) -> int:
        if not self.snapshots.exists():
            return 0
        removed = 0
        artifact = current_artifact if current_artifact is not None else self.artifact_digest()
        live: list[tuple[int, str, str]] = []
        for key_dir in list(self.snapshots.iterdir()):
            if (
                not key_dir.is_dir()
                or key_dir.is_symlink()
                or not _SNAPSHOT_KEY_RE.fullmatch(key_dir.name)
            ):
                continue
            key = key_dir.name
            if key in self._inflight_snapshots:
                continue
            current_gen = self._current_generation_id_locked(key)
            # Clean any non-current unpinned leftover generation directories.
            for child in list(key_dir.iterdir()):
                if (
                    child.is_dir()
                    and _SNAPSHOT_GEN_RE.fullmatch(child.name)
                    and child.name != current_gen
                ):
                    self._delete_or_defer_gen_locked(key, child.name)
            if current_gen is None:
                if not any(k == key for (k, _) in self._pinned_snapshot_gens):
                    shutil.rmtree(key_dir, ignore_errors=True)
                    removed += 1
                continue
            gen_dir = key_dir / current_gen
            manifest = self._read_manifest(gen_dir)
            if (
                manifest is None
                or manifest.get("version") != 2
                or manifest.get("generation_id") != current_gen
                or manifest.get("artifact_digest") != artifact
            ):
                self._invalidate_snapshot_generation_locked(key, current_gen)
                removed += 1
                continue
            try:
                mtime = (gen_dir / "manifest.json").stat().st_mtime_ns
            except OSError:
                mtime = 0
            live.append((mtime, key, current_gen))
        live.sort(key=lambda item: item[0])
        limit = max(0, self.max_cached - reserve_slots)
        while len(live) > limit:
            _, oldest_key, oldest_gen = live.pop(0)
            self._invalidate_snapshot_generation_locked(oldest_key, oldest_gen)
            removed += 1
        return removed

    def evict_snapshots(self, *, reserve_slots: int = 0) -> int:
        with self.lock:
            return self._evict_locked(reserve_slots=reserve_slots)

    def _verify_snapshot_manifest(
        self,
        pin: _SnapshotPin,
        chroot_root: Path,
        *,
        expected_artifact_digest: str,
        staged_work_sha256: str,
    ) -> bool:
        manifest = self._read_manifest(pin.path)
        if manifest is None:
            return False
        if manifest.get("version") != 2:
            return False
        if manifest.get("generation_id") != pin.generation_id:
            return False
        if manifest.get("artifact_digest") != expected_artifact_digest:
            return False
        files_obj = manifest.get("files")
        if not isinstance(files_obj, dict):
            return False
        files = cast(dict[str, object], files_obj)
        if set(files) != set(_SNAPSHOT_FILES):
            return False
        for name in _SNAPSHOT_FILES:
            expected = files.get(name)
            if not isinstance(expected, str):
                return False
            if name == "work.ext4":
                actual = staged_work_sha256
            else:
                target = chroot_root / name
                if not target.is_file() or target.is_symlink():
                    return False
                try:
                    actual = self.artifact_cache.verified.digest(target)
                except (OSError, ValueError, RuntimeError):
                    return False
            if not hmac.compare_digest(actual, expected):
                return False
        with contextlib.suppress(OSError):
            os.utime(pin.path / "manifest.json", None)
        return True

    def _snapshot(self, vm: FirecrackerInteractiveSession, key: str, artifact_digest: str) -> str:
        """Stage snapshot bytes outside self.lock, acquiring self.lock only for atomic publish."""
        if stat.S_ISBLK((vm.run_dir / "work.ext4").stat().st_mode):
            raise ValueError("VM snapshot capture does not support thin block devices")
        gen_id = f"gen-{uuid.uuid4().hex[:16]}"
        key_dir = self.snapshots / key
        key_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        dest_gen = key_dir / gen_id
        published = False
        try:
            with tempfile.TemporaryDirectory(dir=key_dir, prefix=".stage-") as tmp:
                stage = Path(tmp) / gen_id
                stage.mkdir(mode=0o700)
                vm.api("PATCH", "/vm", {"state": "Paused"})
                try:
                    vm.api(
                        "PUT",
                        "/snapshot/create",
                        {
                            "snapshot_type": "Full",
                            "snapshot_path": "snap-vmstate",
                            "mem_file_path": "snap-mem",
                        },
                    )
                    (vm.run_dir / "snap-vmstate").rename(stage / "vmstate")
                    (vm.run_dir / "snap-mem").rename(stage / "mem")
                    # FC does not snapshot disks. Copy the matching disk while paused.
                    shutil.copyfile(vm.run_dir / "work.ext4", stage / "work.ext4")
                    digests: dict[str, str] = {}
                    for name in _SNAPSHOT_FILES:
                        target = stage / name
                        if vm.jailed and os.geteuid() == 0:
                            os.chown(target, 0, 0)
                        os.chmod(target, 0o444)
                        digests[name] = self.artifact_cache.verified.digest(target)
                    manifest: dict[str, object] = {
                        "version": 2,
                        "generation_id": gen_id,
                        "artifact_digest": artifact_digest,
                        "files": digests,
                    }
                    manifest_path = stage / "manifest.json"
                    _atomic_write_json(manifest_path, manifest, mode=0o444)
                    stage.rename(dest_gen)
                finally:
                    for leftover in ("snap-vmstate", "snap-mem"):
                        with contextlib.suppress(OSError):
                            (vm.run_dir / leftover).unlink()
                    vm.api("PATCH", "/vm", {"state": "Resumed"})
            with self.lock:
                prev_gen = self._current_generation_id_locked(key)
                _atomic_write_json(key_dir / "current.json", {"generation_id": gen_id}, mode=0o600)
                published = True
                if prev_gen is not None and prev_gen != gen_id:
                    self._delete_or_defer_gen_locked(key, prev_gen)
        except BaseException:
            if not published and dest_gen.exists() and not dest_gen.is_symlink():
                shutil.rmtree(dest_gen, ignore_errors=True)
            raise
        return gen_id

    def claim_staging(self, prefix: str) -> Path:
        """Create a staging directory that sweep_scratch refuses until it is released."""
        # Creation and claim share the lock, so no sweep can see an unclaimed new directory.
        with self.lock:
            path = Path(tempfile.mkdtemp(dir=self.ramdisk, prefix=prefix))
            self._staging.add(path)
        return path

    def release_staging(self, path: Path) -> None:
        with self.lock:
            self._staging.discard(path)

    def _claim_vm(self, vm_id: str) -> None:
        with self.lock:
            self._live_vms.add(vm_id)

    def _unclaim_vm(self, vm_id: str) -> None:
        with self.lock:
            self._live_vms.discard(vm_id)

    def _count_creating(self, delta: int) -> None:
        with self.lock:
            self._creating += delta

    def _scratch_claimed(self, path: Path) -> bool:
        """True unless a scratch directory provably has no live owner."""
        name = path.name
        with self.lock:
            if path in self._staging or name in self._live_vms:
                return True
            if name.startswith("workpack-"):
                return self._creating > 0
        if not name.startswith("vm-"):
            return False
        # An unclean teardown drops the VM from the registry while its VMM may survive.
        if not _is_cgroup_empty(self.cgroup_root / self.parent_cgroup / name):
            return True
        record_path = self.records / f"{name}.json"
        if not os.path.lexists(record_path):
            return False
        record = self._read_vm_record(record_path)
        if record is None:
            return True
        pid, started = record.get("vmm_pid"), record.get("vmm_starttime")
        return isinstance(pid, int) and isinstance(started, int) and _is_process_same(pid, started)

    def sweep_scratch(
        self, *, dry_run: bool = True, min_age_s: float, protected: Iterable[Path] = ()
    ) -> SweepReport:
        """Collect idle staging directories and dead VM jails while serving.

        Unlike sweep_orphans this never signals a process or detaches a mount. Those cases,
        snapshots and pinned artifacts keep their existing owners.
        """
        self.acquire_namespace_lock()
        vm = re.compile(r"vm-[0-9a-f]{16}")
        rules = (
            ScratchRule(
                re.compile(r"(?:checkout|thin-pack)-[a-z0-9_]{8}"), disposable_checkouts=True
            ),
            ScratchRule(re.compile(r"workpack-[a-z0-9_]{8}"), "run", disposable_checkouts=True),
            ScratchRule(vm, "run"),
            ScratchRule(vm, f"run/{self.firecracker.name}"),
        )

        def drop_record(path: Path) -> None:
            if vm.fullmatch(path.name):
                with contextlib.suppress(OSError):
                    (self.records / f"{path.name}.json").unlink()

        return sweep_stale_artifacts(
            self.ramdisk,
            rules,
            min_age_s=min_age_s,
            dry_run=dry_run,
            is_active=self._scratch_claimed,
            protected=(
                self.artifacts_dir,
                self.snapshots,
                self.records,
                *self._artifact_files(),
                *protected,
            ),
            on_removed=drop_record,
        )

    def _read_vm_record(self, path: Path) -> dict[str, object] | None:
        if path.is_symlink() or not path.is_file():
            return None
        try:
            st = os.lstat(path)
            if not stat.S_ISREG(st.st_mode) or st.st_uid not in _trusted_uids():
                return None
            data: object = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        return cast(dict[str, object], data)

    def sweep_orphans(self) -> int:
        """Safely clean orphaned VMs using exclusively locked daemon-owned VM records.

        Never kills unverified raw PIDs, unrelated cgroups, or VMs owned by a live daemon.
        """
        self.acquire_namespace_lock()
        cleaned = 0
        my_pid = os.getpid()
        runs = self.ramdisk / "run"
        live_jail_dirs: set[Path] = set()

        if self.records.exists() or self.records.is_symlink():
            _ensure_private_dir(self.records, label="records directory")
            for rec_path in list(self.records.iterdir()):
                record = self._read_vm_record(rec_path)
                if record is None:
                    continue
                if record.get("version") != 1:
                    continue
                if record.get("namespace_root") != str(self.ramdisk):
                    continue
                vm_id = record.get("vm_id")
                owner_id = record.get("owner_id")
                owner_pid = record.get("owner_pid")
                owner_starttime = record.get("owner_starttime")
                if not isinstance(vm_id, str) or not _VM_ID_RE.fullmatch(vm_id):
                    continue
                if not isinstance(owner_id, str) or not owner_id:
                    continue

                # Refuse to signal or delete any VM owned by another live daemon process.
                if (
                    owner_id != self.owner_id
                    and isinstance(owner_pid, int)
                    and isinstance(owner_starttime, int)
                    and _is_process_same(owner_pid, owner_starttime)
                ):
                    jail_dir_raw = record.get("jail_dir")
                    if isinstance(jail_dir_raw, str):
                        live_jail_dirs.add(Path(jail_dir_raw))
                    continue

                jailer_uid = record.get("jailer_uid")
                cgroup_raw = record.get("cgroup_path")
                vmm_pid = record.get("vmm_pid")
                vmm_starttime = record.get("vmm_starttime")
                teardown_ok = True

                if isinstance(cgroup_raw, str):
                    cg_path = Path(cgroup_raw)
                    if not _validate_vm_cgroup_path(
                        cg_path, self.cgroup_root, self.parent_cgroup, vm_id
                    ):
                        # Unrelated or tampered cgroup path: refuse to signal or delete.
                        continue
                    if cg_path.exists() and (
                        not _kill_cgroup(cg_path) or not _remove_empty_cgroup(cg_path)
                    ):
                        teardown_ok = False
                    if not teardown_ok:
                        if isinstance(jailer_uid, int):
                            with self.lock:
                                self._quarantined_uids[jailer_uid] = cg_path
                        continue
                elif self._launcher is None:
                    # Jailed pools require cgroup-scoped teardown; never fall back to raw os.kill.
                    if isinstance(jailer_uid, int):
                        with self.lock:
                            self._quarantined_uids[jailer_uid] = None
                    continue
                elif (
                    isinstance(vmm_pid, int)
                    and isinstance(vmm_starttime, int)
                    and vmm_pid > 1
                    and vmm_pid != my_pid
                    and _is_process_same(vmm_pid, vmm_starttime)
                ):
                    for sig in (signal.SIGTERM, signal.SIGKILL):
                        if not _is_process_same(vmm_pid, vmm_starttime):
                            break
                        with contextlib.suppress(ProcessLookupError, PermissionError):
                            os.kill(vmm_pid, sig)
                        deadline = time.monotonic() + 0.5
                        while (
                            _is_process_same(vmm_pid, vmm_starttime) and time.monotonic() < deadline
                        ):
                            time.sleep(0.02)
                    if _is_process_same(vmm_pid, vmm_starttime):
                        teardown_ok = False
                        if isinstance(jailer_uid, int):
                            with self.lock:
                                self._quarantined_uids[jailer_uid] = None
                        continue

                jail_dir_raw = record.get("jail_dir")
                if isinstance(jail_dir_raw, str):
                    validated_jail = _validate_vm_jail_dir(
                        jail_dir_raw,
                        runs,
                        self.firecracker.name,
                        vm_id,
                        allow_unjailed=(self._launcher is not None),
                    )
                    if validated_jail is None:
                        continue
                    shutil.rmtree(validated_jail, ignore_errors=True)
                with contextlib.suppress(OSError):
                    rec_path.unlink()
                cleaned += 1

        # Clean stale temporary checkout/workpack directories owned by this locked namespace.
        if runs.is_dir() and not runs.is_symlink():
            for stale in list(runs.iterdir()):
                if (
                    not stale.is_symlink()
                    and stale.is_dir()
                    and stale.name.startswith("workpack-")
                    and stale not in live_jail_dirs
                ):
                    shutil.rmtree(stale, ignore_errors=True)
                    cleaned += 1

        if self.ramdisk.is_dir() and not self.ramdisk.is_symlink():
            for stale in list(self.ramdisk.iterdir()):
                if (
                    not stale.is_symlink()
                    and stale.is_dir()
                    and stale.name.startswith(("checkout-", "thin-pack-"))
                    and stale not in live_jail_dirs
                ):
                    with contextlib.suppress(OSError, subprocess.SubprocessError):
                        if _detach_staging(stale):
                            shutil.rmtree(stale)
                            cleaned += 1

        keep_artifacts: set[str] = set()
        with contextlib.suppress(OSError, ValueError, RuntimeError):
            keep_artifacts.add(self.artifact_digest())
        cleaned += self.artifact_cache.sweep_retired(keep_digests=keep_artifacts)

        self.reclaim_quarantined_uids()
        return cleaned

    def _restore_key(
        self,
        digest: str,
        source: str | None,
        sha: str | None,
        vcpus: int,
        mem_mib: int,
        work_mib: int,
    ) -> str:
        tag = ("vsockd-v2", str(self.rootfs.resolve()), source, sha, vcpus, mem_mib, work_mib)
        return hashlib.sha256(
            json.dumps([[digest], tag], separators=(",", ":")).encode()
        ).hexdigest()

    def can_restore(self, source: str, sha: str, vcpus: int, mem_mib: int, work_mib: int) -> bool:
        # Never publish/repair artifacts before admission. A cold daemon must
        # first authenticate the on-disk generation under full admission.
        try:
            art = self._pin_artifacts(cached_only=True)
        except RestoreMiss:
            return False
        try:
            key = self._restore_key(art.digest, source, sha, vcpus, mem_mib, work_mib)
            return self.current_snapshot_dir(key) is not None
        finally:
            self._unpin_artifacts(art.digest)

    def create(
        self,
        workspace: Path | None = None,
        *,
        base_sha: str | None = None,
        checkout_identity: str | None = None,
        vcpus: int = 2,
        mem_mib: int = 2048,
        work_mib: int = 512,
        stage_mib: int = 0,
        use_snapshot: bool = True,
        restore_only: bool = False,
        thin: tuple[DmThinPool, int] | None = None,
        pinned_cpu: int | None = None,
        bridge_gateway: bool = False,
        vsock_port: int = 18900,
    ) -> FirecrackerInteractiveSession:
        """checkout_identity is supplied only for pristine, immutable checkouts."""
        if type(stage_mib) is not int:
            raise ValueError("invalid stage_mib")
        if stage_mib and (
            not 32 <= stage_mib <= 65536
            or self.jailer is None
            or use_snapshot
            or restore_only
            or thin is not None
            or bridge_gateway
        ):
            raise ValueError("stage requires fresh isolated jailed boot")
        if thin is not None:
            if self.jailer is None or self._launcher is not None or restore_only:
                raise ValueError("thin disks require fresh jailed boot")
            use_snapshot = False
        # The daemon owns this pin exclusively throughout create. Until launch
        # becomes possible, a failed reservation has no cgroup to reclaim.
        if pinned_cpu is not None:
            with self.lock:
                self._swept_pins.add(pinned_cpu)
        if pinned_cpu is not None and (
            self.jailer is None or vcpus != 1 or use_snapshot or restore_only or pinned_cpu < 0
        ):
            raise ValueError("pinning requires a fresh jailed single-vCPU VM")
        self.acquire_namespace_lock()
        start = time.monotonic()
        runs = self.ramdisk / "run"
        runs.mkdir(mode=0o755, parents=True, exist_ok=True)
        _ensure_private_dir(self.records, label="records directory")

        pinned_art = (
            self._pin_artifacts(cached_only=True) if restore_only else self._pin_artifacts()
        )
        art_released = False

        def release_art() -> None:
            nonlocal art_released
            if not art_released:
                art_released = True
                self._unpin_artifacts(pinned_art.digest)

        self._count_creating(1)
        try:
            snap_key: str | None = None
            if use_snapshot and (workspace is None or (checkout_identity and base_sha)):
                snap_key = self._restore_key(
                    pinned_art.digest, checkout_identity, base_sha, vcpus, mem_mib, work_mib
                )

            has_snap = snap_key is not None and self.current_snapshot_dir(snap_key) is not None
            attempts = (
                ("restore", "boot")
                if has_snap
                else (("cache", "boot") if snap_key is not None else ("boot",))
            )
            for attempt in attempts:
                restore = attempt == "restore"
                if restore_only and not restore:
                    raise RestoreMiss("snapshot absent or restore failed")
                vm_id = f"vm-{uuid.uuid4().hex[:16]}"
                uid, gid = self._alloc_uid_gid()
                self._claim_vm(vm_id)
                released = False
                vm_ref: list[FirecrackerInteractiveSession] = []

                def release_uid(
                    clean: bool = True,
                    allocated: int = uid,
                    holder: list[FirecrackerInteractiveSession] = vm_ref,
                    owned: str = vm_id,
                ) -> None:
                    nonlocal released
                    if not released:
                        released = True
                        cg = holder[0].cgroup_dir if holder else None
                        self._release_uid(
                            allocated,
                            clean=clean,
                            cgroup_dir=cg,
                            pinned_cpu=pinned_cpu,
                            vm=holder[0] if holder else None,
                        )
                        self._unclaim_vm(owned)

                vm: FirecrackerInteractiveSession | None = None
                snap_pin: _SnapshotPin | None = None
                art_transferred = False
                try:
                    if restore and snap_key is not None:
                        snap_pin = self._pin_snapshot(snap_key)
                        if snap_pin is None:
                            raise RuntimeError("snapshot generation unavailable")

                    def on_vm_close(
                        clean: bool,
                        uid_cb: Callable[[bool], None] = release_uid,
                        art_digest: str = pinned_art.digest,
                    ) -> None:
                        uid_cb(clean)
                        self._unpin_artifacts(art_digest)

                    if pinned_cpu is not None:
                        with self.lock:
                            self._swept_pins.discard(pinned_cpu)
                            # The new owner supersedes sweep evidence from earlier VMs.
                            for old in [
                                v for v, p in self._pending_cleanup_pins.items() if p == pinned_cpu
                            ]:
                                del self._pending_cleanup_pins[old]
                    vm = FirecrackerInteractiveSession(
                        vm_id,
                        runs,
                        pinned_art.files["firecracker"],
                        pinned_art.files["kernel"],
                        pinned_art.files["rootfs"],
                        vcpus,
                        mem_mib,
                        base_sha,
                        work_mib=work_mib,
                        stage_mib=stage_mib,
                        jailer=pinned_art.files.get("jailer"),
                        jailer_uid=uid,
                        jailer_gid=gid,
                        parent_cgroup=self.parent_cgroup,
                        cgroup_root=self.cgroup_root,
                        launcher=self._launcher,
                        exec_grace_seconds=self._exec_grace_seconds,
                        on_close=on_vm_close,
                        record_path=self.records / f"{vm_id}.json",
                        owner_id=self.owner_id,
                        namespace_root=self.ramdisk,
                        artifact_digest=pinned_art.digest,
                        snapshot_memory=attempt in ("cache", "restore"),
                    )
                    vm.pinned_cpu = pinned_cpu
                    vm.recover_uid = lambda uid=vm.jailer_uid, cg=vm.cgroup_dir: (
                        self._recover_quarantine(uid, cg)
                    )
                    vm.verified_files = self.artifact_cache.verified
                    vm_ref.append(vm)
                    art_transferred = True
                    # Hold an extra pin for the VM itself; outer release_art drops creation pin.
                    self.artifact_cache.add_pin(pinned_art.digest)

                    if restore and snap_pin is not None:
                        vm.launch()
                        vm.stage_readonly(
                            pinned_art.files["kernel"], "vmlinux", restore_only=restore_only
                        )
                        vm.stage_readonly(
                            pinned_art.files["rootfs"], "rootfs.ext4", restore_only=restore_only
                        )
                        vm.stage_readonly(
                            snap_pin.path / "vmstate", "vmstate", restore_only=restore_only
                        )
                        vm.stage_readonly(snap_pin.path / "mem", "mem", restore_only=restore_only)
                        staging_disk, work_sha = vm.stage_work_disk_private(
                            snap_pin.path / "work.ext4"
                        )
                        try:
                            if not self._verify_snapshot_manifest(
                                snap_pin,
                                vm.run_dir,
                                expected_artifact_digest=pinned_art.digest,
                                staged_work_sha256=work_sha,
                            ):
                                self._invalidate_snapshot_generation(
                                    snap_pin.key, snap_pin.generation_id
                                )
                                raise RuntimeError("snapshot integrity check failed")
                            vm.handoff_work_disk(staging_disk)
                        except BaseException:
                            with contextlib.suppress(OSError):
                                staging_disk.unlink()
                            raise
                        try:
                            vm.api(
                                "PUT",
                                "/snapshot/load",
                                {
                                    "snapshot_path": "vmstate",
                                    "mem_backend": {
                                        "backend_type": "File",
                                        "backend_path": "mem",
                                    },
                                    "vsock_override": {"uds_path": "vsock.sock"},
                                    "resume_vm": False,
                                },
                            )
                            vm.api("PATCH", "/vm", {"state": "Resumed"})
                        except BaseException:
                            self._invalidate_snapshot_generation(
                                snap_pin.key, snap_pin.generation_id
                            )
                            raise
                        vm.restored_from_snapshot = True
                    else:
                        vm.thin_work = thin is not None
                        vm.launch()
                        if thin is None:
                            vm.prepare_work_disk(None, workspace)
                        else:
                            vm.allow_thin_disk(vm.stage_work_disk_thin(*thin))
                        if stage_mib:
                            vm.prepare_stage_disk()
                        vm.boot()
                    try:
                        vm.ready(reseed=restore)
                    except BaseException:
                        if restore and snap_pin is not None:
                            self._invalidate_snapshot_generation(
                                snap_pin.key, snap_pin.generation_id
                            )
                        raise
                    if thin is not None and workspace is not None:
                        vm.populate_thin_workspace(workspace)
                    if (
                        workspace is None
                        and not (thin is not None and checkout_identity and base_sha)
                        and not restore
                        and vm.exec("git init -q --template= && sync").exit_code
                    ):
                        raise RuntimeError("could not initialize empty guest workspace")
                    if snap_key is not None and attempt == "cache":
                        should_snapshot = False
                        with self.lock:
                            if (
                                self._current_generation_id_locked(snap_key) is None
                                and snap_key not in self._inflight_snapshots
                                and self.max_cached > 0
                            ):
                                self.snapshots.mkdir(mode=0o700, exist_ok=True)
                                inflight_n = len(self._inflight_snapshots)
                                self._evict_locked(
                                    reserve_slots=1 + inflight_n,
                                    current_artifact=pinned_art.digest,
                                )
                                live_count = sum(
                                    1
                                    for p in self.snapshots.iterdir()
                                    if _SNAPSHOT_KEY_RE.fullmatch(p.name)
                                    and p.is_dir()
                                    and self._current_generation_id_locked(p.name) is not None
                                )
                                if live_count + inflight_n < self.max_cached:
                                    self._inflight_snapshots[snap_key] = threading.Event()
                                    should_snapshot = True
                        if should_snapshot:
                            try:
                                self._snapshot(vm, snap_key, pinned_art.digest)
                                vm.ready(reseed=False)
                            finally:
                                with self.lock:
                                    done = self._inflight_snapshots.pop(snap_key, None)
                                    if done is not None:
                                        done.set()
                    if bridge_gateway:
                        vm.bridge(vsock_port, self.gateway_port)
                    vm.boot_ms = (time.monotonic() - start) * 1000
                    return vm
                except BaseException as exc:
                    if vm is not None:
                        vm.close()
                    else:
                        release_uid(True)
                        if art_transferred:
                            self._unpin_artifacts(pinned_art.digest)
                    if pinned_cpu is not None and (vm is None or vm.teardown_clean):
                        # A failed boot with positively confirmed cleanup needs no UID sweep.
                        with self.lock:
                            self._swept_pins.add(pinned_cpu)
                    if isinstance(exc, RestoreMiss):
                        raise
                    if attempt == "boot" or not isinstance(
                        exc, (OSError, ValueError, RuntimeError, http.client.HTTPException)
                    ):
                        raise
                finally:
                    if snap_pin is not None:
                        self._unpin_snapshot(snap_pin)
            raise RuntimeError("session boot failed")
        finally:
            self._count_creating(-1)
            release_art()
