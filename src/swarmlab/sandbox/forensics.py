"""Host-side forensic pause + snapshot capture for jailed Firecracker microVMs.

When host telemetry flags an anomaly, the trusted host can freeze the guest
from outside the KVM boundary (``PATCH /vm {"state": "Paused"}``) before guest
code can react, then capture a full VM state + memory snapshot
(``PUT /snapshot/create``) into a host-only quarantine directory for offline
analysis.

Containment invariants:

* Opt-in only: ``forensic_dir=None`` disables capture without touching the VM.
* The quarantine root must be an existing, non-symlink directory owned by the
  current user and not group/world writable. Captures live in one flat
  subdirectory per event; nothing outside it is ever created or deleted.
* ``vm_id`` is a strict identifier; ``api_sock`` must be a real (non-symlink)
  Unix socket, inside ``jail_root`` when the VM is jailed. ``forensic_dir``
  and ``jail_root`` must be disjoint (neither may contain the other), so the
  guest-reachable chroot can never see or plant quarantine contents.
* Cross-device moves copy through an ``O_NOFOLLOW | O_NONBLOCK`` descriptor
  re-checked as a regular file, with the byte budget enforced mid-copy.
* Disk is bounded: every capture is capped by ``max_snapshot_bytes`` and the
  number of retained captures by ``max_retained_snapshots`` (deterministic
  oldest-first eviction before and after capture).
* Fail-safe: :func:`capture_forensic_snapshot` never raises for socket, HTTP,
  size or I/O errors. It cleans partial files in its own capture directory and
  returns ``ForensicSnapshotResult(ok=False, error=...)`` so the caller's
  teardown (``cgroup.kill``) always runs.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import http.client
import json
import os
import re
import socket
import stat
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

__all__ = [
    "DEFAULT_API_TIMEOUT_S",
    "DEFAULT_MAX_RETAINED_SNAPSHOTS",
    "DEFAULT_MAX_SNAPSHOT_BYTES",
    "MANIFEST_NAME",
    "ForensicSnapshotResult",
    "capture_forensic_snapshot",
    "list_forensic_captures",
]

MANIFEST_NAME = "manifest.json"
DEFAULT_API_TIMEOUT_S = 5.0
DEFAULT_SNAPSHOT_TIMEOUT_S = 60.0
DEFAULT_MAX_SNAPSHOT_BYTES = 16 * 1024 * 1024 * 1024
DEFAULT_MAX_RETAINED_SNAPSHOTS = 4
_MAX_API_RESPONSE_BYTES = 64 * 1024
_MAX_REASON_CHARS = 256
_MAX_ERROR_CHARS = 300
_MAX_TELEMETRY_JSON_BYTES = 16 * 1024
_HASH_CHUNK = 1024 * 1024
_VMSTATE_NAME = "vmstate.snap"
_MEM_NAME = "mem.snap"
_VM_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_CAPTURE_RE = re.compile(r"^fx-\d{8}T\d{12}Z-[A-Za-z0-9][A-Za-z0-9_-]{0,63}(?:-\d{1,4})?$")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]")


class ForensicCaptureError(Exception):
    """Internal: a capture precondition or step failed (never escapes the module)."""


@dataclass(frozen=True)
class ForensicSnapshotResult:
    """Outcome of one forensic capture. ``ok`` is True only with a written manifest."""

    ok: bool
    vm_id: str
    paused: bool = False
    error: str | None = None
    capture_dir: Path | None = None
    manifest_path: Path | None = None
    snapshot_path: Path | None = None
    mem_file_path: Path | None = None
    snapshot_bytes: int = 0
    mem_bytes: int = 0
    snapshot_sha256: str | None = None
    mem_sha256: str | None = None
    evicted: tuple[str, ...] = ()


class _UnixAPI(http.client.HTTPConnection):
    """HTTP/1.1 over the Firecracker API Unix socket with a tight socket timeout."""

    def __init__(self, path: Path, timeout: float) -> None:
        super().__init__("localhost", timeout=timeout)
        self._sock_path = path
        self._sock_timeout = timeout

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.settimeout(self._sock_timeout)
            sock.connect(str(self._sock_path))
        except BaseException:
            sock.close()
            raise
        self.sock = sock


def _api_call(
    api_sock: Path, method: str, path: str, payload: Mapping[str, object], timeout: float
) -> None:
    """One request. ``timeout`` covers all of it, from before the connect to the last read."""
    deadline = time.monotonic() + timeout
    body = json.dumps(dict(payload), sort_keys=True, allow_nan=False)
    expired = threading.Event()

    def late() -> bool:
        # The timer thread may run late, so the clock decides as well.
        return expired.is_set() or time.monotonic() >= deadline

    with contextlib.closing(_UnixAPI(api_sock, timeout)) as conn:
        conn.connect()
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("firecracker API deadline")
        sock = conn.sock

        def cutoff() -> None:
            expired.set()
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)

        # The socket timeout restarts with every byte. This one does not.
        timer = threading.Timer(left, cutoff)
        timer.daemon = True
        timer.start()
        try:
            conn.request(
                method,
                path,
                body,
                {"Content-Type": "application/json", "Accept": "application/json"},
            )
            response = conn.getresponse()
            try:
                response.read(_MAX_API_RESPONSE_BYTES)
            finally:
                response.close()
        except (OSError, http.client.HTTPException) as exc:
            if late():
                raise TimeoutError("firecracker API deadline") from exc
            raise
        finally:
            timer.cancel()
            timer.join()
        if late():
            raise TimeoutError("firecracker API deadline")
        if response.status not in (200, 204):
            raise ForensicCaptureError(f"firecracker {method} {path}: HTTP {response.status}")


def _safe_text(text: str, limit: int) -> str:
    return " ".join(_CONTROL_RE.sub(" ", text).split())[:limit]


def _validate_root(forensic_dir: Path) -> Path:
    if not forensic_dir.is_absolute():
        raise ForensicCaptureError("forensic_dir must be an absolute path")
    if any(part == ".." for part in forensic_dir.parts):
        raise ForensicCaptureError("forensic_dir must not contain '..'")
    try:
        info = os.lstat(forensic_dir)
    except OSError as exc:
        raise ForensicCaptureError("forensic_dir does not exist") from exc
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
        raise ForensicCaptureError("forensic_dir must be a real directory, not a symlink")
    if forensic_dir.resolve(strict=True) != forensic_dir:
        raise ForensicCaptureError("forensic_dir must not traverse symlinks")
    if info.st_uid != os.geteuid():
        raise ForensicCaptureError("forensic_dir must be owned by the host user")
    if info.st_mode & 0o022:
        raise ForensicCaptureError("forensic_dir must not be group or world writable")
    return forensic_dir


def _validate_socket(api_sock: Path, jail_root: Path | None) -> Path:
    if not api_sock.is_absolute() or any(part == ".." for part in api_sock.parts):
        raise ForensicCaptureError("api_sock must be an absolute path without '..'")
    try:
        info = os.lstat(api_sock)
    except OSError as exc:
        raise ForensicCaptureError("api_sock does not exist") from exc
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISSOCK(info.st_mode):
        raise ForensicCaptureError("api_sock must be a Unix socket, not a symlink")
    if api_sock.parent.resolve(strict=True) != api_sock.parent:
        raise ForensicCaptureError("api_sock must not traverse symlinks")
    if jail_root is not None and not api_sock.is_relative_to(jail_root):
        raise ForensicCaptureError("api_sock is outside the jail root")
    return api_sock


def _validate_jail_root(jail_root: Path | None) -> Path | None:
    if jail_root is None:
        return None
    if not jail_root.is_absolute() or any(part == ".." for part in jail_root.parts):
        raise ForensicCaptureError("jail_root must be an absolute path without '..'")
    try:
        info = os.lstat(jail_root)
    except OSError as exc:
        raise ForensicCaptureError("jail_root does not exist") from exc
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
        raise ForensicCaptureError("jail_root must be a real directory")
    if jail_root.resolve(strict=True) != jail_root:
        raise ForensicCaptureError("jail_root must not traverse symlinks")
    return jail_root


def _telemetry_json(host_telemetry: Mapping[str, object] | None) -> dict[str, object] | None:
    if host_telemetry is None:
        return None
    try:
        text = json.dumps(dict(host_telemetry), sort_keys=True, allow_nan=False)
        decoded: object = json.loads(text)
    except (TypeError, ValueError) as exc:
        raise ForensicCaptureError("host_telemetry is not finite JSON") from exc
    if len(text.encode("utf-8")) > _MAX_TELEMETRY_JSON_BYTES:
        raise ForensicCaptureError("host_telemetry exceeds size limit")
    if not isinstance(decoded, dict):
        raise ForensicCaptureError("host_telemetry must be a JSON object")
    return cast(dict[str, object], decoded)


def _remove_tree(path: Path) -> None:
    """Remove ``path`` without following symlinks. Missing paths are fine."""
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return
    if not stat.S_ISDIR(info.st_mode):
        path.unlink(missing_ok=True)
        return
    with os.scandir(path) as entries:
        children = [Path(entry.path) for entry in entries]
    for child in children:
        _remove_tree(child)
    path.rmdir()


def list_forensic_captures(forensic_dir: Path) -> list[Path]:
    """Capture directories under ``forensic_dir`` in deterministic oldest-first order."""
    captures: list[Path] = []
    with os.scandir(forensic_dir) as entries:
        for entry in entries:
            if _CAPTURE_RE.fullmatch(entry.name) and entry.is_dir(follow_symlinks=False):
                captures.append(Path(entry.path))
    return sorted(captures, key=lambda p: p.name)


def _evict(forensic_dir: Path, keep: int, *, protect: Path | None = None) -> list[str]:
    evicted: list[str] = []
    captures = [p for p in list_forensic_captures(forensic_dir) if p != protect]
    budget = max(0, keep - (1 if protect is not None else 0))
    excess = len(captures) - budget
    for victim in captures[: max(0, excess)]:
        with contextlib.suppress(OSError):
            _remove_tree(victim)
            evicted.append(victim.name)
    return evicted


def _new_capture_dir(forensic_dir: Path, vm_id: str, now: datetime) -> Path:
    stamp = now.strftime("%Y%m%dT%H%M%S%fZ")
    for attempt in range(1000):
        name = f"fx-{stamp}-{vm_id}" + (f"-{attempt}" if attempt else "")
        candidate = forensic_dir / name
        try:
            candidate.mkdir(mode=0o700)
        except FileExistsError:
            continue
        return candidate
    raise ForensicCaptureError("could not allocate a unique capture directory")


def _regular_size(path: Path) -> int:
    info = os.lstat(path)
    if not stat.S_ISREG(info.st_mode):
        raise ForensicCaptureError("snapshot artifact is not a regular file")
    return info.st_size


_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)


def _open_regular_nofollow(path: Path) -> int:
    """Open ``path`` read-only without following symlinks or blocking on FIFOs."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | _O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ForensicCaptureError("snapshot artifact is not a regular file")
    except BaseException:
        os.close(fd)
        raise
    return fd


def _sha256_file(path: Path, limit: int) -> tuple[str, int]:
    """Return ``(sha256 hex, exact hashed byte count)``, failing past ``limit`` bytes."""
    digest = hashlib.sha256()
    fd = _open_regular_nofollow(path)
    total = 0
    try:
        while True:
            chunk = os.read(fd, _HASH_CHUNK)
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                raise ForensicCaptureError("snapshot artifact grew past the byte budget")
            digest.update(chunk)
    finally:
        os.close(fd)
    return digest.hexdigest(), total


def _atomic_write_json(path: Path, payload: Mapping[str, object]) -> None:
    data = (json.dumps(dict(payload), sort_keys=True, indent=1, allow_nan=False) + "\n").encode()
    tmp = path.with_name(f".{path.name}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            view = view[written:]
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)


def _collect(source: Path, dest: Path, max_bytes: int) -> None:
    """Move a Firecracker-written artifact from the jail into the capture directory.

    Same-filesystem moves are a single ``rename``. On ``EXDEV`` the artifact is
    copied through a ``O_NOFOLLOW | O_NONBLOCK`` descriptor re-checked as a
    regular file, with ``max_bytes`` enforced during the copy; a partial
    destination is removed immediately on any failure.
    """
    if source == dest:
        return
    _regular_size(source)
    try:
        os.rename(source, dest)
        return
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
    src_fd = _open_regular_nofollow(source)
    try:
        dst_fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        try:
            copied = 0
            while True:
                chunk = os.read(src_fd, _HASH_CHUNK)
                if not chunk:
                    break
                copied += len(chunk)
                if copied > max_bytes:
                    raise ForensicCaptureError("snapshot exceeds max_snapshot_bytes")
                view = memoryview(chunk)
                while view:
                    view = view[os.write(dst_fd, view) :]
            os.fsync(dst_fd)
        except BaseException:
            os.close(dst_fd)
            with contextlib.suppress(OSError):
                dest.unlink()
            raise
        os.close(dst_fd)
    finally:
        os.close(src_fd)
    source.unlink(missing_ok=True)


def capture_forensic_snapshot(
    *,
    api_sock: Path,
    vm_id: str,
    forensic_dir: Path | None,
    reason: str,
    jail_root: Path | None = None,
    host_telemetry: Mapping[str, object] | None = None,
    max_snapshot_bytes: int = DEFAULT_MAX_SNAPSHOT_BYTES,
    max_retained_snapshots: int = DEFAULT_MAX_RETAINED_SNAPSHOTS,
    api_timeout_s: float = DEFAULT_API_TIMEOUT_S,
    snapshot_timeout_s: float = DEFAULT_SNAPSHOT_TIMEOUT_S,
    now: datetime | None = None,
) -> ForensicSnapshotResult:
    """Pause the VM from the host and capture a bounded forensic snapshot.

    ``jail_root`` is the Firecracker chroot as seen from the host. When set,
    Firecracker is told to write in-jail relative file names, which are then
    moved out of the jail into the quarantine capture directory. Without it
    (unjailed VM), Firecracker writes directly into the capture directory.

    Never raises for capture failures: errors are returned in the result.
    """
    vm_valid = type(vm_id) is str and _VM_ID_RE.fullmatch(vm_id) is not None
    vm_label = vm_id if vm_valid else "invalid"
    paused = False
    capture_dir: Path | None = None
    evicted: list[str] = []
    jail_files: list[Path] = []
    try:
        if forensic_dir is None:
            raise ForensicCaptureError("forensic capture disabled")
        if not vm_valid:
            raise ForensicCaptureError("vm_id must match [A-Za-z0-9][A-Za-z0-9_-]{0,63}")
        if type(max_snapshot_bytes) is not int or max_snapshot_bytes <= 0:
            raise ForensicCaptureError("max_snapshot_bytes must be a positive integer")
        if type(max_retained_snapshots) is not int or max_retained_snapshots <= 0:
            raise ForensicCaptureError("max_retained_snapshots must be a positive integer")
        for timeout in (api_timeout_s, snapshot_timeout_s):
            if isinstance(timeout, bool) or not 0 < float(timeout) <= 600:
                raise ForensicCaptureError("timeouts must be in (0, 600] seconds")
        root = _validate_root(forensic_dir)
        jail = _validate_jail_root(jail_root)
        if jail is not None and (root.is_relative_to(jail) or jail.is_relative_to(root)):
            raise ForensicCaptureError("forensic_dir and jail_root must not overlap")
        sock = _validate_socket(api_sock, jail)
        telemetry = _telemetry_json(host_telemetry)
        safe_reason = _safe_text(str(reason), _MAX_REASON_CHARS) or "unspecified"
        captured_at = now if now is not None else datetime.now(UTC)
        if captured_at.tzinfo is None:
            captured_at = captured_at.replace(tzinfo=UTC)
        captured_at = captured_at.astimezone(UTC)

        # Freeze first: a paused guest cannot observe or race the capture.
        _api_call(sock, "PATCH", "/vm", {"state": "Paused"}, api_timeout_s)
        paused = True

        evicted += _evict(root, max_retained_snapshots - 1)
        capture_dir = _new_capture_dir(root, vm_label, captured_at)
        snap_dest = capture_dir / _VMSTATE_NAME
        mem_dest = capture_dir / _MEM_NAME
        if jail is not None:
            tag = capture_dir.name
            snap_src = jail / f"{tag}-{_VMSTATE_NAME}"
            mem_src = jail / f"{tag}-{_MEM_NAME}"
            for existing in (snap_src, mem_src):
                if os.path.lexists(existing):
                    raise ForensicCaptureError("jail snapshot path already exists")
            # Only names verified absent are ours to clean up on failure.
            jail_files = [snap_src, mem_src]
            fc_snap, fc_mem = snap_src.name, mem_src.name
        else:
            snap_src, mem_src = snap_dest, mem_dest
            fc_snap, fc_mem = str(snap_dest), str(mem_dest)

        started = time.monotonic()
        _api_call(
            sock,
            "PUT",
            "/snapshot/create",
            {"snapshot_type": "Full", "snapshot_path": fc_snap, "mem_file_path": fc_mem},
            snapshot_timeout_s,
        )
        elapsed_ms = int((time.monotonic() - started) * 1000)

        snap_size = _regular_size(snap_src)
        mem_size = _regular_size(mem_src)
        if snap_size + mem_size > max_snapshot_bytes:
            raise ForensicCaptureError("snapshot exceeds max_snapshot_bytes")
        _collect(snap_src, snap_dest, max_snapshot_bytes)
        snap_sha, snap_bytes = _sha256_file(snap_dest, max_snapshot_bytes)
        _collect(mem_src, mem_dest, max_snapshot_bytes - snap_bytes)
        jail_files = []
        mem_sha, mem_bytes = _sha256_file(mem_dest, max_snapshot_bytes - snap_bytes)
        for artifact in (snap_dest, mem_dest):
            with contextlib.suppress(OSError):
                os.chmod(artifact, 0o400)
        manifest: dict[str, object] = {
            "schema": "swarmlab.forensic-snapshot.v1",
            "vm_id": vm_label,
            "reason": safe_reason,
            "captured_at": captured_at.isoformat().replace("+00:00", "Z"),
            "paused": True,
            "snapshot_type": "Full",
            "snapshot_path": _VMSTATE_NAME,
            "mem_file_path": _MEM_NAME,
            "snapshot_bytes": snap_bytes,
            "mem_bytes": mem_bytes,
            "snapshot_sha256": snap_sha,
            "mem_sha256": mem_sha,
            "capture_ms": elapsed_ms,
        }
        if telemetry is not None:
            manifest["host_telemetry"] = telemetry
        manifest_path = capture_dir / MANIFEST_NAME
        _atomic_write_json(manifest_path, manifest)
        evicted += _evict(root, max_retained_snapshots, protect=capture_dir)
        return ForensicSnapshotResult(
            ok=True,
            vm_id=vm_label,
            paused=True,
            capture_dir=capture_dir,
            manifest_path=manifest_path,
            snapshot_path=snap_dest,
            mem_file_path=mem_dest,
            snapshot_bytes=snap_bytes,
            mem_bytes=mem_bytes,
            snapshot_sha256=snap_sha,
            mem_sha256=mem_sha,
            evicted=tuple(evicted),
        )
    except Exception as exc:
        # Fail safe: clean partial artifacts we own and report, never raise.
        for leftover in jail_files:
            with contextlib.suppress(OSError):
                if os.path.lexists(leftover):
                    leftover.unlink()
        if capture_dir is not None:
            with contextlib.suppress(OSError):
                _remove_tree(capture_dir)
        if isinstance(exc, ForensicCaptureError):
            message = str(exc)
        elif isinstance(exc, TimeoutError):
            message = "firecracker API timed out"
        elif isinstance(exc, (OSError, http.client.HTTPException)):
            message = f"firecracker API or filesystem error: {type(exc).__name__}"
        else:
            message = f"forensic capture failed: {type(exc).__name__}"
        return ForensicSnapshotResult(
            ok=False,
            vm_id=vm_label,
            paused=paused,
            error=_safe_text(message, _MAX_ERROR_CHARS),
            evicted=tuple(evicted),
        )
