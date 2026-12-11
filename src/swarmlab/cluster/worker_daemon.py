"""Node-local Firecracker worker. Bind on loopback or a private IPv4 interface.

Systemd deployment notes:
- Always set `KillMode=control-group` in the service unit so stopping or restarting
  the worker daemon terminates every jailed Firecracker child in its cgroup tree.
- Provide `SWARMLAB_WORKER_TOKEN` (at least 32 bytes) via a `0600` EnvironmentFile.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import hmac
import ipaddress
import json
import os
import re
import shlex
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Generator
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import FrameType
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from swarmlab.adapters.flashprove import DEFAULT_ALLOWED_PATHS, DEFAULT_FROZEN_PATHS
from swarmlab.sandbox.firecracker import (
    RAMDISK,
    FirecrackerBackend,
    FirecrackerInteractiveSession,
    FirecrackerSnapshotPool,
    GuestTimeoutError,
    GuestTransportError,
)
from swarmlab.sandbox.patch_guard import inspect_unified_diff
from swarmlab.sandbox.protocol import ExecutionRequest

MIN_WORKER_TOKEN_BYTES = 32
_ASCII_DECIMAL_RE = re.compile(r"^[0-9]+$", re.ASCII)
_COPY_CHUNK_BYTES = 65536


class MirrorError(RuntimeError):
    """Raised when a local mirror or allowed git remote fails checkout or verification."""


class _Repo(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    repo_path: str | None = None
    repo_url: str | None = None
    base_sha: str | None = Field(default=None, pattern=r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
    vcpus: int = Field(default=2, ge=1, le=8)
    mem_mib: int = Field(default=2048, ge=128, le=8192)

    @model_validator(mode="after")
    def check_source(self) -> _Repo:
        if self.repo_path is not None and self.repo_url is not None:
            raise ValueError("select one source")
        if self.base_sha and not (self.repo_path or self.repo_url):
            raise ValueError("base commit requires a source")
        return self


class _Create(_Repo):
    work_mib: int = Field(default=512, ge=32, le=4096)
    use_snapshot: bool = True
    bridge_gateway: bool = False
    vsock_port: int = Field(default=18900, ge=1, le=65535)


class _Verify(_Repo):
    patch: str = Field(default="", max_length=1048576)
    verify_cmd: str = Field(min_length=1, max_length=65536)
    timeout_s: int = Field(default=120, ge=1, le=1800)


class _Exec(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    cmd: str = Field(min_length=1, max_length=65535)
    cwd: str = Field(default="/work/repo", min_length=1, max_length=4096)
    timeout_s: int = Field(default=120, ge=1, le=1800)


class _HTTPError(Exception):
    def __init__(self, code: int, reason: str) -> None:
        super().__init__(reason)
        self.code = code


@dataclass
class _Slot:
    vm: FirecrackerInteractiveSession
    mem_mib: int
    work_mib: int
    lock: threading.Lock = field(default_factory=threading.Lock)
    touched: float = field(default_factory=time.monotonic)


class _Server(ThreadingHTTPServer):
    # Join request handlers before closing the session registry.
    daemon_threads = False

    def __init__(
        self, address: tuple[str, int], handler: type[BaseHTTPRequestHandler], limit: int
    ) -> None:
        self.clients = threading.BoundedSemaphore(limit)
        super().__init__(address, handler)

    def process_request(
        self, request: socket.socket | tuple[bytes, socket.socket], client_address: object
    ) -> None:
        if not self.clients.acquire(False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.clients.release()
            raise

    def process_request_thread(
        self, request: socket.socket | tuple[bytes, socket.socket], client_address: object
    ) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.clients.release()


def _validate_token(token: object) -> bytes:
    if not isinstance(token, str):
        raise ValueError(f"worker token must be at least {MIN_WORKER_TOKEN_BYTES} bytes")
    encoded = token.encode("utf-8")
    if len(encoded) < MIN_WORKER_TOKEN_BYTES or not token.strip():
        raise ValueError(f"worker token must be at least {MIN_WORKER_TOKEN_BYTES} bytes")
    return encoded


def _read_meminfo_mib() -> tuple[int, int]:
    text = Path("/proc/meminfo").read_text(encoding="utf-8")
    total_m = re.search(r"^MemTotal:\s+(\d+) kB", text, re.MULTILINE)
    avail_m = re.search(r"^MemAvailable:\s+(\d+) kB", text, re.MULTILINE)
    total_mib = int(total_m[1]) // 1024 if total_m else 0
    avail_mib = int(avail_m[1]) // 1024 if avail_m else 0
    return total_mib, avail_mib


def _read_cgroup_mem_mib() -> tuple[int | None, int]:
    """Return (memory_max_mib, memory_current_mib) for the current cgroup v2, or (None, 0)."""
    try:
        cg_text = Path("/proc/self/cgroup").read_text(encoding="utf-8")
    except OSError:
        return None, 0
    cg_rel: str | None = None
    for line in cg_text.splitlines():
        if line.startswith("0::"):
            cg_rel = line[3:].strip().lstrip("/")
            break
    if cg_rel is None:
        return None, 0
    cg_dir = Path("/sys/fs/cgroup") / cg_rel if cg_rel else Path("/sys/fs/cgroup")
    try:
        raw_max = (cg_dir / "memory.max").read_text(encoding="utf-8").strip()
    except OSError:
        return None, 0
    if raw_max == "max" or not raw_max.isdigit():
        return None, 0
    limit_mib = int(raw_max) >> 20
    current_mib = 0
    with contextlib.suppress(OSError, ValueError):
        raw_cur = (cg_dir / "memory.current").read_text(encoding="utf-8").strip()
        if raw_cur.isdigit():
            current_mib = int(raw_cur) >> 20
    return limit_mib, current_mib


def _statvfs_mib(path: Path) -> tuple[int, int]:
    st = os.statvfs(path)
    total_mib = (st.f_blocks * st.f_frsize) >> 20
    free_mib = (st.f_bavail * st.f_frsize) >> 20
    return total_mib, free_mib


def _is_memory_backed_fs(path: Path) -> bool:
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
    return best_fstype in ("tmpfs", "ramfs")


def _dir_size_bytes(path: Path) -> int:
    total = 0
    for root_dir, _dirs, files in os.walk(path, followlinks=False):
        for name in files:
            entry = Path(root_dir) / name
            with contextlib.suppress(OSError):
                st = os.lstat(entry)
                if stat.S_ISREG(st.st_mode):
                    total += st.st_size
    return total


def _trusted_uids() -> set[int]:
    euid = os.geteuid()
    return {0} if euid == 0 else {0, euid}


def _copy_git_dir_from_fd(
    src_dir_fd: int,
    dst_dir: Path,
    *,
    allowed_uids: set[int],
    max_bytes: int,
) -> int:
    """Copy a validated git directory strictly via dir_fd + O_NOFOLLOW without path reopens."""
    total_bytes = 0

    def walk_copy(cur_fd: int, target_dir: Path, *, is_top: bool) -> None:
        nonlocal total_bytes
        target_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        dup_fd = os.dup(cur_fd)
        try:
            scandir_it = os.scandir(dup_fd)
        except OSError as exc:
            os.close(dup_fd)
            raise MirrorError("failed to read pinned mirror directory") from exc
        try:
            with scandir_it as entries:
                names = [entry.name for entry in entries]
        except OSError as exc:
            raise MirrorError("failed to read pinned mirror directory") from exc
        for name in names:
            if name in (".", ".."):
                continue
            if is_top and name == "hooks":
                continue
            # Probe whether child is directory or regular file strictly via dir_fd + O_NOFOLLOW.
            try:
                child_fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=cur_fd)
            except OSError as exc:
                raise MirrorError("mirror contains symlink or unreadable entry") from exc
            try:
                st = os.fstat(child_fd)
                if st.st_uid not in allowed_uids:
                    raise ValueError("mirror descendant owner not permitted")
                if (st.st_mode & 0o022) != 0:
                    raise ValueError("mirror descendant permissions too permissive")
                if stat.S_ISDIR(st.st_mode):
                    walk_copy(child_fd, target_dir / name, is_top=False)
                elif stat.S_ISREG(st.st_mode):
                    total_bytes += st.st_size
                    if total_bytes > max_bytes:
                        raise MirrorError("mirror exceeds staging disk budget")
                    dst_file = target_dir / name
                    dst_fd = os.open(
                        dst_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600
                    )
                    try:
                        while True:
                            chunk = os.read(child_fd, _COPY_CHUNK_BYTES)
                            if not chunk:
                                break
                            view = memoryview(chunk)
                            written = 0
                            while written < len(view):
                                n = os.write(dst_fd, view[written:])
                                if n <= 0:
                                    raise OSError("short write staging mirror")
                                written += n
                        os.fchmod(dst_fd, 0o400)
                    finally:
                        os.close(dst_fd)
                else:
                    raise ValueError("mirror contains non-regular file")
            finally:
                os.close(child_fd)

    # If the mirror is a non-bare working tree containing .git/, stage only .git/.
    git_sub_fd: int | None = None
    try:
        git_sub_fd = os.open(
            ".git", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=src_dir_fd
        )
    except OSError:
        git_sub_fd = None

    if git_sub_fd is not None:
        try:
            st = os.fstat(git_sub_fd)
            if st.st_uid not in allowed_uids:
                raise ValueError("mirror .git owner not permitted")
            if (st.st_mode & 0o022) != 0:
                raise ValueError("mirror .git permissions too permissive")
            walk_copy(git_sub_fd, dst_dir, is_top=True)
        finally:
            os.close(git_sub_fd)
    else:
        walk_copy(src_dir_fd, dst_dir, is_top=True)
    return total_bytes


class ClusterWorkerDaemon:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 18910,
        *,
        token: str,
        allow_insecure_wildcard: bool = False,
        pool: FirecrackerSnapshotPool | None = None,
        backend: FirecrackerBackend | None = None,
        repo_root: Path = Path("/srv/persist/repos"),
        allowed_repo_urls: tuple[str, ...] = (),
        max_sessions: int = 4,
        idle_seconds: float = 600,
        patch_paths: tuple[str, ...] = DEFAULT_ALLOWED_PATHS,
        frozen_paths: tuple[str, ...] = DEFAULT_FROZEN_PATHS,
        min_host_free_mem_mib: int = 1024,
        min_ramdisk_free_mib: int = 512,
        mem_overhead_mib: int = 256,
        max_mem_budget_mib: int | None = None,
        max_staging_mib: int = 256,
        sweep_on_start: bool = True,
    ) -> None:
        ip = ipaddress.IPv4Address(host)
        private = ip.is_loopback or any(
            ip in ipaddress.IPv4Network(net)
            for net in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
        )
        if not private and not (ip.is_unspecified and allow_insecure_wildcard):
            raise ValueError("bind to private IPv4 or loopback")
        self.token = _validate_token(token)
        if max_sessions < 1 or idle_seconds <= 0:
            raise ValueError("invalid worker limits")
        if (
            min_host_free_mem_mib < 0
            or min_ramdisk_free_mib < 0
            or mem_overhead_mib < 0
            or max_staging_mib < 1
            or (max_mem_budget_mib is not None and max_mem_budget_mib < 1)
        ):
            raise ValueError("invalid resource headroom limits")
        for url in allowed_repo_urls:
            parts = urlsplit(url)
            if (
                parts.scheme != "https"
                or not parts.hostname
                or parts.username
                or parts.password
                or parts.query
                or parts.fragment
            ):
                raise ValueError("repo allowlist requires credential-free HTTPS URLs")
        self.pool = pool or FirecrackerSnapshotPool()
        self.backend = backend or FirecrackerBackend()
        self.repo_root = repo_root.resolve()
        self.urls = frozenset(allowed_repo_urls)
        self.patch_paths = patch_paths
        self.frozen_paths = frozen_paths
        self.node = socket.gethostname()
        self.max_sessions = max_sessions
        self.idle_seconds = idle_seconds
        self.min_host_free_mem_mib = min_host_free_mem_mib
        self.min_ramdisk_free_mib = min_ramdisk_free_mib
        self.mem_overhead_mib = mem_overhead_mib
        self.max_mem_budget_mib = max_mem_budget_mib
        self.max_staging_mib = max_staging_mib
        self.sweep_on_start = sweep_on_start
        self.capacity = threading.BoundedSemaphore(max_sessions)
        self.lock = threading.Lock()
        self.sessions: dict[str, _Slot] = {}
        self._reserved_mem_mib = 0
        self._reserved_ramdisk_mib = 0
        self.stop_event = threading.Event()
        self.server = _Server((host, port), self._handler(), 2 * max_sessions + 8)
        self.thread = threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.1}
        )
        self.reaper = threading.Thread(target=self._reap)

    @property
    def port(self) -> int:
        return self.server.server_port

    def start(self) -> None:
        self.pool.acquire_namespace_lock()
        try:
            if self.sweep_on_start:
                self.pool.sweep_orphans()
            self.thread.start()
            self.reaper.start()
        except BaseException:
            self.pool.release_namespace_lock()
            raise

    def close(self) -> None:
        self.stop_event.set()
        if self.thread.is_alive():
            self.server.shutdown()
            self.thread.join()
        self.server.server_close()
        if self.reaper.is_alive():
            self.reaper.join()
        for sid in list(self.sessions):
            self._delete(sid)
        self.pool.close()

    def _acquire(self) -> None:
        if not self.capacity.acquire(blocking=False):
            raise _HTTPError(429, "worker at capacity")

    def _reserve_resources(
        self,
        mem_mib: int,
        work_mib: int,
        *,
        include_snapshot_cache: bool,
        has_repo: bool = False,
    ) -> tuple[int, int]:
        req_mem = mem_mib + self.mem_overhead_mib
        snapshot_disk = (mem_mib + work_mib) if include_snapshot_cache else 0
        staging_disk = (2 * self.max_staging_mib) if has_repo else 0
        req_disk = work_mib + snapshot_disk + staging_disk
        with self.lock:
            mem_total, mem_avail = _read_meminfo_mib()
            cg_limit, cg_current = _read_cgroup_mem_mib()
            ramdisk_total, ramdisk_free = _statvfs_mib(self.pool.ramdisk)
            is_tmpfs = _is_memory_backed_fs(self.pool.ramdisk)

            mem_ceiling = mem_total
            effective_mem_avail = mem_avail
            if cg_limit is not None:
                mem_ceiling = min(mem_ceiling, cg_limit)
                effective_mem_avail = min(effective_mem_avail, max(0, cg_limit - cg_current))

            active_mem = sum(s.mem_mib + self.mem_overhead_mib for s in self.sessions.values())
            active_mem_growth = sum(
                max(0, (s.mem_mib + self.mem_overhead_mib) - s.vm.resident_mem_mib())
                for s in self.sessions.values()
            )
            active_work = sum(s.work_mib for s in self.sessions.values())
            active_work_growth = sum(
                max(0, s.work_mib - s.vm.work_disk_allocated_mib()) for s in self.sessions.values()
            )
            snap_usage = self.pool.snapshot_disk_usage_mib()

            tmpfs_total_mem = (
                (active_work + snap_usage + self._reserved_ramdisk_mib + req_disk)
                if is_tmpfs
                else 0
            )
            tmpfs_growth_mem = (
                (active_work_growth + self._reserved_ramdisk_mib + req_disk) if is_tmpfs else 0
            )

            total_mem_committed = active_mem + self._reserved_mem_mib + req_mem + tmpfs_total_mem
            growth_mem_needed = (
                active_mem_growth + self._reserved_mem_mib + req_mem + tmpfs_growth_mem
            )

            if (
                self.max_mem_budget_mib is not None
                and total_mem_committed > self.max_mem_budget_mib
            ):
                raise _HTTPError(429, "worker memory budget exceeded")
            if growth_mem_needed + self.min_host_free_mem_mib > effective_mem_avail:
                raise _HTTPError(429, "insufficient host memory")
            if total_mem_committed + self.min_host_free_mem_mib > mem_ceiling:
                raise _HTTPError(429, "host memory commitment limit exceeded")
            if (
                active_work_growth
                + self._reserved_ramdisk_mib
                + req_disk
                + self.min_ramdisk_free_mib
                > ramdisk_free
            ):
                raise _HTTPError(429, "insufficient ramdisk space")
            if (
                active_work
                + snap_usage
                + self._reserved_ramdisk_mib
                + req_disk
                + self.min_ramdisk_free_mib
                > ramdisk_total
            ):
                raise _HTTPError(429, "ramdisk commitment limit exceeded")
            self._reserved_mem_mib += req_mem
            self._reserved_ramdisk_mib += req_disk
        return req_mem, req_disk

    def _release_resources(self, req_mem: int, req_disk: int) -> None:
        with self.lock:
            self._reserved_mem_mib = max(0, self._reserved_mem_mib - req_mem)
            self._reserved_ramdisk_mib = max(0, self._reserved_ramdisk_mib - req_disk)

    def _open_verified_mirror_fd(self, raw_path: str) -> tuple[int, Path, tuple[int, int]]:
        """Validate repo_root ancestors, repo_root, and descendants; return pinned open dir_fd."""
        if "\x00" in raw_path:
            raise ValueError("mirror not permitted")
        candidate = Path(raw_path)
        if not candidate.is_absolute():
            raise ValueError("mirror not permitted")
        try:
            rel = candidate.relative_to(self.repo_root)
        except ValueError as exc:
            raise ValueError("mirror not permitted") from exc
        if not rel.parts or any(part in ("", ".", "..") for part in rel.parts):
            raise ValueError("mirror not permitted")

        allowed_uids = _trusted_uids()
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        root_parts = self.repo_root.parts
        if not root_parts or root_parts[0] != "/":
            raise ValueError("mirror root must be absolute")

        try:
            cur_fd = os.open("/", flags)
        except OSError as exc:
            raise ValueError("mirror not permitted") from exc

        try:
            # Walk ancestors of repo_root down to repo_root itself with O_NOFOLLOW.
            for idx, part in enumerate(root_parts[1:]):
                is_repo_root = idx == len(root_parts) - 2
                try:
                    next_fd = os.open(part, flags, dir_fd=cur_fd)
                except OSError as exc:
                    raise ValueError("mirror not permitted") from exc
                os.close(cur_fd)
                cur_fd = next_fd
                st = os.fstat(cur_fd)
                if not stat.S_ISDIR(st.st_mode):
                    raise ValueError("mirror not permitted")
                if st.st_uid not in allowed_uids:
                    raise ValueError("mirror root owner not permitted")
                if is_repo_root:
                    if (st.st_mode & 0o022) != 0:
                        raise ValueError("mirror root permissions too permissive")
                else:
                    if (st.st_mode & 0o022) != 0 and (st.st_mode & stat.S_ISVTX) == 0:
                        raise ValueError("mirror parent permissions too permissive")

            # Walk descendant path components strictly under repo_root.
            for part in rel.parts:
                try:
                    next_fd = os.open(part, flags, dir_fd=cur_fd)
                except OSError as exc:
                    raise ValueError("mirror not permitted") from exc
                os.close(cur_fd)
                cur_fd = next_fd
                st = os.fstat(cur_fd)
                if not stat.S_ISDIR(st.st_mode):
                    raise ValueError("mirror not permitted")
                if (st.st_mode & 0o022) != 0:
                    raise ValueError("mirror permissions too permissive")
                if st.st_uid not in allowed_uids:
                    raise ValueError("mirror owner not permitted")

            final_st = os.fstat(cur_fd)
            mirror = self.repo_root.joinpath(*rel.parts)
            return cur_fd, mirror, (final_st.st_dev, final_st.st_ino)
        except BaseException:
            os.close(cur_fd)
            raise

    def _checkout(self, req: _Repo, dest: Path) -> tuple[str | None, str | None]:
        trusted_mirror: list[str] = []
        staged_mirror: Path | None = None
        checkout_identity: str | None = None
        if req.repo_path is not None:
            mirror_fd, mirror, _mirror_id = self._open_verified_mirror_fd(req.repo_path)
            staged_mirror = dest.parent / f".mirror-{uuid.uuid4().hex[:8]}"
            staged_mirror.mkdir(mode=0o700)
            try:
                _copy_git_dir_from_fd(
                    mirror_fd,
                    staged_mirror,
                    allowed_uids=_trusted_uids(),
                    max_bytes=self.max_staging_mib * 1024 * 1024,
                )
            except BaseException:
                shutil.rmtree(staged_mirror, ignore_errors=True)
                raise
            finally:
                os.close(mirror_fd)
            trusted_mirror = ["-c", f"safe.directory={staged_mirror}"]
            fetch_source = staged_mirror.as_uri()
            checkout_identity = mirror.as_uri()
            proto = "file"
        elif req.repo_url is not None:
            if req.repo_url not in self.urls:
                raise ValueError("remote not permitted")
            fetch_source, checkout_identity, proto = req.repo_url, req.repo_url, "https"
        else:
            dest.mkdir()
            return None, None
        # Never run hooks, credentials, external transports, or configured filters.
        env = {
            "PATH": os.defpath,
            "HOME": "/nonexistent",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_ALLOW_PROTOCOL": proto,
            "GIT_TERMINAL_PROMPT": "0",
        }

        def git(*args: str) -> str:
            try:
                result = subprocess.run(
                    [
                        "git",
                        *trusted_mirror,
                        "-c",
                        "core.hooksPath=/dev/null",
                        "-c",
                        "http.followRedirects=false",
                        "-C",
                        str(dest),
                        *args,
                    ],
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    timeout=120,
                    check=True,
                )
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                raise MirrorError("mirror git operation failed") from exc
            return result.stdout.decode().strip()

        try:
            dest.mkdir()
            git("init", "-q", "--template=")
            git(
                "fetch",
                "--depth=1",
                "--no-tags",
                "--no-recurse-submodules",
                "--",
                fetch_source,
                req.base_sha or "HEAD",
            )
            sha = git("rev-parse", "FETCH_HEAD^{commit}")
            if req.base_sha and sha != req.base_sha:
                raise MirrorError("mirror returned the wrong commit")
            git("checkout", "-q", "--detach", sha)
            # FETCH_HEAD embeds host paths. The guest needs only the detached commit.
            (dest / ".git" / "FETCH_HEAD").unlink()
            if _dir_size_bytes(dest) > self.max_staging_mib * 1024 * 1024:
                raise MirrorError("checkout exceeds staging disk budget")
            return sha, checkout_identity
        finally:
            if staged_mirror is not None:
                shutil.rmtree(staged_mirror, ignore_errors=True)

    @contextlib.contextmanager
    def _workspace(self, req: _Repo) -> Generator[tuple[Path, str | None, str | None]]:
        with tempfile.TemporaryDirectory(dir=self.pool.ramdisk, prefix="checkout-") as tmp:
            dest = Path(tmp) / "repo"
            sha, source = self._checkout(req, dest)
            yield dest, sha, source

    def _create(self, req: _Create) -> dict[str, object]:
        self._acquire()
        req_mem = 0
        req_disk = 0
        vm: FirecrackerInteractiveSession | None = None
        try:
            req_mem, req_disk = self._reserve_resources(
                req.mem_mib,
                req.work_mib,
                include_snapshot_cache=req.use_snapshot,
                has_repo=bool(req.repo_path or req.repo_url),
            )
            with self._workspace(req) as (dest, sha, source):
                vm = self.pool.create(
                    dest if source else None,
                    base_sha=sha,
                    checkout_identity=source,
                    vcpus=req.vcpus,
                    mem_mib=req.mem_mib,
                    work_mib=req.work_mib,
                    use_snapshot=req.use_snapshot,
                    bridge_gateway=req.bridge_gateway,
                    vsock_port=req.vsock_port,
                )
            sid = uuid.uuid4().hex
            with self.lock:
                self.sessions[sid] = _Slot(vm, mem_mib=req.mem_mib, work_mib=req.work_mib)
                self._reserved_mem_mib = max(0, self._reserved_mem_mib - req_mem)
                self._reserved_ramdisk_mib = max(0, self._reserved_ramdisk_mib - req_disk)
                req_mem = 0
                req_disk = 0
            return {
                "session_id": sid,
                "node": self.node,
                "boot_ms": vm.boot_ms,
                "guest_cid": vm.guest_cid,
                "restored_from_snapshot": vm.restored_from_snapshot,
            }
        except BaseException:
            if vm is not None:
                vm.close()
            if req_mem or req_disk:
                self._release_resources(req_mem, req_disk)
            self.capacity.release()
            raise

    def _verify(self, req: _Verify) -> dict[str, object]:
        """Run one-shot verification and return daemon-attested metadata plus raw runner receipt.

        Output is daemon-attested execution metadata, not frontier evidence until a trusted
        Witness independently replays and binds the problem specification.
        """
        self._acquire()
        req_mem = 0
        req_disk = 0
        try:
            req_mem, req_disk = self._reserve_resources(
                req.mem_mib,
                512,
                include_snapshot_cache=False,
                has_repo=bool(req.repo_path or req.repo_url),
            )
            with self._workspace(req) as (dest, sha, _):
                script = req.verify_cmd
                if req.patch:
                    if (
                        not sha
                        or not inspect_unified_diff(
                            req.patch, self.patch_paths, self.frozen_paths
                        ).ok
                    ):
                        raise ValueError("patch rejected")
                    with tempfile.NamedTemporaryFile(
                        dir=dest, mode="w", encoding="utf-8", delete=False
                    ) as patch:
                        patch.write(req.patch)
                    name = shlex.quote(Path(patch.name).name)
                    script = f"git apply --index -- {name} && rm -- {name} && (\n{script}\n)"
                backend = replace(self.backend, vcpus=req.vcpus, mem_mib=req.mem_mib)
                try:
                    receipt, environment_digest = backend.run_verified_receipt(
                        ExecutionRequest(dest, ("bash", "-c", script), req.timeout_s, {})
                    )
                except ValidationError as exc:
                    raise _HTTPError(502, "invalid runner receipt") from exc
                return {
                    "environment_digest": environment_digest,
                    "base_sha": sha,
                    "patch_sha256": hashlib.sha256(req.patch.encode("utf-8")).hexdigest(),
                    "verify_cmd_sha256": hashlib.sha256(req.verify_cmd.encode("utf-8")).hexdigest(),
                    "runner_receipt": receipt.model_dump(),
                }
        finally:
            if req_mem or req_disk:
                self._release_resources(req_mem, req_disk)
            self.capacity.release()

    def _delete(self, sid: str, *, expired: bool = False) -> None:
        with self.lock:
            slot = self.sessions.get(sid)
            if not slot or (expired and time.monotonic() - slot.touched < self.idle_seconds):
                if expired:
                    return
                raise _HTTPError(404, "unknown session")
            if not slot.lock.acquire(False):
                if expired:
                    return
                raise _HTTPError(409, "session busy")
            del self.sessions[sid]
        try:
            slot.vm.close()
        finally:
            slot.lock.release()
            self.capacity.release()

    def _reap(self) -> None:
        while not self.stop_event.wait(min(5, self.idle_seconds / 2)):
            with self.lock:
                ids = list(self.sessions)
            for sid in ids:
                self._delete(sid, expired=True)

    def _health(self) -> dict[str, object]:
        _, ram_free_mib = _read_meminfo_mib()
        _, ramdisk_free_mib = _statvfs_mib(self.pool.ramdisk)
        with self.lock:
            count = len(self.sessions)
        return {
            "ok": True,
            "node": self.node,
            "vcpus": os.cpu_count() or 1,
            "ram_free_mib": ram_free_mib,
            "ramdisk_free_mib": ramdisk_free_mib,
            "active_sessions": count,
            "max_sessions": self.max_sessions,
            "snapshots_cached": self.pool.cached(),
        }

    def _route(self, method: str, path: str, raw: bytes) -> dict[str, object]:
        if (method, path) == ("GET", "/v1/health"):
            return self._health()
        if (method, path) == ("POST", "/v1/sessions"):
            return self._create(_Create.model_validate_json(raw))
        if (method, path) == ("POST", "/v1/verify"):
            return self._verify(_Verify.model_validate_json(raw))
        match = re.fullmatch(r"/v1/sessions/([0-9a-f]{32})(?:/(exec|diff))?", path)
        if not match:
            raise _HTTPError(404, "unknown endpoint")
        sid, action = match.groups()
        if method == "DELETE" and not action:
            self._delete(sid)
            return {"ok": True, "session_id": sid}
        if method != "POST" or action not in ("exec", "diff"):
            raise _HTTPError(404, "unknown endpoint")
        with self.lock:
            slot = self.sessions.get(sid)
            if not slot:
                raise _HTTPError(404, "unknown session")
            if not slot.lock.acquire(False):
                raise _HTTPError(409, "session busy")
        evicted_on_timeout = False
        try:
            if action == "diff":
                return slot.vm.git_diff()
            req = _Exec.model_validate_json(raw)
            return slot.vm.exec(req.cmd, req.cwd, req.timeout_s).model_dump()
        except GuestTimeoutError:
            with self.lock:
                if self.sessions.get(sid) is slot:
                    del self.sessions[sid]
                    evicted_on_timeout = True
            slot.vm.close()
            raise
        finally:
            with self.lock:
                slot.touched = time.monotonic()
                slot.lock.release()
            if evicted_on_timeout:
                self.capacity.release()

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        owner = self

        class Handler(BaseHTTPRequestHandler):
            timeout = 10

            def handle(self) -> None:
                # Inactivity timeouts alone do not bound a trickle of header/body bytes.
                def expire() -> None:
                    with contextlib.suppress(OSError):
                        self.connection.shutdown(socket.SHUT_RDWR)

                self.read_deadline = threading.Timer(15, expire)
                self.read_deadline.start()
                try:
                    super().handle()
                finally:
                    self.read_deadline.cancel()
                    self.read_deadline.join()

            def log_message(self, format: str, *args: object) -> None:
                pass

            def respond(self) -> None:
                code = 200
                try:
                    if not hmac.compare_digest(
                        self.headers.get("X-Swarmlab-Worker-Token", "").encode("utf-8"),
                        owner.token,
                    ):
                        raise _HTTPError(401, "unauthorized")
                    if self.headers.get_all("Transfer-Encoding"):
                        raise _HTTPError(400, "invalid framing")
                    cl_headers = self.headers.get_all("Content-Length") or []
                    if len(cl_headers) > 1:
                        raise _HTTPError(400, "invalid framing")
                    if cl_headers:
                        raw_cl = cl_headers[0]
                        if not _ASCII_DECIMAL_RE.fullmatch(raw_cl):
                            raise _HTTPError(400, "invalid framing")
                        size = int(raw_cl, 10)
                    else:
                        size = 0
                    if not 0 <= size <= 2 << 20:
                        raise _HTTPError(413, "invalid request size")
                    body = self.rfile.read(size)
                    if len(body) != size:
                        raise _HTTPError(400, "incomplete request")
                    self.read_deadline.cancel()
                    payload = owner._route(self.command, self.path, body)
                except _HTTPError as exc:
                    code, payload = exc.code, {"error": str(exc)}
                except GuestTimeoutError:
                    code, payload = 504, {"error": "guest execution timed out"}
                except (GuestTransportError, MirrorError):
                    code, payload = 502, {"error": "upstream guest or mirror failure"}
                except (ValidationError, ValueError):
                    code, payload = 400, {"error": "invalid request"}
                except Exception:
                    code, payload = 503, {"error": "worker operation failed"}
                data = json.dumps(payload, allow_nan=False).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = do_DELETE = respond

        return Handler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18910)
    parser.add_argument("--allow-insecure-wildcard", action="store_true")
    parser.add_argument("--repo-root", type=Path, default=Path("/srv/persist/repos"))
    parser.add_argument("--allow-repo-url", action="append", default=[])
    parser.add_argument(
        "--gateway-port",
        type=int,
        default=18900,
        help="host loopback port for guest inference streams",
    )
    parser.add_argument("--max-sessions", type=int, default=4)
    parser.add_argument("--idle-seconds", type=int, default=600)
    parser.add_argument("--ramdisk", type=Path, default=RAMDISK)
    args = parser.parse_args(argv)
    token = os.environ.get("SWARMLAB_WORKER_TOKEN", "")
    try:
        _validate_token(token)
    except ValueError:
        sys.stderr.write(
            f"Worker startup failed: SWARMLAB_WORKER_TOKEN must be set and at least {MIN_WORKER_TOKEN_BYTES} bytes.\n"
        )
        return 1
    pool = FirecrackerSnapshotPool(
        ramdisk=args.ramdisk,
        gateway_port=args.gateway_port,
        rootfs_path=args.ramdisk / "flashprove-rootfs.ext4",
        kernel_path=args.ramdisk / "vmlinux-6.1.102",
    )
    daemon = ClusterWorkerDaemon(
        args.host,
        args.port,
        token=token,
        allow_insecure_wildcard=args.allow_insecure_wildcard,
        pool=pool,
        backend=FirecrackerBackend(kernel_path=pool.kernel, rootfs_path=pool.rootfs),
        repo_root=args.repo_root,
        allowed_repo_urls=tuple(args.allow_repo_url),
        max_sessions=args.max_sessions,
        idle_seconds=args.idle_seconds,
    )
    stopped = threading.Event()

    def stop(_sig: int, _frame: FrameType | None) -> None:
        stopped.set()

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        daemon.start()
        stopped.wait()
    finally:
        daemon.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
