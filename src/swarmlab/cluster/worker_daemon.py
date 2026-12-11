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


def _statvfs_mib(path: Path) -> tuple[int, int]:
    st = os.statvfs(path)
    total_mib = (st.f_blocks * st.f_frsize) >> 20
    free_mib = (st.f_bavail * st.f_frsize) >> 20
    return total_mib, free_mib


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
        if min_host_free_mem_mib < 0 or min_ramdisk_free_mib < 0 or mem_overhead_mib < 0:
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
        if self.sweep_on_start:
            self.pool.sweep_orphans()
        self.thread.start()
        self.reaper.start()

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

    def _acquire(self) -> None:
        if not self.capacity.acquire(blocking=False):
            raise _HTTPError(429, "worker at capacity")

    def _reserve_resources(
        self, mem_mib: int, work_mib: int, *, include_snapshot_cache: bool
    ) -> tuple[int, int]:
        req_mem = mem_mib + self.mem_overhead_mib
        snapshot_disk = (mem_mib + work_mib) if include_snapshot_cache else 0
        req_disk = work_mib + snapshot_disk
        with self.lock:
            mem_total, mem_avail = _read_meminfo_mib()
            ramdisk_total, ramdisk_free = _statvfs_mib(self.pool.ramdisk)
            active_mem = sum(s.mem_mib + self.mem_overhead_mib for s in self.sessions.values())
            active_work = sum(s.work_mib for s in self.sessions.values())
            snap_usage = self.pool.snapshot_disk_usage_mib()
            if req_mem + self._reserved_mem_mib + self.min_host_free_mem_mib > mem_avail:
                raise _HTTPError(429, "insufficient host memory")
            if (
                active_mem + self._reserved_mem_mib + req_mem + self.min_host_free_mem_mib
                > mem_total
            ):
                raise _HTTPError(429, "host memory commitment limit exceeded")
            if req_disk + self._reserved_ramdisk_mib + self.min_ramdisk_free_mib > ramdisk_free:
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

    def _verify_mirror_dir(self, raw_path: str) -> tuple[Path, tuple[int, int]]:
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
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        try:
            cur_fd = os.open(self.repo_root, flags)
        except OSError as exc:
            raise ValueError("mirror not permitted") from exc
        try:
            st_root = os.fstat(cur_fd)
            if (st_root.st_mode & 0o002) != 0:
                raise ValueError("mirror root permissions too permissive")
            euid = os.geteuid()
            allowed_uids = {0, euid}
            if (st_root.st_mode & 0o022) == 0:
                allowed_uids.add(st_root.st_uid)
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
            mirror_id = (final_st.st_dev, final_st.st_ino)
        finally:
            os.close(cur_fd)
        mirror = self.repo_root.joinpath(*rel.parts)
        try:
            check_st = os.lstat(mirror)
        except OSError as exc:
            raise ValueError("mirror not permitted") from exc
        if (check_st.st_dev, check_st.st_ino) != mirror_id:
            raise MirrorError("mirror changed during validation")
        return mirror, mirror_id

    def _checkout(self, req: _Repo, dest: Path) -> tuple[str | None, str | None]:
        trusted_mirror: list[str] = []
        mirror_check: tuple[Path, tuple[int, int]] | None = None
        if req.repo_path is not None:
            mirror, mirror_id = self._verify_mirror_dir(req.repo_path)
            mirror_check = (mirror, mirror_id)
            trusted_mirror = ["-c", f"safe.directory={mirror}"]
            source = mirror.as_uri()
            proto = "file"
        elif req.repo_url is not None:
            if req.repo_url not in self.urls:
                raise ValueError("remote not permitted")
            source, proto = req.repo_url, "https"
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

        dest.mkdir()
        git("init", "-q", "--template=")
        git(
            "fetch",
            "--depth=1",
            "--no-tags",
            "--no-recurse-submodules",
            "--",
            source,
            req.base_sha or "HEAD",
        )
        if mirror_check is not None:
            mirror_path, expected_id = mirror_check
            try:
                after_st = os.lstat(mirror_path)
            except OSError as exc:
                raise MirrorError("mirror vanished during fetch") from exc
            if (after_st.st_dev, after_st.st_ino) != expected_id:
                raise MirrorError("mirror changed during fetch")
        sha = git("rev-parse", "FETCH_HEAD^{commit}")
        if req.base_sha and sha != req.base_sha:
            raise MirrorError("mirror returned the wrong commit")
        git("checkout", "-q", "--detach", sha)
        # FETCH_HEAD embeds host paths. The guest needs only the detached commit.
        (dest / ".git" / "FETCH_HEAD").unlink()
        return sha, source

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
                req.mem_mib, 512, include_snapshot_cache=False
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
                digest_before = backend.environment_digest()
                try:
                    receipt = backend.run_receipt(
                        ExecutionRequest(dest, ("bash", "-c", script), req.timeout_s, {})
                    )
                except ValidationError as exc:
                    raise _HTTPError(502, "invalid runner receipt") from exc
                digest_after = backend.environment_digest()
                if digest_before != digest_after:
                    raise RuntimeError("execution artifacts changed during run")
                return {
                    "environment_digest": digest_before,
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
                    if (
                        self.headers.get("Transfer-Encoding")
                        or len(self.headers.get_all("Content-Length", [])) > 1
                    ):
                        raise _HTTPError(400, "invalid framing")
                    size = int(self.headers.get("Content-Length", "0"))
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
