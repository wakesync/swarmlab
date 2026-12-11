"""Host-side transports for the golden oneshot and jailed vsockd Firecracker guests."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import hmac
import http.client
import json
import os
import re
import select
import shlex
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Literal, Self, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from swarmlab.contracts.models import SandboxKind
from swarmlab.sandbox.openswarm import scrub_credentials
from swarmlab.sandbox.protocol import ExecutionOutput, ExecutionRequest

RAMDISK = Path("/mnt/ramdisk/openswarm")
KERNEL = RAMDISK / "vmlinux-6.1.102"
ROOTFS = RAMDISK / "flashprove-rootfs.ext4"
RUNNER = Path("/usr/local/bin/fc-flashprove-run")
FIRECRACKER = Path("/usr/local/bin/firecracker")
JAILER = Path("/usr/local/bin/jailer")
DEFAULT_JAILER_UID_BASE = 60000
DEFAULT_JAILER_GID_BASE = 60000
DEFAULT_PARENT_CGROUP = "swarmlab-fc"
DEFAULT_CGROUP_ROOT = Path("/sys/fs/cgroup")
MAX_REPLY = 8 << 20
_SNAPSHOT_FILES = ("vmstate", "mem", "work.ext4")
_VM_ID_RE = re.compile(r"^[A-Za-z0-9-]{1,64}$")
_CGROUP_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_SNAPSHOT_KEY_RE = re.compile(r"^[0-9a-f]{64}$")


class GuestTimeoutError(RuntimeError):
    """Raised when a guest command exceeds the host-side execution deadline."""


class GuestTransportError(RuntimeError):
    """Raised when the guest vsock transport returns malformed or truncated data."""


def _identity(path: Path) -> tuple[int, ...]:
    st = path.stat()
    # Omit st_ctime_ns: hardlinking read-only artifacts into chroots updates st_ctime_ns
    # (via st_nlink) without modifying file contents.
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


@lru_cache(maxsize=32)
def _file_digest(path: Path, identity: tuple[int, ...]) -> str:
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if _identity(path) != identity:
        raise RuntimeError("artifact changed during hashing")
    return digest


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _digest(files: tuple[Path, ...], config: tuple[object, ...]) -> str:
    parts = [_file_digest(path, _identity(path)) for path in files]
    return hashlib.sha256(json.dumps([parts, config], separators=(",", ":")).encode()).hexdigest()


class CommandResult(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)
    exit_code: int
    stdout: str
    stderr: str
    elapsed_ms: float = Field(ge=0)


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
    sandbox_kind: SandboxKind = field(init=False, default=SandboxKind.OPENSWARM_FIRECRACKER)
    security_acceptance: bool = field(init=False, default=True)

    def is_available(self) -> bool:
        return all(
            p.is_file() for p in (self.runner_bin, self.kernel_path, self.rootfs_path)
        ) and os.access(self.runner_bin, os.X_OK)

    def environment_digest(self) -> str:
        return _digest(
            (self.runner_bin, self.kernel_path, self.rootfs_path),
            ("oneshot", self.vcpus, self.mem_mib),
        )

    def run_receipt(self, request: ExecutionRequest) -> RunReceipt:
        if not self.is_available() or not request.network_disabled:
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
            self.runner_bin.resolve(),
            "--json",
            "--kernel",
            self.kernel_path.resolve(),
            "--rootfs",
            self.rootfs_path.resolve(),
            "--workspace-dir",
            request.workdir.resolve(),
            "--vcpus",
            str(self.vcpus),
            "--mem-mib",
            str(self.mem_mib),
            "--timeout",
            str(request.timeout_seconds),
            "--",
            cmd,
        )
        proc = subprocess.Popen(
            argv,
            cwd="/",
            env={"PATH": "/usr/sbin:/usr/bin:/sbin:/bin", "PYTHONSAFEPATH": "1"},
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )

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
            return receipt
        finally:
            timer.cancel()
            terminate()
            proc.wait()
            timer.join()

    def run(self, request: ExecutionRequest) -> ExecutionOutput:
        digest = self.environment_digest()
        result = self.run_receipt(request)
        if digest != self.environment_digest():
            raise RuntimeError("execution artifacts changed during run")
        return ExecutionOutput(
            result.exit_code,
            scrub_credentials(result.stdout),
            scrub_credentials(result.stderr),
            result.total_ms / 1000,
            result.timed_out,
            self.sandbox_kind,
            True,
            None,
            digest,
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


class FirecrackerInteractiveSession:
    """One jailed Firecracker VM. Device paths resolve inside the chroot root."""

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
        jailer: Path | None = JAILER,
        jailer_uid: int = DEFAULT_JAILER_UID_BASE,
        jailer_gid: int = DEFAULT_JAILER_GID_BASE,
        parent_cgroup: str = DEFAULT_PARENT_CGROUP,
        cgroup_root: Path = DEFAULT_CGROUP_ROOT,
        launcher: Callable[[FirecrackerInteractiveSession], subprocess.Popen[bytes]] | None = None,
        exec_grace_seconds: float = 5.0,
        on_close: Callable[[], None] | None = None,
    ) -> None:
        if not _VM_ID_RE.fullmatch(vm_id):
            raise ValueError("invalid vm identifier")
        if not _CGROUP_NAME_RE.fullmatch(parent_cgroup):
            raise ValueError("invalid parent cgroup name")
        self.vm_id = vm_id
        self.chroot_base = chroot_base.resolve()
        self.firecracker = firecracker.resolve(strict=True)
        self.kernel = kernel.resolve(strict=True)
        self.rootfs = rootfs.resolve(strict=True)
        self.vcpus = vcpus
        self.mem_mib = mem_mib
        self.work_mib = work_mib
        self.base_sha = base_sha
        self.jailer_uid = jailer_uid
        self.jailer_gid = jailer_gid
        self.parent_cgroup = parent_cgroup
        self.cgroup_root = cgroup_root
        self._launcher = launcher
        self._exec_grace_seconds = exec_grace_seconds
        self._on_close = on_close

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
        self.restored_from_snapshot = False
        self.boot_ms = 0.0
        self._proc: subprocess.Popen[bytes] | None = None
        self._vmm_pid: int | None = None
        self._bridge: _GatewayBridge | None = None
        self._closed = False

    def jailer_argv(self) -> list[str]:
        if self.jailer is None:
            raise RuntimeError("jailer is not configured")
        mem_limit_bytes = (self.mem_mib + 256) * 1024 * 1024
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
            "--new-pid-ns",
            "--",
            "--api-sock",
            "api.sock",
        ]

    def _read_vmm_pid(self) -> int | None:
        if self._vmm_pid is not None:
            return self._vmm_pid
        pid_file = self.run_dir / "firecracker.pid"
        if pid_file.is_file():
            with contextlib.suppress(OSError, ValueError):
                pid = int(pid_file.read_text().strip())
                if pid > 1:
                    self._vmm_pid = pid
                    return pid
        if self.cgroup_dir is not None:
            procs_file = self.cgroup_dir / "cgroup.procs"
            if procs_file.is_file():
                with contextlib.suppress(OSError, ValueError):
                    for line in procs_file.read_text().splitlines():
                        pid = int(line.strip())
                        if pid > 1:
                            self._vmm_pid = pid
                            return pid
        return None

    def _is_alive(self) -> bool:
        pid = self._read_vmm_pid()
        if pid is not None:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return False
            except PermissionError:
                return True
            else:
                return True
        if self._proc is not None:
            return self._proc.poll() is None
        return False

    def stage_readonly(self, src: Path, name: str) -> Path:
        dst = self.run_dir / name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        try:
            os.link(src, dst)
        except OSError as exc:
            if exc.errno not in (errno.EXDEV, errno.EPERM, errno.EACCES):
                raise
            shutil.copyfile(src, dst)
            os.chmod(dst, 0o644)
        return dst

    def prepare_work_disk(self, snapshot_disk: Path | None, workspace: Path | None) -> Path:
        disk = self.run_dir / "work.ext4"
        if snapshot_disk is not None:
            shutil.copyfile(snapshot_disk, disk)
        else:
            with tempfile.TemporaryDirectory(dir=self.chroot_base, prefix="workpack-") as tmp:
                repo = Path(tmp) / "repo"
                if workspace:
                    shutil.copytree(workspace, repo, symlinks=True)
                else:
                    repo.mkdir()
                tool = shutil.which("mke2fs") or "/usr/sbin/mke2fs"
                subprocess.run(
                    [
                        tool,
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
                    ],
                    check=True,
                    timeout=120,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
        if self.jailed:
            os.chown(disk, self.jailer_uid, self.jailer_gid)
            os.chmod(disk, 0o600)
        return disk

    def api(self, method: str, path: str, payload: dict[str, object]) -> None:
        with contextlib.closing(_UnixHTTP(self.run_dir / "api.sock")) as api:
            api.request(method, path, json.dumps(payload), {"Content-Type": "application/json"})
            with api.getresponse() as response:
                if response.status != 204:
                    raise RuntimeError(f"Firecracker {method} {path}: HTTP {response.status}")

    def _rpc(self, request: dict[str, object], timeout: float) -> bytes:
        data = json.dumps(request).encode() + b"\n"
        if len(data) > 65536:
            raise ValueError("guest request too large")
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
                        sock.sendall(b"CONNECT 5000\n")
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

    def exec(self, cmd: str, cwd: str = "/work/repo", timeout_s: int = 120) -> CommandResult:
        try:
            raw = self._rpc(
                {"cmd": cmd, "cwd": cwd, "timeout": timeout_s},
                timeout_s + self._exec_grace_seconds,
            )
        except GuestTimeoutError:
            self.close()
            raise
        try:
            return CommandResult.model_validate_json(raw)
        except ValidationError as exc:
            raise GuestTransportError("invalid guest command reply") from exc

    def reseed_entropy(self) -> None:
        """Mix fresh host randomness into guest CRNG after snapshot restore."""
        seed_hex = os.urandom(64).hex()
        py_code = (
            "import fcntl, os, struct; "
            f'data = bytes.fromhex("{seed_hex}"); '
            'fd = os.open("/dev/urandom", os.O_WRONLY)\n'
            "try:\n"
            "  try:\n"
            '    fcntl.ioctl(fd, 0x40085203, struct.pack("ii", len(data) * 8, len(data)) + data)\n'
            "  except PermissionError:\n"
            "    os.write(fd, data)\n"
            "finally:\n"
            "  os.close(fd)\n"
        )
        result = self.exec("python3 -c " + shlex.quote(py_code), cwd="/tmp", timeout_s=5)
        if result.exit_code != 0:
            raise RuntimeError("guest entropy reseed failed")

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
        if self._launcher is not None:
            self._proc = self._launcher(self)
        else:
            self._proc = subprocess.Popen(
                self.jailer_argv(),
                cwd="/",
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env={"PATH": os.defpath},
            )
        end = time.monotonic() + 5
        while not (self.run_dir / "api.sock").is_socket():
            if self._proc.poll() is not None:
                if self.jailed and self._proc.returncode == 0:
                    pid = self._read_vmm_pid()
                    if pid is not None and not self._is_alive():
                        raise RuntimeError("Firecracker API unavailable")
                else:
                    raise RuntimeError("Firecracker API unavailable")
            if time.monotonic() >= end:
                raise RuntimeError("Firecracker API unavailable")
            time.sleep(0.02)
        self._read_vmm_pid()

    def boot(self) -> None:
        self.stage_readonly(self.kernel, "vmlinux")
        self.stage_readonly(self.rootfs, "rootfs.ext4")
        self.api(
            "PUT",
            "/machine-config",
            {"vcpu_count": self.vcpus, "mem_size_mib": self.mem_mib, "smt": False},
        )
        self.api(
            "PUT",
            "/boot-source",
            {
                "kernel_image_path": "vmlinux",
                "boot_args": "console=ttyS0 reboot=k panic=1 pci=off ro quiet init=/sbin/swarm-guest-init swarm.mode=vsockd",
            },
        )
        for name, path, root in [("rootfs", "rootfs.ext4", True), ("work", "work.ext4", False)]:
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
        while self._is_alive() and time.monotonic() < end:
            try:
                raw = self._rpc(
                    {
                        "cmd": 'test "$(id -u)" = 1000 && grep -q "^/dev/vdb /work ext4 " /proc/mounts && sync',
                        "cwd": "/work/repo",
                        "timeout": 2,
                    },
                    4.0,
                )
                result = CommandResult.model_validate_json(raw)
                if result.exit_code:
                    raise RuntimeError("guest uid or work drive check failed")
                if reseed or self.restored_from_snapshot:
                    self.reseed_entropy()
                return
            except (OSError, ValueError, GuestTransportError, GuestTimeoutError):
                time.sleep(0.05)
        raise RuntimeError("vsock guest unavailable")

    def bridge(self, port: int, destination: int) -> None:
        uid = self.jailer_uid if self.jailed else None
        gid = self.jailer_gid if self.jailed else None
        self._bridge = _GatewayBridge(
            self.run_dir / f"vsock.sock_{port}", destination, uid=uid, gid=gid
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._bridge:
                self._bridge.close()
                self._bridge = None
        finally:
            try:
                if self._is_alive():
                    with contextlib.suppress(OSError, ValueError, RuntimeError):
                        self._rpc({"action": "shutdown"}, 0.5)
                    deadline = time.monotonic() + 0.5
                    while self._is_alive() and time.monotonic() < deadline:
                        time.sleep(0.02)
                if self._is_alive():
                    self._kill_vmm()
                if self._proc is not None and self._proc.poll() is None:
                    self._proc.terminate()
                    try:
                        self._proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        self._proc.kill()
                        self._proc.wait()
                elif self._proc is not None:
                    with contextlib.suppress(OSError, subprocess.SubprocessError):
                        self._proc.wait(timeout=0.2)
            finally:
                if self.cgroup_dir is not None:
                    with contextlib.suppress(OSError):
                        self.cgroup_dir.rmdir()
                shutil.rmtree(self.jail_dir, ignore_errors=True)
                if self._on_close is not None:
                    self._on_close()

    def _kill_vmm(self) -> None:
        if self.cgroup_dir is not None:
            kill_file = self.cgroup_dir / "cgroup.kill"
            if kill_file.exists():
                with contextlib.suppress(OSError):
                    kill_file.write_text("1")
                deadline = time.monotonic() + 1.0
                while self._is_alive() and time.monotonic() < deadline:
                    time.sleep(0.02)
        pid = self._read_vmm_pid()
        if pid is not None and self._is_alive():
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(pid, signal.SIGTERM)
            deadline = time.monotonic() + 1.0
            while self._is_alive() and time.monotonic() < deadline:
                time.sleep(0.02)
            if self._is_alive():
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.kill(pid, signal.SIGKILL)
                deadline = time.monotonic() + 1.0
                while self._is_alive() and time.monotonic() < deadline:
                    time.sleep(0.02)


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
        jailer_bin: Path | None = JAILER,
        jailer_uid_base: int = DEFAULT_JAILER_UID_BASE,
        jailer_gid_base: int = DEFAULT_JAILER_GID_BASE,
        uid_pool_size: int = 256,
        parent_cgroup: str = DEFAULT_PARENT_CGROUP,
        cgroup_root: Path = DEFAULT_CGROUP_ROOT,
        launcher: Callable[[FirecrackerInteractiveSession], subprocess.Popen[bytes]] | None = None,
        exec_grace_seconds: float = 5.0,
    ) -> None:
        self.ramdisk = ramdisk.resolve()
        self.snapshots = self.ramdisk / "snapshots"
        self.firecracker = firecracker_bin
        self.kernel = kernel_path
        self.rootfs = rootfs_path
        self.gateway_port = gateway_port
        self.max_cached = max_cached
        self.jailer = jailer_bin
        self.jailer_uid_base = jailer_uid_base
        self.jailer_gid_base = jailer_gid_base
        self.uid_pool_size = uid_pool_size
        self.parent_cgroup = parent_cgroup
        self.cgroup_root = cgroup_root
        self._launcher = launcher
        self._exec_grace_seconds = exec_grace_seconds
        self.lock = threading.Lock()
        self._used_uids: set[int] = set()

    def _alloc_uid_gid(self) -> tuple[int, int]:
        euid = os.geteuid()
        with self.lock:
            for offset in range(self.uid_pool_size):
                uid = self.jailer_uid_base + offset
                gid = self.jailer_gid_base + offset
                if uid > 0 and gid > 0 and uid != euid and uid not in self._used_uids:
                    self._used_uids.add(uid)
                    return uid, gid
        raise RuntimeError("no available jailer uid slots")

    def _release_uid(self, uid: int) -> None:
        with self.lock:
            self._used_uids.discard(uid)

    def _artifact_files(self) -> tuple[Path, ...]:
        if self._launcher is None and self.jailer is not None and self.jailer.is_file():
            return (self.jailer, self.firecracker, self.kernel, self.rootfs)
        return (self.firecracker, self.kernel, self.rootfs)

    def artifact_digest(self) -> str:
        return _digest(self._artifact_files(), ("vsockd-artifacts-v2",))

    def cached(self) -> list[str]:
        if not self.snapshots.exists():
            return []
        return sorted(
            p.name
            for p in self.snapshots.iterdir()
            if _SNAPSHOT_KEY_RE.fullmatch(p.name) and p.is_dir()
        )

    def snapshot_disk_usage_mib(self) -> int:
        if not self.snapshots.exists():
            return 0
        total = 0
        for p in self.snapshots.rglob("*"):
            with contextlib.suppress(OSError):
                if p.is_file():
                    total += p.stat().st_size
        return total >> 20

    def _read_manifest(self, entry: Path) -> dict[str, object] | None:
        manifest_path = entry / "manifest.json"
        if not manifest_path.is_file():
            return None
        try:
            data: object = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        return cast(dict[str, object], data)

    def _evict_locked(self, *, reserve_slots: int = 0) -> int:
        if not self.snapshots.exists():
            return 0
        removed = 0
        current_artifact = self.artifact_digest()
        live: list[tuple[int, Path]] = []
        for entry in list(self.snapshots.iterdir()):
            if not entry.is_dir() or not _SNAPSHOT_KEY_RE.fullmatch(entry.name):
                continue
            manifest = self._read_manifest(entry)
            if manifest is None or manifest.get("artifact_digest") != current_artifact:
                shutil.rmtree(entry, ignore_errors=True)
                removed += 1
                continue
            try:
                mtime = (entry / "manifest.json").stat().st_mtime_ns
            except OSError:
                mtime = 0
            live.append((mtime, entry))
        live.sort(key=lambda item: item[0])
        limit = max(0, self.max_cached - reserve_slots)
        while len(live) > limit:
            _, oldest = live.pop(0)
            shutil.rmtree(oldest, ignore_errors=True)
            removed += 1
        return removed

    def evict_snapshots(self, *, reserve_slots: int = 0) -> int:
        with self.lock:
            return self._evict_locked(reserve_slots=reserve_slots)

    def _verify_snapshot_manifest(self, entry: Path, chroot_root: Path) -> bool:
        manifest = self._read_manifest(entry)
        if manifest is None:
            return False
        if manifest.get("version") != 1:
            return False
        if manifest.get("artifact_digest") != self.artifact_digest():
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
            target = chroot_root / name
            if not target.is_file():
                return False
            try:
                actual = _sha256_file(target)
            except OSError:
                return False
            if not hmac.compare_digest(actual, expected):
                return False
        with contextlib.suppress(OSError):
            os.utime(entry / "manifest.json", None)
        return True

    def _snapshot(self, vm: FirecrackerInteractiveSession, entry: Path) -> None:
        with tempfile.TemporaryDirectory(dir=self.snapshots) as tmp:
            stage = Path(tmp) / "snapshot"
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
                    os.chmod(target, 0o644)
                    digests[name] = _sha256_file(target)
                manifest = {
                    "version": 1,
                    "artifact_digest": self.artifact_digest(),
                    "files": digests,
                }
                manifest_path = stage / "manifest.json"
                manifest_path.write_text(
                    json.dumps(manifest, sort_keys=True, separators=(",", ":")),
                    encoding="utf-8",
                )
                os.chmod(manifest_path, 0o644)
                stage.rename(entry)
            finally:
                for leftover in ("snap-vmstate", "snap-mem"):
                    with contextlib.suppress(OSError):
                        (vm.run_dir / leftover).unlink()
                vm.api("PATCH", "/vm", {"state": "Resumed"})

    def sweep_orphans(self) -> int:
        """Kill orphaned Firecracker VMs and remove stale run/chroot/cgroup dirs."""
        cleaned = 0
        runs = self.ramdisk / "run"
        my_pid = os.getpid()

        # 1. Sweep child cgroups under parent_cgroup.
        parent_cg = self.cgroup_root / self.parent_cgroup
        if parent_cg.is_dir():
            for child in list(parent_cg.iterdir()):
                if not child.is_dir():
                    continue
                kill_file = child / "cgroup.kill"
                if kill_file.exists():
                    with contextlib.suppress(OSError):
                        kill_file.write_text("1")
                procs_file = child / "cgroup.procs"
                if procs_file.is_file():
                    with contextlib.suppress(OSError):
                        for line in procs_file.read_text().splitlines():
                            with contextlib.suppress(
                                ValueError, ProcessLookupError, PermissionError
                            ):
                                pid = int(line.strip())
                                if pid > 1 and pid != my_pid:
                                    os.kill(pid, signal.SIGKILL)
                time.sleep(0.02)
                with contextlib.suppress(OSError):
                    child.rmdir()
                    cleaned += 1

        # 2. Kill any process whose cwd or root lives inside ramdisk/run.
        if runs.is_dir():
            proc_root = Path("/proc")
            if proc_root.is_dir():
                for proc_entry in proc_root.iterdir():
                    if not proc_entry.name.isdigit():
                        continue
                    pid = int(proc_entry.name)
                    if pid <= 1 or pid == my_pid:
                        continue
                    for link_name in ("cwd", "root"):
                        with contextlib.suppress(OSError):
                            target = Path(os.readlink(proc_entry / link_name))
                            if target.is_relative_to(runs):
                                with contextlib.suppress(ProcessLookupError, PermissionError):
                                    os.kill(pid, signal.SIGKILL)
                                    cleaned += 1
                                break

            # 3. Kill any PIDs recorded in stale firecracker.pid files, then clean run dirs.
            for pid_file in runs.rglob("firecracker.pid"):
                with contextlib.suppress(OSError, ValueError):
                    pid = int(pid_file.read_text().strip())
                    if pid > 1 and pid != my_pid:
                        with contextlib.suppress(ProcessLookupError, PermissionError):
                            os.kill(pid, signal.SIGKILL)
                            cleaned += 1

            fc_dir = runs / self.firecracker.name
            if fc_dir.is_dir():
                for stale in list(fc_dir.iterdir()):
                    shutil.rmtree(stale, ignore_errors=True)
                    cleaned += 1

            for stale in list(runs.iterdir()):
                if stale.name.startswith(("vm-", "workpack-", "fc-")):
                    shutil.rmtree(stale, ignore_errors=True)
                    cleaned += 1

        # 4. Clean stale checkout temp directories on the ramdisk.
        if self.ramdisk.is_dir():
            for stale in list(self.ramdisk.iterdir()):
                if stale.is_dir() and stale.name.startswith("checkout-"):
                    shutil.rmtree(stale, ignore_errors=True)
                    cleaned += 1

        return cleaned

    def create(
        self,
        workspace: Path | None = None,
        *,
        base_sha: str | None = None,
        checkout_identity: str | None = None,
        vcpus: int = 2,
        mem_mib: int = 2048,
        work_mib: int = 512,
        use_snapshot: bool = True,
        bridge_gateway: bool = False,
        vsock_port: int = 18900,
    ) -> FirecrackerInteractiveSession:
        """checkout_identity is supplied only for pristine, immutable checkouts."""
        start = time.monotonic()
        runs = self.ramdisk / "run"
        runs.mkdir(mode=0o755, parents=True, exist_ok=True)
        entry = None
        if use_snapshot and (workspace is None or (checkout_identity and base_sha)):
            key = _digest(
                self._artifact_files(),
                (
                    "vsockd-v2",
                    str(self.rootfs.resolve()),
                    checkout_identity,
                    base_sha,
                    vcpus,
                    mem_mib,
                    work_mib,
                ),
            )
            entry = self.snapshots / key
        attempts = (
            ("restore", "boot")
            if entry and entry.is_dir()
            else (("cache", "boot") if entry else ("boot",))
        )
        for attempt in attempts:
            restore = attempt == "restore"
            vm_id = f"vm-{uuid.uuid4().hex[:16]}"
            uid, gid = self._alloc_uid_gid()
            released = False

            def release_uid(allocated: int = uid) -> None:
                nonlocal released
                if not released:
                    released = True
                    self._release_uid(allocated)

            vm: FirecrackerInteractiveSession | None = None
            try:
                vm = FirecrackerInteractiveSession(
                    vm_id,
                    runs,
                    self.firecracker,
                    self.kernel,
                    self.rootfs,
                    vcpus,
                    mem_mib,
                    base_sha,
                    work_mib=work_mib,
                    jailer=self.jailer,
                    jailer_uid=uid,
                    jailer_gid=gid,
                    parent_cgroup=self.parent_cgroup,
                    cgroup_root=self.cgroup_root,
                    launcher=self._launcher,
                    exec_grace_seconds=self._exec_grace_seconds,
                    on_close=release_uid,
                )
                if restore and entry:
                    vm.launch()
                    vm.stage_readonly(self.kernel, "vmlinux")
                    vm.stage_readonly(self.rootfs, "rootfs.ext4")
                    vm.stage_readonly(entry / "vmstate", "vmstate")
                    vm.stage_readonly(entry / "mem", "mem")
                    vm.prepare_work_disk(entry / "work.ext4", None)
                    if not self._verify_snapshot_manifest(entry, vm.run_dir):
                        with self.lock:
                            shutil.rmtree(entry, ignore_errors=True)
                        raise RuntimeError("snapshot integrity check failed")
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
                    vm.restored_from_snapshot = True
                else:
                    vm.launch()
                    vm.prepare_work_disk(None, workspace)
                    vm.boot()
                vm.ready(reseed=restore)
                if (
                    workspace is None
                    and not restore
                    and vm.exec("git init -q --template= && sync").exit_code
                ):
                    raise RuntimeError("could not initialize empty guest workspace")
                if entry and attempt == "cache":
                    with self.lock:
                        if not entry.exists() and self.max_cached > 0:
                            self.snapshots.mkdir(mode=0o700, exist_ok=True)
                            self._evict_locked(reserve_slots=1)
                            if len(self.cached()) < self.max_cached:
                                self._snapshot(vm, entry)
                                vm.ready(reseed=False)
                if bridge_gateway:
                    vm.bridge(vsock_port, self.gateway_port)
                vm.boot_ms = (time.monotonic() - start) * 1000
                return vm
            except BaseException as exc:
                if vm is not None:
                    vm.close()
                else:
                    release_uid()
                if attempt == "boot" or not isinstance(
                    exc, (OSError, ValueError, RuntimeError, http.client.HTTPException)
                ):
                    raise
        raise RuntimeError("session boot failed")
