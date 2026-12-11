"""Host-side transports for the golden oneshot and vsockd Firecracker guests."""

from __future__ import annotations

import contextlib
import hashlib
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
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from swarmlab.contracts.models import SandboxKind
from swarmlab.sandbox.openswarm import scrub_credentials
from swarmlab.sandbox.protocol import ExecutionOutput, ExecutionRequest

RAMDISK = Path("/mnt/ramdisk/openswarm")
KERNEL = RAMDISK / "vmlinux-6.1.102"
ROOTFS = RAMDISK / "flashprove-rootfs.ext4"
RUNNER = Path("/usr/local/bin/fc-flashprove-run")
FIRECRACKER = Path("/usr/local/bin/firecracker")
MAX_REPLY = 8 << 20


def _identity(path: Path) -> tuple[int, ...]:
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


@lru_cache(maxsize=32)
def _file_digest(path: Path, identity: tuple[int, ...]) -> str:
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if _identity(path) != identity:
        raise RuntimeError("artifact changed during hashing")
    return digest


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
    network_interfaces: int = Field(default=0, exclude=True)
    firecracker_rc: int = Field(default=0, exclude=True)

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

        timer = threading.Timer(request.timeout_seconds + 240, terminate)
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

    def __init__(self, path: Path, destination: int) -> None:
        self.stop = threading.Event()
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.workers: list[threading.Thread] = []
        self.destination = destination
        try:
            self.listener.bind(str(path))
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
    """One VM. FC records relative device paths against this VMM's private cwd."""

    def __init__(
        self,
        run_dir: Path,
        firecracker: Path,
        kernel: Path,
        rootfs: Path,
        vcpus: int,
        mem_mib: int,
        base_sha: str | None,
    ) -> None:
        self.run_dir = run_dir
        self.firecracker = firecracker.resolve(strict=True)
        self.kernel = kernel.resolve(strict=True)
        self.rootfs = rootfs.resolve(strict=True)
        self.vcpus = vcpus
        self.mem_mib = mem_mib
        self.base_sha = base_sha
        # Unlike kernel vhost-vsock, each FC UDS has an independent CID namespace.
        self.guest_cid = 3
        self.restored_from_snapshot = False
        self.boot_ms = 0.0
        self._proc: subprocess.Popen[bytes] | None = None
        self._bridge: _GatewayBridge | None = None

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
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout)
            sock.connect(str(self.run_dir / "vsock.sock"))

            def cutoff() -> None:
                with contextlib.suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)

            timer = threading.Timer(timeout, cutoff)
            timer.start()
            try:
                with sock.makefile("rb") as f:
                    sock.sendall(b"CONNECT 5000\n")
                    if not re.fullmatch(rb"OK [0-9]+\n", f.readline(64)):
                        raise ConnectionError("vsock handshake failed")
                    sock.sendall(data)
                    raw = f.readline(MAX_REPLY + 1)
                    if len(raw) > MAX_REPLY or not raw.endswith(b"\n"):
                        raise ValueError("oversized or truncated guest reply")
                    return raw
            finally:
                timer.cancel()
                timer.join()

    def exec(self, cmd: str, cwd: str = "/work/repo", timeout_s: int = 120) -> CommandResult:
        return CommandResult.model_validate_json(
            self._rpc({"cmd": cmd, "cwd": cwd, "timeout": timeout_s}, timeout_s + 5)
        )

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
        self._proc = subprocess.Popen(
            [self.firecracker, "--api-sock", "api.sock"],
            cwd=self.run_dir,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env={"PATH": os.defpath},
        )
        end = time.monotonic() + 5
        while not (self.run_dir / "api.sock").is_socket():
            if self._proc.poll() is not None or time.monotonic() >= end:
                raise RuntimeError("Firecracker API unavailable")
            time.sleep(0.02)

    def boot(self) -> None:
        self.api(
            "PUT",
            "/machine-config",
            {"vcpu_count": self.vcpus, "mem_size_mib": self.mem_mib, "smt": False},
        )
        self.api(
            "PUT",
            "/boot-source",
            {
                "kernel_image_path": str(self.kernel),
                "boot_args": "console=ttyS0 reboot=k panic=1 pci=off ro quiet init=/sbin/swarm-guest-init swarm.mode=vsockd",
            },
        )
        for name, path, root in [("rootfs", str(self.rootfs), True), ("work", "work.ext4", False)]:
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

    def ready(self) -> None:
        end = time.monotonic() + 60
        while self._proc and self._proc.poll() is None and time.monotonic() < end:
            try:
                result = self.exec(
                    'test "$(id -u)" = 1000 && grep -q "^/dev/vdb /work ext4 " /proc/mounts && sync',
                    timeout_s=2,
                )
                if result.exit_code:
                    raise RuntimeError("guest uid or work drive check failed")
                return
            except (OSError, ValueError):
                time.sleep(0.05)
        raise RuntimeError("vsock guest unavailable")

    def bridge(self, port: int, destination: int) -> None:
        self._bridge = _GatewayBridge(self.run_dir / f"vsock.sock_{port}", destination)

    def close(self) -> None:
        try:
            if self._bridge:
                self._bridge.close()
                self._bridge = None
        finally:
            try:
                if self._proc and self._proc.poll() is None:
                    with contextlib.suppress(OSError, ValueError):
                        self._rpc({"action": "shutdown"}, 0.5)
                    try:
                        self._proc.wait(timeout=0.5)
                    except subprocess.TimeoutExpired:
                        self._proc.terminate()
                        try:
                            self._proc.wait(timeout=2)
                        except subprocess.TimeoutExpired:
                            self._proc.kill()
                            self._proc.wait()
            finally:
                shutil.rmtree(self.run_dir, ignore_errors=True)


class FirecrackerSnapshotPool:
    def __init__(
        self,
        ramdisk: Path = RAMDISK,
        firecracker_bin: Path = FIRECRACKER,
        kernel_path: Path = KERNEL,
        rootfs_path: Path = ROOTFS,
        gateway_port: int = 18900,
        max_cached: int = 4,
    ) -> None:
        self.ramdisk = ramdisk.resolve()
        self.snapshots = self.ramdisk / "snapshots"
        self.firecracker = firecracker_bin
        self.kernel = kernel_path
        self.rootfs = rootfs_path
        self.gateway_port = gateway_port
        self.max_cached = max_cached
        self.lock = threading.Lock()

    def cached(self) -> list[str]:
        if not self.snapshots.exists():
            return []
        return sorted(
            p.name
            for p in self.snapshots.iterdir()
            if re.fullmatch("[0-9a-f]{64}", p.name) and p.is_dir()
        )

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
                        "snapshot_path": str(stage / "vmstate"),
                        "mem_file_path": str(stage / "mem"),
                    },
                )
                # FC does not snapshot disks. Copy the matching disk while paused.
                shutil.copyfile(vm.run_dir / "work.ext4", stage / "work.ext4")
                stage.rename(entry)
            finally:
                vm.api("PATCH", "/vm", {"state": "Resumed"})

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
        runs.mkdir(mode=0o700, parents=True, exist_ok=True)
        entry = None
        if use_snapshot and (workspace is None or (checkout_identity and base_sha)):
            key = _digest(
                (self.firecracker, self.kernel, self.rootfs),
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
            directory = Path(tempfile.mkdtemp(dir=runs, prefix="vm-"))
            vm = None
            try:
                vm = FirecrackerInteractiveSession(
                    directory, self.firecracker, self.kernel, self.rootfs, vcpus, mem_mib, base_sha
                )
                disk = directory / "work.ext4"
                if restore and entry:
                    shutil.copyfile(entry / "work.ext4", disk)
                    vm.launch()
                    vm.api(
                        "PUT",
                        "/snapshot/load",
                        {
                            "snapshot_path": str(entry / "vmstate"),
                            "mem_backend": {
                                "backend_type": "File",
                                "backend_path": str(entry / "mem"),
                            },
                            "vsock_override": {"uds_path": str(directory / "vsock.sock")},
                            "resume_vm": False,
                        },
                    )
                    vm.api("PATCH", "/vm", {"state": "Resumed"})
                    vm.restored_from_snapshot = True
                else:
                    with tempfile.TemporaryDirectory(dir=directory) as tmp:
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
                                f"{work_mib}M",
                            ],
                            check=True,
                            timeout=120,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                        )
                    vm.launch()
                    vm.boot()
                vm.ready()
                if (
                    workspace is None
                    and not restore
                    and vm.exec("git init -q --template= && sync").exit_code
                ):
                    raise RuntimeError("could not initialize empty guest workspace")
                if entry and attempt == "cache":
                    with self.lock:
                        if not entry.exists() and len(self.cached()) < self.max_cached:
                            self.snapshots.mkdir(mode=0o700, exist_ok=True)
                            self._snapshot(vm, entry)
                            vm.ready()
                if bridge_gateway:
                    vm.bridge(vsock_port, self.gateway_port)
                vm.boot_ms = (time.monotonic() - start) * 1000
                return vm
            except BaseException as exc:
                if vm:
                    vm.close()
                else:
                    shutil.rmtree(directory, ignore_errors=True)
                if attempt == "boot" or not isinstance(
                    exc, (OSError, ValueError, RuntimeError, http.client.HTTPException)
                ):
                    raise
        raise RuntimeError("session boot failed")
