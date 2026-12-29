"""Verifier command for ``OpenSwarmJailedRunner``: one command in one jailed Firecracker VM.

``scripts/swarmlab_ticket_verifier.py`` is the executable. The runner starts it as root, in
the untrusted checkout, with the arguments of ``OpenSwarmJailedRunner.build_runner_command``.
It boots a VM without a network device, on a read-only root, with a copy of the checkout at
``/work/repo``, and runs the command there as uid 1000.

Standard output is one ``MicroVMAttestation`` JSON object, or empty. Every refusal, host
failure, signal and unclean teardown leaves it empty and exits nonzero, so the runner cannot
accept the run. The attestation is written only after the VM is confirmed gone.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import http.client
import json
import os
import re
import secrets
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tomllib
from collections.abc import Callable, Generator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from types import FrameType
from typing import NoReturn, cast

from swarmlab.sandbox import _bounded as bounds

from .firecracker import (
    DEFAULT_CGROUP_ROOT,
    CommandResult,
    FirecrackerInteractiveSession,
    GuestTimeoutError,
    reclaim_vm,
    sha256_trusted_file,
    validate_socket_path,
)
from .openswarm import (
    HOST_PATH,
    MicroVMAttestation,
    compute_command_digest,
    compute_env_digest,
    scrub_credentials,
)

PARENT_CGROUP = "swarmlab-tc"
JAIL_PREFIX = "tc-"
SLOT_DIR = Path("/run/swarmlab-ticket-verifier")
KVM = Path("/dev/kvm")
# Apart from the worker daemon's 60000-60255 and from systemd's dynamic users (61184 up).
UID_BASE = 61000
MAX_SPEC_BYTES = 1 << 20
MAX_SLOT_BYTES = 65536
MAX_SLOTS = 64
MAX_TIMEOUT_SECONDS = 3600
DEFAULT_WORK_MIB = 4096
_VM_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]{0,63}")
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
_ROOT_IS_READ_ONLY = "grep -Eq '^[^ ]+ / [^ ]+ ro[, ]' /proc/mounts"


class VerifierError(RuntimeError):
    """The run cannot be attested."""


class Stopped(BaseException):
    """A termination signal. Not an ``Exception``, so no retry loop can swallow it."""

    def __init__(self, signum: int) -> None:
        super().__init__(f"stopped by signal {signum}")
        self.signum = signum


@dataclass(frozen=True)
class VerifierRequest:
    workdir: Path
    env: dict[str, str]
    command: tuple[str, ...]
    firecracker: Path
    jailer: Path
    kernel: Path
    rootfs: Path
    chroot_base: Path
    cpus: int
    memory_mib: int
    work_mib: int
    timeout_seconds: int
    vm_id: str


def _bounded(low: int, high: int) -> Callable[[str], int]:
    def parse(text: str) -> int:
        value = int(text)
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(f"expected {low}..{high}, got {value}")
        return value

    return parse


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="swarmlab_ticket_verifier.py",
        description="Run one command in a jailed, offline Firecracker VM and attest it as JSON. "
        "OpenSwarmJailedRunner supplies every option except --work-mib.",
        usage="%(prog)s [options] -- COMMAND [ARG ...]",
        allow_abbrev=False,
    )
    path_options = {
        "--spec": "Bridge spec (TOML) of this run.",
        "--workdir": "Checkout to copy into the VM.",
        "--env-file": "JSON object with the guest environment.",
        "--kernel": "Guest kernel image.",
        "--rootfs": "Guest root image, attached read-only.",
        "--chroot-base-dir": "Short directory for the jail.",
    }
    for name, summary in path_options.items():
        parser.add_argument(name, type=Path, required=True, help=summary)
    parser.add_argument("--firecracker-bin", required=True, help="Name or absolute path.")
    parser.add_argument("--jailer-bin", required=True, help="Name or absolute path.")
    parser.add_argument("--network", choices=["none"], required=True, help="Must be none.")
    parser.add_argument("--cpus", type=_bounded(1, 32), required=True, help="Guest vCPUs.")
    parser.add_argument(
        "--memory-mib", type=_bounded(128, 262144), required=True, help="Guest memory."
    )
    parser.add_argument(
        "--timeout-seconds",
        type=_bounded(1, MAX_TIMEOUT_SECONDS),
        required=True,
        help="Limit for the command itself.",
    )
    parser.add_argument("--vm-id", required=True, help="VM name chosen by the runner.")
    parser.add_argument(
        "--json-attestation", action="store_true", required=True, help="The only output format."
    )
    parser.add_argument(
        "--work-mib",
        type=_bounded(64, 65536),
        default=DEFAULT_WORK_MIB,
        help="Size of the sparse /work disk (default: %(default)s).",
    )
    return parser


def _trusted(info: os.stat_result) -> bool:
    return info.st_uid in (0, os.geteuid()) and not info.st_mode & 0o022


def resolve_binary(name: str, search_path: str = HOST_PATH) -> Path:
    """Find a host program on the fixed system path, never relative to the checkout."""
    if "/" in name and not name.startswith("/"):
        raise VerifierError(f"{name}: give a bare name or an absolute path")
    found = name if name.startswith("/") else shutil.which(name, path=search_path)
    if found is None:
        raise VerifierError(f"{name}: not found in {search_path}")
    path = Path(found).resolve(strict=True)
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or not _trusted(info) or not os.access(path, os.X_OK):
        raise VerifierError(f"{path}: not a trusted executable")
    return path


def _load_env(path: Path) -> dict[str, str]:
    parsed: object = bounds.loads(bounds.read(path, root=path.parent).decode())
    if not isinstance(parsed, dict):
        raise VerifierError("the environment file must hold a JSON object")
    env: dict[str, str] = {}
    for key, value in cast(dict[str, object], parsed).items():
        if not _ENV_NAME.fullmatch(key) or not isinstance(value, str) or "\0" in value:
            raise VerifierError("invalid guest environment")
        env[key] = value
    return env


def _check_spec(path: Path, cpus: int, memory_mib: int) -> None:
    try:
        spec: dict[str, object] = tomllib.loads(
            bounds.read(path, MAX_SPEC_BYTES, root=path.parent).decode()
        )
    except RecursionError as exc:
        raise VerifierError("spec too deep") from exc
    expected = {"kind": "firecracker", "cpus": cpus, "memory_mib": memory_mib}
    sandbox = spec.get("sandbox")
    if (
        sandbox != expected
        or not isinstance(sandbox, dict)
        or any(
            type(cast(dict[str, object], sandbox).get(key)) is not int
            for key in ("cpus", "memory_mib")
        )
    ):
        raise VerifierError("the spec and the arguments describe different sandboxes")


def _check_binding(name: str, actual: str) -> None:
    """The runner also passes these through its environment. A mismatch is a mixed-up run."""
    if os.environ.get(name, actual) != actual:
        raise VerifierError(f"{name} does not match the arguments")


def parse_request(argv: Sequence[str]) -> VerifierRequest:
    """Read and check the runner's arguments. Starts nothing."""
    parser = _parser()
    options = list(argv)
    command: tuple[str, ...] = ()
    if "--" in options:
        split = options.index("--")
        options, command = options[:split], tuple(options[split + 1 :])
    args = parser.parse_args(options)
    if not command or not command[0]:
        parser.error("missing command after --")
    if "=" in command[0]:
        parser.error("env would read the program name as a variable")
    if command[0] == "-":
        parser.error("env would read the program name as an option, even after --")
    if any("\0" in part for part in command):
        parser.error("NUL byte in command")
    if not _VM_ID.fullmatch(args.vm_id):
        parser.error("invalid --vm-id")
    if not args.workdir.is_absolute() or not args.workdir.is_dir():
        parser.error("--workdir must be an absolute path to a directory")
    # The current directory is the untrusted checkout.
    paths = (args.spec, args.env_file, args.chroot_base_dir, args.kernel, args.rootfs)
    if not all(path.is_absolute() for path in paths):
        parser.error(
            "--spec, --env-file, --chroot-base-dir, --kernel and --rootfs must be absolute"
        )
    env = _load_env(args.env_file)
    _check_spec(args.spec, args.cpus, args.memory_mib)
    _check_binding("SWARMLAB_VM_ID", args.vm_id)
    _check_binding("SWARMLAB_COMMAND_DIGEST", compute_command_digest(command))
    _check_binding("SWARMLAB_ENV_DIGEST", compute_env_digest(env))
    return VerifierRequest(
        workdir=args.workdir,
        env=env,
        command=command,
        firecracker=resolve_binary(args.firecracker_bin),
        jailer=resolve_binary(args.jailer_bin),
        kernel=args.kernel,
        rootfs=args.rootfs,
        chroot_base=args.chroot_base_dir,
        cpus=args.cpus,
        memory_mib=args.memory_mib,
        work_mib=args.work_mib,
        timeout_seconds=args.timeout_seconds,
        vm_id=args.vm_id,
    )


@dataclass(frozen=True)
class JailSlot:
    """A host uid that no other verifier uses, and the record of the VM that has it.

    The lock dies with this process but a VM might not, for example after SIGKILL. The record
    lets the next holder remove that VM before it reuses the uid.
    """

    uid: int
    fd: int
    cgroup_root: Path

    def record(self, vm_id: str, jail: Path) -> None:
        self._write(json.dumps({"vm_id": vm_id, "jail": str(jail)}).encode())

    def clear(self) -> None:
        self._write(b"")

    def _write(self, data: bytes) -> None:
        if len(data) > MAX_SLOT_BYTES:
            raise VerifierError("oversized slot")
        os.ftruncate(self.fd, 0)
        if os.pwrite(self.fd, data, 0) != len(data):
            raise VerifierError("short slot write")
        os.fsync(self.fd)

    def reclaim(self) -> bool:
        """Remove the recorded VM and its jail. False if anything of it may remain."""
        raw = os.pread(self.fd, MAX_SLOT_BYTES + 1, 0)
        if len(raw) > MAX_SLOT_BYTES:
            return False
        if not raw:
            return True
        try:
            record = cast(dict[str, str], bounds.loads(raw))
            vm_id, jail = record["vm_id"], Path(record["jail"])
        except (ValueError, KeyError, TypeError):
            return False
        if not jail.is_absolute() or not jail.name.startswith(JAIL_PREFIX) or ".." in jail.parts:
            return False
        if not reclaim_vm(self.cgroup_root, PARENT_CGROUP, vm_id):
            return False
        if jail.is_symlink():
            return False
        shutil.rmtree(jail, ignore_errors=True)
        if jail.exists():
            return False
        self.clear()
        return True


@contextlib.contextmanager
def jail_slot(slot_dir: Path, cgroup_root: Path) -> Generator[JailSlot]:
    """Hold a free uid. Skips one whose previous VM cannot be removed."""
    slot_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = slot_dir.lstat()
    if not stat.S_ISDIR(info.st_mode) or not _trusted(info):
        raise VerifierError(f"{slot_dir}: not a trusted directory")
    for index in range(MAX_SLOTS):
        fd = bounds.open_file(slot_dir / str(index), os.O_RDWR | os.O_CREAT, root=slot_dir)
        try:
            try:
                opened = os.fstat(fd)
                if not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1 or not _trusted(opened):
                    continue
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            slot = JailSlot(UID_BASE + index, fd, cgroup_root)
            if slot.reclaim():
                yield slot
                return
        finally:
            os.close(fd)
    raise VerifierError("no free jail slot")


def _jail_path(base: Path) -> Path:
    """Choose a new directory name in ``base``, after checking that ``base`` is safe."""
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    base = base.resolve(strict=True)
    info = base.stat()
    # Like /tmp: others may write there only if they cannot rename or delete our directory.
    shared = bool(info.st_mode & 0o022)
    if info.st_uid not in (0, os.geteuid()) or (shared and not info.st_mode & stat.S_ISVTX):
        raise VerifierError(f"{base}: not a trusted directory for jails")
    return base / f"{JAIL_PREFIX}{secrets.token_hex(4)}"


def check_isolation(config: object, cpus: int, memory_mib: int) -> None:
    """Compare what the VMM says it runs with what the attestation will claim."""
    if not isinstance(config, dict):
        raise VerifierError("invalid VM configuration")
    vm = cast(dict[str, object], config)
    if vm.get("network-interfaces") != []:
        raise VerifierError("the VM has a network interface")
    drives: list[tuple[object, object, object]] = []
    listed = vm.get("drives")
    for item in cast(list[object], listed) if isinstance(listed, list) else []:
        drive = cast(dict[str, object], item) if isinstance(item, dict) else {}
        drives.append(
            (drive.get("drive_id"), drive.get("is_root_device"), drive.get("is_read_only"))
        )
    if sorted(drives, key=str) != [("rootfs", True, True), ("work", False, False)]:
        raise VerifierError("the VM has unexpected drives")
    machine = vm.get("machine-config")
    shape = cast(dict[str, object], machine) if isinstance(machine, dict) else {}
    if (shape.get("vcpu_count"), shape.get("mem_size_mib")) != (cpus, memory_mib):
        raise VerifierError("the VM has an unexpected shape")


def _run_command(vm: FirecrackerInteractiveSession, request: VerifierRequest) -> CommandResult:
    env = [f"{key}={value}" for key, value in sorted(request.env.items())]
    # Added to the image's own environment, which holds HOME and the offline tool settings.
    script = "exec " + shlex.join(("env", "--", *env, *request.command))
    try:
        return vm.exec(script, timeout_s=request.timeout_seconds)
    except GuestTimeoutError:
        message = f"no reply from the VM within {request.timeout_seconds}s"
        return CommandResult(
            exit_code=124,
            stdout="",
            stderr=message,
            elapsed_ms=float(request.timeout_seconds * 1000),
        )


def _attest(vm: FirecrackerInteractiveSession, request: VerifierRequest) -> MicroVMAttestation:
    vm.launch()
    vm.prepare_work_disk(None, request.workdir)
    vm.boot()
    # Also proves uid 1000 and that /work is the disk with the checkout.
    vm.ready()
    # All of this comes before any untrusted code runs.
    check_isolation(vm.vm_config(), request.cpus, request.memory_mib)
    if vm.exec(_ROOT_IS_READ_ONLY, timeout_s=10).exit_code:
        raise VerifierError("the guest root is not read-only")
    # Hash the files in the jail, so the digests describe what booted.
    kernel_sha256 = sha256_trusted_file(vm.run_dir / "vmlinux")
    rootfs_sha256 = sha256_trusted_file(vm.run_dir / "rootfs.ext4")
    result = _run_command(vm, request)
    timed_out = result.exit_code == 124 and result.elapsed_ms >= request.timeout_seconds * 1000
    return MicroVMAttestation(
        attested_microvm=True,
        network_disabled=True,
        command_digest=compute_command_digest(request.command),
        env_digest=compute_env_digest(request.env),
        vm_id=request.vm_id,
        returncode=result.exit_code,
        stdout=result.stdout,
        stderr=result.stderr,
        timed_out=timed_out,
        duration_seconds=result.elapsed_ms / 1000,
        cpus=request.cpus,
        memory_mib=request.memory_mib,
        kernel_sha256=kernel_sha256,
        rootfs_sha256=rootfs_sha256,
    )


def _report(text: str) -> None:
    sys.stderr.write(f"swarmlab_ticket_verifier: {scrub_credentials(text)}\n")


def _ignore_signals() -> None:
    for signum in _SIGNALS:
        signal.signal(signum, signal.SIG_IGN)


def _on_signal(signum: int, _frame: FrameType | None) -> NoReturn:
    # A second signal must not interrupt the cleanup that the first one starts.
    _ignore_signals()
    raise Stopped(signum)


def run_verifier(
    request: VerifierRequest,
    *,
    slot_dir: Path = SLOT_DIR,
    cgroup_root: Path = DEFAULT_CGROUP_ROOT,
) -> MicroVMAttestation:
    """Run the request in a fresh VM. Returns only after the VM and its jail are gone."""
    if os.geteuid() != 0:
        raise VerifierError("the Firecracker jailer needs root")
    if not os.access(KVM, os.R_OK | os.W_OK):
        raise VerifierError(f"{KVM} is not accessible")
    with jail_slot(slot_dir, cgroup_root) as slot:
        jail = _jail_path(request.chroot_base)
        # Fails here, with a clear message, instead of after the VM has started.
        run_dir = jail / request.firecracker.name / request.vm_id / "root"
        validate_socket_path(run_dir / "vsock.sock")
        vm: FirecrackerInteractiveSession | None = None
        removed = False
        # Outside the try block: a directory that already exists is not ours to remove.
        jail.mkdir(mode=0o700)
        try:
            try:
                slot.record(request.vm_id, jail)
            except BaseException:
                # Without a record, the cleanup below does not know this empty directory.
                jail.rmdir()
                slot.clear()
                raise
            vm = FirecrackerInteractiveSession(
                request.vm_id,
                jail,
                request.firecracker,
                request.kernel,
                request.rootfs,
                request.cpus,
                request.memory_mib,
                None,
                work_mib=request.work_mib,
                jailer=request.jailer,
                jailer_uid=slot.uid,
                jailer_gid=slot.uid,
                parent_cgroup=PARENT_CGROUP,
                cgroup_root=cgroup_root,
            )
            attestation = _attest(vm, request)
        finally:
            # The inner finally also finishes a close that failed or that a signal interrupted.
            try:
                _ignore_signals()
                if vm is not None:
                    vm.close()
            finally:
                removed = slot.reclaim()
                if not removed:
                    _report(f"{request.vm_id}: VM or jail {jail} not removed")
        if not removed:
            raise VerifierError("unclean teardown")
        return attestation


def main(argv: Sequence[str] | None = None) -> int:
    # Programs that the session starts must not depend on the caller's PATH either.
    os.environ["PATH"] = HOST_PATH
    # The runner starts this in the untrusted checkout.
    os.chdir("/")
    previous = {signum: signal.signal(signum, _on_signal) for signum in _SIGNALS}
    try:
        attestation = run_verifier(parse_request(sys.argv[1:] if argv is None else argv))
    except Stopped as exc:
        _report(str(exc))
        return 128 + exc.signum
    except (
        OSError,
        ValueError,
        RuntimeError,
        subprocess.SubprocessError,
        http.client.HTTPException,
        shutil.Error,
    ) as exc:
        _report(f"{type(exc).__name__}: {exc}")
        return 1
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    sys.stdout.write(json.dumps(asdict(attestation)) + "\n")
    sys.stdout.flush()
    return 0
