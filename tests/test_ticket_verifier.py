"""The shipped jailed verifier, without KVM: a fake VMM stands in for Firecracker."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest

from swarmlab.contracts.models import SandboxKind
from swarmlab.contracts.work_ticket import is_frozen_path
from swarmlab.sandbox import firecracker, openswarm, ticket_verifier
from swarmlab.sandbox.firecracker import (
    MAX_SOCKET_PATH_BYTES,
    CommandResult,
    FirecrackerInteractiveSession,
    GuestTimeoutError,
    validate_socket_path,
)
from swarmlab.sandbox.openswarm import (
    HOST_PATH,
    MicroVMAttestation,
    OpenSwarmJailedRunner,
    OpenSwarmRunnerConfig,
    build_guest_env,
    render_openswarm_spec,
)
from swarmlab.sandbox.protocol import ExecutionRequest
from swarmlab.sandbox.ticket_checker import GUEST_PATH
from swarmlab.sandbox.ticket_verifier import (
    JailSlot,
    Stopped,
    VerifierError,
    check_isolation,
    jail_slot,
    parse_request,
    resolve_binary,
    run_verifier,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/swarmlab_ticket_verifier.py"
VM_ID = "swarmlab-0123456789abcdef"
GOOD_CONFIG: dict[str, Any] = {
    "network-interfaces": [],
    "drives": [
        {"drive_id": "rootfs", "is_root_device": True, "is_read_only": True},
        {"drive_id": "work", "is_root_device": False, "is_read_only": False},
    ],
    "machine-config": {"vcpu_count": 2, "mem_size_mib": 2048},
}


@pytest.fixture
def base() -> Iterator[Path]:
    # Socket paths must fit, so pytest's long tmp_path is no use here.
    with tempfile.TemporaryDirectory(prefix="tv-") as temp:
        yield Path(temp)


@dataclass
class Host:
    """Files of a pretend KVM host and the runner that calls the verifier on it."""

    root: Path
    runner: OpenSwarmJailedRunner
    request: ExecutionRequest

    def argv(self) -> list[str]:
        config = self.runner.config
        spec, env = self.root / "spec.toml", self.root / "env.json"
        spec.write_text(render_openswarm_spec(self.request, config))
        env.write_text(json.dumps(build_guest_env(self.request, config)))
        command = self.runner.build_runner_command(
            spec_path=spec, guest_env_path=env, request=self.request, vm_id=VM_ID
        )
        return list(command[1:])

    def run(self) -> MicroVMAttestation:
        return run_verifier(
            parse_request(self.argv()),
            slot_dir=self.root / "slots",
            cgroup_root=self.root / "cgroup",
        )

    def leftovers(self) -> list[Path]:
        jails = self.root / "jails"
        return list(jails.iterdir()) if jails.exists() else []


@pytest.fixture
def host(base: Path) -> Host:
    for name in ("firecracker", "jailer", "kernel", "rootfs"):
        (base / name).write_text(name)
        (base / name).chmod(0o755)
    (base / "repo").mkdir()
    (base / "repo/a.txt").write_text("a")
    config = OpenSwarmRunnerConfig(
        kernel_path=base / "kernel",
        rootfs_path=base / "rootfs",
        firecracker_bin=str(base / "firecracker"),
        jailer_bin=str(base / "jailer"),
        chroot_base_dir=base / "jails",
        verifier_command=(str(SCRIPT),),
        guest_path=GUEST_PATH,
    )
    request = ExecutionRequest(base / "repo", ("python3", "-c", "print('a b')"), 30, {"TZ": "UTC"})
    return Host(base, OpenSwarmJailedRunner(config), request)


class FakeVM:
    """Records the calls to a session whose jailer and VMM do not exist."""

    def __init__(self) -> None:
        self.config: object = GOOD_CONFIG
        self.reply: CommandResult | BaseException = CommandResult(
            exit_code=0, stdout="out", stderr="err", elapsed_ms=1500.0
        )
        self.root_check = 0
        self.fail_at = ""
        self.calls: list[str] = []
        self.commands: list[str] = []

    def step(self, name: str) -> None:
        self.calls.append(name)
        if self.fail_at == name:
            raise RuntimeError(f"{name} broke")


@pytest.fixture
def vm(monkeypatch: pytest.MonkeyPatch) -> FakeVM:
    fake = FakeVM()

    def launch(session: FirecrackerInteractiveSession) -> None:
        assert session.jailed and not session.run_dir.exists()
        session.run_dir.mkdir(parents=True)
        fake.step("launch")

    def disk(
        session: FirecrackerInteractiveSession, _snapshot: None, workspace: Path | None
    ) -> Path:
        assert workspace is not None and (workspace / "a.txt").is_file()
        fake.step("disk")
        return session.run_dir / "work.ext4"

    def boot(session: FirecrackerInteractiveSession) -> None:
        session.stage_readonly(session.kernel, "vmlinux")
        session.stage_readonly(session.rootfs, "rootfs.ext4")
        fake.step("boot")

    def execute(
        _session: FirecrackerInteractiveSession, cmd: str, *, timeout_s: int
    ) -> CommandResult:
        if "/proc/mounts" in cmd:
            fake.step("root check")
            return CommandResult(exit_code=fake.root_check, stdout="", stderr="", elapsed_ms=1.0)
        fake.step("command")
        fake.commands.append(cmd)
        assert timeout_s == 30
        if isinstance(fake.reply, BaseException):
            raise fake.reply
        return fake.reply

    def vm_config(_session: FirecrackerInteractiveSession) -> object:
        return fake.config

    def ready(_session: FirecrackerInteractiveSession) -> None:
        fake.step("ready")

    for name, method in {
        "launch": launch,
        "prepare_work_disk": disk,
        "boot": boot,
        "ready": ready,
        "vm_config": vm_config,
        "exec": execute,
    }.items():
        monkeypatch.setattr(FirecrackerInteractiveSession, name, method)

    def geteuid() -> int:
        return 0

    monkeypatch.setattr(ticket_verifier, "KVM", Path("/dev/null"))
    monkeypatch.setattr(ticket_verifier.os, "geteuid", geteuid)
    # Files here belong to the test user, whom the real root check would refuse.
    monkeypatch.setattr(firecracker, "_trusted_uids", lambda: {0, os.getuid()})
    monkeypatch.setattr(ticket_verifier, "_trusted", _always)
    monkeypatch.setattr(ticket_verifier, "_jail_path", _plain_jail)
    monkeypatch.setattr(ticket_verifier, "_ignore_signals", lambda: None)
    return fake


def _always(*_args: object) -> bool:
    return True


def _plain_jail(path: Path) -> Path:
    path.mkdir(exist_ok=True)
    return path / "tc-00000000"


# --- arguments --------------------------------------------------------------


def test_accepts_exactly_what_the_runner_sends(host: Host) -> None:
    request = parse_request(host.argv())
    assert request.command == host.request.command
    assert request.env == build_guest_env(host.request, host.runner.config)
    assert (request.cpus, request.memory_mib, request.timeout_seconds) == (2, 2048, 30)
    assert request.firecracker == (host.root / "firecracker").resolve()
    assert request.vm_id == VM_ID


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (["--network=none"], ["--network=host"]),
        (["--network=none"], []),
        (["--json-attestation"], []),
        (["--json-attestation"], ["--json-attestation", "--surprise"]),
        (["--timeout-seconds", "30"], ["--timeout-seconds", "3601"]),
        (["--timeout-seconds", "30"], ["--timeout-seconds", "0"]),
        (["--cpus", "2"], ["--cpus", "0"]),
        (["--vm-id", VM_ID], ["--vm-id", "../x"]),
        (["--", "python3", "-c", "print('a b')"], []),
        (["--", "python3", "-c", "print('a b')"], ["--"]),
        (["--", "python3"], ["--", "A=b"]),
        (["--", "python3"], ["--", "-"]),
    ],
)
def test_bad_arguments_are_refused(host: Host, old: list[str], new: list[str]) -> None:
    argv = host.argv()
    at = next(i for i in range(len(argv)) if argv[i : i + len(old)] == old)
    argv[at : at + len(old)] = new
    with pytest.raises(SystemExit) as refused:
        parse_request(argv)
    assert refused.value.code == 2


@pytest.mark.parametrize(
    "option", ["--spec", "--env-file", "--kernel", "--rootfs", "--chroot-base-dir", "--workdir"]
)
def test_relative_paths_are_refused(
    host: Host, option: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # They would resolve inside the untrusted checkout.
    monkeypatch.chdir(host.root / "repo")
    argv = host.argv()
    argv[argv.index(option) + 1] = "a.txt"
    with pytest.raises(SystemExit):
        parse_request(argv)


@pytest.mark.parametrize(
    "name", ["SWARMLAB_VM_ID", "SWARMLAB_COMMAND_DIGEST", "SWARMLAB_ENV_DIGEST"]
)
def test_run_must_match_the_runner_environment(
    host: Host, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setenv(name, "0" * 64)
    with pytest.raises(VerifierError, match=name):
        parse_request(host.argv())


@pytest.mark.parametrize("text", ["[]", '{"A": 1}', '{"A=B": "x"}', '{"A": "\\u0000"}', "{"])
def test_bad_environment_files_are_refused(host: Host, text: str) -> None:
    argv = host.argv()
    (host.root / "env.json").write_text(text)
    with pytest.raises((VerifierError, ValueError)):
        parse_request(argv)


def test_spec_must_describe_the_same_sandbox(host: Host) -> None:
    argv = host.argv()
    spec = host.root / "spec.toml"
    spec.write_text(spec.read_text().replace("cpus = 2", "cpus = 4"))
    with pytest.raises(VerifierError, match="different sandboxes"):
        parse_request(argv)


# --- host programs ----------------------------------------------------------


def test_host_path_has_the_tools_and_no_relative_entry() -> None:
    entries = HOST_PATH.split(":")
    # firecracker and jailer, then mke2fs. os.defpath has neither.
    assert {"/usr/local/bin", "/usr/sbin", "/usr/bin", "/bin"} <= set(entries)
    assert all(entry.startswith("/") for entry in entries)


def test_binaries_are_found_only_on_the_fixed_path(
    base: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    good, planted = base / "good", base / "planted"
    for directory in (good, planted):
        directory.mkdir()
        (directory / "jailer").write_text("x")
        (directory / "jailer").chmod(0o755)
    monkeypatch.setenv("PATH", str(planted))
    monkeypatch.chdir(planted)
    assert resolve_binary("jailer", str(good)) == (good / "jailer").resolve()
    with pytest.raises(VerifierError, match="bare name or an absolute"):
        resolve_binary("./jailer", str(good))
    with pytest.raises(VerifierError, match="not found"):
        resolve_binary("no-such-tool-x", str(good))
    (good / "jailer").chmod(0o777)
    with pytest.raises(VerifierError, match="not a trusted executable"):
        resolve_binary(str(good / "jailer"))


def test_runner_and_verifier_share_the_host_path(host: Host) -> None:
    seen: list[str] = []

    def execute(
        _cmd: tuple[str, ...], _cwd: Path, env: Any, limit: float
    ) -> tuple[int, str, str, bool, float]:
        seen.append(env["PATH"])
        assert limit == 30 + host.runner.config.host_overhead_seconds
        return 1, "", "swarmlab_ticket_verifier: no KVM", False, 0.1

    runner = OpenSwarmJailedRunner(host.runner.config, executor=execute)
    output = runner(render_openswarm_spec(host.request, runner.config), host.request)
    assert seen == [HOST_PATH]
    # An empty attestation is refused, and the refusal names the cause.
    assert not output.security_acceptance
    assert "no KVM" in (output.allow_unsandboxed_reason or "")


def test_guest_path_is_the_one_of_the_image() -> None:
    lines = (ROOT / "scripts/ticket_rootfs/guest.env").read_text().splitlines()
    assert f"PATH={GUEST_PATH}" in lines


# --- socket paths -----------------------------------------------------------


def test_socket_path_limit() -> None:
    validate_socket_path(Path("/" + "a" * (MAX_SOCKET_PATH_BYTES - 1)))
    with pytest.raises(OSError, match="sun_path"):
        validate_socket_path(Path("/" + "a" * MAX_SOCKET_PATH_BYTES))
    # Bytes count, not characters.
    with pytest.raises(OSError, match="sun_path"):
        validate_socket_path(Path("/" + "é" * 60))


def test_default_jail_directories_leave_room_for_the_socket() -> None:
    for directory in ("/mnt/ramdisk/tmp", "/tmp", "/srv/jailer"):
        jail = Path(directory) / "tc-00000000" / "firecracker" / VM_ID / "root"
        validate_socket_path(jail / "vsock.sock")


@pytest.mark.parametrize("step", ["launch", "ready"])
def test_session_refuses_a_long_socket_path_at_once(
    base: Path, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    for name in ("firecracker", "kernel", "rootfs"):
        (base / name).touch()
    started: list[object] = []

    def launcher(session: FirecrackerInteractiveSession) -> subprocess.Popen[bytes]:
        started.append(session)
        raise AssertionError("must not start")

    session = FirecrackerInteractiveSession(
        VM_ID,
        base / ("x" * 90),
        base / "firecracker",
        base / "kernel",
        base / "rootfs",
        1,
        128,
        None,
        launcher=launcher,
    )
    monkeypatch.setattr(session, "_is_alive", _always)
    before = time.monotonic()
    with pytest.raises(OSError, match="sun_path") as refused:
        getattr(session, step)()
    assert refused.value.errno == errno.ENAMETOOLONG
    assert time.monotonic() - before < 5 and not started


def test_long_jail_directory_fails_before_the_vm(host: Host, vm: FakeVM) -> None:
    long = host.root / ("x" * 90)
    config = replace(host.runner.config, chroot_base_dir=long)
    host.runner = OpenSwarmJailedRunner(config)
    with pytest.raises(OSError, match="sun_path"):
        host.run()
    assert not vm.calls and not list(long.iterdir())


# --- running ----------------------------------------------------------------


def test_attestation_passes_the_runner(
    host: Host, vm: FakeVM, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real runner accepts what the real verifier returns for its own arguments."""
    monkeypatch.setattr(OpenSwarmJailedRunner, "_host_kvm_ready", _always)

    def execute(
        cmd: tuple[str, ...], _cwd: Path, env: Any, _limit: float
    ) -> tuple[int, str, str, bool, float]:
        with monkeypatch.context() as patch:
            for key, value in env.items():
                patch.setenv(key, value)
            attestation = run_verifier(
                parse_request(cmd[1:]),
                slot_dir=host.root / "slots",
                cgroup_root=host.root / "cgroup",
            )
        return 0, json.dumps(attestation.__dict__), "", False, 2.0

    runner = OpenSwarmJailedRunner(host.runner.config, executor=execute)
    output = runner(render_openswarm_spec(host.request, runner.config), host.request)
    assert output.security_acceptance, output.allow_unsandboxed_reason
    assert output.sandbox_kind is SandboxKind.OPENSWARM_FIRECRACKER
    assert (output.returncode, output.stdout, output.duration_seconds) == (0, "out", 1.5)
    assert vm.calls == ["launch", "disk", "boot", "ready", "root check", "command"]
    (command,) = vm.commands
    # What the guest agent does with it.
    shell = subprocess.run(["bash", "-c", command], capture_output=True, text=True, check=False)
    assert (shell.returncode, shell.stdout) == (0, "a b\n"), shell.stderr
    assert command.startswith("exec env -- ") and command.endswith(
        " python3 -c 'print('\"'\"'a b'\"'\"')'"
    )
    assert f"PATH={GUEST_PATH}" in command
    assert not host.leftovers()


def test_program_name_is_never_an_option_of_env(
    host: Host, vm: FakeVM, monkeypatch: pytest.MonkeyPatch
) -> None:
    program = host.root / "-i"
    program.write_text('#!/bin/sh\necho "ran $1"\n')
    program.chmod(0o755)
    request = replace(parse_request(host.argv()), env={}, command=("-i", "x"))
    run_verifier(request, slot_dir=host.root / "slots", cgroup_root=host.root / "cgroup")
    (command,) = vm.commands
    assert command == "exec env -- -i x"
    monkeypatch.setenv("PATH", f"{host.root}:{HOST_PATH}")
    shell = subprocess.run(["bash", "-c", command], capture_output=True, text=True, check=False)
    assert (shell.returncode, shell.stdout) == (0, "ran x\n"), shell.stderr


def test_attestation_describes_the_images_in_the_jail(host: Host, vm: FakeVM) -> None:
    attestation = host.run()
    assert attestation.kernel_sha256 == hashlib.sha256(b"kernel").hexdigest()
    assert attestation.rootfs_sha256 == hashlib.sha256(b"rootfs").hexdigest()
    assert MicroVMAttestation.from_json(json.dumps(attestation.__dict__)) == attestation


@pytest.mark.parametrize("written", [False, True])
def test_image_hash_allows_links_but_not_writes(
    base: Path, monkeypatch: pytest.MonkeyPatch, written: bool
) -> None:
    image = base / "image"
    image.write_bytes(b"image")
    image.chmod(0o644)
    original = firecracker._hash_fd

    def concurrent(fd: int) -> str:
        digest = original(fd)
        # Another check links the same image into its jail.
        os.link(image, base / "other")
        if written:
            image.write_bytes(b"changed")
        return digest

    monkeypatch.setattr(firecracker, "_hash_fd", concurrent)
    if written:
        with pytest.raises(RuntimeError, match="changed during hashing"):
            firecracker.sha256_trusted_file(image)
    else:
        assert firecracker.sha256_trusted_file(image) == hashlib.sha256(b"image").hexdigest()


def test_command_failure_and_timeouts_are_attested(host: Host, vm: FakeVM) -> None:
    vm.reply = CommandResult(exit_code=3, stdout="", stderr="", elapsed_ms=10.0)
    failed = host.run()
    assert (failed.returncode, failed.timed_out) == (3, False)
    # A command may itself exit with 124, long before the limit.
    vm.reply = CommandResult(exit_code=124, stdout="", stderr="", elapsed_ms=10.0)
    assert not host.run().timed_out
    vm.reply = CommandResult(exit_code=124, stdout="partial", stderr="", elapsed_ms=30001.0)
    assert host.run().timed_out
    vm.reply = GuestTimeoutError("no reply")
    silent = host.run()
    assert (silent.returncode, silent.timed_out) == (124, True)
    assert not host.leftovers()


@pytest.mark.parametrize("step", ["launch", "disk", "boot", "ready", "root check", "command"])
def test_every_failure_removes_the_jail(host: Host, vm: FakeVM, step: str) -> None:
    vm.fail_at = step
    with pytest.raises(RuntimeError, match=f"{step} broke"):
        host.run()
    assert not host.leftovers()
    assert (host.root / "slots/0").read_bytes() == b""


@pytest.mark.parametrize(
    "change",
    [
        {"network-interfaces": [{"iface_id": "eth0"}]},
        {"network-interfaces": None},
        {"drives": []},
        {"drives": [{**GOOD_CONFIG["drives"][0], "is_read_only": False}, GOOD_CONFIG["drives"][1]]},
        {"drives": [*GOOD_CONFIG["drives"], {"drive_id": "extra"}]},
        {"machine-config": {"vcpu_count": 1, "mem_size_mib": 2048}},
        {"machine-config": {"vcpu_count": 2, "mem_size_mib": 1024}},
    ],
)
def test_wrong_isolation_stops_before_untrusted_code(
    host: Host, vm: FakeVM, change: dict[str, Any]
) -> None:
    vm.config = GOOD_CONFIG | change
    with pytest.raises(VerifierError):
        host.run()
    assert not vm.commands and not host.leftovers()


def test_isolation_check_accepts_only_a_full_description() -> None:
    check_isolation(GOOD_CONFIG, 2, 2048)
    bad: tuple[object, ...] = ({}, None, [])
    for config in bad:
        with pytest.raises(VerifierError):
            check_isolation(config, 2, 2048)


def test_writable_root_stops_before_untrusted_code(host: Host, vm: FakeVM) -> None:
    vm.root_check = 1
    with pytest.raises(VerifierError, match="not read-only"):
        host.run()
    assert not vm.commands and not host.leftovers()


def test_an_existing_jail_is_never_removed(host: Host, vm: FakeVM) -> None:
    foreign = host.root / "jails/tc-00000000"
    foreign.mkdir(parents=True)
    (foreign / "keep").write_text("keep")
    with pytest.raises(FileExistsError):
        host.run()
    assert (foreign / "keep").read_text() == "keep"
    assert not vm.calls and (host.root / "slots/0").read_bytes() == b""


def test_a_failed_record_leaves_no_jail(
    host: Host, vm: FakeVM, monkeypatch: pytest.MonkeyPatch
) -> None:
    def partial(slot: JailSlot, _vm_id: str, jail: Path) -> None:
        assert jail.is_dir()
        os.pwrite(slot.fd, b'{"vm', 0)
        raise OSError(errno.ENOSPC, "disk full")

    monkeypatch.setattr(JailSlot, "record", partial)
    with pytest.raises(OSError, match="disk full"):
        host.run()
    assert not vm.calls and not host.leftovers()
    assert (host.root / "slots/0").read_bytes() == b""


def test_signal_removes_the_jail(host: Host, vm: FakeVM) -> None:
    vm.reply = Stopped(signal.SIGTERM)
    with pytest.raises(Stopped):
        host.run()
    assert not host.leftovers()


def test_unclean_teardown_is_never_attested(
    host: Host, vm: FakeVM, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def reclaim(*_args: object) -> bool:
        return not vm.calls

    monkeypatch.setattr(ticket_verifier, "reclaim_vm", reclaim)
    with pytest.raises(VerifierError, match="unclean teardown"):
        host.run()
    assert VM_ID in capsys.readouterr().err
    # The record stays, so the uid is not reused until the VM is gone.
    assert VM_ID in (host.root / "slots/0").read_text()


# --- work disk --------------------------------------------------------------


def _mke2fs(base: Path, body: str) -> Path:
    tool = base / "bin/mke2fs"
    tool.write_text(f"#!/bin/sh\n{body}\n")
    tool.chmod(0o755)
    return tool


@pytest.fixture
def session(base: Path, monkeypatch: pytest.MonkeyPatch) -> FirecrackerInteractiveSession:
    """An unjailed session whose mke2fs lists the packed tree in the disk file."""
    for name in ("firecracker", "kernel", "rootfs"):
        (base / name).touch()
    (base / "bin").mkdir()
    _mke2fs(base, 'while [ "$1" != -d ]; do shift; done; ls -l "$2/repo" > "$3"')
    monkeypatch.setattr(firecracker, "HOST_PATH", str(base / "bin"))
    (base / "repo").mkdir()
    (base / "repo/a.txt").write_text("a")

    def launcher(_session: FirecrackerInteractiveSession) -> subprocess.Popen[bytes]:
        raise AssertionError("must not start")

    return FirecrackerInteractiveSession(
        VM_ID,
        base / "jail",
        base / "firecracker",
        base / "kernel",
        base / "rootfs",
        1,
        128,
        None,
        launcher=launcher,
    )


def test_work_disk_keeps_symlinks_and_uses_the_host_path(
    base: Path, session: FirecrackerInteractiveSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    planted = base / "planted"
    planted.mkdir()
    (planted / "mke2fs").write_text("#!/bin/sh\nexit 9\n")
    (planted / "mke2fs").chmod(0o755)
    monkeypatch.setenv("PATH", f"{planted}:{HOST_PATH}")
    # Copied as a link, so its target is never opened.
    (base / "repo/link").symlink_to("/dev/zero")
    listing = session.prepare_work_disk(None, base / "repo").read_text()
    assert "a.txt" in listing and "link -> /dev/zero" in listing


@pytest.mark.parametrize("kind", ["fifo", "socket", "character", "block"])
def test_work_disk_refuses_special_files_unopened(
    base: Path, session: FirecrackerInteractiveSession, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    special = base / "repo/special"
    if kind == "fifo":
        os.mkfifo(special)
    elif kind == "socket":
        with socket.socket(socket.AF_UNIX) as listener:
            listener.bind(str(special))
    else:
        # Only root can create devices, so this file just looks like one.
        special.touch()
        real_lstat = os.lstat
        device = stat.S_IFCHR if kind == "character" else stat.S_IFBLK

        def lstat(path: str | Path, *, dir_fd: int | None = None) -> os.stat_result:
            info = real_lstat(path, dir_fd=dir_fd)
            if Path(path).name != "special":
                return info
            return os.stat_result((device | 0o666, *info[1:]))

        monkeypatch.setattr(firecracker.os, "lstat", lstat)
    copied: list[str] = []
    real_copy = shutil.copy2

    def copy(src: str, dst: str, *, follow_symlinks: bool) -> str:
        copied.append(Path(src).name)
        return real_copy(src, dst, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(firecracker.shutil, "copy2", copy)
    with pytest.raises(ValueError, match="special: not a regular file"):
        session.prepare_work_disk(None, base / "repo")
    assert "special" not in copied
    assert not (session.run_dir / "work.ext4").exists()


def test_work_disk_failure_shows_the_end_of_stderr(
    base: Path, session: FirecrackerInteractiveSession
) -> None:
    _mke2fs(base, "head -c 100000 /dev/zero | tr '\\0' x >&2; echo 'no space left' >&2; exit 3")
    with pytest.raises(subprocess.CalledProcessError, match="no space left") as failed:
        session.prepare_work_disk(None, base / "repo")
    assert failed.value.returncode == 3
    assert len(failed.value.stderr) <= firecracker._MAX_TOOL_STDERR_BYTES


def test_work_disk_needs_a_trusted_mke2fs(
    base: Path, session: FirecrackerInteractiveSession
) -> None:
    tool = base / "bin/mke2fs"
    tool.chmod(0o777)
    with pytest.raises(ValueError, match="writable"):
        session.prepare_work_disk(None, base / "repo")
    tool.unlink()
    with pytest.raises(RuntimeError, match="mke2fs: not found"):
        session.prepare_work_disk(None, base / "repo")


# --- uid slots --------------------------------------------------------------


def test_slots_are_exclusive_and_recover_a_killed_run(base: Path) -> None:
    slots, cgroups, jail = base / "slots", base / "cgroup", base / "tc-dead"
    with jail_slot(slots, cgroups) as first, jail_slot(slots, cgroups) as second:
        assert first.uid != second.uid
        # As after SIGKILL: the record and the jail are left, the lock is not.
        jail.mkdir()
        first.record(VM_ID, jail)
    with jail_slot(slots, cgroups) as again:
        assert again.uid == first.uid and not jail.exists()


@pytest.mark.parametrize(
    "record",
    [
        "junk",
        "[]",
        json.dumps({"vm_id": "../x", "jail": "/tmp/tc-x"}),
        json.dumps({"vm_id": VM_ID, "jail": "/etc"}),
        json.dumps({"vm_id": VM_ID, "jail": "/tmp/../tc-x"}),
    ],
)
def test_a_slot_with_a_bad_record_is_skipped(base: Path, record: str) -> None:
    slots = base / "slots"
    slots.mkdir(mode=0o700)
    (slots / "0").write_text(record)
    with jail_slot(slots, base / "cgroup") as slot:
        assert slot.uid == ticket_verifier.UID_BASE + 1
    assert (slots / "0").read_text() == record


def test_no_free_slot(base: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ticket_verifier, "MAX_SLOTS", 1)

    def second() -> JailSlot:
        with jail_slot(base / "slots", base / "cgroup") as slot:
            return slot

    with (
        jail_slot(base / "slots", base / "cgroup"),
        pytest.raises(VerifierError, match="no free jail slot"),
    ):
        second()


def test_jail_directory_must_be_safe(base: Path) -> None:
    shared = base / "shared"
    shared.mkdir()
    shared.chmod(0o777)
    with pytest.raises(VerifierError, match="not a trusted directory"):
        ticket_verifier._jail_path(shared)
    shared.chmod(0o1777)
    assert ticket_verifier._jail_path(shared).name.startswith("tc-")


# --- process ----------------------------------------------------------------

_STUB = """
import sys, time
from pathlib import Path
from swarmlab.sandbox import ticket_verifier as v
def parse(argv):
    return Path(argv[0])
def run(mark):
    try:
        mark.write_text("running")
        time.sleep(60)
    finally:
        v._ignore_signals()
        time.sleep(0.3)
        mark.write_text("cleaned")
v.parse_request, v.run_verifier = parse, run
raise SystemExit(v.main(sys.argv[1:]))
"""


def _until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 30
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.02)


@pytest.mark.slow
def test_sigterm_cleans_up_and_prints_no_attestation(base: Path) -> None:
    mark = base / "mark"
    proc = subprocess.Popen(
        [sys.executable, "-B", "-c", _STUB, str(mark)],
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    _until(lambda: mark.exists() and mark.read_text() == "running")
    proc.send_signal(signal.SIGTERM)
    time.sleep(0.1)
    # A second signal during the cleanup changes nothing.
    proc.send_signal(signal.SIGTERM)
    out, err = proc.communicate(timeout=30)
    assert (proc.returncode, out) == (128 + signal.SIGTERM, "")
    assert "stopped by signal" in err and mark.read_text() == "cleaned"


@pytest.mark.slow
@pytest.mark.parametrize("cancelled", [False, True])
def test_runner_lets_the_verifier_clean_up(base: Path, cancelled: bool) -> None:
    mark = base / "mark"

    def run() -> tuple[int, str, str, bool, float]:
        return openswarm._run_bounded_subprocess(
            (sys.executable, "-B", "-c", _STUB, str(mark)),
            cwd=base,
            env={"PATH": HOST_PATH, "PYTHONPATH": str(ROOT / "src")},
            timeout_seconds=60 if cancelled else 5,
            max_output_bytes=4096,
            cancel=mark.exists if cancelled else None,
        )

    if cancelled:
        with pytest.raises(RuntimeError, match="STOP"):
            run()
    else:
        assert run()[3] is True
    assert mark.read_text() == "cleaned"


def test_main_reports_a_failure_without_an_attestation(
    host: Host, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("PATH", "/nonexistent")
    monkeypatch.setattr(ticket_verifier, "KVM", host.root / "no-kvm")
    monkeypatch.setattr(ticket_verifier.os, "geteuid", lambda: 0)
    monkeypatch.setattr(ticket_verifier, "_trusted", _always)
    monkeypatch.chdir(host.root / "repo")
    assert ticket_verifier.main(host.argv()) == 1
    assert Path.cwd() == Path("/")
    out, err = capsys.readouterr()
    assert out == "" and "not accessible" in err


@pytest.mark.slow
def test_script_ignores_code_planted_in_the_checkout(base: Path) -> None:
    for name in ("argparse.py", "json.py", "sitecustomize.py", "swarmlab.py"):
        (base / name).write_text("raise SystemExit('planted code ran')\n")
    assert os.access(SCRIPT, os.X_OK)
    assert SCRIPT.read_text().splitlines()[0].endswith("python3 -IB")
    done = subprocess.run(
        [sys.executable, "-IB", str(SCRIPT), "--help"],
        cwd=base,
        env={"PATH": HOST_PATH, "PYTHONPATH": str(base)},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert "--json-attestation" in done.stdout


@pytest.mark.parametrize("config", [None, "", "home = {home}\n"])
def test_script_enters_the_venv_at_most_once(base: Path, config: str | None) -> None:
    system = Path(sys.executable).resolve()
    script = base / "scripts/verifier.py"
    script.parent.mkdir()
    shutil.copyfile(SCRIPT, script)
    package = base / "src/swarmlab/sandbox"
    package.mkdir(parents=True)
    (package / "ticket_verifier.py").write_text(
        "import sys\ndef main():\n    print(sys.executable)\n    return 0\n"
    )
    python = base / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    # As in a real environment, this resolves to the interpreter that is already running.
    python.symlink_to(system)
    if config is not None:
        (base / ".venv/pyvenv.cfg").write_text(config.format(home=system.parent))
    done = subprocess.run(
        [str(system), "-IB", str(script)], capture_output=True, text=True, timeout=30, check=False
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == str(system if config is None else python)


def test_verifier_is_frozen() -> None:
    for path in (
        "scripts/swarmlab_ticket_verifier.py",
        "src/swarmlab/sandbox/ticket_verifier.py",
        "src/swarmlab/sandbox/firecracker.py",
        "src/swarmlab/sandbox/openswarm.py",
    ):
        assert is_frozen_path(path) and (ROOT / path).is_file()


def test_mke2fs_is_on_the_host_path_when_installed() -> None:
    if not Path("/usr/sbin/mke2fs").exists():
        pytest.skip("mke2fs is not installed")
    assert shutil.which("mke2fs", path=HOST_PATH)
