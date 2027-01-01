"""Stock worker boot for commit.golf: kernel override, guest init, Landlock preflight."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shlex
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from swarmlab.adapters import yukon_commit_golf as golf
from swarmlab.adapters import yukon_consensus_fast as consensus
from swarmlab.adapters import yukon_proximity_prize as proximity
from swarmlab.cluster import worker_daemon as wd
from swarmlab.sandbox import firecracker as fc
from swarmlab.sandbox.protocol import ExecutionRequest
from test_commit_golf_runner import DEFAULT_TRACK, TRACKS, checker, runner
from test_firecracker_cluster import TEST_TOKEN, backend, executable, pool, root

__all__ = ["root"]
ROOT = Path(__file__).resolve().parents[1]
INIT = ROOT / "scripts/ticket_rootfs/swarm-guest-init"
GOOD = {"landlock_abi": 8, "landlock_lsm": True}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _kernel(path: Path, data: bytes = b"\x7fELF Linux version 7.0.0-56-generic (x) \n") -> Path:
    path.write_bytes(data)
    path.chmod(0o644)
    return path


# Kernel override -------------------------------------------------------------


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Run worker_daemon.main without serving; collect the daemon arguments."""
    seen: list[dict[str, Any]] = []

    def daemon(*_args: object, **kwargs: Any) -> Mock:
        seen.append(kwargs)
        return Mock()

    monkeypatch.setenv("SWARMLAB_WORKER_TOKEN", TEST_TOKEN)
    monkeypatch.setattr(wd, "ClusterWorkerDaemon", daemon)
    monkeypatch.setattr(wd.threading, "Event", Mock)
    monkeypatch.setattr(wd.signal, "signal", Mock())
    return seen


def test_default_kernel_is_unchanged(root: Path, started: list[dict[str, Any]]) -> None:
    assert wd.main(["--ramdisk", str(root)]) == 0
    for part in (started[0]["pool"].kernel, started[0]["backend"].kernel_path):
        assert part == root / "vmlinux-6.1.102"
    assert started[0]["pool"].kernel_sha256 is started[0]["backend"].kernel_sha256 is None


def test_kernel_override_reaches_pool_and_backend(
    root: Path, started: list[dict[str, Any]]
) -> None:
    kernel = _kernel(root / "vmlinux-7")
    argv = ["--ramdisk", str(root), "--kernel", str(kernel), "--kernel-sha256", _sha(kernel)]
    assert wd.main(argv) == 0
    assert started[0]["pool"].kernel == started[0]["backend"].kernel_path == kernel
    assert started[0]["pool"].kernel_sha256 == started[0]["backend"].kernel_sha256 == _sha(kernel)


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("digest", "expected " + "0" * 64),
        ("uppercase", "64 lowercase hex"),
        ("symlink", "not a symlink"),
        ("missing", "existing regular file"),
        ("directory", "existing regular file"),
        ("relative", "absolute path"),
        ("writable", "group or world writable"),
        ("no-digest", "used together"),
        ("no-kernel", "used together"),
    ],
)
def test_bad_kernel_stops_the_worker(
    case: str,
    message: str,
    root: Path,
    started: list[dict[str, Any]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    kernel = _kernel(root / "vmlinux-7")
    path, digest = str(kernel), _sha(kernel)
    if case == "digest":
        digest = "0" * 64
    elif case == "uppercase":
        digest = "A" * 64
    elif case == "symlink":
        (root / "link").symlink_to(kernel)
        path = str(root / "link")
    elif case == "missing":
        path = str(root / "absent")
    elif case == "directory":
        path = str(root)
    elif case == "relative":
        path = "vmlinux-7"
    elif case == "writable":
        kernel.chmod(0o666)
    argv = ["--ramdisk", str(root)]
    argv += [] if case == "no-kernel" else ["--kernel", path]
    argv += [] if case == "no-digest" else ["--kernel-sha256", digest]
    with pytest.raises(SystemExit) as caught:
        wd.main(argv)
    assert caught.value.code == 2 and started == []
    assert message in " ".join(capsys.readouterr().err.split())


def test_kernel_changed_after_start_is_refused(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p, b = pool(root, monkeypatch), backend(root)
    p.kernel_sha256 = b.kernel_sha256 = _sha(p.kernel)
    try:
        p.create(use_snapshot=False).close()
        b.run(ExecutionRequest(root, ("true",), 5, {}))
        _kernel(p.kernel, b"other")
        with pytest.raises(RuntimeError, match="expected SHA-256"):
            p.create(use_snapshot=False)
        with pytest.raises(RuntimeError, match="expected SHA-256"):
            b.run(ExecutionRequest(root, ("true",), 5, {}))
    finally:
        p.close()


def test_kernel_swapped_for_a_symlink_is_refused(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p, b = pool(root, monkeypatch), backend(root)
    p.kernel_sha256 = b.kernel_sha256 = _sha(p.kernel)
    try:
        p.create(use_snapshot=False).close()
        p.kernel.rename(root / "moved")
        p.kernel.symlink_to(root / "moved")
        with pytest.raises(RuntimeError, match="symlink"):
            p.create(use_snapshot=False)
        with pytest.raises(RuntimeError, match="symlink"):
            b.run(ExecutionRequest(root, ("true",), 5, {}))
        # Workers without the override keep their behavior.
        p.kernel_sha256 = None
        p.create(use_snapshot=False).close()
    finally:
        p.close()


def test_snapshots_and_digests_are_bound_to_the_kernel(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p, b = pool(root, monkeypatch), backend(root)
    try:
        p.create().close()
        warm = p.create()
        assert warm.restored_from_snapshot
        warm.close()
        before = (p.artifact_digest(), b.environment_digest())
        p.kernel = b.kernel_path = _kernel(root / "vmlinux-7")
        cold = p.create()
        assert not cold.restored_from_snapshot
        cold.close()
        assert p.artifact_digest() != before[0] and b.environment_digest() != before[1]
    finally:
        p.close()


@pytest.mark.parametrize("model", [wd._Verify, wd._Create])
def test_a_request_cannot_choose_the_kernel(model: Any) -> None:
    body = {"verify_cmd": "true"} if model is wd._Verify else {}
    model.model_validate(body)
    with pytest.raises(ValueError, match="kernel"):
        model.model_validate({**body, "kernel": "/boot/vmlinux"})


# Guest init ------------------------------------------------------------------


@pytest.fixture
def guest(tmp_path: Path) -> Callable[..., list[str]]:
    """Run the real init with its absolute paths moved to tmp_path and stubbed tools."""
    tools, log = tmp_path / "bin", tmp_path / "log"
    tools.mkdir()
    names = (
        "mount umount hostname ip chown chmod ln modprobe python3 sync swarm-vsock-agent systemd"
    )
    for name in names.split():
        executable(
            tools / name,
            f'#!/bin/sh\necho "{name} $*" >>{log}\ncase "{name} $*" in *"$FAIL"*) echo "{name} says no"; exit 1;; esac\n',
        )
    for name in ("mkdir", "cat"):
        (tools / name).symlink_to(f"/usr/bin/{name}")
    for name in ("proc", "dev", "run", "srv/commit-benchmark-stage"):
        (tmp_path / name).mkdir(parents=True)
    (tmp_path / "proc/cmdline").write_text("ro quiet swarm.mode=vsockd\n")
    text = INIT.read_text(encoding="utf-8").replace("[ -b /dev/vdc ]", "[ -e /dev/vdc ]")
    text = text.replace("/usr/lib/systemd/systemd", f"{tools}/systemd")
    text = text.replace("/usr/bin/python3", f"{tools}/python3")
    for name in ("/proc/", "/dev/", "/run/", "/srv/", "/sys/bus/"):
        text = text.replace(name, f"{tmp_path}{name}")
    lines = [
        f"export PATH={tools}" if line.startswith("export PATH=") else line
        for line in text.splitlines()
        # Never let the copy reach a real reboot path.
        if "sysrq" not in line
    ]
    script = tmp_path / "init"
    script.write_text("\n".join(lines) + "\n")

    def run(fail: str = "no-such-call") -> list[str]:
        subprocess.run(
            ["/usr/bin/bash", str(script)],
            env={"FAIL": fail},
            timeout=20,
            check=False,
            capture_output=True,
        )
        return log.read_text().splitlines()

    return run


def test_commit_golf_guest_mounts_state_and_hands_over_to_systemd(
    guest: Callable[..., list[str]], tmp_path: Path
) -> None:
    (tmp_path / "srv/commit-benchmark").mkdir()
    (tmp_path / "dev/vdc").touch()
    calls = guest()
    stage = f"mount -t ext4 -o rw,noatime,nosuid,nodev {tmp_path}/dev/vdc"
    wanted = (
        stage,
        "mount -t tmpfs -o mode=0755,nosuid,nodev,size=16m tmpfs /var/lib/systemd",
        "mount -t securityfs securityfs /sys/kernel/security",
        "modprobe vmw_vsock_virtio_transport",
        "systemd --system --unit=swarm-vsock-agent.service",
    )
    found = [next(i for i, c in enumerate(calls) if c.startswith(want)) for want in wanted]
    assert found == sorted(found) and found[-1] == len(calls) - 1
    unit = (tmp_path / "run/systemd/system/swarm-vsock-agent.service").read_text()
    assert "Wants=systemd-logind.service user@1000.service" in unit
    assert "Environment=SWARMLAB_FORMAL_GUEST=1" in unit
    assert "ExecStart=/usr/local/bin/swarm-vsock-agent" in unit


@pytest.mark.parametrize(
    ("fail", "built_in", "reported"),
    [("modprobe", False, True), ("modprobe", True, False), ("no-such-call", False, False)],
)
def test_missing_vsock_is_reported_on_the_console(
    fail: str, built_in: bool, reported: bool, guest: Callable[..., list[str]], tmp_path: Path
) -> None:
    (tmp_path / "srv/commit-benchmark").mkdir()
    if built_in:
        (tmp_path / "sys/bus/virtio/drivers/vmw_vsock_virtio_transport").mkdir(parents=True)
    assert guest(fail)[-1].startswith("systemd ")
    console = tmp_path / "dev/console"
    text = console.read_text() if console.exists() else ""
    assert ("no vsock: modprobe says no" in text) is reported


def test_commit_golf_guest_stops_without_its_stage_disk(
    guest: Callable[..., list[str]], tmp_path: Path
) -> None:
    (tmp_path / "srv/commit-benchmark").mkdir()
    (tmp_path / "dev/vdc").touch()
    calls = guest("/dev/vdc")
    assert any("reboot" in call for call in calls)
    reboot = next(i for i, call in enumerate(calls) if "reboot" in call)
    assert not any("systemd" in call for call in calls[:reboot])


def test_ticket_guest_still_runs_the_agent_directly(guest: Callable[..., list[str]]) -> None:
    calls = guest()
    assert any(
        call.startswith("python3 -I -S /usr/local/bin/swarm-vsock-agent")
        or call.startswith("swarm-vsock-agent")
        for call in calls
    )
    assert not any("systemd" in call or "securityfs" in call for call in calls)


# Guest preflight ----------------------------------------------------------


def test_probe_measures_this_kernel() -> None:
    done = subprocess.run(
        [sys.executable, "-I", "-B", "-c", wd._COMMIT_GOLF_PROBE],
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    assert wd._CommitGolfGuest.model_validate_json(done.stdout).landlock_abi >= -1


MANAGER = "/usr/bin/systemd-run --user --wait --pipe -p PrivatePIDs=yes true"


def _verify(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    probe: str,
    *,
    stage_mib: int = 32768,
    observe: Callable[[str, fc.CommandResult], fc.CommandResult] | None = None,
    request: dict[str, str] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Send one /v1/verify through the daemon and the vsock channel of the fake VM."""
    p = pool(root, monkeypatch)
    p.jailer = executable(root / "jailer", "#!/bin/sh\n")
    staged = Mock()
    monkeypatch.setattr(fc.FirecrackerInteractiveSession, "prepare_stage_disk", staged)
    real, commands = fc.FirecrackerInteractiveSession.exec, list[str]()

    def run(vm: Any, cmd: str, *args: Any, **kwargs: Any) -> fc.CommandResult:
        # The pool prepares an empty workspace first.
        if not cmd.startswith("git init"):
            commands.append(cmd)
        result = real(vm, cmd, *args, **kwargs)
        if observe and not cmd.startswith("git init"):
            result = observe(cmd, result)
        is_probe = "landlock_abi" in cmd
        return result.model_copy(update={"stdout": probe}) if is_probe else result

    monkeypatch.setattr(fc.FirecrackerInteractiveSession, "exec", run)
    daemon = wd.ClusterWorkerDaemon(
        port=0,
        token=TEST_TOKEN,
        pool=p,
        backend=backend(root),
        jailed_verify=True,
        stage_mib=stage_mib,
        max_mem_mib=24576,
        max_timeout_s=14940,
    )
    monkeypatch.setattr(daemon, "_reserve_resources", Mock(return_value=(0, 0)))
    try:
        body = {"verify_cmd": "judge", "timeout_s": 14940, "mem_mib": 24576, **(request or {})}
        reply = daemon._route("POST", "/v1/verify", json.dumps(body).encode())
        assert staged.called is bool(stage_mib)
        return reply, commands
    finally:
        assert daemon.active_verifies == 0
        assert not list((root / "run").glob("vm-*"))
        daemon.close()


def test_good_guest_is_verified_over_vsock(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reply, commands = _verify(root, monkeypatch, json.dumps(GOOD))
    assert "landlock_abi" in commands[0] and commands[1:] == [MANAGER, "bash -c judge"]
    assert reply["runner_receipt"]["stdout"] == "bash -c judge"


@pytest.mark.parametrize(
    ("probe", "message"),
    [
        (json.dumps({**GOOD, "landlock_abi": -1}), "measured no Landlock"),
        (json.dumps({**GOOD, "landlock_abi": 4}), "measured 4"),
        (json.dumps({**GOOD, "landlock_abi": 7}), "measured 7"),
        (json.dumps({**GOOD, "landlock_lsm": False}), "does not list landlock"),
        ("", "Landlock probe returned invalid output"),
    ],
)
def test_unfit_guest_is_refused_before_the_verification(
    probe: str, message: str, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[str] = []
    real = fc.FirecrackerInteractiveSession._rpc

    def rpc(vm: Any, request: dict[str, object], timeout: float) -> bytes:
        sent.append(str(request.get("cmd")))
        return real(vm, request, timeout)

    monkeypatch.setattr(fc.FirecrackerInteractiveSession, "_rpc", rpc)
    with pytest.raises(wd._HTTPError, match=message) as caught:
        _verify(root, monkeypatch, probe)
    assert caught.value.code == 500
    assert MANAGER not in sent
    assert "bash -c judge" not in sent


@pytest.mark.parametrize("failure", [1, 127, 124, "timeout", "lost"])
@pytest.mark.parametrize("manager", [False, True], ids=["landlock", "manager"])
def test_probe_failures_are_worker_errors(
    root: Path, monkeypatch: pytest.MonkeyPatch, manager: bool, failure: int | str
) -> None:
    sent: list[str] = []

    def observe(cmd: str, result: fc.CommandResult) -> fc.CommandResult:
        sent.append(cmd)
        if (cmd == MANAGER) != manager:
            return result
        if failure == "timeout":
            raise fc.GuestTimeoutError("timeout")
        if failure == "lost":
            raise fc.GuestTransportError("lost")
        stderr = "bus\nfailed\x00\x1b\x7f\u0085" + "x" * 1000
        return result.model_copy(update={"exit_code": failure, "stderr": stderr})

    with pytest.raises(wd._HTTPError, match=r"^commit\.golf preflight:") as caught:
        _verify(root, monkeypatch, json.dumps(GOOD), observe=observe)
    assert caught.value.code == 500
    assert "landlock_abi" in sent[0]
    assert sent[1:] == ([MANAGER] if manager else [])
    message = str(caught.value)
    assert ("user manager" if manager else "Landlock") in message
    if manager and isinstance(failure, int):
        assert str(failure) in message and "bus" in message and "failed" in message
        assert message.isprintable() and len(message) < 300


def test_both_probes_spend_the_request_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    vm = Mock()
    vm.exec.return_value = Mock(exit_code=0, stdout=json.dumps(GOOD))
    clock = Mock()
    monkeypatch.setattr(wd, "time", clock)
    clock.monotonic.side_effect = [0, 2, 5]
    assert wd._commit_golf_preflight(vm, 10) == 5
    assert vm.exec.call_args.kwargs["timeout_s"] == 8
    clock.monotonic.side_effect = [0, 2, 5]
    assert wd._commit_golf_preflight(vm, 120) == 115
    vm.exec.assert_called_with(MANAGER, timeout_s=30)
    clock.monotonic.side_effect = [0, 2, 10]
    with pytest.raises(wd._HTTPError) as caught:
        wd._commit_golf_preflight(vm, 10)
    assert caught.value.code == 504


def test_other_problems_are_not_probed(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, commands = _verify(root, monkeypatch, "", stage_mib=0)
    assert commands == ["bash -c judge"]


GOLF_CMD = shlex.join(runner.build_problem(DEFAULT_TRACK).verifier.command)
GOLF_REQUESTS = [
    {"verify_cmd": GOLF_CMD},
    {"verify_cmd": GOLF_CMD, "problem_id": "yukon-commit-golf"},
    {"verify_cmd": "judge", "problem_id": "yukon-commit-golf-product"},
]


@pytest.mark.parametrize("request_", GOLF_REQUESTS)
@pytest.mark.parametrize("jailed", [True, False])
def test_commit_golf_needs_a_stage_disk(
    jailed: bool, request_: dict[str, str], root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = pool(root, monkeypatch)
    p.jailer = executable(root / "jailer", "#!/bin/sh\n")
    create, run = Mock(wraps=p.create), Mock(wraps=fc.FirecrackerBackend.run_verified_receipt)

    def run_receipt(b: fc.FirecrackerBackend, request: ExecutionRequest) -> Any:
        return run(b, request)

    monkeypatch.setattr(p, "create", create)
    monkeypatch.setattr(fc.FirecrackerBackend, "run_verified_receipt", run_receipt)
    daemon = wd.ClusterWorkerDaemon(
        port=0,
        token=TEST_TOKEN,
        pool=p,
        backend=backend(root),
        jailed_verify=jailed,
        max_mem_mib=24576,
        max_timeout_s=14940,
    )
    monkeypatch.setattr(daemon, "_reserve_resources", Mock(return_value=(0, 0)))

    def verify(body: dict[str, Any]) -> dict[str, Any]:
        return daemon._route("POST", "/v1/verify", json.dumps(body).encode())

    try:
        with pytest.raises(wd._HTTPError, match="--stage-mib") as caught:
            verify({**request_, "timeout_s": 14940, "mem_mib": 24576})
        assert caught.value.code == 500
        assert not create.called and not run.called
        assert "runner_receipt" in verify({"verify_cmd": "judge", "problem_id": "other"})
        assert create.called is jailed and run.called is not jailed
    finally:
        daemon.close()


@pytest.mark.parametrize("request_", GOLF_REQUESTS)
def test_commit_golf_with_a_stage_disk_is_probed_first(
    request_: dict[str, str], root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, commands = _verify(root, monkeypatch, json.dumps(GOOD), request=request_)
    assert "landlock_abi" in commands[0]
    assert commands[1:] == [MANAGER, f"bash -c {shlex.quote(request_['verify_cmd'])}"]


def test_only_commit_golf_requests_are_recognized() -> None:
    for name in TRACKS:
        spec = runner.build_problem(name)
        assert golf.is_commit_golf_request(None, shlex.join(spec.verifier.command))
        assert golf.is_commit_golf_request(spec.problem_id, "true")
    # These packs use the same wrapper path.
    others = [
        consensus.build_yukon_consensus_fast_problem(),
        *(
            proximity.build_yukon_proximity_prize_problem(track.name)
            for track in proximity.list_tracks()
        ),
    ]
    for spec in others:
        command = shlex.join(spec.verifier.command)
        assert golf.GUEST_WRAPPER in command
        assert not golf.is_commit_golf_request(spec.problem_id, command)
        assert not golf.is_commit_golf_request(None, command)
    assert not golf.is_commit_golf_request(None, "echo 'unbalanced")


def test_jailer_limits_for_the_witness_shape(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tool = executable(root / "tool", "#!/bin/sh\n")
    kernel = _kernel(root / "vmlinux-7")
    vm = fc.FirecrackerInteractiveSession(
        "golf",
        root / "runs",
        tool,
        kernel,
        tool,
        2,
        24576,
        None,
        work_mib=4096,
        stage_mib=32768,
        jailer=tool,
    )
    monkeypatch.setattr(fc, "is_memory_backed_fs", Mock(return_value=False))
    argv = vm.jailer_argv()
    assert f"memory.max={(24576 + 512) << 20}" in argv and "--new-pid-ns" in argv
    # The jail gets the override under the fixed name; its host path is not exposed.
    assert str(kernel) not in argv
    vm.run_dir.mkdir(parents=True)
    api = Mock()
    monkeypatch.setattr(vm, "api", api)
    vm.boot()
    assert (vm.run_dir / "vmlinux").read_bytes() == kernel.read_bytes()
    paths = [call.args[1] for call in api.call_args_list]
    assert "/drives/stage" in paths and "/vsock" in paths


# Operator tools --------------------------------------------------------------


def test_plan_needs_a_checked_kernel_and_prints_the_worker_command(root: Path) -> None:
    def plan(*extra: str) -> dict[str, Any]:
        return runner.build_plan(runner.build_parser().parse_args(["--dry-run-plan", *extra]))

    def kernel_blockers(value: dict[str, Any]) -> list[str]:
        return [item for item in value["blockers"] if "--kernel" in item]

    assert "ABI >= 8" in kernel_blockers(plan())[0]
    kernel = _kernel(root / "vmlinux-7")
    assert kernel_blockers(plan("--kernel", str(kernel), "--kernel-sha256", "0" * 64))
    good = plan("--kernel", str(kernel), "--kernel-sha256", _sha(kernel))
    assert kernel_blockers(good) == []
    command = good["witness_worker_command"]
    assert command[command.index("--kernel-sha256") + 1] == _sha(kernel)
    assert command[command.index("--patch-path") + 1] == good["allowed_paths"][0]


def _host_check() -> Any:
    name = "check_commit_golf_host"
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_host_check_reads_the_kernel_and_the_vsock_module(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = _host_check()
    kernel = _kernel(root / "vmlinux-7")
    assert "7.0.0-56-generic" in host.check_kernel(kernel, _sha(kernel))
    with pytest.raises(ValueError, match="uncompressed"):
        host.kernel_release(_kernel(root / "vmlinuz", b"MZ" + b"\0" * 100))
    image = root / "image"
    monkeypatch.setattr(host, "ImageTree", checker.DirTree)
    with pytest.raises(ValueError, match="no module vsock, vmw_vsock_virtio_transport_common"):
        host.check_vsock(kernel, image, root)
    modules = image / "lib/modules/7.0.0-56-generic"
    files = [
        *(
            f"kernel/net/vmw_vsock/{name}.ko{end}"
            for name, end in zip(host.VSOCK_MODULES, (".zst", "", ".xz"), strict=True)
        ),
        "modules.dep.bin",
    ]
    for rel in files:
        (modules / rel).parent.mkdir(parents=True, exist_ok=True)
        (modules / rel).write_text("x")
    (image / "usr/sbin").mkdir(parents=True)
    executable(image / "usr/sbin/modprobe", "x")
    assert "has the vsock modules" in host.check_vsock(kernel, image, root)
    for rel in files:
        (modules / rel).unlink()
        with pytest.raises(ValueError, match="the image has no"):
            host.check_vsock(kernel, image, root)
        (modules / rel).write_text("x")
    (root / "config-7.0.0-56-generic").write_text("CONFIG_VIRTIO_VSOCKETS=y\n")
    assert "built into" in host.check_vsock(kernel, root / "absent", root)


def test_host_check_cli_reports_failures_and_writes_nothing(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    host = _host_check()
    kernel = _kernel(root / "vmlinux-7")
    before = sorted(os.listdir(root))
    argv = ["--rootfs", str(kernel), "--kernel", str(kernel), "--kernel-sha256", _sha(kernel)]
    assert host.main([*argv, "--ramdisk", str(root)]) == 1
    report = json.loads(capsys.readouterr().out)
    status = {row["name"]: row["status"] for row in report["checks"]}
    assert report["ready"] is False
    assert status["kernel"] == "pass" and status["rootfs"] == "fail"
    assert sorted(os.listdir(root)) == before
