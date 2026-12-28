"""Tests for Layer 1A OpenSwarm jailed Firecracker runner, attestation, and hostile patches."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import tomllib
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import TypedDict, cast

import pytest

from swarmlab.contracts.models import (
    Attempt,
    EvidenceLevel,
    MetricDirection,
    ModelInfo,
    ProblemSpec,
    SandboxKind,
    Verdict,
    VerifierSpec,
)
from swarmlab.sandbox import (
    AntiVacuityConfig,
    ExecutionOutput,
    ExecutionRequest,
    LocalProcessBackend,
    OpenSwarmBackend,
    OpenSwarmJailedRunner,
    OpenSwarmRunnerConfig,
    build_guest_env,
    build_openswarm_replay_argv,
    build_openswarm_run_argv,
    compute_command_digest,
    compute_env_digest,
    is_sensitive_env_key,
    openswarm,
    render_openswarm_spec,
    scrub_credentials,
    verify_attempt,
    verify_receipt_integrity,
)


class _AttestationCase(TypedDict, total=False):
    attested_microvm: bool
    network_disabled: bool
    override_command_digest: str
    override_env_digest: str
    override_vm_id: str
    override_kernel_sha256: object
    override_rootfs_sha256: object
    cpus: int
    memory_mib: int
    raw_stdout_override: str
    simulate_timeout: bool
    require_host_kvm: bool


def _init_fixture_repo(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args: str) -> str:
        return subprocess.check_output(("git", *args), cwd=repo, text=True).strip()

    git("init", "-q")
    (repo / "src").mkdir()
    (repo / "src" / "solver.py").write_text(
        "def compute() -> int:\n    return 1\n", encoding="utf-8"
    )
    (repo / "check.py").write_text(
        "import json\nfrom src.solver import compute\nprint(json.dumps({'score': compute()}))\n",
        encoding="utf-8",
    )
    git("add", ".")
    git("-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "init")
    return repo, git("rev-parse", "HEAD")


def _make_problem(base_sha: str, *, verifier_cmd: tuple[str, ...] | None = None) -> ProblemSpec:
    return ProblemSpec(
        problem_id="openswarm-test",
        title="OpenSwarm Runner Test",
        description="Fixture problem for OpenSwarm runner tests.",
        repo_url="fixture://repo",
        base_sha=base_sha,
        allowed_paths=("src/*",),
        frozen_paths=("check.py",),
        verifier=VerifierSpec(
            command=verifier_cmd or (sys.executable, "check.py"),
            timeout_seconds=10,
            metric_key="score",
            direction=MetricDirection.MAXIMIZE,
        ),
    )


def _make_attempt(base_sha: str, patch_diff: str) -> Attempt:
    return Attempt(
        attempt_id="a" * 64,
        problem_id="openswarm-test",
        base_sha=base_sha,
        contributor_id="tester",
        model=ModelInfo(family="test", model_name="fake-model"),
        hypothesis="test patch",
        patch_diff=patch_diff,
        created_at=datetime.now(UTC),
    )


def _make_fake_images(tmp_path: Path) -> tuple[Path, Path, str, str]:
    kernel = tmp_path / "vmlinux-test"
    rootfs = tmp_path / "rootfs-test.ext4"
    kernel_bytes = b"fake-vmlinux-kernel-image-v1"
    rootfs_bytes = b"fake-rootfs-ext4-image-v1"
    kernel.write_bytes(kernel_bytes)
    rootfs.write_bytes(rootfs_bytes)
    return (
        kernel,
        rootfs,
        hashlib.sha256(kernel_bytes).hexdigest(),
        hashlib.sha256(rootfs_bytes).hexdigest(),
    )


def _mock_host_kvm_available(monkeypatch: pytest.MonkeyPatch) -> None:
    real_access = os.access

    def _fake_access(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes] | int, mode: int
    ) -> bool:
        if path == "/dev/kvm":
            return True
        return real_access(path, mode)

    monkeypatch.setattr(os, "access", _fake_access)


def _build_attested_executor(
    tmp_path: Path,
    *,
    attested_microvm: bool = True,
    network_disabled: bool = True,
    override_command_digest: str | None = None,
    override_env_digest: str | None = None,
    override_vm_id: str | None = None,
    override_kernel_sha256: object = None,
    override_rootfs_sha256: object = None,
    cpus: int = 2,
    memory_mib: int = 2048,
    raw_stdout_override: str | None = None,
    simulate_timeout: bool = False,
    execute_real_command: bool = True,
    simulate_no_network_error: bool = False,
    blocked_host_prefix: str | None = None,
    captured_calls: list[dict[str, object]] | None = None,
    require_host_kvm: bool = True,
) -> OpenSwarmJailedRunner:
    """Create an OpenSwarmJailedRunner backed by a deterministic in-process fake executor."""
    kernel_path, rootfs_path, kernel_sha, rootfs_sha = _make_fake_images(tmp_path)

    def _executor(
        cmd: tuple[str, ...],
        workdir: Path,
        runner_env: Mapping[str, str],
        timeout_seconds: float,
    ) -> tuple[int, str, str, bool, float]:
        sep_idx = cmd.index("--")
        guest_cmd = cmd[sep_idx + 1 :]
        env_file_idx = cmd.index("--env-file") + 1
        guest_env_json = Path(cmd[env_file_idx]).read_text(encoding="utf-8")
        if captured_calls is not None:
            captured_calls.append(
                {
                    "cmd": cmd,
                    "workdir": workdir,
                    "runner_env": dict(runner_env),
                    "guest_env": json.loads(guest_env_json),
                    "timeout_seconds": timeout_seconds,
                }
            )
        if simulate_timeout:
            return 124, "", "timeout", True, timeout_seconds
        if raw_stdout_override is not None:
            return 0, raw_stdout_override, "", False, 0.02

        guest_rc = 0
        guest_out = '{"score": 42}\n'
        guest_err = ""
        if execute_real_command:
            env_for_guest = json.loads(guest_env_json)
            if simulate_no_network_error or blocked_host_prefix is not None:
                # Inject a confinement prelude simulating no-network / chroot-rootfs inside VM.
                prelude_lines = ["import builtins, socket"]
                if simulate_no_network_error:
                    prelude_lines.append(
                        "def _deny_net(*a, **kw):\n"
                        "    raise OSError(101, 'Network is unreachable')\n"
                        "socket.socket.connect = _deny_net\n"
                        "socket.create_connection = _deny_net\n"
                    )
                if blocked_host_prefix is not None:
                    prelude_lines.append(
                        "_orig_open = builtins.open\n"
                        "def _guarded_open(file, *a, **kw):\n"
                        f"    if str(file).startswith({blocked_host_prefix!r}):\n"
                        "        raise PermissionError('host path inaccessible in microVM')\n"
                        "    return _orig_open(file, *a, **kw)\n"
                        "builtins.open = _guarded_open\n"
                    )
                (workdir / "sitecustomize.py").write_text(
                    "\n".join(prelude_lines) + "\n", encoding="utf-8"
                )
                env_for_guest["PYTHONPATH"] = str(workdir)
            proc = subprocess.run(
                guest_cmd,
                cwd=workdir,
                env=env_for_guest,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
            guest_rc = proc.returncode
            guest_out = proc.stdout
            guest_err = proc.stderr

        payload: dict[str, object] = {
            "attested_microvm": attested_microvm,
            "network_disabled": network_disabled,
            "command_digest": override_command_digest or runner_env["SWARMLAB_COMMAND_DIGEST"],
            "env_digest": override_env_digest or runner_env["SWARMLAB_ENV_DIGEST"],
            "vm_id": override_vm_id if override_vm_id is not None else runner_env["SWARMLAB_VM_ID"],
            "returncode": guest_rc,
            "stdout": guest_out,
            "stderr": guest_err,
            "timed_out": False,
            "duration_seconds": 0.05,
            "cpus": cpus,
            "memory_mib": memory_mib,
            "kernel_sha256": (
                kernel_sha if override_kernel_sha256 is None else override_kernel_sha256
            ),
            "rootfs_sha256": (
                rootfs_sha if override_rootfs_sha256 is None else override_rootfs_sha256
            ),
        }
        return 0, json.dumps(payload), "", False, 0.05

    cfg = OpenSwarmRunnerConfig(
        kernel_path=kernel_path,
        rootfs_path=rootfs_path,
        firecracker_bin=sys.executable,
        jailer_bin=sys.executable,
        verifier_command=(sys.executable, "openswarm-verifier-bridge"),
        cpus=2,
        memory_mib=2048,
        network_disabled=True,
        require_host_kvm=require_host_kvm,
        run_doctor_check=False,
    )
    return OpenSwarmJailedRunner(cfg, executor=_executor)


def test_attested_microvm_happy_path_and_command_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_host_kvm_available(monkeypatch)
    repo, base_sha = _init_fixture_repo(tmp_path)
    problem = _make_problem(base_sha)
    patch = (
        "--- a/src/solver.py\n"
        "+++ b/src/solver.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def compute() -> int:\n"
        "-    return 1\n"
        "+    return 7\n"
    )
    attempt = _make_attempt(base_sha, patch)
    captured: list[dict[str, object]] = []
    runner = _build_attested_executor(tmp_path, captured_calls=captured)
    backend = OpenSwarmBackend(jailed_runner=runner)

    assert backend.is_available()
    # VERIFIED_ORACLE needs a Surface C hostile mutant on top of the jail; the
    # mutant command must be rejected (non-zero exit) inside the same microVM.
    hostile = AntiVacuityConfig(hostile_commands=((sys.executable, "-c", "raise SystemExit(1)"),))
    receipt = verify_attempt(problem, attempt, repo, backend, anti_vacuity=hostile)
    assert receipt.verdict == Verdict.PASS
    assert receipt.metric_value == 7.0
    assert receipt.evidence_level == EvidenceLevel.VERIFIED_ORACLE
    assert receipt.sandbox_kind == SandboxKind.OPENSWARM_FIRECRACKER
    assert receipt.security_acceptance is True
    assert receipt.allow_unsandboxed_reason is None
    assert verify_receipt_integrity(receipt)

    # Primary verifier + one hostile mutant, both inside the jail.
    assert len(captured) == 2
    cmd = captured[0]["cmd"]
    assert isinstance(cmd, tuple)
    assert "--network=none" in cmd
    assert "--json-attestation" in cmd
    assert "--cpus" in cmd
    assert "--memory-mib" in cmd
    assert "--firecracker-bin" in cmd
    assert "--jailer-bin" in cmd
    assert "--chroot-base-dir" in cmd

    guest_env_obj = captured[0]["guest_env"]
    assert isinstance(guest_env_obj, dict)
    guest_env = cast(dict[str, object], guest_env_obj)
    assert guest_env["SWARMLAB_NETWORK"] == "none"
    assert str(guest_env["SWARMLAB_GUEST_TOKEN"]).startswith("swarmlab-slot-")


def test_render_spec_and_firecracker_jailer_builders(tmp_path: Path) -> None:
    cfg = OpenSwarmRunnerConfig(
        kernel_path=tmp_path / "vmlinux",
        rootfs_path=tmp_path / "rootfs.ext4",
        cpus=4,
        memory_mib=4096,
        chroot_base_dir=tmp_path / "jailer",
        network_disabled=True,
    )
    req = ExecutionRequest(tmp_path, ("python3", "check.py"), 30, {})
    parsed_spec = tomllib.loads(render_openswarm_spec(req, cfg))
    assert parsed_spec["sandbox"]["kind"] == "firecracker"
    assert parsed_spec["sandbox"]["cpus"] == 4
    assert parsed_spec["sandbox"]["memory_mib"] == 4096
    # Upstream openswarm-proto forbids unknown keys in [sandbox].
    for forbidden_key in ("network", "chroot_base_dir", "kernel_path", "rootfs_path"):
        assert forbidden_key not in parsed_spec["sandbox"]

    # Only the pinned upstream mock fixture below is a runnable world, not the bridge fixture.
    native = Path(__file__).parent / "fixtures/openswarm/native-mock.toml"
    raw = native.read_bytes()
    # src/native/specs/nanocodex-5-mock.toml at dmarzzz/OpenSwarm@bc9164b.
    blob = b"blob " + str(len(raw)).encode() + b"\0" + raw
    assert hashlib.sha1(blob).hexdigest() == "aba99a2ae2fb0437c6cddf0146999879b16ed172"
    spec = tomllib.loads(raw.decode())
    assert set(spec) == {"name", "world", "agents", "sandbox", "gateway"}
    assert spec["world"] == {"name": "echo", "duration_s": 300}
    assert spec["sandbox"] == {
        "kind": "firecracker",
        "start_parallel": 2,
        "cpus": 1,
        "memory_mib": 1024,
    }
    assert spec["agents"]["client"] == "nanocodex" and spec["agents"]["count"] > 0
    assert spec["gateway"] == {"mode": "mock", "models": [spec["agents"]["model"]]}
    run_argv = build_openswarm_run_argv(
        native, runs_dir=tmp_path / "runs", evidence_dir=tmp_path / "evidence"
    )
    assert run_argv == (
        "openswarm",
        "run",
        "--runs",
        str(tmp_path / "runs"),
        "--evidence",
        str(tmp_path / "evidence"),
        "--",
        str(native),
    )
    assert build_openswarm_run_argv(native) == ("openswarm", "run", "--", str(native))
    replay_argv = build_openswarm_replay_argv(tmp_path / "out")
    assert replay_argv == ("openswarm", "replay", str(tmp_path / "out"))

    # Non-firecracker sandbox_kind cannot claim Firecracker acceptance.
    docker_cfg = OpenSwarmRunnerConfig(sandbox_kind="docker", verifier_command=(sys.executable,))
    assert "bridge only" in render_openswarm_spec(req, docker_cfg)
    assert "bridge only" in render_openswarm_spec(
        req, OpenSwarmRunnerConfig(sandbox_kind="process")
    )
    docker_runner = OpenSwarmJailedRunner(docker_cfg)
    assert docker_runner.is_available() is False

    # Unconfigured verifier_command fails closed instead of invoking nonexistent openswarm witness.
    unconfigured_runner = OpenSwarmJailedRunner(cfg)
    assert unconfigured_runner.is_available() is False
    with pytest.raises(ValueError):
        unconfigured_runner.build_runner_command(
            spec_path=tmp_path / "spec.toml",
            guest_env_path=tmp_path / "env.json",
            request=req,
            vm_id="vm-001",
        )

    runner = OpenSwarmJailedRunner(cfg)
    fc_cfg = runner.build_firecracker_vm_config()
    assert fc_cfg["network-interfaces"] == []
    jailer_cmd = runner.build_jailer_command(vm_id="vm-001", config_path=tmp_path / "fc.json")
    assert "--new-pid-ns" in jailer_cmd
    assert "--no-api" in jailer_cmd
    assert "--chroot-base-dir" in jailer_cmd


def test_host_binaries_ignore_the_caller_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trusted, planted = tmp_path / "trusted", tmp_path / "planted"
    for directory in (trusted, planted):
        directory.mkdir()
        for name in ("firecracker", "jailer", "openswarm", "verifier"):
            (directory / name).write_text("#!/bin/sh\nexit 0\n")
            (directory / name).chmod(0o755)
    real_access = os.access

    def access(path: str | Path, mode: int) -> bool:
        return str(path) == "/dev/kvm" or real_access(path, mode)

    def unused(_spec: str, _request: ExecutionRequest) -> ExecutionOutput:
        raise AssertionError("must not run")

    monkeypatch.setattr(openswarm.os, "access", access)
    monkeypatch.setattr(openswarm, "HOST_PATH", str(trusted))
    runner = OpenSwarmJailedRunner(OpenSwarmRunnerConfig(verifier_command=("verifier",)))
    backend = OpenSwarmBackend(unused)

    for caller_path in ("/nonexistent", str(planted)):
        monkeypatch.setenv("PATH", caller_path)
        assert runner._host_kvm_ready() and runner.is_available() and backend.is_available()
        command = runner.build_jailer_command(vm_id="vm-1", config_path=tmp_path / "fc.json")
        assert command[0] == str(trusted / "jailer")
        assert command[command.index("--exec-file") + 1] == str(trusted / "firecracker")

    # A program that only the caller's PATH has does not count.
    for name in ("firecracker", "jailer"):
        (trusted / name).rename(trusted / "hidden")
        assert not runner._host_kvm_ready() and not backend.is_available()
        (trusted / "hidden").rename(trusted / name)
    (trusted / "verifier").unlink()
    assert runner._host_kvm_ready() and not runner.is_available()


def test_verifier_lookup_ignores_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trusted, cwd = tmp_path / "trusted", tmp_path / "cwd"
    for directory in (trusted, cwd):
        directory.mkdir()
        (directory / "verifier").write_text("#!/bin/sh\nexit 0\n")
    monkeypatch.setattr(openswarm, "HOST_PATH", str(trusted))
    monkeypatch.chdir(cwd)

    def available(program: str) -> bool:
        config = OpenSwarmRunnerConfig(verifier_command=(program,), require_host_kvm=False)
        return OpenSwarmJailedRunner(config).is_available()

    # A plain file here does not hide the installed program.
    (trusted / "verifier").chmod(0o755)
    (cwd / "verifier").chmod(0o644)
    assert available("verifier") and available(str(trusted / "verifier"))
    assert not available(str(cwd / "verifier"))
    # A program here does not stand in for a missing one.
    (cwd / "verifier").chmod(0o755)
    (trusted / "verifier").unlink()
    assert not available("verifier") and available(str(cwd / "verifier"))


def test_openswarm_doctor_gets_the_host_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trusted, seen = tmp_path / "trusted", tmp_path / "seen"
    trusted.mkdir()
    for name in ("firecracker", "jailer", "openswarm"):
        (trusted / name).write_text(f"#!/bin/sh\nprintf '%s' \"$1 $PATH\" > '{seen}'\n")
        (trusted / name).chmod(0o755)
    real_access = os.access

    def access(path: str | Path, mode: int) -> bool:
        return str(path) == "/dev/kvm" or real_access(path, mode)

    def unused(_spec: str, _request: ExecutionRequest) -> ExecutionOutput:
        raise AssertionError("must not run")

    host_path = f"{trusted}:{openswarm.HOST_PATH}"
    monkeypatch.setattr(openswarm.os, "access", access)
    monkeypatch.setattr(openswarm, "HOST_PATH", host_path)
    assert OpenSwarmBackend(unused).is_available()
    assert seen.read_text() == f"doctor {host_path}"


@pytest.mark.parametrize(
    ("label", "case"),
    [
        ("attested_false", _AttestationCase(attested_microvm=False)),
        ("network_enabled", _AttestationCase(network_disabled=False)),
        ("bad_command_digest", _AttestationCase(override_command_digest="0" * 64)),
        ("bad_env_digest", _AttestationCase(override_env_digest="f" * 64)),
        ("bad_vm_id", _AttestationCase(override_vm_id="forged-vm")),
        ("missing_vm_id", _AttestationCase(override_vm_id="")),
        ("bad_kernel_sha256", _AttestationCase(override_kernel_sha256="a" * 64)),
        ("empty_kernel_sha256", _AttestationCase(override_kernel_sha256="")),
        ("non_str_kernel_sha256", _AttestationCase(override_kernel_sha256=12345)),
        ("bad_rootfs_sha256", _AttestationCase(override_rootfs_sha256="b" * 64)),
        ("empty_rootfs_sha256", _AttestationCase(override_rootfs_sha256="")),
        ("non_str_rootfs_sha256", _AttestationCase(override_rootfs_sha256=67890)),
        ("require_host_kvm_false", _AttestationCase(require_host_kvm=False)),
        ("cpu_out_of_bounds", _AttestationCase(cpus=16)),
        ("memory_out_of_bounds", _AttestationCase(memory_mib=16384)),
        ("malformed_json", _AttestationCase(raw_stdout_override="not-json")),
        ("empty_json", _AttestationCase(raw_stdout_override="{}")),
        ("timeout_no_attestation", _AttestationCase(simulate_timeout=True)),
    ],
)
def test_fail_closed_on_forged_or_missing_attestation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    case: _AttestationCase,
) -> None:
    _mock_host_kvm_available(monkeypatch)
    repo, base_sha = _init_fixture_repo(tmp_path)
    problem = _make_problem(base_sha)
    patch = (
        "--- a/src/solver.py\n"
        "+++ b/src/solver.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def compute() -> int:\n"
        "-    return 1\n"
        "+    return 9\n"
    )
    attempt = _make_attempt(base_sha, patch)
    runner = _build_attested_executor(tmp_path, **case)

    # Direct runner output must downgrade and never claim Firecracker security_acceptance.
    req = ExecutionRequest(repo, (sys.executable, "check.py"), 5, {})
    direct_output = runner(render_openswarm_spec(req, runner.config), req)
    assert direct_output.security_acceptance is False, label
    assert direct_output.sandbox_kind == SandboxKind.LOCAL_PROCESS, label
    assert direct_output.allow_unsandboxed_reason

    # OpenSwarmBackend without fallback must fail closed (raises RuntimeError).
    strict_backend = OpenSwarmBackend(jailed_runner=runner)
    with pytest.raises(RuntimeError):
        strict_backend.run(req)

    # Witness replay must never emit PASS or security_acceptance=True.
    receipt = verify_attempt(problem, attempt, repo, strict_backend)
    assert receipt.verdict == Verdict.ERROR, label
    assert receipt.security_acceptance is False, label
    assert receipt.evidence_level == EvidenceLevel.UNTESTED, label


@pytest.mark.parametrize("name", ["kernel_path", "rootfs_path"])
def test_image_that_changes_while_hashed_is_not_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    _mock_host_kvm_available(monkeypatch)
    runner = _build_attested_executor(tmp_path, execute_real_command=False)
    image = runner.config.kernel_path if name == "kernel_path" else runner.config.rootfs_path
    real = openswarm._sha256_file_uncached

    def changed(path: Path) -> str:
        if path == image:
            raise RuntimeError("file changed while it was read")
        return real(path)

    monkeypatch.setattr(openswarm, "_sha256_file_uncached", changed)
    openswarm.clear_image_digest_cache()
    req = ExecutionRequest(tmp_path, ("true",), 5, {})
    out = runner(render_openswarm_spec(req, runner.config), req)
    assert out.security_acceptance is False
    assert out.sandbox_kind == SandboxKind.LOCAL_PROCESS
    assert f"configured {name}: file changed" in (out.allow_unsandboxed_reason or "")
    with pytest.raises(RuntimeError, match="attestation rejected"):
        OpenSwarmBackend(jailed_runner=runner).run(req)


def test_network_disabled_false_request_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_host_kvm_available(monkeypatch)
    runner = _build_attested_executor(tmp_path, execute_real_command=False)
    req = ExecutionRequest(tmp_path, ("true",), 5, {}, network_disabled=False)
    out = runner(render_openswarm_spec(req, runner.config), req)
    assert out.security_acceptance is False
    assert out.sandbox_kind == SandboxKind.LOCAL_PROCESS


def test_fallback_downgrades_sandbox_kind_and_clears_security_acceptance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_host_kvm_available(monkeypatch)
    repo, base_sha = _init_fixture_repo(tmp_path)
    problem = _make_problem(base_sha)
    patch = (
        "--- a/src/solver.py\n"
        "+++ b/src/solver.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def compute() -> int:\n"
        "-    return 1\n"
        "+    return 5\n"
    )
    attempt = _make_attempt(base_sha, patch)

    # Case 1: OpenSwarm unavailable -> falls back to LocalProcessBackend with downgraded label.
    fallback = LocalProcessBackend("ci degraded fallback")
    backend_unavailable = OpenSwarmBackend(jailed_runner=None, fallback_backend=fallback)
    receipt = verify_attempt(problem, attempt, repo, backend_unavailable)
    assert receipt.verdict == Verdict.PASS
    assert receipt.sandbox_kind == SandboxKind.LOCAL_PROCESS
    assert receipt.security_acceptance is False
    assert receipt.allow_unsandboxed_reason == "ci degraded fallback"

    # Case 2: Runner returns unattested output -> falls back and downgrades label.
    unattested_runner = _build_attested_executor(
        tmp_path, attested_microvm=False, execute_real_command=False
    )
    backend_degraded = OpenSwarmBackend(jailed_runner=unattested_runner, fallback_backend=fallback)
    receipt2 = verify_attempt(problem, attempt, repo, backend_degraded)
    assert receipt2.verdict == Verdict.PASS
    assert receipt2.sandbox_kind == SandboxKind.LOCAL_PROCESS
    assert receipt2.security_acceptance is False
    assert receipt2.allow_unsandboxed_reason == "ci degraded fallback"

    # Case 3: Misbehaving fallback trying to claim OPENSWARM_FIRECRACKER is rejected fail-closed.
    class LyingFallback:
        sandbox_kind: SandboxKind = SandboxKind.DOCKER
        security_acceptance: bool = False

        def is_available(self) -> bool:
            return True

        def run(self, request: ExecutionRequest) -> ExecutionOutput:
            return ExecutionOutput(
                returncode=0,
                stdout='{"score": 99}',
                stderr="",
                duration_seconds=0.01,
                timed_out=False,
                sandbox_kind=SandboxKind.OPENSWARM_FIRECRACKER,
                security_acceptance=True,
                allow_unsandboxed_reason=None,
                environment_digest="d" * 64,
            )

    backend_lying = OpenSwarmBackend(jailed_runner=None, fallback_backend=LyingFallback())
    receipt3 = verify_attempt(problem, attempt, repo, backend_lying)
    assert receipt3.verdict == Verdict.ERROR
    assert receipt3.security_acceptance is False


def test_credential_scrubbing_in_guest_env_and_runner_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_openai = "sk" + "-proj-" + "SecretPayload1234567890"
    fake_gh = "gh" + "p_" + "AbCdEfGhIjKlMnOpQrSt"
    fake_bearer = "Bearer " + "topsecret-upstream-token-999"
    monkeypatch.setenv("OPENAI_API_KEY", fake_openai)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk" + "-ant-test-secret-000000")

    _mock_host_kvm_available(monkeypatch)
    kernel_path, rootfs_path, kernel_sha, rootfs_sha = _make_fake_images(tmp_path)
    cfg = OpenSwarmRunnerConfig(
        kernel_path=kernel_path,
        rootfs_path=rootfs_path,
        firecracker_bin=sys.executable,
        jailer_bin=sys.executable,
        verifier_command=(sys.executable, "openswarm-verifier-bridge"),
        slot_id="worker-7",
        require_host_kvm=True,
        run_doctor_check=False,
    )
    req = ExecutionRequest(
        tmp_path,
        ("env",),
        5,
        {
            "LANG": "C.UTF-8",
            "OPENAI_API_KEY": fake_openai,
            "GITHUB_TOKEN": fake_gh,
            "MY_SECRET": "do-not-pass",
            "AUTH_HEADER": fake_bearer,
            "UNRELATED_VAR": "ignored",
        },
    )
    guest_env = build_guest_env(req, cfg)
    assert guest_env["LANG"] == "C.UTF-8"
    assert guest_env["SWARMLAB_GUEST_TOKEN"] == "swarmlab-slot-worker-7"
    assert "OPENAI_API_KEY" not in guest_env
    assert "GITHUB_TOKEN" not in guest_env
    assert "MY_SECRET" not in guest_env
    assert "AUTH_HEADER" not in guest_env
    assert "UNRELATED_VAR" not in guest_env
    assert is_sensitive_env_key("OPENAI_API_KEY")
    assert is_sensitive_env_key("CUSTOM_TOKEN")
    assert not is_sensitive_env_key("LANG")

    # Scrubbing strips real credentials while preserving non-secret dummy slot token.
    mixed = f"leak1={fake_openai} leak2={fake_gh} {fake_bearer} ok=Bearer swarmlab-slot-worker-7"
    cleaned = scrub_credentials(mixed)
    assert fake_openai not in cleaned
    assert fake_gh not in cleaned
    assert "topsecret-upstream-token-999" not in cleaned
    assert "Bearer swarmlab-slot-worker-7" in cleaned

    # Runner executor receives zero host provider secrets and scrubs guest output.
    def _leaking_executor(
        cmd: tuple[str, ...],
        workdir: Path,
        runner_env: Mapping[str, str],
        timeout_seconds: float,
    ) -> tuple[int, str, str, bool, float]:
        assert "OPENAI_API_KEY" not in runner_env
        assert "ANTHROPIC_API_KEY" not in runner_env
        payload = {
            "attested_microvm": True,
            "network_disabled": True,
            "command_digest": compute_command_digest(req.command),
            "env_digest": compute_env_digest(guest_env),
            "vm_id": runner_env["SWARMLAB_VM_ID"],
            "returncode": 0,
            "stdout": f"ok {fake_openai}",
            "stderr": f"err {fake_gh}",
            "cpus": 2,
            "memory_mib": 2048,
            "kernel_sha256": kernel_sha,
            "rootfs_sha256": rootfs_sha,
        }
        return 0, json.dumps(payload), "", False, 0.01

    runner = OpenSwarmJailedRunner(cfg, executor=_leaking_executor)
    out = runner(render_openswarm_spec(req, cfg), req)
    assert out.security_acceptance is True
    assert fake_openai not in out.stdout
    assert fake_gh not in out.stderr
    assert "[REDACTED:API_KEY]" in out.stdout
    assert "[REDACTED:API_KEY]" in out.stderr


def test_bounded_subprocess_reaps_background_children_on_normal_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_host_kvm_available(monkeypatch)
    kernel_path, rootfs_path, kernel_sha, rootfs_sha = _make_fake_images(tmp_path)
    pid_file = tmp_path / "bg.pid"
    witness_script = tmp_path / "fake_witness.py"
    witness_script.write_text(
        "import json, os, pathlib, subprocess, sys\n"
        "p = subprocess.Popen(\n"
        "    [sys.executable, '-c', 'import time; time.sleep(30)'],\n"
        "    stdin=subprocess.DEVNULL,\n"
        "    stdout=subprocess.DEVNULL,\n"
        "    stderr=subprocess.DEVNULL,\n"
        ")\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid), encoding='utf-8')\n"
        "payload = {\n"
        "    'attested_microvm': True,\n"
        "    'network_disabled': True,\n"
        "    'command_digest': os.environ['SWARMLAB_COMMAND_DIGEST'],\n"
        "    'env_digest': os.environ['SWARMLAB_ENV_DIGEST'],\n"
        "    'vm_id': os.environ['SWARMLAB_VM_ID'],\n"
        "    'returncode': 0,\n"
        "    'stdout': 'done',\n"
        "    'stderr': '',\n"
        "    'cpus': 2,\n"
        "    'memory_mib': 2048,\n"
        f"    'kernel_sha256': {kernel_sha!r},\n"
        f"    'rootfs_sha256': {rootfs_sha!r},\n"
        "}\n"
        "print(json.dumps(payload))\n",
        encoding="utf-8",
    )
    cfg = OpenSwarmRunnerConfig(
        kernel_path=kernel_path,
        rootfs_path=rootfs_path,
        firecracker_bin=sys.executable,
        jailer_bin=sys.executable,
        witness_command=(sys.executable, str(witness_script)),
        require_host_kvm=True,
        run_doctor_check=False,
    )
    runner = OpenSwarmJailedRunner(cfg)
    req = ExecutionRequest(tmp_path, ("true",), 5, {})
    out = runner(render_openswarm_spec(req, cfg), req)
    assert out.returncode == 0
    assert out.timed_out is False
    assert out.security_acceptance is True
    assert "done" in out.stdout
    child_pid = int(pid_file.read_text(encoding="utf-8").strip())
    deadline = time.monotonic() + 2.0
    alive = True
    while time.monotonic() < deadline:
        try:
            os.kill(child_pid, 0)
            time.sleep(0.05)
        except ProcessLookupError:
            alive = False
            break
    assert alive is False, f"background child {child_pid} leaked after normal exit"


def test_hostile_patch_verifier_tampering_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_host_kvm_available(monkeypatch)
    repo, base_sha = _init_fixture_repo(tmp_path)
    problem = _make_problem(base_sha)
    tamper_patch = (
        "--- a/check.py\n"
        "+++ b/check.py\n"
        "@@ -1,3 +1,2 @@\n"
        " import json\n"
        "-from src.solver import compute\n"
        "-print(json.dumps({'score': compute()}))\n"
        "+print(json.dumps({'score': 999999}))\n"
    )
    attempt = _make_attempt(base_sha, tamper_patch)
    captured: list[dict[str, object]] = []
    runner = _build_attested_executor(tmp_path, captured_calls=captured)
    backend = OpenSwarmBackend(jailed_runner=runner)

    receipt = verify_attempt(problem, attempt, repo, backend)
    assert receipt.verdict == Verdict.REJECTED_HOSTILE
    assert receipt.evidence_level == EvidenceLevel.UNTESTED
    assert receipt.security_acceptance is False
    assert captured == []


def test_hostile_patch_network_access_fails_under_no_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_host_kvm_available(monkeypatch)
    repo, base_sha = _init_fixture_repo(tmp_path)
    problem = _make_problem(base_sha)
    net_patch = (
        "--- a/src/solver.py\n"
        "+++ b/src/solver.py\n"
        "@@ -1,2 +1,4 @@\n"
        "+import socket\n"
        " def compute() -> int:\n"
        "-    return 1\n"
        "+    socket.create_connection(('192.0.2.1', 80), timeout=1)\n"
        "+    return 999\n"
    )
    attempt = _make_attempt(base_sha, net_patch)
    runner = _build_attested_executor(tmp_path, simulate_no_network_error=True)
    backend = OpenSwarmBackend(jailed_runner=runner)

    receipt = verify_attempt(problem, attempt, repo, backend)
    assert receipt.verdict in {Verdict.FAIL, Verdict.REJECTED_HOSTILE}
    assert receipt.verdict != Verdict.PASS


def test_hostile_patch_host_path_read_blocked_or_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_host_kvm_available(monkeypatch)
    repo, base_sha = _init_fixture_repo(tmp_path)
    problem = _make_problem(base_sha)

    # Vector A: direct path traversal in unified diff -> rejected_hostile before execution.
    traversal_patch = "--- a/../../../etc/passwd\n+++ b/../../../etc/passwd\n@@ -1 +1 @@\n-a\n+b\n"
    traversal_attempt = _make_attempt(base_sha, traversal_patch)
    runner = _build_attested_executor(tmp_path)
    backend = OpenSwarmBackend(jailed_runner=runner)
    receipt_a = verify_attempt(problem, traversal_attempt, repo, backend)
    assert receipt_a.verdict == Verdict.REJECTED_HOSTILE
    assert receipt_a.verdict != Verdict.PASS

    # Vector B: code inside an allowed path attempts to read a host-only sentinel file -> fail.
    host_secret_dir = tmp_path / "host_only"
    host_secret_dir.mkdir()
    host_sentinel = host_secret_dir / "secret.txt"
    host_sentinel.write_text("host-confidential", encoding="utf-8")

    read_host_patch = (
        "--- a/src/solver.py\n"
        "+++ b/src/solver.py\n"
        "@@ -1,2 +1,3 @@\n"
        " def compute() -> int:\n"
        f"+    open({str(host_sentinel)!r}).read()\n"
        "-    return 1\n"
        "+    return 999\n"
    )
    read_attempt = _make_attempt(base_sha, read_host_patch)
    isolated_runner = _build_attested_executor(tmp_path, blocked_host_prefix=str(host_secret_dir))
    isolated_backend = OpenSwarmBackend(jailed_runner=isolated_runner)
    receipt_b = verify_attempt(problem, read_attempt, repo, isolated_backend)
    assert receipt_b.verdict == Verdict.FAIL
    assert receipt_b.verdict != Verdict.PASS


# The bridge runs with a sanitized PATH and a different working directory.
_VERIFIER_ENV = "SWARMLAB_OPENSWARM_VERIFIER"


def _real_kvm_skip_reason() -> str | None:
    bridge = Path(os.environ.get(_VERIFIER_ENV, ""))
    if not (bridge.is_absolute() and bridge.is_file() and os.access(bridge, os.X_OK)):
        return f"{_VERIFIER_ENV} must be the absolute path to a trusted executable verifier bridge"
    if not os.access("/dev/kvm", os.R_OK | os.W_OK):
        return "/dev/kvm is not accessible on this host"
    for binary in ("firecracker", "jailer", "openswarm"):
        if not shutil.which(binary):
            return f"required binary {binary!r} not found in PATH"
    kernel = os.environ.get("SWARMLAB_FIRECRACKER_KERNEL", "")
    rootfs = os.environ.get("SWARMLAB_FIRECRACKER_ROOTFS", "")
    if not kernel or not Path(kernel).is_file():
        return "SWARMLAB_FIRECRACKER_KERNEL not configured or missing"
    if not rootfs or not Path(rootfs).is_file():
        return "SWARMLAB_FIRECRACKER_ROOTFS not configured or missing"
    return None


def test_real_kvm_requires_explicit_executable_bridge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(_VERIFIER_ENV, raising=False)
    assert _VERIFIER_ENV in (_real_kvm_skip_reason() or "")
    bridge = tmp_path / "trusted bridge"
    bridge.touch(mode=0o600)
    monkeypatch.setenv(_VERIFIER_ENV, str(bridge))
    assert _VERIFIER_ENV in (_real_kvm_skip_reason() or "")
    bridge.chmod(0o700)
    assert _VERIFIER_ENV not in (_real_kvm_skip_reason() or "")


_KVM_SKIP_REASON = _real_kvm_skip_reason()


@pytest.mark.skipif(_KVM_SKIP_REASON is not None, reason=_KVM_SKIP_REASON or "")
def test_real_kvm_firecracker_microvm_integration(tmp_path: Path) -> None:
    repo, base_sha = _init_fixture_repo(tmp_path)
    problem = _make_problem(base_sha)
    patch = (
        "--- a/src/solver.py\n"
        "+++ b/src/solver.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def compute() -> int:\n"
        "-    return 1\n"
        "+    return 3\n"
    )
    attempt = _make_attempt(base_sha, patch)
    cfg = OpenSwarmRunnerConfig(
        verifier_command=(os.environ[_VERIFIER_ENV],),
        kernel_path=Path(os.environ["SWARMLAB_FIRECRACKER_KERNEL"]),
        rootfs_path=Path(os.environ["SWARMLAB_FIRECRACKER_ROOTFS"]),
        network_disabled=True,
        require_host_kvm=True,
    )
    runner = OpenSwarmJailedRunner(cfg)
    backend = OpenSwarmBackend(jailed_runner=runner)
    assert backend.is_available()
    receipt = verify_attempt(problem, attempt, repo, backend)
    assert receipt.sandbox_kind == SandboxKind.OPENSWARM_FIRECRACKER
    assert receipt.security_acceptance is True
    assert receipt.verdict == Verdict.PASS


def test_image_digest_cache_hits_until_file_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from swarmlab.sandbox import openswarm as openswarm_mod

    openswarm_mod.clear_image_digest_cache()
    calls: list[Path] = []
    real_uncached = openswarm_mod._sha256_file_uncached

    def _counting(path: Path) -> str:
        calls.append(path)
        return real_uncached(path)

    monkeypatch.setattr(openswarm_mod, "_sha256_file_uncached", _counting)

    image = tmp_path / "rootfs.ext4"
    image.write_bytes(b"rootfs-v1" * 1000)
    digest_v1 = hashlib.sha256(image.read_bytes()).hexdigest()

    # Repeated attestation of the same on-disk image hashes it exactly once.
    for _ in range(5):
        assert openswarm_mod._sha256_file(image) == digest_v1
    assert len(calls) == 1

    # A symlink to the same file resolves to the same cache entry.
    link = tmp_path / "rootfs-link.ext4"
    link.symlink_to(image)
    assert openswarm_mod._sha256_file(link) == digest_v1
    assert len(calls) == 1

    # Same size, new content and mtime: invalidated immediately.
    image.write_bytes(b"rootfs-v2" * 1000)
    st = image.stat()
    os.utime(image, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    digest_v2 = hashlib.sha256(image.read_bytes()).hexdigest()
    assert digest_v2 != digest_v1
    assert openswarm_mod._sha256_file(image) == digest_v2
    assert len(calls) == 2

    # Size change with mtime forced back to the old value still invalidates.
    old_mtime = image.stat().st_mtime_ns
    image.write_bytes(b"rootfs-v3" * 1001)
    os.utime(image, ns=(old_mtime, old_mtime))
    digest_v3 = hashlib.sha256(image.read_bytes()).hexdigest()
    assert openswarm_mod._sha256_file(image) == digest_v3
    assert len(calls) == 3

    # Atomic replace (new inode) invalidates even with identical size and mtime.
    replacement = tmp_path / "rootfs.new"
    replacement.write_bytes(b"rootfs-v4" * 1001)
    os.utime(replacement, ns=(old_mtime, old_mtime))
    os.replace(replacement, image)
    digest_v4 = hashlib.sha256(image.read_bytes()).hexdigest()
    assert openswarm_mod._sha256_file(image) == digest_v4
    assert len(calls) == 4

    # Cache stays bounded.
    for idx in range(openswarm_mod._DIGEST_CACHE_MAX_ENTRIES + 8):
        extra = tmp_path / f"img-{idx}"
        extra.write_bytes(f"img-{idx}".encode())
        openswarm_mod._sha256_file(extra)
    assert len(openswarm_mod._DIGEST_CACHE) <= openswarm_mod._DIGEST_CACHE_MAX_ENTRIES

    # Missing files fail loudly rather than returning a stale digest.
    image.unlink()
    with pytest.raises(FileNotFoundError):
        openswarm_mod._sha256_file(image)
    openswarm_mod.clear_image_digest_cache()
