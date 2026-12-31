"""Run 1 staging fixes: jailed Witness verify, OpenAI output-cap field, signed-board CLI."""

from __future__ import annotations

import json
import os
import shlex
import stat
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast

import pytest

from swarmlab.cluster.fleet_runner import (
    FleetRunner,
    _DispatchedWitness,
    build_parser,
    config_from_args,
)
from swarmlab.cluster.worker_daemon import ClusterWorkerDaemon
from swarmlab.contracts import EvidenceLevel, MetricDirection, ProblemSpec, VerifierSpec
from swarmlab.contracts.hashing import canonical_sha256
from swarmlab.harness.live_agent import (
    DEFAULT_EVIDENCE_FLOOR,
    FrontierHint,
    ModelPricing,
    OpenAICompatibleLLMClient,
    parse_verify_envelope,
)
from swarmlab.sandbox.firecracker import (
    CommandResult,
    FirecrackerInteractiveSession,
    FirecrackerSnapshotPool,
    GuestTimeoutError,
    GuestTransportError,
    RunReceipt,
)
from test_firecracker_cluster import TEST_TOKEN, api, init_mirror, pool

pytestmark = pytest.mark.slow

PATCH = "--- a/a.txt\n+++ b/a.txt\n@@ -1 +1 @@\n-before\n+after\n"


# ---------------------------------------------------------------------------
# 1. Jailed Witness verification
# ---------------------------------------------------------------------------


class CreateSpy:
    """Wrap ``FirecrackerSnapshotPool.create`` to record calls and tweak the session."""

    def __init__(
        self,
        p: FirecrackerSnapshotPool,
        monkeypatch: pytest.MonkeyPatch,
        guest_reply: CommandResult | None = None,
        *,
        jailed: bool = True,
        clean: bool = True,
        timeout: bool = False,
        artifact_digest: str | None = None,
        setup_fail_vm: int | None = None,
        setup_timeout: bool = False,
        setup_sleep_s: float = 0.0,
        verify_reply: CommandResult | None = None,
        create_error: BaseException | None = None,
        exec_error: BaseException | None = None,
        verify_exit: Callable[[str], int] | None = None,
        verify_stdout: Callable[[str], str] | None = None,
    ) -> None:
        self.patch = monkeypatch
        self.guest_reply = guest_reply
        self.real = p.create
        self.config_reply: tuple[int, str] | None = None
        self.jailed = jailed
        self.clean = clean
        self.timeout = timeout
        self.artifact_digest = artifact_digest
        # Fault injection: per-VM setup failure / timeout, VM create and exec failures,
        # and a verifier exit code chosen from the guest command text.
        self.setup_fail_vm = setup_fail_vm
        self.setup_timeout = setup_timeout
        self.setup_sleep_s = setup_sleep_s
        self.verify_reply = verify_reply
        self.create_error = create_error
        self.exec_error = exec_error
        self.verify_exit = verify_exit
        self.verify_stdout = verify_stdout
        self.calls: list[dict[str, Any]] = []
        self.patch_modes: list[int] = []
        self.patch_texts: list[str] = []
        self.patch_applies: list[bool] = []
        self.vms: list[FirecrackerInteractiveSession] = []
        self.exec_cmds: list[tuple[str, str, int]] = []

    def __call__(
        self, workspace: Path | None = None, **kwargs: Any
    ) -> FirecrackerInteractiveSession:
        self.calls.append({"workspace": workspace, **kwargs})
        if self.create_error is not None:
            raise self.create_error
        if workspace is not None:
            for path in workspace.glob(".swarmlab-patch-*.diff"):
                self.patch_modes.append(stat.S_IMODE(path.stat().st_mode))
                self.patch_texts.append(path.read_text(encoding="utf-8"))
                check = subprocess.run(
                    ["git", "-C", str(workspace), "apply", "--check", "--index", "--", path.name],
                    capture_output=True,
                    check=False,
                    env={"PATH": os.defpath, "HOME": "/nonexistent", "GIT_CONFIG_NOSYSTEM": "1"},
                )
                self.patch_applies.append(check.returncode == 0)
        vm = self.real(workspace, **kwargs)
        if self.config_reply is not None:
            (vm.run_dir / "config-reply").write_text(json.dumps(self.config_reply))
        if self.artifact_digest is not None:
            vm.artifact_digest = self.artifact_digest
        real_close = vm.close
        real_exec = vm.exec
        index = len(self.vms)

        def close() -> None:
            real_close()
            # The fake launcher never runs the jailer. Report the jailed state only after
            # the real teardown so the unjailed cleanup path stays in charge.
            vm.jailed = self.jailed
            if not self.clean:
                vm.teardown_clean = False

        def exec_(cmd: str, cwd: str = "/work/repo", timeout_s: int = 120) -> Any:
            self.exec_cmds.append((cmd, cwd, timeout_s))
            if self.guest_reply is not None:
                return self.guest_reply
            if "git apply --index" in cmd:
                if self.setup_sleep_s:
                    time.sleep(self.setup_sleep_s)
                if self.setup_timeout:
                    close()
                    raise GuestTimeoutError("guest command timed out")
                if self.setup_fail_vm == index:
                    return CommandResult(
                        exit_code=128, stdout="", stderr="index.lock", elapsed_ms=1.0
                    )
                return real_exec(cmd, cwd, timeout_s)
            if self.verify_reply is not None:
                return self.verify_reply
            if self.exec_error is not None:
                raise self.exec_error
            if self.timeout:
                close()
                raise GuestTimeoutError("guest command timed out")
            res = real_exec(cmd, cwd, timeout_s)
            if self.verify_stdout is not None:
                res = res.model_copy(update={"stdout": self.verify_stdout(cmd)})
            if self.verify_exit is not None:
                res = res.model_copy(update={"exit_code": self.verify_exit(cmd)})
            return res

        self.patch.setattr(vm, "close", close)
        self.patch.setattr(vm, "exec", exec_)
        self.vms.append(vm)
        return vm


@pytest.fixture
def jailed_env(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Callable[..., tuple[ClusterWorkerDaemon, CreateSpy, Path, str]]]:
    daemons: list[ClusterWorkerDaemon] = []
    tmps: list[tempfile.TemporaryDirectory[str]] = []

    def make(
        *, jailed_verify: bool = True, **spy_kwargs: Any
    ) -> tuple[ClusterWorkerDaemon, CreateSpy, Path, str]:
        tmp = tempfile.TemporaryDirectory(prefix="fc-")
        tmps.append(tmp)
        root = Path(tmp.name)
        root.chmod(0o700)
        p = pool(root, monkeypatch)
        mirror = root / "repos" / "mirror"
        bare, sha = init_mirror(mirror)
        spy = CreateSpy(p, monkeypatch, **spy_kwargs)
        monkeypatch.setattr(p, "create", spy)
        d = ClusterWorkerDaemon(
            port=0,
            token=TEST_TOKEN,
            pool=p,
            repo_root=mirror.parent,
            max_sessions=2,
            min_host_free_mem_mib=0,
            min_ramdisk_free_mib=0,
            patch_paths=("a.txt",),
            frozen_paths=("frozen.txt",),
            jailed_verify=jailed_verify,
        )
        d.start()
        daemons.append(d)
        return d, spy, bare, sha

    yield make
    for d in daemons:
        d.close()
    for tmp in tmps:
        tmp.cleanup()


def _verify(
    d: ClusterWorkerDaemon, bare: Path, sha: str, **extra: object
) -> tuple[int, dict[str, object]]:
    body: dict[str, object] = {
        "repo_path": str(bare),
        "base_sha": sha,
        "vcpus": 1,
        "mem_mib": 256,
        "verify_cmd": "python3 check.py",
        **extra,
    }
    return api(d, "POST", "/v1/verify", body)


_ROOT = {"is_root_device": True, "is_read_only": True}
_CONFIG = {"drives": [_ROOT], "network-interfaces": []}


@pytest.mark.parametrize(
    ("status", "payload"),
    [
        (200, json.dumps({**_CONFIG, "drives": [{**_ROOT, "is_read_only": False}]})),
        (200, json.dumps({**_CONFIG, "network-interfaces": [{}]})),
        (200, json.dumps({**_CONFIG, "drives": []})),
        (200, json.dumps({**_CONFIG, "drives": [_ROOT, _ROOT]})),
        (200, json.dumps({**_CONFIG, "drives": [{**_ROOT, "is_read_only": 1}]})),
        (500, json.dumps(_CONFIG)),
        (200, "{"),
        (200, json.dumps(_CONFIG) + " " * 65536),
        (0, ""),  # disconnect without an HTTP response
    ],
    ids=["rw", "nic", "missing", "duplicate", "type", "status", "json", "size", "disconnect"],
)
def test_vm_isolation_rejected(jailed_env: Any, status: int, payload: str) -> None:
    d, spy, bare, sha = jailed_env()
    spy.config_reply = status, payload
    code, body = _verify(d, bare, sha, patch=PATCH)
    assert code == 502, body
    assert not spy.exec_cmds and spy.vms[0].teardown_clean
    assert not spy.vms[0].run_dir.exists()
    _assert_daemon_idle(d)


def test_jailed_patch_refreshes_stale_index(jailed_env: Any, tmp_path: Path) -> None:
    d, spy, bare, sha = jailed_env()
    code, body = _verify(d, bare, sha, patch=PATCH)
    assert code == 200, body
    setup = shlex.split(spy.exec_cmds[0][0])
    repo = tmp_path / "guest"
    subprocess.run(["git", "clone", str(bare), str(repo)], check=True)
    subprocess.run(["git", "checkout", sha], cwd=repo, check=True)
    patch = repo / setup[-1].split()[-1]
    patch.write_text(PATCH)
    tracked = repo / "a.txt"
    replacement = repo / "replacement"
    replacement.write_bytes(tracked.read_bytes())
    os.replace(replacement, tracked)
    raw = subprocess.run(
        ["git", "apply", "--index", "--", patch.name],
        cwd=repo,
        capture_output=True,
        env={**os.environ, "LC_ALL": "C"},
    )
    assert raw.returncode != 0 and b"does not match index" in raw.stderr
    subprocess.run(setup, cwd=repo, check=True)
    assert tracked.read_text() == "after\n" and not patch.exists()
    assert subprocess.check_output(["git", "show", ":a.txt"], cwd=repo) == b"after\n"

    # An unrelated dirty file must stop setup before the applicable patch runs.
    subprocess.run(["git", "reset", "--hard", sha], cwd=repo, check=True)
    patch.write_text(PATCH)
    other = repo / "other.txt"
    other.write_text("clean\n")
    subprocess.run(["git", "add", other.name], cwd=repo, check=True)
    other.write_text("dirty\n")
    assert subprocess.run(["git", "update-index", "--refresh"], cwd=repo).returncode == 1
    assert subprocess.run(setup, cwd=repo).returncode != 0
    assert tracked.read_text() == "before\n" and patch.exists()


def test_jailed_verify_clean_run_is_security_accepted(jailed_env: Any) -> None:
    d, spy, bare, sha = jailed_env()
    code, body = _verify(d, bare, sha, patch=PATCH, work_mib=1024, timeout_s=77)
    assert code == 200, body
    assert body["security_acceptance"] is True
    assert body["base_sha"] == sha
    # Fresh, cold, gateway-free VM sized natively to the requested work disk.
    (call,) = spy.calls
    assert call["use_snapshot"] is False and call["bridge_gateway"] is False
    assert call["work_mib"] == 1024 and call["vcpus"] == 1 and call["mem_mib"] == 256
    assert call["base_sha"] == sha
    # Patch staged world-readable for guest uid 1000 and applies cleanly to the checkout.
    assert spy.patch_modes == [0o644]
    assert spy.patch_texts == [PATCH]
    assert spy.patch_applies == [True]
    # Setup (apply + remove the staged patch) is its own checked guest command; the
    # verifier never shares its exit status and gets only the remaining budget.
    (setup, verify) = spy.exec_cmds
    assert setup[0].startswith("bash -c ") and "git apply --index -- .swarmlab-patch-" in setup[0]
    assert "rm -f -- .swarmlab-patch-" in setup[0] and "test ! -e" in setup[0]
    assert setup[1] == "/work/repo" and setup[2] == 77
    assert "git apply" not in verify[0] and "python3 check.py" in verify[0]
    assert verify[1] == "/work/repo" and 1 <= verify[2] <= 76
    receipt = RunReceipt.model_validate(body["runner_receipt"])
    assert receipt.network_mode == "none" and receipt.rootfs_read_only
    assert receipt.guest_uid == 1000 and receipt.network_interfaces == 0
    assert receipt.firecracker_rc == 0 and not receipt.timed_out and receipt.exit_code == 0
    vm = spy.vms[0]
    assert vm.teardown_clean
    assert body["environment_digest"] == canonical_sha256(
        ["jailed-verify-v1", vm.artifact_digest, 1, 256, 1024]
    )
    parsed = parse_verify_envelope(body)
    assert parsed.security_acceptance is True


def test_jailed_flag_off_never_accepts_and_unjailed_vm_is_not_accepted(jailed_env: Any) -> None:
    # Default (flag off) keeps the legacy work_mib guard and never touches the pool.
    d, spy, bare, sha = jailed_env(jailed_verify=False)
    code, _ = _verify(d, bare, sha, work_mib=1024)
    assert code == 400
    assert spy.calls == []
    # Flag on but the VMM did not run under the jailer: honest False.
    d2, spy2, bare2, sha2 = jailed_env(jailed=False)
    code2, body2 = _verify(d2, bare2, sha2)
    assert code2 == 200
    assert body2["security_acceptance"] is False
    assert len(spy2.calls) == 1


def test_jailed_verify_unclean_teardown_is_not_accepted(jailed_env: Any) -> None:
    d, spy, bare, sha = jailed_env(clean=False)
    code, body = _verify(d, bare, sha)
    assert code == 200
    assert body["security_acceptance"] is False
    assert spy.vms[0].teardown_clean is False


@pytest.mark.parametrize(
    ("rc", "ms", "timeout"),
    [
        (124, 5000, True),
        (137, 5001, True),
        (1, 1, False),
        (124, 1, False),
        (124, 4999, True),
        (137, 4999, True),
        (-9, 5000, True),
        (137, 2000, False),
        (-9, 100, False),
    ],
)
def test_guest_timeout(jailed_env: Any, rc: int, ms: int, timeout: bool) -> None:
    reply = CommandResult(exit_code=rc, elapsed_ms=float(ms), stdout="", stderr="", guest_uid=1000)
    d, _, bare, sha = jailed_env(guest_reply=reply)
    code, body = _verify(d, bare, sha, timeout_s=5)
    assert code == 200, body
    receipt = RunReceipt.model_validate(body["runner_receipt"])
    assert receipt.timed_out is timeout
    assert receipt.exit_code == (124 if timeout else rc)
    assert receipt.firecracker_rc == (124 if timeout else 0)


def test_guest_timeout_host_clock(jailed_env: Any) -> None:
    def delayed_exit(cmd: str) -> int:
        time.sleep(0.95)
        return 124

    d, _, bare, sha = jailed_env(verify_exit=delayed_exit)
    code, body = _verify(d, bare, sha, timeout_s=1)
    assert code == 200, body
    receipt = RunReceipt.model_validate(body["runner_receipt"])
    assert receipt.timed_out is True and receipt.vm_wall_ms >= 900
    _assert_daemon_idle(d)


def test_fast_setup_exit_124(jailed_env: Any) -> None:
    reply = CommandResult(exit_code=124, elapsed_ms=10.0, stdout="", stderr="")
    d, spy, bare, sha = jailed_env(guest_reply=reply)
    code, body = _verify(d, bare, sha, patch=PATCH, timeout_s=5)
    assert code == 500 and body == {"error": "jailed verify setup failed"}
    assert len(spy.exec_cmds) == 1
    _assert_daemon_idle(d)


def test_fast_setup_exhausts_one_second(jailed_env: Any) -> None:
    d, spy, bare, sha = jailed_env()
    code, body = _verify(d, bare, sha, patch=PATCH, timeout_s=1)
    assert code == 504 and "budget" in str(body["error"])
    assert len(spy.exec_cmds) == 1
    _assert_daemon_idle(d)


def test_guest_timeout_after_setup(jailed_env: Any) -> None:
    reply = CommandResult(
        exit_code=124, elapsed_ms=3999.0, stdout="", stderr="timeout", guest_uid=1000
    )
    d, spy, bare, sha = jailed_env(verify_reply=reply)
    code, body = _verify(d, bare, sha, patch=PATCH, timeout_s=5)
    assert code == 200, body
    assert [cmd[2] for cmd in spy.exec_cmds] == [5, 4]
    receipt = RunReceipt.model_validate(body["runner_receipt"])
    assert receipt.timed_out is True and receipt.exit_code == receipt.firecracker_rc == 124
    _assert_daemon_idle(d)


def test_guest_setup_timeout(jailed_env: Any) -> None:
    reply = CommandResult(exit_code=137, elapsed_ms=5000.0, stdout="", stderr="")
    d, spy, bare, sha = jailed_env(guest_reply=reply)
    code, body = _verify(d, bare, sha, patch=PATCH, timeout_s=5)
    assert code == 504 and body == {"error": "jailed verify setup timed out"}
    assert len(spy.exec_cmds) == 1


def test_jailed_verify_timeout_receipt(jailed_env: Any) -> None:
    d, spy, bare, sha = jailed_env(timeout=True)
    code, body = _verify(d, bare, sha, timeout_s=5)
    assert code == 200, body
    receipt = RunReceipt.model_validate(body["runner_receipt"])
    assert receipt.timed_out and receipt.exit_code == 124 and receipt.firecracker_rc == 124
    assert receipt.stdout == "" and receipt.stderr == "verifier timed out"
    assert spy.vms[0].teardown_clean
    assert d.active_verifies == 0


def test_jailed_verify_rejects_hostile_patch_before_boot(jailed_env: Any) -> None:
    d, spy, bare, sha = jailed_env()
    hostile = "--- a/frozen.txt\n+++ b/frozen.txt\n@@ -0,0 +1 @@\n+x\n"
    code, _ = _verify(d, bare, sha, patch=hostile)
    assert code == 400
    # A patch without a pinned checkout is also refused.
    code2, _ = api(d, "POST", "/v1/verify", {"mem_mib": 256, "verify_cmd": "true", "patch": PATCH})
    assert code2 == 400
    assert spy.calls == []
    assert d.active_verifies == 0
    assert d._reserved_mem_mib == 0 and d._reserved_ramdisk_mib == 0


def test_jailed_verify_requires_valid_artifact_digest(jailed_env: Any) -> None:
    d, spy, bare, sha = jailed_env(artifact_digest="not-a-digest")
    code, body = _verify(d, bare, sha)
    assert code == 502
    assert "security_acceptance" not in body
    assert spy.vms[0].teardown_clean


def _assert_daemon_idle(d: ClusterWorkerDaemon) -> None:
    assert d.active_verifies == 0
    assert d._reserved_mem_mib == 0 and d._reserved_ramdisk_mib == 0
    # Every capacity slot is back: max_sessions acquisitions succeed, one more fails.
    for _ in range(d.max_sessions):
        assert d.capacity.acquire(blocking=False)
    assert not d.capacity.acquire(blocking=False)
    for _ in range(d.max_sessions):
        d.capacity.release()


def test_jailed_setup_failure_is_worker_error_not_verifier_fail(jailed_env: Any) -> None:
    d, spy, bare, sha = jailed_env(setup_fail_vm=0)
    code, body = _verify(d, bare, sha, patch=PATCH)
    assert code == 500, body
    assert body == {"error": "jailed verify setup failed"}
    assert "runner_receipt" not in body and "security_acceptance" not in body
    # The verifier command never ran after the failed setup.
    assert len(spy.exec_cmds) == 1 and "git apply" in spy.exec_cmds[0][0]
    assert spy.vms[0].teardown_clean
    _assert_daemon_idle(d)


def test_jailed_setup_timeout_and_budget_exhaustion(jailed_env: Any) -> None:
    d, spy, bare, sha = jailed_env(setup_timeout=True)
    code, body = _verify(d, bare, sha, patch=PATCH, timeout_s=5)
    assert code == 504 and body == {"error": "jailed verify setup timed out"}
    assert len(spy.exec_cmds) == 1
    _assert_daemon_idle(d)
    # Setup that eats the whole budget aborts before the verifier, never with timeout 0.
    d2, spy2, bare2, sha2 = jailed_env(setup_sleep_s=1.05)
    code2, body2 = _verify(d2, bare2, sha2, patch=PATCH, timeout_s=1)
    assert code2 == 504 and "budget" in str(body2["error"])
    assert len(spy2.exec_cmds) == 1
    _assert_daemon_idle(d2)
    # Partial budget use: the verifier gets only what is left.
    d3, spy3, bare3, sha3 = jailed_env(setup_sleep_s=1.05)
    code3, _ = _verify(d3, bare3, sha3, patch=PATCH, timeout_s=10)
    assert code3 == 200
    assert spy3.exec_cmds[1][2] == 8


@pytest.mark.parametrize(
    "fault",
    [
        {"create_error": RuntimeError("boot failed")},
        {"exec_error": GuestTransportError("vsock dropped")},
    ],
    ids=["create", "exec"],
)
def test_jailed_create_and_exec_failures_release_everything(
    jailed_env: Any, fault: dict[str, BaseException]
) -> None:
    d, spy, bare, sha = jailed_env(**fault)
    for _ in range(d.max_sessions + 1):
        code, body = _verify(d, bare, sha, patch=PATCH)
        assert code in (502, 503), body
        assert "runner_receipt" not in body
        _assert_daemon_idle(d)
    # Every booted VM was torn down; nothing is left in the pool run tree.
    assert not list(d.pool.ramdisk.glob("checkout-*"))
    assert not list(d.pool.ramdisk.rglob("workpack-*"))
    assert all(vm.teardown_clean for vm in spy.vms)
    assert all(not vm.jail_dir.exists() for vm in spy.vms)
    if "create_error" in fault:
        assert spy.vms == []
    else:
        assert len(spy.vms) == d.max_sessions + 1
    # Slots are reused: once the fault clears, a fresh verify succeeds on the same daemon.
    spy.create_error = None
    spy.exec_error = None
    code, body = _verify(d, bare, sha, patch=PATCH)
    assert code == 200, body
    _assert_daemon_idle(d)


def test_witness_mutant_setup_failure_is_error_not_pass(jailed_env: Any) -> None:
    """Primary passes, then the hostile-mutant VM fails setup: Witness must say ERROR."""
    from swarmlab.cluster.live_gate import PatchGuardGate
    from swarmlab.contracts import ModelInfo, Verdict
    from swarmlab.harness.live_agent import (
        DiffResult,
        RemoteWorkerClient,
        RepoSource,
        build_live_attempt,
        verify_with_remote_witness,
    )
    from swarmlab.sandbox.anti_vacuity import AntiVacuityConfig

    # Primary verifier exits 0; the hostile mutant would report a real rejection if it ran.
    def mutant_rejects(cmd: str) -> int:
        return 42 if "--swarmlab-hostile-v1" in cmd else 0

    def mutant_record(cmd: str) -> str:
        return "SWARMLAB-HOSTILE-V1 REJECT\n" if mutant_rejects(cmd) else ""

    d, spy, bare, sha = jailed_env(
        setup_fail_vm=1,
        verify_exit=mutant_rejects,
        verify_stdout=mutant_record,
    )
    problem = ProblemSpec(
        problem_id="toy-exit",
        title="toy",
        description="exit code",
        repo_url=str(bare),
        base_sha=sha,
        allowed_paths=("a.txt",),
        verifier=VerifierSpec(
            command=("python3", "check.py"),
            timeout_seconds=30,
            metric_key="ok",
            direction=MetricDirection.MAXIMIZE,
            parse_mode="exit_code",
        ),
    )
    attempt = build_live_attempt(
        problem,
        contributor_id="t",
        model=ModelInfo(family="t", model_name="t"),
        hypothesis="h",
        diff=DiffResult(PATCH, ("a.txt",), sha),
        metadata={},
    )
    gate = PatchGuardGate(AntiVacuityConfig(hostile_commands=(("check", "--swarmlab-hostile-v1"),)))
    receipt, _trace = verify_with_remote_witness(
        problem,
        attempt,
        gate=gate,
        witness=RemoteWorkerClient(f"http://127.0.0.1:{d.port}", token=TEST_TOKEN),
        source=RepoSource(repo_path=str(bare)),
        session_daemon_id="0" * 32,
        session_base_sha=sha,
    )
    # Primary ran to completion on VM 0; the mutant VM 1 aborted in setup.
    assert len(spy.vms) == 2
    assert receipt.verdict is Verdict.ERROR, receipt.failure_reason
    assert receipt.verdict is not Verdict.PASS
    assert receipt.security_acceptance is False
    assert receipt.failure_reason == "witness transport error"
    assert receipt.evidence_level is EvidenceLevel.UNTESTED
    _assert_daemon_idle(d)


_REAL_SMOKE_ENV = "SWARMLAB_JAILED_SMOKE"


def _real_jailed_skip_reason() -> str | None:
    import shutil

    if os.environ.get(_REAL_SMOKE_ENV) != "1":
        return f"set {_REAL_SMOKE_ENV}=1 on a Firecracker host to run the real jailed smoke"
    if not os.access("/dev/kvm", os.R_OK | os.W_OK):
        return "/dev/kvm is not accessible on this host"
    for binary in ("firecracker", "jailer", "mke2fs"):
        if not shutil.which(binary) and not Path(f"/usr/local/bin/{binary}").exists():
            return f"required binary {binary!r} not found"
    for var in ("SWARMLAB_FIRECRACKER_KERNEL", "SWARMLAB_FIRECRACKER_ROOTFS"):
        if not Path(os.environ.get(var, "/nonexistent")).is_file():
            return f"{var} not configured or missing"
    if os.geteuid() == 1000:
        return "daemon uid must differ from guest uid 1000 for this smoke"
    return None


@pytest.mark.skipif(_real_jailed_skip_reason() is not None, reason=_real_jailed_skip_reason() or "")
def test_real_jailed_verify_applies_patch_as_guest_uid() -> None:
    """Real KVM + jailer + golden image: the guest (uid 1000, daemon uid differs) applies
    the staged patch, the temp patch file is gone, and the verifier sees the change."""
    import shutil

    from swarmlab.harness.live_agent import RemoteWorkerClient, RepoSource

    root = Path(tempfile.mkdtemp(prefix="fc-real-", dir=os.environ.get("SWARMLAB_SMOKE_RAMDISK")))
    try:
        root.chmod(0o700)
        mirror = root / "repos" / "mirror"
        bare, sha = init_mirror(mirror)
        pool_real = FirecrackerSnapshotPool(
            ramdisk=root / "ramdisk",
            kernel_path=Path(os.environ["SWARMLAB_FIRECRACKER_KERNEL"]),
            rootfs_path=Path(os.environ["SWARMLAB_FIRECRACKER_ROOTFS"]),
            firecracker_bin=Path(shutil.which("firecracker") or "/usr/local/bin/firecracker"),
            jailer_bin=Path(shutil.which("jailer") or "/usr/local/bin/jailer"),
        )
        d = ClusterWorkerDaemon(
            port=0,
            token=TEST_TOKEN,
            pool=pool_real,
            repo_root=mirror.parent,
            max_sessions=1,
            patch_paths=("a.txt",),
            frozen_paths=("frozen.txt",),
            jailed_verify=True,
        )
        d.start()
        try:
            check = (
                'test "$(id -u)" = 1000 && test "$(cat a.txt)" = after'
                " && ! ls -A | grep -q swarmlab-patch"
                " && git diff --cached --name-only | grep -qx a.txt"
                " && echo smoke-ok"
            )
            client = RemoteWorkerClient(f"http://127.0.0.1:{d.port}", token=TEST_TOKEN)
            receipt = client.verify(
                RepoSource(repo_path=str(bare)), sha, PATCH, check, timeout_s=120
            )
            assert receipt.exit_code == 0, receipt.stderr
            assert "smoke-ok" in receipt.stdout
            assert receipt.security_acceptance is True
            _assert_daemon_idle(d)
            receipt = client.verify(
                RepoSource(repo_path=str(bare)), sha, "", "sleep 10", timeout_s=2
            )
            assert receipt.timed_out is True
            assert receipt.exit_code == receipt.runner.firecracker_rc == 124
            assert receipt.security_acceptance is True
            _assert_daemon_idle(d)
        finally:
            d.close()
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_ticket_conflict(capsys: pytest.CaptureFixture[str]) -> None:
    from unittest.mock import Mock

    from swarmlab.cluster.worker_daemon import main

    with pytest.raises(SystemExit) as exc:
        main(["--require-ticket", "--jailed-verify"])
    assert exc.value.code == 2
    assert "--jailed-verify cannot be combined with --require-ticket" in capsys.readouterr().err
    with pytest.raises(ValueError, match="--require-ticket"):
        ClusterWorkerDaemon(token=TEST_TOKEN, jailed_verify=True, ticket_enforcer=Mock())


def test_jailed_health(jailed_env: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from swarmlab.harness.live_agent import RemoteWorkerClient

    d, _, _, _ = jailed_env()
    client = RemoteWorkerClient(f"http://127.0.0.1:{d.port}", token=TEST_TOKEN)
    assert client.health().jailed_verify
    legacy = d._health()
    del legacy["jailed_verify"]
    monkeypatch.setattr(d, "_health", lambda: legacy)
    assert not client.health().jailed_verify


def test_worker_main_exposes_jailed_verify_flag() -> None:
    # A rebuilt environment must name this checkout, or an editable install of another one wins.
    source = Path(__file__).resolve().parents[1] / "src"
    env = {"PATH": os.defpath, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(source)}
    probe = "import swarmlab.cluster.worker_daemon as module; print(module.__file__)"
    loaded = subprocess.check_output(
        [sys.executable, "-B", "-c", probe], env=env, text=True, timeout=30
    )
    assert Path(loaded.strip()).resolve().is_relative_to(source)
    res = subprocess.run(
        [sys.executable, "-B", "-m", "swarmlab.cluster.worker_daemon", "--help"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert res.returncode == 0
    assert "--jailed-verify" in res.stdout and "--require-ticket" in res.stdout
    assert "--rootfs" in res.stdout


def test_worker_main_rootfs_selection_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import swarmlab.cluster.worker_daemon as wd

    ramdisk = tmp_path / "ramdisk"
    ramdisk.mkdir()
    custom = ramdisk / "flashprove2-rootfs.ext4"
    custom.write_bytes(b"img")
    link = ramdisk / "link.ext4"
    link.symlink_to(custom)
    subdir = ramdisk / "dir.ext4"
    subdir.mkdir()

    for bad_arg, expected in (
        ("relative.ext4", "--rootfs must be an absolute path"),
        (f"{ramdisk}/../flashprove2-rootfs.ext4", "--rootfs must be an absolute path"),
        (str(link), "--rootfs must be an existing regular file"),
        (str(subdir), "--rootfs must be an existing regular file"),
        (str(ramdisk / "missing.ext4"), "--rootfs must be an existing regular file"),
    ):
        with pytest.raises(SystemExit) as exc:
            wd.main(["--ramdisk", str(ramdisk), "--rootfs", bad_arg])
        assert exc.value.code == 2
        assert expected in capsys.readouterr().err

    seen: list[tuple[Path, Path]] = []

    class _FakeDaemon:
        def __init__(self, *_a: Any, pool: Any, backend: Any, **_kw: Any) -> None:
            seen.append((pool.rootfs, backend.rootfs_path))

        def start(self) -> None:
            pass

        def close(self) -> None:
            pass

        def wait_closed(self) -> None:
            pass

    class _StoppedEvent:
        def set(self) -> None:
            pass

        def wait(self) -> None:
            pass

    def _noop(*_a: object) -> None:
        pass

    monkeypatch.setenv("SWARMLAB_WORKER_TOKEN", TEST_TOKEN)
    monkeypatch.setattr(wd, "ClusterWorkerDaemon", _FakeDaemon)
    monkeypatch.setattr(wd.threading, "Event", _StoppedEvent)
    monkeypatch.setattr(wd.signal, "signal", _noop)

    assert wd.main(["--ramdisk", str(ramdisk)]) == 0
    assert wd.main(["--ramdisk", str(ramdisk), "--rootfs", str(custom)]) == 0
    assert seen == [
        (ramdisk / "flashprove-rootfs.ext4", ramdisk / "flashprove-rootfs.ext4"),
        (custom, custom),
    ]


# ---------------------------------------------------------------------------
# 2. OpenAI max_completion_tokens
# ---------------------------------------------------------------------------


def _client(url: str, model: str, **kwargs: Any) -> OpenAICompatibleLLMClient:
    return OpenAICompatibleLLMClient(
        url, model, pricing=ModelPricing(1.0, 2.0), max_tokens=321, **kwargs
    )


@pytest.mark.parametrize(
    ("url", "model", "field"),
    [
        *[
            (url, model, "max_completion_tokens")
            for url in ("https://api.openai.com/v1", "https://team.openai.azure.com/v1")
            for model in (
                "gpt-6",
                "openai/GPT-6.3-astra",
                "gpt-6.2-sol",
                "gpt-40",
                "gpt-4.10",
                "future",
                "o3",
            )
        ],
        *[
            ("https://team.openai.azure.com/v1", model, "max_tokens")
            for model in (
                "gpt-3.5-turbo",
                "gpt-4",
                "openai/GPT-4o-mini",
                "gpt-4.1-mini",
                "chatgpt-4o-latest",
                "davinci-002",
                "curie",
                "babbage",
                "ada",
            )
        ],
        ("https://api.openai.com./v1", "o3", "max_completion_tokens"),
        ("https://team.cognitiveservices.azure.com/v1", "o3", "max_completion_tokens"),
        ("https://team.services.ai.azure.com/v1", "o3", "max_completion_tokens"),
        ("https://team.openai.azure.us/v1", "o3", "max_tokens"),
        ("https://team.openai.azure.com/v1", "gpt-35-turbo", "max_tokens"),
        ("https://team.openai.azure.com.example/v1", "gpt-6", "max_tokens"),
        ("https://api.openai.com/v1", "gpt-5.4", "max_completion_tokens"),
        ("https://API.OpenAI.com/v1/chat/completions", "GPT-5.4-mini", "max_completion_tokens"),
        ("https://api.openai.com/v1", "openai/o3-mini", "max_completion_tokens"),
        ("https://api.openai.com/v1", "o1", "max_completion_tokens"),
        ("https://api.openai.com/v1", "o4-mini", "max_completion_tokens"),
        ("https://api.openai.com/v1", "gpt-4.1", "max_tokens"),
        ("https://api.anthropic.com/v1", "claude-opus-5-5", "max_tokens"),
        ("https://openrouter.ai/api/v1", "openai/gpt-5.4", "max_tokens"),
        ("http://127.0.0.1:18811/openai/v1", "gpt-5.4", "max_tokens"),
    ],
)
def test_max_tokens_field_auto(url: str, model: str, field: str) -> None:
    payload = _client(url, model).build_payload([{"role": "user", "content": "hi"}], None)
    assert payload[field] == 321
    other = "max_tokens" if field == "max_completion_tokens" else "max_completion_tokens"
    assert other not in payload


def test_max_tokens_field_override_and_reservation_unchanged() -> None:
    messages = [{"role": "user", "content": "hi"}]
    forced = _client("https://openrouter.ai/api/v1", "m", max_tokens_field="max_completion_tokens")
    assert forced.build_payload(messages, None)["max_completion_tokens"] == 321
    legacy = _client("https://api.openai.com/v1", "gpt-5.4", max_tokens_field="max_tokens")
    assert legacy.build_payload(messages, None)["max_tokens"] == 321
    # Reservation still bounds the full output ceiling regardless of the field name.
    auto = _client("https://api.openai.com/v1", "gpt-5.4")
    assert auto.estimate_max_cost(messages) >= 321 * 2.0 / 1_000_000
    with pytest.raises(ValueError, match="max_tokens_field"):
        _client("https://api.openai.com/v1", "gpt-5.4", max_tokens_field=cast(Any, "tokens"))


# ---------------------------------------------------------------------------
# 3. Signed-board CLI wiring
# ---------------------------------------------------------------------------


def _fleet_args(tmp_path: Path, *extra: str) -> list[str]:
    spec = tmp_path / "problem.json"
    problem = ProblemSpec(
        problem_id="toy-score",
        title="toy",
        description="maximize",
        repo_url=str(tmp_path / "mirror"),
        base_sha="a" * 40,
        allowed_paths=("value.txt",),
        verifier=VerifierSpec(
            command=("python3", "check.py"),
            timeout_seconds=30,
            metric_key="score",
            direction=MetricDirection.MAXIMIZE,
        ),
    )
    spec.write_text(problem.model_dump_json())
    return [
        "--worker",
        "http://10.0.0.1:1",
        "--problem",
        str(spec),
        "--ledger",
        str(tmp_path / "ledger"),
        "--model",
        "m",
        "--free-model",
        "m",
        "--episodes",
        "1",
        "--max-budget-usd",
        "1",
        *extra,
    ]


@pytest.fixture
def worker_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SWARMLAB_WORKER_TOKEN", "worker-token-0123456789abcdef0123")
    monkeypatch.delenv("SWARMLAB_BOARD_SEED", raising=False)


def test_board_run_id(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    worker_token: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    args = _fleet_args(tmp_path, "--board-db", str(tmp_path / "board.db"), "--run-id", "bad.id")
    with pytest.raises(ValueError, match="--run-id"):
        config_from_args(build_parser().parse_args(args))
    args[-1] = "run1"
    config_from_args(build_parser().parse_args(args))
    assert "ephemeral key" in capsys.readouterr().err
    config_from_args(build_parser().parse_args(args[:-2]))
    assert "ephemeral key" not in capsys.readouterr().err
    monkeypatch.setenv("SWARMLAB_BOARD_SEED", "ab" * 32)
    config_from_args(build_parser().parse_args(args))
    assert "ephemeral key" not in capsys.readouterr().err


def test_fleet_cli_no_board_unchanged(tmp_path: Path, worker_token: None) -> None:
    config = config_from_args(build_parser().parse_args(_fleet_args(tmp_path)))
    assert config.board is None
    assert config.share_frontier_summary is True
    assert config.evidence_floor == DEFAULT_EVIDENCE_FLOOR


@pytest.mark.parametrize(
    "extra",
    [("--board-scope", "isolated"), ("--cohort-id", "arm-a")],
)
def test_fleet_cli_board_flags_require_board_db(
    tmp_path: Path, worker_token: None, extra: tuple[str, str]
) -> None:
    with pytest.raises(ValueError, match="require --board-db"):
        config_from_args(build_parser().parse_args(_fleet_args(tmp_path, *extra)))


def test_fleet_cli_board_defaults_and_scopes(tmp_path: Path, worker_token: None) -> None:
    db = tmp_path / "board.sqlite3"
    config = config_from_args(
        build_parser().parse_args(_fleet_args(tmp_path, "--board-db", str(db)))
    )
    assert config.board is not None
    assert config.board.db_path == db
    assert config.board.cohort_id == "default"
    assert config.board.board_scope == "isolated"
    assert config.share_frontier_summary is False
    # Default run id is board-slug safe so FleetConfig accepts it.
    assert config.run_id == config.run_id.lower()

    iso = config_from_args(
        build_parser().parse_args(
            _fleet_args(
                tmp_path,
                "--board-db",
                str(db),
                "--board-scope",
                "isolated",
                "--cohort-id",
                "arm-iso",
                "--run-id",
                "run1-iso",
            )
        )
    )
    assert iso.board is not None and iso.board.board_scope == "isolated"
    assert iso.board.cohort_id == "arm-iso" and iso.share_frontier_summary is False

    art = config_from_args(
        build_parser().parse_args(
            _fleet_args(tmp_path, "--board-db", str(db), "--board-scope", "shared_artifacts")
        )
    )
    assert art.board is not None and art.board.board_scope == "shared"
    assert art.share_frontier_summary is True

    with pytest.raises(SystemExit):
        build_parser().parse_args(_fleet_args(tmp_path, "--board-scope", "cohort_only"))
    with pytest.raises(ValueError, match="cohort_id"):
        config_from_args(
            build_parser().parse_args(
                _fleet_args(tmp_path, "--board-db", str(db), "--cohort-id", "Bad.Id")
            )
        )


def test_fleet_cli_board_seed_and_evidence_floor(
    tmp_path: Path, worker_token: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = str(tmp_path / "board.sqlite3")
    monkeypatch.setenv("SWARMLAB_BOARD_SEED", "11" * 32)
    a = config_from_args(build_parser().parse_args(_fleet_args(tmp_path, "--board-db", db)))
    b = config_from_args(build_parser().parse_args(_fleet_args(tmp_path, "--board-db", db)))
    assert a.board is not None and b.board is not None
    assert a.board.keypair.public_key_hex == b.board.keypair.public_key_hex
    monkeypatch.setenv("SWARMLAB_BOARD_SEED", "zz")
    with pytest.raises(ValueError, match="64-hex"):
        config_from_args(build_parser().parse_args(_fleet_args(tmp_path, "--board-db", db)))
    monkeypatch.delenv("SWARMLAB_BOARD_SEED")
    floor = config_from_args(
        build_parser().parse_args(
            _fleet_args(
                tmp_path, "--evidence-floor", "verified_oracle", "--witness-pubkey", "ab" * 32
            )
        )
    )
    assert floor.evidence_floor == EvidenceLevel.VERIFIED_ORACLE
    assert floor.board is None
    with pytest.raises(SystemExit):
        build_parser().parse_args(_fleet_args(tmp_path, "--evidence-floor", "untested"))


@pytest.mark.parametrize(
    ("flag", "field"),
    [
        (None, "max_tokens"),
        ("auto", "max_tokens"),
        ("max_completion_tokens", "max_completion_tokens"),
        ("max_tokens", "max_tokens"),
    ],
)
def test_fleet_cli_max_tokens_field_reaches_request_payload(
    tmp_path: Path, worker_token: None, flag: str | None, field: str
) -> None:
    # A compatible proxy (not api.openai.com) needs an explicit override for gpt-5.
    extra = ["--llm-url", "http://127.0.0.1:18811/openai/v1", "--max-tokens", "777"]
    if flag is not None:
        extra += ["--max-tokens-field", flag]
    args = build_parser().parse_args(_fleet_args(tmp_path, *extra))
    config = config_from_args(args)
    client = config.llm_factory(0)
    assert isinstance(client, OpenAICompatibleLLMClient)
    payload = client.build_payload([{"role": "user", "content": "hi"}], None)
    assert payload[field] == 777
    other = "max_tokens" if field == "max_completion_tokens" else "max_completion_tokens"
    assert other not in payload


def test_fleet_cli_max_tokens_field_auto_on_openai_and_rejects_unknown(
    tmp_path: Path, worker_token: None
) -> None:
    args = _fleet_args(tmp_path, "--llm-url", "https://api.openai.com/v1")
    args[args.index("--model") + 1] = "gpt-5.4"
    args[args.index("--free-model") + 1] = "gpt-5.4"
    client = config_from_args(build_parser().parse_args(args)).llm_factory(0)
    assert isinstance(client, OpenAICompatibleLLMClient)
    assert "max_completion_tokens" in client.build_payload([{"role": "user", "content": "x"}], None)
    with pytest.raises(SystemExit):
        build_parser().parse_args(_fleet_args(tmp_path, "--max-tokens-field", "tokens"))
    help_text = build_parser().format_help()
    assert "--max-tokens-field" in help_text


def test_board_key_binding_is_per_run_id_not_per_db(
    tmp_path: Path, worker_token: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from swarmlab.cluster.board import BoardValidationError

    db = str(tmp_path / "board.sqlite3")

    def runner_for(*extra: str) -> FleetRunner:
        config = config_from_args(
            build_parser().parse_args(_fleet_args(tmp_path, "--board-db", db, *extra))
        )
        return FleetRunner(config)

    monkeypatch.setenv("SWARMLAB_BOARD_SEED", "22" * 32)
    first = runner_for("--run-id", "run1-a")
    first._board_start()
    first._board_stop()
    # Same run id + same seed resumes the board.
    resumed = runner_for("--run-id", "run1-a")
    resumed._board_start()
    resumed._board_stop()
    # Same run id + ephemeral key (seed unset) is refused, fail closed.
    monkeypatch.delenv("SWARMLAB_BOARD_SEED")
    with pytest.raises(BoardValidationError, match="pubkey"):
        runner_for("--run-id", "run1-a")._board_start()
    # Same run id + a different seed is refused too.
    monkeypatch.setenv("SWARMLAB_BOARD_SEED", "33" * 32)
    with pytest.raises(BoardValidationError, match="pubkey"):
        runner_for("--run-id", "run1-a")._board_start()
    # A different run id in the SAME database opens a fresh run (key is per run id).
    monkeypatch.delenv("SWARMLAB_BOARD_SEED")
    other = runner_for("--run-id", "run1-b")
    other._board_start()
    other._board_stop()
    # Default (no --run-id) is a fresh timestamp run, not a refusal, even with no seed.
    fresh = runner_for()
    assert fresh._config.run_id.startswith("fleet-")
    fresh._board_start()
    fresh._board_stop()
    help_text = build_parser().format_help()
    assert "per --run-id" in " ".join(help_text.split())


def test_status_distinguishes_sharing_arms_without_key_material(
    tmp_path: Path, worker_token: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed = "44" * 32
    monkeypatch.setenv("SWARMLAB_BOARD_SEED", seed)
    db = str(tmp_path / "board.sqlite3")
    statuses: dict[str, dict[str, object]] = {}
    for arm in ("isolated", "shared_notes", "shared_artifacts"):
        config = config_from_args(
            build_parser().parse_args(
                _fleet_args(
                    tmp_path,
                    "--board-db",
                    db,
                    "--board-scope",
                    arm,
                    "--evidence-floor",
                    "replicated",
                )
            )
        )
        status = FleetRunner(config).status()
        text = json.dumps(status, sort_keys=True)
        assert seed not in text and "seed" not in text.lower()
        assert config.board is not None
        assert config.board.keypair.public_key_hex in text
        statuses[arm] = cast(dict[str, object], status["board"])
        assert status["evidence_floor"] == "replicated"
    notes, artifacts = statuses["shared_notes"], statuses["shared_artifacts"]
    assert notes["board_scope"] == artifacts["board_scope"] == "shared"
    assert notes["board_arm"] == "shared_notes" and notes["share_frontier_summary"] is False
    assert artifacts["board_arm"] == "shared_artifacts"
    assert artifacts["share_frontier_summary"] is True
    assert notes != artifacts
    assert statuses["isolated"]["board_arm"] == "isolated"
    assert statuses["isolated"]["board_scope"] == "isolated"
    assert all(s["evidence_floor"] == "replicated" for s in statuses.values())
    # Default floor is recorded for board runs too.
    default = config_from_args(build_parser().parse_args(_fleet_args(tmp_path, "--board-db", db)))
    assert FleetRunner(default).status()["evidence_floor"] == DEFAULT_EVIDENCE_FLOOR.name.lower()
    # A plain direct run with the default floor keeps the v1 key set (no floor key).
    plain = config_from_args(build_parser().parse_args(_fleet_args(tmp_path)))
    assert "evidence_floor" not in FleetRunner(plain).status()


def test_notes_only_arm_withholds_frontier_summary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, worker_token: None
) -> None:
    db = str(tmp_path / "board.sqlite3")
    config = config_from_args(build_parser().parse_args(_fleet_args(tmp_path, "--board-db", db)))
    runner = FleetRunner(config)
    problem = config.tasks[0].problem
    hint = FrontierHint(5.0, "att-1", "earlier agent diff text")

    def fake_hint(_pid: str) -> FrontierHint:
        return hint

    monkeypatch.setattr(runner, "frontier_hint", fake_hint)
    withheld = runner._episode_frontier_hint(problem)
    assert withheld == FrontierHint(5.0, "att-1", "", "")
    plain = config_from_args(build_parser().parse_args(_fleet_args(tmp_path)))
    runner2 = FleetRunner(plain)
    monkeypatch.setattr(runner2, "frontier_hint", fake_hint)
    assert runner2._episode_frontier_hint(problem) is hint
    assert withheld is not None and json.dumps(withheld.summary) == '""'


def _inner(client: Any) -> Any:
    """The client of the pool, below the forwarding layers of the runner."""
    assert isinstance(client, _DispatchedWitness)
    return client.client


@pytest.mark.parametrize("lane", [False, True])
@pytest.mark.parametrize(
    ("floor", "jailed", "allowed"),
    [("verified_oracle", False, False), ("verified_oracle", True, True), ("limited", False, True)],
)
def test_fleet_witness_capability(
    tmp_path: Path,
    worker_token: None,
    monkeypatch: pytest.MonkeyPatch,
    lane: bool,
    floor: str,
    jailed: bool,
    allowed: bool,
) -> None:
    from swarmlab.cluster import fleet_runner
    from swarmlab.harness.live_agent import LiveRunOutcome, RemoteWorkerClient, WorkerHealth

    args = _fleet_args(
        tmp_path,
        "--worker",
        "http://10.0.0.2:1",
        "--evidence-floor",
        floor,
        "--concurrency",
        "1",
        "--witness-pubkey",
        "ab" * 32,
    )
    if lane:
        args.extend(["--witness-host", "witness"])
    runner = FleetRunner(config_from_args(build_parser().parse_args(args)))
    work, witness = runner.pool.nodes
    for node, name, enabled in [(work, "research", lane), (witness, "witness", jailed)]:
        health = WorkerHealth(True, name, name, 4, 512, 512, 0, 4, (), jailed_verify=enabled)
        monkeypatch.setattr(node.client, "health", lambda h=health: h)
    dispatched: list[RemoteWorkerClient] = []

    class Agent:
        def __init__(self, **kwargs: Any) -> None:
            self.witness = kwargs["witness"]

        def run(self, hint: object) -> LiveRunOutcome:
            dispatched.append(self.witness())
            return LiveRunOutcome("no_patch", 1, 0.0, 0, 0)

    monkeypatch.setattr(fleet_runner, "LiveMicroVMAgent", Agent)
    summary = runner.run()
    if allowed:
        assert [_inner(c) for c in dispatched] == [witness.client]
        assert summary.episodes_finished == 1
    else:
        assert not dispatched and summary.episodes_started == summary.episodes_finished == 0
        assert "verified_oracle" in summary.stop_reason and "--jailed-verify" in summary.stop_reason
    assert not any(n.inflight for n in runner.pool.nodes)


def test_strict_lane_contention(
    tmp_path: Path, worker_token: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace
    from threading import Barrier, Event

    from swarmlab.cluster import fleet_runner
    from swarmlab.harness.live_agent import LiveRunOutcome, WorkerHealth

    args = _fleet_args(
        tmp_path,
        "--worker",
        "http://10.0.0.2:1",
        "--witness-host",
        "witness",
        "--evidence-floor",
        "verified_oracle",
        "--witness-pubkey",
        "ab" * 32,
        "--concurrency",
        "2",
        "--episodes",
        "2",
    )
    config = config_from_args(build_parser().parse_args(args))
    runner = FleetRunner(replace(config, acquire_timeout_s=0.15))
    work, witness = runner.pool.nodes
    research = WorkerHealth(True, "research", "research", 4, 512, 512, 0, 4, ())
    jailed = WorkerHealth(True, "witness", "witness", 4, 512, 512, 0, 4, (), jailed_verify=True)
    monkeypatch.setattr(work.client, "health", lambda: research)
    monkeypatch.setattr(witness.client, "health", lambda: jailed)
    ready = Barrier(2, timeout=5)
    held = Event()
    queued = Event()
    completed: list[int] = []

    class Agent:
        def __init__(self, **kwargs: Any) -> None:
            self.witness = kwargs["witness"]

        def run(self, hint: object) -> LiveRunOutcome:
            slot = ready.wait()
            if slot == 0:
                assert _inner(self.witness()) is witness.client
                held.set()
                assert queued.wait(5)
                time.sleep(0.45)
            else:
                assert held.wait(5)
                queued.set()
                assert _inner(self.witness()) is witness.client
            completed.append(slot)
            return LiveRunOutcome("no_patch", 1, 0.0, 0, 0)

    monkeypatch.setattr(fleet_runner, "LiveMicroVMAgent", Agent)

    def factory(config: object) -> FleetRunner:
        return runner

    def ignore_signal(*args: object) -> None:
        pass

    monkeypatch.setattr(fleet_runner, "FleetRunner", factory)
    monkeypatch.setattr(fleet_runner.signal, "signal", ignore_signal)
    assert fleet_runner.main(args) == 0
    assert completed == [0, 1]
    assert not any(n.inflight for n in runner.pool.nodes)


@pytest.mark.parametrize("mode", ["shared", "lane", "busy", "idle", "offline", "blip"])
def test_witness_restart(
    tmp_path: Path, worker_token: None, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    from dataclasses import replace

    from swarmlab.cluster import fleet_runner
    from swarmlab.harness.live_agent import LiveRunOutcome, WorkerError, WorkerHealth

    args = _fleet_args(
        tmp_path,
        "--worker",
        "http://10.0.0.2:1",
        "--evidence-floor",
        "verified_oracle",
        "--witness-pubkey",
        "ab" * 32,
        "--concurrency",
        "1",
    )
    if mode != "shared":
        args.extend(["--witness-host", "witness"])
    config = config_from_args(build_parser().parse_args(args))
    runner = FleetRunner(replace(config, acquire_timeout_s=0.25))
    work, witness = runner.pool.nodes
    changed = False
    rejected: list[str] = []

    probes = 0

    def health() -> WorkerHealth:
        nonlocal probes
        if changed:
            probes += 1
            if mode == "offline" or (mode == "blip" and probes == 1):
                raise WorkerError("offline")
        return WorkerHealth(
            True,
            "witness",
            "witness",
            4,
            512,
            512,
            int(mode == "busy" or (not changed and mode in {"idle", "offline", "blip"})),
            4,
            (),
            jailed_verify=not changed or mode == "blip",
        )

    research = WorkerHealth(True, "research", "research", 4, 512, 512, 0, 4, ())
    monkeypatch.setattr(work.client, "health", lambda: research)
    monkeypatch.setattr(witness.client, "health", health)

    class Agent:
        def __init__(self, **kwargs: Any) -> None:
            self.witness = kwargs["witness"]

        def run(self, hint: object) -> LiveRunOutcome:
            nonlocal changed
            changed = True
            if mode in {"busy", "idle", "offline", "blip"}:
                assert runner.pool.lane_busy(require_jailed=True)
                # Expire once on entry to wait_for_lane, then retain the failed probe.
                witness.last_checked = 0.0
            if mode == "blip":
                assert _inner(self.witness()) is witness.client
                return LiveRunOutcome("no_patch", 1, 0.0, 0, 0)
            with pytest.raises(WorkerError) as exc:
                self.witness()
            rejected.append(str(exc.value))
            return LiveRunOutcome("no_patch", 1, 0.0, 0, 0)

    monkeypatch.setattr(fleet_runner, "LiveMicroVMAgent", Agent)

    def factory(config: object) -> FleetRunner:
        return runner

    def ignore_signal(*args: object) -> None:
        pass

    monkeypatch.setattr(fleet_runner, "FleetRunner", factory)
    monkeypatch.setattr(fleet_runner.signal, "signal", ignore_signal)
    started = time.monotonic()
    assert fleet_runner.main(args) == (0 if mode == "blip" else 2)
    assert rejected == ([] if mode == "blip" else [fleet_runner._JAIL_ERROR])
    if mode in {"offline", "blip"}:
        assert probes >= 2
        assert time.monotonic() - started < 2.0
    assert not any(n.inflight for n in runner.pool.nodes)


def test_stop_reenters_pool_lock(tmp_path: Path, worker_token: None) -> None:
    from threading import Thread

    runner = FleetRunner(config_from_args(build_parser().parse_args(_fleet_args(tmp_path))))

    def interrupted() -> None:
        with runner.pool._lock:
            runner.stop()

    thread = Thread(target=interrupted, daemon=True)
    thread.start()
    thread.join(1)
    assert not thread.is_alive(), "stop deadlocked reacquiring the pool lock"
    assert runner._stop.is_set() and runner._launch_done.is_set()


def test_stop_wakes_witness_wait(
    tmp_path: Path, worker_token: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from threading import Event, Thread

    from swarmlab.harness.live_agent import WorkerError, WorkerHealth

    args = _fleet_args(tmp_path, "--witness-host", "witness")
    runner = FleetRunner(config_from_args(build_parser().parse_args(args)))
    pool = runner.pool
    work = pool.nodes[0]
    health = WorkerHealth(True, "research", "research", 4, 512, 512, 0, 4, ())
    monkeypatch.setattr(work.client, "health", lambda: health)
    pool.refresh()
    waiting = Event()
    wait = pool._cond.wait

    def observed_wait(timeout: float | None = None) -> bool:
        waiting.set()
        return wait(timeout)

    monkeypatch.setattr(pool._cond, "wait", observed_wait)
    errors: list[str] = []

    def acquire() -> None:
        try:
            pool.wait_for_lane(work, 30, runner._stop.is_set)
        except WorkerError as exc:
            errors.append(str(exc))

    thread = Thread(target=acquire, daemon=True)
    thread.start()
    try:
        assert waiting.wait(5)
        runner.stop()
        thread.join(1)
        assert not thread.is_alive()
        assert errors == ["independent witness lane unavailable"]
        assert work.inflight == 0
    finally:
        runner.stop()


def test_zero_budget_witness_probes_once(monkeypatch: pytest.MonkeyPatch) -> None:
    from threading import Event, Thread

    from swarmlab.cluster.fleet_runner import NodePool
    from swarmlab.harness.live_agent import WorkerError

    pool = NodePool(["http://10.0.0.1:1", "http://10.0.0.2:1"], token="x" * 32, timeout_s=0.1)
    gate = Event()
    entered = [Event(), Event()]
    calls = [0, 0]
    results: list[bool] = []

    def probe(index: int) -> None:
        calls[index] += 1
        entered[index].set()
        gate.wait(10)
        raise WorkerError("offline")

    for index, node in enumerate(pool.nodes):
        monkeypatch.setattr(node.client, "health", lambda i=index: probe(i))
    thread = Thread(target=lambda: results.append(pool.has_jailed_witness(0.0)))
    thread.start()
    try:
        assert all(event.wait(5) for event in entered)
        thread.join(5)
        assert not thread.is_alive()
        assert results == [False]
        assert calls == [1, 1]
    finally:
        gate.set()
        thread.join(1)
        pool.refresh()


def test_default_witness_probe_refreshes_warm_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    from swarmlab.cluster.fleet_runner import NodePool
    from swarmlab.harness.live_agent import WorkerHealth

    pool = NodePool(["http://10.0.0.1:1", "http://10.0.0.2:1"], token="x" * 32)
    work, witness = pool.nodes
    jailed = False
    monkeypatch.setattr(
        work.client, "health", lambda: WorkerHealth(True, "work", "work", 4, 512, 512, 0, 4, ())
    )
    monkeypatch.setattr(
        witness.client,
        "health",
        lambda: WorkerHealth(
            True, "witness", "witness", 4, 512, 512, 0, 4, (), jailed_verify=jailed
        ),
    )
    pool.refresh()
    jailed = True
    assert pool.has_jailed_witness()


@pytest.mark.parametrize("offline", ["research", "witness", "persistent"])
def test_witness_probe_grace(monkeypatch: pytest.MonkeyPatch, offline: str) -> None:
    from swarmlab.cluster.fleet_runner import NodePool
    from swarmlab.harness.live_agent import WorkerError, WorkerHealth

    pool_ = NodePool(
        ["http://10.0.0.1:1", "http://10.0.0.2:1"], token="x" * 32, witness_host="witness"
    )
    calls = {"research": 0, "witness": 0}

    def probe(name: str) -> WorkerHealth:
        calls[name] += 1
        if offline == "persistent" or (name == offline and calls[name] == 1):
            raise WorkerError("offline")
        return WorkerHealth(
            True, name, name, 4, 512, 512, 0, 4, (), jailed_verify=name == "witness"
        )

    for node, name in zip(pool_.nodes, calls, strict=True):
        monkeypatch.setattr(node.client, "health", lambda n=name: probe(n))
    assert pool_.has_jailed_witness(0.3) is (offline != "persistent")
    if offline == "witness":
        assert calls == {"research": 1, "witness": 2}
    else:
        assert min(calls.values()) >= 2


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            b'{"exit_code":124,"stdout":"","stderr":"timeout","elapsed_ms":5000,"guest_uid":1000}\n',
            124,
        ),
        (b'{"exit_code":-9,"stdout":"","stderr":"","elapsed_ms":4999,"guest_uid":1000}\n', 124),
        (b'{"exit_code":-9,"stdout":"","stderr":"","elapsed_ms":10,"guest_uid":1000}\n', -9),
    ],
)
def test_raw_vsock_agent_reply(
    jailed_env: Any, monkeypatch: pytest.MonkeyPatch, raw: bytes, expected: int
) -> None:
    original = FirecrackerInteractiveSession._rpc

    def rpc(vm: FirecrackerInteractiveSession, request: dict[str, object], timeout: float) -> bytes:
        if "python3 check.py" in str(request.get("cmd")):
            return raw
        return original(vm, request, timeout)

    monkeypatch.setattr(FirecrackerInteractiveSession, "_rpc", rpc)
    d, _, bare, sha = jailed_env()
    code, body = _verify(d, bare, sha, timeout_s=5)
    assert code == 200, body
    receipt = RunReceipt.model_validate(body["runner_receipt"])
    assert receipt.exit_code == expected
    assert receipt.timed_out is (expected == 124)
    assert receipt.firecracker_rc == (124 if expected == 124 else 0)
    _assert_daemon_idle(d)


@pytest.mark.parametrize("case", ["broken", "dirty", "verifier"])
def test_legacy_setup_is_not_a_verdict(
    jailed_env: Any, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    from swarmlab.sandbox.firecracker import FirecrackerBackend
    from swarmlab.sandbox.protocol import ExecutionRequest

    d, _, bare, sha = jailed_env(jailed_verify=False)
    d.backend.runner_bin = d.pool.ramdisk / "runner"
    ran: list[bool] = []

    def run(backend: FirecrackerBackend, req: ExecutionRequest) -> tuple[RunReceipt, str]:
        # Execute only this test's fixed shell program against the disposable clone.
        if case == "dirty":
            other = req.workdir / "other.txt"
            other.write_text("clean\n")
            subprocess.run(["git", "add", other.name], cwd=req.workdir, check=True)
            other.write_text("modified\n")
        proc = subprocess.run(
            req.command, cwd=req.workdir, capture_output=True, text=True, timeout=5
        )
        ran.append((req.workdir / "ran").exists())
        return RunReceipt(
            run_id="test",
            node="mock",
            exit_code=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            vm_wall_ms=1,
            total_ms=2,
            timed_out=False,
            network_mode="none",
            rootfs_read_only=True,
            guest_uid=1000,
            network_interfaces=0,
            firecracker_rc=0,
        ), "a" * 64

    monkeypatch.setattr(FirecrackerBackend, "run_verified_receipt", run)
    patch = PATCH.replace("-before", "-stale") if case == "broken" else PATCH
    code, body = _verify(d, bare, sha, patch=patch, verify_cmd="touch ran; cat a.txt; exit 125")
    if case == "verifier":
        assert code == 200 and ran == [True], body
        receipt = RunReceipt.model_validate(body["runner_receipt"])
        assert receipt.exit_code == 125 and receipt.stdout == "after\n"
    else:
        assert code == 500 and body == {"error": "legacy verify setup failed"}, body
        assert ran == [False]
    _assert_daemon_idle(d)


def test_fleet_large_board_stagger(
    tmp_path: Path, worker_token: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = build_parser().parse_args(
        _fleet_args(
            tmp_path,
            "--board-db",
            str(tmp_path / "board.db"),
            "--concurrency",
            "300",
            "--episodes",
            "300",
            "--launch-stagger-s",
            "0.25",
        )
    )
    config = config_from_args(args)
    assert config.board is not None and config.board.max_slots_per_node == config.concurrency == 300
    runner = FleetRunner(config)
    waits: list[float] = []

    def stop(delay: float) -> bool:
        waits.append(delay)
        return True

    monkeypatch.setattr(runner._launch_done, "wait", stop)
    monkeypatch.setattr(runner, "_claim_episode", lambda: pytest.fail("claimed while stopping"))
    runner._worker_loop(299)
    assert waits == [74.75]
    for invalid in (-1.0, float("inf"), float("nan"), 3601.0, 13.0):
        args.launch_stagger_s = invalid
        with pytest.raises(ValueError, match="launch_stagger_s"):
            config_from_args(args)
    args.launch_stagger_s = 0.0
    args.concurrency = 513
    with pytest.raises(ValueError, match="concurrency"):
        config_from_args(args)


def test_finite_stagger_wakes_on_last_claim(
    tmp_path: Path, worker_token: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = build_parser().parse_args(
        _fleet_args(tmp_path, "--episodes", "2", "--concurrency", "20", "--launch-stagger-s", "1")
    )
    runner = FleetRunner(config_from_args(args))

    def no_health(force: bool = False) -> list[threading.Event]:
        return []

    def quick_episode(index: int, slot: str) -> None:
        time.sleep(0.02)

    monkeypatch.setattr(runner.pool, "schedule_health", no_health)
    monkeypatch.setattr(runner, "run_episode", quick_episode)
    start = time.monotonic()
    assert runner.run().episodes_started == 2
    assert time.monotonic() - start < 0.8


def test_relay_cli(tmp_path: Path, worker_token: None) -> None:
    parser = build_parser()
    cfg = config_from_args(
        parser.parse_args(
            _fleet_args(
                tmp_path,
                "--handoff",
                "code",
                "--min-witness-replicates",
                "3",
                "--min-delta",
                "1",
                "--noise-floor-ratio",
                "0.01",
            )
        )
    )
    assert (cfg.handoff, cfg.min_witness_replicates, cfg.min_delta, cfg.noise_floor_ratio) == (
        "code",
        3,
        1,
        0.01,
    )
    for option, value in [
        ("--min-delta", "nan"),
        ("--noise-floor-ratio", "-1"),
        ("--min-witness-replicates", "0"),
    ]:
        with pytest.raises(ValueError, match="relay policy"):
            config_from_args(parser.parse_args(_fleet_args(tmp_path, option, value)))


@pytest.mark.parametrize(
    ("scope", "summary"), [("shared_artifacts", True), ("shared_notes", False)]
)
def test_board_default_handoff(
    tmp_path: Path, worker_token: None, scope: str, summary: bool
) -> None:
    args = _fleet_args(
        tmp_path, "--board-db", str(tmp_path / "board.sqlite3"), "--board-scope", scope
    )
    config = config_from_args(build_parser().parse_args(args))
    assert config.share_frontier_summary is summary
    assert config.handoff == ("code+summary" if summary else "code+notes")
    explicit = config_from_args(build_parser().parse_args([*args, "--handoff", "code"]))
    assert explicit.handoff == "code"
