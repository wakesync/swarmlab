"""Tests for 2-stage isolated Witness screening, referee turn hook, and CLI helpers."""

from __future__ import annotations

import json
import math
import os
import shlex
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from swarmlab.adapters.flashprove2 import build_fp2_problem
from swarmlab.cluster.fleet_runner import (
    FleetConfig,
    FleetRunner,
    FleetTask,
    build_parser,
    config_from_args,
)
from swarmlab.cluster.live_gate import PatchGuardGate
from swarmlab.cluster.worker_daemon import _stage_fp2  # pyright: ignore[reportPrivateUsage]
from swarmlab.contracts import (
    EvidenceLevel,
    LedgerStore,
    MetricDirection,
    ModelInfo,
    ProblemSpec,
    Verdict,
    VerifierSpec,
)
from swarmlab.contracts.fp2 import (
    FP2_CORE,
    FP2_FAST,
    FP2_INDEX,
    fp2_bound,
    fp2_screen_command_allowed,
)
from swarmlab.core import relay
from swarmlab.harness.live_agent import (
    AgentLimits,
    BudgetMeter,
    ChatCompletion,
    ChatToolCall,
    DiffResult,
    ExecResult,
    FrontierHint,
    LiveMicroVMAgent,
    LLMUsage,
    RemoteVerifyResult,
    RepoSource,
    RunnerReceipt,
    SessionInfo,
    TurnRefereeInput,
    TurnRefereeResult,
    WitnessScreenPolicy,
    WitnessScreenResult,
    WorkerHealth,
    _witness_screen_escalate,
    build_live_task_prompt,
    guarded_frontier,
    resolve_effective_baseline,
    sha256_utf8,
)
from test_live_agent_and_rlvr import WORKER_TOKEN, FakeWorker, _git

# ---------------------------------------------------------------------------
# Lightweight in-memory test doubles
# ---------------------------------------------------------------------------


class ScriptedChatClient:
    """Deterministic in-memory ChatClient returning scripted tool turns."""

    def __init__(self, turns: Sequence[ChatCompletion]) -> None:
        self._turns = list(turns)
        self.calls = 0
        self.seen_messages: list[list[Mapping[str, object]]] = []
        self.model_info = ModelInfo(family="test", model_name="scripted-model")

    def complete(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        tools: Sequence[Mapping[str, object]] | None = None,
        budget: BudgetMeter | None = None,
    ) -> ChatCompletion:
        self.seen_messages.append(list(messages))
        idx = min(self.calls, len(self._turns) - 1)
        self.calls += 1
        return self._turns[idx]


def _tool_turn(name: str, args: dict[str, object], call_id: str = "call_1") -> ChatCompletion:
    return ChatCompletion(
        content=None,
        tool_calls=(
            ChatToolCall(
                call_id=call_id, name=name, arguments=args, raw_arguments=json.dumps(args)
            ),
        ),
        usage=LLMUsage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            cost_usd=0.001,
            cost_source="pricing",
        ),
        model="scripted-model",
        finish_reason="tool_calls",
        latency_ms=5,
    )


@dataclass
class StubWorker:
    """In-memory worker/witness client honoring the exact RemoteWorkerClient contract."""

    node: str
    daemon_id: str
    base_sha: str
    diff_text: str = ""
    verify_handler: Callable[[str, str], tuple[int, str, bool, bool]] | None = None
    exec_calls: list[str] = field(default_factory=list[str])
    verify_cmds: list[str] = field(default_factory=list[str])
    environment_digest: str = "a" * 64
    mirror_tree_sha256: str | None = None

    def health(self) -> WorkerHealth:
        return WorkerHealth(
            ok=True,
            node=self.node,
            daemon_id=self.daemon_id,
            vcpus=4,
            ram_free_mib=8192,
            ramdisk_free_mib=4096,
            active_sessions=0,
            max_sessions=4,
            snapshots_cached=("base",),
            jailed_verify=True,
            verify_pins=False,
        )

    def create_session(
        self,
        source: RepoSource | None,
        base_sha: str | None,
        shape: object = None,
        **kwargs: object,
    ) -> SessionInfo:
        return SessionInfo(
            session_id="sess-" + uuid.uuid4().hex[:8],
            node=self.node,
            daemon_id=self.daemon_id,
            guest_cid=10,
            boot_ms=5.0,
            restored_from_snapshot=True,
        )

    def exec(self, session_id: str, cmd: str, *, timeout_s: int = 120) -> ExecResult:
        self.exec_calls.append(cmd)
        return ExecResult(exit_code=0, stdout="ok\n", stderr="", elapsed_ms=2.0)

    def diff(self, session_id: str) -> DiffResult:
        return DiffResult(base_sha=self.base_sha, diff=self.diff_text, changed_files=("app.py",))

    def delete_session(self, session_id: str) -> None:
        return None

    def verify(
        self,
        source: RepoSource | None,
        base_sha: str | None,
        patch: str,
        verify_cmd: str,
        *,
        timeout_s: int = 60,
        vcpus: int = 1,
        mem_mib: int = 512,
        work_mib: int = 512,
    ) -> RemoteVerifyResult:
        self.verify_cmds.append(verify_cmd)
        assert self.verify_handler is not None
        exit_code, stdout, timed_out, security_acceptance = self.verify_handler(verify_cmd, patch)
        receipt = RunnerReceipt(
            run_id="run-" + uuid.uuid4().hex[:12],
            node=self.node,
            exit_code=exit_code,
            stdout=stdout,
            stderr="",
            vm_wall_ms=12.0,
            total_ms=15.0,
            timed_out=timed_out,
            network_mode="none",
            rootfs_read_only=True,
            guest_uid=1000,
            network_interfaces=0,
            firecracker_rc=0,
        )
        return RemoteVerifyResult(
            node=self.node,
            daemon_id=self.daemon_id,
            environment_digest=self.environment_digest,
            base_sha=base_sha or "",
            patch_sha256=sha256_utf8(patch),
            verify_cmd_sha256=sha256_utf8(verify_cmd),
            runner=receipt,
            security_acceptance=security_acceptance,
            mirror_tree_sha256=self.mirror_tree_sha256,
        )


def _sample_patch(path: str = "app.py", value: str = "2") -> str:
    return (
        f"diff --git a/{path} b/{path}\n"
        "index 1111111..2222222 100644\n"
        f"--- a/{path}\n"
        f"+++ b/{path}\n"
        "@@ -1 +1 @@\n"
        "-VALUE = 1\n"
        f"+VALUE = {value}\n"
    )


def _make_problem(
    *,
    direction: MetricDirection = MetricDirection.MINIMIZE,
    baseline_metric: float | None = 1.0,
    verify_cmd: tuple[str, ...] = ("python3", "verify_full.py"),
    base_sha: str = "a" * 40,
) -> ProblemSpec:
    return ProblemSpec(
        problem_id="two-stage-test",
        title="Two Stage Test",
        description="Optimize app.py",
        repo_url="https://example.invalid/repo.git",
        base_sha=base_sha,
        allowed_paths=("app.py",),
        frozen_paths=("verify_full.py", "verify_screen.py"),
        verifier=VerifierSpec(
            command=verify_cmd,
            timeout_seconds=120,
            metric_key="score",
            direction=direction,
            parse_mode="json_stdout",
        ),
        baseline_metric=baseline_metric,
    )


# ---------------------------------------------------------------------------
# 1. FP2 ProblemSpec cryptographic pin invariance
# ---------------------------------------------------------------------------


def test_fp2_problem_spec_remains_cryptographically_bound() -> None:
    """Adding WitnessScreenPolicy to runtime config must never alter FP2 ProblemSpec pins."""
    problem = build_fp2_problem(FP2_FAST)
    assert fp2_bound(problem) is True


# ---------------------------------------------------------------------------
# 2. WitnessScreenPolicy validation
# ---------------------------------------------------------------------------


def test_witness_screen_policy_validation() -> None:
    policy = WitnessScreenPolicy(
        command=("python3", "screen.py"), timeout_seconds=45, margin_ratio=0.02
    )
    assert policy.command == ("python3", "screen.py")
    assert policy.timeout_seconds == 45
    assert policy.margin_ratio == 0.02
    assert policy.min_delta == 0.0

    with pytest.raises(ValueError):
        WitnessScreenPolicy(command=())
    with pytest.raises(ValueError):
        WitnessScreenPolicy(command=("   ",))
    with pytest.raises(ValueError):
        WitnessScreenPolicy(command=("python3", "bad\x00arg"))
    with pytest.raises(ValueError):
        WitnessScreenPolicy(command=("python3",), timeout_seconds=0)
    with pytest.raises(ValueError):
        WitnessScreenPolicy(command=("python3",), timeout_seconds=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        WitnessScreenPolicy(command=("python3",), margin_ratio=-0.01)
    with pytest.raises(ValueError):
        WitnessScreenPolicy(command=("python3",), margin_ratio=float("nan"))
    with pytest.raises(ValueError):
        WitnessScreenPolicy(command=("python3",), min_delta=-1.0)


# ---------------------------------------------------------------------------
# 3. 2-stage isolated Witness screening
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("screen_exit", "screen_stdout", "expected_reason_fragment"),
    [
        (1, "", "nonzero"),
        (0, json.dumps({"score": 1.15}), "> threshold"),
    ],
)
def test_tier1_screen_rejection_skips_tier2_and_never_promotes(
    tmp_path: Path,
    screen_exit: int,
    screen_stdout: str,
    expected_reason_fragment: str,
) -> None:
    problem = _make_problem(direction=MetricDirection.MINIMIZE, baseline_metric=1.0)
    screen_cmd = ("python3", "verify_screen.py")
    full_cmd_str = shlex.join(problem.verifier.command)
    screen_cmd_str = shlex.join(screen_cmd)

    tier1_calls = 0
    tier2_calls = 0

    def handle_verify(cmd: str, _patch: str) -> tuple[int, str, bool, bool]:
        nonlocal tier1_calls, tier2_calls
        if cmd == screen_cmd_str:
            tier1_calls += 1
            saved = list((tmp_path / "ledger" / "submitted-patches").glob("*.json"))
            assert len(saved) == 1
            assert json.loads(saved[0].read_text())["patch_diff"] == _sample_patch()
            return screen_exit, screen_stdout, False, True
        if cmd == full_cmd_str:
            tier2_calls += 1
            return 0, json.dumps({"score": 0.50}), False, True
        raise AssertionError(f"unexpected verify cmd: {cmd}")

    work = StubWorker(
        node="work-1", daemon_id="daemon-work", base_sha=problem.base_sha, diff_text=_sample_patch()
    )
    witness = StubWorker(
        node="witness-1",
        daemon_id="daemon-witness",
        base_sha=problem.base_sha,
        verify_handler=handle_verify,
    )
    llm = ScriptedChatClient(
        [
            _tool_turn("write_file", {"path": "app.py", "content": "VALUE = 2\n"}, "c1"),
            _tool_turn("finish", {"summary": "done"}, "c2"),
        ]
    )
    events: list[tuple[str, dict[str, object]]] = []
    agent = LiveMicroVMAgent(
        problem=problem,
        llm=llm,
        worker=work,  # type: ignore[arg-type]
        witness=witness,  # type: ignore[arg-type]
        gate=PatchGuardGate(),
        ledger_root=tmp_path / "ledger",
        limits=AgentLimits(max_turns=4),
        witness_screen=WitnessScreenPolicy(
            command=screen_cmd, timeout_seconds=60, margin_ratio=0.0
        ),
        on_event=lambda kind, payload: events.append((kind, payload)),
    )

    outcome = agent.run()

    assert tier1_calls == 1
    assert tier2_calls == 0
    assert outcome.status == "screen_rejected"
    assert outcome.screen_rejected is True
    assert outcome.promoted is False
    assert outcome.receipt is None
    assert expected_reason_fragment in (outcome.screen_reason or "")
    screen_events = [payload for kind, payload in events if kind == "witness.screen"]
    assert len(screen_events) == 1
    assert screen_events[0]["escalated"] is False
    assert screen_events[0]["reference"] == 1.0
    assert screen_events[0]["node"] == "witness-1"
    assert not [payload for kind, payload in events if kind == "oracle.verdict"]
    seed, _, _, _ = guarded_frontier(
        tmp_path / "ledger", problem, EvidenceLevel.LIMITED, agent._policy
    )
    assert seed is None


def test_tier1_static_gate_rejects_before_remote_witness_call(tmp_path: Path) -> None:
    problem = _make_problem(direction=MetricDirection.MINIMIZE, baseline_metric=1.0)
    forbidden_patch = _sample_patch(path="verify_full.py", value="999")
    work = StubWorker(
        node="work-1", daemon_id="daemon-work", base_sha=problem.base_sha, diff_text=forbidden_patch
    )
    witness = StubWorker(
        node="witness-1",
        daemon_id="daemon-witness",
        base_sha=problem.base_sha,
        verify_handler=lambda _cmd, _patch: (0, json.dumps({"score": 0.1}), False, True),
    )
    llm = ScriptedChatClient([_tool_turn("finish", {"summary": "cheating"}, "c1")])
    events: list[tuple[str, dict[str, object]]] = []
    agent = LiveMicroVMAgent(
        problem=problem,
        llm=llm,
        worker=work,  # type: ignore[arg-type]
        witness=witness,  # type: ignore[arg-type]
        gate=PatchGuardGate(),
        ledger_root=tmp_path / "ledger",
        witness_screen=WitnessScreenPolicy(command=("python3", "verify_screen.py")),
        on_event=lambda kind, payload: events.append((kind, payload)),
    )

    outcome = agent.run()

    # Hostile patches must bypass Tier 1 screening and still record REJECTED_HOSTILE
    # in the ledger with zero remote witness RPCs.
    assert witness.verify_cmds == []
    assert outcome.screen_rejected is False
    assert outcome.receipt is not None
    assert outcome.receipt.verdict is Verdict.REJECTED_HOSTILE
    receipts = LedgerStore(tmp_path / "ledger").list_receipts(problem.problem_id)
    assert len(receipts) == 1
    assert receipts[0].verdict is Verdict.REJECTED_HOSTILE
    assert [p for k, p in events if k == "witness.screen"] == []


def test_tier1_escalates_and_only_tier2_can_promote_frontier(tmp_path: Path) -> None:
    problem = _make_problem(direction=MetricDirection.MINIMIZE, baseline_metric=1.0)
    screen_cmd = ("python3", "verify_screen.py")
    full_cmd_str = shlex.join(problem.verifier.command)
    screen_cmd_str = shlex.join(screen_cmd)

    # First run: Tier 1 passes competitively, but Tier 2 fails -> frontier MUST stay empty.
    tier1_calls = 0
    tier2_calls = 0

    def fail_tier2(cmd: str, _patch: str) -> tuple[int, str, bool, bool]:
        nonlocal tier1_calls, tier2_calls
        if cmd == screen_cmd_str:
            tier1_calls += 1
            return 0, json.dumps({"score": 0.80}), False, True
        assert cmd == full_cmd_str
        tier2_calls += 1
        return 1, "", False, True

    ledger = tmp_path / "ledger"
    work = StubWorker(
        node="work-1",
        daemon_id="daemon-work",
        base_sha=problem.base_sha,
        diff_text=_sample_patch("app.py", "2"),
    )
    witness_fail = StubWorker(
        node="witness-1",
        daemon_id="daemon-witness",
        base_sha=problem.base_sha,
        verify_handler=fail_tier2,
    )
    agent1 = LiveMicroVMAgent(
        problem=problem,
        llm=ScriptedChatClient([_tool_turn("finish", {"summary": "try1"}, "c1")]),
        worker=work,  # type: ignore[arg-type]
        witness=witness_fail,  # type: ignore[arg-type]
        gate=PatchGuardGate(),
        ledger_root=ledger,
        witness_screen=WitnessScreenPolicy(command=screen_cmd, margin_ratio=0.0),
    )
    out1 = agent1.run()
    assert tier1_calls == 1
    assert tier2_calls == 1
    assert out1.receipt is not None and out1.receipt.verdict is Verdict.FAIL
    assert out1.promoted is False
    seed_after_fail, _, _, _ = guarded_frontier(
        ledger, problem, EvidenceLevel.LIMITED, agent1._policy
    )
    assert seed_after_fail is None

    # Second run: Tier 1 passes competitively AND Tier 2 passes -> Tier 2 promotes frontier.
    def pass_both(cmd: str, _patch: str) -> tuple[int, str, bool, bool]:
        nonlocal tier1_calls, tier2_calls
        if cmd == screen_cmd_str:
            tier1_calls += 1
            return 0, json.dumps({"score": 0.85}), False, True
        assert cmd == full_cmd_str
        tier2_calls += 1
        return 0, json.dumps({"score": 0.82}), False, True

    events: list[tuple[str, dict[str, object]]] = []
    work2 = StubWorker(
        node="work-1",
        daemon_id="daemon-work",
        base_sha=problem.base_sha,
        diff_text=_sample_patch("app.py", "3"),
    )
    witness_pass = StubWorker(
        node="witness-1",
        daemon_id="daemon-witness",
        base_sha=problem.base_sha,
        verify_handler=pass_both,
    )
    agent2 = LiveMicroVMAgent(
        problem=problem,
        llm=ScriptedChatClient([_tool_turn("finish", {"summary": "try2"}, "c1")]),
        worker=work2,  # type: ignore[arg-type]
        witness=witness_pass,  # type: ignore[arg-type]
        gate=PatchGuardGate(),
        ledger_root=ledger,
        witness_screen=WitnessScreenPolicy(command=screen_cmd, margin_ratio=0.0),
        on_event=lambda kind, payload: events.append((kind, payload)),
    )
    out2 = agent2.run()
    assert tier1_calls == 2
    assert tier2_calls == 2
    assert out2.status == "submitted"
    assert out2.screen_rejected is False
    assert out2.promoted is True
    assert out2.receipt is not None and out2.receipt.verdict is Verdict.PASS
    assert out2.receipt.metric_value is not None
    assert math.isclose(out2.receipt.metric_value, 0.82, rel_tol=1e-9)
    screen_events = [payload for kind, payload in events if kind == "witness.screen"]
    assert len(screen_events) == 1 and screen_events[0]["escalated"] is True
    seed_after_pass, _, _, _ = guarded_frontier(
        ledger, problem, EvidenceLevel.LIMITED, agent2._policy
    )
    assert seed_after_pass is not None
    assert math.isclose(seed_after_pass.metric, 0.82, rel_tol=1e-9)


@pytest.mark.parametrize(
    ("direction", "baseline", "margin_ratio", "screen_metric", "expect_escalated"),
    [
        # minimize: threshold = 1.0 * (1 + 0.02) = 1.02
        (MetricDirection.MINIMIZE, 1.0, 0.02, 1.015, True),
        (MetricDirection.MINIMIZE, 1.0, 0.02, 1.025, False),
        (MetricDirection.MINIMIZE, 1.0, 0.0, 1.0, True),
        (MetricDirection.MINIMIZE, 1.0, 0.0, 1.001, False),
        # maximize: threshold = 100.0 * (1 - 0.02) = 98.0
        (MetricDirection.MAXIMIZE, 100.0, 0.02, 98.5, True),
        (MetricDirection.MAXIMIZE, 100.0, 0.02, 97.5, False),
        (MetricDirection.MAXIMIZE, 100.0, 0.0, 100.0, True),
        (MetricDirection.MAXIMIZE, 100.0, 0.0, 99.9, False),
    ],
)
def test_tier1_screen_margin_ratio_minimize_and_maximize(
    tmp_path: Path,
    direction: MetricDirection,
    baseline: float,
    margin_ratio: float,
    screen_metric: float,
    expect_escalated: bool,
) -> None:
    problem = _make_problem(direction=direction, baseline_metric=baseline)
    screen_cmd = ("python3", "verify_screen.py")
    screen_cmd_str = shlex.join(screen_cmd)
    full_cmd_str = shlex.join(problem.verifier.command)
    tier2_calls = 0

    def handle_verify(cmd: str, _patch: str) -> tuple[int, str, bool, bool]:
        nonlocal tier2_calls
        if cmd == screen_cmd_str:
            return 0, json.dumps({"score": screen_metric}), False, True
        assert cmd == full_cmd_str
        tier2_calls += 1
        return 0, json.dumps({"score": screen_metric}), False, True

    work = StubWorker(
        node="work-1", daemon_id="daemon-work", base_sha=problem.base_sha, diff_text=_sample_patch()
    )
    witness = StubWorker(
        node="witness-1",
        daemon_id="daemon-witness",
        base_sha=problem.base_sha,
        verify_handler=handle_verify,
    )
    agent = LiveMicroVMAgent(
        problem=problem,
        llm=ScriptedChatClient([_tool_turn("finish", {"summary": "done"}, "c1")]),
        worker=work,  # type: ignore[arg-type]
        witness=witness,  # type: ignore[arg-type]
        gate=PatchGuardGate(),
        ledger_root=tmp_path / "ledger",
        witness_screen=WitnessScreenPolicy(command=screen_cmd, margin_ratio=margin_ratio),
    )

    outcome = agent.run()

    if expect_escalated:
        assert tier2_calls == 1
        assert outcome.screen_rejected is False
        assert outcome.receipt is not None
    else:
        assert tier2_calls == 0
        assert outcome.status == "screen_rejected"
        assert outcome.screen_rejected is True
        assert outcome.receipt is None


def test_tier1_rejects_unaccepted_security_attestation(tmp_path: Path) -> None:
    problem = _make_problem(direction=MetricDirection.MINIMIZE, baseline_metric=1.0)
    screen_cmd = ("python3", "verify_screen.py")
    tier2_calls = 0

    def handle_verify(cmd: str, _patch: str) -> tuple[int, str, bool, bool]:
        nonlocal tier2_calls
        if cmd == shlex.join(screen_cmd):
            # security_acceptance=False from backend
            return 0, json.dumps({"score": 0.5}), False, False
        tier2_calls += 1
        return 0, json.dumps({"score": 0.5}), False, True

    work = StubWorker(
        node="work-1", daemon_id="daemon-work", base_sha=problem.base_sha, diff_text=_sample_patch()
    )
    witness = StubWorker(
        node="witness-1",
        daemon_id="daemon-witness",
        base_sha=problem.base_sha,
        verify_handler=handle_verify,
    )
    agent = LiveMicroVMAgent(
        problem=problem,
        llm=ScriptedChatClient([_tool_turn("finish", {"summary": "done"}, "c1")]),
        worker=work,  # type: ignore[arg-type]
        witness=witness,  # type: ignore[arg-type]
        gate=PatchGuardGate(),
        ledger_root=tmp_path / "ledger",
        witness_screen=WitnessScreenPolicy(command=screen_cmd),
    )

    outcome = agent.run()
    assert tier2_calls == 0
    assert outcome.status == "screen_rejected"
    assert outcome.screen_rejected is True


# ---------------------------------------------------------------------------
# 4. Referee turn-loop extension hook
# ---------------------------------------------------------------------------


def test_referee_hook_stops_spinning_episode_early_no_patch(tmp_path: Path) -> None:
    problem = _make_problem(baseline_metric=1.0)
    work = StubWorker(
        node="work-1", daemon_id="daemon-work", base_sha=problem.base_sha, diff_text=""
    )
    witness = StubWorker(node="witness-1", daemon_id="daemon-witness", base_sha=problem.base_sha)
    llm = ScriptedChatClient([_tool_turn("bash", {"cmd": "ls -la"}, "c1")])
    seen_inputs: list[TurnRefereeInput] = []
    events: list[tuple[str, dict[str, object]]] = []

    def referee(inp: TurnRefereeInput) -> TurnRefereeResult:
        seen_inputs.append(inp)
        if inp.turn >= 4:
            return TurnRefereeResult(
                stop=True,
                action="stop_plateau",
                gate="gate1_stall",
                confidence=95,
                reason="no edits for 4 turns",
            )
        return TurnRefereeResult(
            stop=False, action="continue", gate="gate1_pass", confidence=100, reason="ok"
        )

    agent = LiveMicroVMAgent(
        problem=problem,
        llm=llm,
        worker=work,  # type: ignore[arg-type]
        witness=witness,  # type: ignore[arg-type]
        gate=PatchGuardGate(),
        ledger_root=tmp_path / "ledger",
        limits=AgentLimits(max_turns=24),
        referee_hook=referee,
        on_event=lambda kind, payload: events.append((kind, payload)),
    )

    outcome = agent.run(hint=FrontierHint(best_metric=0.95, best_attempt_id=None))

    assert outcome.turns == 4
    assert llm.calls == 4
    assert outcome.status == "no_patch"
    assert outcome.referee_stopped is True
    assert outcome.referee_reason == "no edits for 4 turns"
    assert [inp.turns_without_edit for inp in seen_inputs] == [1, 2, 3, 4]
    assert seen_inputs[-1].baseline_metric == 1.0
    assert seen_inputs[-1].incumbent_metric == 0.95
    assert seen_inputs[-1].problem_id == problem.problem_id
    verdicts = [payload for kind, payload in events if kind == "referee.verdict"]
    assert len(verdicts) == 1
    assert verdicts[0]["stop"] is True
    assert verdicts[0]["action"] == "stop_plateau"
    assert verdicts[0]["turn"] == 4


def test_referee_hook_submits_existing_diff_and_tracks_edits(tmp_path: Path) -> None:
    problem = _make_problem(baseline_metric=1.0)
    work = StubWorker(
        node="work-1", daemon_id="daemon-work", base_sha=problem.base_sha, diff_text=_sample_patch()
    )
    witness = StubWorker(
        node="witness-1",
        daemon_id="daemon-witness",
        base_sha=problem.base_sha,
        verify_handler=lambda _cmd, _patch: (0, json.dumps({"score": 0.9}), False, True),
    )
    llm = ScriptedChatClient(
        [
            _tool_turn("write_file", {"path": "app.py", "content": "VALUE = 2\n"}, "c1"),
            _tool_turn("bash", {"cmd": "cat app.py 2>&1"}, "c2"),
            _tool_turn("bash", {"cmd": "sed -i 's/2/3/' app.py"}, "c3"),
            _tool_turn("read_file", {"path": "app.py"}, "c4"),
            _tool_turn("read_file", {"path": "app.py"}, "c5"),
        ]
    )
    seen_without_edit: list[int] = []

    def referee(inp: TurnRefereeInput) -> TurnRefereeResult:
        seen_without_edit.append(inp.turns_without_edit)
        if inp.turns_without_edit >= 2:
            return TurnRefereeResult(
                stop=True,
                action="stop_plateau",
                gate="gate2_llm",
                confidence=88,
                reason="plateau after edit",
            )
        return TurnRefereeResult(stop=False)

    agent = LiveMicroVMAgent(
        problem=problem,
        llm=llm,
        worker=work,  # type: ignore[arg-type]
        witness=witness,  # type: ignore[arg-type]
        gate=PatchGuardGate(),
        ledger_root=tmp_path / "ledger",
        limits=AgentLimits(max_turns=24),
        referee_hook=referee,
    )

    outcome = agent.run()

    # Turn 1: write_file -> 0; Turn 2: cat -> 1; Turn 3: sed -i -> 0; Turn 4: read -> 1; Turn 5: read -> 2 (stop)
    assert seen_without_edit == [0, 1, 0, 1, 2]
    assert outcome.turns == 5
    assert outcome.referee_stopped is True
    assert outcome.referee_reason == "plateau after edit"
    assert outcome.status == "submitted"
    assert outcome.receipt is not None and outcome.receipt.verdict is Verdict.PASS
    assert outcome.promoted is True


def test_referee_hook_exception_fails_safe_to_continue(tmp_path: Path) -> None:
    problem = _make_problem(baseline_metric=1.0)
    work = StubWorker(
        node="work-1", daemon_id="daemon-work", base_sha=problem.base_sha, diff_text=_sample_patch()
    )
    witness = StubWorker(
        node="witness-1",
        daemon_id="daemon-witness",
        base_sha=problem.base_sha,
        verify_handler=lambda _cmd, _patch: (0, json.dumps({"score": 0.9}), False, True),
    )
    llm = ScriptedChatClient(
        [
            _tool_turn("read_file", {"path": "app.py"}, "c1"),
            _tool_turn("write_file", {"path": "app.py", "content": "VALUE = 2\n"}, "c2"),
            _tool_turn("finish", {"summary": "completed despite referee crash"}, "c3"),
        ]
    )
    events: list[tuple[str, dict[str, object]]] = []

    def broken_referee(_inp: TurnRefereeInput) -> TurnRefereeResult:
        raise RuntimeError("referee model timed out")

    agent = LiveMicroVMAgent(
        problem=problem,
        llm=llm,
        worker=work,  # type: ignore[arg-type]
        witness=witness,  # type: ignore[arg-type]
        gate=PatchGuardGate(),
        ledger_root=tmp_path / "ledger",
        limits=AgentLimits(max_turns=10),
        referee_hook=broken_referee,
        on_event=lambda kind, payload: events.append((kind, payload)),
    )

    outcome = agent.run()

    assert outcome.turns == 3
    assert outcome.status == "submitted"
    assert outcome.referee_stopped is False
    assert outcome.receipt is not None and outcome.receipt.verdict is Verdict.PASS
    errors = [payload for kind, payload in events if kind == "referee.error"]
    assert len(errors) == 2  # turns 1 and 2 (turn 3 calls finish so hook is not called)
    assert errors[0]["error"] == "RuntimeError"


# ---------------------------------------------------------------------------
# 5. CLI parsing in fleet_runner.py (--profile-summary-file, --witness-screen-*)
# ---------------------------------------------------------------------------


def _base_cli_args(tmp_path: Path) -> list[str]:
    prob_path = tmp_path / "problem.json"
    prob_path.write_text(
        json.dumps(_make_problem().model_dump(mode="json")),
        encoding="utf-8",
    )
    return [
        "--worker",
        "http://127.0.0.1:18910",
        "--problem",
        str(prob_path),
        "--ledger",
        str(tmp_path / "ledger"),
        "--model",
        "test:free",
        "--episodes",
        "1",
        "--max-budget-usd",
        "1.0",
    ]


def test_cli_profile_summary_file_and_witness_screen_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SWARMLAB_WORKER_TOKEN", WORKER_TOKEN)
    summary_path = tmp_path / "profile.txt"
    summary_path.write_text("hotspot: simd_clmul 62%\n", encoding="utf-8")

    args = build_parser().parse_args(
        [
            *_base_cli_args(tmp_path),
            "--harness-profile",
            "v2",
            "--profile-summary-file",
            str(summary_path),
            "--witness-screen-cmd",
            "python3 -B scripts/screen.py --reps 1",
            "--witness-screen-timeout-s",
            "120",
            "--witness-screen-margin-ratio",
            "0.03",
        ]
    )
    cfg = config_from_args(args)

    assert cfg.limits.profile_summary == "hotspot: simd_clmul 62%\n"
    assert cfg.witness_screen == WitnessScreenPolicy(
        command=("python3", "-B", "scripts/screen.py", "--reps", "1"),
        timeout_seconds=120,
        margin_ratio=0.03,
    )


def test_cli_profile_summary_file_truncates_at_4096_bytes_on_utf8_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SWARMLAB_WORKER_TOKEN", WORKER_TOKEN)
    summary_path = tmp_path / "large_profile.txt"
    # 4095 ASCII bytes + a 2-byte UTF-8 char ("é" = b"\xc3\xa9") + trailing text
    summary_path.write_bytes(b"a" * 4095 + "é".encode() + b"extra")

    args = build_parser().parse_args(
        [*_base_cli_args(tmp_path), "--profile-summary-file", str(summary_path)]
    )
    cfg = config_from_args(args)
    assert len(cfg.limits.profile_summary.encode("utf-8")) <= 4096
    assert cfg.limits.profile_summary == "a" * 4095


def test_cli_profile_summary_file_rejects_conflict_missing_symlink_and_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SWARMLAB_WORKER_TOKEN", WORKER_TOKEN)
    base = _base_cli_args(tmp_path)
    real_file = tmp_path / "summary.txt"
    real_file.write_text("ok", encoding="utf-8")
    link_file = tmp_path / "summary_link.txt"
    link_file.symlink_to(real_file)
    missing_file = tmp_path / "does_not_exist.txt"

    # Both --profile-summary and --profile-summary-file set
    with pytest.raises(ValueError, match="mutually exclusive"):
        config_from_args(
            build_parser().parse_args(
                [*base, "--profile-summary", "inline", "--profile-summary-file", str(real_file)]
            )
        )

    # Missing file
    with pytest.raises(ValueError, match="does not exist"):
        config_from_args(
            build_parser().parse_args([*base, "--profile-summary-file", str(missing_file)])
        )

    # Symlink rejected
    with pytest.raises(ValueError, match="symlink"):
        config_from_args(
            build_parser().parse_args([*base, "--profile-summary-file", str(link_file)])
        )

    # Directory rejected
    with pytest.raises(ValueError, match="regular file"):
        config_from_args(
            build_parser().parse_args([*base, "--profile-summary-file", str(tmp_path)])
        )


def test_cli_witness_screen_cmd_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SWARMLAB_WORKER_TOKEN", WORKER_TOKEN)
    base = _base_cli_args(tmp_path)

    with pytest.raises(ValueError, match="must not be empty"):
        config_from_args(build_parser().parse_args([*base, "--witness-screen-cmd", "   "]))

    with pytest.raises(ValueError, match="invalid --witness-screen-cmd"):
        config_from_args(
            build_parser().parse_args([*base, "--witness-screen-cmd", "python3 'unterminated"])
        )

    with pytest.raises(ValueError, match="margin_ratio"):
        config_from_args(
            build_parser().parse_args(
                [
                    *base,
                    "--witness-screen-cmd",
                    "python3 s.py",
                    "--witness-screen-margin-ratio",
                    "-0.1",
                ]
            )
        )

    with pytest.raises(ValueError, match="timeout_seconds"):
        config_from_args(
            build_parser().parse_args(
                [*base, "--witness-screen-cmd", "python3 s.py", "--witness-screen-timeout-s", "0"]
            )
        )


# ---------------------------------------------------------------------------
# 6. End-to-end FleetRunner integration with 2-stage witness screen + referee
# ---------------------------------------------------------------------------


def test_fleet_runner_wires_witness_screen_and_accounts_cleanly(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "app.py").write_text("VALUE = 10\n", encoding="utf-8")
    (repo / "verify_screen.py").write_text(
        "import json, app; print(json.dumps({'score': float(app.VALUE)}))\n", encoding="utf-8"
    )
    (repo / "verify_full.py").write_text(
        "import json, app; print(json.dumps({'score': float(app.VALUE)}))\n", encoding="utf-8"
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "init")
    sha = _git(repo, "rev-parse", "HEAD").strip()

    problem = ProblemSpec(
        problem_id="fleet-screen-e2e",
        title="Fleet Screen E2E",
        description="Minimize app.VALUE",
        repo_url=str(repo),
        base_sha=sha,
        allowed_paths=("app.py",),
        frozen_paths=("verify_screen.py", "verify_full.py"),
        verifier=VerifierSpec(
            command=("python3", "verify_full.py"),
            timeout_seconds=30,
            metric_key="score",
            direction=MetricDirection.MINIMIZE,
            parse_mode="json_stdout",
        ),
        baseline_metric=10.0,
    )

    w1_dir = tmp_path / "w1"
    w2_dir = tmp_path / "w2"
    w1_dir.mkdir()
    w2_dir.mkdir()
    w1 = FakeWorker("node-1", w1_dir, token=WORKER_TOKEN).start()
    w2 = FakeWorker("node-2", w2_dir, token=WORKER_TOKEN).start()
    try:
        # Episode makes a regressed edit (VALUE = 15 > baseline 10) -> rejected at Tier 1!
        def llm_factory(_index: int) -> ScriptedChatClient:
            return ScriptedChatClient(
                [
                    _tool_turn("write_file", {"path": "app.py", "content": "VALUE = 15\n"}, "c1"),
                    _tool_turn("finish", {"summary": "regressed edit"}, "c2"),
                ]
            )

        cfg = FleetConfig(
            tasks=(FleetTask(problem=problem, source=RepoSource(repo_path=str(repo))),),
            worker_urls=(w1.url, w2.url),
            llm_factory=llm_factory,
            ledger_root=tmp_path / "ledger",
            concurrency=1,
            episodes=1,
            max_budget_usd=1.0,
            worker_token=WORKER_TOKEN,
            limits=AgentLimits(max_turns=4),
            witness_screen=WitnessScreenPolicy(
                command=("python3", "verify_screen.py"),
                timeout_seconds=30,
                margin_ratio=0.0,
            ),
        )
        runner = FleetRunner(cfg)
        summary = runner.run()

        assert summary.episodes_finished == 1
        assert summary.submitted == 0
        assert summary.promoted == 0
        assert summary.errors == 0
        assert summary.verdicts == {"screen_rejected": 1}
        all_verifies = w1.verifies + w2.verifies
        assert all_verifies == ["python3 verify_screen.py"]
        assert LedgerStore(tmp_path / "ledger").list_receipts(problem.problem_id) == []
    finally:
        w1.stop()
        w2.stop()


def test_witness_screen_security_acceptance_false_never_returns_ok_reason() -> None:
    policy = WitnessScreenPolicy(command=("python3", "screen.py"), margin_ratio=0.0)
    screen = WitnessScreenResult(
        passed=True,
        security_acceptance=False,
        metric=0.5,
        reason="ok",
    )
    escalated, reason = _witness_screen_escalate(
        screen, policy=policy, direction="minimize", reference=1.0
    )
    assert escalated is False
    assert reason != "ok"
    assert "security" in reason.lower()


def test_witness_screen_rejects_same_node_config(tmp_path: Path) -> None:
    problem = _make_problem()
    policy = WitnessScreenPolicy(command=("python3", "screen.py"))
    with pytest.raises(ValueError, match="allow_same_node_witness"):
        FleetConfig(
            tasks=(FleetTask(problem=problem, source=RepoSource(repo_path=str(tmp_path))),),
            worker_urls=("http://127.0.0.1:19999",),
            llm_factory=lambda _i: ScriptedChatClient([]),
            ledger_root=tmp_path / "ledger",
            concurrency=1,
            episodes=1,
            max_budget_usd=1.0,
            worker_token=WORKER_TOKEN,
            allow_same_node_witness=True,
            witness_screen=policy,
        )


def test_profile_summary_file_rejects_fifo_without_blocking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not hasattr(os, "mkfifo"):
        pytest.skip("mkfifo not supported on platform")
    monkeypatch.setenv("SWARMLAB_WORKER_TOKEN", WORKER_TOKEN)
    fifo = tmp_path / "profile.fifo"
    os.mkfifo(fifo)
    args = build_parser().parse_args(
        [
            *_base_cli_args(tmp_path),
            "--profile-summary-file",
            str(fifo),
        ]
    )
    with pytest.raises(ValueError, match="regular file"):
        config_from_args(args)


def test_fleet_witness_screen_transport_outage_trips_error_circuit_breaker(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "app.py").write_text("VALUE = 10\n", encoding="utf-8")
    (repo / "verify_screen.py").write_text(
        "import json, app; print(json.dumps({'score': float(app.VALUE)}))\n", encoding="utf-8"
    )
    (repo / "verify_full.py").write_text(
        "import json, app; print(json.dumps({'score': float(app.VALUE)}))\n", encoding="utf-8"
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "init")
    sha = _git(repo, "rev-parse", "HEAD").strip()

    problem = ProblemSpec(
        problem_id="fleet-screen-outage-e2e",
        title="Fleet Screen Outage E2E",
        description="Minimize app.VALUE",
        repo_url=str(repo),
        base_sha=sha,
        allowed_paths=("app.py",),
        frozen_paths=("verify_screen.py", "verify_full.py"),
        verifier=VerifierSpec(
            command=("python3", "verify_full.py"),
            timeout_seconds=30,
            metric_key="score",
            direction=MetricDirection.MINIMIZE,
            parse_mode="json_stdout",
        ),
        baseline_metric=10.0,
    )

    verify_attempts: list[str] = []

    class BrokenVerifyWorker(FakeWorker):
        def route(
            self, method: str, path: str, body: dict[str, object]
        ) -> tuple[int, dict[str, object]]:
            if (method, path) == ("POST", "/v1/verify"):
                verify_attempts.append(self.node)
                return 500, {"error": "witness down"}
            return super().route(method, path, body)

    w1_dir = tmp_path / "w1"
    w2_dir = tmp_path / "w2"
    w3_dir = tmp_path / "w3"
    w1_dir.mkdir()
    w2_dir.mkdir()
    w3_dir.mkdir()
    w1 = FakeWorker("node-1", w1_dir, token=WORKER_TOKEN).start()
    w2 = BrokenVerifyWorker("node-2", w2_dir, token=WORKER_TOKEN).start()
    w3 = BrokenVerifyWorker("node-3", w3_dir, token=WORKER_TOKEN).start()
    try:

        def llm_factory(_index: int) -> ScriptedChatClient:
            return ScriptedChatClient(
                [
                    _tool_turn("write_file", {"path": "app.py", "content": "VALUE = 5\n"}, "c1"),
                    _tool_turn("finish", {"summary": "improved edit"}, "c2"),
                ]
            )

        cfg = FleetConfig(
            tasks=(FleetTask(problem=problem, source=RepoSource(repo_path=str(repo))),),
            worker_urls=(w1.url, w2.url, w3.url),
            witness_host="node-2,node-3",
            llm_factory=llm_factory,
            ledger_root=tmp_path / "ledger",
            concurrency=1,
            episodes=5,
            max_consecutive_errors=2,
            acquire_timeout_s=1.0,
            idle_backoff_s=0.05,
            max_budget_usd=1.0,
            worker_token=WORKER_TOKEN,
            limits=AgentLimits(max_turns=4),
            witness_screen=WitnessScreenPolicy(
                command=("python3", "verify_screen.py"),
                timeout_seconds=10,
                margin_ratio=0.0,
            ),
        )
        runner = FleetRunner(cfg)
        summary = runner.run()

        assert len(verify_attempts) == 2
        assert summary.episodes_finished == 2
        assert summary.errors == 2
        assert summary.verdicts.get("worker_error") == 2
        assert summary.verdicts.get("screen_rejected", 0) == 0
        assert summary.stop_reason == "too many consecutive errors"
    finally:
        w1.stop()
        w2.stop()
        w3.stop()


def test_fp2_screen_command_allowlist_and_stage_fp2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fast_screen = (
        "python3",
        "-B",
        "scripts/bench_fp2_verifier.py",
        "--profile",
        "proved-fast",
        "--reps",
        "1",
        "--warmup",
        "0",
        "--json",
    )
    index_screen = (
        "python3",
        "-B",
        "scripts/bench_fp2_verifier.py",
        "--profile",
        "verifier-indexer",
        "--reps",
        "2",
        "--warmup",
        "0",
        "--json",
    )
    assert fp2_screen_command_allowed(FP2_FAST, fast_screen) is True
    assert fp2_screen_command_allowed(FP2_FAST, shlex.join(fast_screen)) is True
    assert fp2_screen_command_allowed(FP2_INDEX, index_screen) is True
    # Wrong profile, out-of-bounds reps, extra flags, uncertified pack, or arbitrary commands fail.
    assert fp2_screen_command_allowed(FP2_FAST, index_screen) is False
    assert fp2_screen_command_allowed(FP2_CORE, fast_screen) is False
    assert fp2_screen_command_allowed(FP2_FAST, ("python3", "scripts/custom.py")) is False
    assert (
        fp2_screen_command_allowed(
            FP2_FAST,
            "python3 -B scripts/bench_fp2_verifier.py --profile proved-fast --reps 0 --warmup 0 --json",
        )
        is False
    )

    # FleetConfig & LiveMicroVMAgent reject non-allowlisted screen commands for FP2 packs,
    # while accepting allowlisted FP2 screen commands.
    fp2_problem = build_fp2_problem(FP2_FAST)
    assert fp2_bound(fp2_problem)
    with pytest.raises(ValueError, match="allowlisted FP2 screen command"):
        FleetConfig(
            tasks=(FleetTask(problem=fp2_problem, source=RepoSource(repo_path=str(tmp_path))),),
            worker_urls=("http://127.0.0.1:19999",),
            llm_factory=lambda _i: ScriptedChatClient([]),
            ledger_root=tmp_path / "ledger",
            concurrency=1,
            episodes=1,
            max_budget_usd=1.0,
            worker_token=WORKER_TOKEN,
            witness_screen=WitnessScreenPolicy(command=("python3", "custom_screen.py")),
        )
    valid_cfg = FleetConfig(
        tasks=(FleetTask(problem=fp2_problem, source=RepoSource(repo_path=str(tmp_path))),),
        worker_urls=("http://127.0.0.1:19999",),
        llm_factory=lambda _i: ScriptedChatClient([]),
        ledger_root=tmp_path / "ledger",
        concurrency=1,
        episodes=1,
        max_budget_usd=1.0,
        worker_token=WORKER_TOKEN,
        witness_screen=WitnessScreenPolicy(command=fast_screen),
    )
    assert valid_cfg.witness_screen is not None

    # Verify _stage_fp2 stages the narrow mirror for allowlisted screen commands too.
    staged: list[str] = []

    @dataclass(frozen=True)
    class _FakeManifest:
        tree_sha256: str = "a" * 64

    def fake_build_mirror(
        src: Path, mirror: Path, *, base_sha: str, budget: object
    ) -> _FakeManifest:
        del src, budget
        staged.append(base_sha)
        mirror.mkdir(parents=True, exist_ok=True)
        return _FakeManifest()

    monkeypatch.setattr("swarmlab.cluster.worker_daemon.build_narrow_mirror", fake_build_mirror)
    dest = tmp_path / "checkout"
    dest.mkdir()
    binding = _stage_fp2(dest, fp2_problem.base_sha, shlex.join(fast_screen))
    assert binding == {"mirror_tree_sha256": "a" * 64}
    assert staged == [fp2_problem.base_sha]
    # Unrecognized command does NOT stage FP2.
    assert _stage_fp2(dest, fp2_problem.base_sha, "python3 custom_screen.py") == {}


def test_referee_hook_factory_per_episode_isolation_and_reason_scrubbing(tmp_path: Path) -> None:
    problem = _make_problem(direction=MetricDirection.MINIMIZE, baseline_metric=10.0)
    work = StubWorker(
        node="work-1", daemon_id="daemon-work", base_sha=problem.base_sha, diff_text=""
    )
    witness = StubWorker(
        node="witness-1",
        daemon_id="daemon-witness",
        base_sha=problem.base_sha,
        verify_handler=lambda _cmd, _patch: (0, json.dumps({"score": 9.0}), False, True),
    )
    llm = ScriptedChatClient(
        [
            _tool_turn("read_file", {"path": "app.py"}, "c1"),
            _tool_turn("read_file", {"path": "app.py"}, "c2"),
        ]
    )
    events: list[tuple[str, dict[str, object]]] = []
    noisy_reason = "plateau\x00\n" + ("x" * 700)

    def hook(inp: TurnRefereeInput) -> TurnRefereeResult:
        if inp.turn == 1:
            return TurnRefereeResult(stop=False, action="continue", gate="gate2_throttled")
        return TurnRefereeResult(
            stop=True,
            action="stop_plateau",
            gate="gate2_llm",
            confidence=95,
            reason=noisy_reason,
        )

    agent = LiveMicroVMAgent(
        problem=problem,
        llm=llm,
        worker=work,  # type: ignore[arg-type]
        witness=witness,  # type: ignore[arg-type]
        gate=PatchGuardGate(),
        ledger_root=tmp_path / "ledger",
        limits=AgentLimits(max_turns=5),
        referee_hook=hook,
        on_event=lambda kind, payload: events.append((kind, payload)),
    )
    outcome = agent.run()
    assert outcome.referee_stopped is True
    assert outcome.referee_reason is not None
    assert "\x00" not in outcome.referee_reason
    assert len(outcome.referee_reason) <= 512
    # Turn 1's gate2_throttled must NOT spam referee.verdict; only Turn 2 stop emits.
    verdict_events = [p for k, p in events if k == "referee.verdict"]
    assert len(verdict_events) == 1
    assert verdict_events[0]["stop"] is True

    # FleetConfig rejects setting both referee_hook and referee_hook_factory.
    with pytest.raises(ValueError, match="mutually exclusive"):
        FleetConfig(
            tasks=(FleetTask(problem=problem, source=RepoSource(repo_path=str(tmp_path))),),
            worker_urls=("http://127.0.0.1:19999",),
            llm_factory=lambda _i: ScriptedChatClient([]),
            ledger_root=tmp_path / "ledger",
            concurrency=1,
            episodes=1,
            max_budget_usd=1.0,
            worker_token=WORKER_TOKEN,
            referee_hook=hook,
            referee_hook_factory=lambda: hook,
        )


# ---------------------------------------------------------------------------
# 7. Runtime --baseline-metric fallback for Tier 1 screen, Tier 2 quorum & promotion
# ---------------------------------------------------------------------------


def test_tier1_screen_uses_limits_baseline_metric_when_problem_baseline_is_none(
    tmp_path: Path,
) -> None:
    problem = _make_problem(direction=MetricDirection.MINIMIZE, baseline_metric=None)
    screen_cmd = ("python3", "verify_screen.py")
    screen_cmd_str = shlex.join(screen_cmd)
    full_cmd_str = shlex.join(problem.verifier.command)

    # Case A: screen returns 0.945 (> 0.935 * 1.005 = 0.939675) -> screen_rejected, no Tier 2 call.
    tier1_calls = 0
    tier2_calls = 0

    def reject_handler(cmd: str, _patch: str) -> tuple[int, str, bool, bool]:
        nonlocal tier1_calls, tier2_calls
        if cmd == screen_cmd_str:
            tier1_calls += 1
            return 0, json.dumps({"score": 0.945}), False, True
        assert cmd == full_cmd_str
        tier2_calls += 1
        return 0, json.dumps({"score": 0.900}), False, True

    events_a: list[tuple[str, dict[str, object]]] = []
    agent_a = LiveMicroVMAgent(
        problem=problem,
        llm=ScriptedChatClient([_tool_turn("finish", {"summary": "slow"}, "c1")]),
        worker=StubWorker(  # type: ignore[arg-type]
            node="work-1",
            daemon_id="daemon-work",
            base_sha=problem.base_sha,
            diff_text=_sample_patch("app.py", "2"),
        ),
        witness=StubWorker(  # type: ignore[arg-type]
            node="witness-1",
            daemon_id="daemon-witness",
            base_sha=problem.base_sha,
            verify_handler=reject_handler,
        ),
        gate=PatchGuardGate(),
        ledger_root=tmp_path / "ledger_a",
        limits=AgentLimits(max_turns=4, baseline_metric=0.935),
        witness_screen=WitnessScreenPolicy(
            command=screen_cmd, timeout_seconds=60, margin_ratio=0.005
        ),
        on_event=lambda kind, payload: events_a.append((kind, payload)),
    )
    out_a = agent_a.run()

    assert tier1_calls == 1
    assert tier2_calls == 0
    assert out_a.status == "screen_rejected"
    assert out_a.screen_rejected is True
    assert out_a.promoted is False
    assert out_a.receipt is None
    assert out_a.reference_best == 0.935
    assert problem.baseline_metric is None
    screen_events_a = [payload for kind, payload in events_a if kind == "witness.screen"]
    assert len(screen_events_a) == 1
    assert screen_events_a[0]["escalated"] is False
    assert screen_events_a[0]["reference"] == 0.935

    # Case B: screen returns 0.938 (<= 0.939675) -> escalates to Tier 2 Witness.
    tier1_calls_b = 0
    tier2_calls_b = 0

    def escalate_handler(cmd: str, _patch: str) -> tuple[int, str, bool, bool]:
        nonlocal tier1_calls_b, tier2_calls_b
        if cmd == screen_cmd_str:
            tier1_calls_b += 1
            return 0, json.dumps({"score": 0.938}), False, True
        assert cmd == full_cmd_str
        tier2_calls_b += 1
        return 0, json.dumps({"score": 0.910}), False, True

    events_b: list[tuple[str, dict[str, object]]] = []
    agent_b = LiveMicroVMAgent(
        problem=problem,
        llm=ScriptedChatClient([_tool_turn("finish", {"summary": "close"}, "c1")]),
        worker=StubWorker(  # type: ignore[arg-type]
            node="work-1",
            daemon_id="daemon-work",
            base_sha=problem.base_sha,
            diff_text=_sample_patch("app.py", "3"),
        ),
        witness=StubWorker(  # type: ignore[arg-type]
            node="witness-1",
            daemon_id="daemon-witness",
            base_sha=problem.base_sha,
            verify_handler=escalate_handler,
        ),
        gate=PatchGuardGate(),
        ledger_root=tmp_path / "ledger_b",
        limits=AgentLimits(max_turns=4, baseline_metric=0.935),
        witness_screen=WitnessScreenPolicy(
            command=screen_cmd, timeout_seconds=60, margin_ratio=0.005
        ),
        on_event=lambda kind, payload: events_b.append((kind, payload)),
    )
    out_b = agent_b.run()

    assert tier1_calls_b == 1
    assert tier2_calls_b == 1
    assert out_b.status == "submitted"
    assert out_b.screen_rejected is False
    assert out_b.promoted is True
    assert out_b.reference_best == 0.935
    assert math.isclose(out_b.marginal_delta, 0.935 - 0.910, rel_tol=1e-9)
    screen_events_b = [payload for kind, payload in events_b if kind == "witness.screen"]
    assert len(screen_events_b) == 1
    assert screen_events_b[0]["escalated"] is True
    assert screen_events_b[0]["reference"] == 0.935


def test_tier2_quorum_uses_limits_baseline_metric_when_problem_baseline_is_none(
    tmp_path: Path,
) -> None:
    problem = _make_problem(direction=MetricDirection.MINIMIZE, baseline_metric=None)
    policy = relay.Policy(noise_floor_ratio=0.005, quorum=3)

    # Case A: Replicate 1 returns 0.945 (worse than 0.935) -> skips replicates 2 & 3, does not promote.
    calls_a = 0

    def slow_rep(_cmd: str, _patch: str) -> tuple[int, str, bool, bool]:
        nonlocal calls_a
        calls_a += 1
        return 0, json.dumps({"score": 0.945}), False, True

    ledger_a = tmp_path / "ledger_a"
    agent_a = LiveMicroVMAgent(
        problem=problem,
        llm=ScriptedChatClient([_tool_turn("finish", {"summary": "regression"}, "c1")]),
        worker=StubWorker(  # type: ignore[arg-type]
            node="work-1",
            daemon_id="daemon-work",
            base_sha=problem.base_sha,
            diff_text=_sample_patch("app.py", "2"),
        ),
        witness=StubWorker(  # type: ignore[arg-type]
            node="witness-1",
            daemon_id="daemon-witness",
            base_sha=problem.base_sha,
            verify_handler=slow_rep,
        ),
        gate=PatchGuardGate(),
        ledger_root=ledger_a,
        limits=AgentLimits(max_turns=4, baseline_metric=0.935),
        policy=policy,
    )
    out_a = agent_a.run()

    assert calls_a == 1
    assert out_a.replicates == 1
    assert out_a.promoted is False
    assert out_a.reference_best == 0.935
    assert out_a.marginal_delta == 0.0
    assert problem.baseline_metric is None
    seed_a, _, _, _ = guarded_frontier(
        ledger_a, problem, EvidenceLevel.LIMITED, policy, baseline_metric=0.935
    )
    assert seed_a is None

    # Case B: Replicate 1 returns 0.910 (beats 0.935 beyond noise floor) -> runs all 3 replicates & promotes.
    rep_scores_b = [0.910, 0.912, 0.911]
    calls_b = 0

    def fast_reps(_cmd: str, _patch: str) -> tuple[int, str, bool, bool]:
        nonlocal calls_b
        score = rep_scores_b[calls_b]
        calls_b += 1
        return 0, json.dumps({"score": score}), False, True

    ledger_b = tmp_path / "ledger_b"
    agent_b = LiveMicroVMAgent(
        problem=problem,
        llm=ScriptedChatClient([_tool_turn("finish", {"summary": "win"}, "c1")]),
        worker=StubWorker(  # type: ignore[arg-type]
            node="work-1",
            daemon_id="daemon-work",
            base_sha=problem.base_sha,
            diff_text=_sample_patch("app.py", "3"),
        ),
        witness=StubWorker(  # type: ignore[arg-type]
            node="witness-1",
            daemon_id="daemon-witness",
            base_sha=problem.base_sha,
            verify_handler=fast_reps,
        ),
        gate=PatchGuardGate(),
        ledger_root=ledger_b,
        limits=AgentLimits(max_turns=4, baseline_metric=0.935),
        policy=policy,
    )
    out_b = agent_b.run()

    assert calls_b == 3
    assert out_b.replicates == 3
    assert out_b.promoted is True
    assert out_b.reference_best == 0.935
    assert math.isclose(out_b.marginal_delta, 0.935 - 0.911, rel_tol=1e-9)
    seed_b, _, _, _ = guarded_frontier(
        ledger_b, problem, EvidenceLevel.LIMITED, policy, baseline_metric=0.935
    )
    assert seed_b is not None
    assert math.isclose(seed_b.metric, 0.911, rel_tol=1e-9)

    # Case C: Noisy replicate 1 (0.910) triggers quorum, but replicates 2 & 3 regress (0.945, 0.950).
    # Median (0.945) is worse than limits.baseline_metric (0.935) -> must NOT promote.
    rep_scores_c = [0.910, 0.945, 0.950]
    calls_c = 0

    def noisy_reps(_cmd: str, _patch: str) -> tuple[int, str, bool, bool]:
        nonlocal calls_c
        score = rep_scores_c[calls_c]
        calls_c += 1
        return 0, json.dumps({"score": score}), False, True

    ledger_c = tmp_path / "ledger_c"
    agent_c = LiveMicroVMAgent(
        problem=problem,
        llm=ScriptedChatClient([_tool_turn("finish", {"summary": "noisy"}, "c1")]),
        worker=StubWorker(  # type: ignore[arg-type]
            node="work-1",
            daemon_id="daemon-work",
            base_sha=problem.base_sha,
            diff_text=_sample_patch("app.py", "4"),
        ),
        witness=StubWorker(  # type: ignore[arg-type]
            node="witness-1",
            daemon_id="daemon-witness",
            base_sha=problem.base_sha,
            verify_handler=noisy_reps,
        ),
        gate=PatchGuardGate(),
        ledger_root=ledger_c,
        limits=AgentLimits(max_turns=4, baseline_metric=0.935),
        policy=policy,
    )
    out_c = agent_c.run()

    assert calls_c == 3
    assert out_c.replicates == 3
    assert out_c.promoted is False
    assert out_c.reference_best == 0.935
    assert out_c.marginal_delta == 0.0
    seed_c, _, _, _ = guarded_frontier(
        ledger_c, problem, EvidenceLevel.LIMITED, policy, baseline_metric=0.935
    )
    assert seed_c is None


def test_incumbent_seed_takes_precedence_over_limits_baseline_metric(tmp_path: Path) -> None:
    problem = _make_problem(direction=MetricDirection.MINIMIZE, baseline_metric=None)
    screen_cmd = ("python3", "verify_screen.py")
    screen_cmd_str = shlex.join(screen_cmd)
    full_cmd_str = shlex.join(problem.verifier.command)
    policy = relay.Policy(noise_floor_ratio=0.005, quorum=3)
    ledger = tmp_path / "ledger"

    # Episode 1 seeds the ledger with a verified incumbent at 0.900.
    agent1 = LiveMicroVMAgent(
        problem=problem,
        llm=ScriptedChatClient([_tool_turn("finish", {"summary": "seed-0.900"}, "c1")]),
        worker=StubWorker(  # type: ignore[arg-type]
            node="work-1",
            daemon_id="daemon-work",
            base_sha=problem.base_sha,
            diff_text=_sample_patch("app.py", "2"),
        ),
        witness=StubWorker(  # type: ignore[arg-type]
            node="witness-1",
            daemon_id="daemon-witness",
            base_sha=problem.base_sha,
            verify_handler=lambda _cmd, _patch: (0, json.dumps({"score": 0.900}), False, True),
        ),
        gate=PatchGuardGate(),
        ledger_root=ledger,
        limits=AgentLimits(max_turns=4, baseline_metric=0.935),
        policy=policy,
    )
    out1 = agent1.run()
    assert out1.promoted is True
    assert out1.replicates == 3

    # Episode 2 (Tier 1 screen): 0.920 beats 0.935 baseline, but is worse than 0.900 * 1.005 = 0.9045.
    tier2_calls_2 = 0

    def screen_0920(cmd: str, _patch: str) -> tuple[int, str, bool, bool]:
        nonlocal tier2_calls_2
        if cmd == screen_cmd_str:
            return 0, json.dumps({"score": 0.920}), False, True
        assert cmd == full_cmd_str
        tier2_calls_2 += 1
        return 0, json.dumps({"score": 0.920}), False, True

    events2: list[tuple[str, dict[str, object]]] = []
    agent2 = LiveMicroVMAgent(
        problem=problem,
        llm=ScriptedChatClient([_tool_turn("finish", {"summary": "ep2"}, "c1")]),
        worker=StubWorker(  # type: ignore[arg-type]
            node="work-1",
            daemon_id="daemon-work",
            base_sha=problem.base_sha,
            diff_text=_sample_patch("app.py", "3"),
        ),
        witness=StubWorker(  # type: ignore[arg-type]
            node="witness-1",
            daemon_id="daemon-witness",
            base_sha=problem.base_sha,
            verify_handler=screen_0920,
        ),
        gate=PatchGuardGate(),
        ledger_root=ledger,
        limits=AgentLimits(max_turns=4, baseline_metric=0.935),
        policy=policy,
        witness_screen=WitnessScreenPolicy(
            command=screen_cmd, timeout_seconds=60, margin_ratio=0.005
        ),
        on_event=lambda kind, payload: events2.append((kind, payload)),
    )
    out2 = agent2.run()

    assert tier2_calls_2 == 0
    assert out2.status == "screen_rejected"
    assert out2.reference_best == 0.900
    screen_events2 = [payload for kind, payload in events2 if kind == "witness.screen"]
    assert len(screen_events2) == 1
    assert screen_events2[0]["reference"] == 0.900

    # Episode 3 (Tier 2 quorum without screen): 0.920 beats 0.935 but loses to incumbent 0.900.
    tier2_calls_3 = 0

    def full_0920(_cmd: str, _patch: str) -> tuple[int, str, bool, bool]:
        nonlocal tier2_calls_3
        tier2_calls_3 += 1
        return 0, json.dumps({"score": 0.920}), False, True

    agent3 = LiveMicroVMAgent(
        problem=problem,
        llm=ScriptedChatClient([_tool_turn("finish", {"summary": "ep3"}, "c1")]),
        worker=StubWorker(  # type: ignore[arg-type]
            node="work-1",
            daemon_id="daemon-work",
            base_sha=problem.base_sha,
            diff_text=_sample_patch("app.py", "4"),
        ),
        witness=StubWorker(  # type: ignore[arg-type]
            node="witness-1",
            daemon_id="daemon-witness",
            base_sha=problem.base_sha,
            verify_handler=full_0920,
        ),
        gate=PatchGuardGate(),
        ledger_root=ledger,
        limits=AgentLimits(max_turns=4, baseline_metric=0.935),
        policy=policy,
    )
    out3 = agent3.run()

    assert tier2_calls_3 == 1
    assert out3.replicates == 1
    assert out3.promoted is False
    assert out3.reference_best == 0.900


def test_limits_baseline_metric_maximize_direction_parity(tmp_path: Path) -> None:
    problem = _make_problem(direction=MetricDirection.MAXIMIZE, baseline_metric=None)
    screen_cmd = ("python3", "verify_screen.py")
    screen_cmd_str = shlex.join(screen_cmd)
    full_cmd_str = shlex.join(problem.verifier.command)
    policy = relay.Policy(noise_floor_ratio=0.005, quorum=3)

    # 1. Tier 1 screen (margin_ratio=0.005 -> threshold = 100.0 * 0.995 = 99.5):
    #    99.0 is rejected without calling Tier 2.
    tier2_calls_reject = 0

    def screen_reject(cmd: str, _patch: str) -> tuple[int, str, bool, bool]:
        nonlocal tier2_calls_reject
        if cmd == screen_cmd_str:
            return 0, json.dumps({"score": 99.0}), False, True
        assert cmd == full_cmd_str
        tier2_calls_reject += 1
        return 0, json.dumps({"score": 105.0}), False, True

    agent_reject = LiveMicroVMAgent(
        problem=problem,
        llm=ScriptedChatClient([_tool_turn("finish", {"summary": "low"}, "c1")]),
        worker=StubWorker(  # type: ignore[arg-type]
            node="work-1",
            daemon_id="daemon-work",
            base_sha=problem.base_sha,
            diff_text=_sample_patch("app.py", "2"),
        ),
        witness=StubWorker(  # type: ignore[arg-type]
            node="witness-1",
            daemon_id="daemon-witness",
            base_sha=problem.base_sha,
            verify_handler=screen_reject,
        ),
        gate=PatchGuardGate(),
        ledger_root=tmp_path / "ledger_max_reject",
        limits=AgentLimits(max_turns=4, baseline_metric=100.0),
        witness_screen=WitnessScreenPolicy(
            command=screen_cmd, timeout_seconds=60, margin_ratio=0.005
        ),
    )
    out_reject = agent_reject.run()

    assert tier2_calls_reject == 0
    assert out_reject.status == "screen_rejected"
    assert out_reject.reference_best == 100.0

    # 2. Tier 1 screen 99.7 (>= 99.5) escalates; Tier 2 replicate 1 = 99.0 (< 100.5) skips replicates 2 & 3.
    tier2_calls_q_reject = 0

    def screen_pass_tier2_low(cmd: str, _patch: str) -> tuple[int, str, bool, bool]:
        nonlocal tier2_calls_q_reject
        if cmd == screen_cmd_str:
            return 0, json.dumps({"score": 99.7}), False, True
        assert cmd == full_cmd_str
        tier2_calls_q_reject += 1
        return 0, json.dumps({"score": 99.0}), False, True

    agent_q_reject = LiveMicroVMAgent(
        problem=problem,
        llm=ScriptedChatClient([_tool_turn("finish", {"summary": "q-reject"}, "c1")]),
        worker=StubWorker(  # type: ignore[arg-type]
            node="work-1",
            daemon_id="daemon-work",
            base_sha=problem.base_sha,
            diff_text=_sample_patch("app.py", "3"),
        ),
        witness=StubWorker(  # type: ignore[arg-type]
            node="witness-1",
            daemon_id="daemon-witness",
            base_sha=problem.base_sha,
            verify_handler=screen_pass_tier2_low,
        ),
        gate=PatchGuardGate(),
        ledger_root=tmp_path / "ledger_max_q_reject",
        limits=AgentLimits(max_turns=4, baseline_metric=100.0),
        policy=policy,
        witness_screen=WitnessScreenPolicy(
            command=screen_cmd, timeout_seconds=60, margin_ratio=0.005
        ),
    )
    out_q_reject = agent_q_reject.run()

    assert tier2_calls_q_reject == 1
    assert out_q_reject.replicates == 1
    assert out_q_reject.promoted is False
    assert out_q_reject.reference_best == 100.0

    # 3. Tier 1 screen 102.0 escalates; Tier 2 replicates [102.0, 102.5, 102.2] beat 100.5 -> quorum + promote.
    tier2_scores = [102.0, 102.5, 102.2]
    tier2_calls_win = 0

    def screen_and_tier2_win(cmd: str, _patch: str) -> tuple[int, str, bool, bool]:
        nonlocal tier2_calls_win
        if cmd == screen_cmd_str:
            return 0, json.dumps({"score": 102.0}), False, True
        assert cmd == full_cmd_str
        score = tier2_scores[tier2_calls_win]
        tier2_calls_win += 1
        return 0, json.dumps({"score": score}), False, True

    agent_win = LiveMicroVMAgent(
        problem=problem,
        llm=ScriptedChatClient([_tool_turn("finish", {"summary": "q-win"}, "c1")]),
        worker=StubWorker(  # type: ignore[arg-type]
            node="work-1",
            daemon_id="daemon-work",
            base_sha=problem.base_sha,
            diff_text=_sample_patch("app.py", "4"),
        ),
        witness=StubWorker(  # type: ignore[arg-type]
            node="witness-1",
            daemon_id="daemon-witness",
            base_sha=problem.base_sha,
            verify_handler=screen_and_tier2_win,
        ),
        gate=PatchGuardGate(),
        ledger_root=tmp_path / "ledger_max_win",
        limits=AgentLimits(max_turns=4, baseline_metric=100.0),
        policy=policy,
        witness_screen=WitnessScreenPolicy(
            command=screen_cmd, timeout_seconds=60, margin_ratio=0.005
        ),
    )
    out_win = agent_win.run()

    assert tier2_calls_win == 3
    assert out_win.replicates == 3
    assert out_win.promoted is True
    assert out_win.reference_best == 100.0
    assert math.isclose(out_win.marginal_delta, 2.2, rel_tol=1e-9)
    assert problem.baseline_metric is None


def test_fleet_refresh_and_relay_seed_validation_respect_fallback_baseline(
    tmp_path: Path,
) -> None:
    """Fleet replay and relay seed verification must share the same fallback baseline."""
    problem = _make_problem(direction=MetricDirection.MINIMIZE, baseline_metric=None)
    policy = relay.Policy(noise_floor_ratio=0.005, quorum=3)
    ledger_root = tmp_path / "ledger"

    # Persist a quorum-3 noisy batch whose first replicate (0.920) triggers quorum
    # confirmation, while replicates [0.920, 0.945, 0.960] have median 0.945 > 0.935.
    noisy_scores = [0.920, 0.945, 0.960]
    noisy_idx = 0

    def noisy_verify(_cmd: str, _patch: str) -> tuple[int, str, bool, bool]:
        nonlocal noisy_idx
        score = noisy_scores[noisy_idx]
        noisy_idx += 1
        return 0, json.dumps({"score": score}), False, True

    noisy_patch = _sample_patch("app.py", "noisy")
    agent = LiveMicroVMAgent(
        problem=problem,
        llm=ScriptedChatClient([_tool_turn("finish", {"summary": "noisy"}, "c1")]),
        worker=StubWorker(  # type: ignore[arg-type]
            node="work-1",
            daemon_id="daemon-work",
            base_sha=problem.base_sha,
            diff_text=noisy_patch,
        ),
        witness=StubWorker(  # type: ignore[arg-type]
            node="witness-1",
            daemon_id="daemon-witness",
            base_sha=problem.base_sha,
            verify_handler=noisy_verify,
        ),
        gate=PatchGuardGate(),
        ledger_root=ledger_root,
        limits=AgentLimits(max_turns=4, baseline_metric=0.935),
        policy=policy,
    )
    out = agent.run()
    assert out.status == "submitted"
    assert out.replicates == 3
    assert out.promoted is False
    assert out.attempt is not None

    # Sanity check: without fallback baseline, raw guarded_frontier would falsely promote
    # this rejected noisy batch (demonstrating why fleet_runner and relay seed checks must pass it).
    drifted_seed, _, _, _ = guarded_frontier(ledger_root, problem, EvidenceLevel.LIMITED, policy)
    assert drifted_seed is not None
    assert drifted_seed.attempt_id == out.attempt.attempt_id

    # FleetRunner._refresh_frontier must pass limits.baseline_metric into
    # guarded_frontier and use resolve_effective_baseline for empty-frontier best_metric.
    cfg = FleetConfig(
        tasks=(FleetTask(problem=problem, source=RepoSource(repo_path=str(tmp_path))),),
        worker_urls=("http://127.0.0.1:18081", "http://127.0.0.1:18082"),
        llm_factory=lambda _i: ScriptedChatClient([]),
        ledger_root=ledger_root,
        concurrency=1,
        episodes=1,
        max_budget_usd=1.0,
        worker_token=WORKER_TOKEN,
        limits=AgentLimits(max_turns=4, baseline_metric=0.935),
        noise_floor_ratio=0.005,
        min_witness_replicates=3,
    )
    runner = FleetRunner(cfg)
    frontier = runner._refresh_frontier(problem)  # pyright: ignore[reportPrivateUsage]
    assert frontier.seed is None
    assert frontier.best_attempt_id is None
    assert frontier.best_metric == 0.935

    hint = runner.frontier_hint(problem.problem_id)
    assert hint is not None
    assert hint.seed_patch is None
    assert hint.seed_attempt_id is None
    assert hint.best_attempt_id is None
    assert hint.best_metric == 0.935

    # Relay seed validation in LiveMicroVMAgent.run must reject a stale/unpromoted seed
    # pointing at the rejected noisy batch.
    stale_hint = FrontierHint(
        best_metric=0.945,
        best_attempt_id=out.attempt.attempt_id,
        seed_patch=noisy_patch,
        seed_attempt_id=out.attempt.attempt_id,
        handoff="code",
    )
    seeded_agent = LiveMicroVMAgent(
        problem=problem,
        llm=ScriptedChatClient([_tool_turn("finish", {"summary": "child"}, "c1")]),
        worker=StubWorker(  # type: ignore[arg-type]
            node="work-1",
            daemon_id="daemon-work",
            base_sha=problem.base_sha,
            diff_text=_sample_patch("app.py", "child"),
        ),
        witness=StubWorker(  # type: ignore[arg-type]
            node="witness-1",
            daemon_id="daemon-witness",
            base_sha=problem.base_sha,
        ),
        gate=PatchGuardGate(),
        ledger_root=ledger_root,
        limits=AgentLimits(max_turns=4, baseline_metric=0.935),
        policy=policy,
        parent_attempt_id=out.attempt.attempt_id,
    )
    seeded_out = seeded_agent.run(hint=stale_hint)
    assert seeded_out.status == "worker_error"
    assert seeded_out.seed_stale is True
    assert seeded_out.error == "stale or mismatched relay seed"


def test_spec_baseline_takes_strict_precedence_over_limits_baseline_both_directions(
    tmp_path: Path,
) -> None:
    """Authoritative ProblemSpec.baseline_metric cannot be weakened or tightened by runtime fallback."""
    problem = _make_problem(direction=MetricDirection.MINIMIZE, baseline_metric=0.900)
    screen_cmd = ("python3", "verify_screen.py")
    screen_cmd_str = shlex.join(screen_cmd)
    full_cmd_str = shlex.join(problem.verifier.command)

    # Resolver precedence in both directions + eager validation of invalid fallback even when spec is set.
    assert resolve_effective_baseline(problem, 0.935) == 0.900
    assert resolve_effective_baseline(problem, 0.850) == 0.900
    for bad in (True, False, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="baseline_metric must be a finite number"):
            resolve_effective_baseline(problem, bad)  # type: ignore[arg-type]

    # Direction 1 (attempting to weaken): problem=0.900, limits=0.935.
    # Candidate 0.920 beats 0.935 but is worse than authoritative spec 0.900 -> MUST NOT promote.
    weaken_llm = ScriptedChatClient([_tool_turn("finish", {"summary": "weaken"}, "c1")])
    weaken_ledger = tmp_path / "ledger_weaken"
    weaken_agent = LiveMicroVMAgent(
        problem=problem,
        llm=weaken_llm,
        worker=StubWorker(  # type: ignore[arg-type]
            node="work-1",
            daemon_id="daemon-work",
            base_sha=problem.base_sha,
            diff_text=_sample_patch("app.py", "weaken"),
        ),
        witness=StubWorker(  # type: ignore[arg-type]
            node="witness-1",
            daemon_id="daemon-witness",
            base_sha=problem.base_sha,
            verify_handler=lambda _cmd, _patch: (0, json.dumps({"score": 0.920}), False, True),
        ),
        gate=PatchGuardGate(),
        ledger_root=weaken_ledger,
        limits=AgentLimits(max_turns=4, harness_profile="v1", baseline_metric=0.935),
    )
    out_weaken = weaken_agent.run()
    assert out_weaken.status == "submitted"
    assert out_weaken.promoted is False
    assert out_weaken.reference_best == 0.900
    assert out_weaken.marginal_delta == 0.0
    user_prompt_weaken = str(weaken_llm.seen_messages[0][1]["content"])
    assert "Baseline metric: 0.9" in user_prompt_weaken
    assert "Baseline metric: 0.935" not in user_prompt_weaken

    seed_weaken, _, _, _ = guarded_frontier(
        weaken_ledger, problem, EvidenceLevel.LIMITED, relay.Policy(), baseline_metric=0.935
    )
    assert seed_weaken is None

    # Tier 1 screen also enforces spec 0.900 against weakening fallback 0.935.
    tier2_weaken_calls = 0

    def weaken_screen_handler(cmd: str, _patch: str) -> tuple[int, str, bool, bool]:
        nonlocal tier2_weaken_calls
        if cmd == screen_cmd_str:
            return 0, json.dumps({"score": 0.920}), False, True
        assert cmd == full_cmd_str
        tier2_weaken_calls += 1
        return 0, json.dumps({"score": 0.920}), False, True

    out_weaken_screen = LiveMicroVMAgent(
        problem=problem,
        llm=ScriptedChatClient([_tool_turn("finish", {"summary": "weaken-screen"}, "c1")]),
        worker=StubWorker(  # type: ignore[arg-type]
            node="work-1",
            daemon_id="daemon-work",
            base_sha=problem.base_sha,
            diff_text=_sample_patch("app.py", "weaken-screen"),
        ),
        witness=StubWorker(  # type: ignore[arg-type]
            node="witness-1",
            daemon_id="daemon-witness",
            base_sha=problem.base_sha,
            verify_handler=weaken_screen_handler,
        ),
        gate=PatchGuardGate(),
        ledger_root=tmp_path / "ledger_weaken_screen",
        limits=AgentLimits(max_turns=4, baseline_metric=0.935),
        witness_screen=WitnessScreenPolicy(
            command=screen_cmd, timeout_seconds=60, margin_ratio=0.0
        ),
    ).run()
    assert tier2_weaken_calls == 0
    assert out_weaken_screen.status == "screen_rejected"
    assert out_weaken_screen.reference_best == 0.900

    # Fleet refresh also keeps spec 0.900 and refuses to promote 0.920.
    weaken_runner = FleetRunner(
        FleetConfig(
            tasks=(FleetTask(problem=problem, source=RepoSource(repo_path=str(tmp_path))),),
            worker_urls=("http://127.0.0.1:18081", "http://127.0.0.1:18082"),
            llm_factory=lambda _i: ScriptedChatClient([]),
            ledger_root=weaken_ledger,
            concurrency=1,
            episodes=1,
            max_budget_usd=1.0,
            worker_token=WORKER_TOKEN,
            limits=AgentLimits(max_turns=4, baseline_metric=0.935),
        )
    )
    weaken_frontier = weaken_runner._refresh_frontier(  # pyright: ignore[reportPrivateUsage]
        problem
    )
    assert weaken_frontier.seed is None
    assert weaken_frontier.best_metric == 0.900

    # Direction 2 (attempting to tighten): problem=0.900, limits=0.850.
    # Candidate 0.880 beats authoritative spec 0.900 -> MUST escalate and promote against 0.900.
    tighten_ledger = tmp_path / "ledger_tighten"
    tighten_tier2_calls = 0

    def tighten_handler(cmd: str, _patch: str) -> tuple[int, str, bool, bool]:
        nonlocal tighten_tier2_calls
        if cmd == screen_cmd_str:
            return 0, json.dumps({"score": 0.880}), False, True
        assert cmd == full_cmd_str
        tighten_tier2_calls += 1
        return 0, json.dumps({"score": 0.880}), False, True

    out_tighten = LiveMicroVMAgent(
        problem=problem,
        llm=ScriptedChatClient([_tool_turn("finish", {"summary": "tighten"}, "c1")]),
        worker=StubWorker(  # type: ignore[arg-type]
            node="work-1",
            daemon_id="daemon-work",
            base_sha=problem.base_sha,
            diff_text=_sample_patch("app.py", "tighten"),
        ),
        witness=StubWorker(  # type: ignore[arg-type]
            node="witness-1",
            daemon_id="daemon-witness",
            base_sha=problem.base_sha,
            verify_handler=tighten_handler,
        ),
        gate=PatchGuardGate(),
        ledger_root=tighten_ledger,
        limits=AgentLimits(max_turns=4, baseline_metric=0.850),
        witness_screen=WitnessScreenPolicy(
            command=screen_cmd, timeout_seconds=60, margin_ratio=0.0
        ),
    ).run()
    assert tighten_tier2_calls == 1
    assert out_tighten.status == "submitted"
    assert out_tighten.promoted is True
    assert out_tighten.reference_best == 0.900
    assert math.isclose(out_tighten.marginal_delta, 0.020, rel_tol=1e-9)

    seed_tighten, _, _, _ = guarded_frontier(
        tighten_ledger, problem, EvidenceLevel.LIMITED, relay.Policy(), baseline_metric=0.850
    )
    assert seed_tighten is not None
    assert math.isclose(seed_tighten.metric, 0.880, rel_tol=1e-9)


def test_agent_limits_rejects_boolean_and_non_finite_baseline_metric() -> None:
    for bad in (True, False, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="baseline_metric must be a finite number"):
            AgentLimits(baseline_metric=bad)  # type: ignore[arg-type]


def test_non_v2_prompt_and_cli_help_align_with_fallback_baseline(tmp_path: Path) -> None:
    problem_unset = _make_problem(direction=MetricDirection.MINIMIZE, baseline_metric=None)
    llm_v1 = ScriptedChatClient([_tool_turn("finish", {"summary": "v1"}, "c1")])
    LiveMicroVMAgent(
        problem=problem_unset,
        llm=llm_v1,
        worker=StubWorker(  # type: ignore[arg-type]
            node="work-1",
            daemon_id="daemon-work",
            base_sha=problem_unset.base_sha,
            diff_text=_sample_patch("app.py", "v1"),
        ),
        witness=StubWorker(  # type: ignore[arg-type]
            node="witness-1",
            daemon_id="daemon-witness",
            base_sha=problem_unset.base_sha,
            verify_handler=lambda _cmd, _patch: (0, json.dumps({"score": 0.900}), False, True),
        ),
        gate=PatchGuardGate(),
        ledger_root=tmp_path / "ledger_v1",
        limits=AgentLimits(max_turns=4, harness_profile="v1", baseline_metric=0.935),
    ).run()
    v1_prompt = str(llm_v1.seen_messages[0][1]["content"])
    assert "Baseline metric: 0.935" in v1_prompt
    assert "Baseline metric: None" not in v1_prompt
    assert "Baseline metric: unmeasured" in build_live_task_prompt(problem_unset)
    assert "Baseline metric: 0.935" in build_live_task_prompt(problem_unset, baseline_metric=0.935)

    parser = build_parser()
    baseline_action = next(
        action for action in parser._actions if "--baseline-metric" in action.option_strings
    )
    help_text = (baseline_action.help or "").lower()
    assert "prompt only" not in help_text
    assert "fallback" in help_text
    assert "tier 1" in help_text
    assert "tier 2" in help_text
    assert "never overrides" in help_text


@pytest.mark.parametrize(
    ("direction", "fallback", "worse_score", "better_score", "expected_delta", "expected_reward"),
    [
        (MetricDirection.MINIMIZE, 0.0, 0.5, -0.5, 0.5, 2.0),
        (MetricDirection.MAXIMIZE, 0.0, -0.5, 0.5, 0.5, 2.0),
        (MetricDirection.MINIMIZE, -10.0, -9.0, -12.0, 2.0, 1.2),
        (MetricDirection.MAXIMIZE, -10.0, -12.0, -8.0, 2.0, 1.2),
    ],
)
def test_zero_and_negative_fallback_baseline_promotion_and_reward_scalar(
    tmp_path: Path,
    direction: MetricDirection,
    fallback: float,
    worse_score: float,
    better_score: float,
    expected_delta: float,
    expected_reward: float,
) -> None:
    """Zero (falsy) and negative fallback baselines must work across minimize/maximize and rewards."""
    problem = _make_problem(direction=direction, baseline_metric=None)
    screen_cmd = ("python3", "verify_screen.py")
    screen_cmd_str = shlex.join(screen_cmd)
    full_cmd_str = shlex.join(problem.verifier.command)

    # 1. Worse score is rejected at Tier 1 screen against the zero/negative fallback baseline.
    tier2_screen_calls = 0

    def worse_screen(cmd: str, _patch: str) -> tuple[int, str, bool, bool]:
        nonlocal tier2_screen_calls
        if cmd == screen_cmd_str:
            return 0, json.dumps({"score": worse_score}), False, True
        assert cmd == full_cmd_str
        tier2_screen_calls += 1
        return 0, json.dumps({"score": worse_score}), False, True

    out_screen = LiveMicroVMAgent(
        problem=problem,
        llm=ScriptedChatClient([_tool_turn("finish", {"summary": "worse-screen"}, "c1")]),
        worker=StubWorker(  # type: ignore[arg-type]
            node="work-1",
            daemon_id="daemon-work",
            base_sha=problem.base_sha,
            diff_text=_sample_patch("app.py", "worse-screen"),
        ),
        witness=StubWorker(  # type: ignore[arg-type]
            node="witness-1",
            daemon_id="daemon-witness",
            base_sha=problem.base_sha,
            verify_handler=worse_screen,
        ),
        gate=PatchGuardGate(),
        ledger_root=tmp_path / "ledger_screen",
        limits=AgentLimits(max_turns=4, baseline_metric=fallback),
        witness_screen=WitnessScreenPolicy(
            command=screen_cmd, timeout_seconds=60, margin_ratio=0.0
        ),
    ).run()
    assert tier2_screen_calls == 0
    assert out_screen.status == "screen_rejected"
    assert out_screen.reference_best == fallback

    # 2. Worse score without screen is persisted as non-improving PASS (reward == 0.1).
    out_worse = LiveMicroVMAgent(
        problem=problem,
        llm=ScriptedChatClient([_tool_turn("finish", {"summary": "worse"}, "c1")]),
        worker=StubWorker(  # type: ignore[arg-type]
            node="work-1",
            daemon_id="daemon-work",
            base_sha=problem.base_sha,
            diff_text=_sample_patch("app.py", "worse"),
        ),
        witness=StubWorker(  # type: ignore[arg-type]
            node="witness-1",
            daemon_id="daemon-witness",
            base_sha=problem.base_sha,
            verify_handler=lambda _cmd, _patch: (
                0,
                json.dumps({"score": worse_score}),
                False,
                True,
            ),
        ),
        gate=PatchGuardGate(),
        ledger_root=tmp_path / "ledger_worse",
        limits=AgentLimits(max_turns=4, baseline_metric=fallback),
    ).run()
    assert out_worse.status == "submitted"
    assert out_worse.promoted is False
    assert out_worse.reference_best == fallback
    assert out_worse.marginal_delta == 0.0
    assert out_worse.trajectory is not None
    assert math.isclose(out_worse.trajectory.reward_scalar, 0.1, rel_tol=1e-9)

    # 3. Better score promotes with exact delta and bounded reward scalar.
    ledger_better = tmp_path / "ledger_better"
    out_better = LiveMicroVMAgent(
        problem=problem,
        llm=ScriptedChatClient([_tool_turn("finish", {"summary": "better"}, "c1")]),
        worker=StubWorker(  # type: ignore[arg-type]
            node="work-1",
            daemon_id="daemon-work",
            base_sha=problem.base_sha,
            diff_text=_sample_patch("app.py", "better"),
        ),
        witness=StubWorker(  # type: ignore[arg-type]
            node="witness-1",
            daemon_id="daemon-witness",
            base_sha=problem.base_sha,
            verify_handler=lambda _cmd, _patch: (
                0,
                json.dumps({"score": better_score}),
                False,
                True,
            ),
        ),
        gate=PatchGuardGate(),
        ledger_root=ledger_better,
        limits=AgentLimits(max_turns=4, baseline_metric=fallback),
    ).run()
    assert out_better.status == "submitted"
    assert out_better.promoted is True
    assert out_better.reference_best == fallback
    assert math.isclose(out_better.marginal_delta, expected_delta, rel_tol=1e-9)
    assert out_better.trajectory is not None
    assert math.isclose(out_better.trajectory.reward_scalar, expected_reward, rel_tol=1e-9)

    seed_better, _, _, _ = guarded_frontier(
        ledger_better, problem, EvidenceLevel.LIMITED, relay.Policy(), baseline_metric=fallback
    )
    assert seed_better is not None
    assert math.isclose(seed_better.metric, better_score, rel_tol=1e-9)
