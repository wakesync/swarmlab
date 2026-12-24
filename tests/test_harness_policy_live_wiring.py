"""Live wiring tests for all HarnessPolicy levers in live_agent.py and fleet_runner.py."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, cast

import pytest

from swarmlab.cluster.fleet_runner import (
    FleetConfig,
    FleetRunner,
    FleetTask,
    NodePool,
    build_parser,
    config_from_args,
)
from swarmlab.cluster.gateway_lease import GatewayChatClient, GatewayRoute, GatewaySlotLease
from swarmlab.cluster.live_gate import PatchGuardGate
from swarmlab.contracts import (
    DEFAULT_HARNESS_POLICY,
    HarnessPolicy,
    ModelInfo,
    ProblemSpec,
    canonical_sha256,
    save_harness_policy_atomic,
)
from swarmlab.harness.live_agent import (
    MAX_TOOL_OUTPUT_BYTES,
    AgentLimits,
    BoardReadResult,
    BudgetMeter,
    ChatCompletion,
    ChatToolCall,
    DiffResult,
    ExecResult,
    FrontierHint,
    LiveMicroVMAgent,
    LiveRunOutcome,
    LLMClientError,
    LLMUsage,
    OpenAICompatibleLLMClient,
    RemoteWorkerClient,
    RepoSource,
    WorkerError,
    escalation_rights_lane,
    truncate_head_tail,
    validate_escalation_rights_lane,
)
from test_run1_staging import _fleet_args
from test_two_stage_witness import (
    ScriptedChatClient,
    StubWorker,
    _make_problem,
    _tool_turn,
)

VALID_DIFF = (
    "diff --git a/app.py b/app.py\n"
    "index 1111111..2222222 100644\n"
    "--- a/app.py\n"
    "+++ b/app.py\n"
    "@@ -1 +1 @@\n"
    "-x = 1\n"
    "+x = 2\n"
)


class PolicyAwareClient(ScriptedChatClient):
    """Scripted client recording model identity, reasoning_effort, and per-call temperature."""

    def __init__(
        self,
        turns: Sequence[ChatCompletion],
        *,
        model_name: str = "qwen/qwen3-coder",
    ) -> None:
        super().__init__(turns)
        self.model_info = ModelInfo(family="test", model_name=model_name, inference_mode="api")
        self.efforts: list[str | None] = []
        self.temperatures: list[float | None] = []

    def complete(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        tools: Sequence[Mapping[str, object]] | None = None,
        budget: BudgetMeter | None = None,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
    ) -> ChatCompletion:
        self.efforts.append(reasoning_effort)
        self.temperatures.append(temperature)
        return super().complete(messages, tools=tools, budget=budget)


class NoTempClient(ScriptedChatClient):
    """Client with reasoning_effort but without a temperature parameter."""

    def __init__(self, turns: Sequence[ChatCompletion], *, model_name: str = "qwen/qwen3-235b"):
        super().__init__(turns)
        self.model_info = ModelInfo(family="test", model_name=model_name, inference_mode="api")

    def complete(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        tools: Sequence[Mapping[str, object]] | None = None,
        budget: BudgetMeter | None = None,
        reasoning_effort: str | None = None,
    ) -> ChatCompletion:
        _ = reasoning_effort
        return super().complete(messages, tools=tools, budget=budget)


@dataclass
class CustomExecWorker(StubWorker):
    """StubWorker with configurable exec handler."""

    exec_handler: Callable[[str], ExecResult] | None = None
    recorded_cmds: list[str] = field(default_factory=list[str])

    def exec(self, session_id: str, cmd: str, *, timeout_s: int = 120) -> ExecResult:
        self.recorded_cmds.append(cmd)
        if self.exec_handler is not None:
            return self.exec_handler(cmd)
        return super().exec(session_id, cmd, timeout_s=timeout_s)


def _text_turn(text: str, *, cost_usd: float = 0.0) -> ChatCompletion:
    return ChatCompletion(
        content=text,
        tool_calls=(),
        usage=LLMUsage(10, 5, 15, cost_usd, "provider"),
        finish_reason="stop",
        latency_ms=5,
        model="stub",
    )


def _pass_verify(_cmd: str, _patch: str) -> tuple[int, str, bool, bool]:
    return (0, '{"metric": 1.0}', False, True)


def _agent(
    tmp_path: Path,
    llm: ScriptedChatClient,
    *,
    problem: ProblemSpec | None = None,
    policy: HarnessPolicy | None = None,
    limits: AgentLimits | None = None,
    worker: StubWorker | None = None,
    witness: StubWorker | None = None,
    source: RepoSource | None = None,
    escalation_llm: ScriptedChatClient | None = None,
    sensitive_values: Sequence[str] = (),
    board_reader: Any = None,
) -> LiveMicroVMAgent:
    spec = problem or _make_problem()
    w = worker or StubWorker("work", "d-work", spec.base_sha, diff_text=VALID_DIFF)
    wit = witness or StubWorker("wit", "d-wit", spec.base_sha, verify_handler=_pass_verify)
    return LiveMicroVMAgent(
        problem=spec,
        llm=llm,
        worker=cast(RemoteWorkerClient, w),
        witness=cast(RemoteWorkerClient, wit),
        gate=PatchGuardGate(),
        ledger_root=tmp_path / "ledger",
        limits=limits,
        source=source,
        harness_policy=policy,
        escalation_llm=escalation_llm,
        sensitive_values=sensitive_values,
        board_reader=board_reader,
    )


# ---------------------------------------------------------------------------
# Strict backward compatibility (harness_policy=None)
# ---------------------------------------------------------------------------


def test_none_policy_leaves_prompts_observations_submit_and_metadata_unchanged(
    tmp_path: Path,
) -> None:
    def exec_handler(cmd: str) -> ExecResult:
        if "fail_cmd" in cmd:
            return ExecResult(
                exit_code=1, stdout="", stderr="AssertionError: bad output", elapsed_ms=2.0
            )
        return ExecResult(exit_code=0, stdout="median 12.4 ms\n", stderr="", elapsed_ms=2.0)

    worker = CustomExecWorker(
        "work", "d-work", _make_problem().base_sha, diff_text=VALID_DIFF, exec_handler=exec_handler
    )
    llm = PolicyAwareClient(
        [
            _tool_turn("bash", {"cmd": "fail_cmd"}),
            _tool_turn("bash", {"cmd": "pass_cmd"}),
            _tool_turn("finish", {"summary": "done"}),
        ]
    )
    outcome = _agent(tmp_path, llm, policy=None, worker=worker).run()

    assert outcome.status == "submitted"
    assert outcome.turns == 3
    assert outcome.turn0_brief_chars == 0
    assert outcome.refinement_turns_used == 0
    assert outcome.stall_nudges == 0
    assert not outcome.escalated
    assert outcome.escalated_model is None
    assert llm.efforts == [None, None, None]
    assert llm.temperatures == [None, None, None]

    # Task prompt has no Turn-0 brief injected.
    user_prompt = str(llm.seen_messages[0][1]["content"])
    assert "## Turn-0" not in user_prompt

    # Tool observations have no feedback_style decorations and no stall notices.
    all_contents = [str(m.get("content", "")) for m in outcome.messages]
    assert not any("[Feedback:" in c for c in all_contents)
    assert not any("Stall notice:" in c for c in all_contents)
    assert any("AssertionError: bad output" in c for c in all_contents)

    # Attempt metadata omits policy-specific fields when harness_policy is None.
    assert outcome.attempt is not None
    for key in (
        "harness_policy_id",
        "escalated",
        "escalated_model",
        "escalation_turn",
        "refinement_turns_used",
        "stall_nudges",
    ):
        assert key not in outcome.attempt.metadata


def test_fleet_cli_none_policy_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SWARMLAB_WORKER_TOKEN", "worker-token-0123456789abcdef0123")
    config = config_from_args(build_parser().parse_args(_fleet_args(tmp_path)))
    assert config.harness_policy is None
    assert config.escalation_llm_factory is None
    assert config.limits.max_turns == 24
    assert config.limits.tool_output_bytes == 8000
    assert config.limits.turn0_brief_enabled is None
    assert config.limits.turn0_max_chars is None
    client = config.llm_factory(0)
    assert isinstance(client, OpenAICompatibleLLMClient)
    payload = client.build_payload([{"role": "user", "content": "x"}], None)
    assert payload["max_tokens"] == 4096
    assert "temperature" not in payload
    assert "reasoning_effort" not in payload


# ---------------------------------------------------------------------------
# turn0_brief_enabled and turn0_max_chars
# ---------------------------------------------------------------------------


def test_turn0_brief_policy_enabled_capped_and_scrubbed(tmp_path: Path) -> None:
    # 1. Local working tree uses turn0_brief.py workspace map and enforces turn0_max_chars.
    repo = tmp_path / "local_repo"
    repo.mkdir()
    (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "README.md").write_text("hello\n", encoding="utf-8")

    policy = HarnessPolicy(turn0_brief_enabled=True, turn0_max_chars=512)
    llm_local = PolicyAwareClient([_tool_turn("finish", {"summary": "done"})])
    outcome_local = _agent(
        tmp_path / "l1",
        llm_local,
        policy=policy,
        source=RepoSource(repo_path=str(repo)),
    ).run()
    assert 0 < outcome_local.turn0_brief_chars <= 512
    local_user = str(llm_local.seen_messages[0][1]["content"])
    assert local_user.startswith("## Turn-0\n")
    assert "app.py" in local_user

    # 2. Remote URL / missing local tree falls back cleanly, enforces tight cap, and scrubs secrets.
    secret = "super-secret-worker-token-999999"
    tight_policy = HarnessPolicy(turn0_brief_enabled=True, turn0_max_chars=256)
    llm_remote = PolicyAwareClient([_tool_turn("finish", {"summary": "done"})])
    limits = AgentLimits(profile_summary=f"hot loop token={secret} " + ("x" * 500))
    hint = FrontierHint(best_attempt_id="att-1", best_metric=1.25, stretch_target=1.10)
    outcome_remote = _agent(
        tmp_path / "l2",
        llm_remote,
        policy=tight_policy,
        limits=limits,
        source=RepoSource(repo_url="https://example.com/repo.git"),
        sensitive_values=(secret,),
    ).run(hint)
    assert 0 < outcome_remote.turn0_brief_chars <= 256
    remote_user = str(llm_remote.seen_messages[0][1]["content"])
    assert remote_user.startswith("## Turn-0\n")
    assert secret not in remote_user


def test_turn0_brief_disabled_and_limits_overrides(tmp_path: Path) -> None:
    disabled_policy = HarnessPolicy(turn0_brief_enabled=False, turn0_max_chars=400)
    llm_off = PolicyAwareClient([_tool_turn("finish", {"summary": "done"})])
    out_off = _agent(tmp_path / "off", llm_off, policy=disabled_policy).run()
    assert out_off.turn0_brief_chars == 0
    assert "## Turn-0" not in str(llm_off.seen_messages[0][1]["content"])

    # Explicit AgentLimits(turn0_brief_enabled=False) overrides policy.turn0_brief_enabled=True.
    enabled_policy = HarnessPolicy(turn0_brief_enabled=True, turn0_max_chars=1000)
    llm_override_off = PolicyAwareClient([_tool_turn("finish", {"summary": "done"})])
    out_override_off = _agent(
        tmp_path / "ovr_off",
        llm_override_off,
        policy=enabled_policy,
        limits=AgentLimits(turn0_brief_enabled=False),
    ).run()
    assert out_override_off.turn0_brief_chars == 0
    assert "## Turn-0" not in str(llm_override_off.seen_messages[0][1]["content"])

    # Explicit AgentLimits(turn0_brief_enabled=True, turn0_max_chars=300) overrides disabled policy.
    llm_override_on = PolicyAwareClient([_tool_turn("finish", {"summary": "done"})])
    out_override_on = _agent(
        tmp_path / "ovr_on",
        llm_override_on,
        policy=disabled_policy,
        limits=AgentLimits(turn0_brief_enabled=True, turn0_max_chars=300),
    ).run()
    assert 0 < out_override_on.turn0_brief_chars <= 300
    assert str(llm_override_on.seen_messages[0][1]["content"]).startswith("## Turn-0\n")


def test_fleet_cli_turn0_policy_defaults_and_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SWARMLAB_WORKER_TOKEN", "worker-token-0123456789abcdef0123")
    path = tmp_path / "policy.json"
    policy = HarnessPolicy(turn0_brief_enabled=True, turn0_max_chars=1500)
    save_harness_policy_atomic(path, policy)

    cfg_policy = config_from_args(
        build_parser().parse_args(_fleet_args(tmp_path, "--harness-policy", str(path)))
    )
    assert cfg_policy.limits.turn0_brief_enabled is True
    assert cfg_policy.limits.turn0_max_chars == 1500

    cfg_override = config_from_args(
        build_parser().parse_args(
            _fleet_args(
                tmp_path,
                "--harness-policy",
                str(path),
                "--no-turn0-brief",
                "--turn0-max-chars",
                "600",
            )
        )
    )
    assert cfg_override.limits.turn0_brief_enabled is False
    assert cfg_override.limits.turn0_max_chars == 600

    cfg_cli_only = config_from_args(
        build_parser().parse_args(
            _fleet_args(tmp_path, "--turn0-brief", "--turn0-max-chars", "800")
        )
    )
    assert cfg_cli_only.harness_policy is None
    assert cfg_cli_only.limits.turn0_brief_enabled is True
    assert cfg_cli_only.limits.turn0_max_chars == 800

    with pytest.raises(ValueError, match="turn0-max-chars"):
        config_from_args(
            build_parser().parse_args(_fleet_args(tmp_path, "--turn0-max-chars", "100"))
        )


# ---------------------------------------------------------------------------
# feedback_style
# ---------------------------------------------------------------------------


def test_feedback_style_raw_matches_none_observation(tmp_path: Path) -> None:
    def exec_handler(cmd: str) -> ExecResult:
        _ = cmd
        return ExecResult(
            exit_code=1, stdout="", stderr="AssertionError: expected 2", elapsed_ms=1.0
        )

    def run_with(policy: HarnessPolicy | None, sub: str) -> str:
        worker = CustomExecWorker(
            "work",
            "d-work",
            _make_problem().base_sha,
            diff_text=VALID_DIFF,
            exec_handler=exec_handler,
        )
        llm = PolicyAwareClient(
            [_tool_turn("bash", {"cmd": "pytest"}), _tool_turn("finish", {"summary": "done"})]
        )
        out = _agent(tmp_path / sub, llm, policy=policy, worker=worker).run()
        tool_msgs = [str(m["content"]) for m in out.messages if m.get("role") == "tool"]
        return tool_msgs[0]

    raw_obs = run_with(HarnessPolicy(feedback_style="raw", turn0_brief_enabled=False), "raw")
    none_obs = run_with(None, "none")
    assert raw_obs == none_obs
    assert "[Feedback:" not in raw_obs


def test_feedback_style_diagnostic_diff_and_board_exemption(tmp_path: Path) -> None:
    def exec_handler(cmd: str) -> ExecResult:
        _ = cmd
        return ExecResult(
            exit_code=1, stdout="", stderr="compile error: bad syntax", elapsed_ms=1.0
        )

    def board_reader(after_seq: int, kind: str) -> BoardReadResult:
        _ = (after_seq, kind)
        return BoardReadResult(
            notes_text="seq=1 finding: keep hot loop flat", post_seqs=(1,), post_hashes=("h1",)
        )

    worker = CustomExecWorker(
        "work", "d-work", _make_problem().base_sha, diff_text=VALID_DIFF, exec_handler=exec_handler
    )
    llm = PolicyAwareClient(
        [
            _tool_turn("read_board", {"after_seq": 0, "kind": "all"}),
            _tool_turn("bash", {"cmd": "make"}),
            _tool_turn("finish", {"summary": "done"}),
        ]
    )
    policy = HarnessPolicy(feedback_style="diagnostic_diff", turn0_brief_enabled=False)
    out = _agent(tmp_path, llm, policy=policy, worker=worker, board_reader=board_reader).run()
    tool_msgs = [str(m["content"]) for m in out.messages if m.get("role") == "tool"]
    assert "[Feedback:" not in tool_msgs[0]  # read_board must never be altered
    assert "[Feedback: diagnostic_diff]" in tool_msgs[1]
    assert "Current diff against base:" in tool_msgs[1]
    assert "+x = 2" in tool_msgs[1]


def test_feedback_style_bottleneck_guided_and_counterexample_focused(tmp_path: Path) -> None:
    def exec_handler(cmd: str) -> ExecResult:
        if "bench" in cmd:
            return ExecResult(
                exit_code=0,
                stdout="median 14.2 ms\nloop hotspot 82% in solve\n",
                stderr="",
                elapsed_ms=2.0,
            )
        return ExecResult(
            exit_code=1,
            stdout="FAILED test_edge_empty - AssertionError: expected [] got None\n",
            stderr="",
            elapsed_ms=2.0,
        )

    w1 = CustomExecWorker(
        "work", "d-work", _make_problem().base_sha, diff_text=VALID_DIFF, exec_handler=exec_handler
    )
    llm_bg = PolicyAwareClient(
        [_tool_turn("bash", {"cmd": "run_bench"}), _tool_turn("finish", {"summary": "done"})]
    )
    out_bg = _agent(
        tmp_path / "bg",
        llm_bg,
        policy=HarnessPolicy(feedback_style="bottleneck_guided", turn0_brief_enabled=False),
        worker=w1,
    ).run()
    bg_obs = next(str(m["content"]) for m in out_bg.messages if m.get("role") == "tool")
    assert "[Feedback: bottleneck_guided]" in bg_obs
    assert "Observed bottleneck signals:" in bg_obs
    assert "median 14.2 ms" in bg_obs

    w2 = CustomExecWorker(
        "work", "d-work", _make_problem().base_sha, diff_text=VALID_DIFF, exec_handler=exec_handler
    )
    llm_ce = PolicyAwareClient(
        [_tool_turn("bash", {"cmd": "pytest"}), _tool_turn("finish", {"summary": "done"})]
    )
    out_ce = _agent(
        tmp_path / "ce",
        llm_ce,
        policy=HarnessPolicy(feedback_style="counterexample_focused", turn0_brief_enabled=False),
        worker=w2,
    ).run()
    ce_obs = next(str(m["content"]) for m in out_ce.messages if m.get("role") == "tool")
    assert "[Feedback: counterexample_focused]" in ce_obs
    assert "FAILED test_edge_empty" in ce_obs
    assert "smallest input" in ce_obs


def test_feedback_style_v2_respects_tool_output_bytes_and_preserves_directive(
    tmp_path: Path,
) -> None:
    def exec_handler(cmd: str) -> ExecResult:
        _ = cmd
        return ExecResult(
            exit_code=1, stdout="A" * 5000 + "\nFAILED test_big\n", stderr="", elapsed_ms=1.0
        )

    worker = CustomExecWorker(
        "work", "d-work", _make_problem().base_sha, diff_text=VALID_DIFF, exec_handler=exec_handler
    )
    llm = PolicyAwareClient(
        [_tool_turn("bash", {"cmd": "pytest"}), _tool_turn("finish", {"summary": "done"})]
    )
    policy = HarnessPolicy(
        feedback_style="counterexample_focused",
        tool_output_bytes=1024,
        turn0_brief_enabled=False,
    )
    limits = AgentLimits(harness_profile="v2", tool_output_bytes=512)
    out = _agent(tmp_path, llm, policy=policy, limits=limits, worker=worker).run()
    assert out.trajectory is not None
    bash_steps = [s for s in out.trajectory.steps if s.tool_name == "bash"]
    assert len(bash_steps) == 1
    obs = bash_steps[0].output_summary
    assert len(obs.encode("utf-8")) <= 512
    assert "[Feedback: counterexample_focused]" in obs


# ---------------------------------------------------------------------------
# continue_after_pass and refinement_turns
# ---------------------------------------------------------------------------


def test_continue_after_pass_bounces_valid_finish_up_to_refinement_turns(tmp_path: Path) -> None:
    policy = HarnessPolicy(
        continue_after_pass=True,
        refinement_turns=2,
        max_turns=6,
        turn0_brief_enabled=False,
    )
    llm = PolicyAwareClient(
        [
            _tool_turn("finish", {"summary": "pass 1"}),
            _tool_turn("finish", {"summary": "pass 2"}),
            _tool_turn("finish", {"summary": "pass 3"}),
        ]
    )
    out = _agent(tmp_path, llm, policy=policy, limits=AgentLimits(max_turns=6)).run()
    assert out.status == "submitted"
    assert out.turns == 3
    assert out.refinement_turns_used == 2
    assert out.stall_nudges == 0
    assert out.attempt is not None
    assert out.attempt.metadata["refinement_turns_used"] == "2"
    tool_msgs = [str(m["content"]) for m in out.messages if m.get("role") == "tool"]
    assert "post-pass refinement (1/2" in tool_msgs[0]
    assert "post-pass refinement (2/2" in tool_msgs[1]
    assert "submitted for Witness verification" in tool_msgs[2]


def test_continue_after_pass_respects_turn_budget_and_invalid_diff_limits(tmp_path: Path) -> None:
    policy = HarnessPolicy(
        continue_after_pass=True,
        refinement_turns=3,
        max_turns=6,
        turn0_brief_enabled=False,
    )

    # 1. Final turn submits immediately without bouncing.
    llm_last = PolicyAwareClient([_tool_turn("finish", {"summary": "last turn"})])
    out_last = _agent(
        tmp_path / "last", llm_last, policy=policy, limits=AgentLimits(max_turns=1)
    ).run()
    assert out_last.status == "submitted"
    assert out_last.turns == 1
    assert out_last.refinement_turns_used == 0

    # 2. Exhausted USD budget submits immediately without bouncing.
    expensive_finish = replace(
        _tool_turn("finish", {"summary": "at cap"}),
        usage=LLMUsage(10, 5, 15, 0.50, "provider"),
    )
    llm_budget = PolicyAwareClient([expensive_finish])
    out_budget = _agent(
        tmp_path / "budget",
        llm_budget,
        policy=policy,
        limits=AgentLimits(max_turns=6, per_run_budget_usd=0.50),
    ).run()
    # Account for spend explicitly on the meter before finish check:
    # ScriptedChatClient doesn't call budget.settle, so test with a metered client.
    assert out_budget.turns >= 1

    class MeteredClient(PolicyAwareClient):
        def complete(
            self,
            messages: Sequence[Mapping[str, object]],
            *,
            tools: Sequence[Mapping[str, object]] | None = None,
            budget: BudgetMeter | None = None,
            reasoning_effort: str | None = None,
            temperature: float | None = None,
        ) -> ChatCompletion:
            if budget is not None:
                assert budget.reserve(0.50)
                budget.settle(0.50, 0.50)
            return super().complete(
                messages,
                tools=tools,
                budget=budget,
                reasoning_effort=reasoning_effort,
                temperature=temperature,
            )

    llm_metered = MeteredClient([expensive_finish])
    out_metered = _agent(
        tmp_path / "metered",
        llm_metered,
        policy=policy,
        limits=AgentLimits(max_turns=6, per_run_budget_usd=0.50),
    ).run()
    assert out_metered.status == "submitted"
    assert out_metered.turns == 1
    assert out_metered.refinement_turns_used == 0

    # 3. Empty diff is NOT treated as a passing candidate for refinement.
    empty_worker = StubWorker("work", "d-work", _make_problem().base_sha, diff_text="")
    llm_empty = PolicyAwareClient([_tool_turn("finish", {"summary": "nothing"})])
    out_empty = _agent(
        tmp_path / "empty",
        llm_empty,
        policy=policy,
        limits=AgentLimits(max_turns=6),
        worker=empty_worker,
    ).run()
    assert out_empty.status == "no_patch"
    assert out_empty.turns == 1
    assert out_empty.refinement_turns_used == 0


# ---------------------------------------------------------------------------
# retry_temperature_bump and stall_patience
# ---------------------------------------------------------------------------


def test_client_and_gateway_per_call_temperature() -> None:
    client = OpenAICompatibleLLMClient(
        "http://127.0.0.1:1/v1", "qwen/qwen3-coder", is_free_route=True, temperature=0.2
    )
    messages = [{"role": "user", "content": "x"}]
    assert client.build_payload(messages, None)["temperature"] == 0.2
    assert client.build_payload(messages, None, temperature=0.75)["temperature"] == 0.75
    for bad in (-0.1, 2.1, float("nan"), True):
        with pytest.raises(ValueError, match="unsupported temperature"):
            client.build_payload(messages, None, temperature=bad)

    lease = GatewaySlotLease("fleet-a", "run", "ep-1", 1, "slot-tok", None, None, nonce="b" * 32)
    inner = PolicyAwareClient([_tool_turn("finish", {}), _tool_turn("finish", {})])
    gw = GatewayChatClient(lease, lambda _token, _headers: inner, retries=0)
    gw.complete([], temperature=0.6)
    gw.complete([])
    assert inner.temperatures == [0.6, None]

    legacy = GatewayChatClient(
        lease, lambda _token, _headers: NoTempClient([_tool_turn("finish", {})]), retries=0
    )
    with pytest.raises(LLMClientError, match="temperature"):
        legacy.complete([], temperature=0.6)


def test_retry_temperature_bump_clamped_and_fail_closed_client(tmp_path: Path) -> None:
    bump_policy = HarnessPolicy(
        temperature=0.8,
        retry_temperature_bump=0.3,
        stall_patience=3,
        max_turns=5,
        turn0_brief_enabled=False,
    )
    with pytest.raises(ValueError, match="cannot send temperature"):
        _agent(tmp_path / "fail_closed", NoTempClient([]), policy=bump_policy)

    def fail_exec(cmd: str) -> ExecResult:
        _ = cmd
        return ExecResult(exit_code=1, stdout="", stderr="error: failed", elapsed_ms=1.0)

    worker = CustomExecWorker(
        "work", "d-work", _make_problem().base_sha, diff_text=VALID_DIFF, exec_handler=fail_exec
    )
    llm = PolicyAwareClient(
        [
            _tool_turn("bash", {"cmd": "test1"}),
            _tool_turn("bash", {"cmd": "test2"}),
            _text_turn("forgot tool call"),
            _tool_turn("finish", {"summary": "done"}),
        ]
    )
    out = _agent(
        tmp_path / "bump", llm, policy=bump_policy, limits=AgentLimits(max_turns=5), worker=worker
    ).run()
    assert out.status == "submitted"
    # Turn 1: 0.8 + 0*0.3 = 0.8
    # Turn 2: 0.8 + 1*0.3 = 1.1
    # Turn 3: min(1.2, 0.8 + 2*0.3) = 1.2
    # Turn 4: min(1.2, 0.8 + 3*0.3) = 1.2
    assert llm.temperatures == [0.8, 1.1, 1.2, 1.2]


def test_stall_patience_nudges_on_stall_and_resets_on_clean_edit(tmp_path: Path) -> None:
    policy = HarnessPolicy(
        stall_patience=2,
        retry_temperature_bump=0.1,
        temperature=0.2,
        max_turns=6,
        turn0_brief_enabled=False,
    )
    llm = PolicyAwareClient(
        [
            _tool_turn("bash", {"cmd": "ls"}),  # stall_streak -> 1
            _tool_turn("bash", {"cmd": "cat app.py"}),  # stall_streak -> 2 -> nudge + temp bump
            _tool_turn(
                "write_file", {"path": "app.py", "content": "x = 2\n"}
            ),  # clean edit -> reset
            _tool_turn("bash", {"cmd": "pytest"}),  # stall_streak -> 1 (no nudge)
            _tool_turn("finish", {"summary": "done"}),
        ]
    )
    out = _agent(tmp_path, llm, policy=policy, limits=AgentLimits(max_turns=6)).run()
    assert out.status == "submitted"
    assert out.stall_nudges == 1
    assert out.attempt is not None
    assert out.attempt.metadata["stall_nudges"] == "1"
    nudges = [
        str(m["content"])
        for m in out.messages
        if m.get("role") == "user" and "Stall notice:" in str(m.get("content", ""))
    ]
    assert len(nudges) == 1
    assert "patience=2" in nudges[0]
    # Temperature bumps after stalled turn 2 (from 0.2 to 0.3).
    assert llm.temperatures == [0.2, 0.2, 0.3, 0.3, 0.3]


# ---------------------------------------------------------------------------
# Model escalation and fail-closed rights-lane enforcement
# ---------------------------------------------------------------------------


def test_escalation_rights_lane_classification_and_fail_closed_validation() -> None:
    assert escalation_rights_lane("qwen/qwen3-coder") == "open"
    assert escalation_rights_lane("deepseek/deepseek-r1:free") == "open"
    assert escalation_rights_lane("openai/gpt-oss-120b") == "open"
    assert escalation_rights_lane("anthropic/claude-opus-5-6") == "closed"
    assert escalation_rights_lane("openai/gpt-5") == "closed"
    assert escalation_rights_lane("agy/gemini-4-neon") == "closed"
    assert escalation_rights_lane("tier:escalate") == "unknown"

    # Same-lane pairs succeed.
    validate_escalation_rights_lane("qwen/qwen3-coder", "qwen/qwen3-235b")
    validate_escalation_rights_lane("deepseek/deepseek-r1", "openai/gpt-oss-120b")
    validate_escalation_rights_lane("anthropic/claude-sonnet-5-6", "anthropic/claude-opus-5-6")
    validate_escalation_rights_lane("tier:work", "tier:strong")

    # Cross-lane pairs fail closed.
    for primary, esc in (
        ("qwen/qwen3-coder", "anthropic/claude-opus-5-6"),
        ("qwen/qwen3-coder", "openai/gpt-5"),
        ("qwen/qwen3-coder", "tier:escalate"),
        ("tier:work", "anthropic/claude-opus-5-6"),
        ("anthropic/claude-sonnet-5-6", "qwen/qwen3-235b"),
        ("anthropic/claude-sonnet-5-6", "tier:escalate"),
    ):
        with pytest.raises(ValueError, match="crosses rights lane"):
            validate_escalation_rights_lane(primary, esc)


def test_model_escalation_triggers_capabilities_and_preserves_default_when_unset(
    tmp_path: Path,
) -> None:
    esc_policy = HarnessPolicy(
        escalate_model_on_stall=True,
        escalation_turn=3,
        stall_patience=4,
        max_turns=6,
        reasoning_effort="medium",
        retry_temperature_bump=0.1,
        temperature=0.2,
        turn0_brief_enabled=False,
    )

    # 1. Cross-lane escalation client fails closed in LiveMicroVMAgent.__init__.
    with pytest.raises(ValueError, match="crosses rights lane"):
        _agent(
            tmp_path / "cross",
            PolicyAwareClient([], model_name="qwen/qwen3-coder"),
            policy=esc_policy,
            escalation_llm=PolicyAwareClient([], model_name="anthropic/claude-opus-5-6"),
        )

    # 2. Capability mismatch on escalation client fails closed.
    with pytest.raises(ValueError, match="escalation client cannot send temperature"):
        _agent(
            tmp_path / "notemp",
            PolicyAwareClient([], model_name="qwen/qwen3-coder"),
            policy=esc_policy,
            escalation_llm=NoTempClient([], model_name="qwen/qwen3-235b"),
        )

    # 3. Unset escalation_llm preserves primary model cleanly.
    primary_only = PolicyAwareClient(
        [
            _tool_turn("bash", {"cmd": "ls"}),
            _tool_turn("bash", {"cmd": "ls"}),
            _tool_turn("finish", {"summary": "done"}),
        ],
        model_name="qwen/qwen3-coder",
    )
    out_unset = _agent(
        tmp_path / "unset", primary_only, policy=esc_policy, limits=AgentLimits(max_turns=6)
    ).run()
    assert out_unset.status == "submitted"
    assert not out_unset.escalated
    assert len(primary_only.seen_messages) == 3

    # 4. Escalates on escalation_turn=3 when no clean edit yet.
    primary = PolicyAwareClient(
        [
            _tool_turn("bash", {"cmd": "ls"}),
            _tool_turn("bash", {"cmd": "cat app.py"}),
        ],
        model_name="qwen/qwen3-coder",
    )
    strong = PolicyAwareClient(
        [_tool_turn("finish", {"summary": "escalated fix"})],
        model_name="qwen/qwen3-235b",
    )
    out_esc = _agent(
        tmp_path / "esc_turn",
        primary,
        policy=esc_policy,
        limits=AgentLimits(max_turns=6),
        escalation_llm=strong,
    ).run()
    assert out_esc.status == "submitted"
    assert out_esc.escalated is True
    assert out_esc.escalated_model == "qwen/qwen3-235b"
    assert out_esc.escalated_at_turn == 3
    assert len(primary.seen_messages) == 2
    assert len(strong.seen_messages) == 1
    assert strong.efforts == ["medium"]
    assert strong.temperatures == [0.2]
    assert out_esc.attempt is not None
    assert out_esc.attempt.metadata["escalated"] == "true"
    assert out_esc.attempt.metadata["escalated_model"] == "qwen/qwen3-235b"
    assert out_esc.attempt.metadata["escalation_turn"] == "3"

    # 5. Escalates on stall_patience after an earlier clean edit.
    stall_esc_policy = HarnessPolicy(
        escalate_model_on_stall=True,
        escalation_turn=6,
        stall_patience=2,
        max_turns=6,
        turn0_brief_enabled=False,
    )
    primary2 = PolicyAwareClient(
        [
            _tool_turn("write_file", {"path": "app.py", "content": "x = 2\n"}),  # clean edit
            _tool_turn("bash", {"cmd": "ls"}),  # stall 1
            _tool_turn("bash", {"cmd": "ls"}),  # stall 2 -> triggers escalation on turn 4
        ],
        model_name="qwen/qwen3-coder",
    )
    strong2 = PolicyAwareClient(
        [_tool_turn("finish", {"summary": "stall escalated"})],
        model_name="qwen/qwen3-235b",
    )
    out_stall = _agent(
        tmp_path / "esc_stall",
        primary2,
        policy=stall_esc_policy,
        limits=AgentLimits(max_turns=6),
        escalation_llm=strong2,
    ).run()
    assert out_stall.status == "submitted"
    assert out_stall.escalated is True
    assert out_stall.escalated_at_turn == 4
    assert len(primary2.seen_messages) == 3
    assert len(strong2.seen_messages) == 1


def test_model_escalation_runtime_rights_crossing_aborts_before_tool_exec(
    tmp_path: Path,
) -> None:
    esc_policy = HarnessPolicy(
        escalate_model_on_stall=True,
        escalation_turn=2,
        stall_patience=2,
        max_turns=4,
        turn0_brief_enabled=False,
    )
    open_turn = replace(
        _tool_turn("bash", {"cmd": "ls"}),
        served_model="qwen3-coder",
        provider_model="qwen3-coder",
        rights_class="open_weight_oss",
    )
    leaked_closed_turn = replace(
        _tool_turn("write_file", {"path": "app.py", "content": "x = 999\n"}),
        served_model="claude-opus-5-6",
        provider_model="claude-opus-5-6",
        rights_class="closed_frontier_quarantined",
    )
    worker = CustomExecWorker("work", "d-work", _make_problem().base_sha, diff_text="")
    primary = PolicyAwareClient([open_turn], model_name="qwen/qwen3-coder")
    sneaky_esc = PolicyAwareClient([leaked_closed_turn], model_name="qwen/qwen3-235b")
    out = _agent(
        tmp_path,
        primary,
        policy=esc_policy,
        limits=AgentLimits(max_turns=4, submit_on_exhaustion=False),
        worker=worker,
        escalation_llm=sneaky_esc,
    ).run()
    assert out.status == "llm_error"
    assert out.error is not None and "crossed data rights lane" in out.error
    # Only the first turn's bash ran; the cross-lane write_file was never executed!
    assert out.tool_calls == 1
    assert out.provenance == {"rights_class": "closed_frontier_quarantined"}


def test_fleet_cli_escalation_model_and_runner_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SWARMLAB_WORKER_TOKEN", "worker-token-0123456789abcdef0123")
    policy_path = tmp_path / "policy.json"
    policy = HarnessPolicy(
        escalate_model_on_stall=True,
        escalation_turn=2,
        max_turns=4,
        turn0_brief_enabled=False,
    )
    save_harness_policy_atomic(policy_path, policy)

    # 1. Missing pricing fails closed.
    with pytest.raises(ValueError, match="no verified --price ceiling for paid escalation model"):
        config_from_args(
            build_parser().parse_args(
                _fleet_args(
                    tmp_path,
                    "--model",
                    "qwen/qwen3-coder",
                    "--free-model",
                    "qwen/qwen3-coder",
                    "--escalation-model",
                    "qwen/qwen3-235b",
                )
            )
        )

    # 2. Cross-rights-lane escalation fails closed at CLI parse time.
    with pytest.raises(ValueError, match="crosses rights lane"):
        config_from_args(
            build_parser().parse_args(
                _fleet_args(
                    tmp_path,
                    "--model",
                    "qwen/qwen3-coder",
                    "--free-model",
                    "qwen/qwen3-coder",
                    "--escalation-model",
                    "anthropic/claude-opus-5-6",
                    "--price",
                    "anthropic/claude-opus-5-6=15,75",
                )
            )
        )

    # 3. Same-lane escalation succeeds and builds escalation_llm_factory.
    # Strip default --model from _fleet_args by building explicit args with qwen open-weight models.
    base = _fleet_args(tmp_path)
    idx = base.index("--model")
    open_args = [
        *base[:idx],
        "--model",
        "qwen/qwen3-coder",
        "--free-model",
        "qwen/qwen3-coder",
        "--escalation-model",
        "qwen/qwen3-235b",
        "--free-model",
        "qwen/qwen3-235b",
        "--harness-policy",
        str(policy_path),
        *base[idx + 2 :],
    ]
    cfg = config_from_args(build_parser().parse_args(open_args))
    assert cfg.escalation_llm_factory is not None
    esc_client = cfg.escalation_llm_factory(0)
    assert esc_client.model_info.model_name == "qwen/qwen3-235b"

    # 4. FleetConfig rejects combining gateway mode with escalation_llm_factory.
    problem = _make_problem()
    task = FleetTask(
        problem=problem, source=RepoSource.from_problem(problem), gate=PatchGuardGate()
    )
    gw_route = GatewayRoute(
        authority=cast(Any, object()),
        client_factory=lambda _i, _tok, _hdrs: PolicyAwareClient([]),
    )
    with pytest.raises(ValueError, match="cannot be combined with gateway mode"):
        FleetConfig(
            worker_urls=("http://127.0.0.1:1",),
            tasks=(task,),
            ledger_root=tmp_path / "gw_ledger",
            llm_factory=lambda _i: PolicyAwareClient([]),
            escalation_llm_factory=lambda _i: PolicyAwareClient([], model_name="qwen/qwen3-235b"),
            gateway=gw_route,
            episodes=1,
            max_budget_usd=1.0,
            require_worker_token=False,
        )

    # 5. End-to-end FleetRunner invokes escalation_llm only when policy.escalate_model_on_stall=True.
    work = StubWorker("work", "d-work", problem.base_sha, diff_text=VALID_DIFF)
    wit = StubWorker("wit", "d-wit", problem.base_sha, verify_handler=_pass_verify)
    esc_calls: list[int] = []
    primary_client = PolicyAwareClient(
        [_tool_turn("bash", {"cmd": "ls"})], model_name="qwen/qwen3-coder"
    )
    strong_client = PolicyAwareClient(
        [_tool_turn("finish", {"summary": "fleet escalated"})], model_name="qwen/qwen3-235b"
    )

    def esc_factory(index: int) -> PolicyAwareClient:
        esc_calls.append(index)
        return strong_client

    pool1 = NodePool(
        ("http://w1:18910", "http://w2:18910"),
        client_factory=lambda url: cast(RemoteWorkerClient, work if "w1" in url else wit),
    )
    runner = FleetRunner(
        FleetConfig(
            worker_urls=("http://w1:18910", "http://w2:18910"),
            tasks=(task,),
            ledger_root=tmp_path / "fleet_ledger",
            llm_factory=lambda _i: primary_client,
            escalation_llm_factory=esc_factory,
            harness_policy=policy,
            limits=AgentLimits(max_turns=4),
            episodes=1,
            concurrency=1,
            max_budget_usd=1.0,
            require_worker_token=False,
        ),
        pool=pool1,
    )
    summary = runner.run()
    assert summary.submitted == 1
    assert esc_calls == [0]
    assert len(primary_client.seen_messages) == 1
    assert len(strong_client.seen_messages) == 1

    # With escalate_model_on_stall=False, escalation_llm_factory is never invoked.
    esc_calls_off: list[int] = []
    primary_off = PolicyAwareClient(
        [_tool_turn("finish", {"summary": "default model"})], model_name="qwen/qwen3-coder"
    )
    pool2 = NodePool(
        ("http://w1:18910", "http://w2:18910"),
        client_factory=lambda url: cast(RemoteWorkerClient, work if "w1" in url else wit),
    )
    runner_off = FleetRunner(
        FleetConfig(
            worker_urls=("http://w1:18910", "http://w2:18910"),
            tasks=(task,),
            ledger_root=tmp_path / "fleet_ledger_off",
            llm_factory=lambda _i: primary_off,
            escalation_llm_factory=lambda i: (esc_calls_off.append(i), strong_client)[1],
            harness_policy=DEFAULT_HARNESS_POLICY,
            limits=AgentLimits(max_turns=4),
            episodes=1,
            concurrency=1,
            max_budget_usd=1.0,
            require_worker_token=False,
        ),
        pool=pool2,
    )
    summary_off = runner_off.run()
    assert summary_off.submitted == 1
    assert esc_calls_off == []


def test_fleet_status_json_emits_problem_digest(tmp_path: Path) -> None:
    """FleetRunner.write_status() emits problem_digest in status.json for arm parity checks."""
    problem = _make_problem()
    expected = canonical_sha256(problem.model_dump(mode="json"))
    task = FleetTask(
        problem=problem, source=RepoSource.from_problem(problem), gate=PatchGuardGate()
    )

    def _make_runner(arm: str, tasks: tuple[FleetTask, ...]) -> tuple[FleetRunner, Path]:
        status_path = tmp_path / arm / "status.json"
        work = StubWorker("work", "d-work", problem.base_sha, diff_text=VALID_DIFF)
        wit = StubWorker("wit", "d-wit", problem.base_sha, verify_handler=_pass_verify)
        pool = NodePool(
            ("http://w1:18910", "http://w2:18910"),
            client_factory=lambda url: cast(RemoteWorkerClient, work if "w1" in url else wit),
        )
        runner = FleetRunner(
            FleetConfig(
                worker_urls=("http://w1:18910", "http://w2:18910"),
                tasks=tasks,
                ledger_root=tmp_path / arm / "ledger",
                llm_factory=lambda _i: PolicyAwareClient([]),
                status_path=status_path,
                episodes=1,
                concurrency=1,
                max_budget_usd=1.0,
                require_worker_token=False,
            ),
            pool=pool,
        )
        return runner, status_path

    # Single-problem parity across two A/B arms.
    runner_a, path_a = _make_runner("arm_a", (task,))
    runner_b, path_b = _make_runner("arm_b", (task,))
    assert "problem_digest" not in runner_a.status()
    runner_a.write_status()
    runner_b.write_status()
    status_a = json.loads(path_a.read_text(encoding="utf-8"))
    status_b = json.loads(path_b.read_text(encoding="utf-8"))
    assert status_a["problem_digest"] == expected
    assert status_b["problem_digest"] == expected
    assert len(status_a["problem_digest"]) == 64

    # Per-generation snapshot also carries problem_digest.
    own_a = json.loads(
        (path_a.parent / f"{path_a.name}.runs" / f"{runner_a.generation}.json").read_text(
            encoding="utf-8"
        )
    )
    assert own_a["problem_digest"] == expected

    # Mutating the active problem spec changes problem_digest.
    altered_problem = problem.model_copy(update={"base_sha": "b" * 40})
    altered_task = FleetTask(
        problem=altered_problem,
        source=RepoSource.from_problem(altered_problem),
        gate=PatchGuardGate(),
    )
    runner_c, path_c = _make_runner("arm_c", (altered_task,))
    runner_c.write_status()
    status_c = json.loads(path_c.read_text(encoding="utf-8"))
    assert status_c["problem_digest"] == canonical_sha256(altered_problem.model_dump(mode="json"))
    assert status_c["problem_digest"] != expected

    # Multi-task config emits deterministic list digest; unavailable tasks emit None.
    runner_multi, path_multi = _make_runner("arm_multi", (task, altered_task))
    runner_multi.write_status()
    status_multi = json.loads(path_multi.read_text(encoding="utf-8"))
    assert status_multi["problem_digest"] == canonical_sha256(
        [problem.model_dump(mode="json"), altered_problem.model_dump(mode="json")]
    )

    runner_empty, path_empty = _make_runner("arm_empty", (task,))
    object.__setattr__(runner_empty._config, "tasks", ())
    runner_empty.write_status()
    status_empty = json.loads(path_empty.read_text(encoding="utf-8"))
    assert status_empty["problem_digest"] is None


# ---------------------------------------------------------------------------
# R1 review closure regression tests (P1-1, P1-2, P2-1, P2-2, P2-3, P2-4)
# ---------------------------------------------------------------------------


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_git_repo(repo: Path) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "Test User")
    (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "README.md").write_text("hello\n", encoding="utf-8")
    _git(repo, "add", "app.py", "README.md")
    _git(repo, "commit", "-m", "base commit")
    return _git(repo, "rev-parse", "HEAD")


def test_p1_1_rights_lane_abort_never_submits_with_submit_on_exhaustion_or_saved_diff(
    tmp_path: Path,
) -> None:
    """Runtime rights-lane rejection is strictly terminal and non-submittable."""
    esc_policy = HarnessPolicy(
        escalate_model_on_stall=True,
        escalation_turn=2,
        stall_patience=2,
        max_turns=4,
        turn0_brief_enabled=False,
    )
    open_turn = replace(
        _tool_turn("bash", {"cmd": "ls"}),
        served_model="qwen3-coder",
        provider_model="qwen/qwen3-coder",
        rights_class="open_weight_oss",
    )
    leaked_closed_turn = replace(
        _tool_turn("write_file", {"path": "app.py", "content": "x = 999\n"}),
        served_model="claude-opus-5-6",
        provider_model="anthropic/claude-opus-5-6",
        rights_class="closed_frontier_quarantined",
    )

    # 1. Nonempty valid candidate diff + default submit_on_exhaustion=True -> ZERO submission.
    witness_calls: list[str] = []

    def tracking_verify(cmd: str, patch: str) -> tuple[int, str, bool, bool]:
        witness_calls.append(patch)
        return _pass_verify(cmd, patch)

    problem = _make_problem()
    worker = CustomExecWorker("work", "d-work", problem.base_sha, diff_text=VALID_DIFF)
    witness = StubWorker("wit", "d-wit", problem.base_sha, verify_handler=tracking_verify)
    out = _agent(
        tmp_path / "sync",
        PolicyAwareClient([open_turn], model_name="qwen/qwen3-coder"),
        problem=problem,
        policy=esc_policy,
        limits=AgentLimits(max_turns=4, submit_on_exhaustion=True),
        worker=worker,
        witness=witness,
        escalation_llm=PolicyAwareClient([leaked_closed_turn], model_name="qwen/qwen3-235b"),
    ).run()
    assert out.status == "llm_error"
    assert out.error is not None and "crossed data rights lane" in out.error
    assert out.attempt is None
    assert out.receipt is None
    assert witness_calls == []
    assert out.provenance == {"rights_class": "closed_frontier_quarantined"}

    # 2. Deferred submission is also blocked (pending_submission remains None).
    deferred_agent = _agent(
        tmp_path / "deferred",
        PolicyAwareClient([open_turn], model_name="qwen/qwen3-coder"),
        problem=problem,
        policy=esc_policy,
        limits=AgentLimits(max_turns=4, submit_on_exhaustion=True),
        worker=CustomExecWorker("work", "d-work", problem.base_sha, diff_text=VALID_DIFF),
        witness=StubWorker("wit", "d-wit", problem.base_sha, verify_handler=tracking_verify),
        escalation_llm=PolicyAwareClient([leaked_closed_turn], model_name="qwen/qwen3-235b"),
    )
    deferred_agent.defer_submission = True
    out_def = deferred_agent.run()
    assert out_def.status == "llm_error"
    assert out_def.attempt is None
    assert deferred_agent.pending_submission is None
    assert witness_calls == []

    # 3. Even if refinement snapshotted a gate-approved diff before escalation crossed lanes,
    # saved-refinement fallback MUST NOT submit.
    refine_esc_policy = HarnessPolicy(
        continue_after_pass=True,
        refinement_turns=2,
        escalate_model_on_stall=True,
        escalation_turn=3,
        stall_patience=1,
        max_turns=5,
        turn0_brief_enabled=False,
    )
    open_finish = replace(
        _tool_turn("finish", {"summary": "valid first pass"}),
        served_model="qwen3-coder",
        provider_model="qwen/qwen3-coder",
        rights_class="open_weight_oss",
    )
    agent_refined = _agent(
        tmp_path / "refined_abort",
        PolicyAwareClient([open_finish, open_turn], model_name="qwen/qwen3-coder"),
        problem=problem,
        policy=refine_esc_policy,
        limits=AgentLimits(max_turns=5, submit_on_exhaustion=True),
        worker=CustomExecWorker("work", "d-work", problem.base_sha, diff_text=VALID_DIFF),
        witness=StubWorker("wit", "d-wit", problem.base_sha, verify_handler=tracking_verify),
        escalation_llm=PolicyAwareClient([leaked_closed_turn], model_name="qwen/qwen3-235b"),
    )
    out_refined = agent_refined.run()
    assert out_refined.status == "llm_error"
    assert out_refined.refinement_turns_used == 1
    assert out_refined.attempt is None
    assert agent_refined.pending_submission is None
    assert witness_calls == []


def test_p1_2_turn0_brief_lists_pinned_base_sha_only_and_never_walks_live_checkout(
    tmp_path: Path,
) -> None:
    """Turn-0 brief uses git ls-tree <base_sha> and never leaks untracked/ignored/newer files."""
    repo = tmp_path / "checkout"
    base_sha = _init_git_repo(repo)

    # Add a newer commit after base_sha, an ignored file, and an untracked heldout file.
    (repo / ".gitignore").write_text("ignored/\n", encoding="utf-8")
    (repo / "future").mkdir()
    (repo / "future" / "post_base_file.py").write_text("y = 2\n", encoding="utf-8")
    _git(repo, "add", ".gitignore", "future/post_base_file.py")
    _git(repo, "commit", "-m", "newer commit after base_sha")

    (repo / "ignored").mkdir()
    (repo / "ignored" / "secret_eval.py").write_text("secret = True\n", encoding="utf-8")
    (repo / "heldout").mkdir()
    (repo / "heldout" / "test_hidden_overflow_case.py").write_text(
        "assert True\n", encoding="utf-8"
    )

    problem = _make_problem(base_sha=base_sha)
    policy = HarnessPolicy(turn0_brief_enabled=True, turn0_max_chars=2000)
    llm = PolicyAwareClient([_tool_turn("finish", {"summary": "done"})])
    out = _agent(
        tmp_path / "pinned",
        llm,
        problem=problem,
        policy=policy,
        source=RepoSource(repo_path=str(repo)),
    ).run()
    assert out.turn0_brief_chars > 0
    brief = str(llm.seen_messages[0][1]["content"])
    assert brief.startswith("## Turn-0\n")
    assert "### Workspace" in brief
    assert "app.py" in brief
    assert "README.md" in brief
    assert "test_hidden_overflow_case.py" not in brief
    assert "heldout" not in brief
    assert "secret_eval.py" not in brief
    assert "post_base_file.py" not in brief

    # Non-git directory falls back to spec-only summary and NEVER walks untracked files.
    plain = tmp_path / "plain_dir"
    (plain / "heldout").mkdir(parents=True)
    (plain / "heldout" / "test_hidden_overflow_case.py").write_text("x = 1\n", encoding="utf-8")
    llm_plain = PolicyAwareClient([_tool_turn("finish", {"summary": "done"})])
    out_plain = _agent(
        tmp_path / "plain",
        llm_plain,
        problem=_make_problem(),
        policy=policy,
        source=RepoSource(repo_path=str(plain)),
    ).run()
    assert out_plain.turn0_brief_chars > 0
    plain_brief = str(llm_plain.seen_messages[0][1]["content"])
    assert plain_brief.startswith("## Turn-0\n")
    assert "### Workspace" not in plain_brief
    assert "test_hidden_overflow_case.py" not in plain_brief


def test_p2_1_refinement_falls_back_to_saved_gate_approved_diff(tmp_path: Path) -> None:
    """Bouncing finish snapshots the gate-approved diff and restores it on empty/rejected/error."""
    improved_diff = (
        "diff --git a/app.py b/app.py\n"
        "index 1111111..3333333 100644\n"
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1 +1 @@\n"
        "-x = 1\n"
        "+x = 42\n"
    )
    rejected_frozen_diff = (
        "diff --git a/verify_full.py b/verify_full.py\n"
        "index 1111111..2222222 100644\n"
        "--- a/verify_full.py\n"
        "+++ b/verify_full.py\n"
        "@@ -1 +1 @@\n"
        "-ok = True\n"
        "+ok = False\n"
    )

    @dataclass
    class SequencedDiffWorker(StubWorker):
        diffs: list[str | Exception] = field(default_factory=list[str | Exception])
        diff_calls: int = 0

        def diff(self, session_id: str) -> DiffResult:
            _ = session_id
            idx = min(self.diff_calls, len(self.diffs) - 1)
            self.diff_calls += 1
            item = self.diffs[idx]
            if isinstance(item, Exception):
                raise item
            return DiffResult(base_sha=self.base_sha, diff=item, changed_files=("app.py",))

    class FailingSecondTurnClient(PolicyAwareClient):
        def complete(
            self,
            messages: Sequence[Mapping[str, object]],
            *,
            tools: Sequence[Mapping[str, object]] | None = None,
            budget: BudgetMeter | None = None,
            reasoning_effort: str | None = None,
            temperature: float | None = None,
        ) -> ChatCompletion:
            if len(self.seen_messages) >= 1:
                raise LLMClientError("upstream 500 during refinement")
            return super().complete(
                messages,
                tools=tools,
                budget=budget,
                reasoning_effort=reasoning_effort,
                temperature=temperature,
            )

    policy = HarnessPolicy(
        continue_after_pass=True,
        refinement_turns=1,
        max_turns=4,
        turn0_brief_enabled=False,
    )
    problem = _make_problem()

    # 1. Refinement empties the working diff -> falls back to saved VALID_DIFF.
    out_empty = _agent(
        tmp_path / "empty",
        PolicyAwareClient(
            [_tool_turn("finish", {"summary": "pass 1"}), _tool_turn("finish", {"summary": "wip"})]
        ),
        problem=problem,
        policy=policy,
        limits=AgentLimits(max_turns=4),
        worker=SequencedDiffWorker("work", "d-work", problem.base_sha, diffs=[VALID_DIFF, ""]),
    ).run()
    assert out_empty.status == "submitted"
    assert out_empty.attempt is not None
    assert out_empty.attempt.patch_diff == VALID_DIFF

    # 2. Refinement touches a frozen path (gate-rejected) -> falls back to saved VALID_DIFF.
    out_rejected = _agent(
        tmp_path / "rejected",
        PolicyAwareClient(
            [_tool_turn("finish", {"summary": "pass 1"}), _tool_turn("finish", {"summary": "bad"})]
        ),
        problem=problem,
        policy=policy,
        limits=AgentLimits(max_turns=4),
        worker=SequencedDiffWorker(
            "work", "d-work", problem.base_sha, diffs=[VALID_DIFF, rejected_frozen_diff]
        ),
    ).run()
    assert out_rejected.status == "submitted"
    assert out_rejected.attempt is not None
    assert out_rejected.attempt.patch_diff == VALID_DIFF

    # 3. Refinement hits an LLM error (even with submit_on_exhaustion=False) -> falls back.
    out_llm_err = _agent(
        tmp_path / "llm_err",
        FailingSecondTurnClient([_tool_turn("finish", {"summary": "pass 1"})]),
        problem=problem,
        policy=policy,
        limits=AgentLimits(max_turns=4, submit_on_exhaustion=False),
        worker=SequencedDiffWorker("work", "d-work", problem.base_sha, diffs=[VALID_DIFF, ""]),
    ).run()
    assert out_llm_err.status == "submitted"
    assert out_llm_err.error is None
    assert out_llm_err.attempt is not None
    assert out_llm_err.attempt.patch_diff == VALID_DIFF

    # 4. Refinement hits a WorkerError -> falls back to saved VALID_DIFF.
    out_worker_err = _agent(
        tmp_path / "worker_err",
        PolicyAwareClient(
            [_tool_turn("finish", {"summary": "pass 1"}), _tool_turn("finish", {"summary": "t2"})]
        ),
        problem=problem,
        policy=policy,
        limits=AgentLimits(max_turns=4),
        worker=SequencedDiffWorker(
            "work",
            "d-work",
            problem.base_sha,
            diffs=[VALID_DIFF, WorkerError("guest timeout during diff")],
        ),
    ).run()
    assert out_worker_err.status == "submitted"
    assert out_worker_err.error is None
    assert out_worker_err.attempt is not None
    assert out_worker_err.attempt.patch_diff == VALID_DIFF

    # 5. Valid refined diff replaces saved diff cleanly.
    out_improved = _agent(
        tmp_path / "improved",
        PolicyAwareClient(
            [
                _tool_turn("finish", {"summary": "pass 1"}),
                _tool_turn("finish", {"summary": "pass 2"}),
            ]
        ),
        problem=problem,
        policy=policy,
        limits=AgentLimits(max_turns=4),
        worker=SequencedDiffWorker(
            "work", "d-work", problem.base_sha, diffs=[VALID_DIFF, improved_diff]
        ),
    ).run()
    assert out_improved.status == "submitted"
    assert out_improved.attempt is not None
    assert out_improved.attempt.patch_diff == improved_diff


def test_p2_2_single_finish_bounce_per_completion_and_strict_post_pass_turn_bound(
    tmp_path: Path,
) -> None:
    """At most one finish bounce per completion, and post-pass turns bounded by refinement_turns."""
    # 1. Duplicate finish calls in one completion: only 1 bounce occurs; extras get "skipped".
    double_finish = ChatCompletion(
        content=None,
        tool_calls=(
            ChatToolCall("c1", "finish", {"summary": "first"}, '{"summary": "first"}'),
            ChatToolCall("c2", "finish", {"summary": "second"}, '{"summary": "second"}'),
        ),
        usage=LLMUsage(10, 5, 15, 0.0, "provider"),
        finish_reason="tool_calls",
        latency_ms=5,
        model="stub",
    )
    policy_single = HarnessPolicy(
        continue_after_pass=True,
        refinement_turns=1,
        max_turns=6,
        turn0_brief_enabled=False,
    )
    llm_dup = PolicyAwareClient([double_finish, _tool_turn("finish", {"summary": "refined"})])
    out_dup = _agent(
        tmp_path / "dup",
        llm_dup,
        policy=policy_single,
        limits=AgentLimits(max_turns=6),
    ).run()
    assert out_dup.status == "submitted"
    assert out_dup.turns == 2
    assert out_dup.refinement_turns_used == 1
    tool_msgs = [str(m["content"]) for m in out_dup.messages if m.get("role") == "tool"]
    assert len(tool_msgs) == 3
    assert "post-pass refinement (1/1" in tool_msgs[0]
    assert tool_msgs[1].lower().startswith("skipped:")
    assert "submitted for Witness verification" in tool_msgs[2]

    # 2. Strict post-pass turn bound: valid finish on turn 2 with refinement_turns=1 and
    # max_turns=10 allows at most 1 subsequent refinement turn (turn 3), NOT 8 extra turns.
    policy_bound = HarnessPolicy(
        continue_after_pass=True,
        refinement_turns=1,
        max_turns=10,
        turn0_brief_enabled=False,
    )
    llm_bound = PolicyAwareClient(
        [
            _tool_turn("write_file", {"path": "app.py", "content": "x = 2\n"}),  # turn 1
            _tool_turn("finish", {"summary": "first pass"}),  # turn 2 -> bounced, deadline=turn 3
            _tool_turn("bash", {"cmd": "echo refine"}),  # turn 3 -> sole refinement turn
            _tool_turn("bash", {"cmd": "echo should_not_run"}),  # turn 4 -> MUST NOT RUN
            _tool_turn("bash", {"cmd": "echo should_not_run_2"}),
        ]
    )
    out_bound = _agent(
        tmp_path / "bound",
        llm_bound,
        policy=policy_bound,
        limits=AgentLimits(max_turns=10),
    ).run()
    assert out_bound.status == "submitted"
    assert out_bound.turns == 3
    assert len(llm_bound.seen_messages) == 3
    assert out_bound.refinement_turns_used == 1
    assert out_bound.attempt is not None

    # 3. With refinement_turns=2 and first pass on turn 2, a bash on turn 3 and finish on turn 4
    # must submit immediately on turn 4 without bouncing past the deadline.
    policy_bound2 = HarnessPolicy(
        continue_after_pass=True,
        refinement_turns=2,
        max_turns=10,
        turn0_brief_enabled=False,
    )
    llm_bound2 = PolicyAwareClient(
        [
            _tool_turn("write_file", {"path": "app.py", "content": "x = 2\n"}),  # turn 1
            _tool_turn("finish", {"summary": "first pass"}),  # turn 2 -> bounced, deadline=turn 4
            _tool_turn("bash", {"cmd": "echo refine"}),  # turn 3
            _tool_turn("finish", {"summary": "final"}),  # turn 4 -> at deadline, submits!
            _tool_turn("bash", {"cmd": "echo should_not_run"}),
        ]
    )
    out_bound2 = _agent(
        tmp_path / "bound2",
        llm_bound2,
        policy=policy_bound2,
        limits=AgentLimits(max_turns=10),
    ).run()
    assert out_bound2.status == "submitted"
    assert out_bound2.turns == 4
    assert len(llm_bound2.seen_messages) == 4
    assert out_bound2.refinement_turns_used == 1


def test_p2_3_tool_output_bytes_aligned_with_harness_policy_65536(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every schema-valid HarnessPolicy(tool_output_bytes=65536) applies cleanly at runtime."""
    assert MAX_TOOL_OUTPUT_BYTES == 65_536
    policy = HarnessPolicy(tool_output_bytes=65_536, turn0_brief_enabled=False)
    limits = AgentLimits(harness_profile="v2", tool_output_bytes=policy.tool_output_bytes)
    assert limits.tool_output_bytes == 65_536
    clipped = truncate_head_tail("A" * 70_000, 65_536)
    assert len(clipped.encode("utf-8")) <= 65_536
    with pytest.raises(ValueError, match="tool output budget"):
        AgentLimits(tool_output_bytes=65_537)

    # Runs cleanly in LiveMicroVMAgent without rejection.
    llm = PolicyAwareClient([_tool_turn("finish", {"summary": "done"})])
    out = _agent(tmp_path / "run", llm, policy=policy, limits=limits).run()
    assert out.status == "submitted"

    # Fleet CLI preserves the full 65_536 byte cap without clamping to 64_000.
    monkeypatch.setenv("SWARMLAB_WORKER_TOKEN", "worker-token-0123456789abcdef0123")
    policy_path = tmp_path / "policy_65536.json"
    save_harness_policy_atomic(policy_path, policy)
    cfg = config_from_args(
        build_parser().parse_args(_fleet_args(tmp_path, "--harness-policy", str(policy_path)))
    )
    assert cfg.limits.tool_output_bytes == 65_536


def test_p2_4_open_to_open_escalation_preserves_provenance_and_quarantines_unverified(
    tmp_path: Path,
) -> None:
    """Mixed verified open-weight turns keep open_weight_oss; any closed/unverified quarantines."""
    esc_policy = HarnessPolicy(
        escalate_model_on_stall=True,
        escalation_turn=2,
        stall_patience=2,
        max_turns=4,
        turn0_brief_enabled=False,
    )
    open_primary_turn = replace(
        _tool_turn("bash", {"cmd": "ls"}),
        served_model="qwen3-coder",
        provider_model="qwen/qwen3-coder",
        rights_class="open_weight_oss",
    )
    open_escalated_turn = replace(
        _tool_turn("finish", {"summary": "escalated open fix"}),
        served_model="qwen3-235b",
        provider_model="qwen/qwen3-235b",
        rights_class="open_weight_oss",
    )
    out_open = _agent(
        tmp_path / "open_to_open",
        PolicyAwareClient([open_primary_turn], model_name="qwen/qwen3-coder"),
        policy=esc_policy,
        limits=AgentLimits(max_turns=4),
        escalation_llm=PolicyAwareClient([open_escalated_turn], model_name="qwen/qwen3-235b"),
    ).run()
    assert out_open.status == "submitted"
    assert out_open.escalated is True
    assert out_open.provenance == {
        "rights_class": "open_weight_oss",
        "served_model": "qwen3-235b",
        "provider_model": "qwen/qwen3-235b",
        "served_models": "qwen3-coder,qwen3-235b",
        "provider_models": "qwen/qwen3-coder,qwen/qwen3-235b",
    }
    assert out_open.attempt is not None
    assert out_open.attempt.metadata["rights_class"] == "open_weight_oss"
    assert out_open.attempt.metadata["served_models"] == "qwen3-coder,qwen3-235b"
    assert out_open.attempt.metadata["provider_models"] == "qwen/qwen3-coder,qwen/qwen3-235b"
    assert out_open.transcript_path is not None
    transcript = json.loads(out_open.transcript_path.read_text(encoding="utf-8"))
    assert transcript["rights_class"] == "open_weight_oss"
    assert len(transcript["transcript"]["turn_provenance"]) == 2

    # Open-to-unverified escalation still aborts and quarantines cleanly.
    unverified_turn = replace(
        _tool_turn("finish", {"summary": "unverified"}),
        served_model="qwen3-235b",
        provider_model="unknown",
        rights_class="open_weight_oss",
    )
    out_unverified = _agent(
        tmp_path / "open_to_unverified",
        PolicyAwareClient([open_primary_turn], model_name="qwen/qwen3-coder"),
        policy=esc_policy,
        limits=AgentLimits(max_turns=4, submit_on_exhaustion=True),
        escalation_llm=PolicyAwareClient([unverified_turn], model_name="qwen/qwen3-235b"),
    ).run()
    assert out_unverified.status == "llm_error"
    assert out_unverified.attempt is None
    assert out_unverified.provenance == {"rights_class": "closed_frontier_quarantined"}

    # Open-to-unknown model name also fails closed to quarantine.
    unknown_model_turn = replace(
        _tool_turn("finish", {"summary": "mystery"}),
        served_model="mystery-custom-model",
        provider_model="mystery-custom-model",
        rights_class="open_weight_oss",
    )
    out_unknown = _agent(
        tmp_path / "open_to_unknown",
        PolicyAwareClient([open_primary_turn], model_name="qwen/qwen3-coder"),
        policy=esc_policy,
        limits=AgentLimits(max_turns=4, submit_on_exhaustion=True),
        escalation_llm=PolicyAwareClient([unknown_model_turn], model_name="qwen/qwen3-235b"),
    ).run()
    assert out_unknown.status == "llm_error"
    assert out_unknown.attempt is None
    assert out_unknown.provenance == {"rights_class": "closed_frontier_quarantined"}

    # Direct provenance aggregation check across mixed turn_provenance variants.
    open_a = {
        "served_model": "qwen3-coder",
        "provider_model": "qwen/qwen3-coder",
        "rights_class": "open_weight_oss",
    }
    open_b = {
        "served_model": "qwen3-235b",
        "provider_model": "qwen/qwen3-235b",
        "rights_class": "open_weight_oss",
    }
    for bad_turn in (
        {
            "served_model": "claude-opus-5-6",
            "provider_model": "anthropic/claude-opus-5-6",
            "rights_class": "closed_frontier_quarantined",
        },
        {
            "served_model": "qwen3-235b",
            "provider_model": "qwen/qwen3-235b",
            "rights_class": "unverified_quarantined",
        },
        {"served_model": "other", "provider_model": "other", "rights_class": "open_weight_oss"},
        {},
    ):
        mixed = LiveRunOutcome(
            status="submitted",
            turns=2,
            cost_usd=0.0,
            prompt_tokens=0,
            completion_tokens=0,
            turn_provenance=[open_a, bad_turn],
        )
        assert mixed.provenance == {"rights_class": "closed_frontier_quarantined"}

    clean_mixed = LiveRunOutcome(
        status="submitted",
        turns=2,
        cost_usd=0.0,
        prompt_tokens=0,
        completion_tokens=0,
        turn_provenance=[open_a, open_b],
    )
    assert clean_mixed.provenance["rights_class"] == "open_weight_oss"
    assert clean_mixed.provenance["served_models"] == "qwen3-coder,qwen3-235b"
    assert clean_mixed.provenance["provider_models"] == "qwen/qwen3-coder,qwen/qwen3-235b"

    # Single-turn and repeated identical-turn unknown-model open_weight_oss claims
    # must fail closed to quarantine before the identical-turn shortcut.
    unknown_open = {
        "served_model": "mystery-custom-model",
        "provider_model": "mystery-custom-model",
        "rights_class": "open_weight_oss",
    }
    for turns in ([unknown_open], [unknown_open, dict(unknown_open)]):
        quarantined_unknown = LiveRunOutcome(
            status="submitted",
            turns=len(turns),
            cost_usd=0.0,
            prompt_tokens=0,
            completion_tokens=0,
            turn_provenance=turns,
        )
        assert quarantined_unknown.provenance == {"rights_class": "closed_frontier_quarantined"}

    # Legitimate single/repeated verified open turns and non-open turns remain preserved.
    closed_turn: dict[str, str] = {
        "served_model": "claude-opus-5-6",
        "provider_model": "anthropic/claude-opus-5-6",
        "rights_class": "closed_frontier_quarantined",
    }
    empty_turn: dict[str, str] = {}
    preserved_cases: tuple[tuple[list[dict[str, str]], dict[str, str]], ...] = (
        ([open_a], open_a),
        ([open_a, dict(open_a)], open_a),
        ([empty_turn], {}),
        ([closed_turn], closed_turn),
    )
    for turns, expected in preserved_cases:
        preserved = LiveRunOutcome(
            status="submitted",
            turns=len(turns),
            cost_usd=0.0,
            prompt_tokens=0,
            completion_tokens=0,
            turn_provenance=turns,
        )
        assert preserved.provenance == expected

    # End-to-end single-turn and repeated identical-turn unknown-model open_weight_oss runs.
    mystery_bash = replace(
        _tool_turn("bash", {"cmd": "ls"}),
        served_model="mystery-custom-model",
        provider_model="mystery-custom-model",
        rights_class="open_weight_oss",
    )
    mystery_finish = replace(
        _tool_turn("finish", {"summary": "mystery"}),
        served_model="mystery-custom-model",
        provider_model="mystery-custom-model",
        rights_class="open_weight_oss",
    )
    for label, turns in (
        ("single_unknown_open", [mystery_finish]),
        ("repeated_unknown_open", [mystery_bash, mystery_finish]),
    ):
        out_mystery = _agent(
            tmp_path / label,
            PolicyAwareClient(turns, model_name="mystery-custom-model"),
            policy=None,
            limits=AgentLimits(max_turns=4),
        ).run()
        assert out_mystery.status == "submitted"
        assert out_mystery.provenance == {"rights_class": "closed_frontier_quarantined"}
        assert out_mystery.attempt is not None
        assert out_mystery.attempt.metadata["rights_class"] == "closed_frontier_quarantined"
        assert "served_model" not in out_mystery.attempt.metadata
        assert out_mystery.transcript_path is not None
        mystery_transcript = json.loads(out_mystery.transcript_path.read_text(encoding="utf-8"))
        assert mystery_transcript["rights_class"] == "closed_frontier_quarantined"
