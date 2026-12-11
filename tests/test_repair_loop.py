"""Tests for bounded K-turn verifier-in-the-loop repair and wall-clock deadlines."""

from __future__ import annotations

import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from swarmlab.adapters import (
    build_dafny_anti_vacuity_config,
    build_dafny_problem_spec,
    get_dafny_repair_task,
    materialize_dafny_task_repo,
    render_dafny_unified_diff,
)
from swarmlab.contracts import (
    Attempt,
    BoardTask,
    EvidenceLevel,
    LedgerStore,
    MetricDirection,
    ModelInfo,
    ProblemSpec,
    SandboxKind,
    ToolStep,
    Verdict,
    VerificationReceipt,
    VerifierSpec,
    compute_frontier,
    compute_receipt_id,
    sha256_text,
)
from swarmlab.harness import ModelProposal, ResearchLoop, ScriptedAdapter
from swarmlab.sandbox import LocalProcessBackend, verify_attempt


class _RecordingAdapter:
    """Adapter wrapper that records every frontier_context passed into propose()."""

    def __init__(self, inner: ScriptedAdapter) -> None:
        self._inner = inner
        self.contexts: list[str] = []

    @property
    def model_info(self) -> ModelInfo:
        return self._inner.model_info

    def propose(
        self,
        problem: ProblemSpec,
        frontier_context: str,
        task: BoardTask | None = None,
    ) -> ModelProposal:
        self.contexts.append(frontier_context)
        return self._inner.propose(problem, frontier_context, task)


_TEST_MODEL = ModelInfo(family="test", model_name="scripted-v1", inference_mode="unknown")


def _proposal(hypothesis: str, patch_diff: str, step_name: str = "propose") -> ModelProposal:
    return ModelProposal(
        hypothesis=hypothesis,
        patch_diff=patch_diff,
        steps=(
            ToolStep(
                step_index=0,
                tool_name=step_name,
                input_summary=hypothesis,
                output_summary="emitted patch",
            ),
        ),
        prompt_text=f"prompt:{hypothesis}",
        model=_TEST_MODEL,
    )


def _dummy_problem(problem_id: str = "repair-demo") -> ProblemSpec:
    return ProblemSpec(
        problem_id=problem_id,
        title="Repair demo",
        description="Synthetic repair problem",
        repo_url="https://example.invalid/demo",
        base_sha="a" * 40,
        allowed_paths=("src/demo.dfy",),
        verifier=VerifierSpec(
            command=("echo", "{}"),
            timeout_seconds=10,
            metric_key="score",
            direction=MetricDirection.MAXIMIZE,
        ),
        baseline_metric=0.0,
    )


def _make_receipt(
    problem: ProblemSpec,
    attempt: Attempt,
    *,
    verdict: Verdict,
    metric_value: float | None = None,
    failure_reason: str | None = None,
) -> VerificationReceipt:
    draft = VerificationReceipt(
        receipt_id="0" * 64,
        attempt_id=attempt.attempt_id,
        problem_id=problem.problem_id,
        verdict=verdict,
        metric_value=metric_value,
        metrics=({problem.verifier.metric_key: metric_value} if metric_value is not None else {}),
        evidence_level=EvidenceLevel.LIMITED if verdict is Verdict.PASS else EvidenceLevel.UNTESTED,
        sandbox_kind=SandboxKind.LOCAL_PROCESS,
        security_acceptance=False,
        allow_unsandboxed_reason="unit test receipt",
        stdout_sha256=sha256_text("out"),
        stderr_sha256=sha256_text("err"),
        duration_seconds=0.05,
        environment_digest=sha256_text("test-env"),
        replayed_from_base_sha=problem.base_sha,
        verified_at=datetime.now(UTC),
        failure_reason=failure_reason,
    )
    return draft.model_copy(update={"receipt_id": compute_receipt_id(draft)})


def test_turn1_vacuous_repaired_at_turn2_and_persisted_to_ledger(tmp_path: Path) -> None:
    task = get_dafny_repair_task("dafny-repair-01-abs")
    repo, head_sha = materialize_dafny_task_repo(task, tmp_path / "repo")
    problem = build_dafny_problem_spec(
        task,
        base_sha=head_sha,
        verifier_command=(
            sys.executable,
            "-c",
            'import json; print(json.dumps({"verified_pass": 1.0}))',
        ),
    )
    anti_vacuity = build_dafny_anti_vacuity_config(task)
    backend = LocalProcessBackend(allow_unsandboxed_reason="offline repair e2e test")

    cheat = next(m for m in task.hostile_mutants if m.kind == "cheat")
    cheat_diff = render_dafny_unified_diff(task, cheat.source)
    fix_diff = render_dafny_unified_diff(task, task.reference_solution)

    scripted = ScriptedAdapter(
        [
            _proposal("try quick cheat", cheat_diff, "propose_turn1"),
            _proposal("repair after witness diagnostic", fix_diff, "propose_turn2"),
        ]
    )
    adapter = _RecordingAdapter(scripted)
    ledger = LedgerStore(tmp_path / "ledger", verify_content_ids=True)
    ledger.save_problem(problem)

    loop = ResearchLoop(
        verifier=lambda spec, att: verify_attempt(
            spec, att, repo, backend, anti_vacuity=anti_vacuity
        ),
        max_repair_turns=3,
    )
    episode = loop.run_repair_episode(
        problem=problem,
        adapter=adapter,
        contributor_id="agent-repair",
        baseline_or_best=0.0,
        ledger=ledger,
    )

    assert episode.repaired is True
    assert len(episode.turns) == 2

    turn1, turn2 = episode.turns
    assert turn1.receipt.verdict is Verdict.REJECTED_VACUOUS
    assert turn1.promoted is False
    assert turn1.trajectory.reward_scalar == -1.0
    assert turn1.attempt.metadata["repair_turn"] == "1"

    assert len(adapter.contexts) == 2
    assert "repair_feedback (next_turn=2/3):" in adapter.contexts[1]
    assert "verdict=rejected_vacuous" in adapter.contexts[1]
    assert "assume false" in adapter.contexts[1]

    assert turn2.receipt.verdict is Verdict.PASS
    assert turn2.promoted is True
    assert turn2.trajectory.reward_scalar == 2.0
    assert turn2.attempt.metadata["repair_turn"] == "2"
    assert turn2.attempt.metadata["repair_of"] == turn1.attempt.attempt_id

    # Turn 2 carries a multi-step trajectory including the scrubbed witness diagnostic.
    tool_names = [step.tool_name for step in turn2.trajectory.steps]
    assert "witness_diagnostic" in tool_names
    assert len(turn2.trajectory.steps) >= 3
    assert [s.step_index for s in turn2.trajectory.steps] == list(
        range(len(turn2.trajectory.steps))
    )

    # LedgerStore with verify_content_ids=True loads both turns and frontier promotes only Turn 2.
    reloaded = LedgerStore(tmp_path / "ledger", verify_content_ids=True)
    reloaded.validate_lineage(problem.problem_id)
    assert len(reloaded.list_attempts(problem.problem_id)) == 2
    assert len(reloaded.list_receipts(problem.problem_id)) == 2
    assert len(reloaded.list_trajectories(problem.problem_id)) == 2

    frontier = compute_frontier(
        problem,
        reloaded.list_attempts(problem.problem_id),
        reloaded.list_receipts(problem.problem_id),
    )
    assert frontier.best_attempt_id == turn2.attempt.attempt_id
    assert frontier.best_metric == 1.0
    assert frontier.passed_attempts == 1
    assert frontier.total_attempts == 2


def test_repair_feedback_scrubs_secrets_and_bounds_diagnostics() -> None:
    problem = _dummy_problem()
    secret = "sk-" + "ant-api03-" + "SECRET1234567890ABCDEFGH"
    noisy = f"postcondition failed with leak {secret} " + ("x" * 1000)
    calls = 0

    def verifier(spec: ProblemSpec, attempt: Attempt) -> VerificationReceipt:
        nonlocal calls
        calls += 1
        if calls == 1:
            return _make_receipt(spec, attempt, verdict=Verdict.FAIL, failure_reason=noisy)
        return _make_receipt(spec, attempt, verdict=Verdict.PASS, metric_value=1.0)

    scripted = ScriptedAdapter(
        [
            _proposal("first try", "diff --git a/src/demo.dfy b/src/demo.dfy\n+bad\n"),
            _proposal("repaired", "diff --git a/src/demo.dfy b/src/demo.dfy\n+good\n"),
        ]
    )
    adapter = _RecordingAdapter(scripted)
    loop = ResearchLoop(verifier=verifier, max_repair_turns=2, max_diagnostic_bytes=128)
    episode = loop.run_repair_episode(problem, adapter, "agent", 0.0)

    assert episode.repaired is True
    assert secret not in adapter.contexts[1]
    assert "...[truncated]" in adapter.contexts[1]
    diag_steps = [s for s in episode.final.trajectory.steps if s.tool_name == "witness_diagnostic"]
    assert len(diag_steps) == 1
    assert secret not in diag_steps[0].output_summary
    assert "...[truncated]" in diag_steps[0].output_summary


def test_run_budget_stops_inner_repair_early_on_pass_and_advances_frontier() -> None:
    problem = _dummy_problem()
    verdicts = iter(
        [
            (Verdict.PASS, 1.0, None),
            (Verdict.FAIL, None, "missing invariant"),
            (Verdict.PASS, 2.0, None),
        ]
    )

    def verifier(spec: ProblemSpec, attempt: Attempt) -> VerificationReceipt:
        verdict, metric, reason = next(verdicts)
        return _make_receipt(
            spec,
            attempt,
            verdict=verdict,
            metric_value=metric,
            failure_reason=reason,
        )

    adapter = ScriptedAdapter(
        [
            _proposal("iter 1 pass", "diff --git a/src/demo.dfy b/src/demo.dfy\n+v1\n"),
            _proposal("iter 2 fail", "diff --git a/src/demo.dfy b/src/demo.dfy\n+v2a\n"),
            _proposal("iter 2 repaired", "diff --git a/src/demo.dfy b/src/demo.dfy\n+v2b\n"),
        ]
    )
    loop = ResearchLoop(verifier=verifier, max_repair_turns=3)
    outcomes = loop.run_budget(problem, adapter, "agent", max_iterations=2, initial_best=0.0)

    assert len(outcomes) == 3
    assert outcomes[0].promoted is True
    assert outcomes[1].promoted is False
    assert outcomes[2].promoted is True
    assert outcomes[2].attempt.parent_attempt_id == outcomes[0].attempt.attempt_id
    assert outcomes[2].marginal_delta == 1.0


def test_attempt_wall_clock_deadline_fails_closed_for_slow_verifier_and_adapter() -> None:
    problem = _dummy_problem()

    def slow_verifier(spec: ProblemSpec, attempt: Attempt) -> VerificationReceipt:
        time.sleep(0.5)
        return _make_receipt(spec, attempt, verdict=Verdict.PASS, metric_value=1.0)

    adapter = ScriptedAdapter(
        [_proposal("slow verify", "diff --git a/src/demo.dfy b/src/demo.dfy\n+v1\n")]
    )
    loop = ResearchLoop(verifier=slow_verifier, attempt_timeout_seconds=0.05)
    outcome = loop.run_iteration(problem, adapter, "agent", 0.0)
    assert outcome.receipt.verdict is Verdict.TIMEOUT
    assert outcome.promoted is False
    assert outcome.trajectory.reward_scalar == -0.5
    assert outcome.receipt.failure_reason is not None
    assert outcome.timed_out_phase == "verification"
    assert "verification" in outcome.receipt.failure_reason

    class _SlowAdapter:
        @property
        def model_info(self) -> ModelInfo:
            return ModelInfo(family="test", model_name="slow", inference_mode="unknown")

        def propose(
            self,
            problem: ProblemSpec,
            frontier_context: str,
            task: BoardTask | None = None,
        ) -> ModelProposal:
            _ = (problem, task)
            time.sleep(0.5)
            return ModelProposal(
                hypothesis="late",
                patch_diff="",
                steps=(ToolStep(step_index=0, tool_name="x", input_summary="", output_summary=""),),
                prompt_text=frontier_context,
                model=self.model_info,
            )

    fast_loop = ResearchLoop(
        verifier=lambda spec, att: _make_receipt(spec, att, verdict=Verdict.PASS, metric_value=1.0),
        attempt_timeout_seconds=0.05,
    )
    timeout_outcome = fast_loop.run_iteration(problem, _SlowAdapter(), "agent", 0.0)
    assert timeout_outcome.receipt.verdict is Verdict.TIMEOUT
    assert timeout_outcome.promoted is False
    assert timeout_outcome.trajectory.reward_scalar == -0.5
    assert timeout_outcome.receipt.failure_reason is not None
    assert timeout_outcome.timed_out_phase == "proposal"
    assert "proposal" in timeout_outcome.receipt.failure_reason

    # A proposal timeout inside a K-turn repair episode stops immediately so the
    # abandoned worker thread cannot race on a stateful adapter in turn 2.
    episode = fast_loop.run_repair_episode(
        problem, _SlowAdapter(), "agent", 0.0, max_repair_turns=3
    )
    assert episode.repaired is False
    assert len(episode.turns) == 1
    assert episode.final.receipt.verdict is Verdict.TIMEOUT
