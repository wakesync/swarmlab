"""Dependency-injected autonomous research loop with monotonic promotion and bounded repair."""

from __future__ import annotations

import math
import re
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

from swarmlab.contracts import (
    Attempt,
    BoardTask,
    EvidenceLevel,
    LedgerStore,
    MetricDirection,
    ProblemSpec,
    SandboxKind,
    ToolStep,
    TrajectoryRecord,
    Verdict,
    VerificationReceipt,
    compute_attempt_id,
    compute_marginal_delta,
    compute_receipt_id,
    sha256_text,
)
from swarmlab.core.harness_turns import Schedule, Turn
from swarmlab.harness.model_adapter import ModelAdapter, ModelProposal
from swarmlab.harness.scrub import scrub_text
from swarmlab.harness.trajectories import build_trajectory

type TimeoutPhase = Literal["proposal", "verification"]
type VerifierFn = Callable[[ProblemSpec, Attempt], VerificationReceipt]

_DIFF_HEADER_RE = re.compile(r"^(?:\+\+\+|---)\s+(?:a/|b/)?([^\t\r\n]+)")
_MIN_DIAGNOSTIC_BYTES = 64
_TRUNCATION_MARKER = "...[truncated]"
_EMPTY_SHA256 = sha256_text("")
_TIMEOUT_ENV_DIGEST = sha256_text("swarmlab:attempt-timeout:v1")


@dataclass(frozen=True)
class IterationOutcome:
    """Complete immutable record of one research loop iteration."""

    attempt: Attempt
    receipt: VerificationReceipt
    trajectory: TrajectoryRecord
    promoted: bool
    marginal_delta: float
    timed_out_phase: TimeoutPhase | None = None


@dataclass(frozen=True)
class RepairEpisodeOutcome:
    """Immutable record of a bounded K-turn verifier-in-the-loop repair episode."""

    turns: tuple[IterationOutcome, ...]
    final: IterationOutcome
    repaired: bool


def _bound_utf8(text: str, max_bytes: int) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    room = max(0, max_bytes - len(_TRUNCATION_MARKER))
    return encoded[:room].decode("utf-8", errors="ignore") + _TRUNCATION_MARKER


def _scrub_and_bound(text: str, max_bytes: int) -> str:
    scrubbed, _ = scrub_text(text)
    return _bound_utf8(scrubbed, max_bytes)


def _extract_changed_paths(patch_diff: str) -> tuple[str, ...]:
    paths: list[str] = []
    seen: set[str] = set()
    for line in patch_diff.splitlines():
        match = _DIFF_HEADER_RE.match(line)
        if match is None:
            continue
        raw_path = match.group(1).strip()
        if raw_path in ("/dev/null", "dev/null"):
            continue
        if raw_path not in seen:
            seen.add(raw_path)
            paths.append(raw_path)
    return tuple(paths)


def _frontier_promotion(
    direction: MetricDirection,
    verdict: Verdict,
    metric_value: float | None,
    reference_best: float | None,
) -> tuple[bool, float]:
    """Return ``(promoted, marginal_delta)`` using Layer 0 frontier semantics.

    Delegates the delta to :func:`swarmlab.contracts.frontier.compute_marginal_delta`
    so the loop and ``compute_frontier`` replay can never disagree. When there is
    no reference (``reference_best is None``) the first finite PASS establishes
    the frontier: it is promoted with ``marginal_delta == 0.0``. Non-PASS
    verdicts and non-finite metrics never promote.
    """
    passed = verdict is Verdict.PASS
    delta = (
        compute_marginal_delta(direction, reference_best, metric_value)
        if passed and metric_value is not None and math.isfinite(metric_value)
        else 0.0
    )
    return Turn("pass" if passed else "fail", "", metric_value, delta).promotes(
        reference_best
    ), delta


def _format_frontier_context(
    problem: ProblemSpec,
    current_best: float | None,
    best_attempt_id: str | None,
    history: Sequence[IterationOutcome],
) -> str:
    lines: list[str] = [
        f"direction={problem.verifier.direction.value}",
        f"current_best={current_best if current_best is not None else 'none'}",
    ]
    if best_attempt_id is not None:
        lines.append(f"best_attempt_id={best_attempt_id}")
    if history:
        lines.append("recent_outcomes:")
        for idx, outcome in enumerate(history[-5:], start=max(1, len(history) - 4)):
            lines.append(
                f"  iter={idx} verdict={outcome.receipt.verdict.value} "
                f"metric={outcome.receipt.metric_value} promoted={outcome.promoted} "
                f"delta={outcome.marginal_delta}"
            )
    return "\n".join(lines)


def _format_repair_context(
    base_context: str,
    prior_turns: Sequence[IterationOutcome],
    max_turns: int,
    max_diagnostic_bytes: int,
) -> str:
    if not prior_turns:
        return base_context
    lines: list[str] = [
        base_context,
        "",
        f"repair_feedback (next_turn={len(prior_turns) + 1}/{max_turns}):",
    ]
    for idx, outcome in enumerate(prior_turns, start=1):
        raw_detail = outcome.receipt.failure_reason or "verification failed without detail"
        bounded_detail = _scrub_and_bound(raw_detail, max_diagnostic_bytes)
        lines.append(
            f"  turn={idx} verdict={outcome.receipt.verdict.value} "
            f"metric={outcome.receipt.metric_value} detail={bounded_detail}"
        )
    lines.append(
        "Address the verifier diagnostics above without weakening specs or adding proof cheats."
    )
    return "\n".join(lines)


def _reindex_steps(steps: Sequence[ToolStep]) -> tuple[ToolStep, ...]:
    return tuple(step.model_copy(update={"step_index": index}) for index, step in enumerate(steps))


def _make_diagnostic_step(
    turn_index: int,
    max_turns: int,
    outcome: IterationOutcome,
    max_diagnostic_bytes: int,
) -> ToolStep:
    raw_detail = outcome.receipt.failure_reason or "verification failed without detail"
    bounded_detail = _scrub_and_bound(raw_detail, max_diagnostic_bytes)
    exit_code = 0 if outcome.receipt.verdict is Verdict.PASS else 1
    duration_ms = max(0, round(outcome.receipt.duration_seconds * 1000.0))
    return ToolStep(
        step_index=0,
        tool_name="witness_diagnostic",
        input_summary=(
            f"repair_turn={turn_index}/{max_turns} attempt_id={outcome.attempt.attempt_id}"
        ),
        output_summary=f"verdict={outcome.receipt.verdict.value} detail={bounded_detail}",
        exit_code=exit_code,
        duration_ms=duration_ms,
    )


def _make_timeout_receipt(
    problem: ProblemSpec,
    attempt: Attempt,
    duration_seconds: float,
    phase: TimeoutPhase,
) -> VerificationReceipt:
    draft = VerificationReceipt(
        receipt_id="0" * 64,
        attempt_id=attempt.attempt_id,
        problem_id=problem.problem_id,
        verdict=Verdict.TIMEOUT,
        metric_value=None,
        metrics={},
        evidence_level=EvidenceLevel.UNTESTED,
        sandbox_kind=SandboxKind.LOCAL_PROCESS,
        security_acceptance=False,
        allow_unsandboxed_reason="attempt_wall_clock_deadline_exceeded",
        stdout_sha256=_EMPTY_SHA256,
        stderr_sha256=_EMPTY_SHA256,
        duration_seconds=max(0.0, duration_seconds),
        environment_digest=_TIMEOUT_ENV_DIGEST,
        replayed_from_base_sha=problem.base_sha,
        verified_at=datetime.now(UTC),
        failure_reason=f"attempt wall-clock deadline exceeded during {phase}",
    )
    return draft.model_copy(update={"receipt_id": compute_receipt_id(draft)})


def _call_with_timeout[T](fn: Callable[[], T], timeout_seconds: float) -> tuple[bool, T | None]:
    """Run ``fn`` under a hard wall-clock receipt deadline on a daemon thread.

    This enforces an upper bound on how long the loop waits before emitting a
    fail-closed ``TIMEOUT`` receipt without blocking interpreter shutdown on
    hung calls. Actual subprocess termination belongs to the sandbox backend's
    ``VerifierSpec.timeout_seconds``.
    """
    if timeout_seconds <= 0.0:
        return False, None
    done = threading.Event()
    result_box: list[T] = []
    error_box: list[BaseException] = []

    def _runner() -> None:
        try:
            result_box.append(fn())
        except BaseException as exc:
            error_box.append(exc)
        finally:
            done.set()

    worker = threading.Thread(target=_runner, daemon=True)
    worker.start()
    if not done.wait(timeout=timeout_seconds):
        return False, None
    if error_box:
        raise error_box[0]
    return True, result_box[0]


def _persist_outcome(ledger: LedgerStore, outcome: IterationOutcome) -> None:
    ledger.save_attempt(outcome.attempt)
    ledger.save_receipt(outcome.receipt)
    ledger.save_trajectory(outcome.trajectory)


class ResearchLoop:
    """Autonomous propose -> verify -> scrub -> promote cycle with bounded inner repair.

    Decoupled from concrete sandboxes via the injected ``VerifierFn`` callback.
    Retains every attempt, receipt, and scrubbed trajectory including failures.
    Identifiers come from ``swarmlab.contracts.hashing`` and frontier deltas from
    ``swarmlab.contracts.frontier``, so every outcome can be persisted into a
    ``LedgerStore(verify_content_ids=True)`` and replayed with ``compute_frontier``.
    """

    def __init__(
        self,
        verifier: VerifierFn,
        *,
        on_outcome: Callable[[IterationOutcome], None] | None = None,
        max_repair_turns: int = 1,
        max_diagnostic_bytes: int = 2048,
        attempt_timeout_seconds: float | None = None,
    ) -> None:
        if max_repair_turns < 1:
            raise ValueError("max_repair_turns must be >= 1")
        if max_diagnostic_bytes < _MIN_DIAGNOSTIC_BYTES:
            raise ValueError(f"max_diagnostic_bytes must be >= {_MIN_DIAGNOSTIC_BYTES}")
        if attempt_timeout_seconds is not None and (
            not math.isfinite(attempt_timeout_seconds) or attempt_timeout_seconds <= 0.0
        ):
            raise ValueError("attempt_timeout_seconds must be finite and > 0")
        self._verifier = verifier
        self._on_outcome = on_outcome
        self._max_repair_turns = max_repair_turns
        self._max_diagnostic_bytes = max_diagnostic_bytes
        self._attempt_timeout_seconds = attempt_timeout_seconds

    def run_iteration(
        self,
        problem: ProblemSpec,
        adapter: ModelAdapter,
        contributor_id: str,
        baseline_or_best: float | None,
        task: BoardTask | None = None,
        *,
        parent_attempt_id: str | None = None,
        frontier_context: str | None = None,
        is_duplicate: bool = False,
    ) -> IterationOutcome:
        """Execute a single propose, verify, record, and promotion check iteration.

        ``is_duplicate`` marks a patch the caller has already seen. Empty or
        whitespace-only patches are always treated as no-ops. Both earn ``0.0``
        instead of ``+0.1`` when they pass without improving the frontier.
        """
        reference_best = (
            baseline_or_best if baseline_or_best is not None else problem.baseline_metric
        )
        context = (
            frontier_context
            if frontier_context is not None
            else _format_frontier_context(problem, reference_best, parent_attempt_id, [])
        )
        return self._execute_single_attempt(
            problem=problem,
            adapter=adapter,
            contributor_id=contributor_id,
            reference_best=reference_best,
            task=task,
            context=context,
            parent_attempt_id=parent_attempt_id,
            is_duplicate=is_duplicate,
        )

    def _execute_single_attempt(
        self,
        *,
        problem: ProblemSpec,
        adapter: ModelAdapter,
        contributor_id: str,
        reference_best: float | None,
        task: BoardTask | None,
        context: str,
        parent_attempt_id: str | None,
        is_duplicate: bool,
        extra_metadata: dict[str, str] | None = None,
        prior_steps: Sequence[ToolStep] = (),
        seen_patches: set[str] | None = None,
    ) -> IterationOutcome:
        start = time.monotonic()
        deadline = (
            start + self._attempt_timeout_seconds
            if self._attempt_timeout_seconds is not None
            else None
        )

        if deadline is None:
            proposal = adapter.propose(problem, context, task)
            patch_digest = sha256_text(proposal.patch_diff)
            duplicate = is_duplicate or (seen_patches is not None and patch_digest in seen_patches)
            if seen_patches is not None:
                seen_patches.add(patch_digest)
            return self._record(
                problem,
                proposal,
                contributor_id,
                reference_best,
                task,
                parent_attempt_id=parent_attempt_id,
                is_duplicate=duplicate,
                extra_metadata=extra_metadata,
                prior_steps=prior_steps,
                deadline=None,
                started_at=start,
            )

        ok, proposal = _call_with_timeout(
            lambda: adapter.propose(problem, context, task),
            deadline - time.monotonic(),
        )
        if not ok or proposal is None:
            timeout_proposal = ModelProposal(
                hypothesis="attempt timed out during proposal",
                patch_diff="",
                steps=(),
                prompt_text=context,
                model=adapter.model_info,
            )
            return self._record_timeout(
                problem,
                timeout_proposal,
                contributor_id,
                reference_best,
                task,
                parent_attempt_id=parent_attempt_id,
                extra_metadata=extra_metadata,
                prior_steps=prior_steps,
                duration_seconds=time.monotonic() - start,
                phase="proposal",
            )

        patch_digest = sha256_text(proposal.patch_diff)
        duplicate = is_duplicate or (seen_patches is not None and patch_digest in seen_patches)
        if seen_patches is not None:
            seen_patches.add(patch_digest)
        return self._record(
            problem,
            proposal,
            contributor_id,
            reference_best,
            task,
            parent_attempt_id=parent_attempt_id,
            is_duplicate=duplicate,
            extra_metadata=extra_metadata,
            prior_steps=prior_steps,
            deadline=deadline,
            started_at=start,
        )

    def _build_attempt(
        self,
        problem: ProblemSpec,
        proposal: ModelProposal,
        contributor_id: str,
        task: BoardTask | None,
        *,
        parent_attempt_id: str | None,
        extra_metadata: dict[str, str] | None,
    ) -> Attempt:
        metadata: dict[str, str] = {}
        if task is not None:
            metadata["task_id"] = task.task_id
        if extra_metadata:
            metadata.update(extra_metadata)

        draft = Attempt(
            attempt_id="0" * 64,
            problem_id=problem.problem_id,
            parent_attempt_id=parent_attempt_id,
            base_sha=problem.base_sha,
            contributor_id=contributor_id,
            model=proposal.model,
            hypothesis=proposal.hypothesis,
            patch_diff=proposal.patch_diff,
            changed_paths=_extract_changed_paths(proposal.patch_diff),
            created_at=datetime.now(UTC),
            metadata=metadata,
        )
        return draft.model_copy(update={"attempt_id": compute_attempt_id(draft)})

    def _finalize_outcome(
        self,
        attempt: Attempt,
        receipt: VerificationReceipt,
        proposal: ModelProposal,
        reference_best: float | None,
        direction: MetricDirection,
        *,
        is_duplicate: bool,
        prior_steps: Sequence[ToolStep],
        timed_out_phase: TimeoutPhase | None = None,
    ) -> IterationOutcome:
        promoted, marginal_delta = _frontier_promotion(
            direction=direction,
            verdict=receipt.verdict,
            metric_value=receipt.metric_value,
            reference_best=reference_best,
        )
        combined_steps = (
            _reindex_steps((*prior_steps, *proposal.steps)) if prior_steps else proposal.steps
        )
        trajectory = build_trajectory(
            attempt=attempt,
            receipt=receipt,
            steps=combined_steps,
            prompt_text=proposal.prompt_text,
            marginal_delta=marginal_delta,
            reference_best=reference_best,
            promoted=promoted,
            is_duplicate=is_duplicate or not proposal.patch_diff.strip(),
        )
        outcome = IterationOutcome(
            attempt=attempt,
            receipt=receipt,
            trajectory=trajectory,
            promoted=promoted,
            marginal_delta=marginal_delta,
            timed_out_phase=timed_out_phase,
        )
        if self._on_outcome is not None:
            self._on_outcome(outcome)
        return outcome

    def _record_timeout(
        self,
        problem: ProblemSpec,
        proposal: ModelProposal,
        contributor_id: str,
        reference_best: float | None,
        task: BoardTask | None,
        *,
        parent_attempt_id: str | None,
        extra_metadata: dict[str, str] | None,
        prior_steps: Sequence[ToolStep],
        duration_seconds: float,
        phase: TimeoutPhase,
    ) -> IterationOutcome:
        attempt = self._build_attempt(
            problem,
            proposal,
            contributor_id,
            task,
            parent_attempt_id=parent_attempt_id,
            extra_metadata=extra_metadata,
        )
        receipt = _make_timeout_receipt(problem, attempt, duration_seconds, phase)
        return self._finalize_outcome(
            attempt,
            receipt,
            proposal,
            reference_best,
            problem.verifier.direction,
            is_duplicate=True,
            prior_steps=prior_steps,
            timed_out_phase=phase,
        )

    def _record(
        self,
        problem: ProblemSpec,
        proposal: ModelProposal,
        contributor_id: str,
        reference_best: float | None,
        task: BoardTask | None,
        *,
        parent_attempt_id: str | None,
        is_duplicate: bool,
        extra_metadata: dict[str, str] | None = None,
        prior_steps: Sequence[ToolStep] = (),
        deadline: float | None = None,
        started_at: float | None = None,
    ) -> IterationOutcome:
        attempt = self._build_attempt(
            problem,
            proposal,
            contributor_id,
            task,
            parent_attempt_id=parent_attempt_id,
            extra_metadata=extra_metadata,
        )
        timed_out_phase: TimeoutPhase | None = None
        if deadline is None:
            receipt = self._verifier(problem, attempt)
        else:
            ok, verified = _call_with_timeout(
                lambda: self._verifier(problem, attempt),
                deadline - time.monotonic(),
            )
            if not ok or verified is None:
                elapsed = time.monotonic() - (started_at if started_at is not None else deadline)
                receipt = _make_timeout_receipt(problem, attempt, elapsed, "verification")
                timed_out_phase = "verification"
            else:
                receipt = verified
        return self._finalize_outcome(
            attempt,
            receipt,
            proposal,
            reference_best,
            problem.verifier.direction,
            is_duplicate=is_duplicate,
            prior_steps=prior_steps,
            timed_out_phase=timed_out_phase,
        )

    def run_repair_episode(
        self,
        problem: ProblemSpec,
        adapter: ModelAdapter,
        contributor_id: str,
        baseline_or_best: float | None,
        task: BoardTask | None = None,
        *,
        max_repair_turns: int | None = None,
        parent_attempt_id: str | None = None,
        frontier_context: str | None = None,
        seen_patches: set[str] | None = None,
        ledger: LedgerStore | None = None,
    ) -> RepairEpisodeOutcome:
        """Run a bounded K-turn AxDafny verifier-in-the-loop repair episode.

        Each failed or vacuous turn feeds bounded, secret-scrubbed Witness
        diagnostics into the next turn's context and appends a scrubbed
        ``witness_diagnostic`` :class:`ToolStep` onto subsequent turns so the
        repaired attempt carries the full multi-step repair trajectory. Every
        turn's attempt, receipt, and trajectory (including ``REJECTED_VACUOUS``
        with ``reward_scalar == -1.0``) is retained and optionally persisted to
        ``ledger``. Stops early as soon as a turn achieves ``Verdict.PASS``.
        """
        turns_cap = self._max_repair_turns if max_repair_turns is None else max_repair_turns
        if turns_cap < 1:
            raise ValueError("max_repair_turns must be >= 1")

        reference_best = (
            baseline_or_best if baseline_or_best is not None else problem.baseline_metric
        )
        schedule = Schedule(
            (id(adapter),), 1, turns_cap, metric=reference_best, parent=parent_attempt_id
        )
        episode, _ = self.run_scheduled_episode(
            schedule, problem, adapter, contributor_id, task, frontier_context, seen_patches, ledger
        )
        return episode

    def run_scheduled_episode(
        self,
        schedule: Schedule,
        problem: ProblemSpec,
        adapter: ModelAdapter,
        contributor_id: str,
        task: BoardTask | None,
        frontier_context: str | None,
        seen_patches: set[str] | None,
        ledger: LedgerStore | None,
    ) -> tuple[RepairEpisodeOutcome, Schedule]:
        """Consume one participant's slots and return the next admission cursor."""
        if schedule.done or schedule.adapters[schedule.index] != id(adapter):
            raise ValueError("adapter is not scheduled")
        reference_best, parent_attempt_id, turns_cap = (
            schedule.metric,
            schedule.parent,
            schedule.cap,
        )
        base_context = (
            frontier_context
            if frontier_context is not None
            else _format_frontier_context(problem, reference_best, parent_attempt_id, [])
        )
        local_seen: set[str] = seen_patches if seen_patches is not None else set()
        turns: list[IterationOutcome] = []
        carried_steps: list[ToolStep] = []

        while True:
            turn_index = schedule.used + 1
            context = _format_repair_context(
                base_context,
                turns,
                turns_cap,
                self._max_diagnostic_bytes,
            )
            extra_metadata: dict[str, str] | None = None
            if turns_cap > 1:
                extra_metadata = {
                    "repair_turn": str(turn_index),
                    "repair_max_turns": str(turns_cap),
                }
                if turns:
                    extra_metadata["repair_of"] = turns[-1].attempt.attempt_id

            outcome = self._execute_single_attempt(
                problem=problem,
                adapter=adapter,
                contributor_id=contributor_id,
                reference_best=reference_best,
                task=task,
                context=context,
                parent_attempt_id=parent_attempt_id,
                is_duplicate=False,
                extra_metadata=extra_metadata,
                prior_steps=tuple(carried_steps),
                seen_patches=local_seen,
            )
            if ledger is not None:
                _persist_outcome(ledger, outcome)
            turns.append(outcome)

            schedule = schedule.settle(
                Turn(
                    outcome.timed_out_phase
                    or ("pass" if outcome.receipt.verdict is Verdict.PASS else "fail"),
                    outcome.attempt.attempt_id,
                    outcome.receipt.metric_value,
                    outcome.marginal_delta,
                )
            )
            if not schedule.used:
                break

            carried_steps = list(outcome.trajectory.steps)
            carried_steps.append(
                _make_diagnostic_step(
                    turn_index,
                    turns_cap,
                    outcome,
                    self._max_diagnostic_bytes,
                )
            )

        final = turns[-1]
        return RepairEpisodeOutcome(
            turns=tuple(turns),
            final=final,
            repaired=final.receipt.verdict is Verdict.PASS,
        ), schedule

    def run_budget(
        self,
        problem: ProblemSpec,
        adapter: ModelAdapter,
        contributor_id: str,
        max_iterations: int,
        initial_best: float | None = None,
        *,
        task: BoardTask | None = None,
        max_repair_turns: int | None = None,
        ledger: LedgerStore | None = None,
    ) -> list[IterationOutcome]:
        """Run up to ``max_iterations`` outer iterations, updating best monotonically.

        When ``max_repair_turns > 1``, each outer iteration executes a bounded
        inner verifier-in-the-loop repair episode (stopping early on ``PASS``).
        A patch whose bytes were already proposed earlier in the run is flagged as
        a duplicate so it cannot farm the non-improving PASS reward.
        """
        if max_iterations < 0:
            raise ValueError("max_iterations must be non-negative")
        turns_cap = self._max_repair_turns if max_repair_turns is None else max_repair_turns
        if turns_cap < 1:
            raise ValueError("max_repair_turns must be >= 1")

        current_best: float | None = (
            initial_best if initial_best is not None else problem.baseline_metric
        )
        schedule = Schedule((id(adapter),), max_iterations, turns_cap, metric=current_best)
        outcomes: list[IterationOutcome] = []
        seen_patches: set[str] = set()
        while not schedule.done:
            context = _format_frontier_context(problem, schedule.metric, schedule.parent, outcomes)
            episode, schedule = self.run_scheduled_episode(
                schedule, problem, adapter, contributor_id, task, context, seen_patches, ledger
            )
            outcomes.extend(episode.turns)
        return outcomes
