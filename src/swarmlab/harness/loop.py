"""Dependency-injected autonomous research loop with monotonic promotion."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from swarmlab.contracts import (
    Attempt,
    BoardTask,
    MetricDirection,
    ProblemSpec,
    TrajectoryRecord,
    Verdict,
    VerificationReceipt,
    compute_attempt_id,
    compute_marginal_delta,
    sha256_text,
)
from swarmlab.harness.model_adapter import ModelAdapter, ModelProposal
from swarmlab.harness.trajectories import build_trajectory

type VerifierFn = Callable[[ProblemSpec, Attempt], VerificationReceipt]

_DIFF_HEADER_RE = re.compile(r"^(?:\+\+\+|---)\s+(?:a/|b/)?([^\t\r\n]+)")


@dataclass(frozen=True)
class IterationOutcome:
    """Complete immutable record of one research loop iteration."""

    attempt: Attempt
    receipt: VerificationReceipt
    trajectory: TrajectoryRecord
    promoted: bool
    marginal_delta: float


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
    if verdict is not Verdict.PASS or metric_value is None or not math.isfinite(metric_value):
        return False, 0.0
    if reference_best is None:
        return True, 0.0
    delta = compute_marginal_delta(direction, reference_best, metric_value)
    return delta > 0.0, delta


def _format_frontier_context(
    problem: ProblemSpec,
    current_best: float | None,
    best_attempt_id: str | None,
    history: list[IterationOutcome],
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


class ResearchLoop:
    """Autonomous propose -> verify -> scrub -> promote cycle.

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
    ) -> None:
        self._verifier = verifier
        self._on_outcome = on_outcome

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
        proposal = adapter.propose(problem, context, task)
        return self._record(
            problem,
            proposal,
            contributor_id,
            reference_best,
            task,
            parent_attempt_id=parent_attempt_id,
            is_duplicate=is_duplicate,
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
    ) -> IterationOutcome:
        metadata: dict[str, str] = {}
        if task is not None:
            metadata["task_id"] = task.task_id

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
        attempt = draft.model_copy(update={"attempt_id": compute_attempt_id(draft)})

        receipt = self._verifier(problem, attempt)
        promoted, marginal_delta = _frontier_promotion(
            direction=problem.verifier.direction,
            verdict=receipt.verdict,
            metric_value=receipt.metric_value,
            reference_best=reference_best,
        )
        trajectory = build_trajectory(
            attempt=attempt,
            receipt=receipt,
            steps=proposal.steps,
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
        )
        if self._on_outcome is not None:
            self._on_outcome(outcome)
        return outcome

    def run_budget(
        self,
        problem: ProblemSpec,
        adapter: ModelAdapter,
        contributor_id: str,
        max_iterations: int,
        initial_best: float | None = None,
        *,
        task: BoardTask | None = None,
    ) -> list[IterationOutcome]:
        """Run up to ``max_iterations`` steps, updating best monotonically and keeping all evidence.

        A patch whose bytes were already proposed earlier in the run is flagged as
        a duplicate so it cannot farm the non-improving PASS reward.
        """
        if max_iterations < 0:
            raise ValueError("max_iterations must be non-negative")

        current_best: float | None = (
            initial_best if initial_best is not None else problem.baseline_metric
        )
        best_attempt_id: str | None = None
        outcomes: list[IterationOutcome] = []
        seen_patches: set[str] = set()

        for _ in range(max_iterations):
            context = _format_frontier_context(problem, current_best, best_attempt_id, outcomes)
            proposal = adapter.propose(problem, context, task)
            patch_digest = sha256_text(proposal.patch_diff)
            outcome = self._record(
                problem,
                proposal,
                contributor_id,
                current_best,
                task,
                parent_attempt_id=best_attempt_id,
                is_duplicate=patch_digest in seen_patches,
            )
            seen_patches.add(patch_digest)
            outcomes.append(outcome)
            if outcome.promoted and outcome.receipt.metric_value is not None:
                current_best = outcome.receipt.metric_value
                best_attempt_id = outcome.attempt.attempt_id

        return outcomes
