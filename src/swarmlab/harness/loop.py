"""Dependency-injected autonomous research loop with monotonic promotion."""

from __future__ import annotations

import hashlib
import json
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


def _compute_attempt_id(
    problem: ProblemSpec,
    contributor_id: str,
    proposal: ModelProposal,
    parent_attempt_id: str | None,
) -> str:
    canonical = json.dumps(
        {
            "problem_id": problem.problem_id,
            "base_sha": problem.base_sha,
            "parent_attempt_id": parent_attempt_id,
            "contributor_id": contributor_id,
            "model": proposal.model.model_dump(mode="json"),
            "hypothesis": proposal.hypothesis,
            "patch_diff": proposal.patch_diff,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _evaluate_frontier_advance(
    direction: MetricDirection,
    verdict: Verdict,
    metric_value: float | None,
    reference_best: float | None,
) -> tuple[bool, float]:
    if verdict is not Verdict.PASS or metric_value is None:
        return False, 0.0
    if reference_best is None:
        return True, 1.0
    raw_delta = (
        reference_best - metric_value
        if direction is MetricDirection.MINIMIZE
        else metric_value - reference_best
    )
    if raw_delta > 0.0:
        return True, raw_delta
    return False, 0.0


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
    ) -> IterationOutcome:
        """Execute a single propose, verify, record, and promotion check iteration."""
        reference_best = (
            baseline_or_best if baseline_or_best is not None else problem.baseline_metric
        )
        context = (
            frontier_context
            if frontier_context is not None
            else _format_frontier_context(problem, reference_best, parent_attempt_id, [])
        )

        proposal = adapter.propose(problem, context, task)
        attempt_id = _compute_attempt_id(problem, contributor_id, proposal, parent_attempt_id)
        metadata: dict[str, str] = {}
        if task is not None:
            metadata["task_id"] = task.task_id

        attempt = Attempt(
            attempt_id=attempt_id,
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

        receipt = self._verifier(problem, attempt)
        promoted, marginal_delta = _evaluate_frontier_advance(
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
        """Run up to ``max_iterations`` steps, updating best monotonically and keeping all evidence."""
        if max_iterations < 0:
            raise ValueError("max_iterations must be non-negative")

        current_best: float | None = (
            initial_best if initial_best is not None else problem.baseline_metric
        )
        best_attempt_id: str | None = None
        outcomes: list[IterationOutcome] = []

        for _ in range(max_iterations):
            context = _format_frontier_context(problem, current_best, best_attempt_id, outcomes)
            outcome = self.run_iteration(
                problem=problem,
                adapter=adapter,
                contributor_id=contributor_id,
                baseline_or_best=current_best,
                task=task,
                parent_attempt_id=best_attempt_id,
                frontier_context=context,
            )
            outcomes.append(outcome)
            if outcome.promoted and outcome.receipt.metric_value is not None:
                current_best = outcome.receipt.metric_value
                best_attempt_id = outcome.attempt.attempt_id

        return outcomes
