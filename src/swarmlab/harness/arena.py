"""Layer 1B multi-model arena, grafting, and Claim 1A benchmark runner.

Provides a deterministic, dependency-injected benchmark harness comparing:

1. ``baseline_single_shot``: stateless single-model, 1-turn attempts.
2. ``single_model_repair``: single-model, bounded K-turn verifier-in-the-loop repair.
3. ``multi_model_arena``: N competing model families evaluated by the mechanical
   Witness on the exact same ``ProblemSpec`` and ``base_sha``, with optional
   secret-scrubbed grafting rounds anchored to the winning frontier attempt.

Persists every attempt, receipt, and scrubbed trajectory to ``LedgerStore`` and
runs full replay, lineage, invariant, and frontier-determinism verification
before emitting a 7-question ``explain-the-number`` benchmark report.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from swarmlab.contracts import (
    LedgerStore,
    ProblemSpec,
    Verdict,
    check_ledger_invariants,
    compute_frontier,
    receipt_id_matches_content,
    validate_lineage,
    verify_frontier_determinism,
)
from swarmlab.harness.loop import IterationOutcome, RepairEpisodeOutcome, ResearchLoop, VerifierFn
from swarmlab.harness.model_adapter import ModelAdapter
from swarmlab.harness.scrub import scrub_text

ArenaMode = Literal["baseline_single_shot", "single_model_repair", "multi_model_arena"]

_MIN_GRAFT_BYTES = 128
_TRUNCATION_MARKER = "...[truncated]"


def _scrub_and_bound(text: str, max_bytes: int) -> str:
    scrubbed, _ = scrub_text(text)
    encoded = scrubbed.encode("utf-8")
    if len(encoded) <= max_bytes:
        return scrubbed
    room = max(0, max_bytes - len(_TRUNCATION_MARKER))
    return encoded[:room].decode("utf-8", errors="ignore") + _TRUNCATION_MARKER


@dataclass(frozen=True)
class ArenaParticipant:
    """One competing model adapter participating in an arena or baseline run."""

    contributor_id: str
    adapter: ModelAdapter
    cost_per_attempt_usd: float = 0.0

    def __post_init__(self) -> None:
        if not self.contributor_id.strip():
            raise ValueError("contributor_id must be non-empty")
        if not math.isfinite(self.cost_per_attempt_usd) or self.cost_per_attempt_usd < 0.0:
            raise ValueError("cost_per_attempt_usd must be finite and >= 0")


@dataclass(frozen=True)
class ArenaConfig:
    """Immutable configuration for an arena or baseline benchmark run."""

    mode: ArenaMode = "multi_model_arena"
    max_repair_turns: int = 3
    enable_grafting: bool = True
    grafting_rounds: int = 1
    max_diagnostic_bytes: int = 2048
    max_graft_diff_bytes: int = 2048
    attempt_timeout_seconds: float | None = None

    def __post_init__(self) -> None:
        if self.max_repair_turns < 1:
            raise ValueError("max_repair_turns must be >= 1")
        if self.grafting_rounds < 0:
            raise ValueError("grafting_rounds must be >= 0")
        if self.max_diagnostic_bytes < 64:
            raise ValueError("max_diagnostic_bytes must be >= 64")
        if self.max_graft_diff_bytes < _MIN_GRAFT_BYTES:
            raise ValueError(f"max_graft_diff_bytes must be >= {_MIN_GRAFT_BYTES}")
        if self.attempt_timeout_seconds is not None and (
            not math.isfinite(self.attempt_timeout_seconds) or self.attempt_timeout_seconds <= 0.0
        ):
            raise ValueError("attempt_timeout_seconds must be finite and > 0")


@dataclass(frozen=True)
class BenchmarkTaskEntry:
    """One problem paired with its injected mechanical Witness verifier callback."""

    problem: ProblemSpec
    verifier: VerifierFn


@dataclass(frozen=True)
class TaskBenchmarkResult:
    """Outcome summary for one problem evaluated under an ArenaConfig."""

    problem_id: str
    base_sha: str
    mode: ArenaMode
    pass_at_1: bool
    repaired_pass: bool
    frontier_improved: bool
    best_metric: float | None
    best_attempt_id: str | None
    winning_contributor_id: str | None
    winning_model_family: str | None
    total_attempts: int
    total_repair_turns: int
    vacuous_rejected: int
    hostile_rejected: int
    cost_usd: float
    outcomes: tuple[IterationOutcome, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "problem_id": self.problem_id,
            "base_sha": self.base_sha,
            "mode": self.mode,
            "pass_at_1": self.pass_at_1,
            "repaired_pass": self.repaired_pass,
            "frontier_improved": self.frontier_improved,
            "best_metric": self.best_metric,
            "best_attempt_id": self.best_attempt_id,
            "winning_contributor_id": self.winning_contributor_id,
            "winning_model_family": self.winning_model_family,
            "total_attempts": self.total_attempts,
            "total_repair_turns": self.total_repair_turns,
            "vacuous_rejected": self.vacuous_rejected,
            "hostile_rejected": self.hostile_rejected,
            "cost_usd": round(self.cost_usd, 6),
        }


@dataclass(frozen=True)
class FamilyBenchmarkStats:
    """Per-model-family aggregate telemetry across a benchmark suite."""

    family: str
    attempts: int
    passes: int
    frontier_wins: int
    vacuous_rejected: int
    hostile_rejected: int
    cost_usd: float

    def to_dict(self) -> dict[str, object]:
        return {
            "family": self.family,
            "attempts": self.attempts,
            "passes": self.passes,
            "frontier_wins": self.frontier_wins,
            "vacuous_rejected": self.vacuous_rejected,
            "hostile_rejected": self.hostile_rejected,
            "cost_usd": round(self.cost_usd, 6),
        }


@dataclass(frozen=True)
class ArenaBenchmarkReport:
    """Deterministic 7-question ``explain-the-number`` benchmark report."""

    pack_id: str
    pack_lock_sha256: str | None
    mode: ArenaMode
    max_repair_turns: int
    grafting_rounds: int
    base_shas: tuple[str, ...]
    verifier_commands: tuple[tuple[str, ...], ...]
    parse_modes: tuple[str, ...]
    sandbox_tiers: tuple[str, ...]
    security_acceptance_count: int
    evidence_level_counts: Mapping[str, int]
    tasks_total: int
    pass_at_1_count: int
    pass_at_1_rate: float
    repaired_pass_count: int
    repaired_pass_rate: float
    frontier_improvement_count: int
    vacuous_rejected_count: int
    hostile_rejected_count: int
    vacuous_pass_admitted_count: int
    total_attempts: int
    total_repair_turns: int
    total_cost_usd: float
    cost_per_verified_pass: float | None
    cost_per_frontier_gain: float | None
    replay_verified: bool
    lineage_valid: bool
    invariants_ok: bool
    frontier_deterministic: bool
    per_family_stats: tuple[FamilyBenchmarkStats, ...]
    task_results: tuple[TaskBenchmarkResult, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "pack_id": self.pack_id,
            "pack_lock_sha256": self.pack_lock_sha256,
            "mode": self.mode,
            "max_repair_turns": self.max_repair_turns,
            "grafting_rounds": self.grafting_rounds,
            "base_shas": list(self.base_shas),
            "verifier_commands": [list(cmd) for cmd in self.verifier_commands],
            "parse_modes": list(self.parse_modes),
            "sandbox_tiers": list(self.sandbox_tiers),
            "security_acceptance_count": self.security_acceptance_count,
            "evidence_level_counts": dict(self.evidence_level_counts),
            "tasks_total": self.tasks_total,
            "pass_at_1_count": self.pass_at_1_count,
            "pass_at_1_rate": round(self.pass_at_1_rate, 6),
            "repaired_pass_count": self.repaired_pass_count,
            "repaired_pass_rate": round(self.repaired_pass_rate, 6),
            "frontier_improvement_count": self.frontier_improvement_count,
            "vacuous_rejected_count": self.vacuous_rejected_count,
            "hostile_rejected_count": self.hostile_rejected_count,
            "vacuous_pass_admitted_count": self.vacuous_pass_admitted_count,
            "total_attempts": self.total_attempts,
            "total_repair_turns": self.total_repair_turns,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "cost_per_verified_pass": (
                round(self.cost_per_verified_pass, 6)
                if self.cost_per_verified_pass is not None
                else None
            ),
            "cost_per_frontier_gain": (
                round(self.cost_per_frontier_gain, 6)
                if self.cost_per_frontier_gain is not None
                else None
            ),
            "replay_verified": self.replay_verified,
            "lineage_valid": self.lineage_valid,
            "invariants_ok": self.invariants_ok,
            "frontier_deterministic": self.frontier_deterministic,
            "per_family_stats": [item.to_dict() for item in self.per_family_stats],
            "task_results": [item.to_dict() for item in self.task_results],
        }


def _build_graft_context(
    problem: ProblemSpec,
    round_index: int,
    best_metric: float | None,
    best_attempt_id: str | None,
    round_outcomes: Sequence[IterationOutcome],
    *,
    max_graft_diff_bytes: int,
    max_diagnostic_bytes: int,
) -> str:
    """Build a secret-scrubbed grafting brief from prior arena round receipts.

    Never grafts ``REJECTED_HOSTILE`` or ``REJECTED_VACUOUS`` patches as positive
    examples; only verified PASS candidates or non-vacuous diagnostic takeaways
    are surfaced.
    """
    lines: list[str] = [
        f"Problem: {problem.problem_id}",
        f"Direction: {problem.verifier.direction.value} {problem.verifier.metric_key}",
        f"Arena grafting round: {round_index}",
        f"Current best metric: {best_metric if best_metric is not None else 'none'}",
        f"Current best attempt_id: {best_attempt_id or 'none'}",
        "Prior arena candidate summary (mechanical Witness receipts only):",
    ]
    best_pass: IterationOutcome | None = None
    for outcome in round_outcomes:
        if outcome.receipt.verdict is Verdict.PASS and (
            outcome.attempt.attempt_id == best_attempt_id or best_pass is None
        ):
            best_pass = outcome
        status = outcome.receipt.verdict.value
        metric_str = (
            f"{outcome.receipt.metric_value:.6g}"
            if outcome.receipt.metric_value is not None
            else "none"
        )
        raw_reason = outcome.receipt.failure_reason or "ok"
        reason = _scrub_and_bound(raw_reason, max_diagnostic_bytes)
        lines.append(
            f"- contributor={outcome.attempt.contributor_id} "
            f"family={outcome.attempt.model.family} "
            f"verdict={status} metric={metric_str} note={reason}"
        )

    if best_pass is not None:
        lines.append("Winning candidate reference diff (scrubbed, graft or improve further):")
        lines.append(_scrub_and_bound(best_pass.attempt.patch_diff, max_graft_diff_bytes))
    else:
        lines.append(
            "No candidate has passed yet. Synthesize a fresh non-vacuous fix "
            "using the Witness diagnostics above."
        )
    return "\n".join(lines)


class ArenaRunner:
    """Executes single-shot baseline, bounded repair, or multi-model arena suites."""

    def __init__(self, config: ArenaConfig) -> None:
        self._config = config

    @property
    def config(self) -> ArenaConfig:
        return self._config

    def _effective_participants(
        self, participants: Sequence[ArenaParticipant]
    ) -> tuple[ArenaParticipant, ...]:
        if not participants:
            raise ValueError("at least one ArenaParticipant is required")
        if self._config.mode in ("baseline_single_shot", "single_model_repair"):
            return (participants[0],)
        return tuple(participants)

    def _effective_turns(self) -> int:
        if self._config.mode == "baseline_single_shot":
            return 1
        return self._config.max_repair_turns

    def run_task(
        self,
        entry: BenchmarkTaskEntry,
        participants: Sequence[ArenaParticipant],
        *,
        ledger: LedgerStore | None = None,
    ) -> TaskBenchmarkResult:
        """Evaluate one problem under the configured arena or baseline mode."""
        active = self._effective_participants(participants)
        turns_cap = self._effective_turns()
        problem = entry.problem

        if ledger is not None:
            ledger.save_problem(problem)

        loop = ResearchLoop(
            entry.verifier,
            max_repair_turns=turns_cap,
            max_diagnostic_bytes=self._config.max_diagnostic_bytes,
            attempt_timeout_seconds=self._config.attempt_timeout_seconds,
        )

        all_outcomes: list[IterationOutcome] = []
        seen_patches: set[str] = set()
        current_best: float | None = problem.baseline_metric
        best_attempt_id: str | None = None
        winning_contributor_id: str | None = None
        winning_model_family: str | None = None
        frontier_improved = False
        cost_usd = 0.0
        first_turn_verdicts: list[Verdict] = []

        # Round 1: independent fan-out from the exact same ProblemSpec + base_sha.
        round_1_outcomes: list[IterationOutcome] = []
        for participant in active:
            episode: RepairEpisodeOutcome = loop.run_repair_episode(
                problem=problem,
                adapter=participant.adapter,
                contributor_id=participant.contributor_id,
                baseline_or_best=current_best,
                max_repair_turns=turns_cap,
                parent_attempt_id=None,
                seen_patches=seen_patches,
                ledger=ledger,
            )
            cost_usd += participant.cost_per_attempt_usd * len(episode.turns)
            if episode.turns:
                first_turn_verdicts.append(episode.turns[0].receipt.verdict)
            all_outcomes.extend(episode.turns)
            round_1_outcomes.extend(episode.turns)
            if episode.final.promoted and episode.final.receipt.metric_value is not None:
                current_best = episode.final.receipt.metric_value
                best_attempt_id = episode.final.attempt.attempt_id
                winning_contributor_id = episode.final.attempt.contributor_id
                winning_model_family = episode.final.attempt.model.family
                frontier_improved = True

        # Optional grafting rounds in multi_model_arena mode.
        if (
            self._config.mode == "multi_model_arena"
            and self._config.enable_grafting
            and self._config.grafting_rounds > 0
            and len(active) > 1
        ):
            prior_round_outcomes = round_1_outcomes
            for round_idx in range(2, 2 + self._config.grafting_rounds):
                graft_ctx = _build_graft_context(
                    problem,
                    round_idx,
                    current_best,
                    best_attempt_id,
                    prior_round_outcomes,
                    max_graft_diff_bytes=self._config.max_graft_diff_bytes,
                    max_diagnostic_bytes=self._config.max_diagnostic_bytes,
                )
                next_round_outcomes: list[IterationOutcome] = []
                for participant in active:
                    episode = loop.run_repair_episode(
                        problem=problem,
                        adapter=participant.adapter,
                        contributor_id=participant.contributor_id,
                        baseline_or_best=current_best,
                        max_repair_turns=turns_cap,
                        parent_attempt_id=best_attempt_id,
                        frontier_context=graft_ctx,
                        seen_patches=seen_patches,
                        ledger=ledger,
                    )
                    cost_usd += participant.cost_per_attempt_usd * len(episode.turns)
                    all_outcomes.extend(episode.turns)
                    next_round_outcomes.extend(episode.turns)
                    if episode.final.promoted and episode.final.receipt.metric_value is not None:
                        current_best = episode.final.receipt.metric_value
                        best_attempt_id = episode.final.attempt.attempt_id
                        winning_contributor_id = episode.final.attempt.contributor_id
                        winning_model_family = episode.final.attempt.model.family
                        frontier_improved = True
                prior_round_outcomes = next_round_outcomes

        # Anchor best metrics / winner to canonical compute_frontier replay.
        attempts = [o.attempt for o in all_outcomes]
        receipts = [o.receipt for o in all_outcomes]
        snapshot = compute_frontier(problem, attempts, receipts)
        attempt_by_id = {a.attempt_id: a for a in attempts}
        if snapshot.best_attempt_id is not None and snapshot.best_attempt_id in attempt_by_id:
            winner = attempt_by_id[snapshot.best_attempt_id]
            best_attempt_id = winner.attempt_id
            winning_contributor_id = winner.contributor_id
            winning_model_family = winner.model.family
            current_best = snapshot.best_metric

        pass_at_1 = any(v is Verdict.PASS for v in first_turn_verdicts)
        repaired_pass = any(o.receipt.verdict is Verdict.PASS for o in all_outcomes)
        vacuous_rejected = sum(
            1 for o in all_outcomes if o.receipt.verdict is Verdict.REJECTED_VACUOUS
        )
        hostile_rejected = sum(
            1 for o in all_outcomes if o.receipt.verdict is Verdict.REJECTED_HOSTILE
        )

        return TaskBenchmarkResult(
            problem_id=problem.problem_id,
            base_sha=problem.base_sha,
            mode=self._config.mode,
            pass_at_1=pass_at_1,
            repaired_pass=repaired_pass,
            frontier_improved=frontier_improved,
            best_metric=current_best,
            best_attempt_id=best_attempt_id,
            winning_contributor_id=winning_contributor_id,
            winning_model_family=winning_model_family,
            total_attempts=len(all_outcomes),
            total_repair_turns=len(all_outcomes),
            vacuous_rejected=vacuous_rejected,
            hostile_rejected=hostile_rejected,
            cost_usd=cost_usd,
            outcomes=tuple(all_outcomes),
        )

    def run_suite(
        self,
        entries: Sequence[BenchmarkTaskEntry],
        participants: Sequence[ArenaParticipant],
        *,
        ledger: LedgerStore,
        pack_id: str,
        pack_lock_sha256: str | None = None,
    ) -> ArenaBenchmarkReport:
        """Run a full suite, verify replay invariants on ``ledger``, and build report."""
        if not entries:
            raise ValueError("entries must be non-empty")

        task_results: list[TaskBenchmarkResult] = []
        for entry in entries:
            task_results.append(self.run_task(entry, participants, ledger=ledger))

        # Audit every persisted problem in the ledger fail-closed.
        lineage_valid = True
        invariants_ok = True
        frontier_deterministic = True
        for entry in entries:
            pid = entry.problem.problem_id
            loaded_problem = ledger.load_problem(pid)
            loaded_attempts = ledger.list_attempts(pid)
            loaded_receipts = ledger.list_receipts(pid)
            try:
                validate_lineage(loaded_attempts)
            except Exception:
                lineage_valid = False
            if any(not receipt_id_matches_content(r) for r in loaded_receipts):
                invariants_ok = False
            inv_report = check_ledger_invariants(ledger, problem_id=pid)
            if not inv_report.ok:
                invariants_ok = False
            try:
                verify_frontier_determinism(loaded_problem, loaded_attempts, loaded_receipts)
            except Exception:
                frontier_deterministic = False

        replay_verified = lineage_valid and invariants_ok and frontier_deterministic

        cost_by_contributor = {p.contributor_id: p.cost_per_attempt_usd for p in participants}
        family_acc: dict[str, list[float]] = {}
        evidence_counts: dict[str, int] = {}
        sandbox_tiers_set: set[str] = set()
        security_acceptance_count = 0
        vacuous_pass_admitted_count = 0

        for res in task_results:
            for outcome in res.outcomes:
                rec = outcome.receipt
                fam = outcome.attempt.model.family
                acc = family_acc.setdefault(fam, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                acc[0] += 1.0
                if rec.verdict is Verdict.PASS:
                    acc[1] += 1.0
                    if outcome.attempt.attempt_id == res.best_attempt_id:
                        acc[2] += 1.0
                elif rec.verdict is Verdict.REJECTED_VACUOUS:
                    acc[3] += 1.0
                elif rec.verdict is Verdict.REJECTED_HOSTILE:
                    acc[4] += 1.0
                acc[5] += cost_by_contributor.get(outcome.attempt.contributor_id, 0.0)

                ev_key = f"L{int(rec.evidence_level)}:{rec.evidence_level.name}"
                evidence_counts[ev_key] = evidence_counts.get(ev_key, 0) + 1
                sandbox_tiers_set.add(rec.sandbox_kind.value)
                if rec.security_acceptance:
                    security_acceptance_count += 1
                if (
                    rec.verdict is Verdict.PASS
                    and rec.failure_reason
                    and "vacu" in rec.failure_reason.lower()
                ):
                    vacuous_pass_admitted_count += 1

        per_family = tuple(
            FamilyBenchmarkStats(
                family=fam,
                attempts=int(vals[0]),
                passes=int(vals[1]),
                frontier_wins=int(vals[2]),
                vacuous_rejected=int(vals[3]),
                hostile_rejected=int(vals[4]),
                cost_usd=vals[5],
            )
            for fam, vals in sorted(family_acc.items())
        )

        tasks_total = len(task_results)
        pass_at_1_count = sum(1 for r in task_results if r.pass_at_1)
        repaired_pass_count = sum(1 for r in task_results if r.repaired_pass)
        frontier_improvement_count = sum(1 for r in task_results if r.frontier_improved)
        vacuous_rejected_count = sum(r.vacuous_rejected for r in task_results)
        hostile_rejected_count = sum(r.hostile_rejected for r in task_results)
        total_attempts = sum(r.total_attempts for r in task_results)
        total_repair_turns = sum(r.total_repair_turns for r in task_results)
        total_cost_usd = sum(r.cost_usd for r in task_results)

        cost_per_pass = total_cost_usd / repaired_pass_count if repaired_pass_count > 0 else None
        cost_per_gain = (
            total_cost_usd / frontier_improvement_count if frontier_improvement_count > 0 else None
        )

        unique_base_shas = tuple(sorted({e.problem.base_sha for e in entries}))
        unique_cmds = tuple(sorted({e.problem.verifier.command for e in entries}))
        unique_modes = tuple(sorted({e.problem.verifier.parse_mode for e in entries}))

        return ArenaBenchmarkReport(
            pack_id=pack_id,
            pack_lock_sha256=pack_lock_sha256,
            mode=self._config.mode,
            max_repair_turns=self._effective_turns(),
            grafting_rounds=(
                self._config.grafting_rounds
                if self._config.mode == "multi_model_arena" and self._config.enable_grafting
                else 0
            ),
            base_shas=unique_base_shas,
            verifier_commands=unique_cmds,
            parse_modes=unique_modes,
            sandbox_tiers=tuple(sorted(sandbox_tiers_set)),
            security_acceptance_count=security_acceptance_count,
            evidence_level_counts=dict(sorted(evidence_counts.items())),
            tasks_total=tasks_total,
            pass_at_1_count=pass_at_1_count,
            pass_at_1_rate=pass_at_1_count / tasks_total,
            repaired_pass_count=repaired_pass_count,
            repaired_pass_rate=repaired_pass_count / tasks_total,
            frontier_improvement_count=frontier_improvement_count,
            vacuous_rejected_count=vacuous_rejected_count,
            hostile_rejected_count=hostile_rejected_count,
            vacuous_pass_admitted_count=vacuous_pass_admitted_count,
            total_attempts=total_attempts,
            total_repair_turns=total_repair_turns,
            total_cost_usd=total_cost_usd,
            cost_per_verified_pass=cost_per_pass,
            cost_per_frontier_gain=cost_per_gain,
            replay_verified=replay_verified,
            lineage_valid=lineage_valid,
            invariants_ok=invariants_ok,
            frontier_deterministic=frontier_deterministic,
            per_family_stats=per_family,
            task_results=tuple(task_results),
        )


def render_benchmark_markdown(report: ArenaBenchmarkReport) -> str:
    """Render a 7-question ``explain-the-number`` Markdown summary."""
    lines: list[str] = [
        f"# SwarmLab Benchmark Report: {report.pack_id} ({report.mode})",
        "",
        "## 1. Benchmark Pin and Pack Lock",
        f"- Pack ID: `{report.pack_id}`",
        f"- Pack lock SHA-256: `{report.pack_lock_sha256 or 'unspecified'}`",
        f"- Unique `base_sha` count: {len(report.base_shas)}",
        "",
        "## 2. Verifier Contract",
        f"- Parse modes: {', '.join(f'`{m}`' for m in report.parse_modes)}",
        f"- Unique verifier commands: {len(report.verifier_commands)}",
        "",
        "## 3. Sandbox Tier and Evidence",
        f"- Sandbox tiers: {', '.join(f'`{s}`' for s in report.sandbox_tiers) or 'none'}",
        f"- `security_acceptance=True` receipts: {report.security_acceptance_count}/{report.total_attempts}",
        f"- Evidence levels: `{dict(report.evidence_level_counts)}`",
        "",
        "## 4. Verified Pass Rates and Frontier Gains",
        f"- Tasks evaluated: {report.tasks_total}",
        f"- Pass@1: {report.pass_at_1_count}/{report.tasks_total} ({report.pass_at_1_rate * 100:.1f}%)",
        f"- Repaired pass@K (K={report.max_repair_turns}, grafting_rounds={report.grafting_rounds}): "
        f"{report.repaired_pass_count}/{report.tasks_total} ({report.repaired_pass_rate * 100:.1f}%)",
        f"- Frontier improvements: {report.frontier_improvement_count}",
        "",
        "## 5. Anti-Vacuity and Risk 1 Gate",
        f"- `REJECTED_VACUOUS` caught: {report.vacuous_rejected_count}",
        f"- `REJECTED_HOSTILE` caught: {report.hostile_rejected_count}",
        f"- Vacuous passes admitted: {report.vacuous_pass_admitted_count}",
        "",
        "## 6. Cost and Attempt Accounting",
        f"- Total attempts / repair turns: {report.total_attempts}",
        f"- Total cost (USD): ${report.total_cost_usd:.4f}",
        f"- Cost per verified pass: "
        f"{f'${report.cost_per_verified_pass:.4f}' if report.cost_per_verified_pass is not None else 'n/a'}",
        f"- Cost per frontier gain: "
        f"{f'${report.cost_per_frontier_gain:.4f}' if report.cost_per_frontier_gain is not None else 'n/a'}",
        "",
        "## 7. Ledger Replay and Determinism",
        f"- Replay verified: `{report.replay_verified}`",
        f"- Lineage valid: `{report.lineage_valid}`",
        f"- Invariants OK: `{report.invariants_ok}`",
        f"- Frontier deterministic: `{report.frontier_deterministic}`",
        "",
        "## Per-Family Breakdown",
    ]
    for fam in report.per_family_stats:
        lines.append(
            f"- `{fam.family}`: attempts={fam.attempts}, passes={fam.passes}, "
            f"frontier_wins={fam.frontier_wins}, vacuous_rejected={fam.vacuous_rejected}, "
            f"hostile_rejected={fam.hostile_rejected}, cost=${fam.cost_usd:.4f}"
        )
    return "\n".join(lines) + "\n"
