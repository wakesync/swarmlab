"""Layer 1B multi-model arena, grafting, and Claim 1A benchmark runner.

Provides a deterministic, dependency-injected benchmark harness comparing:

1. ``baseline_single_shot``: stateless single-model, 1-turn attempts.
2. ``single_model_repair``: single-model, bounded K-turn verifier-in-the-loop repair.
3. ``multi_model_arena``: N competing model families evaluated by the mechanical
   Witness on the exact same ``ProblemSpec`` and ``base_sha``, with optional
   secret-scrubbed grafting rounds anchored to the winning frontier attempt.

Persists every attempt, receipt, and scrubbed trajectory to ``LedgerStore``,
runs full replay, lineage, invariant, and frontier-determinism verification,
and tracks independent Risk 1 post-hoc vacuity audits and anti-Sybil novel vs.
copied pass credit before emitting a 7-question ``explain-the-number`` report.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from swarmlab.contracts import (
    Attempt,
    LedgerStore,
    ProblemSpec,
    Verdict,
    VerificationReceipt,
    check_ledger_invariants,
    compute_frontier,
    receipt_id_matches_content,
    sha256_text,
    validate_lineage,
    verify_frontier_determinism,
)
from swarmlab.harness.loop import IterationOutcome, RepairEpisodeOutcome, ResearchLoop, VerifierFn
from swarmlab.harness.model_adapter import ModelAdapter
from swarmlab.harness.scrub import scrub_text

ArenaMode = Literal["baseline_single_shot", "single_model_repair", "multi_model_arena"]
Risk1AuditStatus = Literal["audited", "not_audited", "no_passes_to_audit"]

# Returns True if an independent post-hoc audit classifies a Witness PASS as vacuous.
PostHocAuditFn = Callable[[ProblemSpec, Attempt, VerificationReceipt], bool]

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
    graft_unsolved_only: bool = False
    max_diagnostic_bytes: int = 2048
    max_graft_diff_bytes: int = 2048
    attempt_timeout_seconds: float | None = None
    risk1_max_vacuous_rate: float = 0.05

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
        if (
            not math.isfinite(self.risk1_max_vacuous_rate)
            or self.risk1_max_vacuous_rate < 0.0
            or self.risk1_max_vacuous_rate > 1.0
        ):
            raise ValueError("risk1_max_vacuous_rate must be finite and in [0.0, 1.0]")


@dataclass(frozen=True)
class BenchmarkTaskEntry:
    """One problem paired with its injected mechanical Witness verifier callback."""

    problem: ProblemSpec
    verifier: VerifierFn


@dataclass(frozen=True)
class Risk1AuditSummary:
    """Independent post-hoc vacuity audit state for the Risk 1 kill switch."""

    status: Risk1AuditStatus
    audited_passes: int
    vacuous_passes_found: int | None
    vacuous_pass_rate: float | None
    threshold_rate: float
    gate_passed: bool | None
    grpo_export_frozen: bool
    grpo_export_allowed: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "audited_passes": self.audited_passes,
            "vacuous_passes_found": self.vacuous_passes_found,
            "vacuous_pass_rate": (
                round(self.vacuous_pass_rate, 6) if self.vacuous_pass_rate is not None else None
            ),
            "threshold_rate": round(self.threshold_rate, 6),
            "gate_passed": self.gate_passed,
            "grpo_export_frozen": self.grpo_export_frozen,
            "grpo_export_allowed": self.grpo_export_allowed,
        }


@dataclass(frozen=True)
class TaskBenchmarkResult:
    """Outcome summary for one problem evaluated under an ArenaConfig."""

    problem_id: str
    base_sha: str
    mode: ArenaMode
    pass_at_1: bool
    first_turn_pass_by_contributor: Mapping[str, bool]
    repaired_pass: bool
    frontier_improved: bool
    best_metric: float | None
    best_attempt_id: str | None
    winning_contributor_id: str | None
    winning_model_family: str | None
    total_attempts: int
    total_repair_turns: int
    novel_passes: int
    copied_passes: int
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
            "first_turn_pass_by_contributor": dict(self.first_turn_pass_by_contributor),
            "repaired_pass": self.repaired_pass,
            "frontier_improved": self.frontier_improved,
            "best_metric": self.best_metric,
            "best_attempt_id": self.best_attempt_id,
            "winning_contributor_id": self.winning_contributor_id,
            "winning_model_family": self.winning_model_family,
            "total_attempts": self.total_attempts,
            "total_repair_turns": self.total_repair_turns,
            "novel_passes": self.novel_passes,
            "copied_passes": self.copied_passes,
            "vacuous_rejected": self.vacuous_rejected,
            "hostile_rejected": self.hostile_rejected,
            "cost_usd": round(self.cost_usd, 6),
        }


@dataclass(frozen=True)
class FamilyBenchmarkStats:
    """Per-model-family aggregate telemetry across a benchmark suite."""

    family: str
    attempts: int
    pass_at_1_tasks: int
    pass_at_1_rate: float
    passes: int
    novel_passes: int
    copied_passes: int
    frontier_wins: int
    vacuous_rejected: int
    hostile_rejected: int
    cost_usd: float

    def to_dict(self) -> dict[str, object]:
        return {
            "family": self.family,
            "attempts": self.attempts,
            "pass_at_1_tasks": self.pass_at_1_tasks,
            "pass_at_1_rate": round(self.pass_at_1_rate, 6),
            "passes": self.passes,
            "novel_passes": self.novel_passes,
            "copied_passes": self.copied_passes,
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
    novel_pass_count: int
    copied_pass_count: int
    vacuous_rejected_count: int
    hostile_rejected_count: int
    risk1_audit: Risk1AuditSummary
    total_attempts: int
    total_repair_turns: int
    total_cost_usd: float
    cost_per_verified_pass: float | None
    cost_per_frontier_gain: float | None
    smithers_cache_hit_rate: float | None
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
            "novel_pass_count": self.novel_pass_count,
            "copied_pass_count": self.copied_pass_count,
            "vacuous_rejected_count": self.vacuous_rejected_count,
            "hostile_rejected_count": self.hostile_rejected_count,
            "risk1_audit": self.risk1_audit.to_dict(),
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
            "smithers_cache_hit_rate": (
                round(self.smithers_cache_hit_rate, 6)
                if self.smithers_cache_hit_rate is not None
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
    best_pass_outcome: IterationOutcome | None,
    round_outcomes: Sequence[IterationOutcome],
    *,
    max_graft_diff_bytes: int,
    max_diagnostic_bytes: int,
) -> str:
    """Build a secret-scrubbed grafting brief from prior arena round receipts.

    Never grafts ``REJECTED_HOSTILE`` or ``REJECTED_VACUOUS`` patches as positive
    examples; only verified PASS candidates or non-vacuous diagnostic takeaways
    are surfaced. Retains ``best_pass_outcome`` across multi-round grafting so
    round 3+ never loses sight of an earlier verified winner.
    """
    lines: list[str] = [
        f"Problem: {problem.problem_id}",
        f"Direction: {problem.verifier.direction.value} {problem.verifier.metric_key}",
        f"Arena grafting round: {round_index}",
        f"Current best metric: {best_metric if best_metric is not None else 'none'}",
        f"Current best attempt_id: {best_attempt_id or 'none'}",
        "Prior arena candidate summary (mechanical Witness receipts only):",
    ]
    best_pass: IterationOutcome | None = best_pass_outcome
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
        seen_ids: set[str] = set()
        for participant in participants:
            cid = participant.contributor_id
            if cid in seen_ids:
                raise ValueError(f"duplicate contributor_id in participants: {cid!r}")
            seen_ids.add(cid)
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
        return self._run_task(entry, participants, ledger, suite=False)

    def _run_task(
        self,
        entry: BenchmarkTaskEntry,
        participants: Sequence[ArenaParticipant],
        ledger: LedgerStore | None,
        *,
        suite: bool,
    ) -> TaskBenchmarkResult:
        abandoned: set[int] = set()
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
        passing_patch_hashes: set[str] = set()
        solved_contributors: set[str] = set()
        current_best: float | None = problem.baseline_metric
        best_attempt_id: str | None = None
        best_pass_outcome: IterationOutcome | None = None
        winning_contributor_id: str | None = None
        winning_model_family: str | None = None
        frontier_improved = False
        cost_usd = 0.0
        total_repair_turns = 0
        novel_passes = 0
        copied_passes = 0
        first_turn_pass_by_contributor: dict[str, bool] = {}

        def _record_episode(
            participant: ArenaParticipant,
            episode: RepairEpisodeOutcome,
            *,
            is_round_1: bool,
        ) -> None:
            nonlocal current_best, best_attempt_id, best_pass_outcome
            nonlocal winning_contributor_id, winning_model_family, frontier_improved
            nonlocal cost_usd, total_repair_turns, novel_passes, copied_passes

            cost_usd += participant.cost_per_attempt_usd * len(episode.turns)
            total_repair_turns += max(0, len(episode.turns) - 1)
            if is_round_1:
                first_turn_pass_by_contributor[participant.contributor_id] = bool(
                    episode.turns and episode.turns[0].receipt.verdict is Verdict.PASS
                )
            for turn_outcome in episode.turns:
                if turn_outcome.receipt.verdict is Verdict.PASS:
                    solved_contributors.add(participant.contributor_id)
                    phash = sha256_text(turn_outcome.attempt.patch_diff)
                    if phash in passing_patch_hashes:
                        copied_passes += 1
                    else:
                        passing_patch_hashes.add(phash)
                        novel_passes += 1
                    if best_pass_outcome is None:
                        best_pass_outcome = turn_outcome
            all_outcomes.extend(episode.turns)
            if episode.final.timed_out_phase == "proposal":
                if suite:
                    raise RuntimeError(
                        f"Proposal timeout for {participant.contributor_id} on {problem.problem_id}; "
                        "cannot continue suite with an abandoned adapter"
                    )
                abandoned.add(id(participant.adapter))
            if episode.final.promoted and episode.final.receipt.metric_value is not None:
                current_best = episode.final.receipt.metric_value
                best_attempt_id = episode.final.attempt.attempt_id
                best_pass_outcome = episode.final
                winning_contributor_id = episode.final.attempt.contributor_id
                winning_model_family = episode.final.attempt.model.family
                frontier_improved = True

        # Round 1: independent fan-out from the exact same ProblemSpec + base_sha.
        round_1_outcomes: list[IterationOutcome] = []
        for participant in active:
            if id(participant.adapter) in abandoned:
                continue
            episode = loop.run_repair_episode(
                problem=problem,
                adapter=participant.adapter,
                contributor_id=participant.contributor_id,
                baseline_or_best=current_best,
                max_repair_turns=turns_cap,
                parent_attempt_id=None,
                seen_patches=seen_patches,
                ledger=ledger,
            )
            _record_episode(participant, episode, is_round_1=True)
            round_1_outcomes.extend(episode.turns)

        # Optional grafting rounds in multi_model_arena mode.
        if (
            self._config.mode == "multi_model_arena"
            and self._config.enable_grafting
            and self._config.grafting_rounds > 0
            and len(active) > 1
        ):
            prior_round_outcomes = round_1_outcomes
            for round_idx in range(2, 2 + self._config.grafting_rounds):
                graft_targets = (
                    tuple(p for p in active if p.contributor_id not in solved_contributors)
                    if self._config.graft_unsolved_only
                    else active
                )
                graft_targets = tuple(p for p in graft_targets if id(p.adapter) not in abandoned)
                if not graft_targets:
                    break
                graft_parent = best_attempt_id
                graft_ctx = _build_graft_context(
                    problem,
                    round_idx,
                    current_best,
                    best_attempt_id,
                    best_pass_outcome,
                    prior_round_outcomes,
                    max_graft_diff_bytes=self._config.max_graft_diff_bytes,
                    max_diagnostic_bytes=self._config.max_diagnostic_bytes,
                )
                next_round_outcomes: list[IterationOutcome] = []
                for participant in graft_targets:
                    if id(participant.adapter) in abandoned:
                        continue
                    episode = loop.run_repair_episode(
                        problem=problem,
                        adapter=participant.adapter,
                        contributor_id=participant.contributor_id,
                        baseline_or_best=current_best,
                        max_repair_turns=turns_cap,
                        parent_attempt_id=graft_parent,
                        frontier_context=graft_ctx,
                        seen_patches=seen_patches,
                        ledger=ledger,
                    )
                    _record_episode(participant, episode, is_round_1=False)
                    next_round_outcomes.extend(episode.turns)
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

        pass_at_1 = any(first_turn_pass_by_contributor.values())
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
            first_turn_pass_by_contributor=first_turn_pass_by_contributor,
            repaired_pass=repaired_pass,
            frontier_improved=frontier_improved,
            best_metric=current_best,
            best_attempt_id=best_attempt_id,
            winning_contributor_id=winning_contributor_id,
            winning_model_family=winning_model_family,
            total_attempts=len(all_outcomes),
            total_repair_turns=total_repair_turns,
            novel_passes=novel_passes,
            copied_passes=copied_passes,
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
        post_hoc_auditor: PostHocAuditFn | None = None,
        smithers_cache_hit_rate: float | None = None,
    ) -> ArenaBenchmarkReport:
        """Run a full suite, verify replay invariants on ``ledger``, and build report."""
        if not entries:
            raise ValueError("entries must be non-empty")
        if smithers_cache_hit_rate is not None and (
            not math.isfinite(smithers_cache_hit_rate)
            or smithers_cache_hit_rate < 0.0
            or smithers_cache_hit_rate > 1.0
        ):
            raise ValueError("smithers_cache_hit_rate must be finite and in [0.0, 1.0]")

        active = self._effective_participants(participants)
        entry_by_problem = {entry.problem.problem_id: entry for entry in entries}

        task_results: list[TaskBenchmarkResult] = []
        for entry in entries:
            task_results.append(self._run_task(entry, active, ledger, suite=True))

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

        cost_by_contributor = {p.contributor_id: p.cost_per_attempt_usd for p in active}
        family_by_contributor = {p.contributor_id: p.adapter.model_info.family for p in active}
        family_acc: dict[str, list[float]] = {}
        family_pass_at_1_tasks: dict[str, int] = {}
        evidence_counts: dict[str, int] = {}
        sandbox_tiers_set: set[str] = set()
        security_acceptance_count = 0

        audited_passes = 0
        vacuous_passes_found = 0

        for res in task_results:
            task_entry = entry_by_problem[res.problem_id]
            families_passed_turn_1: set[str] = set()
            for cid, passed_t1 in res.first_turn_pass_by_contributor.items():
                if passed_t1:
                    families_passed_turn_1.add(family_by_contributor[cid])
            for fam in families_passed_turn_1:
                family_pass_at_1_tasks[fam] = family_pass_at_1_tasks.get(fam, 0) + 1

            task_passing_hashes: set[str] = set()
            for outcome in res.outcomes:
                rec = outcome.receipt
                fam = outcome.attempt.model.family
                # [attempts, passes, novel_passes, copied_passes, wins, vacuous, hostile, cost]
                acc = family_acc.setdefault(fam, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                acc[0] += 1.0
                if rec.verdict is Verdict.PASS:
                    acc[1] += 1.0
                    phash = sha256_text(outcome.attempt.patch_diff)
                    if phash in task_passing_hashes:
                        acc[3] += 1.0
                    else:
                        task_passing_hashes.add(phash)
                        acc[2] += 1.0
                    if outcome.attempt.attempt_id == res.best_attempt_id:
                        acc[4] += 1.0
                    if post_hoc_auditor is not None:
                        audited_passes += 1
                        try:
                            is_vacuous = bool(
                                post_hoc_auditor(task_entry.problem, outcome.attempt, rec)
                            )
                        except Exception:
                            # Fail closed if the independent auditor errors on a pass.
                            is_vacuous = True
                        if is_vacuous:
                            vacuous_passes_found += 1
                elif rec.verdict is Verdict.REJECTED_VACUOUS:
                    acc[5] += 1.0
                elif rec.verdict is Verdict.REJECTED_HOSTILE:
                    acc[6] += 1.0
                acc[7] += cost_by_contributor.get(outcome.attempt.contributor_id, 0.0)

                ev_key = f"L{int(rec.evidence_level)}:{rec.evidence_level.name}"
                evidence_counts[ev_key] = evidence_counts.get(ev_key, 0) + 1
                sandbox_tiers_set.add(rec.sandbox_kind.value)
                if rec.security_acceptance:
                    security_acceptance_count += 1

        tasks_total = len(task_results)
        per_family = tuple(
            FamilyBenchmarkStats(
                family=fam,
                attempts=int(vals[0]),
                pass_at_1_tasks=family_pass_at_1_tasks.get(fam, 0),
                pass_at_1_rate=family_pass_at_1_tasks.get(fam, 0) / tasks_total,
                passes=int(vals[1]),
                novel_passes=int(vals[2]),
                copied_passes=int(vals[3]),
                frontier_wins=int(vals[4]),
                vacuous_rejected=int(vals[5]),
                hostile_rejected=int(vals[6]),
                cost_usd=vals[7],
            )
            for fam, vals in sorted(family_acc.items())
        )

        threshold = self._config.risk1_max_vacuous_rate
        if post_hoc_auditor is None or audited_passes == 0:
            risk1_audit = Risk1AuditSummary(
                status="not_audited" if post_hoc_auditor is None else "no_passes_to_audit",
                audited_passes=0,
                vacuous_passes_found=None,
                vacuous_pass_rate=None,
                threshold_rate=threshold,
                gate_passed=None,
                grpo_export_frozen=False,
                grpo_export_allowed=False,
            )
        else:
            vac_rate = vacuous_passes_found / audited_passes
            gate_passed = vac_rate <= threshold
            risk1_audit = Risk1AuditSummary(
                status="audited",
                audited_passes=audited_passes,
                vacuous_passes_found=vacuous_passes_found,
                vacuous_pass_rate=vac_rate,
                threshold_rate=threshold,
                gate_passed=gate_passed,
                grpo_export_frozen=not gate_passed,
                grpo_export_allowed=gate_passed,
            )

        pass_at_1_count = sum(1 for r in task_results if r.pass_at_1)
        repaired_pass_count = sum(1 for r in task_results if r.repaired_pass)
        frontier_improvement_count = sum(1 for r in task_results if r.frontier_improved)
        novel_pass_count = sum(r.novel_passes for r in task_results)
        copied_pass_count = sum(r.copied_passes for r in task_results)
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
            novel_pass_count=novel_pass_count,
            copied_pass_count=copied_pass_count,
            vacuous_rejected_count=vacuous_rejected_count,
            hostile_rejected_count=hostile_rejected_count,
            risk1_audit=risk1_audit,
            total_attempts=total_attempts,
            total_repair_turns=total_repair_turns,
            total_cost_usd=total_cost_usd,
            cost_per_verified_pass=cost_per_pass,
            cost_per_frontier_gain=cost_per_gain,
            smithers_cache_hit_rate=smithers_cache_hit_rate,
            replay_verified=replay_verified,
            lineage_valid=lineage_valid,
            invariants_ok=invariants_ok,
            frontier_deterministic=frontier_deterministic,
            per_family_stats=per_family,
            task_results=tuple(task_results),
        )


def render_benchmark_markdown(report: ArenaBenchmarkReport) -> str:
    """Render a 7-question ``explain-the-number`` Markdown summary."""
    pass1_label = (
        "Arena any-participant pass@1"
        if report.mode == "multi_model_arena"
        else "Single-model pass@1"
    )
    audit = report.risk1_audit
    if audit.status != "audited":
        reason = (
            "no passes to audit"
            if audit.status == "no_passes_to_audit"
            else "no independent post-hoc auditor supplied"
        )
        audit_lines = [
            f"- Post-hoc vacuity audit: `{audit.status}` ({reason})",
            f"- Risk 1 threshold: <= {audit.threshold_rate * 100:.1f}%",
            f"- GRPO export allowed without override: `{audit.grpo_export_allowed}`",
        ]
    else:
        rate_str = (
            f"{audit.vacuous_pass_rate * 100:.2f}%"
            if audit.vacuous_pass_rate is not None
            else "n/a"
        )
        gate_label = "PASS" if audit.gate_passed else "FAIL (GRPO export frozen)"
        audit_lines = [
            f"- Post-hoc vacuity audit: `audited` ({audit.audited_passes} passes inspected)",
            f"- Vacuous passes found: {audit.vacuous_passes_found} ({rate_str}, threshold <= {audit.threshold_rate * 100:.1f}%)",
            f"- Risk 1 gate verdict: `{gate_label}`",
            f"- GRPO export frozen: `{audit.grpo_export_frozen}`",
        ]

    cache_str = (
        f"{report.smithers_cache_hit_rate * 100:.1f}%"
        if report.smithers_cache_hit_rate is not None
        else "not measured (direct Python arena runner)"
    )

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
        f"- {pass1_label}: {report.pass_at_1_count}/{report.tasks_total} ({report.pass_at_1_rate * 100:.1f}%)",
        f"- Repaired pass@K (K={report.max_repair_turns}, grafting_rounds={report.grafting_rounds}): "
        f"{report.repaired_pass_count}/{report.tasks_total} ({report.repaired_pass_rate * 100:.1f}%)",
        f"- Frontier improvements: {report.frontier_improvement_count}",
        f"- Novel vs. copied passes (anti-Sybil): novel={report.novel_pass_count}, copied={report.copied_pass_count}",
        "",
        "## 5. Anti-Vacuity and Risk 1 Gate",
        f"- `REJECTED_VACUOUS` caught: {report.vacuous_rejected_count}",
        f"- `REJECTED_HOSTILE` caught: {report.hostile_rejected_count}",
        *audit_lines,
        "",
        "## 6. Cost, Repair Turns, and Cache Accounting",
        f"- Total attempts: {report.total_attempts} (follow-up repair turns: {report.total_repair_turns})",
        f"- Total cost (USD): ${report.total_cost_usd:.4f}",
        f"- Cost per verified pass: "
        f"{f'${report.cost_per_verified_pass:.4f}' if report.cost_per_verified_pass is not None else 'n/a'}",
        f"- Cost per frontier gain: "
        f"{f'${report.cost_per_frontier_gain:.4f}' if report.cost_per_frontier_gain is not None else 'n/a'}",
        f"- Smithers cache hit rate: {cache_str}",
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
            f"- `{fam.family}`: attempts={fam.attempts}, "
            f"own_pass@1={fam.pass_at_1_tasks}/{report.tasks_total} ({fam.pass_at_1_rate * 100:.1f}%), "
            f"passes={fam.passes} (novel={fam.novel_passes}, copied={fam.copied_passes}), "
            f"frontier_wins={fam.frontier_wins}, vacuous_rejected={fam.vacuous_rejected}, "
            f"hostile_rejected={fam.hostile_rejected}, cost=${fam.cost_usd:.4f}"
        )
    return "\n".join(lines) + "\n"
