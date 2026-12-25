"""Tests for the Phase 2 External Frontier Multi-Pack Evaluation Harness."""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol, cast

import pytest
from pydantic import ValidationError

from swarmlab.adapters import (
    algo_opt_pack,
    yukon_commit_golf,
    yukon_consensus_fast,
    yukon_proximity_prize,
)
from swarmlab.adapters.frontier_eval_harness import (
    FRONTIER_PACK_IDS,
    MAX_JSON_DEPTH,
    MAX_JSON_INT,
    MIN_JSON_INT,
    ArmAggregateMetrics,
    ArmSpec,
    AttemptContext,
    BudgetConfigurationError,
    BudgetSpec,
    CandidateProposal,
    ComparisonScorecard,
    FrontierEvalError,
    FrontierEvalRun,
    PackTarget,
    PackVerificationError,
    PairwiseArmComparison,
    SplitIsolationError,
    SplitScorecard,
    TargetArmResult,
    VerificationOutcome,
    assert_no_never_train_payloads,
    atomic_write_json,
    atomic_write_text,
    evaluate_frontier_arms,
    export_train_records,
    load_eval_runs,
    log_improvement,
    parse_strict_json,
    render_scorecard_markdown,
    run_verified_frontier_eval,
    sanitize_display_text,
    summarize_frontier_runs,
    verify_frontier_packs,
)
from swarmlab.contracts.models import MetricDirection
from swarmlab.mcp.receipts import log_improvement as receipts_log_improvement

ROOT = Path(__file__).resolve().parents[1]


class _CliModule(Protocol):
    main: Callable[[Sequence[str] | None], int]


class _SpecLockModule(Protocol):
    check_all_problem_locks: Callable[..., list[str]]


def _load_script_module(module_name: str, rel_path: str) -> object:
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(module_name, ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        mod = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = mod
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = prev
    return mod


def _cli() -> _CliModule:
    return cast(
        _CliModule,
        _load_script_module("swarmlab_test_frontier_cli", "scripts/run_frontier_eval.py"),
    )


def _spec_lock() -> _SpecLockModule:
    return cast(
        _SpecLockModule,
        _load_script_module("swarmlab_test_frontier_spec_lock", "scripts/spec_lock.py"),
    )


def _copy_four_frontier_packs(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    problems_dir = repo / "problems"
    problems_dir.mkdir(parents=True)
    for pack_id in FRONTIER_PACK_IDS:
        shutil.copytree(ROOT / "problems" / pack_id, problems_dir / pack_id)
    return repo


# ---------------------------------------------------------------------------
# 1. Real repo verify-packs & lock/manifest verification
# ---------------------------------------------------------------------------


def test_real_repo_verify_all_four_frontier_packs() -> None:
    spec_lock = _spec_lock()
    registry = verify_frontier_packs(
        ROOT,
        spec_lock_checker=lambda r: spec_lock.check_all_problem_locks(
            r,
            require_pinned_packs=True,
        ),
    )
    assert registry.pack_ids == FRONTIER_PACK_IDS
    assert set(registry.packs.keys()) == set(FRONTIER_PACK_IDS)

    cg = registry.get_pack(yukon_commit_golf.PACK_ID)
    assert cg.default_track == yukon_commit_golf.DEFAULT_TRACK
    assert all(d is MetricDirection.MINIMIZE for d in cg.directions.values())
    assert len(cg.tracks) == 6

    cf = registry.get_pack(yukon_consensus_fast.PACK_ID)
    assert cf.default_track == "full"
    assert cf.directions == {"full": MetricDirection.MINIMIZE}
    assert cf.tracks[0].baseline_metric is None

    pp = registry.get_pack(yukon_proximity_prize.PACK_ID)
    assert pp.default_track == yukon_proximity_prize.DEFAULT_TRACK
    assert pp.directions["binary-irs-reduction-threshold-lower"] is MetricDirection.MAXIMIZE
    assert pp.directions["binary-irs-reduction-threshold-upper"] is MetricDirection.MINIMIZE
    assert pp.directions["irs-reduction-threshold-lower"] is MetricDirection.MAXIMIZE
    assert pp.directions["irs-reduction-threshold-upper"] is MetricDirection.MINIMIZE

    ao = registry.get_pack(algo_opt_pack.PACK_ID)
    assert ao.splits == ("train", "held_out")
    assert ao.task_counts == {"train": 16, "held_out": 16}
    assert all(d is MetricDirection.MAXIMIZE for d in ao.directions.values())
    assert ao.lock_sha256 == algo_opt_pack.LOCK_SHA256
    assert ao.manifest_sha256 == algo_opt_pack.MANIFEST_SHA256

    # Deterministic registry digest across repeated calls.
    registry_again = verify_frontier_packs(ROOT)
    assert registry_again.registry_sha256 == registry.registry_sha256


@pytest.mark.parametrize("pack_id", FRONTIER_PACK_IDS)
def test_tampered_lock_or_manifest_refused(tmp_path: Path, pack_id: str) -> None:
    repo = _copy_four_frontier_packs(tmp_path)
    # Clean 4-pack tree passes.
    assert len(verify_frontier_packs(repo).packs) == 4

    # Tamper lock.json -> fail closed.
    lock_path = repo / "problems" / pack_id / "lock.json"
    saved_lock = lock_path.read_bytes()
    lock_path.write_text(saved_lock.decode("utf-8") + " ", encoding="utf-8")
    with pytest.raises(PackVerificationError):
        verify_frontier_packs(repo)
    lock_path.write_bytes(saved_lock)

    # Tamper manifest.json -> fail closed.
    manifest_path = repo / "problems" / pack_id / "manifest.json"
    saved_manifest = manifest_path.read_bytes()
    manifest_path.write_text(saved_manifest.decode("utf-8") + "\n", encoding="utf-8")
    with pytest.raises(PackVerificationError):
        verify_frontier_packs(repo)
    manifest_path.write_bytes(saved_manifest)

    # Unexpected file in pack -> fail closed.
    rogue = repo / "problems" / pack_id / "extra.txt"
    rogue.write_text("tamper\n", encoding="utf-8")
    with pytest.raises(PackVerificationError):
        verify_frontier_packs(repo)
    rogue.unlink()

    assert len(verify_frontier_packs(repo).packs) == 4


def test_missing_pack_and_symlink_refusal(tmp_path: Path) -> None:
    repo = _copy_four_frontier_packs(tmp_path)

    # Missing required frontier pack fails closed.
    missing_repo = tmp_path / "missing_repo"
    shutil.copytree(repo, missing_repo)
    shutil.rmtree(missing_repo / "problems" / yukon_consensus_fast.PACK_ID)
    with pytest.raises(PackVerificationError):
        verify_frontier_packs(missing_repo)

    # Symlinked pack directory fails closed.
    sym_repo = tmp_path / "sym_repo"
    shutil.copytree(repo, sym_repo)
    real_pack = tmp_path / "external_pack"
    shutil.move(
        str(sym_repo / "problems" / yukon_commit_golf.PACK_ID),
        str(real_pack),
    )
    (sym_repo / "problems" / yukon_commit_golf.PACK_ID).symlink_to(real_pack)
    with pytest.raises(PackVerificationError):
        verify_frontier_packs(sym_repo)

    # Symlinked lock.json inside pack fails closed.
    sym_lock_repo = tmp_path / "sym_lock_repo"
    shutil.copytree(repo, sym_lock_repo)
    external_lock = tmp_path / "external_lock.json"
    lock_file = sym_lock_repo / "problems" / yukon_proximity_prize.PACK_ID / "lock.json"
    shutil.move(str(lock_file), str(external_lock))
    lock_file.symlink_to(external_lock)
    with pytest.raises(PackVerificationError):
        verify_frontier_packs(sym_lock_repo)

    # Symlinked problems/ root fails closed.
    sym_root = tmp_path / "sym_root"
    sym_root.mkdir()
    (sym_root / "problems").symlink_to(repo / "problems")
    with pytest.raises(PackVerificationError):
        verify_frontier_packs(sym_root)


# ---------------------------------------------------------------------------
# 2. Additive log_improvement parity & strict JSON / atomic write safety
# ---------------------------------------------------------------------------


def test_log_improvement_matches_receipts_and_is_additive() -> None:
    # MINIMIZE: 100 -> 50 -> 25 equals 100 -> 25
    step1 = log_improvement(MetricDirection.MINIMIZE, 100.0, 50.0)
    step2 = log_improvement(MetricDirection.MINIMIZE, 50.0, 25.0)
    total = log_improvement(MetricDirection.MINIMIZE, 100.0, 25.0)
    assert math.isclose(step1 + step2, total, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(
        total,
        receipts_log_improvement(MetricDirection.MINIMIZE, 100.0, 25.0),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    # Regression earns 0.0
    assert log_improvement(MetricDirection.MINIMIZE, 50.0, 80.0) == 0.0

    # MAXIMIZE: 1.0 -> 2.0 -> 6.0 equals 1.0 -> 6.0
    m1 = log_improvement(MetricDirection.MAXIMIZE, 1.0, 2.0)
    m2 = log_improvement(MetricDirection.MAXIMIZE, 2.0, 6.0)
    mtotal = log_improvement(MetricDirection.MAXIMIZE, 1.0, 6.0)
    assert math.isclose(m1 + m2, mtotal, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(
        mtotal,
        receipts_log_improvement(MetricDirection.MAXIMIZE, 1.0, 6.0),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    assert log_improvement(MetricDirection.MAXIMIZE, 6.0, 4.0) == 0.0

    # Non-positive / non-finite rejected fail-closed
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(FrontierEvalError):
            log_improvement(MetricDirection.MAXIMIZE, 1.0, bad)


def test_strict_json_and_atomic_write_security(tmp_path: Path) -> None:
    with pytest.raises(FrontierEvalError):
        parse_strict_json('{"a": 1, "a": 2}')
    with pytest.raises(FrontierEvalError):
        parse_strict_json('{"score": NaN}')
    with pytest.raises(FrontierEvalError):
        parse_strict_json('{"score": Infinity}')

    out_file = tmp_path / "nested" / "scorecard.json"
    atomic_write_json(out_file, {"b": 2, "a": 1})
    assert out_file.read_text(encoding="utf-8") == '{\n  "a": 1,\n  "b": 2\n}\n'

    # Reject NaN during atomic JSON serialization
    with pytest.raises(FrontierEvalError):
        atomic_write_json(tmp_path / "bad.json", {"x": float("nan")})

    # Refuse symlink output destination
    real_target = tmp_path / "real.txt"
    real_target.write_text("orig\n", encoding="utf-8")
    sym_target = tmp_path / "link.txt"
    sym_target.symlink_to(real_target)
    with pytest.raises(PackVerificationError):
        atomic_write_text(sym_target, "overwrite\n")
    assert real_target.read_text(encoding="utf-8") == "orig\n"


# ---------------------------------------------------------------------------
# 3. Matched-budget multi-arm evaluation (MINIMIZE + MAXIMIZE + anytime)
# ---------------------------------------------------------------------------


def test_multi_arm_matched_budget_minimize_and_maximize_evaluation() -> None:
    registry = verify_frontier_packs(ROOT)
    arms = (
        ArmSpec(arm_id="arm-x", label="Arm X (Frontier Search)"),
        ArmSpec(arm_id="arm-y", label="Arm Y (Baseline Agent)"),
    )
    targets = registry.build_targets(
        pack_ids=FRONTIER_PACK_IDS,
        tracks={
            yukon_commit_golf.PACK_ID: (yukon_commit_golf.DEFAULT_TRACK,),
            yukon_consensus_fast.PACK_ID: ("full",),
            yukon_proximity_prize.PACK_ID: (
                "binary-irs-reduction-threshold-lower",
                "binary-irs-reduction-threshold-upper",
            ),
            algo_opt_pack.PACK_ID: ("suffix_match", "graph_scc"),
        },
        algo_opt_split="train",
    )
    budgets = {
        yukon_commit_golf.PACK_ID: BudgetSpec(
            max_attempts=4, max_cost_usd=2.0, max_wall_seconds=120.0
        ),
        yukon_consensus_fast.PACK_ID: BudgetSpec(
            max_attempts=4, max_cost_usd=2.0, max_wall_seconds=120.0
        ),
        yukon_proximity_prize.PACK_ID: BudgetSpec(
            max_attempts=4, max_cost_usd=2.0, max_wall_seconds=120.0
        ),
        algo_opt_pack.PACK_ID: BudgetSpec(max_attempts=4, max_cost_usd=1.0, max_wall_seconds=60.0),
    }

    # Deterministic offline scores per (arm_id, pack_id, track_or_task, attempt_index)
    # None metric means verification failed.
    cg_base = float(yukon_commit_golf.get_track().baseline_product_score)
    schedule: dict[tuple[str, str], list[tuple[bool, float | None, float, float]]] = {
        # MINIMIZE with known baseline: arm-x improves twice (additive log(4)); arm-y once (log(2))
        ("arm-x", yukon_commit_golf.DEFAULT_TRACK): [
            (True, cg_base / 2.0, 0.25, 10.0),
            (False, None, 0.25, 10.0),
            (True, cg_base / 4.0, 0.25, 10.0),
            (True, cg_base / 3.0, 0.25, 10.0),  # worse than current best -> 0 gain
        ],
        ("arm-y", yukon_commit_golf.DEFAULT_TRACK): [
            (False, None, 0.25, 10.0),
            (True, cg_base / 2.0, 0.25, 10.0),
            (True, cg_base / 2.0, 0.25, 10.0),
            (True, cg_base / 2.0, 0.25, 10.0),
        ],
        # MINIMIZE with baseline_metric=None: first pass anchors at 200M ns, then improves
        ("arm-x", "full"): [
            (True, 200_000_000.0, 0.20, 15.0),
            (True, 100_000_000.0, 0.20, 15.0),
            (True, 80_000_000.0, 0.20, 15.0),
            (True, 90_000_000.0, 0.20, 15.0),
        ],
        ("arm-y", "full"): [
            (True, 200_000_000.0, 0.20, 15.0),
            (True, 160_000_000.0, 0.20, 15.0),
            (False, None, 0.20, 15.0),
            (True, 160_000_000.0, 0.20, 15.0),
        ],
        # MAXIMIZE (baseline 53.0)
        ("arm-x", "binary-irs-reduction-threshold-lower"): [
            (True, 60.0, 0.30, 20.0),
            (True, 68.0, 0.30, 20.0),
            (True, 64.0, 0.30, 20.0),
            (True, 72.0, 0.30, 20.0),
        ],
        ("arm-y", "binary-irs-reduction-threshold-lower"): [
            (True, 52.0, 0.30, 20.0),
            (True, 58.0, 0.30, 20.0),
            (True, 60.0, 0.30, 20.0),
            (True, 60.0, 0.30, 20.0),
        ],
        # MINIMIZE (baseline 128.0)
        ("arm-x", "binary-irs-reduction-threshold-upper"): [
            (True, 112.0, 0.30, 20.0),
            (True, 104.0, 0.30, 20.0),
            (True, 104.0, 0.30, 20.0),
            (True, 96.0, 0.30, 20.0),
        ],
        ("arm-y", "binary-irs-reduction-threshold-upper"): [
            (True, 128.0, 0.30, 20.0),
            (True, 120.0, 0.30, 20.0),
            (True, 118.0, 0.30, 20.0),
            (True, 118.0, 0.30, 20.0),
        ],
        # algo-opt-pack-v1 train tasks (MAXIMIZE, baseline 1.0)
        ("arm-x", "algo-opt-pack-v1:suffix_match"): [
            (True, 2.5, 0.10, 5.0),
            (True, 5.0, 0.10, 5.0),
            (True, 5.0, 0.10, 5.0),
            (True, 6.0, 0.10, 5.0),
        ],
        ("arm-y", "algo-opt-pack-v1:suffix_match"): [
            (False, None, 0.10, 5.0),
            (True, 2.0, 0.10, 5.0),
            (True, 2.5, 0.10, 5.0),
            (True, 2.5, 0.10, 5.0),
        ],
        ("arm-x", "algo-opt-pack-v1:graph_scc"): [
            (True, 3.0, 0.10, 5.0),
            (True, 6.0, 0.10, 5.0),
            (False, None, 0.10, 5.0),
            (True, 6.0, 0.10, 5.0),
        ],
        ("arm-y", "algo-opt-pack-v1:graph_scc"): [
            (True, 1.5, 0.10, 5.0),
            (True, 2.0, 0.10, 5.0),
            (True, 2.0, 0.10, 5.0),
            (True, 2.0, 0.10, 5.0),
        ],
    }

    def solver(ctx: AttemptContext) -> CandidateProposal | None:
        _, _, cost, wall = schedule[(ctx.arm.arm_id, ctx.target.track_or_task)][
            ctx.attempt_index - 1
        ]
        return CandidateProposal(
            candidate_id=f"{ctx.arm.arm_id}-{ctx.target.track_or_task}-a{ctx.attempt_index}",
            payload=f"patch for {ctx.target.track_or_task}",
            cost_usd=cost,
            wall_seconds=wall,
        )

    def verifier(ctx: AttemptContext, proposal: CandidateProposal) -> VerificationOutcome:
        ok, metric, _, _ = schedule[(ctx.arm.arm_id, ctx.target.track_or_task)][
            ctx.attempt_index - 1
        ]
        return VerificationOutcome(
            verified=ok,
            metric_value=metric,
            receipt_id=f"rcpt-{proposal.candidate_id}" if ok else None,
            failure_reason=None if ok else "verification_failed",
        )

    run = evaluate_frontier_arms(
        registry=registry,
        arms=arms,
        targets=targets,
        budgets=budgets,
        solver=solver,
        verifier=verifier,
        run_id="phase2-ab-001",
    )

    by_key = {(r.arm_id, r.track_or_task): r for r in run.results}

    # Check additive log_improvement & calls-to-first-improvement on commit-golf
    cg_x = by_key[("arm-x", yukon_commit_golf.DEFAULT_TRACK)]
    assert math.isclose(cg_x.cumulative_log_improvement, math.log(4.0), rel_tol=1e-12)
    assert cg_x.calls_to_first_improvement == 1
    assert cg_x.time_to_first_improvement_seconds == 10.0
    assert cg_x.improvement_count == 2
    assert cg_x.cost_per_verified_improvement is not None
    assert math.isclose(cg_x.cost_per_verified_improvement, 0.5, rel_tol=1e-12, abs_tol=1e-12)
    expected_traj = [math.log(2.0), math.log(2.0), math.log(4.0), math.log(4.0)]
    actual_traj = [p.cumulative_log_improvement for p in cg_x.anytime_trajectory]
    assert len(actual_traj) == len(expected_traj)
    assert all(
        math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
        for a, b in zip(actual_traj, expected_traj, strict=True)
    )

    cg_y = by_key[("arm-y", yukon_commit_golf.DEFAULT_TRACK)]
    assert math.isclose(cg_y.cumulative_log_improvement, math.log(2.0), rel_tol=1e-12)
    assert cg_y.calls_to_first_improvement == 2
    assert cg_y.time_to_first_improvement_seconds == 20.0

    # Check baseline_metric=None anchoring on yukon-consensus-fast
    cf_x = by_key[("arm-x", "full")]
    assert cf_x.baseline_metric is None
    assert cf_x.effective_baseline == 200_000_000.0
    assert cf_x.best_verified_metric == 80_000_000.0
    assert cf_x.calls_to_first_improvement == 2
    assert math.isclose(
        cf_x.cumulative_log_improvement,
        math.log(200_000_000.0 / 80_000_000.0),
        rel_tol=1e-12,
    )

    # Check MAXIMIZE proximity-prize lower track & MINIMIZE upper track
    pp_lo_x = by_key[("arm-x", "binary-irs-reduction-threshold-lower")]
    assert math.isclose(pp_lo_x.cumulative_log_improvement, math.log(72.0 / 53.0), rel_tol=1e-12)
    pp_up_x = by_key[("arm-x", "binary-irs-reduction-threshold-upper")]
    assert math.isclose(pp_up_x.cumulative_log_improvement, math.log(128.0 / 96.0), rel_tol=1e-12)

    # Summarize into split-segregated scorecard
    scorecard = summarize_frontier_runs([run], registry=registry)
    assert set(scorecard.by_split.keys()) == {"eval", "train"}
    assert "held_out" not in scorecard.by_split

    eval_split = scorecard.by_split["eval"]
    assert eval_split.never_train is False
    assert eval_split.pairwise_comparisons[0].winner == "arm-x"
    assert eval_split.pairwise_comparisons[0].arm_a_wins == 4
    assert eval_split.pairwise_comparisons[0].arm_b_wins == 0

    train_split = scorecard.by_split["train"]
    assert train_split.never_train is False
    assert train_split.pack_ids == (algo_opt_pack.PACK_ID,)
    assert train_split.pairwise_comparisons[0].winner == "arm-x"
    assert math.isclose(
        train_split.arm_summaries["arm-x"].total_log_improvement,
        math.log(6.0) + math.log(6.0),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )


def test_budget_caps_enforce_cost_wall_and_attempts_fail_closed() -> None:
    registry = verify_frontier_packs(ROOT)
    arm = ArmSpec(arm_id="arm-budget", label="Budget Test Arm")
    target = registry.build_targets(
        pack_ids=(yukon_proximity_prize.PACK_ID,),
        tracks={yukon_proximity_prize.PACK_ID: ("binary-irs-reduction-threshold-lower",)},
    )[0]

    # Exact float boundary: 3 attempts * 0.1 USD == 0.3 USD budget all accepted.
    run_exact = evaluate_frontier_arms(
        registry=registry,
        arms=(arm,),
        targets=(target,),
        budgets=BudgetSpec(max_attempts=5, max_cost_usd=0.3, max_wall_seconds=100.0),
        solver=lambda ctx: CandidateProposal(
            candidate_id=f"c{ctx.attempt_index}",
            cost_usd=0.1,
            wall_seconds=1.0,
        ),
        verifier=lambda ctx, _p: VerificationOutcome(
            verified=True,
            metric_value=53.0 + ctx.attempt_index,
        ),
    )
    res_exact = run_exact.results[0]
    assert res_exact.attempts_executed == 3
    assert res_exact.attempts_rejected_budget == 0
    assert res_exact.stop_reason == "max_cost_usd"
    assert res_exact.best_verified_metric == 56.0

    # Over-budget verifier cost rejects attempt and does NOT credit frontier.
    run_over_cost = evaluate_frontier_arms(
        registry=registry,
        arms=(arm,),
        targets=(target,),
        budgets=BudgetSpec(max_attempts=5, max_cost_usd=0.5, max_wall_seconds=100.0),
        solver=lambda ctx: CandidateProposal(
            candidate_id=f"c{ctx.attempt_index}",
            cost_usd=0.2,
            wall_seconds=1.0,
        ),
        verifier=lambda ctx, _p: VerificationOutcome(
            verified=True,
            metric_value=60.0 + ctx.attempt_index * 10.0,
            verifier_cost_usd=0.2 if ctx.attempt_index == 2 else 0.0,
        ),
    )
    res_cost = run_over_cost.results[0]
    # Attempt 1: 0.2 <= 0.5 accepted (score 70.0).
    # Attempt 2: 0.2 + (0.2 + 0.2) = 0.6 > 0.5 -> rejected!
    assert res_cost.attempts_executed == 1
    assert res_cost.attempts_rejected_budget == 1
    assert res_cost.best_verified_metric == 70.0
    assert res_cost.stop_reason == "max_cost_usd"

    # Wall-time cap enforcement.
    run_wall = evaluate_frontier_arms(
        registry=registry,
        arms=(arm,),
        targets=(target,),
        budgets=BudgetSpec(max_attempts=5, max_cost_usd=10.0, max_wall_seconds=25.0),
        solver=lambda ctx: CandidateProposal(
            candidate_id=f"w{ctx.attempt_index}",
            cost_usd=0.05,
            wall_seconds=10.0,
        ),
        verifier=lambda ctx, _p: VerificationOutcome(
            verified=True,
            metric_value=55.0 + ctx.attempt_index,
        ),
    )
    res_wall = run_wall.results[0]
    assert res_wall.attempts_executed == 2
    assert res_wall.attempts_rejected_budget == 1
    assert math.isclose(res_wall.total_wall_seconds, 20.0, rel_tol=1e-12, abs_tol=1e-12)
    assert res_wall.stop_reason == "max_wall_seconds"

    # Unmatched budget across arms is refused during summarization.
    arm_b = ArmSpec(arm_id="arm-other", label="Other Arm")
    run_b = evaluate_frontier_arms(
        registry=registry,
        arms=(arm_b,),
        targets=(target,),
        budgets=BudgetSpec(max_attempts=2, max_cost_usd=10.0, max_wall_seconds=25.0),
        solver=lambda ctx: CandidateProposal(candidate_id=f"b{ctx.attempt_index}"),
        verifier=lambda _ctx, _p: VerificationOutcome(verified=True, metric_value=60.0),
        run_id="run-unmatched",
    )
    with pytest.raises(BudgetConfigurationError):
        summarize_frontier_runs([run_wall, run_b], registry=registry)


# ---------------------------------------------------------------------------
# 4. algo-opt-pack-v1 split firewall & never_train protection
# ---------------------------------------------------------------------------


def test_algo_opt_split_firewall_and_never_train_isolation(tmp_path: Path) -> None:
    registry = verify_frontier_packs(ROOT)
    train_tasks = algo_opt_pack.load_tasks("train")
    held_out_tasks = algo_opt_pack.load_tasks("held_out", allow_held_out=True)
    assert len(train_tasks) == 16
    assert len(held_out_tasks) == 16
    sample_train = train_tasks[0].task_id
    sample_held_out = held_out_tasks[0].task_id

    # Default build_targets returns train only; held_out fails closed without allow_held_out=True.
    default_ao = registry.build_targets(pack_ids=(algo_opt_pack.PACK_ID,))
    assert len(default_ao) == 16
    assert all(t.split == "train" and not t.never_train for t in default_ao)

    with pytest.raises(SplitIsolationError):
        registry.build_targets(pack_ids=(algo_opt_pack.PACK_ID,), algo_opt_split="held_out")

    with pytest.raises(SplitIsolationError):
        registry.build_targets(
            pack_ids=(algo_opt_pack.PACK_ID,),
            tracks={algo_opt_pack.PACK_ID: (sample_held_out,)},
            allow_held_out=False,
        )

    # Even constructing a forged PackTarget calling a held_out task "train" fails closed.
    forged_target = PackTarget(
        pack_id=algo_opt_pack.PACK_ID,
        track_or_task=algo_opt_pack.canonical_task_id(sample_held_out),
        direction=MetricDirection.MAXIMIZE,
        metric_key="speedup",
        baseline_metric=1.0,
        split="train",
        never_train=False,
    )
    arm = ArmSpec(arm_id="arm-a", label="Arm A")
    budget = BudgetSpec(max_attempts=2, max_cost_usd=1.0, max_wall_seconds=30.0)
    with pytest.raises(SplitIsolationError):
        evaluate_frontier_arms(
            registry=registry,
            arms=(arm,),
            targets=(forged_target,),
            budgets=budget,
            solver=lambda _ctx: None,
            verifier=lambda _ctx, _p: VerificationOutcome(verified=False),
        )

    # Running train and held_out separately keeps summaries segregated and strips held_out payloads.
    secret_payload = "SUPER_SECRET_HELD_OUT_SOURCE_CODE_DO_NOT_EXPORT"
    _, train_run = run_verified_frontier_eval(
        ROOT,
        arms=(arm,),
        budgets=budget,
        pack_ids=(algo_opt_pack.PACK_ID,),
        tracks={algo_opt_pack.PACK_ID: (sample_train,)},
        algo_opt_split="train",
        allow_held_out=False,
        run_id="ao-train-run",
        solver=lambda ctx: CandidateProposal(
            candidate_id=f"tr-{ctx.attempt_index}",
            payload="train_code",
            cost_usd=0.05,
            wall_seconds=2.0,
        ),
        verifier=lambda _ctx, _p: VerificationOutcome(verified=True, metric_value=3.0),
    )
    _, held_out_run = run_verified_frontier_eval(
        ROOT,
        arms=(arm,),
        budgets=budget,
        pack_ids=(algo_opt_pack.PACK_ID,),
        tracks={algo_opt_pack.PACK_ID: (sample_held_out,)},
        algo_opt_split="held_out",
        allow_held_out=True,
        run_id="ao-held-out-run",
        solver=lambda ctx: CandidateProposal(
            candidate_id=f"ho-{ctx.attempt_index}",
            payload=secret_payload,
            cost_usd=0.05,
            wall_seconds=2.0,
        ),
        verifier=lambda _ctx, _p: VerificationOutcome(verified=True, metric_value=4.0),
    )

    # Secret held_out payload is NEVER serialized into run log or scorecard.
    held_out_json = json.dumps(held_out_run.model_dump(mode="json"))
    assert secret_payload not in held_out_json

    scorecard = summarize_frontier_runs([train_run, held_out_run], registry=registry)
    assert set(scorecard.by_split.keys()) == {"train", "held_out"}
    assert scorecard.by_split["train"].never_train is False
    assert scorecard.by_split["train"].arm_summaries["arm-a"].targets_evaluated == 1
    assert math.isclose(
        scorecard.by_split["train"].arm_summaries["arm-a"].total_log_improvement,
        math.log(3.0),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    assert scorecard.by_split["held_out"].never_train is True
    assert scorecard.by_split["held_out"].arm_summaries["arm-a"].targets_evaluated == 1
    assert math.isclose(
        scorecard.by_split["held_out"].arm_summaries["arm-a"].total_log_improvement,
        math.log(4.0),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )

    # export_train_records never exports held_out results.
    exported = export_train_records(
        [train_run, held_out_run],
        held_out_task_ids=registry.held_out_task_ids(),
    )
    assert len(exported) == 1
    assert exported[0].track_or_task == algo_opt_pack.canonical_task_id(sample_train)
    assert exported[0].split == "train"
    assert exported[0].never_train is False

    # Injecting a payload key into a held_out run JSON file fails closed on load.
    bad_payload_file = tmp_path / "leaked_held_out.json"
    leaked_dict = held_out_run.model_dump(mode="json")
    cast(list[dict[str, object]], leaked_dict["results"])[0]["payload"] = secret_payload
    atomic_write_json(bad_payload_file, leaked_dict)
    with pytest.raises(SplitIsolationError):
        load_eval_runs(bad_payload_file, registry=registry)

    # Relabeling a known held_out task as train inside a run file fails closed on load.
    mislabeled_file = tmp_path / "mislabeled.json"
    mislabeled_dict = held_out_run.model_dump(mode="json")
    cast(list[dict[str, object]], mislabeled_dict["targets"])[0]["split"] = "train"
    cast(list[dict[str, object]], mislabeled_dict["targets"])[0]["never_train"] = False
    cast(list[dict[str, object]], mislabeled_dict["results"])[0]["split"] = "train"
    cast(list[dict[str, object]], mislabeled_dict["results"])[0]["never_train"] = False
    atomic_write_json(mislabeled_file, mislabeled_dict)
    with pytest.raises(SplitIsolationError):
        load_eval_runs(mislabeled_file, registry=registry)

    # Direct helper check on raw dict.
    with pytest.raises(SplitIsolationError):
        assert_no_never_train_payloads(
            {"split": "held_out", "never_train": True, "patch_diff": "diff --git ..."}
        )


# ---------------------------------------------------------------------------
# 5. CLI end-to-end tests (verify-packs and summarize)
# ---------------------------------------------------------------------------


def test_cli_verify_packs_and_summarize_end_to_end(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli = _cli()

    # 1. verify-packs --root ROOT --json (in-process)
    rc = cli.main(["verify-packs", "--root", str(ROOT), "--json", "--require-all-repo-packs"])
    assert rc == 0
    captured = capsys.readouterr()
    manifest_obj = cast(dict[str, object], parse_strict_json(captured.out))
    assert manifest_obj["pack_ids"] == list(FRONTIER_PACK_IDS)
    packs_map = cast(dict[str, object], manifest_obj["packs"])
    assert set(packs_map.keys()) == set(FRONTIER_PACK_IDS)

    # 2. verify-packs via real subprocess against real repo
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            str(ROOT / "scripts" / "run_frontier_eval.py"),
            "verify-packs",
            "--root",
            str(ROOT),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    sub_manifest = cast(dict[str, object], parse_strict_json(proc.stdout))
    assert sub_manifest["registry_sha256"] == manifest_obj["registry_sha256"]

    # 3. verify-packs fails closed (exit 1) on tampered synthetic repo
    tampered_repo = _copy_four_frontier_packs(tmp_path)
    (tampered_repo / "problems" / yukon_commit_golf.PACK_ID / "lock.json").write_text(
        '{"tampered": true}\n',
        encoding="utf-8",
    )
    rc_bad = cli.main(["verify-packs", "--root", str(tampered_repo)])
    assert rc_bad == 1
    assert "verify-packs failed" in capsys.readouterr().err

    # 4. summarize --runs PATH --out-json --out-md end-to-end
    arms = (
        ArmSpec(arm_id="arm-alpha", label="Alpha"),
        ArmSpec(arm_id="arm-beta", label="Beta"),
    )
    budget = BudgetSpec(max_attempts=2, max_cost_usd=1.0, max_wall_seconds=30.0)
    _, eval_run = run_verified_frontier_eval(
        ROOT,
        arms=arms,
        budgets=budget,
        pack_ids=(yukon_commit_golf.PACK_ID, yukon_proximity_prize.PACK_ID),
        tracks={
            yukon_commit_golf.PACK_ID: (yukon_commit_golf.DEFAULT_TRACK,),
            yukon_proximity_prize.PACK_ID: ("binary-irs-reduction-threshold-lower",),
        },
        run_id="cli-e2e-run",
        solver=lambda ctx: CandidateProposal(
            candidate_id=f"{ctx.arm.arm_id}-{ctx.attempt_index}",
            cost_usd=0.1,
            wall_seconds=4.0,
        ),
        verifier=lambda ctx, _p: VerificationOutcome(
            verified=True,
            metric_value=(
                float(yukon_commit_golf.get_track().baseline_product_score)
                / (4.0 if ctx.arm.arm_id == "arm-alpha" else 2.0)
                if ctx.target.pack_id == yukon_commit_golf.PACK_ID
                else (70.0 if ctx.arm.arm_id == "arm-alpha" else 60.0)
            ),
        ),
    )

    runs_dir = tmp_path / "runs"
    run_file = runs_dir / "run_01.json"
    atomic_write_json(run_file, eval_run.model_dump(mode="json"))

    out_json = tmp_path / "out" / "scorecard.json"
    out_md = tmp_path / "out" / "scorecard.md"
    rc_sum = cli.main(
        [
            "summarize",
            "--runs",
            str(runs_dir),
            "--root",
            str(ROOT),
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ]
    )
    assert rc_sum == 0
    assert out_json.is_file()
    assert out_md.is_file()

    sc_json_1 = out_json.read_text(encoding="utf-8")
    sc_md_1 = out_md.read_text(encoding="utf-8")
    parsed_sc = cast(dict[str, object], parse_strict_json(sc_json_1))
    assert parsed_sc["arms"] == ["arm-alpha", "arm-beta"]
    assert "arm-alpha" in sc_md_1
    assert "\u2014" not in sc_md_1  # No em dashes in rendered markdown.

    # Re-running summarize is byte-for-byte deterministic.
    rc_sum_2 = cli.main(
        [
            "summarize",
            "--runs",
            str(run_file),
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ]
    )
    assert rc_sum_2 == 0
    assert out_json.read_text(encoding="utf-8") == sc_json_1
    assert out_md.read_text(encoding="utf-8") == sc_md_1

    # Markdown renderer matches file output.
    loaded_runs = load_eval_runs(run_file)
    assert isinstance(loaded_runs[0], FrontierEvalRun)
    assert render_scorecard_markdown(summarize_frontier_runs(loaded_runs)) == sc_md_1

    # Duplicate-key JSON run file fails closed (exit 1).
    dup_file = tmp_path / "dup.json"
    dup_file.write_text(
        '{"kind": "swarmlab.frontier_eval_run.v1", "kind": "dup"}\n', encoding="utf-8"
    )
    assert cli.main(["summarize", "--runs", str(dup_file)]) == 1
    assert "summarize failed" in capsys.readouterr().err

    # JSONL run file loads deterministically and matches JSON file scorecard.
    jsonl_file = tmp_path / "runs.jsonl"
    jsonl_file.write_text(
        json.dumps(eval_run.model_dump(mode="json"), sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    out_jsonl_sc = tmp_path / "out" / "scorecard_from_jsonl.json"
    assert cli.main(["summarize", "--runs", str(jsonl_file), "--out-json", str(out_jsonl_sc)]) == 0
    assert out_jsonl_sc.read_text(encoding="utf-8") == sc_json_1

    # Symlinked --runs input fails closed (exit 1).
    sym_runs = tmp_path / "sym_runs.json"
    sym_runs.symlink_to(run_file)
    assert cli.main(["summarize", "--runs", str(sym_runs)]) == 1
    assert "summarize failed" in capsys.readouterr().err

    # Symlinked --out-json target fails closed (exit 1).
    real_out = tmp_path / "real_out.json"
    real_out.write_text("{}\n", encoding="utf-8")
    sym_out = tmp_path / "sym_out.json"
    sym_out.symlink_to(real_out)
    assert cli.main(["summarize", "--runs", str(run_file), "--out-json", str(sym_out)]) == 1
    assert real_out.read_text(encoding="utf-8") == "{}\n"


# ---------------------------------------------------------------------------
# 6. R1 Regression Tests (P1-1 through P2-4)
# ---------------------------------------------------------------------------


def test_p1_1_consensus_fast_baseline_none_no_ranking_inversion() -> None:
    registry = verify_frontier_packs(ROOT)
    target = registry.build_targets(pack_ids=(yukon_consensus_fast.PACK_ID,))[0]
    assert target.baseline_metric is None
    budget = BudgetSpec(max_attempts=2, max_cost_usd=2.0, max_wall_seconds=60.0)
    arms = (
        ArmSpec(arm_id="arm-a", label="Strong Single-Shot Arm"),
        ArmSpec(arm_id="arm-b", label="Weak Two-Step Arm"),
    )
    # arm-a achieves 100 ns immediately (self-anchored cumulative_log_improvement=0.0);
    # arm-b starts at 1000 ns and improves to 500 ns (self-anchored log=ln(2)=0.693).
    # arm-a is 5x better and MUST win both head-to-head and aggregate ranking.
    scores: dict[str, list[float]] = {
        "arm-a": [100.0],
        "arm-b": [1000.0, 500.0],
    }

    def solver(ctx: AttemptContext) -> CandidateProposal | None:
        arm_scores = scores[ctx.arm.arm_id]
        if ctx.attempt_index > len(arm_scores):
            return None
        return CandidateProposal(
            candidate_id=f"{ctx.arm.arm_id}-{ctx.attempt_index}",
            cost_usd=0.1,
            wall_seconds=5.0,
        )

    def verifier(ctx: AttemptContext, _p: CandidateProposal) -> VerificationOutcome:
        return VerificationOutcome(
            verified=True,
            metric_value=scores[ctx.arm.arm_id][ctx.attempt_index - 1],
        )

    run = evaluate_frontier_arms(
        registry=registry,
        arms=arms,
        targets=(target,),
        budgets=budget,
        solver=solver,
        verifier=verifier,
        run_id="p1-1-ranking-check",
    )
    scorecard = summarize_frontier_runs([run], registry=registry)
    eval_sc = scorecard.by_split["eval"]
    cmp_row = eval_sc.pairwise_comparisons[0]
    assert cmp_row.arm_a == "arm-a"
    assert cmp_row.arm_b == "arm-b"
    assert cmp_row.arm_a_wins == 1
    assert cmp_row.arm_b_wins == 0
    assert cmp_row.ties == 0
    assert cmp_row.winner == "arm-a"
    assert math.isclose(cmp_row.delta_total_log_improvement, math.log(5.0), rel_tol=1e-12)
    assert (
        eval_sc.arm_summaries["arm-a"].total_log_improvement
        > eval_sc.arm_summaries["arm-b"].total_log_improvement
    )
    assert math.isclose(
        eval_sc.arm_summaries["arm-a"].total_log_improvement
        - eval_sc.arm_summaries["arm-b"].total_log_improvement,
        math.log(5.0),
        rel_tol=1e-12,
    )

    # Also verify verified single-shot [100] beats an arm with zero verified attempts.
    run_vs_fail = evaluate_frontier_arms(
        registry=registry,
        arms=arms,
        targets=(target,),
        budgets=budget,
        solver=lambda ctx: (
            CandidateProposal(candidate_id=f"{ctx.arm.arm_id}-{ctx.attempt_index}", cost_usd=0.1)
            if ctx.attempt_index == 1
            else None
        ),
        verifier=lambda ctx, _p: (
            VerificationOutcome(verified=True, metric_value=100.0)
            if ctx.arm.arm_id == "arm-a"
            else VerificationOutcome(verified=False, failure_reason="compile_error")
        ),
        run_id="p1-1-vs-fail",
    )
    sc_fail = summarize_frontier_runs([run_vs_fail], registry=registry)
    assert sc_fail.by_split["eval"].pairwise_comparisons[0].winner == "arm-a"
    assert sc_fail.by_split["eval"].pairwise_comparisons[0].arm_a_wins == 1


def test_p1_2_summarize_recomputes_aggregates_enforces_caps_and_verifies_registry(
    tmp_path: Path,
) -> None:
    registry = verify_frontier_packs(ROOT)
    arm = ArmSpec(arm_id="arm-check", label="Integrity Arm")
    budget = BudgetSpec(max_attempts=2, max_cost_usd=1.0, max_wall_seconds=20.0)
    _, valid_run = run_verified_frontier_eval(
        ROOT,
        arms=(arm,),
        budgets=budget,
        pack_ids=(yukon_proximity_prize.PACK_ID,),
        tracks={yukon_proximity_prize.PACK_ID: ("binary-irs-reduction-threshold-lower",)},
        run_id="p1-2-base",
        solver=lambda ctx: CandidateProposal(
            candidate_id=f"c{ctx.attempt_index}",
            cost_usd=0.25,
            wall_seconds=4.0,
        ),
        verifier=lambda ctx, _p: VerificationOutcome(
            verified=True,
            metric_value=60.0 if ctx.attempt_index == 1 else 70.0,
        ),
    )

    # Legitimate single-pack subset registry_sha256 validates cleanly against full 4-pack registry.
    sc_ok = summarize_frontier_runs([valid_run], registry=registry)
    assert sc_ok.arms == ("arm-check",)

    base_dict = valid_run.model_dump(mode="json")

    # 1. Every fabricated aggregate field must fail closed on load AND summarize.
    fabricated_mutations: list[tuple[str, object]] = [
        ("attempts_executed", 1),
        ("verified_attempts", 1),
        ("improvement_count", 1),
        ("best_verified_metric", 120.0),
        ("cumulative_log_improvement", 9.99),
        ("total_cost_usd", 0.01),
        ("total_wall_seconds", 0.5),
        ("calls_to_first_improvement", 2),
        ("time_to_first_improvement_seconds", 99.0),
        ("cost_to_first_improvement_usd", 0.01),
        ("cost_per_verified_improvement", 0.001),
        ("cost_per_unit_log_improvement", 0.001),
    ]
    for field_name, fake_val in fabricated_mutations:
        tampered = json.loads(json.dumps(base_dict))
        tampered["results"][0][field_name] = fake_val
        bad_file = tmp_path / f"fab_{field_name}.json"
        atomic_write_json(bad_file, tampered)
        with pytest.raises(FrontierEvalError):
            load_eval_runs(bad_file, registry=registry)
        tampered_run = FrontierEvalRun.model_validate_json(json.dumps(tampered))
        with pytest.raises(FrontierEvalError):
            summarize_frontier_runs([tampered_run], registry=registry)

    # 2. Budget cap violations fail closed (cost, wall, attempts).
    over_budget_cases = [
        {"max_attempts": 1, "max_cost_usd": 1.0, "max_wall_seconds": 20.0},
        {"max_attempts": 2, "max_cost_usd": 0.3, "max_wall_seconds": 20.0},
        {"max_attempts": 2, "max_cost_usd": 1.0, "max_wall_seconds": 5.0},
    ]
    for idx, tight_budget in enumerate(over_budget_cases):
        tampered = json.loads(json.dumps(base_dict))
        tampered["budgets"][
            f"{yukon_proximity_prize.PACK_ID}:binary-irs-reduction-threshold-lower"
        ] = tight_budget
        tampered["results"][0]["budget"] = tight_budget
        tampered_run = FrontierEvalRun.model_validate_json(json.dumps(tampered))
        with pytest.raises(BudgetConfigurationError):
            summarize_frontier_runs([tampered_run], registry=registry)
        bad_file = tmp_path / f"over_cap_{idx}.json"
        atomic_write_json(bad_file, tampered)
        with pytest.raises(BudgetConfigurationError):
            load_eval_runs(bad_file, registry=registry)

    # 3. Empty declared arms / targets / budgets rejected fail-closed.
    for empty_key in ("arms", "targets", "budgets"):
        tampered = json.loads(json.dumps(base_dict))
        tampered[empty_key] = {} if empty_key == "budgets" else []
        tampered_run = FrontierEvalRun.model_validate_json(json.dumps(tampered))
        with pytest.raises(FrontierEvalError):
            summarize_frontier_runs([tampered_run], registry=registry)

    # 4. Non-algo-opt pack target tampering (unknown track on yukon-proximity-prize) rejected.
    tampered_track = json.loads(json.dumps(base_dict))
    tampered_track["targets"][0]["track_or_task"] = "nonexistent-track"
    tampered_track["results"][0]["track_or_task"] = "nonexistent-track"
    tampered_track["budgets"] = {
        f"{yukon_proximity_prize.PACK_ID}:nonexistent-track": budget.model_dump()
    }
    with pytest.raises(PackVerificationError):
        summarize_frontier_runs(
            [FrontierEvalRun.model_validate_json(json.dumps(tampered_track))],
            registry=registry,
        )

    # 5. Forged registry_sha256 rejected against authoritative --root registry.
    tampered_digest = json.loads(json.dumps(base_dict))
    tampered_digest["registry_sha256"] = "0" * 64
    bad_digest_file = tmp_path / "forged_digest.json"
    atomic_write_json(bad_digest_file, tampered_digest)
    with pytest.raises(PackVerificationError):
        load_eval_runs(bad_digest_file, registry=registry)
    cli = _cli()
    assert cli.main(["summarize", "--runs", str(bad_digest_file), "--root", str(ROOT)]) == 1


def test_p1_3_forged_baseline_metric_and_metric_key_rejected() -> None:
    registry = verify_frontier_packs(ROOT)
    arm = ArmSpec(arm_id="arm-a", label="Arm A")
    budget = BudgetSpec(max_attempts=1, max_cost_usd=1.0, max_wall_seconds=10.0)

    # Forged (lowered/inflated) baseline_metric on proximity-prize rejected.
    forged_baseline = PackTarget(
        pack_id=yukon_proximity_prize.PACK_ID,
        track_or_task="binary-irs-reduction-threshold-lower",
        direction=MetricDirection.MAXIMIZE,
        metric_key="score",
        baseline_metric=1.0,  # authoritative baseline is 53.0
        split="eval",
        never_train=False,
    )
    with pytest.raises(PackVerificationError):
        evaluate_frontier_arms(
            registry=registry,
            arms=(arm,),
            targets=(forged_baseline,),
            budgets=budget,
            solver=lambda _ctx: None,
            verifier=lambda _ctx, _p: VerificationOutcome(verified=False),
        )

    # Forged non-None baseline_metric on yukon-consensus-fast rejected.
    forged_cf_baseline = PackTarget(
        pack_id=yukon_consensus_fast.PACK_ID,
        track_or_task="full",
        direction=MetricDirection.MINIMIZE,
        metric_key="latency_ns",
        baseline_metric=999_999_999.0,  # authoritative baseline is None
        split="eval",
        never_train=False,
    )
    with pytest.raises(PackVerificationError):
        evaluate_frontier_arms(
            registry=registry,
            arms=(arm,),
            targets=(forged_cf_baseline,),
            budgets=budget,
            solver=lambda _ctx: None,
            verifier=lambda _ctx, _p: VerificationOutcome(verified=False),
        )

    # Bogus metric_key rejected.
    forged_metric_key = PackTarget(
        pack_id=yukon_commit_golf.PACK_ID,
        track_or_task=yukon_commit_golf.DEFAULT_TRACK,
        direction=MetricDirection.MINIMIZE,
        metric_key="bogus_key",
        baseline_metric=float(yukon_commit_golf.get_track().baseline_product_score),
        split="eval",
        never_train=False,
    )
    with pytest.raises(PackVerificationError):
        evaluate_frontier_arms(
            registry=registry,
            arms=(arm,),
            targets=(forged_metric_key,),
            budgets=budget,
            solver=lambda _ctx: None,
            verifier=lambda _ctx, _p: VerificationOutcome(verified=False),
        )


def test_p1_4_identifier_validation_and_markdown_terminal_escape_defense(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    injected = "evil\n\n## INJECTED\n\x1b[2J"
    registry = verify_frontier_packs(ROOT)
    target = registry.build_targets(pack_ids=(yukon_consensus_fast.PACK_ID,))[0]
    budget = BudgetSpec(max_attempts=1, max_cost_usd=1.0, max_wall_seconds=10.0)
    good_arm = ArmSpec(arm_id="arm-safe", label="Safe Arm")

    # Strict identifier regex blocks injection at every model boundary.
    with pytest.raises(ValidationError):
        ArmSpec(arm_id=injected, label="Bad")
    with pytest.raises(ValidationError):
        PackTarget(
            pack_id=yukon_consensus_fast.PACK_ID,
            track_or_task=injected,
            direction=MetricDirection.MINIMIZE,
            metric_key="latency_ns",
            split="eval",
            never_train=False,
        )
    with pytest.raises(FrontierEvalError):
        evaluate_frontier_arms(
            registry=registry,
            arms=(good_arm,),
            targets=(target,),
            budgets=budget,
            solver=lambda _ctx: None,
            verifier=lambda _ctx, _p: VerificationOutcome(verified=False),
            run_id=injected,
        )

    # CLI summarize rejects injected run_id / arm_id in JSON file AND sanitizes stderr output.
    _, good_run = run_verified_frontier_eval(
        ROOT,
        arms=(good_arm,),
        budgets=budget,
        pack_ids=(yukon_consensus_fast.PACK_ID,),
        run_id="safe-run",
        solver=lambda _ctx: None,
        verifier=lambda _ctx, _p: VerificationOutcome(verified=False),
    )
    bad_json = good_run.model_dump(mode="json")
    bad_json["run_id"] = injected
    bad_file = tmp_path / "injected_run.json"
    atomic_write_json(bad_file, bad_json)
    cli = _cli()
    assert cli.main(["summarize", "--runs", str(bad_file), "--root", str(ROOT)]) == 1
    err = capsys.readouterr().err
    assert "\x1b" not in err
    assert "\n## INJECTED" not in err

    # Defense-in-depth: Markdown renderer & sanitize_display_text neutralize escape payloads
    # even on an unvalidated model_construct scorecard.
    assert "\x1b" not in sanitize_display_text(injected)
    assert "\n" not in sanitize_display_text(injected)
    unvalidated_metrics = ArmAggregateMetrics.model_construct(
        arm_id=injected,
        targets_evaluated=1,
        targets_improved=0,
        total_attempts=1,
        verified_attempts=1,
        total_improvements=0,
        total_cost_usd=0.1,
        total_wall_seconds=1.0,
        rejected_cost_usd=0.0,
        rejected_wall_seconds=0.0,
        total_log_improvement=0.0,
        mean_log_improvement=0.0,
    )
    unvalidated_split = SplitScorecard.model_construct(
        split="eval",
        never_train=False,
        pack_ids=(injected,),
        arms=(injected,),
        arm_summaries={injected: unvalidated_metrics},
        per_pack={injected: {injected: unvalidated_metrics}},
        pairwise_comparisons=(
            PairwiseArmComparison.model_construct(
                arm_a=injected,
                arm_b="arm-safe",
                shared_targets=1,
                arm_a_wins=0,
                arm_b_wins=0,
                ties=1,
                delta_total_log_improvement=0.0,
                delta_total_cost_usd=0.0,
                winner=injected,
            ),
        ),
    )
    unvalidated_sc = ComparisonScorecard.model_construct(
        registry_sha256="a" * 64,
        run_ids=(injected,),
        pack_ids=(injected,),
        arms=(injected,),
        by_split={"eval": unvalidated_split},
        scorecard_sha256="b" * 64,
    )
    rendered = render_scorecard_markdown(unvalidated_sc)
    assert "\x1b" not in rendered
    assert "\x1b[2J" not in rendered
    assert not any(line.startswith("## INJECTED") for line in rendered.splitlines())


def test_p1_5_export_train_records_and_load_fail_closed_without_registry(tmp_path: Path) -> None:
    registry = verify_frontier_packs(ROOT)
    arm = ArmSpec(arm_id="arm-a", label="Arm A")
    budget = BudgetSpec(max_attempts=1, max_cost_usd=1.0, max_wall_seconds=10.0)
    _, held_out_run = run_verified_frontier_eval(
        ROOT,
        arms=(arm,),
        budgets=budget,
        pack_ids=(algo_opt_pack.PACK_ID,),
        tracks={algo_opt_pack.PACK_ID: ("longest_lis",)},
        algo_opt_split="held_out",
        allow_held_out=True,
        run_id="p1-5-held-out",
        solver=lambda ctx: CandidateProposal(candidate_id=f"c{ctx.attempt_index}", cost_usd=0.05),
        verifier=lambda _ctx, _p: VerificationOutcome(verified=True, metric_value=2.0),
    )

    # Relabel longest_lis (a held_out task) as train / never_train=False.
    relabeled_dict = held_out_run.model_dump(mode="json")
    relabeled_dict["targets"][0]["split"] = "train"
    relabeled_dict["targets"][0]["never_train"] = False
    relabeled_dict["results"][0]["split"] = "train"
    relabeled_dict["results"][0]["never_train"] = False
    relabeled_run = FrontierEvalRun.model_validate_json(json.dumps(relabeled_dict))

    # Fail-closed: calling export_train_records without registry or held_out_task_ids MUST fail.
    with pytest.raises(SplitIsolationError):
        export_train_records(relabeled_run)
    with pytest.raises(SplitIsolationError):
        export_train_records(relabeled_run, held_out_task_ids=frozenset())
    with pytest.raises(SplitIsolationError):
        export_train_records(relabeled_run, registry=registry)

    # Fail-closed: load_eval_runs without registry on an algo-opt-pack-v1 file MUST fail.
    relabeled_file = tmp_path / "relabeled_longest_lis.json"
    atomic_write_json(relabeled_file, relabeled_dict)
    with pytest.raises(SplitIsolationError):
        load_eval_runs(relabeled_file)

    # Even a legitimate train run requires an authoritative registry or held_out_task_ids.
    _, train_run = run_verified_frontier_eval(
        ROOT,
        arms=(arm,),
        budgets=budget,
        pack_ids=(algo_opt_pack.PACK_ID,),
        tracks={algo_opt_pack.PACK_ID: ("suffix_match",)},
        algo_opt_split="train",
        run_id="p1-5-train",
        solver=lambda ctx: CandidateProposal(candidate_id=f"t{ctx.attempt_index}", cost_usd=0.05),
        verifier=lambda _ctx, _p: VerificationOutcome(verified=True, metric_value=2.0),
    )
    with pytest.raises(SplitIsolationError):
        export_train_records(train_run)
    exported = export_train_records([train_run, held_out_run], registry=registry)
    assert len(exported) == 1
    assert exported[0].track_or_task == "algo-opt-pack-v1:suffix_match"


def test_p2_1_strict_json_float_overflow_int_bounds_and_recursion_error(tmp_path: Path) -> None:
    # Float overflow (1e999 / -1e999) rejected fail-closed.
    with pytest.raises(FrontierEvalError):
        parse_strict_json('{"score": 1e999}')
    with pytest.raises(FrontierEvalError):
        parse_strict_json('{"score": -1e999}')

    # 64-bit integer bounds enforced; huge digit strings rejected without crashing.
    assert parse_strict_json(f'{{"max": {MAX_JSON_INT}, "min": {MIN_JSON_INT}}}') == {
        "max": MAX_JSON_INT,
        "min": MIN_JSON_INT,
    }
    with pytest.raises(FrontierEvalError):
        parse_strict_json(f'{{"too_big": {MAX_JSON_INT + 1}}}')
    with pytest.raises(FrontierEvalError):
        parse_strict_json(f'{{"too_small": {MIN_JSON_INT - 1}}}')
    with pytest.raises(FrontierEvalError):
        parse_strict_json('{"huge": ' + "9" * 5000 + "}")

    # Depth exceeding MAX_JSON_DEPTH and extreme RecursionError depth both normalize to FrontierEvalError.
    with pytest.raises(FrontierEvalError):
        parse_strict_json("[" * (MAX_JSON_DEPTH + 5) + "]" * (MAX_JSON_DEPTH + 5))
    with pytest.raises(FrontierEvalError):
        parse_strict_json("[" * 2500 + "]" * 2500)

    # CLI exits cleanly with code 1 and zero Python tracebacks on overflow & deep recursion inputs.
    for name, payload in (
        ("overflow.json", '{"score": 1e999}\n'),
        ("deep.json", "[" * 2500 + "]" * 2500 + "\n"),
    ):
        bad_file = tmp_path / name
        bad_file.write_text(payload, encoding="utf-8")
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                str(ROOT / "scripts" / "run_frontier_eval.py"),
                "summarize",
                "--runs",
                str(bad_file),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 1
        assert "Traceback" not in proc.stderr
        assert "summarize failed" in proc.stderr


def test_p2_2_over_budget_rejected_spend_recorded_and_counted_in_efficiency() -> None:
    registry = verify_frontier_packs(ROOT)
    arm = ArmSpec(arm_id="arm-spend", label="Spend Arm")
    target = registry.build_targets(
        pack_ids=(yukon_proximity_prize.PACK_ID,),
        tracks={yukon_proximity_prize.PACK_ID: ("binary-irs-reduction-threshold-lower",)},
    )[0]
    budget = BudgetSpec(max_attempts=4, max_cost_usd=0.5, max_wall_seconds=100.0)

    # Attempt 1: solver 0.20 + verifier 0.00 = 0.20 (accepted, metric 106.0 -> log(2.0)).
    # Attempt 2: solver 0.20 + verifier 0.30 = 0.50 -> 0.20 + 0.50 = 0.70 > 0.50 (rejected!).
    run = evaluate_frontier_arms(
        registry=registry,
        arms=(arm,),
        targets=(target,),
        budgets=budget,
        solver=lambda ctx: CandidateProposal(
            candidate_id=f"c{ctx.attempt_index}",
            cost_usd=0.20,
            wall_seconds=3.0,
        ),
        verifier=lambda ctx, _p: VerificationOutcome(
            verified=True,
            metric_value=106.0 if ctx.attempt_index == 1 else 120.0,
            verifier_cost_usd=0.30 if ctx.attempt_index == 2 else 0.0,
            verifier_wall_seconds=7.0 if ctx.attempt_index == 2 else 0.0,
        ),
        run_id="p2-2-rejected-spend",
    )
    res = run.results[0]
    assert res.attempts_executed == 1
    assert res.attempts_rejected_budget == 1
    assert math.isclose(res.total_cost_usd, 0.20, rel_tol=1e-12)
    assert math.isclose(res.total_wall_seconds, 3.0, rel_tol=1e-12)
    assert math.isclose(res.rejected_cost_usd, 0.50, rel_tol=1e-12)
    assert math.isclose(res.rejected_wall_seconds, 10.0, rel_tol=1e-12)

    # Actual spend = 0.20 + 0.50 = 0.70 MUST be reflected in efficiency ratios.
    expected_log = math.log(106.0 / 53.0)
    assert res.cost_per_verified_improvement is not None
    assert math.isclose(res.cost_per_verified_improvement, 0.70, rel_tol=1e-12)
    assert res.cost_per_unit_log_improvement is not None
    assert math.isclose(res.cost_per_unit_log_improvement, 0.70 / expected_log, rel_tol=1e-12)

    scorecard = summarize_frontier_runs([run], registry=registry)
    summary = scorecard.by_split["eval"].arm_summaries["arm-spend"]
    assert math.isclose(summary.total_cost_usd, 0.20, rel_tol=1e-12)
    assert math.isclose(summary.rejected_cost_usd, 0.50, rel_tol=1e-12)
    assert math.isclose(summary.rejected_wall_seconds, 10.0, rel_tol=1e-12)
    assert summary.cost_per_verified_improvement is not None
    assert math.isclose(summary.cost_per_verified_improvement, 0.70, rel_tol=1e-12)
    assert summary.cost_per_unit_log_improvement is not None
    assert math.isclose(summary.cost_per_unit_log_improvement, 0.70 / expected_log, rel_tol=1e-12)

    # Pre-verifier rejection also records proposal cost & wall time.
    run_pre = evaluate_frontier_arms(
        registry=registry,
        arms=(arm,),
        targets=(target,),
        budgets=BudgetSpec(max_attempts=4, max_cost_usd=0.5, max_wall_seconds=100.0),
        solver=lambda ctx: CandidateProposal(
            candidate_id=f"p{ctx.attempt_index}",
            cost_usd=0.20 if ctx.attempt_index == 1 else 0.40,
            wall_seconds=2.0 if ctx.attempt_index == 1 else 6.0,
        ),
        verifier=lambda _ctx, _p: VerificationOutcome(verified=True, metric_value=106.0),
        run_id="p2-2-pre-verifier-reject",
    )
    res_pre = run_pre.results[0]
    assert math.isclose(res_pre.rejected_cost_usd, 0.40, rel_tol=1e-12)
    assert math.isclose(res_pre.rejected_wall_seconds, 6.0, rel_tol=1e-12)
    assert res_pre.cost_per_verified_improvement is not None
    assert math.isclose(res_pre.cost_per_verified_improvement, 0.60, rel_tol=1e-12)


def test_p2_3_canonicalize_algo_opt_task_aliases(tmp_path: Path) -> None:
    registry = verify_frontier_packs(ROOT)
    arm_a = ArmSpec(arm_id="arm-a", label="Arm A")
    arm_b = ArmSpec(arm_id="arm-b", label="Arm B")
    budget = BudgetSpec(max_attempts=1, max_cost_usd=1.0, max_wall_seconds=10.0)

    # Duplicate alias in build_targets rejected fail-closed.
    with pytest.raises(FrontierEvalError):
        registry.build_targets(
            pack_ids=(algo_opt_pack.PACK_ID,),
            tracks={algo_opt_pack.PACK_ID: ("suffix_match", "algo-opt-pack-v1:suffix_match")},
        )

    # PackTarget canonicalizes bare alias to algo-opt-pack-v1:suffix_match.
    bare_target = PackTarget(
        pack_id=algo_opt_pack.PACK_ID,
        track_or_task="suffix_match",
        direction=MetricDirection.MAXIMIZE,
        metric_key="speedup",
        baseline_metric=1.0,
        split="train",
        never_train=False,
    )
    canon_target = PackTarget(
        pack_id=algo_opt_pack.PACK_ID,
        track_or_task="algo-opt-pack-v1:suffix_match",
        direction=MetricDirection.MAXIMIZE,
        metric_key="speedup",
        baseline_metric=1.0,
        split="train",
        never_train=False,
    )
    assert bare_target.track_or_task == "algo-opt-pack-v1:suffix_match"

    # Duplicate alias in evaluate_frontier_arms rejected fail-closed.
    with pytest.raises(FrontierEvalError):
        evaluate_frontier_arms(
            registry=registry,
            arms=(arm_a,),
            targets=(bare_target, canon_target),
            budgets=budget,
            solver=lambda _ctx: None,
            verifier=lambda _ctx, _p: VerificationOutcome(verified=False),
        )

    # Conflicting budgets under bare vs canonical alias rejected fail-closed.
    with pytest.raises(BudgetConfigurationError):
        evaluate_frontier_arms(
            registry=registry,
            arms=(arm_a,),
            targets=(bare_target,),
            budgets={
                "suffix_match": budget,
                "algo-opt-pack-v1:suffix_match": BudgetSpec(
                    max_attempts=3, max_cost_usd=1.0, max_wall_seconds=10.0
                ),
            },
            solver=lambda _ctx: None,
            verifier=lambda _ctx, _p: VerificationOutcome(verified=False),
        )

    # Bare alias budget key resolves cleanly and stores canonical budget key.
    run_a = evaluate_frontier_arms(
        registry=registry,
        arms=(arm_a,),
        targets=(bare_target,),
        budgets={"suffix_match": budget},
        solver=lambda ctx: CandidateProposal(candidate_id=f"a{ctx.attempt_index}", cost_usd=0.1),
        verifier=lambda _ctx, _p: VerificationOutcome(verified=True, metric_value=4.0),
        run_id="p2-3-run-a",
    )
    assert "algo-opt-pack-v1:suffix_match" in run_a.budgets
    assert run_a.results[0].track_or_task == "algo-opt-pack-v1:suffix_match"

    run_b = evaluate_frontier_arms(
        registry=registry,
        arms=(arm_b,),
        targets=(canon_target,),
        budgets={"algo-opt-pack-v1:suffix_match": budget},
        solver=lambda ctx: CandidateProposal(candidate_id=f"b{ctx.attempt_index}", cost_usd=0.1),
        verifier=lambda _ctx, _p: VerificationOutcome(verified=True, metric_value=2.0),
        run_id="p2-3-run-b",
    )

    # Even if an external JSON log uses bare "suffix_match", loading canonicalizes and groups properly.
    raw_a = run_a.model_dump(mode="json")
    raw_a["targets"][0]["track_or_task"] = "suffix_match"
    raw_a["results"][0]["track_or_task"] = "suffix_match"
    file_a = tmp_path / "bare_a.json"
    file_b = tmp_path / "canon_b.json"
    atomic_write_json(file_a, raw_a)
    atomic_write_json(file_b, run_b.model_dump(mode="json"))

    loaded = load_eval_runs(tmp_path, registry=registry)
    assert len(loaded) == 2
    sc = summarize_frontier_runs(loaded, registry=registry)
    cmp_row = sc.by_split["train"].pairwise_comparisons[0]
    assert cmp_row.shared_targets == 1
    assert cmp_row.winner == "arm-a"

    # Same arm appearing under bare alias in one file and canonical in another is rejected as duplicate.
    raw_a_dup = run_a.model_dump(mode="json")
    raw_a_dup["run_id"] = "p2-3-run-a-dup"
    dup_run = FrontierEvalRun.model_validate_json(json.dumps(raw_a_dup))
    loaded_a = load_eval_runs(file_a, registry=registry)[0]
    with pytest.raises(FrontierEvalError):
        summarize_frontier_runs([loaded_a, dup_run], registry=registry)


def test_p2_4_matched_target_absent_arm_and_pairwise_shared_only_deltas() -> None:
    registry = verify_frontier_packs(ROOT)
    arm_a = ArmSpec(arm_id="arm-a", label="Arm A")
    arm_b = ArmSpec(arm_id="arm-b", label="Arm B")
    budget = BudgetSpec(max_attempts=1, max_cost_usd=1.0, max_wall_seconds=10.0)

    eval_targets = registry.build_targets(
        pack_ids=(yukon_proximity_prize.PACK_ID,),
        tracks={
            yukon_proximity_prize.PACK_ID: (
                "binary-irs-reduction-threshold-lower",
                "binary-irs-reduction-threshold-upper",
            )
        },
    )
    t_lower, t_upper = eval_targets
    train_target = registry.build_targets(
        pack_ids=(algo_opt_pack.PACK_ID,),
        tracks={algo_opt_pack.PACK_ID: ("suffix_match",)},
        algo_opt_split="train",
    )[0]

    # Part 1: arm-a evaluated on eval + train; arm-b evaluated ONLY on eval (absent from train).
    # Default strict matched-targets MUST catch the missing split fail-closed!
    run_eval_both = evaluate_frontier_arms(
        registry=registry,
        arms=(arm_a, arm_b),
        targets=(t_lower,),
        budgets=budget,
        solver=lambda ctx: CandidateProposal(candidate_id=f"{ctx.arm.arm_id}-e", cost_usd=0.1),
        verifier=lambda _ctx, _p: VerificationOutcome(verified=True, metric_value=60.0),
        run_id="p2-4-eval-both",
    )
    run_train_only_a = evaluate_frontier_arms(
        registry=registry,
        arms=(arm_a,),
        targets=(train_target,),
        budgets=budget,
        solver=lambda ctx: CandidateProposal(candidate_id=f"{ctx.arm.arm_id}-t", cost_usd=0.1),
        verifier=lambda _ctx, _p: VerificationOutcome(verified=True, metric_value=3.0),
        run_id="p2-4-train-a",
    )
    with pytest.raises(BudgetConfigurationError):
        summarize_frontier_runs([run_eval_both, run_train_only_a], registry=registry)

    # Part 2: Under require_matched_targets=False (--allow-unmatched-targets), pairwise deltas
    # and winner MUST be computed strictly over shared targets!
    # On shared target t_lower (baseline 53.0, MAXIMIZE):
    #   arm-a scores 60.0 (cost 0.10), arm-b scores 106.0 (cost 0.20) -> arm-b wins t_lower!
    # On unshared target t_upper (baseline 128.0, MINIMIZE):
    #   arm-a alone scores 16.0 (huge log(8.0) gain, cost 0.50).
    run_a_two = evaluate_frontier_arms(
        registry=registry,
        arms=(arm_a,),
        targets=(t_lower, t_upper),
        budgets=budget,
        solver=lambda ctx: CandidateProposal(
            candidate_id=f"a-{ctx.target.track_or_task}",
            cost_usd=0.10 if ctx.target.track_or_task == t_lower.track_or_task else 0.50,
        ),
        verifier=lambda ctx, _p: VerificationOutcome(
            verified=True,
            metric_value=60.0 if ctx.target.track_or_task == t_lower.track_or_task else 16.0,
        ),
        run_id="p2-4-arm-a-two",
    )
    run_b_one = evaluate_frontier_arms(
        registry=registry,
        arms=(arm_b,),
        targets=(t_lower,),
        budgets=budget,
        solver=lambda _ctx: CandidateProposal(candidate_id="b-lower", cost_usd=0.20),
        verifier=lambda _ctx, _p: VerificationOutcome(verified=True, metric_value=106.0),
        run_id="p2-4-arm-b-one",
    )
    sc_unmatched = summarize_frontier_runs(
        [run_a_two, run_b_one],
        registry=registry,
        require_matched_targets=False,
    )
    cmp_row = sc_unmatched.by_split["eval"].pairwise_comparisons[0]
    assert cmp_row.shared_targets == 1
    assert cmp_row.arm_a_wins == 0
    assert cmp_row.arm_b_wins == 1
    assert cmp_row.ties == 0
    expected_shared_delta_log = math.log(60.0 / 53.0) - math.log(106.0 / 53.0)
    assert math.isclose(
        cmp_row.delta_total_log_improvement, expected_shared_delta_log, rel_tol=1e-12
    )
    assert math.isclose(cmp_row.delta_total_cost_usd, 0.10 - 0.20, rel_tol=1e-12)
    assert cmp_row.winner == "arm-b"
    # Verify TargetArmResult type import stays exercised cleanly.
    assert isinstance(run_a_two.results[0], TargetArmResult)


# ---------------------------------------------------------------------------
# 7. R3 Regression Tests (Astra P1-2 & P2-2 Replay Terminal-State Consistency)
# ---------------------------------------------------------------------------


def test_r3_p1_2_replay_rejects_post_cap_attempts_excess_rejections_and_bad_stop_reason(
    tmp_path: Path,
) -> None:
    registry = verify_frontier_packs(ROOT)
    arm = ArmSpec(arm_id="arm-r3", label="R3 Replay Arm")
    target = registry.build_targets(
        pack_ids=(yukon_proximity_prize.PACK_ID,),
        tracks={yukon_proximity_prize.PACK_ID: ("binary-irs-reduction-threshold-lower",)},
    )[0]

    def _assert_rejected(
        payload: dict[str, object],
        name: str,
        exc_type: type[Exception],
    ) -> None:
        bad_file = tmp_path / f"{name}.json"
        atomic_write_json(bad_file, payload)
        with pytest.raises(exc_type):
            load_eval_runs(bad_file, registry=registry)
        run_obj = FrontierEvalRun.model_validate_json(json.dumps(payload))
        with pytest.raises(exc_type):
            summarize_frontier_runs([run_obj], registry=registry)

    # 1. Post-cap zero-cost/zero-wall attempt advancing frontier after max_cost_usd exhausted.
    cost_cap_run = evaluate_frontier_arms(
        registry=registry,
        arms=(arm,),
        targets=(target,),
        budgets=BudgetSpec(max_attempts=3, max_cost_usd=0.5, max_wall_seconds=30.0),
        solver=lambda ctx: CandidateProposal(
            candidate_id=f"c{ctx.attempt_index}",
            cost_usd=0.5,
            wall_seconds=2.0,
        ),
        verifier=lambda _ctx, _p: VerificationOutcome(verified=True, metric_value=60.0),
        run_id="r3-cost-cap",
    )
    assert cost_cap_run.results[0].attempts_executed == 1
    assert cost_cap_run.results[0].stop_reason == "max_cost_usd"

    forged_post_cost = cost_cap_run.model_dump(mode="json")
    r0 = forged_post_cost["results"][0]
    inc_log_2 = math.log(120.0 / 60.0)
    cum_log_2 = math.log(120.0 / 53.0)
    r0["anytime_trajectory"].append(
        {
            "attempt_index": 2,
            "candidate_id": "post-cap-freebie",
            "verified": True,
            "metric_value": 120.0,
            "attempt_cost_usd": 0.0,
            "attempt_wall_seconds": 0.0,
            "cumulative_cost_usd": 0.5,
            "cumulative_wall_seconds": 2.0,
            "best_verified_metric": 120.0,
            "is_improvement": True,
            "incremental_log_improvement": inc_log_2,
            "cumulative_log_improvement": cum_log_2,
            "receipt_id": None,
            "failure_reason": None,
            "evidence_level": "offline_callback",
        }
    )
    r0["attempts_executed"] = 2
    r0["verified_attempts"] = 2
    r0["improvement_count"] = 2
    r0["best_verified_metric"] = 120.0
    r0["cumulative_log_improvement"] = cum_log_2
    r0["cost_per_verified_improvement"] = 0.5 / 2
    r0["cost_per_unit_log_improvement"] = 0.5 / cum_log_2
    _assert_rejected(forged_post_cost, "post_cost_cap_freebie", BudgetConfigurationError)

    # 2. Post-cap zero-cost/zero-wall attempt advancing frontier after max_wall_seconds exhausted.
    wall_cap_run = evaluate_frontier_arms(
        registry=registry,
        arms=(arm,),
        targets=(target,),
        budgets=BudgetSpec(max_attempts=3, max_cost_usd=5.0, max_wall_seconds=10.0),
        solver=lambda ctx: CandidateProposal(
            candidate_id=f"w{ctx.attempt_index}",
            cost_usd=0.1,
            wall_seconds=10.0,
        ),
        verifier=lambda _ctx, _p: VerificationOutcome(verified=True, metric_value=60.0),
        run_id="r3-wall-cap",
    )
    assert wall_cap_run.results[0].attempts_executed == 1
    assert wall_cap_run.results[0].stop_reason == "max_wall_seconds"

    forged_post_wall = wall_cap_run.model_dump(mode="json")
    rw0 = forged_post_wall["results"][0]
    rw0["anytime_trajectory"].append(
        {
            "attempt_index": 2,
            "candidate_id": "post-wall-freebie",
            "verified": True,
            "metric_value": 120.0,
            "attempt_cost_usd": 0.0,
            "attempt_wall_seconds": 0.0,
            "cumulative_cost_usd": 0.1,
            "cumulative_wall_seconds": 10.0,
            "best_verified_metric": 120.0,
            "is_improvement": True,
            "incremental_log_improvement": inc_log_2,
            "cumulative_log_improvement": cum_log_2,
            "receipt_id": None,
            "failure_reason": None,
            "evidence_level": "offline_callback",
        }
    )
    rw0["attempts_executed"] = 2
    rw0["verified_attempts"] = 2
    rw0["improvement_count"] = 2
    rw0["best_verified_metric"] = 120.0
    rw0["cumulative_log_improvement"] = cum_log_2
    rw0["cost_per_verified_improvement"] = 0.1 / 2
    rw0["cost_per_unit_log_improvement"] = 0.1 / cum_log_2
    _assert_rejected(forged_post_wall, "post_wall_cap_freebie", BudgetConfigurationError)

    # 3. attempts_rejected_budget > 1 rejected (execution stops on first budget rejection).
    rejected_run = evaluate_frontier_arms(
        registry=registry,
        arms=(arm,),
        targets=(target,),
        budgets=BudgetSpec(max_attempts=4, max_cost_usd=0.5, max_wall_seconds=100.0),
        solver=lambda ctx: CandidateProposal(
            candidate_id=f"r{ctx.attempt_index}",
            cost_usd=0.2 if ctx.attempt_index == 1 else 0.4,
            wall_seconds=2.0,
        ),
        verifier=lambda _ctx, _p: VerificationOutcome(verified=True, metric_value=60.0),
        run_id="r3-rejected-once",
    )
    assert rejected_run.results[0].attempts_rejected_budget == 1
    assert summarize_frontier_runs([rejected_run], registry=registry).arms == ("arm-r3",)

    for bad_rej_count in (2, 3):
        forged_multi_rej = rejected_run.model_dump(mode="json")
        forged_multi_rej["results"][0]["attempts_rejected_budget"] = bad_rej_count
        _assert_rejected(
            forged_multi_rej,
            f"multi_rejected_{bad_rej_count}",
            BudgetConfigurationError,
        )

    # 4. Inconsistent stop_reason rejected across every terminal boundary.
    max_attempts_run = evaluate_frontier_arms(
        registry=registry,
        arms=(arm,),
        targets=(target,),
        budgets=BudgetSpec(max_attempts=2, max_cost_usd=2.0, max_wall_seconds=30.0),
        solver=lambda ctx: CandidateProposal(
            candidate_id=f"a{ctx.attempt_index}",
            cost_usd=0.2,
            wall_seconds=2.0,
        ),
        verifier=lambda _ctx, _p: VerificationOutcome(verified=True, metric_value=60.0),
        run_id="r3-max-attempts",
    )
    assert max_attempts_run.results[0].stop_reason == "max_attempts"

    solver_stopped_run = evaluate_frontier_arms(
        registry=registry,
        arms=(arm,),
        targets=(target,),
        budgets=BudgetSpec(max_attempts=3, max_cost_usd=2.0, max_wall_seconds=30.0),
        solver=lambda ctx: (
            CandidateProposal(candidate_id="s1", cost_usd=0.2, wall_seconds=2.0)
            if ctx.attempt_index == 1
            else None
        ),
        verifier=lambda _ctx, _p: VerificationOutcome(verified=True, metric_value=60.0),
        run_id="r3-solver-stopped",
    )
    assert solver_stopped_run.results[0].stop_reason == "solver_stopped"

    stop_reason_cases: list[tuple[str, FrontierEvalRun, tuple[str, ...]]] = [
        ("max_attempts", max_attempts_run, ("solver_stopped", "max_cost_usd", "max_wall_seconds")),
        (
            "solver_stopped",
            solver_stopped_run,
            ("max_attempts", "max_cost_usd", "max_wall_seconds"),
        ),
        ("cost_cap", cost_cap_run, ("solver_stopped", "max_attempts", "max_wall_seconds")),
        ("wall_cap", wall_cap_run, ("solver_stopped", "max_attempts", "max_cost_usd")),
    ]
    for case_name, base_run, bad_reasons in stop_reason_cases:
        for bad_reason in bad_reasons:
            tampered = base_run.model_dump(mode="json")
            tampered["results"][0]["stop_reason"] = bad_reason
            _assert_rejected(tampered, f"bad_stop_{case_name}_{bad_reason}", FrontierEvalError)

    # 5. attempts_rejected_budget=1 is impossible after budget/attempts already exhausted.
    for case_name, base_run in (
        ("after_max_attempts", max_attempts_run),
        ("after_cost_cap", cost_cap_run),
        ("after_wall_cap", wall_cap_run),
    ):
        tampered = base_run.model_dump(mode="json")
        res_d = tampered["results"][0]
        res_d["attempts_rejected_budget"] = 1
        res_d["stop_reason"] = "max_cost_usd"
        res_d["rejected_cost_usd"] = 1.0
        total_actual = res_d["total_cost_usd"] + 1.0
        res_d["cost_per_verified_improvement"] = total_actual / res_d["improvement_count"]
        res_d["cost_per_unit_log_improvement"] = total_actual / res_d["cumulative_log_improvement"]
        _assert_rejected(tampered, f"rej_after_{case_name}", BudgetConfigurationError)


def test_r3_p2_2_replay_requires_rejected_attempt_to_exceed_remaining_budget(
    tmp_path: Path,
) -> None:
    registry = verify_frontier_packs(ROOT)
    arm = ArmSpec(arm_id="arm-p22", label="R3 P2-2 Arm")
    target = registry.build_targets(
        pack_ids=(yukon_proximity_prize.PACK_ID,),
        tracks={yukon_proximity_prize.PACK_ID: ("binary-irs-reduction-threshold-lower",)},
    )[0]
    budget = BudgetSpec(max_attempts=3, max_cost_usd=1.0, max_wall_seconds=20.0)

    # Base run: 1 attempt executed (cost=0.25, wall=4.0), unexhausted budget, solver_stopped.
    base_run = evaluate_frontier_arms(
        registry=registry,
        arms=(arm,),
        targets=(target,),
        budgets=budget,
        solver=lambda ctx: (
            CandidateProposal(candidate_id="c1", cost_usd=0.25, wall_seconds=4.0)
            if ctx.attempt_index == 1
            else None
        ),
        verifier=lambda _ctx, _p: VerificationOutcome(verified=True, metric_value=106.0),
        run_id="r3-p22-base",
    )
    base_dict = base_run.model_dump(mode="json")
    expected_log = math.log(106.0 / 53.0)

    def _mutate_rejection(
        stop_reason: str,
        rej_cost: float,
        rej_wall: float,
    ) -> dict[str, object]:
        payload = json.loads(json.dumps(base_dict))
        res_d = payload["results"][0]
        res_d["attempts_rejected_budget"] = 1
        res_d["stop_reason"] = stop_reason
        res_d["rejected_cost_usd"] = rej_cost
        res_d["rejected_wall_seconds"] = rej_wall
        actual_cost = 0.25 + rej_cost
        res_d["cost_per_verified_improvement"] = actual_cost
        res_d["cost_per_unit_log_improvement"] = actual_cost / expected_log
        return payload

    def _assert_rejected(
        payload: dict[str, object],
        name: str,
        exc_type: type[Exception],
    ) -> None:
        bad_file = tmp_path / f"{name}.json"
        atomic_write_json(bad_file, payload)
        with pytest.raises(exc_type):
            load_eval_runs(bad_file, registry=registry)
        run_obj = FrontierEvalRun.model_validate_json(json.dumps(payload))
        with pytest.raises(exc_type):
            summarize_frontier_runs([run_obj], registry=registry)

    # 1. Zero rejected_cost_usd and zero rejected_wall_seconds on unexhausted budget -> rejected.
    _assert_rejected(
        _mutate_rejection("max_cost_usd", 0.0, 0.0),
        "zero_rej_cost_stop",
        BudgetConfigurationError,
    )
    _assert_rejected(
        _mutate_rejection("max_wall_seconds", 0.0, 0.0),
        "zero_rej_wall_stop",
        BudgetConfigurationError,
    )

    # 2. Positive rejected spend/wall that STILL fits within remaining budget -> rejected.
    _assert_rejected(
        _mutate_rejection("max_cost_usd", 0.50, 1.0),  # 0.25 + 0.50 = 0.75 <= 1.0
        "under_cap_rej_cost",
        BudgetConfigurationError,
    )
    _assert_rejected(
        _mutate_rejection("max_wall_seconds", 0.10, 10.0),  # 4.0 + 10.0 = 14.0 <= 20.0
        "under_cap_rej_wall",
        BudgetConfigurationError,
    )

    # 3. Stop reason does not match exceeded budget dimension -> rejected.
    _assert_rejected(
        _mutate_rejection("max_cost_usd", 0.10, 25.0),  # wall exceeded, cost not exceeded
        "wrong_dim_cost_stop",
        BudgetConfigurationError,
    )
    _assert_rejected(
        _mutate_rejection(
            "max_wall_seconds", 0.90, 25.0
        ),  # cost exceeded first -> must be max_cost_usd
        "wrong_precedence_wall_stop",
        FrontierEvalError,
    )

    # 4. Positive controls: demonstrably over-budget cost or wall rejections validate cleanly.
    valid_cost_rej = _mutate_rejection("max_cost_usd", 0.80, 2.0)  # 0.25 + 0.80 = 1.05 > 1.0
    valid_cost_file = tmp_path / "valid_cost_rej.json"
    atomic_write_json(valid_cost_file, valid_cost_rej)
    loaded_cost = load_eval_runs(valid_cost_file, registry=registry)
    assert summarize_frontier_runs(loaded_cost, registry=registry).arms == ("arm-p22",)

    valid_wall_rej = _mutate_rejection("max_wall_seconds", 0.10, 17.0)  # 4.0 + 17.0 = 21.0 > 20.0
    valid_wall_file = tmp_path / "valid_wall_rej.json"
    atomic_write_json(valid_wall_file, valid_wall_rej)
    loaded_wall = load_eval_runs(valid_wall_file, registry=registry)
    assert summarize_frontier_runs(loaded_wall, registry=registry).arms == ("arm-p22",)
