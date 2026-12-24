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

from swarmlab.adapters import (
    algo_opt_pack,
    yukon_commit_golf,
    yukon_consensus_fast,
    yukon_proximity_prize,
)
from swarmlab.adapters.frontier_eval_harness import (
    FRONTIER_PACK_IDS,
    ArmSpec,
    AttemptContext,
    BudgetConfigurationError,
    BudgetSpec,
    CandidateProposal,
    FrontierEvalError,
    FrontierEvalRun,
    PackTarget,
    PackVerificationError,
    SplitIsolationError,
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
