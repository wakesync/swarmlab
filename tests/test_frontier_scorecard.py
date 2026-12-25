"""Phase 2 frontier scorecard: recomputation, provenance, hostile inputs and publication."""

import hashlib
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from runpy import run_path
from typing import Any, cast

import pytest

from swarmlab.adapters.flashprove2 import build_fp2_problem
from swarmlab.adapters.frontier_eval_harness import (
    ArmSpec,
    AttemptContext,
    BudgetSpec,
    CandidateProposal,
    VerificationOutcome,
    evaluate_frontier_arms,
    verify_frontier_packs,
)
from swarmlab.contracts import (
    Attempt,
    EvidenceLevel,
    ModelInfo,
    ProblemSpec,
    SandboxKind,
    Verdict,
    VerificationReceipt,
    canonical_json,
    compute_attempt_id,
)
from swarmlab.contracts.ed25519 import keypair_from_seed
from swarmlab.telemetry import frontier_scorecard as f
from swarmlab.telemetry.phase1_packager import PackagerError, RefusedError
from witness_signing import WITNESS_KEY, seal, sign_receipt

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/render_frontier_scorecard.py"
KEY = WITNESS_KEY.public_key_hex
NOW = datetime(2026, 1, 1, tzinfo=UTC)
FILES = {"scorecard.json", "SCORECARD.md", "scorecard.svg", "scorecard_manifest.json"}
HOME = "/" + "home/someone/run"
TOKEN = "gh" + "p_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
SECRET_PATCH = "private patch body"
GOLF, PRIZE, CONSENSUS = f.PACK_IDS
FP2 = "fp2-proved-fast-cpu"

type Json = dict[str, Any]
type Metrics = dict[str, float]


@lru_cache
def pins() -> f.Pins:
    return cast(Callable[[], f.Pins], run_path(str(SCRIPT))["trusted_pins"])()


def golf(size: int, cycles: int) -> Metrics:
    return {"score": float(size * cycles), "proof_bytes": float(size), "prover_cycles": cycles}


# Two arms, three attempts each. None is an attempt that failed verification.
PLAN: dict[str, dict[str, list[Metrics | None]]] = {
    GOLF: {
        "swarm": [golf(102_400, 1_979_735_841), None, golf(51_200, 1_979_735_841)],
        "solo": [None, golf(102_400, 3_000_000_000), None],
    },
    PRIZE: {
        "swarm": [{"score": 60.0}, {"score": 58.0}, {"score": 71.55}],
        "solo": [{"score": 50.0}, None, None],
    },
    CONSENSUS: {
        "swarm": [{"score": 200.0}, {"score": 150.0}, {"score": 100.0}],
        "solo": [{"score": 200.0}, None, None],
    },
}


def put(path: Path, data: str | bytes) -> None:
    path.write_bytes(data.encode() if isinstance(data, str) else data)
    path.chmod(0o644)


def attempt(problem: ProblemSpec, name: str) -> Attempt:
    draft = Attempt(
        attempt_id="0" * 64,
        problem_id=problem.problem_id,
        base_sha=problem.base_sha,
        contributor_id="demo",
        model=ModelInfo(family="demo", model_name="demo"),
        hypothesis=name,
        patch_diff=f"{SECRET_PATCH} {name}",
        created_at=NOW,
    )
    return draft.model_copy(update={"attempt_id": compute_attempt_id(draft)})


def receipt(problem: ProblemSpec, item: Attempt, metrics: Metrics) -> VerificationReceipt:
    draft = VerificationReceipt(
        receipt_id="0" * 64,
        attempt_id=item.attempt_id,
        problem_id=item.problem_id,
        verdict=Verdict.PASS,
        metric_value=metrics[problem.verifier.metric_key],
        metrics=metrics,
        evidence_level=EvidenceLevel.LIMITED,
        sandbox_kind=SandboxKind.OPENSWARM_FIRECRACKER,
        security_acceptance=True,
        stdout_sha256="1" * 64,
        stderr_sha256="2" * 64,
        duration_seconds=1.0,
        environment_digest="3" * 64,
        replayed_from_base_sha=item.base_sha,
        verified_at=NOW,
    )
    return sign_receipt(draft, problem, item)


def rows_for(problem: ProblemSpec, item: Attempt, *proofs: VerificationReceipt) -> list[Json]:
    records = [("problems", problem), ("attempts", item), *(("receipts", p) for p in proofs)]
    return [{"kind": k, "record": r.model_dump(mode="json")} for k, r in records]


def write_rows(path: Path, rows: list[Json]) -> None:
    unique = dict.fromkeys(canonical_json(row) for row in rows)
    put(path, "".join(line + "\n" for line in unique))


def make_bundle(folder: Path, *packs: str) -> Path:
    """Run the real harness offline, with receipts signed by the test Witness."""
    folder.mkdir()
    chosen = packs or f.PACK_IDS
    registry = verify_frontier_packs(ROOT, pack_ids=chosen)
    problems = {(pin.pack_id, pin.track): pin.problem for pin in pins().tracks}
    ledger: list[Json] = []

    def solve(context: AttemptContext) -> CandidateProposal:
        return CandidateProposal(candidate_id=HOME, cost_usd=0.1, wall_seconds=1.0)

    def verify(context: AttemptContext, _: CandidateProposal) -> VerificationOutcome:
        target = context.target
        metrics = PLAN[target.pack_id][context.arm.arm_id][context.attempt_index - 1]
        if metrics is None:
            return VerificationOutcome(verified=False, failure_reason=f"see {HOME}")
        problem = problems[target.pack_id, target.track_or_task]
        item = attempt(problem, f"{context.arm.arm_id} {context.attempt_index}")
        proof = receipt(problem, item, metrics)
        ledger.extend(rows_for(problem, item, proof))
        return VerificationOutcome(
            verified=True,
            metric_value=proof.metric_value,
            receipt_id=proof.receipt_id,
            evidence_level="limited",
        )

    run = evaluate_frontier_arms(
        registry=registry,
        arms=[ArmSpec(arm_id="solo", label="Solo"), ArmSpec(arm_id="swarm", label="Swarm")],
        targets=registry.build_targets(pack_ids=chosen),
        budgets=BudgetSpec(max_attempts=3, max_cost_usd=5.0, max_wall_seconds=100.0),
        solver=solve,
        verifier=verify,
    )
    put(folder / "run.json", json.dumps(run.model_dump(mode="json")))
    put(folder / "registry.json", json.dumps(registry.to_manifest_dict()))
    write_rows(folder / "ledger.jsonl", ledger)
    return folder


@pytest.fixture
def bundle(tmp_path: Path) -> Path:
    return make_bundle(tmp_path / "bundle")


def build(*folders: Path, keys: tuple[str, ...] = (KEY,), **options: bool) -> f.Scorecard:
    return f.build_scorecard(folders, pins(), keys, **options)


def codes(card: f.Scorecard) -> set[str]:
    return {item.code for item in card.findings}


def refused(folder: Path, code: str, keys: tuple[str, ...] = (KEY,)) -> None:
    """The bundle must be refused for ``code``, with nothing ranked or written."""
    card = build(folder, keys=keys)
    assert (card.verdict, card.exit_code) == ("REFUSED", 1)
    assert code in codes(card), codes(card)
    assert card.rows == () and card.packs == () and card.fp2 == ()
    with pytest.raises(RefusedError):
        f.render_bundle(card)
    out = folder.parent / "refused"
    f.publish_scorecard([folder], out, pins(), keys)
    assert not out.exists()


def edit(path: Path, change: Callable[[Json], object]) -> None:
    value = json.loads(path.read_text())
    change(value)
    put(path, json.dumps(value))


def edit_receipt(
    folder: Path, change: Callable[[VerificationReceipt], VerificationReceipt]
) -> None:
    """Change the first receipt, seal it again and point the run at its new ID."""
    path = folder / "ledger.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    row = next(row for row in rows if row["kind"] == "receipts")
    old = VerificationReceipt.model_validate(row["record"])
    new = seal(change(old))
    row["record"] = new.model_dump(mode="json")
    write_rows(path, rows)
    run = folder / "run.json"
    put(run, run.read_text().replace(old.receipt_id, new.receipt_id))


def swarm(run: Json, pack: str = GOLF) -> Json:
    return next(r for r in run["results"] if (r["pack_id"], r["arm_id"]) == (pack, "swarm"))


# Figures -------------------------------------------------------------------


def test_clean_bundle_has_exact_figures(bundle: Path) -> None:
    card = build(bundle)
    assert (card.verdict, card.exit_code) == ("PUBLISHABLE", 0)
    assert (card.findings, card.missing, card.witness_signers) == ((), (), (KEY,))
    rows = {(row.pack_id, row.arm): row for row in card.rows}
    assert [(r.pack_id, r.arm, r.rank) for r in card.rows] == [
        (pack, arm, rank) for pack in f.PACK_IDS for rank, arm in ((1, "swarm"), (2, "solo"))
    ]
    best = rows[GOLF, "swarm"]
    assert best.improvement_ratio == 4
    assert best.proof_byte_reduction_ratio == best.prover_cycle_speedup_ratio == 2
    assert best.gain_over_baseline == 405_449_900_236_800 - 51_200 * 1_979_735_841
    assert best.verified_pass_rate == Fraction(2, 3)
    # Three attempts at 0.1 dollars are exactly 3/10, unlike the float sum.
    assert best.spend_usd == Fraction(3, 10)
    assert best.verified_improvements_per_usd == Fraction(20, 3)
    prize = rows[PRIZE, "swarm"]
    assert (prize.best_metric, prize.gain_over_baseline) == (
        Fraction(1431, 20),
        Fraction(371, 20),
    )
    assert prize.verified_improvements == 2
    # A loss is reported with its sign.
    assert rows[PRIZE, "solo"].gain_over_baseline == -3
    fast = rows[CONSENSUS, "swarm"]
    assert (fast.baseline_metric, fast.improvement_ratio, fast.verified_improvements) == (
        None,
        None,
        2,
    )
    total = card.packs[0]
    assert (total.verified_attempts, total.attempts, total.spend_usd) == (3, 6, Fraction(3, 5))


def test_equal_metrics_share_a_rank(bundle: Path) -> None:
    rows = [replace(row, best_metric=Fraction(1)) for row in build(bundle).rows]
    extra = replace(rows[0], arm="third", best_metric=Fraction(2))
    ranks = [row.rank for row in f._rank([extra, *rows]) if row.pack_id == GOLF]
    assert ranks == [1, 1, 3]


def test_bundles_combine_in_any_order(tmp_path: Path) -> None:
    folders = [make_bundle(tmp_path / pack, pack) for pack in f.PACK_IDS]
    card = build(*folders)
    assert card.verdict == "PUBLISHABLE"
    assert card == build(*reversed(folders))
    # The same evidence twice is a copy, not a second result.
    again = build(*folders, folders[0])
    assert {"reused_receipt", "duplicate_arm_or_track"} <= codes(again)


# Incomplete ----------------------------------------------------------------


def test_missing_pack_is_incomplete(tmp_path: Path) -> None:
    folder = make_bundle(tmp_path / "bundle", GOLF, PRIZE)
    card = f.publish_scorecard([folder], tmp_path / "out", pins(), (KEY,))
    assert (card.verdict, card.exit_code) == ("INCOMPLETE", 2)
    assert card.missing == (f.Finding(f"{CONSENSUS} full", "verified_receipt"),)
    assert "Do not publish them." in (tmp_path / "out/SCORECARD.md").read_text()


def test_all_tracks_requires_all_eleven(bundle: Path) -> None:
    card = build(bundle, all_tracks=True)
    assert (card.verdict, len(card.missing)) == ("INCOMPLETE", 8)


def test_missing_receipts_are_not_counted(bundle: Path) -> None:
    (bundle / "ledger.jsonl").unlink()
    card = build(bundle)
    assert (card.verdict, card.exit_code) == ("INCOMPLETE", 2)
    for row in card.rows:
        assert (row.rank, row.best_metric, row.verified_attempts) == (None, None, 0)
        assert row.verified_improvements == 0


def drop_attempts(path: Path, receipt_id: str | None = None) -> None:
    """Remove the attempt behind one receipt, or every attempt. All receipts stay."""
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    owners = {
        row["record"]["attempt_id"]
        for row in rows
        if row["kind"] == "receipts" and receipt_id in (None, row["record"]["receipt_id"])
    }
    kept = [r for r in rows if r["kind"] != "attempts" or r["record"]["attempt_id"] not in owners]
    assert len(rows) - len(kept) == len(owners) > 0
    write_rows(path, kept)


def test_receipt_without_its_attempt_is_not_counted(bundle: Path) -> None:
    before = next(r for r in build(bundle).rows if (r.pack_id, r.arm) == (GOLF, "swarm"))
    assert (before.improvement_ratio, before.verified_improvements) == (4, 2)
    drop_attempts(bundle / "ledger.jsonl", before.best_receipt_id)
    out = bundle.parent / "out"
    card = f.publish_scorecard([bundle], out, pins(), (KEY,))
    assert (card.verdict, card.exit_code) == ("INCOMPLETE", 2)
    assert [item.code for item in card.missing] == ["attempt_record"]
    row = next(r for r in card.rows if (r.pack_id, r.arm) == (GOLF, "swarm"))
    # The first attempt is now the best one that is supported.
    assert (row.improvement_ratio, row.verified_attempts, row.verified_improvements) == (2, 1, 1)
    assert row.best_receipt_id != before.best_receipt_id
    assert card.packs[0].verified_attempts == 2
    svg = (out / "scorecard.svg").read_text()
    assert ">2x<" in svg and ">4x<" not in svg
    assert str(before.best_receipt_id) not in (out / "scorecard.json").read_text()


def test_receipts_without_any_attempt_are_never_ranked(bundle: Path) -> None:
    drop_attempts(bundle / "ledger.jsonl")
    card = build(bundle)
    assert (card.verdict, card.witness_signers) == ("INCOMPLETE", ())
    for row in card.rows:
        assert (row.rank, row.best_metric, row.improvement_ratio) == (None, None, None)
        assert (row.verified_attempts, row.verified_improvements) == (0, 0)
    assert "<rect x=" not in f.render_svg(card)


# Provenance ----------------------------------------------------------------


def test_forged_signature_is_refused(bundle: Path) -> None:
    edit_receipt(bundle, lambda r: r.model_copy(update={"signature_hex": "0" * 128}))
    refused(bundle, "invalid_witness_signature")


def test_resealed_metric_fails_its_signature(bundle: Path) -> None:
    edit_receipt(bundle, lambda r: r.model_copy(update={"stdout_sha256": "9" * 64}))
    refused(bundle, "invalid_witness_signature")


def test_edited_receipt_does_not_match_its_id(bundle: Path) -> None:
    path = bundle / "ledger.jsonl"
    put(path, path.read_text().replace('"stdout_sha256":"1111', '"stdout_sha256":"2111', 1))
    with pytest.raises(RefusedError, match="does not match its ID"):
        build(bundle)


def test_signatures_need_the_right_pinned_key(bundle: Path) -> None:
    refused(bundle, "no_trusted_witness_key", keys=())
    other = keypair_from_seed(b"\x08" * 32).public_key_hex
    refused(bundle, "invalid_witness_signature", keys=(other,))
    with pytest.raises(PackagerError, match="witness key"):
        build(bundle, keys=("nope",))


def test_unsigned_receipt_is_refused(bundle: Path) -> None:
    unsigned = {"signature_hex": None, "signer_pubkey_hex": None}
    edit_receipt(bundle, lambda r: r.model_copy(update=unsigned))
    refused(bundle, "unsigned_receipt")


def test_unsandboxed_receipt_is_refused(bundle: Path) -> None:
    local = {"sandbox_kind": SandboxKind.BWRAP, "security_acceptance": False}
    edit_receipt(bundle, lambda r: r.model_copy(update=local))
    refused(bundle, "receipt_not_accepted")


def test_receipt_on_another_base_is_refused(bundle: Path) -> None:
    edit_receipt(bundle, lambda r: r.model_copy(update={"replayed_from_base_sha": "b" * 40}))
    refused(bundle, "base_sha_drift")


DEV_MARKS: list[Callable[[Json], object]] = [
    lambda run: run.update(run_id="DEV_ONLY-1"),
    lambda run: run["arms"][0]["metadata"].update(synthetic=True),
    lambda run: run["arms"][0]["metadata"].update(mode="dry-run"),
    lambda run: run["arms"][0].update(label="Synthetic demo"),
    lambda run: swarm(run)["anytime_trajectory"][0].update(evidence_level="offline_callback"),
    lambda run: swarm(run)["anytime_trajectory"][0].update(evidence_level="DEV_ONLY"),
]


@pytest.mark.parametrize("change", DEV_MARKS)
def test_development_records_never_reach_the_ranking(
    bundle: Path, change: Callable[[Json], object]
) -> None:
    edit(bundle / "run.json", change)
    refused(bundle, "development_record")


def test_overstated_evidence_level_is_refused(bundle: Path) -> None:
    edit(
        bundle / "run.json",
        lambda run: swarm(run)["anytime_trajectory"][0].update(evidence_level="verified_oracle"),
    )
    refused(bundle, "evidence_level_mismatch")


def test_synthetic_false_is_allowed(bundle: Path) -> None:
    edit(bundle / "run.json", lambda run: run["arms"][0]["metadata"].update(synthetic=False))
    assert build(bundle).verdict == "PUBLISHABLE"


def test_verified_without_receipt_is_refused(bundle: Path) -> None:
    edit(
        bundle / "run.json",
        lambda run: swarm(run)["anytime_trajectory"][0].update(receipt_id=None),
    )
    refused(bundle, "verified_without_receipt")
    # The receipt it no longer names is still in the ledger.
    assert "unreferenced_receipt" in codes(build(bundle))


@pytest.mark.parametrize(
    ("key", "code"),
    [
        ("lock_sha256", "lock_drift"),
        ("pinned_base_sha", "base_sha_drift"),
        ("manifest_sha256", "pack_record_drift"),
    ],
)
def test_pack_drift_is_refused(bundle: Path, key: str, code: str) -> None:
    edit(bundle / "registry.json", lambda r: r["packs"][PRIZE].update({key: "a" * 64}))
    refused(bundle, code)


def test_registry_digest_must_match_the_run(bundle: Path) -> None:
    edit(bundle / "run.json", lambda run: run.update(registry_sha256="a" * 64))
    refused(bundle, "registry_digest_mismatch")


def test_changed_baseline_is_refused(bundle: Path) -> None:
    def change(run: Json) -> None:
        for item in (*run["targets"], *run["results"]):
            if item["pack_id"] == PRIZE:
                item["baseline_metric"] = 1.0

    edit(bundle / "run.json", change)
    refused(bundle, "track_definition_drift")


# Discrepancies -------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("best_verified_metric", 1.0),
        ("verified_attempts", 3),
        ("improvement_count", 1),
        ("total_cost_usd", 0.1),
        ("total_wall_seconds", 1.0),
        ("cumulative_log_improvement", 9.0),
        ("cost_per_verified_improvement", 0.01),
        ("cost_per_unit_log_improvement", 0.01),
        ("calls_to_first_improvement", 2),
        ("attempts_executed", 2),
        ("effective_baseline", 2.0),
    ],
)
def test_wrong_total_is_refused(bundle: Path, name: str, value: float) -> None:
    edit(bundle / "run.json", lambda run: swarm(run).update({name: value}))
    refused(bundle, f"discrepancy_{name}")


def test_smallest_possible_metric_drift_is_refused(bundle: Path) -> None:
    def change(run: Json) -> None:
        point = swarm(run, PRIZE)["anytime_trajectory"][1]
        point["metric_value"] = 58.00000000000001

    edit(bundle / "run.json", change)
    refused(bundle, "receipt_metric_mismatch")


def test_rejected_spend_cannot_be_hidden(bundle: Path) -> None:
    edit(bundle / "run.json", lambda run: swarm(run).update(rejected_cost_usd=0.5))
    refused(bundle, "discrepancy_rejected_spend")


SPENT = "attempt_after_budget_exhausted"
REJECTED = "discrepancy_attempts_rejected_budget"
STOP = "discrepancy_stop_reason"


@pytest.mark.parametrize(
    ("changes", "budget", "code"),
    [
        # All three attempts ran, so the solver cannot have stopped early.
        ({"stop_reason": "solver_stopped"}, {}, STOP),
        ({"stop_reason": "max_cost_usd"}, {}, STOP),
        # Nothing was rejected, and no attempt was left to reject.
        ({"attempts_rejected_budget": 1}, {}, REJECTED),
        ({"attempts_rejected_budget": 1}, {}, STOP),
        # Attempts were left, so the run did not end by reaching the limit.
        ({}, {"max_attempts": 4}, STOP),
        # A rejected attempt must exceed the budget it is said to exceed.
        (
            {
                "attempts_rejected_budget": 1,
                "rejected_cost_usd": 0.5,
                "stop_reason": "max_cost_usd",
            },
            {"max_attempts": 4},
            REJECTED,
        ),
        (
            {
                "attempts_rejected_budget": 1,
                "rejected_wall_seconds": 200.0,
                "stop_reason": "max_cost_usd",
            },
            {"max_attempts": 4},
            STOP,
        ),
        # The third attempt ran after the first two had used the whole budget.
        ({}, {"max_cost_usd": 0.2}, SPENT),
        ({}, {"max_wall_seconds": 2.0}, SPENT),
    ],
)
def test_impossible_end_state_is_refused(
    bundle: Path, changes: Json, budget: Json, code: str
) -> None:
    def change(run: Json) -> None:
        swarm(run).update(changes)
        for item in (*run["results"], *({"budget": b} for b in run["budgets"].values())):
            item["budget"].update(budget)

    edit(bundle / "run.json", change)
    refused(bundle, code)


@pytest.mark.parametrize(
    ("budget", "last", "stop", "rejected"),
    [
        (BudgetSpec(max_attempts=9, max_cost_usd=5.0, max_wall_seconds=99.0), None, "solver", 0),
        (BudgetSpec(max_attempts=9, max_cost_usd=0.2, max_wall_seconds=99.0), 0.1, "max_cost", 0),
        (BudgetSpec(max_attempts=9, max_cost_usd=5.0, max_wall_seconds=2.0), 0.1, "max_wall", 0),
        (BudgetSpec(max_attempts=9, max_cost_usd=0.5, max_wall_seconds=99.0), 0.4, "max_cost", 1),
        (BudgetSpec(max_attempts=9, max_cost_usd=5.0, max_wall_seconds=2.5), 0.1, "max_wall", 1),
    ],
)
def test_every_real_end_state_is_accepted(
    budget: BudgetSpec, last: float | None, stop: str, rejected: int
) -> None:
    """The harness itself stops after two attempts, for each reason it can give."""
    registry = verify_frontier_packs(ROOT, pack_ids=(GOLF,))

    def solve(context: AttemptContext) -> CandidateProposal | None:
        cost = 0.1 if context.attempt_index < 3 else last
        if cost is None:
            return None
        return CandidateProposal(candidate_id="demo", cost_usd=cost, wall_seconds=1.0)

    run = evaluate_frontier_arms(
        registry=registry,
        arms=[ArmSpec(arm_id="solo", label="Solo")],
        targets=registry.build_targets(pack_ids=(GOLF,)),
        budgets=budget,
        solver=solve,
        verifier=lambda _context, _proposal: VerificationOutcome(verified=False),
    )
    parsed = f._Run.model_validate_json(json.dumps(run.model_dump(mode="json")))
    audit = f._Audit(pins(), (KEY,))
    for result in parsed.results:
        assert result.stop_reason.startswith(stop)
        assert (result.attempts_executed, result.attempts_rejected_budget) == (2, rejected)
        f._replay(result, audit, "run")
    assert audit.findings == set()


@pytest.mark.parametrize(
    "metrics",
    [
        golf(-102_400, -1_979_735_841),
        # The exact product is 2**53 + 1. Multiplying as floats would round it to the score.
        golf(3, 3_002_399_751_580_331),
    ],
)
def test_golf_score_needs_positive_exact_parts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, metrics: Metrics
) -> None:
    size, cycles = metrics["proof_bytes"], metrics["prover_cycles"]
    assert size * cycles == metrics["score"] > 0
    monkeypatch.setitem(PLAN[GOLF], "swarm", [metrics, None, None])
    refused(make_bundle(tmp_path / "bundle"), "receipt_metric_mismatch")


def test_dropped_arm_result_is_refused(bundle: Path) -> None:
    edit(bundle / "run.json", lambda run: run["results"].pop())
    refused(bundle, "results_incomplete")


# FlashProve 2 --------------------------------------------------------------


def write_fp2(folder: Path, *groups: tuple[float, ...]) -> None:
    problem, rows = build_fp2_problem(FP2), list[Json]()
    key = problem.verifier.metric_key
    for index, values in enumerate(groups):
        item = attempt(problem, f"fp2 {index}")
        rows += rows_for(problem, item, *(receipt(problem, item, {key: v}) for v in values))
    write_rows(folder / "fp2.jsonl", rows)


def test_fp2_uses_the_median_replicate(bundle: Path) -> None:
    # The first attempt has the fastest single replay but the slower median.
    write_fp2(bundle, (1.0, 9.0, 8.0), (5.0, 6.0))
    card = build(bundle)
    assert card.verdict == "PUBLISHABLE"
    (row,) = card.fp2
    assert (row.problem_id, row.best_metric, row.verified_receipts) == (FP2, 6, 5)
    assert "FlashProve 2 receipts" in f.render_markdown(card)


def test_fp2_receipt_without_its_attempt_is_not_scored(bundle: Path) -> None:
    write_fp2(bundle, (5.0,), (8.0, 6.0))
    (before,) = build(bundle).fp2
    assert (before.best_metric, before.verified_receipts) == (5, 3)
    drop_attempts(bundle / "fp2.jsonl", before.best_receipt_id)
    card = build(bundle)
    assert (card.verdict, card.exit_code) == ("INCOMPLETE", 2)
    assert card.missing == (f.Finding("bundle 1 fp2", "attempt_record"),)
    (row,) = card.fp2
    assert (row.best_metric, row.verified_receipts) == (8, 2)
    # With no attempt left there is no row at all.
    write_fp2(bundle, (5.0,))
    drop_attempts(bundle / "fp2.jsonl")
    card = build(bundle)
    assert (card.verdict, card.fp2) == ("INCOMPLETE", ())


@pytest.mark.parametrize("value", [0.0, -5.0])
def test_fp2_metric_must_be_positive(bundle: Path, value: float) -> None:
    write_fp2(bundle, (value,))
    refused(bundle, "invalid_metric")


def test_forged_fp2_receipt_is_refused(bundle: Path) -> None:
    write_fp2(bundle, (5.0,))
    path = bundle / "fp2.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    item = VerificationReceipt.model_validate(rows[-1]["record"])
    forged = seal(item.model_copy(update={"signature_hex": "0" * 128}))
    rows[-1]["record"] = forged.model_dump(mode="json")
    write_rows(path, rows)
    refused(bundle, "invalid_witness_signature")


# Hostile input -------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        '{"kind": 1, "kind": 2}',
        '{"kind": NaN}',
        '{"kind": 1e999}',
        '{"a":' * 60 + "1" + "}" * 60,
        "[" * 100_000,
        "[]",
        "{",
    ],
)
@pytest.mark.parametrize("name", ["run.json", "registry.json", "ledger.jsonl"])
def test_strict_json(bundle: Path, name: str, text: str) -> None:
    put(bundle / name, text)
    with pytest.raises(PackagerError):
        build(bundle)


@pytest.mark.parametrize("name", ["run.json", "registry.json", "ledger.jsonl", "fp2.jsonl"])
def test_symlink_and_fifo_are_refused(bundle: Path, name: str) -> None:
    path = bundle / name
    real = bundle.parent / "real"
    put(real, path.read_bytes() if path.exists() else b"")
    path.unlink(missing_ok=True)
    path.symlink_to(real)
    with pytest.raises(PackagerError, match="symlink"):
        build(bundle)
    path.unlink()
    os.mkfifo(path)
    with pytest.raises(PackagerError, match="not a regular file"):
        build(bundle)


def test_bad_directories_are_refused(bundle: Path) -> None:
    link = bundle.parent / "link"
    link.symlink_to(bundle)
    for path in (link, bundle / ".." / bundle.name, bundle.parent / "absent"):
        with pytest.raises(PackagerError):
            build(path)
    put(bundle / "notes.txt", "x")
    with pytest.raises(PackagerError, match="unexpected entry"):
        build(bundle)


# Output --------------------------------------------------------------------


def test_published_files_are_safe_reproducible_and_bound(bundle: Path) -> None:
    root = bundle.parent
    for name in ("one", "two"):
        f.publish_scorecard([bundle], root / name, pins(), (KEY,))
    files = {path.name: path.read_bytes() for path in (root / "one").iterdir()}
    assert files == {path.name: path.read_bytes() for path in (root / "two").iterdir()}
    assert files.keys() == FILES
    manifest = json.loads(files["scorecard_manifest.json"])
    assert manifest["verdict"] == "PUBLISHABLE"
    assert manifest["files"] == {
        name: {"bytes": len(files[name]), "sha256": hashlib.sha256(files[name]).hexdigest()}
        for name in FILES - {"scorecard_manifest.json"}
    }
    # The run log holds host paths and the ledger holds patches. Neither is published.
    assert HOME in (bundle / "run.json").read_text()
    assert SECRET_PATCH in (bundle / "ledger.jsonl").read_text()
    for data in files.values():
        assert b"someone" not in data and SECRET_PATCH.encode() not in data
    card = json.loads(files["scorecard.json"])
    assert card["rows"][0]["spend_usd"] == {"exact": "3/10", "value": 0.3}
    svg = ET.fromstring(files["scorecard.svg"])
    assert {e.tag.rpartition("}")[2] for e in svg.iter()} == {
        "svg",
        "title",
        "rect",
        "line",
        "text",
    }
    # Four bars have a baseline. The 1x line ends before the two labels that have none.
    (line,) = (e for e in svg.iter() if e.tag.endswith("line"))
    label = next(e for e in svg.iter() if "no pinned baseline" in (e.text or ""))
    assert sum(e.tag.endswith("rect") for e in svg.iter()) == 5
    assert float(line.attrib["y2"]) < float(label.attrib["y"]) - 12
    assert {path.name for path in root.iterdir()} == {"bundle", "one", "two"}


@pytest.mark.parametrize(
    "text",
    [
        HOME,
        "/tmp/x",
        TOKEN,
        "10.0.0.7",
        "robot-swarm-1",
        "db.internal",
        "diff --git a/x b/x",
        "+++ b/x",
        "@@ -1 +1 @@",
    ],
)
def test_scan_refuses_unsafe_text(text: str) -> None:
    with pytest.raises(RefusedError) as caught:
        f._scan(f"ok\n{text}")
    assert text not in str(caught.value)


@pytest.mark.parametrize("name", [TOKEN, "robot-swarm-1"])
def test_unsafe_arm_name_is_never_published(bundle: Path, name: str) -> None:
    path = bundle / "run.json"
    put(path, path.read_text().replace('"swarm"', f'"{name}"'))
    out = bundle.parent / "out"
    with pytest.raises(RefusedError, match="output"):
        f.publish_scorecard([bundle], out, pins(), (KEY,))
    assert not out.exists()


def test_output_is_never_overwritten(bundle: Path) -> None:
    taken = bundle.parent / "taken"
    taken.mkdir()
    dangling = bundle.parent / "dangling"
    dangling.symlink_to(bundle.parent / "nowhere")
    for out in (taken, dangling, bundle / "out", bundle.parent / "x" / ".." / "out"):
        with pytest.raises(PackagerError, match="output"):
            f.publish_scorecard([bundle], out, pins(), (KEY,))
    assert list(taken.iterdir()) == []


# Command line --------------------------------------------------------------


def cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", str(SCRIPT), *args],
        cwd="/",
        env={"PATH": os.environ.get("PATH", "")},
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.slow
def test_cli_from_root_directory(bundle: Path) -> None:
    root = bundle.parent
    usage = cli("--help")
    assert usage.returncode == 0 and "--witness-pubkey" in usage.stdout

    def render(name: str, *extra: str) -> subprocess.CompletedProcess[str]:
        return cli("--bundle", str(bundle), "--out", str(root / name), *extra)

    done = render("good", "--witness-pubkey", KEY)
    assert (done.returncode, done.stderr) == (0, "")
    assert json.loads(done.stdout) == {"verdict": "PUBLISHABLE", "findings": 0, "missing": 0}
    assert {path.name for path in (root / "good").iterdir()} == FILES
    again = render("good", "--witness-pubkey", KEY)
    assert again.returncode == 4 and str(root) not in again.stderr
    unpinned = render("unpinned")
    assert unpinned.returncode == 1 and "no_trusted_witness_key" in unpinned.stderr
    assert not (root / "unpinned").exists()
    assert render("partial", "--witness-pubkey", KEY, "--all-tracks").returncode == 2
    put(bundle / "run.json", "{")
    assert render("broken", "--witness-pubkey", KEY).returncode == 4
    invalid = cli("--unknown", HOME)
    assert invalid.returncode == 4 and HOME not in invalid.stderr
