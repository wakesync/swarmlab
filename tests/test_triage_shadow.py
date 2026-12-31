"""Shadow-only, ledger replay, temporal holdout and quarantine tests."""

from __future__ import annotations

import fcntl
import json
import math
import random
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from swarmlab.contracts import (
    Attempt,
    EvidenceLevel,
    MetricDirection,
    ModelInfo,
    ProblemSpec,
    SandboxKind,
    Verdict,
    VerificationReceipt,
    VerifierSpec,
    compute_attempt_id,
    compute_receipt_id,
)
from swarmlab.harness.live_agent import DEFAULT_EVIDENCE_FLOOR, compute_trusted_frontier
from swarmlab.rlvr import triage_shadow as t
from swarmlab.rlvr.distill import DataRightsLane, classify_data_rights, triage_example
from witness_signing import REJECT_CMD, seal, sign_receipt

_BASE = "a" * 12
_START = datetime(2026, 1, 1, tzinfo=UTC)
_SECRET = "private-patch-text"
_PROBLEM = ProblemSpec(
    problem_id="test",
    title="test",
    description="test",
    repo_url="https://example.invalid/test",
    base_sha=_BASE,
    allowed_paths=("src/",),
    baseline_metric=0.0,
    verifier=VerifierSpec(
        command=("verify",), metric_key="score", direction=MetricDirection.MAXIMIZE
    ),
)


def _attempt(i: int) -> Attempt:
    a = Attempt(
        attempt_id="a" * 16,
        problem_id="test",
        base_sha=_BASE,
        contributor_id="worker",
        model=ModelInfo(family="local", model_name="test", inference_mode="local_gpu"),
        hypothesis=_SECRET,
        patch_diff="--- a/src/a\n+++ b/src/a\n@@\n" + f"+{_SECRET}\n" * (1 if i % 2 else 80),
        created_at=_START + timedelta(seconds=i),
        metadata={"verdict": "fail", "metric_value": str(i)},
    )
    return a.model_copy(update={"attempt_id": compute_attempt_id(a)})


def _receipt(
    a: Attempt, score: float, level: EvidenceLevel = EvidenceLevel.LIMITED
) -> VerificationReceipt:
    """Unsigned, so only LIMITED is supported. ``_signed`` makes stronger evidence."""
    r = VerificationReceipt(
        receipt_id="r" * 16,
        attempt_id=a.attempt_id,
        problem_id=a.problem_id,
        verdict=Verdict.PASS,
        metric_value=score,
        evidence_level=level,
        sandbox_kind=SandboxKind.OPENSWARM_FIRECRACKER,
        security_acceptance=True,
        stdout_sha256="0" * 64,
        stderr_sha256="0" * 64,
        duration_seconds=1,
        environment_digest="e" * 16,
        replayed_from_base_sha=_BASE,
        verified_at=a.created_at + timedelta(seconds=1),
    )
    return r.model_copy(update={"receipt_id": compute_receipt_id(r)})


def _signed(
    a: Attempt, score: float, level: EvidenceLevel = EvidenceLevel.VERIFIED_ORACLE
) -> VerificationReceipt:
    return sign_receipt(_receipt(a, score, level), _PROBLEM, a, hostile=(REJECT_CMD,))


def _history(n: int = 120) -> tuple[list[Attempt], list[VerificationReceipt]]:
    attempts = [_attempt(i) for i in range(n)]
    return attempts, [_receipt(a, i // 2 + 1) for i, a in enumerate(attempts)]


def test_frontier_replay() -> None:
    a, r = _history(7)
    r[4] = r[4].model_copy(update={"security_acceptance": False})
    r[5] = r[5].model_copy(update={"verdict": Verdict.FAIL})
    r[6] = r[6].model_copy(update={"evidence_level": EvidenceLevel.EXPLORATORY})
    later = _receipt(a[0], 100).model_copy(update={"verified_at": _START + timedelta(days=1)})
    model = t.ShadowTriageScorer.fit(_PROBLEM, a, [later, *r, r[0]])
    assert (model.passing_attempts, model.frontier_positives, model.receipts_seen) == (4, 2, 9)
    no_baseline = _PROBLEM.model_copy(update={"baseline_metric": None})
    assert t.ShadowTriageScorer.fit(no_baseline, a, r).frontier_positives == 1
    minimize = _PROBLEM.model_copy(
        update={
            "baseline_metric": 3.0,
            "verifier": _PROBLEM.verifier.model_copy(
                update={"direction": MetricDirection.MINIMIZE}
            ),
        }
    )
    assert t.ShadowTriageScorer.fit(minimize, a, r).frontier_positives == 1


def test_floor_and_abstention(tmp_path: Path) -> None:
    a, r = _history()
    with pytest.raises(ValueError, match=">= 60"):
        t.ShadowTriageScorer.fit(_PROBLEM, a, r, min_frontier_positives=59)
    for model in (
        t.ShadowTriageScorer.fit(_PROBLEM, a, r[:-2]),
        t.ShadowTriageScorer.fit(_PROBLEM, a, r, min_frontier_positives=61),
    ):
        with pytest.raises(ValueError, match="floor"):
            model.log_shadow(a[0], tmp_path / "log", active_discard=True)
        model.log_shadow(a[0], tmp_path / "log")
    for line in (tmp_path / "log").read_text().splitlines():
        row = json.loads(line)
        assert row["calibrated"] is False and row["probability"] is None
        assert row["recommendation"] == "abstain" and row["discarded"] is False
        assert row["provenance"] == "closed_model_non_gym"
    assert t.ShadowTriageScorer.fit(_PROBLEM, a[::2], r[::2]).calibration is None
    r[84] = r[84].model_copy(update={"verified_at": r[83].verified_at})
    assert t.ShadowTriageScorer.fit(_PROBLEM, a, r).calibration is None


def test_temporal_holdouts_and_fit(tmp_path: Path) -> None:
    a, r = _history()
    model = t.ShadowTriageScorer.fit(_PROBLEM, a, r)
    assert model == t.ShadowTriageScorer.fit(_PROBLEM, a[::-1], r[::-1])
    assert model.frontier_positives == 60
    fit = model.calibration
    assert fit is not None
    assert sum(b.count for b in fit.reliability) == 36
    assert sum(b.count * b.observed_rate for b in fit.reliability) == 18
    assert fit.brier < 0.25
    with pytest.raises(ValueError, match="shadow only"):
        model.log_shadow(a[0], tmp_path / "log", active_discard=True)
    # Invert the feature association in one partition at a time.
    for start, end in ((84, 120), (58, 84)):
        changed = a.copy()
        for i in range(start, end):
            changed[i] = a[i].model_copy(update={"patch_diff": a[i ^ 1].patch_diff})
        other = t.ShadowTriageScorer.fit(_PROBLEM, changed, r).calibration
        assert other is not None and other.weights == fit.weights
        if start == 84:
            assert other.threshold == fit.threshold
            assert other.platt == fit.platt and other.brier > 0.25
        else:
            assert other.platt != fit.platt
    assert t._features(a[0]) == t._features(
        a[0].model_copy(update={"metadata": {"frontier_delta": "999", "witness_passed": "true"}})
    )


def test_persistence_and_provenance(tmp_path: Path) -> None:
    a, r = _history()
    model = t.ShadowTriageScorer.fit(_PROBLEM, a, r)
    path = tmp_path / "model"
    model.save(path)
    loaded = t.ShadowTriageScorer.load(path)
    assert model == loaded
    log = tmp_path / "log"
    loaded.log_shadow(a[0], log)
    loaded.log_shadow(a[1], log)
    hi, lo = map(json.loads, log.read_text().splitlines())
    assert (
        hi["probability"] > 0.5 > lo["probability"] and hi["recommendation"] != lo["recommendation"]
    )
    assert hi["threshold"] == hi["probability"] > lo["probability"]
    assert hi["status"] == "reconsider"
    assert hi["discarded"] is lo["discarded"] is False
    assert _SECRET not in path.read_text() + log.read_text()
    data = json.loads(path.read_text())
    for row in (data, hi, lo):
        assert row["provenance"] == "closed_model_non_gym"
        assert classify_data_rights(row) == DataRightsLane.RED
        assert classify_data_rights({"provenance": row["provenance"]}) == DataRightsLane.RED
    for key in ("provenance", "rights_class"):
        path.write_text(json.dumps({k: v for k, v in data.items() if k != key}))
        with pytest.raises(ValueError):
            t.ShadowTriageScorer.load(path)
    data["calibration"]["weights"][0] = math.inf
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        t.ShadowTriageScorer.load(path)


@pytest.mark.parametrize("bad", [math.inf, -math.inf, math.nan])
def test_finite(bad: float) -> None:
    a, r = _history(1)
    with pytest.raises(ValueError, match="nonfinite"):
        t.ShadowTriageScorer.fit(_PROBLEM, a, [r[0].model_copy(update={"metric_value": bad})])
    with pytest.raises(ValueError):
        t._sigmoid(bad)
    assert t._sigmoid(-1e308) == 0 and t._sigmoid(1e308) == 1


def test_untrusted_paths_and_bounds(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    model = t.ShadowTriageScorer.fit(_PROBLEM, [], [])
    path = tmp_path / "model"
    path.write_bytes(b" " * 16385)
    with pytest.raises(ValueError, match="oversized"):
        t.ShadowTriageScorer.load(path)
    link = tmp_path / "alias"
    link.symlink_to(path)
    with pytest.raises(ValueError, match="symlink"):
        model.save(link)
    with pytest.raises(ValueError, match="symlink"):
        t.ShadowTriageScorer.load(link)
    model.log_shadow(_attempt(1), link)
    model.log_shadow(_attempt(1), path)
    model.log_shadow(_attempt(1).model_copy(update={"patch_diff": "x" * (2**21 + 1)}), path)
    assert len(caplog.records) == 3 and path.read_bytes() == b" " * 16385
    with pytest.raises(ValueError, match="oversized"):
        t.ShadowTriageScorer.fit(_PROBLEM, [_attempt(1)] * 50001, [])


def _worker(path: Path, begin: int) -> None:
    model = t.ShadowTriageScorer.fit(_PROBLEM, [], [])
    for i in range(begin, begin + 25):
        model.log_shadow(_attempt(i), path)


def test_held_lock_warns_once_and_returns(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    model = t.ShadowTriageScorer.fit(_PROBLEM, [], [])
    path = tmp_path / "log"
    # Release the lock before joining the worker even if blocking flock regresses.
    with ThreadPoolExecutor(max_workers=1) as pool, path.open("wb") as holder:
        fcntl.flock(holder, fcntl.LOCK_EX)
        pool.submit(model.log_shadow, _attempt(1), path).result(timeout=5)
    assert len(caplog.records) == 1 and caplog.records[0].levelname == "WARNING"
    assert path.read_bytes() == b""
    model.log_shadow(_attempt(1), path)
    assert len(path.read_bytes().splitlines()) == 1


def test_concurrent_append(tmp_path: Path) -> None:
    path = tmp_path / "log"
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(_worker, path, i * 25) for i in range(3)]
        for job in jobs:
            job.result()
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == len({r["candidate_id"] for r in rows}) == 75


def test_pre_witness_distill_feature_parity() -> None:
    for patch in ("diff --git a/a b/a\n--- a/a\n+++ b/a\n-a\n+b\n", "+++ b/b\n+extra\n", ""):
        a = _attempt(0).model_copy(update={"patch_diff": patch})
        expected = triage_example(
            {"problem_id": a.problem_id, "witness_passed": False, "patch_diff": patch}
        )["features"]
        assert t._features(a) == (
            1.0,
            math.log1p(expected["diff_lines"]) / 5,
            math.log1p(expected["files_touched"]) / 5,
        )


def test_exact_miss_bound() -> None:
    assert t.miss_upper_95(0, 0) == t.miss_upper_95(1, 1) == 1
    assert math.isclose(t.miss_upper_95(0, 5), 1 - 0.05**0.2)
    assert math.isclose(t.miss_upper_95(1, 2), math.sqrt(0.95))
    p = t.miss_upper_95(3, 19)
    assert math.isclose(sum(math.comb(19, k) * p**k * (1 - p) ** (19 - k) for k in range(4)), 0.05)
    assert 0 < t.miss_upper_95(25000, 50000) < 1
    with pytest.raises(ValueError):
        t.miss_upper_95(3, 2)


def test_grouped_cv_handles_deep_lineage_and_degenerate_folds() -> None:
    a, r = _history(40)
    for i in range(1, 8):
        a[i] = a[i].model_copy(update={"parent_attempt_id": a[i - 1].attempt_id})
    # Passing grandchildren must stay together through missing outcomes.
    folds = t._fold_ids(t._lineages({x.attempt_id: x for x in a}, [x.attempt_id for x in a[::2]]))
    assert len(set(folds)) == 5 and len(set(folds[:4])) == 1
    assert t.ShadowTriageScorer.fit(_PROBLEM, a, r).grouped_cv_auroc == 1.0
    assert t.ShadowTriageScorer.fit(_PROBLEM, a[:8], r[:8]).grouped_cv_auroc is None
    assert t._auc([(0.1, False), (0.1, True)]) == 0.5
    assert t._auc([(0.1, True)]) is None


def test_threshold_is_train_only_with_inclusive_ties() -> None:
    scores = [i / 100 for i in range(40)]
    threshold = t._threshold(scores[::-1])
    assert sum(p >= threshold for p in scores) == 38
    assert t._threshold([0.25] * 30) == 0.25
    a, r = _history()
    ref = t.ShadowTriageScorer.fit(_PROBLEM, a, r)
    assert ref.time_split is not None and ref.time_split.auroc == 1.0
    for i in range(84, 120):
        r[i] = _receipt(a[i], 1000 + i)
    changed = t.ShadowTriageScorer.fit(_PROBLEM, a, r)
    assert changed.time_split is not None and changed.time_split.auroc is None
    assert changed.time_split.training_threshold == ref.time_split.training_threshold
    assert changed.time_split.misses == 18 and changed.time_split.positives == 36


@pytest.mark.parametrize("n", [0, 1, 2, 9, 30])
def test_sparse_diagnostics_never_publish_probabilities(n: int, tmp_path: Path) -> None:
    a, r = _history(n)
    model = t.ShadowTriageScorer.fit(_PROBLEM, a, r)
    assert model.status == "insufficient_data" and model.calibration is None
    model.save(tmp_path / "model")
    assert model == t.ShadowTriageScorer.load(tmp_path / "model")
    if n < 3:
        assert model.time_split is None
    else:
        report = model.time_split
        assert report is not None and report.score_kind == "logistic"
        assert report.count == n - 7 * n // 10 and report.misses == 0
        assert math.isclose(report.miss_upper_95, 1 - 0.05 ** (1 / report.positives))
    model.log_shadow(_attempt(99), tmp_path / "log")
    row = json.loads((tmp_path / "log").read_text())
    assert row["probability"] is row["threshold"] is None
    assert row["status"] == "insufficient_data" and row["recommendation"] == "abstain"
    with pytest.raises(ValueError, match="floor"):
        model.log_shadow(_attempt(99), tmp_path / "log", active_discard=True)


def test_newton_rare_advances_and_separable_platt() -> None:
    rng = random.Random(0)
    rare: list[t._Row] = []
    for _ in range(300):
        changed = int(math.exp(rng.uniform(0.7, 6)))
        x = (1.0, math.log1p(changed) / 5, math.log1p(1) / 5)
        rare.append((x, rng.random() < t._sigmoid(-4.6 + 3.2 * x[1])))
    assert 25 <= sum(y for _, y in rare) <= 40
    separable: list[t._Row] = [
        ((1.0, 4.0 if i % 10 == 0 else -4.0), i % 10 == 0) for i in range(300)
    ]
    for rows in (rare, separable):
        w = t._logistic(rows)
        assert w[1] > 0
        for j, weight in enumerate(w):
            gradient = math.fsum(
                (t._sigmoid(math.sumprod(w, x)) - y) * x[j] for x, y in rows
            ) / len(rows)
            assert abs(gradient + (0.01 * weight if j else 0)) < 1e-9
    with pytest.raises(ArithmeticError):
        t._logistic([((1.0, 0.0), False)])


def test_live_frontier_and_excluded_pass_population(tmp_path: Path) -> None:
    a, _ = _history(4)
    limited = _receipt(a[0], 10)
    oracle = _signed(a[1], 5)
    exploratory = _receipt(a[2], 50).model_copy(
        update={"evidence_level": EvidenceLevel.EXPLORATORY}
    )
    insecure = _receipt(a[3], 60).model_copy(update={"security_acceptance": False})
    r = [limited, oracle, exploratory, exploratory, insecure]
    live = compute_trusted_frontier(_PROBLEM, a, r)
    assert [e.attempt_id for e in live.frontier_history] == [a[0].attempt_id]
    model = t.ShadowTriageScorer.fit(_PROBLEM, a, r)
    assert model.passing_attempts == live.passed_attempts == 2
    assert model.frontier_positives == len(live.frontier_history) == 1
    assert model.excluded_pass_attempts == 2
    model.save(tmp_path / "m")
    assert t.ShadowTriageScorer.load(tmp_path / "m").evidence_floor == DEFAULT_EVIDENCE_FLOOR
    # An excluded replay of an included attempt is not another exclusion.
    retry = _signed(a[2], 7, EvidenceLevel.REPLICATED)
    assert t.ShadowTriageScorer.fit(_PROBLEM, a, [*r, retry]).excluded_pass_attempts == 1
    a, r = _history()
    assert {x.evidence_level for x in r} == {EvidenceLevel.LIMITED}
    full = t.ShadowTriageScorer.fit(_PROBLEM, a, r)
    assert full.frontier_positives == 60 and full.passing_attempts == 120
    assert full.excluded_pass_attempts == 0


@pytest.mark.parametrize("level", [EvidenceLevel.REPLICATED, EvidenceLevel.VERIFIED_ORACLE])
@pytest.mark.parametrize("kind", ["unsigned", "forged"])
def test_unsupported_evidence_trains_nothing(level: EvidenceLevel, kind: str) -> None:
    a, _ = _history(2)
    good, bad = _signed(a[0], 5, level), _signed(a[1], 50, level)
    if kind == "unsigned":
        bad = _receipt(a[1], 50, level)
    else:
        bad = seal(bad.model_copy(update={"signature_hex": "0" * 128}))
    live = compute_trusted_frontier(_PROBLEM, a, [good, bad])
    assert [e.attempt_id for e in live.frontier_history] == [a[0].attempt_id]
    model = t.ShadowTriageScorer.fit(_PROBLEM, a, [good, bad])
    assert model.passing_attempts == live.passed_attempts == 1
    assert model.frontier_positives == 1
    # It is still counted as a pass that was left out.
    assert (model.excluded_pass_attempts, model.receipts_seen) == (1, 2)


@pytest.mark.parametrize("level", [EvidenceLevel.LIMITED, EvidenceLevel.VERIFIED_ORACLE])
@pytest.mark.parametrize("moved", ["patch", "command", "base", "blank base", None])
def test_a_foreign_receipt_wins_no_trusted_frontier(
    level: EvidenceLevel, moved: str | None
) -> None:
    (a, other), _ = _history(2)
    problem, signed_for, base = _PROBLEM, a, _BASE
    if moved == "patch":
        signed_for = other
    elif moved == "command":
        verifier = _PROBLEM.verifier.model_copy(update={"command": ("another",)})
        problem = _PROBLEM.model_copy(update={"verifier": verifier})
    elif moved is not None:
        base = "f" * 40 if moved == "base" else " " * 7
    draft = _receipt(a, 50, level).model_copy(update={"replayed_from_base_sha": base})
    foreign = sign_receipt(draft, problem, signed_for, hostile=(REJECT_CMD,))
    later = _signed(a, 5).model_copy(update={"verified_at": _START + timedelta(days=1)})
    alone = compute_trusted_frontier(_PROBLEM, [a, other], [foreign])
    both = compute_trusted_frontier(_PROBLEM, [a, other], [foreign, later])
    if moved is None:
        assert alone.best_metric == both.best_metric == 50
        return
    assert (alone.best_metric, alone.best_attempt_id, alone.passed_attempts) == (0, None, 0)
    # It also does not hide the honest receipt of the same attempt.
    assert (both.best_metric, both.best_attempt_id) == (5, a.attempt_id)


@pytest.mark.parametrize("kind", [k for k in SandboxKind if k != "openswarm_firecracker"])
def test_only_firecracker_receipts_train(kind: SandboxKind) -> None:
    a, _ = _history(2)
    good, other = _receipt(a[0], 5), _receipt(a[1], 50)
    other = seal(other.model_copy(update={"sandbox_kind": kind}))
    live = compute_trusted_frontier(_PROBLEM, a, [good, other])
    model = t.ShadowTriageScorer.fit(_PROBLEM, a, [good, other])
    assert model.passing_attempts == live.passed_attempts == 1
    assert (model.frontier_positives, model.excluded_pass_attempts) == (1, 1)


def test_cross_cut_counts_and_validation(tmp_path: Path) -> None:
    a, r = _history()
    independent = t.ShadowTriageScorer.fit(_PROBLEM, a, r).time_split
    assert (
        independent and independent.shared_lineage_rows == independent.shared_lineage_positives == 0
    )
    for i in range(1, len(a)):
        a[i] = a[i].model_copy(update={"parent_attempt_id": a[i - 1].attempt_id})
    model = t.ShadowTriageScorer.fit(_PROBLEM, a, r)
    report = model.time_split
    assert report and report.shared_lineage_rows == report.count == 36
    assert report.shared_lineage_positives == report.positives == 18
    assert model.grouped_cv_auroc is None
    for updates in (
        {"shared_lineage_rows": 37},
        {"shared_lineage_positives": 19},
        {"shared_lineage_rows": 17},
        {"shared_lineage_positives": 17},
        {"miss_upper_95": 0.0},
    ):
        model.model_copy(update={"time_split": report.model_copy(update=updates)}).save(
            tmp_path / "bad"
        )
        with pytest.raises(ValueError, match="inconsistent time evaluation"):
            t.ShadowTriageScorer.load(tmp_path / "bad")


def test_shadow_observation_failures_warn_without_content(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    model = t.ShadowTriageScorer.fit(_PROBLEM, [], [])
    a = _attempt(0)
    log = tmp_path / "sensitive-path"
    log.write_bytes(b'{"torn":')
    for _ in range(2):
        model.log_shadow(a, log)
    assert log.read_bytes() == b'{"torn":'
    model.log_shadow(a, tmp_path / "missing" / "sensitive-path")
    model.log_shadow(a.model_copy(update={"patch_diff": _SECRET + "\ud800"}), tmp_path / "new")
    assert not (tmp_path / "new").exists()
    assert len(caplog.records) == 4 and all(
        record.levelname == "WARNING" for record in caplog.records
    )
    assert _SECRET not in caplog.text and "sensitive-path" not in caplog.text
    with pytest.raises(ValueError, match="different problem"):
        model.log_shadow(a.model_copy(update={"problem_id": "other"}), log)


def test_saved_model_and_runtime_floors(tmp_path: Path) -> None:
    a, r = _history()
    model = t.ShadowTriageScorer.fit(_PROBLEM, a, r)
    path = tmp_path / "m"
    for updates in (
        {"min_frontier_positives": 59},
        {"frontier_positives": 59},
        {"excluded_pass_attempts": 1},
    ):
        model.model_copy(update=updates).save(path)
        with pytest.raises(ValueError):
            t.ShadowTriageScorer.load(path)
    path.write_text(model.model_dump_json() + "\n")
    with pytest.raises(ValueError, match="noncanonical"):
        t.ShadowTriageScorer.load(path)
    copied = model.model_copy(update={"min_frontier_positives": 1, "frontier_positives": 1})
    assert copied.status == "insufficient_data"
    copied.log_shadow(a[0], tmp_path / "log")
    row = json.loads((tmp_path / "log").read_text())
    assert row["probability"] is None and row["recommendation"] == "abstain"
    with pytest.raises(ValueError, match="floor"):
        copied.log_shadow(a[0], tmp_path / "log", active_discard=True)


def test_brier_and_calibration_cut_ties(tmp_path: Path) -> None:
    a, r = _history()
    model = t.ShadowTriageScorer.fit(_PROBLEM, a, r)
    assert model.calibration
    for attempt in a[84:]:
        model.log_shadow(attempt, tmp_path / "log")
    scores = [
        json.loads(line)["probability"] for line in (tmp_path / "log").read_text().splitlines()
    ]
    expected = math.fsum((p - (i % 2 == 0)) ** 2 for i, p in enumerate(scores)) / 36
    assert math.isclose(model.calibration.brier, expected)
    r[58] = r[58].model_copy(update={"verified_at": r[57].verified_at})
    tied = t.ShadowTriageScorer.fit(_PROBLEM, a, r)
    assert tied.calibration is None and tied.time_split and tied.time_split.score_kind == "logistic"
