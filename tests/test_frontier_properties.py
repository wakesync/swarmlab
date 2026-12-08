"""Hypothesis property tests for deterministic, anti-Sybil frontier replay."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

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
    compute_frontier,
    compute_receipt_id,
    sha256_text,
)

T0 = datetime(2026, 1, 1, tzinfo=UTC)
BASE_SHA = "3439e485"
MODEL = ModelInfo(family="scripted", model_name="mock-solver")
HONEST = ("alice", "bob", "carol")
SETTINGS = settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])

# Integer-valued metrics keep float arithmetic exact so conservation can be
# checked with equality rather than tolerances.
metric_values = st.integers(min_value=-40, max_value=40).map(float)
verdicts = st.sampled_from(list(Verdict))


@dataclass(frozen=True)
class Scenario:
    problem: ProblemSpec
    attempts: list[Attempt]
    receipts: list[VerificationReceipt]


def _problem(direction: MetricDirection, baseline: float | None) -> ProblemSpec:
    return ProblemSpec(
        problem_id="prop-problem",
        title="Property problem",
        description="Generated problem for frontier property tests.",
        repo_url="https://example.com/prop.git",
        base_sha=BASE_SHA,
        verifier=VerifierSpec(command=("verify",), metric_key="m", direction=direction),
        baseline_metric=baseline,
    )


def _attempt(contributor: str, hypothesis: str) -> Attempt:
    return Attempt(
        attempt_id=compute_attempt_id(
            "prop-problem", None, BASE_SHA, contributor, hypothesis, hypothesis
        ),
        problem_id="prop-problem",
        base_sha=BASE_SHA,
        contributor_id=contributor,
        model=MODEL,
        hypothesis=hypothesis,
        patch_diff=hypothesis,
        created_at=T0,
    )


def _receipt(
    attempt: Attempt, verdict: Verdict, metric: float | None, seconds: int, nonce: str
) -> VerificationReceipt:
    value = metric if verdict is Verdict.PASS else None
    stdout = sha256_text(f"stdout:{nonce}")
    stderr = sha256_text("stderr")
    env = sha256_text("env")
    return VerificationReceipt(
        receipt_id=compute_receipt_id(
            attempt.attempt_id, verdict, value, stdout, stderr, env, BASE_SHA
        ),
        attempt_id=attempt.attempt_id,
        problem_id=attempt.problem_id,
        verdict=verdict,
        metric_value=value,
        evidence_level=EvidenceLevel.REPLICATED,
        sandbox_kind=SandboxKind.DOCKER,
        security_acceptance=False,
        stdout_sha256=stdout,
        stderr_sha256=stderr,
        duration_seconds=0.0,
        environment_digest=env,
        replayed_from_base_sha=BASE_SHA,
        verified_at=T0 + timedelta(seconds=seconds),
    )


@st.composite
def scenarios(draw: st.DrawFn, *, require_baseline: bool = False) -> Scenario:
    direction = draw(st.sampled_from(list(MetricDirection)))
    baseline_strategy = metric_values if require_baseline else st.none() | metric_values
    baseline = draw(baseline_strategy)
    n_attempts = draw(st.integers(min_value=0, max_value=10))
    attempts = [_attempt(draw(st.sampled_from(HONEST)), f"honest-{i}") for i in range(n_attempts)]
    receipts: list[VerificationReceipt] = []
    if attempts:
        n_receipts = draw(st.integers(min_value=0, max_value=16))
        for j in range(n_receipts):
            target = draw(st.sampled_from(attempts))
            verdict = draw(st.sampled_from([Verdict.PASS, Verdict.PASS, *Verdict]))
            metric = draw(metric_values)
            # Narrow time range so ties on verified_at are common.
            seconds = draw(st.integers(min_value=0, max_value=8))
            receipts.append(_receipt(target, verdict, metric, seconds, f"honest-{j}"))
    return Scenario(_problem(direction, baseline), attempts, receipts)


def _better(direction: MetricDirection, a: float, b: float) -> bool:
    return a < b if direction is MetricDirection.MINIMIZE else a > b


def _initial_metric(scenario: Scenario) -> float | None:
    """Independent oracle: baseline, else the earliest counted PASS metric."""
    if scenario.problem.baseline_metric is not None:
        return scenario.problem.baseline_metric
    known = {a.attempt_id for a in scenario.attempts}
    passes = sorted(
        (r for r in scenario.receipts if r.verdict is Verdict.PASS and r.attempt_id in known),
        key=lambda r: (r.verified_at, r.receipt_id),
    )
    return passes[0].metric_value if passes else None


@SETTINGS
@given(data=st.data(), scenario=scenarios())
def test_permutation_invariance(data: st.DataObject, scenario: Scenario) -> None:
    reference = compute_frontier(scenario.problem, scenario.attempts, scenario.receipts)
    shuffled_attempts = data.draw(st.permutations(scenario.attempts))
    shuffled_receipts = data.draw(st.permutations(scenario.receipts))
    assert compute_frontier(scenario.problem, shuffled_attempts, shuffled_receipts) == reference
    doubled = compute_frontier(
        scenario.problem,
        [*shuffled_attempts, *scenario.attempts],
        [*scenario.receipts, *shuffled_receipts],
    )
    assert doubled == reference


@SETTINGS
@given(scenario=scenarios())
def test_frontier_history_is_strictly_monotone(scenario: Scenario) -> None:
    snap = compute_frontier(scenario.problem, scenario.attempts, scenario.receipts)
    direction = snap.direction
    metrics = [entry.metric_value for entry in snap.frontier_history]
    for earlier, later in itertools.pairwise(metrics):
        assert _better(direction, later, earlier)
    times = [entry.verified_at for entry in snap.frontier_history]
    assert times == sorted(times)
    for entry in snap.frontier_history:
        assert entry.marginal_delta > 0.0
    if snap.baseline_metric is not None and metrics:
        assert _better(direction, metrics[0], snap.baseline_metric)
    if metrics:
        assert snap.best_metric == metrics[-1]
        assert snap.best_attempt_id == snap.frontier_history[-1].attempt_id
    attempt_ids = [entry.attempt_id for entry in snap.frontier_history]
    assert len(attempt_ids) == len(set(attempt_ids))


@SETTINGS
@given(scenario=scenarios())
def test_credit_conservation(scenario: Scenario) -> None:
    snap = compute_frontier(scenario.problem, scenario.attempts, scenario.receipts)
    credited = math.fsum(c.total_marginal_delta for c in snap.credits)
    history = math.fsum(e.marginal_delta for e in snap.frontier_history)
    assert credited == history
    assert sum(c.frontier_advances for c in snap.credits) == len(snap.frontier_history)
    initial = _initial_metric(scenario)
    if snap.best_metric is None:
        assert initial is None
        assert history == 0.0
    else:
        assert initial is not None
        assert history == abs(snap.best_metric - initial)
    assert sum(c.total_attempts for c in snap.credits) == snap.total_attempts
    assert sum(c.passed_attempts for c in snap.credits) == snap.passed_attempts
    for credit in snap.credits:
        assert credit.frontier_advances <= credit.passed_attempts <= credit.total_attempts


@st.composite
def sybil_injections(draw: st.DrawFn) -> tuple[Scenario, list[Attempt], list[VerificationReceipt]]:
    scenario = draw(scenarios(require_baseline=True))
    baseline = scenario.problem.baseline_metric
    assert baseline is not None
    direction = scenario.problem.verifier.direction
    honest_snap = compute_frontier(scenario.problem, scenario.attempts, scenario.receipts)
    best = honest_snap.best_metric
    assert best is not None
    worse_sign = 1.0 if direction is MetricDirection.MINIMIZE else -1.0
    last_honest = max((r.verified_at for r in scenario.receipts), default=T0)
    after_seconds = int((last_honest - T0).total_seconds()) + 1

    sybil_attempts: list[Attempt] = []
    sybil_receipts: list[VerificationReceipt] = []
    n_sybils = draw(st.integers(min_value=1, max_value=12))
    for k in range(n_sybils):
        attempt = _attempt(f"sybil-{draw(st.integers(0, 3))}", f"sybil-{k}")
        sybil_attempts.append(attempt)
        kind = draw(st.sampled_from(["no-better-than-baseline", "late-duplicate", "non-pass"]))
        nonce = f"sybil-{k}"
        if kind == "no-better-than-baseline":
            # Equal to or worse than the baseline, verified at any time.
            margin = float(draw(st.integers(min_value=0, max_value=20)))
            metric = baseline + worse_sign * margin
            seconds = draw(st.integers(min_value=0, max_value=after_seconds + 5))
            sybil_receipts.append(_receipt(attempt, Verdict.PASS, metric, seconds, nonce))
        elif kind == "late-duplicate":
            # Duplicates or regresses the final honest frontier, after it was set.
            margin = float(draw(st.integers(min_value=0, max_value=20)))
            metric = best + worse_sign * margin
            seconds = after_seconds + draw(st.integers(min_value=0, max_value=5))
            sybil_receipts.append(_receipt(attempt, Verdict.PASS, metric, seconds, nonce))
        else:
            verdict = draw(st.sampled_from([v for v in Verdict if v is not Verdict.PASS]))
            seconds = draw(st.integers(min_value=0, max_value=after_seconds + 5))
            sybil_receipts.append(_receipt(attempt, verdict, None, seconds, nonce))

    # Receipt-replay Sybils: re-verify already-passed honest attempts later with
    # arbitrary (even better) metrics. Only the earliest PASS may count.
    passed_ids = sorted({r.attempt_id for r in scenario.receipts if r.verdict is Verdict.PASS})
    by_id = {a.attempt_id: a for a in scenario.attempts}
    n_replays = draw(st.integers(min_value=0, max_value=4)) if passed_ids else 0
    for k in range(n_replays):
        target = by_id[draw(st.sampled_from(passed_ids))]
        metric = draw(metric_values)
        seconds = after_seconds + draw(st.integers(min_value=0, max_value=5))
        sybil_receipts.append(_receipt(target, Verdict.PASS, metric, seconds, f"replay-{k}"))
    return scenario, sybil_attempts, sybil_receipts


@SETTINGS
@given(data=st.data(), injected=sybil_injections())
def test_sybil_injection_changes_nothing(
    data: st.DataObject,
    injected: tuple[Scenario, list[Attempt], list[VerificationReceipt]],
) -> None:
    scenario, sybil_attempts, sybil_receipts = injected
    before = compute_frontier(scenario.problem, scenario.attempts, scenario.receipts)
    all_attempts = data.draw(st.permutations([*scenario.attempts, *sybil_attempts]))
    all_receipts = data.draw(st.permutations([*scenario.receipts, *sybil_receipts]))
    after = compute_frontier(scenario.problem, all_attempts, all_receipts)

    assert after.best_metric == before.best_metric
    assert after.best_attempt_id == before.best_attempt_id
    assert after.frontier_history == before.frontier_history

    before_credit = {c.contributor_id: c for c in before.credits}
    after_credit = {c.contributor_id: c for c in after.credits}
    for contributor_id, credit in before_credit.items():
        assert after_credit[contributor_id].total_marginal_delta == credit.total_marginal_delta
        assert after_credit[contributor_id].frontier_advances == credit.frontier_advances
        assert after_credit[contributor_id].passed_attempts == credit.passed_attempts
    for contributor_id, credit in after_credit.items():
        if contributor_id.startswith("sybil-"):
            assert credit.total_marginal_delta == 0.0
            assert credit.frontier_advances == 0
