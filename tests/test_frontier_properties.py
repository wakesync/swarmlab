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
    verify_frontier_determinism,
)

T0 = datetime(2026, 1, 1, tzinfo=UTC)
BASE_SHA = "3439e485"
MODEL = ModelInfo(family="scripted", model_name="mock-solver")
HONEST = ("alice", "bob", "carol")
SETTINGS = settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])

# Small integer-valued metrics keep every delta, per-contributor subtotal, and
# final sum exactly representable, so conservation is checked with equality.
# Ordinary decimal metrics (hundredths) incur IEEE-754 rounding in each
# marginal delta, so conservation is checked with a tight tolerance instead.
# Representable metrics and deltas alone do not guarantee exactness: the
# per-contributor subtotals and final accumulation must be representable too
# (see test_credit_conservation_subtotal_rounding_needs_tolerance).
integer_metrics = st.integers(min_value=-40, max_value=40).map(float)
decimal_metrics = st.integers(min_value=-4000, max_value=4000).map(lambda n: n / 100)
metric_values = integer_metrics
CONSERVATION_REL_TOL = 1e-12
CONSERVATION_ABS_TOL = 1e-12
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
    draft = Attempt(
        attempt_id="0" * 64,
        problem_id="prop-problem",
        base_sha=BASE_SHA,
        contributor_id=contributor,
        model=MODEL,
        hypothesis=hypothesis,
        patch_diff=hypothesis,
        created_at=T0,
    )
    return draft.model_copy(update={"attempt_id": compute_attempt_id(draft)})


def _receipt(
    attempt: Attempt,
    verdict: Verdict,
    metric: float | None,
    seconds: int,
    nonce: str,
    *,
    accepted: bool = False,
    level: EvidenceLevel = EvidenceLevel.REPLICATED,
) -> VerificationReceipt:
    value = metric if verdict is Verdict.PASS else None
    stdout = sha256_text(f"stdout:{nonce}")
    stderr = sha256_text("stderr")
    env = sha256_text("env")
    draft = VerificationReceipt(
        receipt_id="0" * 64,
        attempt_id=attempt.attempt_id,
        problem_id=attempt.problem_id,
        verdict=verdict,
        metric_value=value,
        evidence_level=level,
        sandbox_kind=SandboxKind.OPENSWARM_FIRECRACKER if accepted else SandboxKind.DOCKER,
        security_acceptance=accepted,
        stdout_sha256=stdout,
        stderr_sha256=stderr,
        duration_seconds=0.0,
        environment_digest=env,
        replayed_from_base_sha=BASE_SHA,
        verified_at=T0 + timedelta(seconds=seconds),
    )
    return draft.model_copy(update={"receipt_id": compute_receipt_id(draft)})


@st.composite
def scenarios(
    draw: st.DrawFn,
    *,
    require_baseline: bool = False,
    metrics: st.SearchStrategy[float] = integer_metrics,
) -> Scenario:
    direction = draw(st.sampled_from(list(MetricDirection)))
    baseline_strategy = metrics if require_baseline else st.none() | metrics
    baseline = draw(baseline_strategy)
    n_attempts = draw(st.integers(min_value=0, max_value=10))
    attempts = [_attempt(draw(st.sampled_from(HONEST)), f"honest-{i}") for i in range(n_attempts)]
    receipts: list[VerificationReceipt] = []
    if attempts:
        n_receipts = draw(st.integers(min_value=0, max_value=16))
        for j in range(n_receipts):
            target = draw(st.sampled_from(attempts))
            verdict = draw(st.sampled_from([Verdict.PASS, Verdict.PASS, *Verdict]))
            metric = draw(metrics)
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
@given(
    data=st.data(),
    secure=st.booleans(),
    minimum=st.none() | st.sampled_from(list(EvidenceLevel)),
    seed=st.integers(),
)
def test_filtered_frontier_matches_prefiltered_permutations(
    data: st.DataObject, secure: bool, minimum: EvidenceLevel | None, seed: int
) -> None:
    problem = _problem(MetricDirection.MINIMIZE, 50.0)
    attempts = [_attempt(name, name) for name in HONEST]
    receipts = [
        _receipt(
            data.draw(st.sampled_from(attempts)),
            Verdict.PASS,
            data.draw(integer_metrics),
            i // 2,
            str(i),
            accepted=data.draw(st.booleans()),
            level=data.draw(st.sampled_from(list(EvidenceLevel))),
        )
        for i in range(8)
    ]
    eligible = [
        r
        for r in receipts
        if (not secure or r.security_acceptance)
        # None of these is signed, so none counts as more than LIMITED.
        and (minimum is None or min(r.evidence_level, EvidenceLevel.LIMITED) >= minimum)
    ]
    expected = compute_frontier(problem, attempts, eligible)
    assert (
        verify_frontier_determinism(
            problem,
            attempts,
            receipts,
            seed=seed,
            require_security_acceptance=secure,
            min_evidence_level=minimum,
        )
        == expected
    )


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


def _check_conservation(scenario: Scenario, *, exact: bool) -> None:
    snap = compute_frontier(scenario.problem, scenario.attempts, scenario.receipts)
    credited = sum(c.total_marginal_delta for c in snap.credits)
    history = sum(e.marginal_delta for e in snap.frontier_history)

    def close(a: float, b: float) -> bool:
        if exact:
            return a == b
        return math.isclose(a, b, rel_tol=CONSERVATION_REL_TOL, abs_tol=CONSERVATION_ABS_TOL)

    assert close(credited, history)
    assert sum(c.frontier_advances for c in snap.credits) == len(snap.frontier_history)
    initial = _initial_metric(scenario)
    if snap.best_metric is None:
        assert initial is None
        assert history == 0.0
        assert credited == 0.0
    else:
        assert initial is not None
        travelled = abs(snap.best_metric - initial)
        assert close(history, travelled)
        assert close(credited, travelled)
    assert sum(c.total_attempts for c in snap.credits) == snap.total_attempts
    assert sum(c.passed_attempts for c in snap.credits) == snap.passed_attempts
    for credit in snap.credits:
        assert credit.frontier_advances <= credit.passed_attempts <= credit.total_attempts


@SETTINGS
@given(scenario=scenarios())
def test_credit_conservation_exact_for_integer_metrics(scenario: Scenario) -> None:
    _check_conservation(scenario, exact=True)


@SETTINGS
@given(scenario=scenarios(metrics=decimal_metrics))
def test_credit_conservation_within_rounding_for_decimal_metrics(scenario: Scenario) -> None:
    _check_conservation(scenario, exact=False)


def test_credit_conservation_decimal_example_needs_tolerance() -> None:
    # MAXIMIZE -1.0 -> -0.9 -> -0.3: credited 0.7000000000000001, endpoint diff 0.7.
    alice = _attempt("alice", "step-1")
    bob = _attempt("bob", "step-2")
    scenario = Scenario(
        _problem(MetricDirection.MAXIMIZE, -1.0),
        [alice, bob],
        [
            _receipt(alice, Verdict.PASS, -0.9, 1, "a"),
            _receipt(bob, Verdict.PASS, -0.3, 2, "b"),
        ],
    )
    snap = compute_frontier(scenario.problem, scenario.attempts, scenario.receipts)
    assert snap.best_metric == -0.3
    credited = sum(c.total_marginal_delta for c in snap.credits)
    travelled = abs(-0.3 - (-1.0))
    assert travelled == 0.7
    assert credited == 0.7000000000000001
    assert credited != travelled  # exact equality is not the contract for decimals
    _check_conservation(scenario, exact=False)


def test_credit_conservation_subtotal_rounding_needs_tolerance() -> None:
    # Every metric, every stepwise delta, and the endpoint difference are exactly
    # representable here, yet exact equality still fails: alice's subtotal
    # 1.0 + h is not representable in binary64 and rounds to 1.0 (ties-to-even),
    # so credits sum to 1.0 + h, which again rounds to 1.0, while the endpoint
    # distance is 1.0 + 2*h. Only the rounding bound is guaranteed.
    h = 2.0**-53
    alice_1 = _attempt("alice", "step-1")
    alice_2 = _attempt("alice", "step-2")
    bob = _attempt("bob", "step-3")
    scenario = Scenario(
        _problem(MetricDirection.MAXIMIZE, -1.0),
        [alice_1, alice_2, bob],
        [
            _receipt(alice_1, Verdict.PASS, 0.0, 1, "a1"),
            _receipt(alice_2, Verdict.PASS, h, 2, "a2"),
            _receipt(bob, Verdict.PASS, 2 * h, 3, "b"),
        ],
    )
    snap = compute_frontier(scenario.problem, scenario.attempts, scenario.receipts)
    best = snap.best_metric
    assert best is not None
    assert best == 2 * h
    assert [e.marginal_delta for e in snap.frontier_history] == [1.0, h, h]
    by_contributor = {c.contributor_id: c for c in snap.credits}
    assert by_contributor["alice"].frontier_advances == 2
    assert by_contributor["alice"].total_marginal_delta == 1.0
    assert by_contributor["bob"].total_marginal_delta == h
    credited = sum(c.total_marginal_delta for c in snap.credits)
    travelled = abs(best - (-1.0))
    assert travelled == 1.0 + 2 * h == 1.0000000000000002
    assert credited == 1.0
    assert credited != travelled  # per-contributor subtotal rounding breaks ==
    assert math.isclose(
        credited, travelled, rel_tol=CONSERVATION_REL_TOL, abs_tol=CONSERVATION_ABS_TOL
    )
    _check_conservation(scenario, exact=False)


def test_credit_conservation_exact_for_dyadic_metrics() -> None:
    alice = _attempt("alice", "step-1")
    bob = _attempt("bob", "step-2")
    scenario = Scenario(
        _problem(MetricDirection.MAXIMIZE, -1.0),
        [alice, bob],
        [
            _receipt(alice, Verdict.PASS, -0.75, 1, "a"),
            _receipt(bob, Verdict.PASS, -0.25, 2, "b"),
        ],
    )
    _check_conservation(scenario, exact=True)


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
