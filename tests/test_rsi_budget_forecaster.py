"""Budget runway, plateau and pack-ranking forecasts."""

import json
import math
import random
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import BaseModel

from swarmlab.rsi.bakeoff import plan, report
from swarmlab.rsi.budget_forecaster import (
    DESIGN_EFFECT_CAVEAT,
    INDEPENDENCE_CAVEAT,
    MAX_ALPHA,
    MIN_ALPHA,
    RATE_TOLERANCE,
    Budget,
    CostBasis,
    Generation,
    History,
    Method,
    PackOutcome,
    Plateau,
    PlateauPolicy,
    Range,
    detect_plateau,
    exact_upper_bound,
    forecast_runway,
    rank_packs,
    wilson_upper_bound,
)
from test_bakeoff import artifact, spec

Cell = tuple[str, int, int, float | None]
METHODS: tuple[Method, ...] = ("exact", "wilson")


def gen(index: int, *cells: Cell, basis: CostBasis = "cash_usd", seconds: float = 10) -> Generation:
    return Generation(
        generation=index,
        started_at_s=index * seconds,
        finished_at_s=(index + 1) * seconds,
        cost_basis=basis,
        packs=tuple(
            PackOutcome(pack=p, attempts=n, improvements=k, cost_usd=c) for p, n, k, c in cells
        ),
    )


def spending(*costs: float | None) -> History:
    return History(generations=tuple(gen(i, ("a", 10, 1, c)) for i, c in enumerate(costs)))


def winning(wins: Sequence[int], attempts: int = 48) -> History:
    return History(generations=tuple(gen(i, ("a", attempts, k, 1)) for i, k in enumerate(wins)))


def cash(limit: float) -> Budget:
    return Budget(limit_usd=limit, cost_basis="cash_usd")


# Inputs


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, -1, -0.01, True, "1", 10**400])
def test_amounts_fail_closed(bad: Any) -> None:
    with pytest.raises(ValueError):
        PackOutcome(pack="a", attempts=1, improvements=0, cost_usd=bad)
    with pytest.raises(ValueError):
        Budget(limit_usd=bad, cost_basis="cash_usd")
    fields = gen(0, ("a", 1, 0, 1)).model_dump()
    for name in ("started_at_s", "finished_at_s"):
        with pytest.raises(ValueError):
            Generation.model_validate({**fields, name: bad})


@pytest.mark.parametrize("bad", [math.nan, -1, True, 1.0, "1", 1_000_001])
def test_counts_fail_closed(bad: Any) -> None:
    with pytest.raises(ValueError):
        PackOutcome(pack="a", attempts=bad, improvements=0, cost_usd=1)
    with pytest.raises(ValueError):
        PackOutcome(pack="a", attempts=10, improvements=bad, cost_usd=1)


def test_incoherent_records_are_refused() -> None:
    with pytest.raises(ValueError, match="exceed attempts"):
        PackOutcome(pack="a", attempts=1, improvements=2, cost_usd=1)
    with pytest.raises(ValueError, match="duplicate pack"):
        gen(0, ("a", 1, 0, 1), ("a", 1, 0, 1))
    with pytest.raises(ValueError, match="finish after"):
        gen(0, ("a", 1, 0, 1), seconds=0)


def test_history_order_basis_and_overflow() -> None:
    a, b, c = (gen(i, ("a", 1, 0, 1)) for i in range(3))
    for wrong in [(b, a), (a, a), (a, c)]:
        with pytest.raises(ValueError, match="consecutive"):
            History(generations=wrong)
    with pytest.raises(ValueError, match="overlap"):
        History(generations=(a, b.model_copy(update=dict(started_at_s=9.0))))
    with pytest.raises(ValueError, match="mix"):
        History(generations=(a, gen(1, ("a", 1, 0, 1), basis="equiv_usd")))
    with pytest.raises(ValueError, match="overflows"):
        spending(1e308, 1e308)
    with pytest.raises(ValueError, match="too many attempts"):
        winning([0] * 11, attempts=1_000_000)


def test_unchecked_copies_are_revalidated() -> None:
    history = spending(1, 1, 1)
    row = history.generations[0].packs[0].model_copy(update=dict(cost_usd=math.nan))
    first = history.generations[0].model_copy(update=dict(packs=(row,)))
    forged = history.model_copy(update=dict(generations=(first, *history.generations[1:])))
    with pytest.raises(ValueError):
        forecast_runway(forged, cash(10))
    with pytest.raises(ValueError):
        detect_plateau(forged, PlateauPolicy(min_worthwhile_rate=0.05))
    with pytest.raises(ValueError):
        rank_packs(forged)
    with pytest.raises(ValueError):
        forecast_runway(history, cash(10).model_copy(update=dict(limit_usd=math.nan)))


# Runway


def test_runway_window_range_and_eta() -> None:
    result = forecast_runway(spending(50, 1, 2, 3), cash(68), window=3)
    assert (result.status, result.reason) == ("forecast", "window_burn")
    assert [b.cost_usd for b in result.burn] == [50, 1, 2, 3]
    assert (result.known_spend_usd, result.window_generations) == (56, 3)
    assert result.burn_per_generation_usd == Range(low=1, point=2, high=3)
    assert result.generations_remaining == Range(low=4, point=6, high=12)
    assert result.seconds_to_exhaustion == Range(low=40, point=60, high=120)
    assert result.measured_from_s == 40


def test_eta_includes_idle_time_between_generations() -> None:
    fields = [g.model_dump() for g in spending(1, 1, 1).generations]
    fields[2].update(started_at_s=50.0, finished_at_s=60.0)
    history = History(generations=tuple(Generation.model_validate(f) for f in fields))
    result = forecast_runway(history, cash(6))
    assert result.seconds_to_exhaustion == Range(low=30, point=60, high=120)
    assert result.measured_from_s == 60


def test_zero_burn_is_undefined_not_infinite() -> None:
    result = forecast_runway(spending(0, 0, 0), cash(10))
    assert (result.status, result.reason) == ("undefined", "zero_burn")
    assert result.generations_remaining is result.seconds_to_exhaustion is None
    # Free generations beside paid ones leave only the high end open.
    partial = forecast_runway(spending(0, 1, 2), cash(6))
    assert partial.generations_remaining == Range(low=1.5, point=3, high=None)


@pytest.mark.parametrize("limit", [0, 5, 6])
def test_spent_budget_has_zero_runway(limit: float) -> None:
    result = forecast_runway(spending(6), cash(limit))
    assert (result.status, result.reason) == ("exhausted", "budget_spent")
    assert result.generations_remaining == Range(low=0, point=0, high=0)


def test_too_few_generations() -> None:
    for costs in [(), (1,), (1, 1)]:
        result = forecast_runway(spending(*costs), cash(10))
        assert (result.status, result.reason) == ("insufficient_data", "too_few_generations")
        assert result.generations_remaining is None
    assert forecast_runway(spending(1, 1, 1), cash(10)).status == "forecast"


def test_missing_cost_is_unknown_not_zero() -> None:
    history = spending(4, None, 4, 4)
    result = forecast_runway(history, cash(20))
    assert (result.status, result.reason) == ("insufficient_data", "missing_cost")
    assert not result.spend_complete and result.burn[1].cost_usd is None
    # Known spend is a floor, so it can still prove the budget is gone.
    assert forecast_runway(history, cash(12)).status == "exhausted"


def test_runway_refuses_mixed_basis_and_bad_window() -> None:
    with pytest.raises(ValueError, match="different bases"):
        forecast_runway(spending(1), Budget(limit_usd=1, cost_basis="equiv_usd"))
    for window, least in [(0, 0), (2, 3), (3, 0), (True, 1)]:
        with pytest.raises(ValueError):
            forecast_runway(spending(1), cash(1), window=window, min_generations=least)


def test_overflow_is_not_reported_as_zero_burn() -> None:
    for costs in [(5e-324,) * 3, (1e-300, 1e-300, 1e-300), (0, 0, 5e-324)]:
        result = forecast_runway(spending(*costs), cash(1e300))
        assert (result.status, result.reason) == ("undefined", "runway_overflow")
        assert result.generations_remaining is result.seconds_to_exhaustion is None
        assert "Infinity" not in result.model_dump_json()
    # Ten-second cycles overflow the ETA alone, so the generations survive.
    late = forecast_runway(spending(1, 1, 1), cash(1e308))
    assert (late.status, late.reason) == ("forecast", "eta_overflow")
    assert late.generations_remaining == Range(low=1e308, point=1e308, high=1e308)
    assert late.seconds_to_exhaustion is None


# Bounds


def cdf(k: int, n: int, p: float) -> float:
    """Independent of the module: exact rational arithmetic, no logarithms."""
    q = Fraction(p)
    return float(sum(math.comb(n, i) * q**i * (1 - q) ** (n - i) for i in range(k + 1)))


@pytest.mark.parametrize(
    ("k", "n", "exact", "wilson"),
    # Published two-sided 95% upper limits, so one-sided alpha is 0.025.
    [(0, 10, 0.3085, 0.2775), (1, 10, 0.4450, 0.4042), (5, 10, 0.8129, 0.7634)],
)
def test_reference_values(k: int, n: int, exact: float, wilson: float) -> None:
    assert math.isclose(exact_upper_bound(k, n, 0.025), exact, abs_tol=5e-5)
    assert math.isclose(wilson_upper_bound(k, n, 0.025), wilson, abs_tol=5e-5)


@settings(max_examples=60, deadline=None)
@given(st.integers(1, 120), st.data(), st.sampled_from([0.2, 0.05, 0.0025, 1e-6]))
def test_exact_bound_inverts_the_binomial(n: int, data: st.DataObject, alpha: float) -> None:
    k = data.draw(st.integers(0, n - 1))
    upper = exact_upper_bound(k, n, alpha)
    assert math.isclose(cdf(k, n, upper), alpha, rel_tol=1e-8)
    assert k / n < upper < exact_upper_bound(k + 1, n, alpha) <= 1


def test_exact_bound_closed_form_and_limits() -> None:
    for n in (1, 59, 1_000_000):
        closed = -math.expm1(math.log(0.05) / n)
        assert math.isclose(exact_upper_bound(0, n, 0.05), closed, rel_tol=1e-14)
        assert exact_upper_bound(n, n, 0.05) == wilson_upper_bound(n, n, 0.05) == 1
    for bound in (exact_upper_bound, wilson_upper_bound):
        counts: list[Any] = [(0, 0), (2, 1), (-1, 1), (True, 1), (0.5, 1), (0, 30.0), (0, 10**8)]
        for k, n in counts:
            with pytest.raises(ValueError):
                bound(k, n, 0.05)
        effects: list[Any] = [0.99, 30.1, math.nan, math.inf, True, "2"]
        for effect in effects:
            with pytest.raises(ValueError):
                bound(1, 30, 0.05, effect)


def test_fractional_counts_match_direct_integration() -> None:
    def area(k: float, n: float, low: float) -> float:
        """Simpson's rule on the unnormalized beta density above ``low``."""
        steps = 20_000
        h = (1 - low) / steps
        return math.fsum(
            (1 if i in (0, steps) else 4 if i % 2 else 2)
            * (low + i * h) ** k
            * max(0.0, 1 - low - i * h) ** (n - k - 1)
            * h
            / 3
            for i in range(steps + 1)
        )

    for k, n, effect in [(0, 100, 3.3), (2, 100, 3.3), (12, 240, 3.35), (42, 960, 3.35)]:
        for alpha in (0.0025, 0.05, 0.5):
            upper = exact_upper_bound(k, n, alpha, effect)
            part, whole = (area(k / effect, n / effect, low) for low in (upper, 0))
            assert math.isclose(part / whole, alpha, rel_tol=1e-4)


ALPHAS = [MIN_ALPHA, 1e-9, 0.0025, 0.05, 0.499, MAX_ALPHA]
UNSUPPORTED: list[Any] = [
    0.0,
    5e-324,
    math.nextafter(MIN_ALPHA, 0),
    math.nextafter(MAX_ALPHA, 1),
    0.9,
    1.0,
    math.nan,
    -0.1,
    True,
]


@pytest.mark.parametrize("alpha", ALPHAS)
def test_supported_alphas_give_valid_bounds(alpha: float) -> None:
    for n in (1, 10, 30, 34, 240):
        for k in {0, 1, n // 2, n - 1} - {n}:
            upper = exact_upper_bound(k, n, alpha)
            # Near one, the spacing of floats limits how closely alpha is met.
            slack = 1e-8 + 1e-15 / (1 - upper)
            assert math.isclose(cdf(k, n, upper), alpha, rel_tol=slack)
            for bound in (exact_upper_bound, wilson_upper_bound):
                assert k / n <= bound(k, n, alpha) <= 1


@pytest.mark.parametrize("alpha", UNSUPPORTED)
def test_unsupported_alphas_are_refused_everywhere(alpha: Any) -> None:
    for bound in (exact_upper_bound, wilson_upper_bound):
        with pytest.raises(ValueError):
            bound(1, 30, alpha)
    with pytest.raises(ValueError):
        PlateauPolicy(min_worthwhile_rate=0.05, alpha=alpha, planned_looks=1)
    if not 0.5 < alpha < 1:  # Ranking halves its alpha, so those are supported there.
        for history in (spending(), spending(1)):
            with pytest.raises(ValueError, match="alpha must be"):
                rank_packs(history, alpha=alpha)


def test_divided_alphas_are_checked_too() -> None:
    PlateauPolicy(min_worthwhile_rate=0.05, alpha=2e-11, planned_looks=20)
    with pytest.raises(ValueError, match="one-sided alpha"):
        PlateauPolicy(min_worthwhile_rate=0.05, alpha=1.9e-11, planned_looks=20)
    for history in (spending(), spending(1)):
        with pytest.raises(ValueError, match="one-sided alpha"):
            rank_packs(history, alpha=1.9e-12)
        assert rank_packs(history, alpha=0.999).alpha == 0.999
    # The smallest supported alpha keeps a finite upper limit: here p is alpha / 20.
    high = rank_packs(spending(9), alpha=2e-12).ranked[0].high_usd
    assert high is not None and math.isclose(high, 0.9 / 1e-13, rel_tol=1e-6)


# Plateau


def test_zero_successes_in_few_attempts_never_stop() -> None:
    policy = PlateauPolicy(min_worthwhile_rate=0.9)
    few = detect_plateau(winning([0] * 5, attempts=5), policy)
    assert few.window_attempts == 25
    assert (few.recommendation, few.reason) == ("insufficient_data", "too_few_attempts")
    short = detect_plateau(winning([0] * 4), policy)
    assert (short.recommendation, short.reason) == ("insufficient_data", "too_few_generations")
    assert detect_plateau(winning([]), policy).observed_rate is None
    # Enough to be judged, but not enough to exclude a 5% rate.
    judged = detect_plateau(winning([0] * 5, attempts=6), PlateauPolicy(min_worthwhile_rate=0.05))
    assert (judged.recommendation, judged.reason) == ("continue", "rate_not_shown_below_minimum")


def one_look(
    wins: int, attempts: int, minimum: float, alpha: float, method: Method, effect: float = 1
) -> Plateau:
    policy = PlateauPolicy(
        min_worthwhile_rate=minimum,
        method=method,
        alpha=alpha,
        window=1,
        planned_looks=1,
        design_effect=effect,
    )
    return detect_plateau(winning([wins], attempts), policy)


@pytest.mark.parametrize(
    ("wins", "attempts", "alpha", "method", "known"),
    [
        # No wins: P(X = 0) = 0.75**31 at a rate of exactly 0.25.
        (0, 31, 0.75**31, "exact", 0.25),
        # An odd count at a rate of one half is symmetric, so P(X <= 15) = 0.5.
        (15, 31, 0.5, "exact", 0.5),
        # At alpha 0.5 the Wilson bound is the observed rate.
        (15, 60, 0.5, "wilson", 0.25),
    ],
)
def test_ties_with_the_minimum_continue(
    wins: int, attempts: int, alpha: float, method: Method, known: float
) -> None:
    """Equalities known without this module, checked on both sides of the tolerance."""
    for gap, verdict in [
        (-2, "continue"),
        (0, "continue"),
        (0.9, "continue"),
        (1.1, "stop"),
    ]:
        result = one_look(wins, attempts, known + gap * RATE_TOLERANCE, alpha, method)
        assert result.recommendation == verdict
        assert result.upper_bound is not None
        assert math.isclose(result.upper_bound, known, abs_tol=RATE_TOLERANCE / 10)


@pytest.mark.parametrize("effect", [1, 1.1, 1.2, 1.3, 1.4, 1.5, 1.7, 2])
def test_wilson_bound_is_the_observed_rate_at_one_half(effect: float) -> None:
    result = one_look(3, 60, 0.05, 0.5, "wilson", effect)
    assert (result.recommendation, result.upper_bound) == ("continue", 0.05)


@settings(max_examples=300, deadline=None)
@given(st.integers(1, 1000), st.data(), st.sampled_from([0.5, 0.499, 0.05, 1e-12]), st.floats(0, 1))
def test_bounds_never_fall_below_the_observed_rate(
    attempts: int, data: st.DataObject, alpha: float, position: float
) -> None:
    wins = data.draw(st.integers(0, attempts))
    effect = 1 + position * (attempts - 1)
    for bound in (exact_upper_bound, wilson_upper_bound):
        assert wins / attempts <= bound(wins, attempts, alpha, effect) <= 1


def test_only_the_window_counts() -> None:
    policy = PlateauPolicy(min_worthwhile_rate=0.05, design_effect=1)
    result = detect_plateau(winning([48, 0, 0, 0, 0, 0]), policy)
    assert (result.recommendation, result.reason) == ("stop", "rate_below_minimum")
    assert (result.look, result.per_look_alpha) == (2, 0.05 / 20)
    assert result.upper_bound == exact_upper_bound(0, 240, 0.05 / 20)


@pytest.mark.parametrize("method", METHODS)
def test_unknown_dependence_never_stops(method: Method) -> None:
    history = winning([0] * 5)
    policy = PlateauPolicy(min_worthwhile_rate=0.05, method=method)
    result = detect_plateau(history, policy)
    assert (result.recommendation, result.reason) == ("review", "dependence_unknown")
    assert result.bound_basis == "dependence_unknown"
    assert result.effective_attempts is result.effective_improvements is None
    assert result.caveat == INDEPENDENCE_CAVEAT
    # Asserting independence changes the label, not the bound.
    policy = PlateauPolicy(min_worthwhile_rate=0.05, method=method, design_effect=1)
    asserted = detect_plateau(history, policy)
    assert (asserted.recommendation, asserted.bound_basis) == ("stop", "assumed_independent")
    assert asserted.upper_bound == result.upper_bound
    assert (asserted.effective_attempts, asserted.effective_improvements) == (240, 0)


def test_design_effect_shrinks_both_counts() -> None:
    history = winning([1, 1, 1, 0, 0])
    policy = PlateauPolicy(min_worthwhile_rate=0.2, design_effect=4)
    result = detect_plateau(history, policy)
    assert (result.recommendation, result.bound_basis) == ("stop", "approximate_design_effect")
    assert (result.window_attempts, result.window_improvements) == (240, 3)
    assert (result.effective_attempts, result.effective_improvements) == (60, 0.75)
    assert result.upper_bound == exact_upper_bound(3, 240, 0.0025, 4)
    assert result.caveat == DESIGN_EFFECT_CAVEAT
    # The minimum applies to effective attempts: 240 / 8 = 30 is just enough.
    for effect, reason in [(8, "rate_below_minimum"), (8.01, "too_few_attempts")]:
        policy = PlateauPolicy(min_worthwhile_rate=0.5, design_effect=effect)
        assert detect_plateau(history, policy).reason == reason


@pytest.mark.parametrize("bad", [0.99, 0, -1, math.nan, math.inf, True, "2"])
def test_design_effect_fails_closed(bad: Any) -> None:
    with pytest.raises(ValueError):
        PlateauPolicy(min_worthwhile_rate=0.05, design_effect=bad)


def test_methods_can_disagree() -> None:
    history = winning([1, 1, 1, 0, 0])

    def verdict(method: Method) -> str:
        policy = PlateauPolicy(min_worthwhile_rate=0.05, method=method, design_effect=1)
        return detect_plateau(history, policy).recommendation

    assert (verdict("exact"), verdict("wilson")) == ("stop", "continue")


def test_looks_beyond_the_plan_give_no_verdict() -> None:
    policy = PlateauPolicy(min_worthwhile_rate=0.05, planned_looks=2, design_effect=1)
    assert detect_plateau(winning([0] * 6), policy).recommendation == "stop"
    late = detect_plateau(winning([0] * 7), policy)
    assert (late.recommendation, late.reason) == ("insufficient_data", "looks_exceed_plan")
    assert late.upper_bound is None


@pytest.mark.parametrize("bad", [0.0, 1.0, math.nan, -0.1, True])
def test_policy_fails_closed(bad: Any) -> None:
    for name in ("min_worthwhile_rate", "alpha"):
        with pytest.raises(ValueError):
            PlateauPolicy.model_validate({"min_worthwhile_rate": 0.05, name: bad})


def cutoff(method: Method, *, looks: int = 20, window: int = 5, effect: float = 1) -> int:
    """Most wins in a window of 48-attempt generations that still stop; -1 if none do."""
    policy = PlateauPolicy(
        min_worthwhile_rate=0.05,
        method=method,
        window=window,
        planned_looks=looks,
        design_effect=effect,
    )
    stops = [
        detect_plateau(winning([k] + [0] * (window - 1)), policy).recommendation == "stop"
        for k in range(30)
    ]
    assert stops == sorted(stops, reverse=True)
    return sum(stops) - 1


def fewest_wins(rate: float, correlation: float, window: int, runs: int) -> list[int]:
    """Each run's lowest window total over 20 looks.

    Correlated generations draw their rate from a beta distribution. The verdict
    depends only on a window's wins, so comparing this with ``cutoff`` says
    whether any look stopped the run.
    """
    rng = random.Random(20261224)
    fewest: list[int] = []
    for _ in range(runs):
        wins: list[int] = []
        for _ in range(window + 19):
            p = rate
            if correlation:
                size = 1 / correlation - 1
                p = rng.betavariate(rate * size, (1 - rate) * size)
            wins.append(rng.binomialvariate(48, p))
        fewest.append(min(sum(wins[i : i + window]) for i in range(20)))
    return fewest


def share(fewest: list[int], most: int) -> float:
    return sum(w <= most for w in fewest) / len(fewest)


# Several standard errors wide, so another generator of random numbers passes too.
MONTE_CARLO = 0.025


@pytest.mark.parametrize(
    ("correlation", "exact", "wilson", "uncorrected"),
    [(0.0, 0.030, 0.007, 0.373), (0.05, 0.431, 0.258, 0.854)],
)
def test_measured_false_stops_assuming_independence(
    correlation: float, exact: float, wilson: float, uncorrected: float
) -> None:
    """Chance that any of 20 looks stops a run whose true rate is exactly the minimum."""
    cutoffs = cutoff("exact"), cutoff("wilson"), cutoff("exact", looks=1)
    assert cutoffs == (3, 2, 6)
    fewest = fewest_wins(0.05, correlation, 5, 20_000)
    for most, expected in zip(cutoffs, (exact, wilson, uncorrected), strict=True):
        assert math.isclose(share(fewest, most), expected, abs_tol=MONTE_CARLO)
    if not correlation:
        assert share(fewest, 3) <= 0.05 < share(fewest, 6)


# 1 + (48 - 1) * 0.05, matching the simulated correlation. An illustration only.
EFFECT = 3.35


def test_large_design_effect_and_short_window_have_no_power() -> None:
    for method in METHODS:
        assert cutoff(method, effect=EFFECT) == -1


@pytest.mark.parametrize(
    ("rate", "exact", "wilson"), [(0.05, 0.004, 0.001), (0.01, 0.99, 0.977), (0.02, 0.738, 0.613)]
)
def test_measured_stops_with_a_design_effect(rate: float, exact: float, wilson: float) -> None:
    """False stops at the minimum rate, then power below it, with a 20-generation window."""
    cutoffs = [cutoff(m, window=20, effect=EFFECT) for m in METHODS]
    assert cutoffs == [15, 13]
    fewest = fewest_wins(rate, 0.05, 20, 10_000)
    for most, expected in zip(cutoffs, (exact, wilson), strict=True):
        assert math.isclose(share(fewest, most), expected, abs_tol=MONTE_CARLO)
        if rate == 0.05:
            assert share(fewest, most) <= 0.05


# Ranking


def test_ranking_groups_ties_and_intervals() -> None:
    history = History(
        generations=(
            gen(0, ("tie-b", 10, 2, 4), ("dear", 10, 1, 9), ("dud", 10, 0, 3), ("gap", 10, 5, 1)),
            gen(
                1, ("tie-a", 5, 1, 2), ("dud-big", 10, 0, 8), ("idle", 0, 0, 0), ("gap", 1, 1, None)
            ),
        )
    )
    result = rank_packs(history)
    assert (result.status, result.cost_basis) == ("ranked", "cash_usd")
    assert [c.pack for c in result.ranked] == ["tie-a", "tie-b", "dear"]
    assert [c.usd_per_improvement for c in result.ranked] == [2, 2, 9]
    assert [c.pack for c in result.no_improvements] == ["dud-big", "dud", "idle"]
    assert all(c.usd_per_improvement is c.high_usd is None for c in result.no_improvements)
    assert [(c.pack, c.reason) for c in result.incomplete] == [("gap", "missing_cost")]
    # 1/10 at $0.90 each, against the published 95% interval (0.0025, 0.4450).
    dear = result.ranked[2]
    assert dear.low_usd is not None and dear.high_usd is not None
    assert math.isclose(dear.low_usd, 0.9 / 0.4450, rel_tol=1e-3)
    assert math.isclose(dear.high_usd, 0.9 / 0.002529, rel_tol=1e-3)
    dud = result.no_improvements[1]
    assert dud.low_usd is not None
    assert math.isclose(dud.low_usd, 0.3 / 0.3085, rel_tol=1e-3)


def test_smallest_cost_keeps_its_interval() -> None:
    """Dividing by attempts first would underflow and put the point above both limits."""
    pack = rank_packs(spending(5e-324)).ranked[0]
    assert pack.low_usd is not None and pack.high_usd is not None
    assert pack.usd_per_improvement == 5e-324
    assert pack.low_usd <= 5e-324 < pack.high_usd


def test_ranking_without_evidence() -> None:
    empty = rank_packs(History(generations=()))
    assert (empty.status, empty.reason) == ("insufficient_data", "no_generations")
    barren = rank_packs(History(generations=(gen(0, ("a", 5, 0, 1)),)))
    assert (barren.status, barren.reason) == ("insufficient_data", "no_rankable_pack")


@settings(max_examples=150, deadline=None)
@given(
    st.integers(1, 200),
    st.data(),
    st.one_of(st.floats(0, 1e6), st.sampled_from([5e-324, 1e-320, 1e308])),
    st.sampled_from([2e-12, 0.05, 0.999]),
)
def test_pack_interval_contains_its_point(
    attempts: int, data: st.DataObject, cost: float, alpha: float
) -> None:
    wins = data.draw(st.integers(1, attempts))
    history = History(generations=(gen(0, ("a", attempts, wins, cost)),))
    pack = rank_packs(history, alpha=alpha).ranked[0]
    assert pack.low_usd is not None and pack.usd_per_improvement is not None
    high = math.inf if pack.high_usd is None else pack.high_usd
    assert pack.low_usd <= pack.usd_per_improvement <= high


# Properties

money = st.floats(0, 1e6, allow_nan=False)


@settings(max_examples=150, deadline=None)
@given(st.lists(money, min_size=3, max_size=8), st.data(), money, st.floats(0, 1e7))
def test_more_spend_never_lengthens_runway(
    costs: list[float], data: st.DataObject, extra: float, limit: float
) -> None:
    index = data.draw(st.integers(0, len(costs) - 1))
    before = forecast_runway(spending(*costs), cash(limit))
    costs[index] += extra
    after = forecast_runway(spending(*costs), cash(limit))

    def ends(value: Range | None) -> list[float]:
        if value is None:
            return [math.inf] * 3
        return [value.low, value.point, math.inf if value.high is None else value.high]

    for name in ("generations_remaining", "seconds_to_exhaustion"):
        old, new = ends(getattr(before, name)), ends(getattr(after, name))
        assert all(b <= a for a, b in zip(old, new, strict=True))
        assert new == sorted(new)


@settings(max_examples=150, deadline=None)
@given(
    st.lists(st.integers(0, 47), min_size=5, max_size=8),
    st.data(),
    st.sampled_from(["exact", "wilson"]),
    st.floats(0.01, 0.99),
)
def test_more_improvements_never_cause_a_stop(
    wins: list[int], data: st.DataObject, method: Method, minimum: float
) -> None:
    policy = PlateauPolicy(min_worthwhile_rate=minimum, method=method, design_effect=1)
    before = detect_plateau(winning(wins), policy)
    index = data.draw(st.integers(0, len(wins) - 1))
    wins[index] = data.draw(st.integers(wins[index] + 1, 48))
    after = detect_plateau(winning(wins), policy)
    assert before.recommendation == "stop" or after.recommendation != "stop"


@settings(max_examples=300, deadline=None)
@given(
    st.integers(0, 30),
    st.sampled_from(METHODS),
    st.sampled_from([(0.05, 20), (0.05, 1), (0.5, 1)]),
    st.none() | st.floats(0.01, 0.99),
    st.floats(1, 9),
    st.floats(1, 9),
)
def test_larger_design_effect_never_causes_a_stop(
    wins: int,
    method: Method,
    look: tuple[float, int],
    minimum: float | None,
    one: float,
    two: float,
) -> None:
    history = winning([wins, 0, 0, 0, 0])
    # Without a drawn minimum, use the observed rate, where ties are likeliest.
    rate = minimum or max(wins, 1) / 240

    def verdict(effect: float) -> Plateau:
        policy = PlateauPolicy(
            min_worthwhile_rate=rate,
            method=method,
            alpha=look[0],
            planned_looks=look[1],
            design_effect=effect,
        )
        return detect_plateau(history, policy)

    small, large = verdict(min(one, two)), verdict(max(one, two))
    assert small.recommendation == "stop" or large.recommendation != "stop"
    if small.upper_bound is not None and large.upper_bound is not None:
        assert large.upper_bound >= small.upper_bound - 1e-12


def test_rounded_effective_counts_would_break_that_property() -> None:
    """Why counts stay fractional: floor(240 / D) and ceil(5 * n / 240) at D = 4.88 and 4.90."""
    assert exact_upper_bound(1, 48, 0.0025) < 0.16 < 0.19 < exact_upper_bound(2, 49, 0.0025)
    assert exact_upper_bound(5, 240, 0.0025, 4.9) > exact_upper_bound(5, 240, 0.0025, 4.88)


@settings(max_examples=60, deadline=None)
@given(
    st.lists(st.tuples(st.integers(0, 40), st.integers(0, 40), money), min_size=2, max_size=6),
    st.randoms(use_true_random=False),
)
def test_pack_order_within_a_generation_is_irrelevant(
    rows: list[tuple[int, int, float]], rng: random.Random
) -> None:
    cells: list[Cell] = [(f"p{i}", max(n, k), min(n, k), c) for i, (n, k, c) in enumerate(rows)]
    shuffled = rng.sample(cells, len(cells))

    def outputs(order: list[Cell]) -> list[str]:
        history = History(generations=tuple(gen(i, *order) for i in range(5)))
        results: list[BaseModel] = [
            forecast_runway(history, cash(1e6)),
            detect_plateau(history, PlateauPolicy(min_worthwhile_rate=0.05)),
            rank_packs(history),
        ]
        return [r.model_dump_json() for r in results]

    assert outputs(cells) == outputs(shuffled)
    for text in outputs(cells):
        json.dumps(json.loads(text), allow_nan=False)


def test_history_round_trips_through_json() -> None:
    history = spending(1, None, 2)
    assert History.model_validate_json(history.model_dump_json()) == history


# Real records


@pytest.mark.parametrize(
    ("basis", "field", "each"), [("cash_usd", "cash_usd", 0.5), ("equiv_usd", "equiv_usd", 2)]
)
def test_bakeoff_pool_rows_fit_the_input(
    tmp_path: Path, basis: CostBasis, field: str, each: float
) -> None:
    """``bakeoff.report`` is the nearest existing writer; its seeds stand in for generations."""
    s = spec()
    packs = {p.name: p for p in s.packs}
    for job in plan(s, tmp_path):
        assert artifact(job, packs[job.pack], 90 if job.pack == "one" else 100)
    pools = [r for r in report(s, tmp_path)["pools"] if r["arm"] == "new"]
    assert len(pools) == 16 and all(r["valid"] for r in pools)
    history = History(
        generations=tuple(
            gen(
                seed,
                *(
                    (r["pack"], r["episodes"], r["verified_gains"], r[field])
                    for r in pools
                    if r["seed"] == seed
                ),
                basis=basis,
            )
            for seed in s.paired_seeds
        )
    )
    runway = forecast_runway(history, Budget(limit_usd=20 * each, cost_basis=basis))
    assert runway.known_spend_usd == 16 * each
    assert runway.generations_remaining == Range(low=2, point=2, high=2)
    ranking = rank_packs(history)
    assert [(c.pack, c.usd_per_improvement) for c in ranking.ranked] == [("one", each)]
    assert [c.pack for c in ranking.no_improvements] == ["two"]
