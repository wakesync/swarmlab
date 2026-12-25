"""Budget runway, plateau and cost-efficiency forecasts for generation loops.

Library only: it recommends and never stops a run, reads no clock and no file.
No writer emits these records yet. ``Generation`` is this module's own input
shape, to be filled by whoever runs a loop. For a ``bakeoff.report`` pool row the
mapping is ``episodes`` to ``attempts``, ``verified_gains`` to ``improvements``,
and either ``cash_usd`` or ``equiv_usd`` to ``cost_usd`` with that ``cost_basis``.

A history must hold every generation charged to the budget, consecutively
numbered. Gaps, duplicates, overlaps and mixed cost bases are refused. A cost of
``None`` means unknown, never zero.

Runway
    Forecasts two quantities: generations remaining, and seconds from the end of
    the last generation to budget exhaustion. Both assume future generations cost
    and take what the last ``window`` did, run one after another. The point value
    uses the window mean; low and high use its extremes. That is an observed
    range, not a confidence interval.

Plateau
    Null hypothesis: the improvement rate over the last ``window`` generations is
    at least ``min_worthwhile_rate``. A plateau is signalled only when a one-sided
    upper confidence bound on the rate is below that minimum by more than
    ``RATE_TOLERANCE``. Bounds are numerical, not rounded in a guaranteed
    direction, so a closer call counts as a tie and gives ``continue``. The
    tolerance is an absolute 1e-10; the largest error seen in testing was 4e-12.

    ``exact`` inverts the binomial distribution (Clopper-Pearson), so for
    independent attempts one look errs with probability at most its alpha.
    ``wilson`` inverts a normal approximation: cheaper, but its error can land on
    either side of alpha, and is worst for the rare successes seen here.

    Looking after every generation inflates false stops, so each look spends
    ``alpha / planned_looks`` (Bonferroni). Looks beyond the plan give no verdict.

    Attempts in a generation share a policy and a frontier, so they are NOT
    independent, and bounds on raw counts are too narrow. How dependent they are
    has not been measured, so by default a signal only recommends ``review``.
    ``stop`` needs a ``design_effect`` D, chosen before looking: the factor by
    which dependence inflates the variance of the win count. D = 1 asserts
    independence. D > 1 keeps the observed rate but divides both counts by D,
    which makes either bound approximate: it matches the variance, not the tails.
    The divided counts are not rounded, because rounding could let a larger D
    produce a stop.

    A large D with a short window can leave no power at all, and the answer is
    then never ``stop``. Simulated 20-look runs, minimum rate 5%, alpha 5%, 48
    attempts per generation (``tests/test_rsi_budget_forecaster.py``):

    - Independent attempts, D = 1, window 5: 3% false stops at a true 5% rate.
    - Intraclass correlation 0.05, D = 1, window 5: 43% false stops.
    - The same correlation with its matching D = 3.35, window 5: no stop is
      possible, even with zero wins. Window 20: 0.4% false stops, and power of
      99% at a true 1% rate and 74% at 2%.

    That correlation is an illustration, not an estimate for any real run.

Alpha
    Every one-sided alpha actually used must lie in [1e-12, 0.5]: the policy's
    ``alpha / planned_looks`` and half of the ``rank_packs`` alpha included.
    Anything else is refused before computing.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from itertools import pairwise
from statistics import NormalDist
from typing import Annotated, Final, Literal, Self

from pydantic import Field, model_validator

from swarmlab.rsi.bakeoff import Config, Name

__all__ = [
    "DESIGN_EFFECT_CAVEAT",
    "INDEPENDENCE_CAVEAT",
    "MAX_ALPHA",
    "MIN_ALPHA",
    "RATE_TOLERANCE",
    "Budget",
    "Burn",
    "Generation",
    "History",
    "PackCost",
    "PackOutcome",
    "PackRanking",
    "Plateau",
    "PlateauPolicy",
    "Range",
    "Runway",
    "detect_plateau",
    "exact_upper_bound",
    "forecast_runway",
    "rank_packs",
    "wilson_upper_bound",
]

INDEPENDENCE_CAVEAT: Final = (
    "Bounds treat attempts as independent. Attempts within a generation are not, "
    "so the true uncertainty is wider and false stops are more frequent than alpha."
)

DESIGN_EFFECT_CAVEAT: Final = (
    "Approximate, not exact: counts were divided by the caller's design effect, "
    "which matches the variance of dependent attempts but not their tails."
)

# Supported one-sided alphas. Above a half, an upper bound can fall below the rate.
MIN_ALPHA: Final = 1e-12
MAX_ALPHA: Final = 0.5
# A bound this close to the minimum rate cannot be told apart from it.
RATE_TOLERANCE: Final = 1e-10
# Keeps the exact bound accurate and fast; its cost grows with the root of this.
_MAX_ATTEMPTS: Final = 10_000_000

type CostBasis = Literal["cash_usd", "equiv_usd"]
type Method = Literal["exact", "wilson"]
type Amount = Annotated[float, Field(ge=0)]
type Count = Annotated[int, Field(ge=0, le=1_000_000)]
type Probability = Annotated[float, Field(gt=0, lt=1)]


class _Model(Config, strict=True, revalidate_instances="always"):
    """Strict types refuse booleans as numbers; revalidation catches unchecked copies."""


class PackOutcome(_Model):
    """One pack's totals within one generation."""

    pack: Name
    attempts: Count
    improvements: Count
    cost_usd: Amount | None

    @model_validator(mode="after")
    def _bounded(self) -> Self:
        if self.improvements > self.attempts:
            raise ValueError("improvements exceed attempts")
        return self


class Generation(_Model):
    """One completed generation. Times are caller-supplied seconds on one clock."""

    generation: int = Field(ge=0)
    started_at_s: Amount
    finished_at_s: Amount
    cost_basis: CostBasis
    packs: tuple[PackOutcome, ...] = Field(min_length=1, max_length=256)

    @model_validator(mode="after")
    def _coherent(self) -> Self:
        if self.finished_at_s <= self.started_at_s:
            raise ValueError("generation must finish after it starts")
        if len({p.pack for p in self.packs}) != len(self.packs):
            raise ValueError("duplicate pack in generation")
        return self


class History(_Model):
    """Every generation charged to the budget, oldest first."""

    generations: tuple[Generation, ...] = Field(max_length=10_000)

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        for a, b in pairwise(self.generations):
            if b.generation != a.generation + 1:
                raise ValueError("generations must be consecutive, without gaps or duplicates")
            if b.started_at_s < a.finished_at_s:
                raise ValueError("generations overlap or run backwards in time")
            if b.cost_basis != a.cost_basis:
                raise ValueError("cannot mix cash and list-price equivalent costs")
        if sum(p.attempts for g in self.generations for p in g.packs) > _MAX_ATTEMPTS:
            raise ValueError("too many attempts in history")
        _total(p.cost_usd for g in self.generations for p in g.packs)
        return self


class Budget(_Model):
    """Total allowance for the whole history, in the same basis as its costs."""

    limit_usd: Amount
    cost_basis: CostBasis


class PlateauPolicy(_Model):
    """``min_attempts`` holds even when a high minimum rate would need fewer.

    It applies to effective attempts. Without a ``design_effect`` the result is
    never ``stop``; see the module docstring before choosing one.
    """

    min_worthwhile_rate: Probability
    method: Method = "exact"
    alpha: float = Field(default=0.05, gt=0, le=MAX_ALPHA)
    window: int = Field(default=5, ge=1)
    min_attempts: int = Field(default=30, ge=1)
    planned_looks: int = Field(default=20, ge=1, le=10_000)
    design_effect: float | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _supported(self) -> Self:
        _check_alpha(self.alpha / self.planned_looks)
        return self


class Range(_Model):
    """``high`` is ``None`` when the window gives no finite upper value."""

    low: Amount
    point: Amount
    high: Amount | None


class Burn(_Model):
    """One generation's spend; ``None`` if any of its costs is unknown."""

    generation: int
    cost_usd: Amount | None


class Runway(_Model):
    """Overflow reasons mean the true value is too large to represent.

    ``eta_overflow`` still forecasts generations, but not seconds.
    """

    status: Literal["forecast", "exhausted", "undefined", "insufficient_data"]
    reason: Literal[
        "window_burn",
        "eta_overflow",
        "budget_spent",
        "zero_burn",
        "runway_overflow",
        "missing_cost",
        "too_few_generations",
    ]
    cost_basis: CostBasis
    limit_usd: Amount
    known_spend_usd: Amount
    spend_complete: bool
    burn: tuple[Burn, ...]
    window_generations: int
    burn_per_generation_usd: Range | None = None
    generations_remaining: Range | None = None
    seconds_to_exhaustion: Range | None = None
    measured_from_s: Amount | None = None


class Plateau(_Model):
    """``bound_basis`` says what the bound assumes; effective counts are raw / D."""

    recommendation: Literal["stop", "review", "continue", "insufficient_data"]
    reason: Literal[
        "rate_below_minimum",
        "dependence_unknown",
        "rate_not_shown_below_minimum",
        "too_few_generations",
        "too_few_attempts",
        "looks_exceed_plan",
    ]
    policy: PlateauPolicy
    look: int
    per_look_alpha: Probability
    window_attempts: int
    window_improvements: int
    bound_basis: Literal["dependence_unknown", "assumed_independent", "approximate_design_effect"]
    effective_attempts: float | None
    effective_improvements: float | None
    observed_rate: float | None = None
    upper_bound: float | None = None
    caveat: str


class PackCost(_Model):
    """``low_usd`` and ``high_usd`` are the exact interval on cost per improvement.

    Only the improvement count is treated as uncertain; spend is taken as given.
    """

    pack: Name
    reason: Literal["ranked", "no_improvements", "missing_cost"]
    attempts: int
    improvements: int
    known_spend_usd: Amount
    usd_per_improvement: Amount | None = None
    low_usd: Amount | None = None
    high_usd: Amount | None = None


class PackRanking(_Model):
    """Three disjoint groups; only ``ranked`` is ordered by efficiency.

    ``ranked`` is cheapest first, ``no_improvements`` largest spend first, with
    ties broken by pack name. ``incomplete`` is in name order. Intervals are per
    pack, so overlapping ones do not support a claim that one pack is cheaper.
    """

    status: Literal["ranked", "insufficient_data"]
    reason: Literal["ranked", "no_generations", "no_rankable_pack"]
    cost_basis: CostBasis | None
    alpha: Probability
    ranked: tuple[PackCost, ...]
    no_improvements: tuple[PackCost, ...]
    incomplete: tuple[PackCost, ...]
    caveat: str = INDEPENDENCE_CAVEAT


def _total(costs: Iterable[float | None]) -> float:
    """Sum the known costs. ``fsum`` rounds once, so order cannot matter."""
    try:
        return math.fsum(c for c in costs if c is not None)
    except OverflowError as exc:
        raise ValueError("cost total overflows") from exc


def _finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _divide(amount: float, by: float) -> float | None:
    return _finite(amount / by) if by else None


def _spread(values: Sequence[float]) -> tuple[float, float, float]:
    """Return min, mean and max, keeping a rounded mean inside the range."""
    low, high = min(values), max(values)
    return low, min(max(_total(values) / len(values), low), high), high


def forecast_runway(
    history: History, budget: Budget, *, window: int = 5, min_generations: int = 3
) -> Runway:
    """Forecast generations and seconds left. See the module docstring for assumptions."""
    if type(window) is not int or type(min_generations) is not int:
        raise ValueError("window and min_generations must be integers")
    if not 1 <= min_generations <= window:
        raise ValueError("need 1 <= min_generations <= window")
    history = History.model_validate(history)
    budget = Budget.model_validate(budget)
    gens = history.generations
    if gens and gens[0].cost_basis != budget.cost_basis:
        raise ValueError("budget and costs use different bases")

    burn = tuple(
        Burn(
            generation=g.generation,
            cost_usd=None
            if any(p.cost_usd is None for p in g.packs)
            else _total(p.cost_usd for p in g.packs),
        )
        for g in gens
    )
    spent = _total(p.cost_usd for g in gens for p in g.packs)
    complete = all(b.cost_usd is not None for b in burn)
    recent = [b.cost_usd for b in burn[-window:] if b.cost_usd is not None]
    result = Runway(
        status="insufficient_data",
        reason="too_few_generations",
        cost_basis=budget.cost_basis,
        limit_usd=budget.limit_usd,
        known_spend_usd=spent,
        spend_complete=complete,
        burn=burn,
        window_generations=min(len(gens), window),
        measured_from_s=gens[-1].finished_at_s if gens else None,
    )
    # Known spend is a floor, so it can prove exhaustion even with costs missing.
    if spent >= budget.limit_usd:
        zero = Range(low=0, point=0, high=0)
        return result.model_copy(
            update=dict(
                status="exhausted",
                reason="budget_spent",
                generations_remaining=zero,
                seconds_to_exhaustion=zero,
            )
        )
    if not complete:
        return result.model_copy(update=dict(reason="missing_cost"))
    if len(gens) < min_generations:
        return result

    cheap, mean, dear = _spread(recent)
    result = result.model_copy(
        update=dict(burn_per_generation_usd=Range(low=cheap, point=mean, high=dear))
    )
    left = budget.limit_usd - spent
    low, point, high = _divide(left, dear), _divide(left, mean), _divide(left, cheap)
    if low is None or point is None:
        reason = "runway_overflow" if dear else "zero_burn"
        return result.model_copy(update=dict(status="undefined", reason=reason))

    # A cycle runs from the previous finish, so it includes any idle gap.
    ends = [gens[0].started_at_s, *(g.finished_at_s for g in gens)]
    fast, pace, slow = _spread([b - a for a, b in pairwise(ends)][-window:])
    soonest, expected = _finite(low * fast), _finite(point * pace)
    result = result.model_copy(
        update=dict(
            status="forecast",
            reason="eta_overflow",
            generations_remaining=Range(low=low, point=point, high=high),
        )
    )
    if soonest is None or expected is None:
        return result
    latest = None if high is None else _finite(high * slow)
    eta = Range(low=soonest, point=expected, high=latest)
    return result.model_copy(update=dict(reason="window_burn", seconds_to_exhaustion=eta))


def _check_alpha(alpha: float) -> None:
    if type(alpha) is not float or not MIN_ALPHA <= alpha <= MAX_ALPHA:
        raise ValueError(f"one-sided alpha must be a float in [{MIN_ALPHA}, {MAX_ALPHA}]")


def _effective_attempts(
    successes: int, attempts: int, alpha: float, design_effect: float = 1
) -> float:
    """Validate a bound's inputs and return attempts / design_effect."""
    if type(successes) is not int or type(attempts) is not int:
        raise ValueError("counts must be integers")
    if not 0 <= successes <= attempts or not 1 <= attempts <= _MAX_ATTEMPTS:
        raise ValueError(f"need 0 <= successes <= attempts and 1 <= attempts <= {_MAX_ATTEMPTS}")
    if type(design_effect) not in (int, float) or not 1 <= design_effect <= attempts:
        raise ValueError("need 1 <= design_effect <= attempts")
    _check_alpha(alpha)
    return attempts / design_effect


def _beta_cdf(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta, by Lentz's continued fraction, for x up to about the mean."""
    tiny = 1e-300
    c, d = 1.0, 1 / ((1 - (a + b) * x / (a + 1)) or tiny)
    total = d
    for m in range(1, 100_000):
        t = a + 2 * m
        step = 1.0
        for term in (m * (b - m) * x / ((t - 1) * t), -(a + m) * (a + b + m) * x / (t * (t + 1))):
            d = 1 / ((1 + term * d) or tiny)
            c = (1 + term / c) or tiny
            step = c * d
            total *= step
        if abs(step - 1) < 1e-15:
            scale = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
            return total * math.exp(scale + a * math.log(x) + b * math.log1p(-x)) / a
    raise ValueError("bound did not converge")


def _beta_quantile(alpha: float, a: float, b: float, high: float) -> float:
    """The x below ``high`` where the beta CDF reaches alpha, found numerically."""
    low = 0.0
    while low < (mid := (low + high) / 2) < high:
        if _beta_cdf(a, b, mid) > alpha:
            high = mid
        else:
            low = mid
    return low


def exact_upper_bound(
    successes: int, attempts: int, alpha: float, design_effect: float = 1
) -> float:
    """One-sided Clopper-Pearson upper bound: the rate at which P(X <= successes) = alpha.

    Computed from the equivalent beta distribution, which extends it to the
    fractional counts a design effect gives. Those have no exact coverage.
    """
    trials = _effective_attempts(successes, attempts, alpha, design_effect)
    failures = attempts - successes
    if not failures:
        return 1.0
    if not successes:
        return -math.expm1(math.log(alpha) / trials)
    tail = _beta_quantile(
        alpha, failures / design_effect, successes / design_effect + 1, failures / attempts
    )
    return max(successes / attempts, 1 - tail)


def _exact_lower_bound(successes: int, attempts: int, alpha: float) -> float:
    """The matching lower bound, solved directly because 1 - upper loses small rates."""
    _effective_attempts(successes, attempts, alpha)
    if not successes:
        return 0.0
    return _beta_quantile(alpha, successes, attempts - successes + 1, successes / attempts)


def wilson_upper_bound(
    successes: int, attempts: int, alpha: float, design_effect: float = 1
) -> float:
    """One-sided Wilson score upper bound, without continuity correction.

    The rate comes from the raw counts. Recomputing it from divided ones could
    round it below itself, and so turn a tie with the minimum into a stop.
    """
    trials = _effective_attempts(successes, attempts, alpha, design_effect)
    if successes == attempts:
        return 1.0
    z = -NormalDist().inv_cdf(alpha)
    rate, z2n = successes / attempts, z * z / trials
    spread = z * math.sqrt(rate * (1 - rate) / trials + z2n / (4 * trials))
    return min(1.0, max(rate, (rate + z2n / 2 + spread) / (1 + z2n)))


def detect_plateau(history: History, policy: PlateauPolicy) -> Plateau:
    """Recommend review, or stop if a design effect is given, when the bound is below the minimum.

    ``continue`` means a plateau was not shown. It is not evidence of progress.
    """
    history = History.model_validate(history)
    policy = PlateauPolicy.model_validate(policy)
    gens = history.generations
    packs = [p for g in gens[-policy.window :] for p in g.packs]
    attempts = sum(p.attempts for p in packs)
    improvements = sum(p.improvements for p in packs)
    # One look per generation once the window fills, whether or not anyone looked.
    look = max(0, len(gens) - policy.window + 1)
    alpha = policy.alpha / policy.planned_looks
    effect = policy.design_effect
    trials = attempts / (effect or 1)
    basis = "dependence_unknown"
    if effect is not None:
        basis = "assumed_independent" if effect == 1 else "approximate_design_effect"
    result = Plateau(
        recommendation="insufficient_data",
        reason="too_few_generations",
        policy=policy,
        look=look,
        per_look_alpha=alpha,
        window_attempts=attempts,
        window_improvements=improvements,
        bound_basis=basis,
        effective_attempts=None if effect is None else trials,
        effective_improvements=None if effect is None else improvements / effect,
        observed_rate=improvements / attempts if attempts else None,
        caveat=DESIGN_EFFECT_CAVEAT
        if basis == "approximate_design_effect"
        else INDEPENDENCE_CAVEAT,
    )
    if look == 0:
        return result
    if look > policy.planned_looks:
        return result.model_copy(update=dict(reason="looks_exceed_plan"))
    if trials < policy.min_attempts:
        return result.model_copy(update=dict(reason="too_few_attempts"))
    bound = exact_upper_bound if policy.method == "exact" else wilson_upper_bound
    upper = bound(improvements, attempts, alpha, effect or 1)
    verdict = ("continue", "rate_not_shown_below_minimum")
    if upper < policy.min_worthwhile_rate - RATE_TOLERANCE:
        verdict = (
            ("review", "dependence_unknown") if effect is None else ("stop", "rate_below_minimum")
        )
    return result.model_copy(
        update=dict(recommendation=verdict[0], reason=verdict[1], upper_bound=upper)
    )


def _pack_cost(name: str, rows: Sequence[PackOutcome], alpha: float) -> PackCost:
    attempts = sum(r.attempts for r in rows)
    wins = sum(r.improvements for r in rows)
    spend = _total(r.cost_usd for r in rows)
    result = PackCost(
        pack=name,
        reason="missing_cost",
        attempts=attempts,
        improvements=wins,
        known_spend_usd=spend,
    )
    if any(r.cost_usd is None for r in rows):
        return result
    if not attempts:
        return result.model_copy(update=dict(reason="no_improvements"))
    # Spend over the bounds on the win count, so the bounds swap. Dividing once
    # avoids underflow, which could push a bound past the point value.
    low = _divide(spend, attempts * exact_upper_bound(wins, attempts, alpha / 2))
    if not wins:
        return result.model_copy(update=dict(reason="no_improvements", low_usd=low))
    high = _divide(spend, attempts * _exact_lower_bound(wins, attempts, alpha / 2))
    return result.model_copy(
        update=dict(
            reason="ranked",
            usd_per_improvement=spend / wins,
            low_usd=low,
            high_usd=high,
        )
    )


def rank_packs(history: History, *, alpha: float = 0.05) -> PackRanking:
    """Rank packs by cost per verified improvement, with two-sided 1 - alpha intervals."""
    if type(alpha) is not float or not alpha < 1:
        raise ValueError("alpha must be a float below 1")
    _check_alpha(alpha / 2)
    gens = History.model_validate(history).generations
    rows: dict[str, list[PackOutcome]] = defaultdict(list)
    for g in gens:
        for p in g.packs:
            rows[p.pack].append(p)
    costs = [_pack_cost(name, rows[name], alpha) for name in sorted(rows)]
    # Sorts are stable, so name order survives as the tie-break.
    ranked = sorted(
        (c for c in costs if c.reason == "ranked"), key=lambda c: c.usd_per_improvement or 0.0
    )
    barren = sorted(
        (c for c in costs if c.reason == "no_improvements"), key=lambda c: -c.known_spend_usd
    )
    return PackRanking(
        status="ranked" if ranked else "insufficient_data",
        reason="ranked" if ranked else "no_rankable_pack" if gens else "no_generations",
        cost_basis=gens[0].cost_basis if gens else None,
        alpha=alpha,
        ranked=tuple(ranked),
        no_improvements=tuple(barren),
        incomplete=tuple(c for c in costs if c.reason == "missing_cost"),
    )
