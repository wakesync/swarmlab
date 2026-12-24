"""Pure relay policy. The caller supplies independently witnessed measurements."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import IntEnum
from math import inf, isfinite, nextafter


def witnessed_median(values: list[float], *, minimize: bool) -> float:
    """Choose the worse middle witness for even quorums, never interpolate."""
    if not values:
        raise ValueError("missing witnesses")
    ordered = sorted(values)
    return ordered[len(values) // 2 if minimize else (len(values) - 1) // 2]


def parent_matches_seed(parent: str | None, seed_id: str | None) -> bool:
    """An explicitly pinned parent must agree with the offered seed."""
    return parent is None or parent == seed_id


@dataclass(frozen=True)
class SeedCandidate:
    attempt_id: str
    problem_id: str
    base_sha: str
    patch_diff: str
    metric: float
    passed: bool
    security_accepted: bool
    evidence: int
    witness_replicates: int = 1


@dataclass(frozen=True)
class RelayState:
    incumbent: SeedCandidate | None = None
    stalls: int = 0


class StretchTier(IntEnum):
    TIGHT = 2
    MEDIUM = 5
    BOLD = 9


def select_stretch_tier(slot: int, stalls: int) -> StretchTier:
    return tuple(StretchTier)[max(0, slot % 3 - max(stalls, 0))]


def compute_stretch_target(metric: float, tier: StretchTier, *, minimize: bool) -> float:
    return metric + (-1 if minimize else 1) * abs(metric) * tier / 100


def select_seed(
    candidate: SeedCandidate | None, problem_id: str, base_sha: str, evidence_floor: int
) -> SeedCandidate | None:
    if (
        candidate
        and candidate.passed
        and candidate.security_accepted
        and candidate.evidence >= evidence_floor
        and candidate.problem_id == problem_id
        and candidate.base_sha == base_sha
        and candidate.patch_diff
        and isfinite(candidate.metric)
    ):
        return candidate
    return None


def can_promote_frontier(
    candidate: SeedCandidate,
    current: float | None,
    *,
    minimize: bool,
    min_delta: float = 0,
    noise_floor_ratio: float = 0,
    min_witness_replicates: int = 1,
) -> bool:
    if (
        not candidate.passed
        or not candidate.security_accepted
        or not isfinite(candidate.metric)
        or candidate.witness_replicates < min_witness_replicates
        or min_witness_replicates < 1
        or not all(isfinite(v) and v >= 0 for v in (min_delta, noise_floor_ratio))
    ):
        return False
    if current is None:
        return True
    threshold = max(min_delta, abs(current) * noise_floor_ratio)
    return isfinite(current) and (
        candidate.metric < current - threshold
        if minimize
        else candidate.metric > current + threshold
    )


def record_leg_outcome(state: RelayState, promotion: SeedCandidate | None) -> RelayState:
    return RelayState(promotion) if promotion else RelayState(state.incumbent, state.stalls + 1)


@dataclass(frozen=True)
class Policy:
    min_delta: float = 0
    noise_floor_ratio: float = 0
    quorum: int = 1

    def accepts(self, candidate: SeedCandidate, current: float | None, minimize: bool) -> bool:
        return can_promote_frontier(
            candidate,
            current,
            minimize=minimize,
            min_delta=self.min_delta,
            noise_floor_ratio=self.noise_floor_ratio,
            min_witness_replicates=self.quorum,
        )


def screen_threshold(
    reference: float,
    policy: Policy,
    *,
    minimize: bool,
    margin_ratio: float = 0,
    min_delta: float = 0,
    noise_allowance_ratio: float | None = None,
) -> float:
    """Worst screen metric that still earns a full verify.

    With ``noise_allowance_ratio`` the screen must show the promotion floor less
    that allowance, and is never looser than the reference itself.
    """
    required = min_delta - abs(reference) * margin_ratio
    if noise_allowance_ratio is not None:
        floor = max(policy.min_delta, abs(reference) * policy.noise_floor_ratio)
        required = max(0.0, floor - abs(reference) * noise_allowance_ratio)
    return reference - required if minimize else reference + required


def quorum_reachable(
    candidate: SeedCandidate,
    values: Sequence[float],
    current: float | None,
    policy: Policy,
    *,
    minimize: bool,
    allow_equal: bool = False,
) -> bool:
    """Whether some finite values for the missing replicates could still be accepted.

    Acceptance is monotone in every replicate, so filling the gaps with the best
    finite float decides it exactly. ``False`` means the quorum is already lost.
    ``True`` never accepts anything: that still takes every replicate.
    ``allow_equal`` is the empty-niche rule, which only asks for no regression.
    """
    best = nextafter(-inf if minimize else inf, 0.0)
    filled = [*values, *[best] * (policy.quorum - len(values))]
    median = witnessed_median(filled, minimize=minimize)
    if allow_equal and current is not None:
        return isfinite(current) and (median <= current if minimize else median >= current)
    return policy.accepts(
        replace(candidate, metric=median, witness_replicates=len(filled)), current, minimize
    )
