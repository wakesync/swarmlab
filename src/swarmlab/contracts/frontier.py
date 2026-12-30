"""Deterministic frontier replay with anti-Sybil marginal-delta credit.

``compute_frontier`` replays verified receipts in a canonical order and
attributes credit only for strict improvements over the running frontier.

Replay rules:

1. Inputs are scoped to ``problem.problem_id``. Attempts and receipts for
   other problems are ignored. Receipts that reference an unknown attempt are
   ignored because they cannot be attributed to a contributor.
2. Identical duplicate records are collapsed. Two different records that share
   an ``attempt_id`` or ``receipt_id`` raise :class:`LedgerIntegrityError`.
3. Only ``Verdict.PASS`` receipts with a finite ``metric_value`` that name no
   other command, patch or base than their attempt and problem can move the
   frontier. ``FAIL``, ``ERROR``, ``TIMEOUT``, ``REJECTED_HOSTILE``, and
   ``REJECTED_VACUOUS`` earn ``0.0``.
4. Only the earliest eligible PASS receipt per ``attempt_id`` counts, ordered by
   ``(verified_at in UTC, receipt_id)``. Replaying an attempt through the
   verifier again can never earn credit twice.
5. Counted receipts are replayed in ``(verified_at in UTC, receipt_id)``
   order, which makes the result independent of input or directory-listing
   order. ``verified_at`` is normalized with ``astimezone(UTC)`` before
   comparison: two datetimes that share one ``ZoneInfo`` compare by wall time
   and ignore ``fold``, so without normalization an in-memory replay across a
   DST fold could pick a different winner than a replay after a ledger
   round-trip (the ledger stores UTC).

Trust model for replay priority:

``verified_at`` is stamped by the independent Witness and is trusted input.
Replay priority therefore relies on Witness timestamps. Per-attempt
deduplication (rule 4) prevents the same attempt from earning credit twice; it
does not protect an already credited receipt from being displaced by a
different receipt that the Witness stamps with an earlier ``verified_at``. A
contributor cannot choose ``verified_at``, so this is only a concern if the
Witness itself is compromised or its clock is wrong.

Initial frontier:

- ``baseline_metric`` set: ``best`` starts at the baseline. The first PASS that
  strictly beats it emits a :class:`FrontierEntry` with a positive
  ``marginal_delta``.
- ``baseline_metric`` is None: the first counted PASS establishes ``best``
  (``best_metric`` and ``best_attempt_id`` are set) but emits no frontier entry
  and no credit, because there is nothing to improve on. Later PASS receipts
  that strictly improve on ``best`` emit entries.

Equal or worse metrics earn ``0.0`` and zero frontier advances.

Credit conservation:

Mathematically, the sum of all contributor credit equals the distance
travelled from the initial frontier to ``best_metric``
(``abs(best_metric - initial)``). In IEEE-754 arithmetic each marginal delta
is a rounded subtraction, so for ordinary decimal metrics the identity holds
only up to rounding. Example, ``MAXIMIZE`` with ``-1.0 -> -0.9 -> -0.3``:
the credited deltas are ``0.09999999999999998`` and ``0.6000000000000001``, summing to
``0.7000000000000001``, while ``-0.3 - (-1.0)`` is ``0.7``. The guaranteed
bound is ``math.isclose(credited, abs(best - initial), rel_tol=1e-12,
abs_tol=1e-12)`` for metrics of ordinary magnitude. Exact equality (``==``)
holds only when every metric, every stepwise delta, every per-contributor
subtotal, and the final sum across contributors are all exactly representable
in IEEE-754 binary64 with no intermediate rounding (for example small
integers, or dyadic fractions such as ``0.5`` and ``0.25`` in range).
Representable metrics and deltas alone are not enough: each contributor's
subtotal is itself a rounded sum. Example, ``MAXIMIZE`` with ``h = 2**-53``
and ``-1.0 -> 0.0 (alice) -> h (alice) -> 2*h (bob)``: every delta and the
endpoint difference ``1.0 + 2*h`` are representable, but alice's subtotal
``1.0 + h`` rounds to ``1.0``, so credits sum to ``1.0 + h`` (which rounds to
``1.0``) instead of ``1.0000000000000002``. In general IEEE-754 arithmetic,
conservation holds within the rounding bound above.

Every function except :func:`replay_frontier` is pure: no subprocesses, no
network I/O, no filesystem access. :func:`replay_frontier` reads records only
through a :class:`~swarmlab.contracts.ledger.LedgerStore`.
"""

from __future__ import annotations

import math
import random
import shlex
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Final

from swarmlab.contracts._bounded import require_int, require_len
from swarmlab.contracts.hashing import sha256_text
from swarmlab.contracts.ledger import LedgerIntegrityError, LedgerStore
from swarmlab.contracts.models import (
    Attempt,
    ContributorCredit,
    EvidenceLevel,
    FrontierEntry,
    FrontierSnapshot,
    MetricDirection,
    ProblemSpec,
    Verdict,
    VerificationReceipt,
    receipt_evidence_supported,
)

__all__ = [
    "FrontierDeterminismError",
    "compute_frontier",
    "compute_marginal_delta",
    "is_real_base",
    "is_strict_improvement",
    "receipt_replay_key",
    "replay_frontier",
    "verify_frontier_determinism",
]


MAX_FRONTIER_RECORDS: Final[int] = 1_000_000
MAX_PERMUTATIONS: Final[int] = 1024
# Any practical integer seed is valid. This only bounds the work to hash it.
_MAX_SEED_BITS: Final[int] = 1024


class FrontierDeterminismError(AssertionError):
    """Raised when permuted inputs produce a different frontier snapshot."""


def _require_finite(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a number")
    try:
        finite = math.isfinite(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite, got an integer beyond float range") from exc
    if not finite:
        raise ValueError(f"{name} must be finite, got {value!r}")


def _require_direction(direction: object) -> None:
    # A plain string would otherwise fall through to MAXIMIZE and invert a ranking.
    if not isinstance(direction, MetricDirection):
        raise ValueError("direction must be a MetricDirection")


def _require_replay_bounds(permutations: object, seed: object) -> None:
    require_int("permutations", permutations, 0, MAX_PERMUTATIONS)
    if type(seed) is not int or seed.bit_length() > _MAX_SEED_BITS:
        raise ValueError(f"seed must be an integer of at most {_MAX_SEED_BITS} bits")


def compute_marginal_delta(
    direction: MetricDirection, current_best: float | None, candidate: float
) -> float:
    """Return the strict improvement of ``candidate`` over ``current_best``.

    - ``MINIMIZE``: ``max(0.0, current_best - candidate)``
    - ``MAXIMIZE``: ``max(0.0, candidate - current_best)``

    Returns ``0.0`` when ``current_best`` is None (no frontier to improve on)
    and for equal or worse candidates. Both values must be finite.

    The values are compared before they are subtracted, so an equal or worse
    candidate returns ``0.0`` even when the difference would overflow (for
    example ``MAXIMIZE`` with ``current_best=1e308`` and ``candidate=-1e308``).
    A genuine improvement whose delta overflows to infinity raises
    :class:`ValueError` (fail closed) instead of crediting a non-finite value.
    """
    _require_direction(direction)
    _require_finite("candidate", candidate)
    if current_best is None:
        return 0.0
    _require_finite("current_best", current_best)
    if direction is MetricDirection.MINIMIZE:
        if not candidate < current_best:
            return 0.0
        delta = current_best - candidate
    else:
        if not candidate > current_best:
            return 0.0
        delta = candidate - current_best
    try:
        finite = math.isfinite(delta)
    except OverflowError:  # Two integers can differ by more than a float can hold.
        finite = False
    if not finite:
        raise ValueError("marginal delta overflowed; metric magnitudes are out of range")
    return delta if delta > 0.0 else 0.0


def is_strict_improvement(
    direction: MetricDirection, current_best: float | None, candidate: float
) -> bool:
    """True when ``candidate`` strictly improves on ``current_best``."""
    return compute_marginal_delta(direction, current_best, candidate) > 0.0


def receipt_replay_key(receipt: VerificationReceipt) -> tuple[datetime, str]:
    """Canonical replay ordering key ``(verified_at in UTC, receipt_id)``.

    ``verified_at`` is converted with ``astimezone(UTC)`` so that ordering is
    by true instant. Comparing two datetimes that share a ``ZoneInfo`` uses
    wall time and ignores ``fold``, which would misorder receipts across a DST
    fold and diverge from replay after a UTC ledger round-trip.
    """
    if receipt.verified_at.tzinfo is None or receipt.verified_at.utcoffset() is None:
        raise ValueError(f"receipt {receipt.receipt_id!r} has a naive verified_at")
    return (receipt.verified_at.astimezone(UTC), receipt.receipt_id)


@dataclass
class _Tally:
    total_attempts: int = 0
    passed_attempts: int = 0
    deltas: list[float] = field(default_factory=lambda: [])


def _dedupe_attempts(problem_id: str, attempts: Sequence[Attempt]) -> dict[str, Attempt]:
    by_id: dict[str, Attempt] = {}
    for attempt in attempts:
        if attempt.problem_id != problem_id:
            continue
        existing = by_id.get(attempt.attempt_id)
        if existing is not None and existing != attempt:
            raise LedgerIntegrityError(
                f"conflicting attempts share attempt_id {attempt.attempt_id!r}"
            )
        by_id[attempt.attempt_id] = attempt
    return by_id


def _dedupe_receipts(
    problem_id: str, receipts: Sequence[VerificationReceipt]
) -> dict[str, VerificationReceipt]:
    by_id: dict[str, VerificationReceipt] = {}
    for receipt in receipts:
        if receipt.problem_id != problem_id:
            continue
        existing = by_id.get(receipt.receipt_id)
        if existing is not None and existing != receipt:
            raise LedgerIntegrityError(
                f"conflicting receipts share receipt_id {receipt.receipt_id!r}"
            )
        by_id[receipt.receipt_id] = receipt
    return by_id


def _total_credit(deltas: Sequence[float]) -> float:
    """Sum finite deltas. Fail closed when the total leaves the float range."""
    try:
        return math.fsum(deltas)
    except OverflowError as exc:
        raise ValueError("total marginal delta overflowed; metrics are out of range") from exc


@dataclass
class _Known:
    """Earlier answers for one problem and its attempts, by receipt ID."""

    bound: dict[str, bool] = field(default_factory=dict[str, bool])
    levels: dict[str, EvidenceLevel | None] = field(default_factory=dict[str, EvidenceLevel | None])


def is_real_base(base: object) -> bool:
    """Whether ``base`` names a revision. Equal blank values on all records prove nothing."""
    return isinstance(base, str) and bool(base.strip())


def _is_bound(
    receipt: VerificationReceipt, problem: ProblemSpec, attempt: Attempt, known: _Known
) -> bool:
    """Whether the receipt does not name another command, patch or base.

    ``attempt_id`` is not signed, so a valid proof can stand next to the wrong attempt.
    """
    if receipt.receipt_id not in known.bound:
        known.bound[receipt.receipt_id] = (
            is_real_base(problem.base_sha)
            and {receipt.replayed_from_base_sha, attempt.base_sha} == {problem.base_sha}
            and receipt.patch_sha256 in (None, sha256_text(attempt.patch_diff))
            and receipt.command_sha256 in (None, sha256_text(shlex.join(problem.verifier.command)))
        )
    return known.bound[receipt.receipt_id]


def _proven_level(receipt: VerificationReceipt, known: _Known) -> EvidenceLevel | None:
    """The stored level if it is proven, else at most ``LIMITED``. None if a proof is broken."""
    if receipt.receipt_id not in known.levels:
        level: EvidenceLevel | None = receipt.evidence_level
        if not receipt_evidence_supported(receipt):
            level = min(receipt.evidence_level, EvidenceLevel.LIMITED)
            lowered = receipt.model_copy(update={"evidence_level": level})
            level = level if receipt_evidence_supported(lowered) else None
        known.levels[receipt.receipt_id] = level
    return known.levels[receipt.receipt_id]


def compute_frontier(
    problem: ProblemSpec,
    attempts: Sequence[Attempt],
    receipts: Sequence[VerificationReceipt],
    *,
    require_security_acceptance: bool = False,
    min_evidence_level: EvidenceLevel | None = None,
) -> FrontierSnapshot:
    """Replay the earliest eligible finite PASS per attempt.

    By default include exploratory results. Trust filters apply after integrity
    checks but before selecting a winner for each attempt. Excluded receipts
    earn no passes or credit; their attempts still count toward totals.

    A receipt that names another command, patch or base than its attempt and problem never
    counts, and neither does one on a blank base.

    A stored evidence level is only a claim. Without valid proof it counts as at most
    ``LIMITED``, for ``min_evidence_level`` and in the history. A receipt with a broken
    signature or proof meets no floor. Without a floor it still counts, but the history shows it
    as ``UNTESTED``: ledgers from before ``hostile_rejected_v1`` hold honest results whose
    proof no longer verifies. No keys are pinned here: a valid proof shows that a receipt is
    intact, not who signed it. A caller with trusted keys filters first.
    """
    return _replay(
        problem,
        attempts,
        receipts,
        _Known(),
        require_security_acceptance=require_security_acceptance,
        min_evidence_level=min_evidence_level,
    )


def _replay(
    problem: ProblemSpec,
    attempts: Sequence[Attempt],
    receipts: Sequence[VerificationReceipt],
    known: _Known,
    *,
    require_security_acceptance: bool,
    min_evidence_level: EvidenceLevel | None,
) -> FrontierSnapshot:
    """``compute_frontier`` that shares ``known`` between orders of the same records."""
    require_len("attempts", attempts, MAX_FRONTIER_RECORDS)
    require_len("receipts", receipts, MAX_FRONTIER_RECORDS)
    direction = problem.verifier.direction
    _require_direction(direction)
    baseline = problem.baseline_metric
    if baseline is not None:
        _require_finite("baseline_metric", baseline)

    attempts_by_id = _dedupe_attempts(problem.problem_id, attempts)
    receipts_by_id = _dedupe_receipts(problem.problem_id, receipts)

    # A weaker earlier replay must not displace a later eligible PASS.
    first_pass: dict[str, VerificationReceipt] = {}
    for receipt in sorted(receipts_by_id.values(), key=receipt_replay_key):
        if receipt.attempt_id not in attempts_by_id:
            continue
        if receipt.verdict is not Verdict.PASS or receipt.metric_value is None:
            continue
        if not math.isfinite(receipt.metric_value):
            continue
        if require_security_acceptance and receipt.security_acceptance is not True:
            continue
        if receipt.attempt_id in first_pass:
            continue
        if not _is_bound(receipt, problem, attempts_by_id[receipt.attempt_id], known):
            continue
        if min_evidence_level is not None:
            level = _proven_level(receipt, known)
            if level is None or level < min_evidence_level:
                continue
        first_pass[receipt.attempt_id] = receipt

    tallies: dict[str, _Tally] = {}
    for attempt in attempts_by_id.values():
        tally = tallies.setdefault(attempt.contributor_id, _Tally())
        tally.total_attempts += 1
        if attempt.attempt_id in first_pass:
            tally.passed_attempts += 1

    best: float | None = baseline
    best_attempt_id: str | None = None
    history: list[FrontierEntry] = []
    for receipt in sorted(first_pass.values(), key=receipt_replay_key):
        attempt = attempts_by_id[receipt.attempt_id]
        value = receipt.metric_value
        assert value is not None
        if best is None:
            best = value
            best_attempt_id = attempt.attempt_id
            continue
        delta = compute_marginal_delta(direction, best, value)
        if delta <= 0.0:
            continue
        best = value
        best_attempt_id = attempt.attempt_id
        tallies[attempt.contributor_id].deltas.append(delta)
        history.append(
            FrontierEntry(
                attempt_id=attempt.attempt_id,
                receipt_id=receipt.receipt_id,
                contributor_id=attempt.contributor_id,
                metric_value=value,
                marginal_delta=delta,
                evidence_level=_proven_level(receipt, known) or EvidenceLevel.UNTESTED,
                verified_at=receipt.verified_at.astimezone(UTC),
            )
        )

    credits = tuple(
        ContributorCredit(
            contributor_id=contributor_id,
            total_attempts=tally.total_attempts,
            passed_attempts=tally.passed_attempts,
            frontier_advances=len(tally.deltas),
            total_marginal_delta=_total_credit(tally.deltas),
        )
        for contributor_id, tally in sorted(tallies.items())
    )

    return FrontierSnapshot(
        problem_id=problem.problem_id,
        direction=direction,
        baseline_metric=baseline,
        best_metric=best,
        best_attempt_id=best_attempt_id,
        total_attempts=len(attempts_by_id),
        passed_attempts=len(first_pass),
        frontier_history=tuple(history),
        credits=credits,
    )


def verify_frontier_determinism(
    problem: ProblemSpec,
    attempts: Sequence[Attempt],
    receipts: Sequence[VerificationReceipt],
    *,
    permutations: int = 8,
    seed: int = 0,
    require_security_acceptance: bool = False,
    min_evidence_level: EvidenceLevel | None = None,
) -> FrontierSnapshot:
    """Recompute the frontier under permuted inputs and require identical output.

    Checks the given order, the fully reversed order, and ``permutations``
    seeded shuffles. Returns the snapshot on success and raises
    :class:`FrontierDeterminismError` on any mismatch.
    """
    _require_replay_bounds(permutations, seed)
    # Shared by all orders, so that each signature is checked once, however large the ledger.
    known = _Known()

    def replay(
        ordered_attempts: Sequence[Attempt], ordered_receipts: Sequence[VerificationReceipt]
    ) -> FrontierSnapshot:
        return _replay(
            problem,
            ordered_attempts,
            ordered_receipts,
            known,
            require_security_acceptance=require_security_acceptance,
            min_evidence_level=min_evidence_level,
        )

    reference = replay(attempts, receipts)

    def orders() -> Iterator[tuple[list[Attempt], list[VerificationReceipt]]]:
        # One order at a time, so memory does not grow with ``permutations``.
        yield list(reversed(attempts)), list(reversed(receipts))
        rng = random.Random(seed)
        for _ in range(permutations):
            shuffled_attempts = list(attempts)
            shuffled_receipts = list(receipts)
            rng.shuffle(shuffled_attempts)
            rng.shuffle(shuffled_receipts)
            yield shuffled_attempts, shuffled_receipts

    for index, (ordered_attempts, ordered_receipts) in enumerate(orders()):
        candidate = replay(ordered_attempts, ordered_receipts)
        if candidate != reference:
            raise FrontierDeterminismError(
                f"frontier differs under input permutation #{index} for problem "
                f"{problem.problem_id!r}"
            )
    return reference


def replay_frontier(
    store: LedgerStore,
    problem_id: str,
    *,
    permutations: int = 8,
    seed: int = 0,
) -> FrontierSnapshot:
    """Rebuild a problem's frontier from durable ledger records alone.

    Loads the problem, its attempts, and its receipts from ``store`` (which
    verifies canonical form and, by default, content identifiers on read),
    validates ``parent_attempt_id`` lineage, then replays the receipts with
    :func:`verify_frontier_determinism`. Any integrity, lineage, or
    order-dependence failure raises instead of returning a snapshot.
    """
    _require_replay_bounds(permutations, seed)
    problem = store.load_problem(problem_id)
    attempts = store.list_attempts(problem_id)
    receipts = store.list_receipts(problem_id=problem_id)
    store.validate_lineage(problem_id)
    return verify_frontier_determinism(
        problem, attempts, receipts, permutations=permutations, seed=seed
    )
