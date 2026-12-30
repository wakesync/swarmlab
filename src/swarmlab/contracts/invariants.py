"""Layer 0 ledger invariant checker.

``check_ledger_invariants`` audits a :class:`~swarmlab.contracts.ledger.LedgerStore`
and returns every violation it finds instead of stopping at the first one. It
reads the ledger in forensic mode (content-id verification off, one record at a
time), so a single tampered file is reported precisely rather than aborting the
whole listing.

Checked invariants:

1. **Content addressing.** Every stored attempt, receipt, and trajectory has an
   identifier equal to its Layer 0 content hash, is stored under a file named
   after that identifier, and is in canonical form. This check is always global,
   even when ``problem_id`` is given, because a tampered ``problem_id`` would
   otherwise let a record escape a scoped audit.
2. **Referential integrity.** Every receipt references an existing attempt with
   the same ``problem_id`` and was replayed from that attempt's ``base_sha``.
   Every attempt and receipt belongs to a stored problem. Every trajectory that
   names a receipt names one that exists and is bound to the same attempt.
3. **Evidence ceiling.** No receipt claims more than
   :func:`max_evidence_level` allows: non-PASS verdicts are always
   ``UNTESTED``, and only a security-accepted Firecracker PASS may claim
   ``VERIFIED_ORACLE``. The Witness imports the same function, so the writer and
   the auditor cannot drift apart. Within that ceiling, a claim above ``LIMITED`` needs the
   signed hostile proof that ``receipt_evidence_supported`` checks, and a receipt that
   carries any signature or hostile field must verify in full. The nonblank replay base must match
   both attempt and problem. Patch and command digests must match their records; only unsigned
   receipts at LIMITED or below without hostile fields may omit them. Signer trust requires
   ``trusted_pubkeys``. Every PASS must then be signed by one of them.
4. **Lineage.** ``parent_attempt_id`` links are acyclic per problem.
5. **Frontier consistency.** The frontier is replayed deterministically from
   the records that passed checks 1 to 3 (``REPLAY_MUTANT`` self-test). The
   replayed best metric must equal the extremum of counted PASS metrics and the
   baseline, credit must be conserved, a replay that also includes rejected
   records must not move the frontier differently (a tampered record that would
   change the winner is flagged), and any caller-supplied ``expected_frontiers``
   snapshot (for example one a coordinator published) must match exactly.

This module is pure apart from local reads through ``LedgerStore``: no
subprocesses and no network.
"""

from __future__ import annotations

import math
import shlex
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field

from pydantic import BaseModel

from swarmlab.contracts.frontier import (
    FrontierDeterminismError,
    compute_frontier,
    receipt_replay_key,
    verify_frontier_determinism,
)
from swarmlab.contracts.hashing import (
    compute_attempt_id,
    compute_receipt_id,
    compute_trajectory_id,
    sha256_text,
)
from swarmlab.contracts.ledger import (
    ATTEMPTS_DIR,
    PROBLEMS_DIR,
    RECEIPTS_DIR,
    TRAJECTORIES_DIR,
    LedgerError,
    LedgerStore,
    validate_lineage,
)
from swarmlab.contracts.models import (
    Attempt,
    EvidenceLevel,
    FrontierSnapshot,
    MetricDirection,
    ProblemSpec,
    SandboxKind,
    Verdict,
    VerificationReceipt,
    receipt_evidence_supported,
)

__all__ = [
    "InvariantReport",
    "InvariantViolation",
    "TrustedPubkeys",
    "check_ledger_invariants",
    "max_evidence_level",
    "receipt_binding_matches",
    "receipt_supported_by",
]

type TrustedPubkeys = Collection[str] | Mapping[str, str]

_CREDIT_TOLERANCE = 1e-9


def max_evidence_level(
    verdict: Verdict, sandbox_kind: SandboxKind, security_acceptance: bool
) -> EvidenceLevel:
    """Highest :class:`EvidenceLevel` a receipt with these fields may claim.

    - Any verdict other than ``PASS``: ``UNTESTED``.
    - ``PASS`` from a security-accepted ``openswarm_firecracker`` jail:
      ``VERIFIED_ORACLE``.
    - ``PASS`` from any other backend (local process, Docker, or an
      unaccepted jail): ``LIMITED``. The verifier ran and agreed, but the
      execution environment is not trusted enough to call it an oracle result.
    """
    if verdict is not Verdict.PASS:
        return EvidenceLevel.UNTESTED
    if security_acceptance and sandbox_kind is SandboxKind.OPENSWARM_FIRECRACKER:
        return EvidenceLevel.VERIFIED_ORACLE
    return EvidenceLevel.LIMITED


def receipt_binding_matches(
    receipt: VerificationReceipt, problem: ProblemSpec, attempt: Attempt
) -> bool:
    """Match the replay base and both digests independently of signature verification.

    Only unsigned evidence at LIMITED or below without hostile fields may omit digests.
    """
    base = receipt.replayed_from_base_sha
    if (
        not isinstance(base, str)  # pyright: ignore[reportUnnecessaryIsInstance]  # Unvalidated copies.
        or not base.strip()
        or not (base == attempt.base_sha == problem.base_sha)
    ):
        return False
    optional = (
        receipt.evidence_level <= EvidenceLevel.LIMITED
        and receipt.signature_hex is None
        and receipt.signer_pubkey_hex is None
        and receipt.hostile_set_sha256 is None
        and receipt.hostile_attestations is None
    )
    return (
        optional
        if receipt.patch_sha256 is None
        else receipt.patch_sha256 == sha256_text(attempt.patch_diff)
    ) and (
        optional
        if receipt.command_sha256 is None
        else receipt.command_sha256 == sha256_text(shlex.join(problem.verifier.command))
    )


def receipt_supported_by(
    receipt: VerificationReceipt, trusted_pubkeys: TrustedPubkeys | None
) -> bool:
    """``receipt_evidence_supported``, except that pinned keys still admit unsigned failures.

    The coordinator decides some failures itself, and the Witness has no signature for them.
    They claim no evidence. A partial signature or a stray hostile field is never admitted.
    """
    unsigned = receipt.signature_hex is None and receipt.signer_pubkey_hex is None
    keys = None if unsigned and receipt.verdict is not Verdict.PASS else trusted_pubkeys
    return receipt_evidence_supported(receipt, trusted_pubkeys=keys)


@dataclass(frozen=True)
class InvariantViolation:
    """One broken ledger invariant. ``code`` is a stable machine-readable name."""

    code: str
    record_kind: str
    record_id: str
    detail: str

    def __str__(self) -> str:
        return f"{self.code} [{self.record_kind} {self.record_id}]: {self.detail}"


@dataclass(frozen=True)
class InvariantReport:
    """Outcome of :func:`check_ledger_invariants`."""

    violations: tuple[InvariantViolation, ...]
    problems_checked: tuple[str, ...]
    attempts_checked: int
    receipts_checked: int
    trajectories_checked: int
    frontiers: tuple[FrontierSnapshot, ...] = field(default_factory=lambda: ())

    @property
    def ok(self) -> bool:
        return not self.violations

    def codes(self) -> frozenset[str]:
        return frozenset(v.code for v in self.violations)

    def frontier(self, problem_id: str) -> FrontierSnapshot | None:
        return next((s for s in self.frontiers if s.problem_id == problem_id), None)


class _Audit:
    def __init__(self) -> None:
        self.violations: list[InvariantViolation] = []

    def add(self, code: str, kind: str, record_id: str, detail: str) -> None:
        self.violations.append(InvariantViolation(code, kind, record_id, detail))


def _load_all[M: BaseModel](
    store: LedgerStore,
    directory: str,
    suffix: str,
    load: Callable[[str], M],
    kind: str,
    audit: _Audit,
) -> list[M]:
    out: list[M] = []
    for record_id in store.record_ids(directory, suffix):
        try:
            out.append(load(record_id))
        except (LedgerError, ValueError) as exc:
            audit.add("UNREADABLE_RECORD", kind, record_id, type(exc).__name__ + ": " + str(exc))
    return out


def _extremum(direction: MetricDirection, values: Sequence[float]) -> float:
    return min(values) if direction is MetricDirection.MINIMIZE else max(values)


def _check_frontier(
    problem: ProblemSpec,
    attempts: Sequence[Attempt],
    receipts: Sequence[VerificationReceipt],
    all_attempts: Sequence[Attempt],
    all_receipts: Sequence[VerificationReceipt],
    expected: FrontierSnapshot | None,
    audit: _Audit,
) -> FrontierSnapshot | None:
    pid = problem.problem_id
    try:
        snapshot = verify_frontier_determinism(problem, attempts, receipts)
    except (FrontierDeterminismError, LedgerError, ValueError) as exc:
        audit.add("FRONTIER_REPLAY_FAILED", "problem", pid, type(exc).__name__ + ": " + str(exc))
        return None

    # Independent recomputation of the winner: the frontier only ever moves on a
    # strict improvement, so its final best is the extremum of the earliest PASS
    # metric per attempt together with the baseline.
    known = {a.attempt_id for a in attempts}
    first: dict[str, VerificationReceipt] = {}
    for receipt in sorted(receipts, key=receipt_replay_key):
        if (
            receipt.attempt_id in known
            and receipt.verdict is Verdict.PASS
            and receipt.metric_value is not None
            and math.isfinite(receipt.metric_value)
        ):
            first.setdefault(receipt.attempt_id, receipt)
    metrics = [r.metric_value for r in first.values() if r.metric_value is not None]
    if problem.baseline_metric is not None:
        metrics.append(problem.baseline_metric)
    expected_best = _extremum(problem.verifier.direction, metrics) if metrics else None
    if snapshot.best_metric != expected_best:
        audit.add(
            "FRONTIER_BEST_MISMATCH",
            "problem",
            pid,
            f"replayed best {snapshot.best_metric!r} != extremum {expected_best!r}",
        )
    if snapshot.best_attempt_id is not None:
        best_receipt = first.get(snapshot.best_attempt_id)
        if best_receipt is None or best_receipt.metric_value != snapshot.best_metric:
            audit.add(
                "FRONTIER_BEST_UNBACKED",
                "problem",
                pid,
                "best_attempt_id has no counted PASS receipt with the best metric",
            )
    if snapshot.passed_attempts != len(first):
        audit.add("FRONTIER_PASS_COUNT_MISMATCH", "problem", pid, "passed_attempts drift")

    initial = problem.baseline_metric
    if initial is None and first:
        # With no baseline, the earliest counted PASS seeds the frontier.
        initial = min(first.values(), key=receipt_replay_key).metric_value
    if initial is not None and snapshot.best_metric is not None:
        travelled = abs(snapshot.best_metric - initial)
        credited = math.fsum(c.total_marginal_delta for c in snapshot.credits)
        if not math.isclose(
            credited, travelled, rel_tol=_CREDIT_TOLERANCE, abs_tol=_CREDIT_TOLERANCE
        ):
            audit.add(
                "FRONTIER_CREDIT_NOT_CONSERVED",
                "problem",
                pid,
                f"credited {credited!r} != travelled {travelled!r}",
            )

    # REPLAY_MUTANT: a rejected (tampered or inconsistent) record must not be
    # able to change the outcome if a less careful consumer replayed it.
    try:
        tainted = compute_frontier(problem, all_attempts, all_receipts)
    except (LedgerError, ValueError) as exc:
        audit.add("FRONTIER_TAINTED", "problem", pid, "raw replay failed: " + type(exc).__name__)
    else:
        if (tainted.best_metric, tainted.best_attempt_id, tainted.frontier_history) != (
            snapshot.best_metric,
            snapshot.best_attempt_id,
            snapshot.frontier_history,
        ):
            audit.add(
                "FRONTIER_TAINTED",
                "problem",
                pid,
                "rejected records would move the frontier if replayed",
            )

    if expected is not None and expected != snapshot:
        audit.add(
            "FRONTIER_RECORD_MISMATCH",
            "problem",
            pid,
            f"expected best {expected.best_metric!r}/{expected.best_attempt_id!r}, "
            f"replay gives {snapshot.best_metric!r}/{snapshot.best_attempt_id!r}",
        )
    return snapshot


def check_ledger_invariants(
    store: LedgerStore,
    problem_id: str | None = None,
    *,
    expected_frontiers: Mapping[str, FrontierSnapshot] | None = None,
    trusted_pubkeys: TrustedPubkeys | None = None,
) -> InvariantReport:
    """Audit ``store`` and return every invariant violation found.

    ``problem_id`` scopes referential, evidence, lineage, and frontier checks
    to one problem; content-address integrity is always checked globally.
    ``expected_frontiers`` maps problem ids to snapshots that must equal the
    deterministic replay (use it to audit a published or cached frontier).
    ``trusted_pubkeys`` pins the Witness keys. Without it a valid signature by any key counts.
    """
    audit = _Audit()
    forensic = LedgerStore(store.root, verify_content_ids=False)

    problems = _load_all(forensic, PROBLEMS_DIR, ".json", forensic.load_problem, "problem", audit)
    attempts = _load_all(forensic, ATTEMPTS_DIR, ".json", forensic.load_attempt, "attempt", audit)
    receipts = _load_all(forensic, RECEIPTS_DIR, ".json", forensic.load_receipt, "receipt", audit)
    trajectories = _load_all(
        forensic, TRAJECTORIES_DIR, ".jsonl", forensic.load_trajectory, "trajectory", audit
    )

    bad_attempts: set[str] = set()
    bad_receipts: set[str] = set()
    for attempt in attempts:
        if attempt.attempt_id != compute_attempt_id(attempt):
            bad_attempts.add(attempt.attempt_id)
            audit.add("ATTEMPT_ID_MISMATCH", "attempt", attempt.attempt_id, "content hash mismatch")
    for receipt in receipts:
        if receipt.receipt_id != compute_receipt_id(receipt):
            bad_receipts.add(receipt.receipt_id)
            audit.add("RECEIPT_ID_MISMATCH", "receipt", receipt.receipt_id, "content hash mismatch")
    for trajectory in trajectories:
        if trajectory.trajectory_id != compute_trajectory_id(trajectory):
            audit.add(
                "TRAJECTORY_ID_MISMATCH",
                "trajectory",
                trajectory.trajectory_id,
                "content hash mismatch",
            )

    def in_scope(pid: str) -> bool:
        return problem_id is None or pid == problem_id

    problems_by_id = {p.problem_id: p for p in problems}
    attempts_by_id = {a.attempt_id: a for a in attempts}
    receipts_by_id = {r.receipt_id: r for r in receipts}
    if problem_id is not None and problem_id not in problems_by_id:
        audit.add("PROBLEM_MISSING", "problem", problem_id, "requested problem is not stored")

    for attempt in attempts:
        if in_scope(attempt.problem_id) and attempt.problem_id not in problems_by_id:
            bad_attempts.add(attempt.attempt_id)
            audit.add(
                "ATTEMPT_UNKNOWN_PROBLEM",
                "attempt",
                attempt.attempt_id,
                f"problem {attempt.problem_id!r} is not stored",
            )

    for receipt in receipts:
        if not in_scope(receipt.problem_id):
            continue
        rid = receipt.receipt_id
        attempt = attempts_by_id.get(receipt.attempt_id)
        if attempt is None:
            bad_receipts.add(rid)
            audit.add("RECEIPT_ORPHAN", "receipt", rid, "references a missing attempt")
        else:
            if attempt.problem_id != receipt.problem_id:
                bad_receipts.add(rid)
                audit.add(
                    "RECEIPT_PROBLEM_MISMATCH",
                    "receipt",
                    rid,
                    f"attempt problem {attempt.problem_id!r} != {receipt.problem_id!r}",
                )
            if attempt.base_sha != receipt.replayed_from_base_sha:
                bad_receipts.add(rid)
                audit.add("RECEIPT_BASE_MISMATCH", "receipt", rid, "replayed from a different base")
            if attempt.attempt_id in bad_attempts:
                bad_receipts.add(rid)
            problem = problems_by_id.get(receipt.problem_id)
            if problem is not None and not receipt_binding_matches(receipt, problem, attempt):
                bad_receipts.add(rid)
                audit.add(
                    "RECEIPT_BINDING_MISMATCH",
                    "receipt",
                    rid,
                    "is for another base, patch or command",
                )
        if receipt.problem_id not in problems_by_id:
            bad_receipts.add(rid)
            audit.add("RECEIPT_UNKNOWN_PROBLEM", "receipt", rid, "problem is not stored")
        ceiling = max_evidence_level(
            receipt.verdict, receipt.sandbox_kind, receipt.security_acceptance
        )
        if receipt.evidence_level > ceiling:
            bad_receipts.add(rid)
            audit.add(
                "EVIDENCE_LEVEL_EXCEEDS_CEILING",
                "receipt",
                rid,
                f"{receipt.verdict.value} on {receipt.sandbox_kind.value} "
                f"(security_acceptance={receipt.security_acceptance}) claims "
                f"{receipt.evidence_level.name}, ceiling {ceiling.name}",
            )
        if not receipt_supported_by(receipt, trusted_pubkeys):
            bad_receipts.add(rid)
            audit.add(
                "EVIDENCE_UNSUPPORTED",
                "receipt",
                rid,
                f"{receipt.evidence_level.name} claim has no valid, trusted Witness signature and proof",
            )

    for trajectory in trajectories:
        if not in_scope(trajectory.problem_id) or trajectory.receipt_id is None:
            continue
        bound = receipts_by_id.get(trajectory.receipt_id)
        if bound is None or bound.attempt_id != trajectory.attempt_id:
            audit.add(
                "TRAJECTORY_RECEIPT_MISMATCH",
                "trajectory",
                trajectory.trajectory_id,
                "receipt_id is missing or bound to a different attempt",
            )

    checked = sorted(pid for pid in problems_by_id if in_scope(pid))
    snapshots: list[FrontierSnapshot] = []
    for pid in checked:
        problem = problems_by_id[pid]
        scoped_attempts = [a for a in attempts if a.problem_id == pid]
        scoped_receipts = [r for r in receipts if r.problem_id == pid]
        good_attempts = [a for a in scoped_attempts if a.attempt_id not in bad_attempts]
        good_receipts = [r for r in scoped_receipts if r.receipt_id not in bad_receipts]
        try:
            validate_lineage(good_attempts)
        except LedgerError as exc:
            audit.add("LINEAGE_INVALID", "problem", pid, type(exc).__name__ + ": " + str(exc))
        snapshot = _check_frontier(
            problem,
            good_attempts,
            good_receipts,
            scoped_attempts,
            scoped_receipts,
            (expected_frontiers or {}).get(pid),
            audit,
        )
        if snapshot is not None:
            snapshots.append(snapshot)

    return InvariantReport(
        violations=tuple(audit.violations),
        problems_checked=tuple(checked),
        attempts_checked=len(attempts),
        receipts_checked=len(receipts),
        trajectories_checked=len(trajectories),
        frontiers=tuple(snapshots),
    )
