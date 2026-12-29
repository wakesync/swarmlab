"""Offline Witness frontier triage. Never route work based on these observations.

Supply one complete problem history from a trusted ledger. The existing distill
triage writer labels PASS, not frontier advances; there is no frontier-triage
writer at 0801e14. Replay the ledger instead. Only patch shape is visible at
prediction time. Log outside corpus directories: provenance is not universally
policed by trace ingestion. The evaluation is descriptive, not an activation gate.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import math
import os
import stat
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Literal, Self, final

from pydantic import BaseModel, ConfigDict, Field, model_validator

from swarmlab.contracts.frontier import compute_frontier, receipt_replay_key
from swarmlab.contracts.invariants import TrustedPubkeys, receipt_binding_matches
from swarmlab.contracts.ledger import validate_lineage
from swarmlab.contracts.models import (
    Attempt,
    EvidenceLevel,
    ProblemSpec,
    SandboxKind,
    Verdict,
    VerificationReceipt,
    receipt_evidence_supported,
)
from swarmlab.rlvr._secret_guard import refuse_symlinks_in_path

_LOGGER = logging.getLogger(__name__)
_FLOOR = 60
_EVIDENCE = EvidenceLevel.LIMITED
_MAX_ROWS = 50_000
_MAX_PATCH = 2**21
_TAG = "closed_model_non_gym"
_RIGHTS = "closed_frontier_quarantined"
type _Row = tuple[tuple[float, ...], bool]
type _Coefficient = Annotated[float, Field(ge=-100, le=100)]
type _Probability = Annotated[float, Field(ge=0, le=1)]


def _features(attempt: Attempt) -> tuple[float, ...]:
    patch = attempt.patch_diff
    if len(patch) > _MAX_PATCH or len(patch.encode()) > _MAX_PATCH:
        raise ValueError("oversized patch")
    # Same two patch counters as distill.triage_example. Ledger attempts do
    # not supply authenticated pre-Witness chat, tools or local screen data.
    lines = patch.splitlines()
    changed = sum(
        line.startswith(("+", "-")) and not line.startswith(("+++ ", "--- ")) for line in lines
    )
    files = sum(line.startswith("diff --git ") for line in lines) or sum(
        line.startswith("+++ ") for line in lines
    )
    return (1.0, math.log1p(changed) / 5, math.log1p(files) / 5)


def _sigmoid(z: float) -> float:
    if not math.isfinite(z):
        raise ValueError("nonfinite logit")
    tail = math.exp(-abs(z))
    return (1 if z >= 0 else tail) / (1 + tail)


def _solve(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Eliminate the small positive-definite penalized Hessian in place."""
    size = len(rhs)
    for i in range(size):
        pivot = matrix[i][i]
        if not math.isfinite(pivot) or pivot <= 0:
            raise ArithmeticError("singular logistic Hessian")
        for j in range(i + 1, size):
            factor = matrix[j][i] / pivot
            for k in range(i + 1, size):
                matrix[j][k] -= factor * matrix[i][k]
            rhs[j] -= factor * rhs[i]
    for i in reversed(range(size)):
        rhs[i] = (rhs[i] - math.sumprod(matrix[i][i + 1 :], rhs[i + 1 :])) / matrix[i][i]
    return rhs


def _logistic(rows: list[_Row]) -> tuple[float, ...]:
    """Damped Newton on mean log loss plus 0.01/2 times squared slopes."""
    size = len(rows[0][0])
    weights = [0.0] * size
    penalty = 0.01 * len(rows)
    for _ in range(64):
        gradient = [0.0] * size
        hessian = [[0.0] * size for _ in range(size)]
        for x, y in rows:
            p = _sigmoid(math.sumprod(weights, x))
            for i, v in enumerate(x):
                gradient[i] += (p - y) * v
                scale = p * (1 - p) * v
                for j, u in enumerate(x):
                    hessian[i][j] += scale * u
        for i in range(1, size):
            gradient[i] += penalty * weights[i]
            hessian[i][i] += penalty
        step = _solve(hessian, gradient)
        if max(map(abs, step)) < 1e-9:
            return tuple(weights)
        # Bound the change in any logit, including clipped calibration inputs.
        damping = 2 / max(2.0, max(abs(math.sumprod(step, x)) for x, _ in rows))
        for i, delta in enumerate(step):
            weights[i] -= damping * delta
    raise ArithmeticError("logistic fit did not converge")


def _platt_input(weights: tuple[float, ...], x: tuple[float, ...]) -> tuple[float, float]:
    # Bound leverage and the gradient step on the calibration partition.
    return (1.0, max(-4.0, min(4.0, math.sumprod(weights, x))))


class _Strict(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid", allow_inf_nan=False)


class ReliabilityBin(_Strict):
    index: int = Field(ge=0, le=9)
    count: int = Field(ge=1, le=_MAX_ROWS)
    mean_probability: _Probability
    observed_rate: _Probability


class _Fit(_Strict):
    weights: tuple[_Coefficient, _Coefficient, _Coefficient]
    platt: tuple[_Coefficient, _Coefficient]
    threshold: _Probability
    brier: _Probability
    reliability: tuple[ReliabilityBin, ...] = Field(min_length=1, max_length=10)


class TimeEvaluation(_Strict):
    count: int = Field(ge=1, le=_MAX_ROWS)
    positives: int = Field(ge=0, le=_MAX_ROWS)
    shared_lineage_rows: int = Field(ge=0, le=_MAX_ROWS)
    shared_lineage_positives: int = Field(ge=0, le=_MAX_ROWS)
    misses: int = Field(ge=0, le=_MAX_ROWS)
    miss_upper_95: _Probability
    auroc: _Probability | None
    score_kind: Literal["logistic", "platt"]
    training_threshold: _Probability


def _predict(weights: tuple[float, ...], platt: tuple[float, ...], x: tuple[float, ...]) -> float:
    return _sigmoid(math.sumprod(platt, _platt_input(weights, x)))


def miss_upper_95(misses: int, positives: int) -> float:
    """One-sided Clopper-Pearson bound under independent binomial sampling.

    Invert P(X <= misses) = .05. No observed positives gives no constraint.
    This is not a guarantee for correlated lineages or distribution shift.
    """
    if (
        type(misses) is not int
        or type(positives) is not int
        or not 0 <= misses <= positives <= _MAX_ROWS
    ):
        raise ValueError("invalid miss counts")
    if misses == positives:
        return 1.0
    if misses == 0:
        return -math.expm1(math.log(0.05) / positives)
    k, n = misses, positives
    log_choose = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    low, high = k / n, 1.0
    for _ in range(55):
        p = (low + high) / 2
        # Sum from k downwards. Since p >= k/n these terms never grow.
        mass = math.exp(log_choose + k * math.log(p) + (n - k) * math.log1p(-p))
        cdf = mass
        for i in range(k, 0, -1):
            mass *= i / (n - i + 1) * (1 - p) / p
            if cdf + mass == cdf:
                break
            cdf += mass
        if cdf > 0.05:
            low = p
        else:
            high = p
    return high


def _auc(scores: list[tuple[float, bool]]) -> float | None:
    # Mann-Whitney statistic with half credit for equal scores.
    groups: dict[float, list[bool]] = {}
    for p, y in scores:
        groups.setdefault(p, []).append(y)
    wins = 0.0
    negatives = 0
    for _, labels in sorted(groups.items()):
        pos = sum(labels)
        neg = len(labels) - pos
        wins += pos * (negatives + neg / 2)
        negatives += neg
    pairs = negatives * (len(scores) - negatives)
    return wins / pairs if pairs else None


def _lineages(by_id: dict[str, Attempt], ids: list[str]) -> list[str]:
    """Assign complete ancestry trees, including non-passing intermediates."""
    roots: dict[str, str] = {}
    for aid in ids:
        node = aid
        path: list[str] = []
        while node not in roots:
            parent = by_id[node].parent_attempt_id
            if parent is None:
                break
            path.append(node)
            node = parent
        root = roots.get(node, node)
        roots[node] = root
        for child in path:
            roots[child] = root
    return [roots[aid] for aid in ids]


def _fold_ids(roots: list[str]) -> list[int]:
    folds = {root: i % 5 for i, root in enumerate(sorted(set(roots)))}
    return [folds[root] for root in roots]


def _supported(rows: list[_Row], minimum: int) -> bool:
    positives = sum(y for _, y in rows)
    return min(positives, len(rows) - positives) >= minimum


def _grouped_auc(rows: list[_Row], folds: list[int]) -> float | None:
    """Pool out-of-fold logistic predictions. Never drop a degenerate fold."""
    scores: list[tuple[float, bool]] = []
    for fold in sorted(set(folds)):
        train = [row for row, f in zip(rows, folds, strict=True) if f != fold]
        if not _supported(train, 1):
            return None
        weights = _logistic(train)
        scores.extend(
            (_sigmoid(math.sumprod(weights, x)), y)
            for (x, y), f in zip(rows, folds, strict=True)
            if f == fold
        )
    return _auc(scores)


def _threshold(positive_scores: list[float]) -> float:
    # Largest inclusive threshold retaining at least 95% of training advances.
    return sorted(positive_scores)[len(positive_scores) // 20]


def _evaluate(
    rows: list[_Row], passes: list[VerificationReceipt], roots: list[str]
) -> tuple[TimeEvaluation | None, _Fit | None]:
    b = 7 * len(rows) // 10
    a = 7 * b // 10

    def tied(i: int) -> bool:
        return receipt_replay_key(passes[i - 1])[0] == receipt_replay_key(passes[i])[0]

    if not _supported(rows[:b], 1) or tied(b):
        return None, None
    # The outer test is never used for fitting or threshold selection. With
    # sparse training data still measure raw logistic ranking and misses.
    calibrated = _supported(rows[:a], 10) and _supported(rows[a:b], 10) and not tied(a)
    weights = _logistic(rows[:a] if calibrated else rows[:b])
    platt = _logistic([(_platt_input(weights, x), y) for x, y in rows[a:b]]) if calibrated else None

    def score(x: tuple[float, ...]) -> float:
        return _predict(weights, platt, x) if platt else _sigmoid(math.sumprod(weights, x))

    threshold = _threshold([score(x) for x, y in rows[:b] if y])
    test = [(score(x), y) for x, y in rows[b:]]
    positives = sum(y for _, y in test)
    misses = sum(y and p < threshold for p, y in test)
    seen = set(roots[:b])
    shared = [y for root, (_, y) in zip(roots[b:], test, strict=True) if root in seen]
    report = TimeEvaluation(
        shared_lineage_rows=len(shared),
        shared_lineage_positives=sum(shared),
        count=len(test),
        positives=positives,
        misses=misses,
        miss_upper_95=miss_upper_95(misses, positives),
        auroc=_auc(test),
        score_kind="platt" if calibrated else "logistic",
        training_threshold=threshold,
    )
    if platt is None:
        return report, None
    groups: dict[int, list[tuple[float, bool]]] = {}
    squared = 0.0
    for p, y in test:
        squared += (p - y) ** 2
        groups.setdefault(min(9, int(p * 10)), []).append((p, y))
    bins = tuple(
        ReliabilityBin(
            index=i,
            count=len(group),
            mean_probability=math.fsum(p for p, _ in group) / len(group),
            observed_rate=sum(y for _, y in group) / len(group),
        )
        for i, group in sorted(groups.items())
    )
    return report, _Fit(
        weights=(weights[0], weights[1], weights[2]),
        platt=(platt[0], platt[1]),
        threshold=threshold,
        brier=squared / len(test),
        reliability=bins,
    )


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@final
class ShadowTriageScorer(_Strict):
    """Fit from verified PASSes only. Calibration diagnostics use the last 30%.

    A fitted calibrator is not a guarantee of quality. `None` means insufficient
    support; in this case no probability or directional advice is published.
    """

    provenance: Literal["closed_model_non_gym"]
    rights_class: Literal["closed_frontier_quarantined"]
    artifact_schema: Literal["shadow-frontier-v1"]
    problem_digest: str = Field(pattern="^[a-f0-9]{64}$")
    evidence_floor: Literal[EvidenceLevel.LIMITED]
    excluded_pass_attempts: int = Field(ge=0, le=_MAX_ROWS)
    min_frontier_positives: int = Field(ge=_FLOOR)
    frontier_positives: int = Field(ge=0, le=_MAX_ROWS)
    passing_attempts: int = Field(ge=0, le=_MAX_ROWS)
    receipts_seen: int = Field(ge=0, le=_MAX_ROWS)
    grouped_cv_auroc: _Probability | None
    time_split: TimeEvaluation | None
    calibration: _Fit | None

    @property
    def status(self) -> Literal["insufficient_data", "reconsider"]:
        return (
            "reconsider"
            if self.frontier_positives >= max(_FLOOR, self.min_frontier_positives)
            else "insufficient_data"
        )

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if (
            not self.frontier_positives
            <= self.passing_attempts
            <= self.receipts_seen - self.excluded_pass_attempts
        ):
            raise ValueError("inconsistent counts")
        report = self.time_split
        if report is not None and (
            report.count != self.passing_attempts - 7 * self.passing_attempts // 10
            or not report.misses <= report.positives <= min(report.count, self.frontier_positives)
            or not report.shared_lineage_positives
            <= min(report.positives, report.shared_lineage_rows)
            or report.shared_lineage_rows - report.shared_lineage_positives
            > report.count - report.positives
            or report.miss_upper_95 != miss_upper_95(report.misses, report.positives)
        ):
            raise ValueError("inconsistent time evaluation")
        if self.calibration is not None:
            if self.frontier_positives < self.min_frontier_positives:
                raise ValueError("insufficient frontier positives")
            if (
                report is None
                or report.score_kind != "platt"
                or report.training_threshold != self.calibration.threshold
                or sum(b.count for b in self.calibration.reliability) != report.count
            ):
                raise ValueError("inconsistent evaluation size")
        return self

    @classmethod
    def fit(
        cls,
        problem: ProblemSpec,
        attempts: Sequence[Attempt],
        receipts: Sequence[VerificationReceipt],
        *,
        min_frontier_positives: int = _FLOOR,
        trusted_pubkeys: TrustedPubkeys | None = None,
    ) -> Self:
        """Fit on eligible receipts only. ``trusted_pubkeys`` pins the Witness keys."""
        if type(min_frontier_positives) is not int or min_frontier_positives < _FLOOR:
            raise ValueError("min_frontier_positives must be >= 60")
        if max(len(attempts), len(receipts)) > _MAX_ROWS:
            raise ValueError("oversized history")
        by_id = {a.attempt_id: a for a in attempts}
        if any(a.problem_id != problem.problem_id for a in attempts):
            raise ValueError("mixed problem history")
        for r in receipts:
            if r.problem_id != problem.problem_id or r.attempt_id not in by_id:
                raise ValueError("unmatched receipt")
            if r.metric_value is not None and not math.isfinite(r.metric_value):
                raise ValueError("nonfinite metric")
        validate_lineage(attempts)
        # As in live_agent.is_eligible_receipt, and bound to the attempt that each receipt names.
        # The rest still count as excluded passes.
        supported = [
            r
            for r in receipts
            if r.sandbox_kind is SandboxKind.OPENSWARM_FIRECRACKER
            and receipt_binding_matches(r, problem, by_id[r.attempt_id])
            and receipt_evidence_supported(r, trusted_pubkeys=trusted_pubkeys)
        ]
        snapshot = compute_frontier(
            problem,
            attempts,
            supported,
            require_security_acceptance=True,
            min_evidence_level=_EVIDENCE,
        )
        advanced = {entry.attempt_id for entry in snapshot.frontier_history}
        first: dict[str, VerificationReceipt] = {}
        for r in sorted(supported, key=receipt_replay_key):
            if (
                r.verdict is Verdict.PASS
                and r.security_acceptance
                and r.evidence_level >= _EVIDENCE
                and r.metric_value is not None
            ):
                first.setdefault(r.attempt_id, r)
        rows = [(_features(by_id[aid]), aid in advanced) for aid in first]
        roots = _lineages(by_id, list(first))
        time_split, calibration = _evaluate(rows, list(first.values()), roots)
        grouped_auc = _grouped_auc(rows, _fold_ids(roots))
        passed = {r.attempt_id for r in receipts if r.verdict is Verdict.PASS}
        return cls(
            provenance=_TAG,
            rights_class=_RIGHTS,
            artifact_schema="shadow-frontier-v1",
            problem_digest=_digest(problem.problem_id),
            evidence_floor=_EVIDENCE,
            excluded_pass_attempts=len(passed) - len(first),
            min_frontier_positives=min_frontier_positives,
            frontier_positives=len(advanced),
            passing_attempts=len(first),
            receipts_seen=len(receipts),
            grouped_cv_auroc=grouped_auc,
            time_split=time_split,
            calibration=calibration if len(advanced) >= min_frontier_positives else None,
        )

    def save(self, path: Path) -> None:
        refuse_symlinks_in_path(path)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            tmp = Path(handle.name)
            try:
                handle.write(self.model_dump_json().encode())
                handle.flush()
                os.fsync(handle.fileno())
                os.replace(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: Path) -> Self:
        """Validate structure, not authenticity: unsigned, self-consistent edits load."""
        refuse_symlinks_in_path(path)
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as handle:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError("expected regular model file")
            raw = handle.read(16385)
            if len(raw) > 16384:
                raise ValueError("oversized model")
        model = cls.model_validate_json(raw)
        if model.model_dump_json().encode() != raw:
            raise ValueError("noncanonical or duplicate model fields")
        return model

    def log_shadow(self, attempt: Attempt, path: Path, *, active_discard: bool = False) -> None:
        """Record a counterfactual only. No decision is returned to the caller."""
        below_floor = self.frontier_positives < max(_FLOOR, self.min_frontier_positives)
        if active_discard is not False:
            if below_floor:
                raise ValueError("below frontier positive floor")
            raise ValueError("shadow only: active discarding is not supported")
        if _digest(attempt.problem_id) != self.problem_digest:
            raise ValueError("different problem")
        try:
            x = _features(attempt)
            candidate_id = _digest(attempt.attempt_id)
        except ValueError:
            _LOGGER.warning("Shadow observation unavailable: invalid or oversized input")
            return
        fit = None if below_floor else self.calibration
        p = _predict(fit.weights, fit.platt, x) if fit else None
        row = dict(
            provenance=_TAG,
            rights_class=_RIGHTS,
            schema=self.artifact_schema,
            mode="shadow",
            candidate_id=candidate_id,
            model_digest=_digest(self.model_dump_json()),
            status=self.status,
            probability=p,
            threshold=fit.threshold if fit else None,
            calibrated=p is not None,
            recommendation="abstain"
            if p is None or fit is None
            else ("likely_improvement" if p >= fit.threshold else "unlikely_improvement"),
            discarded=False,
        )
        try:
            _append(path, (json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode())
        except (OSError, ValueError):
            _LOGGER.warning("Shadow observation not written: check log access and JSONL tail")


def _append(path: Path, data: bytes) -> None:
    refuse_symlinks_in_path(path)
    flags = os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK
    fd = os.open(path, flags, 0o600)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("expected regular log file")
        # A stalled observer must not indefinitely delay the Witness.
        deadline = time.monotonic() + 1.0
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise
                time.sleep(min(0.01, remaining))
        size = os.fstat(fd).st_size
        if size and os.pread(fd, 1, size - 1) != b"\n":
            raise ValueError("incomplete JSONL tail")
        if os.write(fd, data) != len(data):
            os.ftruncate(fd, size)
            raise OSError("short JSONL write")
    finally:
        os.close(fd)
