"""Render an external-safe scorecard for the three Phase 2 Yukon frontier packs.

Input is one or more artifact directories, each holding exactly::

    run.json        FrontierEvalRun written by the Phase 2 frontier eval harness
    registry.json   output of ``run_frontier_eval.py verify-packs --json`` for that run
    ledger.jsonl    one {"kind": ..., "record": ...} per line, where kind is problems,
                    attempts or receipts: every receipt the run refers to, and no other
    fp2.jsonl       optional FlashProve 2 receipts and attempts, in the same format

Every figure is recomputed from the per-attempt records and the signed receipts. The
totals inside ``run.json`` are only compared with the recomputed ones. The caller supplies
the trusted pack pins, because telemetry may not import the problem packs.

Figures are exact ratios of the numbers as decoded from JSON. A number that was rounded to
an IEEE-754 double before or during decoding stays rounded: exactness starts after that.

Verdicts:

- ``REFUSED``: tampering, a provenance failure or a wrong total. Nothing is published.
- ``INCOMPLETE``: a required track, a receipt that a run refers to, or the attempt record
  behind a receipt is missing. A receipt without its attempt is never counted or ranked.
- ``PUBLISHABLE``: everything checked. This is not permission to submit anywhere.

A verified attempt must name its receipt's evidence level (``limited``, ``replicated`` or
``verified_oracle``). The harness default, ``offline_callback``, is refused.
"""

from __future__ import annotations

import hashlib
import html
import json
import math
import re
import shlex
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from fractions import Fraction
from pathlib import Path
from typing import Annotated, Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from swarmlab.contracts import (
    Attempt,
    EvidenceLevel,
    MetricDirection,
    ProblemSpec,
    Verdict,
    VerificationReceipt,
    canonical_sha256,
    sha256_text,
)
from swarmlab.contracts.models import verify_receipt_signature
from swarmlab.contracts.secret_guard import detect_credential
from swarmlab.telemetry.phase1_packager import (
    EXIT_INCOMPLETE,
    EXIT_OK,
    EXIT_REFUSED,
    MAX_JSON_BYTES,
    MAX_LEDGER_BYTES,
    MAX_RECORDS,
    Ledger,
    Object,
    PackagerError,
    RefusedError,
    _check_output,  # pyright: ignore[reportPrivateUsage]
    _directory,  # pyright: ignore[reportPrivateUsage]
    _entries,  # pyright: ignore[reportPrivateUsage]
    _firewall,  # pyright: ignore[reportPrivateUsage]
    _read,  # pyright: ignore[reportPrivateUsage]
    publish,
    strict_object,
)

SCHEMA = "swarmlab-frontier-scorecard/v1"
MANIFEST_SCHEMA = "swarmlab-frontier-scorecard-manifest/v1"
MANIFEST = "scorecard_manifest.json"
PACK_IDS = ("yukon-commit-golf", "yukon-proximity-prize", "yukon-consensus-fast")
MAX_BUNDLES = 32
_FILES = frozenset({"run.json", "registry.json", "ledger.jsonl", "fp2.jsonl"})
_REGISTRY_DOMAIN = "swarmlab:frontier-pack-registry:v1"
_DIGESTS = ("lock_sha256", "manifest_sha256", "wrapper_or_bench_sha256")
_BUDGET_EPS = 1e-12  # The tolerance the harness uses when it enforces a budget.

_HEX64 = re.compile(r"[0-9a-f]{64}")
_DEV = re.compile(r"dev[ _-]?only|synthetic|dry[ _-]?run|offline[ _-]?callback", re.IGNORECASE)
_HOST = re.compile(
    r"robot-swarm|localhost|\bnode[-_]?\d|\.(?:internal|local|lan|ts\.net)\b", re.IGNORECASE
)
_PATCH = re.compile(r"diff --git|^@@ |^(?:\+\+\+|---) [ab]/|\\n@@ ", re.MULTILINE)

LIMITS = (
    "Witness signatures cover each measurement. They do not cover spend, wall time or attempt counts, which come from the run log.",
    "Baselines are the values pinned in each pack. They are upstream claims that SwarmLab has not measured.",
    "yukon-consensus-fast has no pinned baseline, so it has no gain or ratio. Its improvements are counted from the first verified score.",
    "Commit golf is ranked by prover cycles times proof bytes on every track, including those that upstream judges as a Pareto front.",
    "A gain in proximity-prize bits is not a speedup. Ratios should not be compared between packs.",
    "Each score comes from the pinned local verifier. It is not a ranked result from the upstream service.",
    "PUBLISHABLE means the evidence checks passed. Submitting to an upstream challenge still needs human approval.",
)


# Trusted pins --------------------------------------------------------------


@dataclass(frozen=True)
class TrackPin:
    """The trusted definition of one track, taken from the local problem pack."""

    pack_id: str
    track: str
    problem: ProblemSpec
    required: bool
    baseline_proof_bytes: int | None = None
    baseline_prover_cycles: int | None = None


@dataclass(frozen=True)
class Pins:
    registry: Object
    tracks: tuple[TrackPin, ...]
    fp2: Mapping[str, ProblemSpec]


# Run log schema, mirroring FrontierEvalRun ----------------------------------

type _Id = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")]
type _Amount = Annotated[float, Field(ge=0)]


class _Strict(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid", allow_inf_nan=False)


class _Budget(_Strict):
    max_attempts: int = Field(ge=1)
    max_cost_usd: float = Field(gt=0)
    max_wall_seconds: float = Field(gt=0)


class _Arm(_Strict):
    arm_id: _Id
    label: str
    metadata: dict[str, str | int | float | bool]


class _Target(_Strict):
    pack_id: _Id
    track_or_task: _Id
    direction: MetricDirection
    metric_key: _Id
    baseline_metric: float | None
    split: str
    never_train: bool


class _Point(_Strict):
    attempt_index: int
    candidate_id: str
    verified: bool
    metric_value: float | None
    attempt_cost_usd: _Amount
    attempt_wall_seconds: _Amount
    cumulative_cost_usd: _Amount
    cumulative_wall_seconds: _Amount
    best_verified_metric: float | None
    is_improvement: bool
    incremental_log_improvement: _Amount
    cumulative_log_improvement: _Amount
    receipt_id: str | None
    failure_reason: str | None
    evidence_level: str


class _Result(_Target):
    arm_id: _Id
    budget: _Budget
    effective_baseline: float | None
    best_verified_metric: float | None
    attempts_executed: int
    attempts_rejected_budget: int = Field(ge=0, le=1)
    verified_attempts: int
    improvement_count: int
    total_cost_usd: _Amount
    total_wall_seconds: _Amount
    rejected_cost_usd: _Amount
    rejected_wall_seconds: _Amount
    cumulative_log_improvement: _Amount
    cost_per_verified_improvement: float | None
    cost_per_unit_log_improvement: float | None
    calls_to_first_improvement: int | None
    time_to_first_improvement_seconds: float | None
    cost_to_first_improvement_usd: float | None
    stop_reason: Literal["max_attempts", "max_cost_usd", "max_wall_seconds", "solver_stopped"]
    anytime_trajectory: tuple[_Point, ...]


class _Run(_Strict):
    kind: Literal["swarmlab.frontier_eval_run.v1"]
    schema_version: Literal[1]
    run_id: _Id
    registry_sha256: str
    arms: tuple[_Arm, ...] = Field(min_length=1)
    targets: tuple[_Target, ...] = Field(min_length=1)
    budgets: dict[str, _Budget]
    results: tuple[_Result, ...]


# Reading -------------------------------------------------------------------


@dataclass(frozen=True)
class _Bundle:
    run: _Run
    registry: Object
    ledger: Ledger
    fp2: Ledger
    digests: dict[str, str]


def _ledger(data: bytes | None, role: str) -> Ledger:
    ledger = Ledger()
    rows = data.removesuffix(b"\n").split(b"\n") if data else []
    if len(rows) > MAX_RECORDS:
        raise PackagerError(f"{role}: too many records")
    for row in rows:
        entry = strict_object(row, role)
        record = entry.get("record")
        if entry.keys() != {"kind", "record"} or not isinstance(record, dict):
            raise PackagerError(f"{role}: expected kind and record")
        ledger.add(entry["kind"], cast(Object, record), role)
    return ledger


def _load(path: Path) -> _Bundle:
    with _directory(path, "bundle") as fd:
        if _entries(fd, "bundle") - _FILES:
            raise PackagerError("bundle: unexpected entry")
        found = {
            name: _read(
                fd,
                name,
                MAX_LEDGER_BYTES if name.endswith(".jsonl") else MAX_JSON_BYTES,
                f"bundle {name}",
            )
            for name in sorted(_FILES)
        }
    run, registry = found["run.json"], found["registry.json"]
    if run is None or registry is None:
        raise PackagerError("bundle: missing run.json or registry.json")
    decoded = strict_object(run, "bundle run.json")
    try:
        parsed = _Run.model_validate_json(json.dumps(decoded))
    except (ValueError, RecursionError):
        raise RefusedError("bundle run.json: not a valid frontier eval run") from None
    return _Bundle(
        run=parsed,
        registry=strict_object(registry, "bundle registry.json"),
        ledger=_ledger(found["ledger.jsonl"], "bundle ledger.jsonl"),
        fp2=_ledger(found["fp2.jsonl"], "bundle fp2.jsonl"),
        digests={k: hashlib.sha256(v).hexdigest() for k, v in found.items() if v is not None},
    )


# Scorecard -----------------------------------------------------------------


@dataclass(frozen=True, order=True)
class Finding:
    """One problem. ``where`` only ever holds pinned names and numbers."""

    where: str
    code: str


@dataclass(frozen=True)
class Row:
    """One arm on one track. A positive gain and a ratio above one are improvements."""

    pack_id: str
    track: str
    arm: str
    direction: str
    metric_key: str
    rank: int | None
    baseline_metric: Fraction | None
    best_metric: Fraction | None
    gain_over_baseline: Fraction | None
    improvement_ratio: Fraction | None
    proof_byte_reduction_ratio: Fraction | None
    prover_cycle_speedup_ratio: Fraction | None
    attempts: int
    verified_attempts: int
    verified_pass_rate: Fraction | None
    verified_improvements: int
    spend_usd: Fraction
    verified_improvements_per_usd: Fraction | None
    gain_per_usd: Fraction | None
    best_receipt_id: str | None


@dataclass(frozen=True)
class PackTotal:
    pack_id: str
    tracks_verified: int
    attempts: int
    verified_attempts: int
    verified_pass_rate: Fraction | None
    verified_improvements: int
    spend_usd: Fraction
    verified_improvements_per_usd: Fraction | None


@dataclass(frozen=True)
class Fp2Row:
    problem_id: str
    direction: str
    metric_key: str
    best_metric: Fraction
    verified_receipts: int
    best_receipt_id: str


@dataclass(frozen=True)
class Scorecard:
    schema: str
    verdict: str
    findings: tuple[Finding, ...]
    missing: tuple[Finding, ...]
    rows: tuple[Row, ...]
    packs: tuple[PackTotal, ...]
    fp2: tuple[Fp2Row, ...]
    pack_locks: dict[str, dict[str, object]]
    witness_signers: tuple[str, ...]
    inputs: tuple[dict[str, str], ...]
    limits: tuple[str, ...]

    @property
    def exit_code(self) -> int:
        return {"PUBLISHABLE": EXIT_OK, "INCOMPLETE": EXIT_INCOMPLETE}.get(
            self.verdict, EXIT_REFUSED
        )


def _exact(value: float) -> Fraction:
    """The shortest decimal that decodes to this number, not its binary expansion."""
    return Fraction(repr(value))


def _golf_parts(receipt: VerificationReceipt) -> tuple[Fraction, Fraction] | None:
    """Proof bytes and prover cycles, if both are positive and multiply to the metric."""
    size, cycles = (receipt.metrics.get(key) for key in ("proof_bytes", "prover_cycles"))
    if size is None or cycles is None or receipt.metric_value is None:
        return None
    if size <= 0 or cycles <= 0:
        return None
    parts = _exact(size), _exact(cycles)
    return parts if parts[0] * parts[1] == _exact(receipt.metric_value) else None


def _ratio(top: Fraction | int | None, bottom: Fraction | int | None) -> Fraction | None:
    return None if top is None or not bottom else Fraction(top) / Fraction(bottom)


def _better(direction: MetricDirection, new: float, old: float) -> bool:
    return new < old if direction is MetricDirection.MINIMIZE else new > old


def _is_dev(metadata: Mapping[str, object], *names: str) -> bool:
    """Look for a development marker. A key such as ``synthetic`` may be set to false."""
    return any(_DEV.search(name) for name in names) or any(
        (_DEV.search(key) and str(value).lower() not in ("false", "0"))
        or (isinstance(value, str) and _DEV.search(value))
        for key, value in metadata.items()
    )


@dataclass
class _Audit:
    pins: Pins
    keys: tuple[str, ...]
    findings: set[Finding] = field(default_factory=set[Finding])
    missing: set[Finding] = field(default_factory=set[Finding])
    seen: set[tuple[str, str]] = field(default_factory=set[tuple[str, str]])
    signers: set[str] = field(default_factory=set[str])

    def refuse(self, where: str, code: str, bad: bool = True) -> None:
        if bad:
            self.findings.add(Finding(where, code))

    def check_registry(self, bundle: _Bundle, where: str) -> None:
        """The run must have used the pack locks, base commits and baselines pinned here."""
        packs, ids = bundle.registry.get("packs"), bundle.registry.get("pack_ids")
        trusted = cast(dict[str, Object], self.pins.registry["packs"])
        if not isinstance(packs, dict) or not isinstance(ids, list):
            return self.refuse(where, "registry_malformed")
        records, order = cast(Object, packs), cast(list[object], ids)
        if sorted(map(str, order)) != sorted(records) or not records.keys() <= trusted.keys():
            return self.refuse(where, "registry_malformed")
        for pack_id, record in records.items():
            if not isinstance(record, dict):
                return self.refuse(where, "registry_malformed")
            found, pinned = cast(Object, record), trusted[pack_id]
            for key in sorted(pinned.keys() | found.keys()):
                if found.get(key) != pinned.get(key):
                    code = {"lock_sha256": "lock_drift", "pinned_base_sha": "base_sha_drift"}
                    self.refuse(f"{where} {pack_id}", code.get(key, "pack_record_drift"))
        digest = canonical_sha256(
            [
                _REGISTRY_DOMAIN,
                order,
                {p: {k: cast(Object, r).get(k) for k in _DIGESTS} for p, r in records.items()},
            ]
        )
        claimed = (bundle.registry.get("registry_sha256"), bundle.run.registry_sha256)
        self.refuse(where, "registry_digest_mismatch", claimed != (digest, digest))
        used = {target.pack_id for target in bundle.run.targets}
        self.refuse(where, "pack_not_in_registry", not used <= records.keys())

    def check_problems(self, ledger: Ledger, specs: Iterable[ProblemSpec], where: str) -> None:
        pinned = {spec.problem_id: spec for spec in specs}
        for problem_id, problem in ledger.problems.items():
            self.refuse(where, "problem_spec_drift", pinned.get(problem_id) != problem)

    def check_receipt(
        self,
        receipt: VerificationReceipt,
        attempt: Attempt | None,
        problem: ProblemSpec,
        where: str,
        replicates: bool = False,
    ) -> None:
        """Check what holds for every receipt, whether it passed or not."""
        for kind, value in (
            ("receipt", receipt.receipt_id),
            ("attempt", None if replicates else receipt.attempt_id),
            ("nonce", receipt.request_nonce),
            ("run", receipt.run_id),
        ):
            if value is not None:
                self.refuse(where, f"reused_{kind}", (kind, value) in self.seen)
                self.seen.add((kind, value))
        self.refuse(where, "receipt_for_other_problem", receipt.problem_id != problem.problem_id)
        self.refuse(where, "base_sha_drift", receipt.replayed_from_base_sha != problem.base_sha)
        if attempt is None:
            self.missing.add(Finding(where, "attempt_record"))
        else:
            self.refuse(where, "base_sha_drift", attempt.base_sha != problem.base_sha)
            self.refuse(
                where, "attempt_for_other_problem", attempt.problem_id != problem.problem_id
            )
            self.refuse(where, "development_record", _is_dev(attempt.metadata))
        if receipt.signature_hex is not None:
            if not self.keys:
                self.refuse(where, "no_trusted_witness_key")
            elif verify_receipt_signature(
                receipt,
                trusted_pubkeys=self.keys,
                expected_patch_sha256=attempt and sha256_text(attempt.patch_diff),
                expected_command_sha256=sha256_text(shlex.join(problem.verifier.command)),
                require_signed=True,
            ):
                # Without the attempt, the signature is not bound to a known patch.
                if attempt is not None:
                    self.signers.add(cast(str, receipt.signer_pubkey_hex))
            else:
                self.refuse(where, "invalid_witness_signature")

    def check_pass(self, receipt: VerificationReceipt, problem: ProblemSpec, where: str) -> None:
        """Check what a receipt needs before its metric may be published."""
        self.refuse(where, "unsigned_receipt", receipt.signature_hex is None)
        self.refuse(
            where,
            "receipt_not_accepted",
            receipt.verdict is not Verdict.PASS
            or not receipt.security_acceptance
            or receipt.evidence_level < EvidenceLevel.LIMITED,
        )
        value = receipt.metric_value
        self.refuse(where, "invalid_metric", value is None or value <= 0)
        signed = receipt.metrics.get(problem.verifier.metric_key)
        self.refuse(
            where, "receipt_metric_mismatch", signed is None or signed != receipt.metric_value
        )


def _check_design(run: _Run, pins: dict[tuple[str, str], TrackPin], a: _Audit, where: str) -> bool:
    """Check that the run covers its declared arms and tracks exactly once."""
    before = len(a.findings)
    a.refuse(where, "development_record", _is_dev({}, run.run_id))
    for arm in run.arms:
        a.refuse(where, "development_record", _is_dev(arm.metadata, arm.arm_id, arm.label))
    arms = [arm.arm_id for arm in run.arms]
    targets = {(t.pack_id, t.track_or_task): t for t in run.targets}
    a.refuse(where, "duplicate_arm_or_track", len(set(arms)) != len(arms))
    a.refuse(where, "duplicate_arm_or_track", len(targets) != len(run.targets))
    a.refuse(where, "unsupported_track", not targets.keys() <= pins.keys())
    a.refuse(where, "budget_mismatch", {f"{p}:{t}" for p, t in targets} != run.budgets.keys())
    pairs = sorted((r.arm_id, r.pack_id, r.track_or_task) for r in run.results)
    a.refuse(
        where, "results_incomplete", pairs != sorted((x, *t) for x in set(arms) for t in targets)
    )
    if len(a.findings) != before:
        return False
    for item in (*run.targets, *run.results):
        pin = pins[item.pack_id, item.track_or_task]
        spec = pin.problem
        a.refuse(
            f"{where} {pin.pack_id} {pin.track}",
            "track_definition_drift",
            (item.direction, item.metric_key, item.baseline_metric, item.split, item.never_train)
            != (
                spec.verifier.direction,
                spec.verifier.metric_key,
                spec.baseline_metric,
                "eval",
                False,
            ),
        )
    for result in run.results:
        budget = run.budgets[f"{result.pack_id}:{result.track_or_task}"]
        a.refuse(where, "budget_mismatch", result.budget != budget)
    return len(a.findings) == before


def _replay(result: _Result, audit: _Audit, where: str) -> None:
    """Rebuild every total from the attempts, as the harness does, and compare.

    Costs, counts and metrics must match exactly. Sums of logarithms may differ in the last
    digits between math libraries, so they get a relative tolerance of 1e-12.
    """
    direction, budget = result.direction, result.budget
    anchor = current = result.baseline_metric
    best: float | None = None
    cost = wall = logs = 0.0
    verified = improvements = 0
    first: tuple[int | None, float | None, float | None] = (None, None, None)

    def same(name: str, claimed: float | None, actual: float | None, log: bool = False) -> None:
        equal = claimed == actual
        if log and claimed is not None and actual is not None:
            equal = math.isclose(claimed, actual, rel_tol=1e-12, abs_tol=1e-12)
        audit.refuse(where, f"discrepancy_{name}", not equal)

    def exhausted() -> tuple[bool, bool]:
        return (
            cost >= budget.max_cost_usd - _BUDGET_EPS,
            wall >= budget.max_wall_seconds - _BUDGET_EPS,
        )

    for index, point in enumerate(result.anytime_trajectory, 1):
        audit.refuse(where, "attempt_after_budget_exhausted", any(exhausted()))
        cost += point.attempt_cost_usd
        wall += point.attempt_wall_seconds
        gain, improved, value = 0.0, False, point.metric_value
        if point.verified:
            if value is None or value <= 0:
                return audit.refuse(where, "invalid_metric")
            verified += 1
            if best is None or _better(direction, value, best):
                best = value
            if current is None:
                anchor = current = value
            elif _better(direction, value, current):
                gain, improved = abs(math.log(value) - math.log(current)), True
                current = value
                improvements += 1
                logs += gain
                if improvements == 1:
                    first = (index, wall, cost)
        same("attempt_index", point.attempt_index, index)
        same("cumulative_cost_usd", point.cumulative_cost_usd, cost)
        same("cumulative_wall_seconds", point.cumulative_wall_seconds, wall)
        same("best_verified_metric", point.best_verified_metric, best)
        same("is_improvement", point.is_improvement, improved)
        same("incremental_log_improvement", point.incremental_log_improvement, gain, True)
        same("cumulative_log_improvement", point.cumulative_log_improvement, logs, True)
    spend = cost + result.rejected_cost_usd
    count = len(result.anytime_trajectory)
    same("attempts_executed", result.attempts_executed, count)
    same("verified_attempts", result.verified_attempts, verified)
    same("improvement_count", result.improvement_count, improvements)
    same("effective_baseline", result.effective_baseline, anchor)
    same("best_verified_metric", result.best_verified_metric, best)
    same("total_cost_usd", result.total_cost_usd, cost)
    same("total_wall_seconds", result.total_wall_seconds, wall)
    same("cumulative_log_improvement", result.cumulative_log_improvement, logs, True)
    per_improvement = spend / improvements if improvements else None
    same("cost_per_verified_improvement", result.cost_per_verified_improvement, per_improvement)
    per_log = spend / logs if logs else None
    same("cost_per_unit_log_improvement", result.cost_per_unit_log_improvement, per_log, True)
    same("calls_to_first_improvement", result.calls_to_first_improvement, first[0])
    same("time_to_first_improvement_seconds", result.time_to_first_improvement_seconds, first[1])
    same("cost_to_first_improvement_usd", result.cost_to_first_improvement_usd, first[2])

    def over(extra_cost: float, extra_wall: float) -> tuple[bool, bool]:
        return (
            cost + extra_cost > budget.max_cost_usd + _BUDGET_EPS,
            wall + extra_wall > budget.max_wall_seconds + _BUDGET_EPS,
        )

    audit.refuse(where, "over_budget", any(over(0.0, 0.0)) or count > budget.max_attempts)
    hidden = not result.attempts_rejected_budget and (
        result.rejected_cost_usd or result.rejected_wall_seconds
    )
    audit.refuse(where, "discrepancy_rejected_spend", bool(hidden))
    # The harness checks attempts, then cost, then wall time. It rejects at most one attempt,
    # only while budget remains, and only because that attempt would exceed cost or wall time.
    no_attempts_left = count >= budget.max_attempts
    if result.attempts_rejected_budget:
        cost_hit, wall_hit = over(result.rejected_cost_usd, result.rejected_wall_seconds)
        impossible = no_attempts_left or any(exhausted()) or not (cost_hit or wall_hit)
        audit.refuse(where, "discrepancy_attempts_rejected_budget", impossible)
        stop = "max_cost_usd" if cost_hit else "max_wall_seconds"
    else:
        cost_hit, wall_hit = exhausted()
        stop = (
            "max_attempts"
            if no_attempts_left
            else "max_cost_usd"
            if cost_hit
            else "max_wall_seconds"
            if wall_hit
            else "solver_stopped"
        )
    audit.refuse(where, "discrepancy_stop_reason", result.stop_reason != stop)


def _improvements(receipts: Iterable[VerificationReceipt], problem: ProblemSpec) -> int:
    """Count the receipts that beat everything before them, starting from the baseline."""
    count, current = 0, problem.baseline_metric
    for receipt in receipts:
        value = receipt.metric_value
        if value is None:
            continue
        if current is None:
            current = value
        elif _better(problem.verifier.direction, value, current):
            count, current = count + 1, value
    return count


def _score(result: _Result, pin: TrackPin, ledger: Ledger, audit: _Audit, where: str) -> Row:
    """Check one arm on one track and compute its public row from supported attempts only."""
    _replay(result, audit, where)
    problem, supported = pin.problem, list[VerificationReceipt]()
    for index, point in enumerate(result.anytime_trajectory, 1):
        spot = f"{where} attempt {index}"
        receipt = ledger.receipts.get(point.receipt_id) if point.receipt_id else None
        if receipt is None:
            if point.receipt_id is not None:
                audit.missing.add(Finding(spot, "receipt"))
            audit.refuse(spot, "verified_without_receipt", point.verified and not point.receipt_id)
            audit.refuse(
                spot, "development_record", point.verified and _is_dev({}, point.evidence_level)
            )
            continue
        attempt = ledger.attempts.get(receipt.attempt_id)
        audit.check_receipt(receipt, attempt, problem, spot)
        if not point.verified:
            audit.refuse(spot, "unreported_pass", receipt.verdict is Verdict.PASS)
            continue
        audit.check_pass(receipt, problem, spot)
        audit.refuse(spot, "receipt_metric_mismatch", receipt.metric_value != point.metric_value)
        level = receipt.evidence_level.name.lower()
        audit.refuse(spot, "development_record", _is_dev({}, point.evidence_level))
        audit.refuse(spot, "evidence_level_mismatch", point.evidence_level != level)
        if pin.baseline_proof_bytes is not None:
            audit.refuse(spot, "receipt_metric_mismatch", _golf_parts(receipt) is None)
        if attempt is not None:
            supported.append(receipt)

    minimize = result.direction is MetricDirection.MINIMIZE
    winner = min(
        supported,
        key=lambda r: (r.metric_value or 0.0) * (1 if minimize else -1),
        default=None,
    )
    baseline = None if problem.baseline_metric is None else _exact(problem.baseline_metric)
    best = None if winner is None else _exact(winner.metric_value or 0.0)
    gain = ratio = byte_ratio = cycle_ratio = None
    if winner is not None and best is not None:
        if baseline is not None:
            gain = baseline - best if minimize else best - baseline
            ratio = _ratio(baseline, best) if minimize else _ratio(best, baseline)
        parts = None if pin.baseline_proof_bytes is None else _golf_parts(winner)
        if parts is not None:
            byte_ratio = _ratio(pin.baseline_proof_bytes, parts[0])
            cycle_ratio = _ratio(pin.baseline_prover_cycles, parts[1])
    improvements = _improvements(supported, problem)
    attempts = len(result.anytime_trajectory)
    spend = sum((_exact(p.attempt_cost_usd) for p in result.anytime_trajectory), Fraction(0))
    spend += _exact(result.rejected_cost_usd)
    return Row(
        pack_id=pin.pack_id,
        track=pin.track,
        arm=result.arm_id,
        direction=result.direction.value,
        metric_key=result.metric_key,
        rank=None,
        baseline_metric=baseline,
        best_metric=best,
        gain_over_baseline=gain,
        improvement_ratio=ratio,
        proof_byte_reduction_ratio=byte_ratio,
        prover_cycle_speedup_ratio=cycle_ratio,
        attempts=attempts,
        verified_attempts=len(supported),
        verified_pass_rate=_ratio(len(supported), attempts),
        verified_improvements=improvements,
        spend_usd=spend,
        verified_improvements_per_usd=_ratio(improvements, spend),
        gain_per_usd=_ratio(gain, spend),
        best_receipt_id=None if winner is None else winner.receipt_id,
    )


def _score_fp2(bundles: Sequence[_Bundle], audit: _Audit) -> tuple[Fp2Row, ...]:
    """Score each attempt by the median of its replicates, so a lucky replay cannot win."""
    groups: dict[str, dict[str, list[VerificationReceipt]]] = defaultdict(dict)
    for number, bundle in enumerate(bundles, 1):
        where = f"bundle {number} fp2"
        audit.check_problems(bundle.fp2, audit.pins.fp2.values(), where)
        for receipt in bundle.fp2.receipts.values():
            problem = audit.pins.fp2.get(receipt.problem_id)
            if problem is None:
                audit.refuse(where, "unsupported_track")
                continue
            attempt = bundle.fp2.attempts.get(receipt.attempt_id)
            audit.check_receipt(receipt, attempt, problem, where, replicates=True)
            audit.check_pass(receipt, problem, where)
            if attempt is not None and (receipt.metric_value or 0.0) > 0:
                groups[receipt.problem_id].setdefault(receipt.attempt_id, []).append(receipt)
    rows: list[Fp2Row] = []
    for problem_id, attempts in sorted(groups.items()):
        verifier = audit.pins.fp2[problem_id].verifier
        sign = 1 if verifier.direction is MetricDirection.MINIMIZE else -1

        def merit(receipt: VerificationReceipt, sign: int = sign) -> tuple[float, str]:
            return sign * (receipt.metric_value or 0.0), receipt.receipt_id

        # An even count takes the worse middle value, as the promotion rule does.
        medians = [sorted(group, key=merit)[len(group) // 2] for group in attempts.values()]
        best = min(medians, key=merit)
        rows.append(
            Fp2Row(
                problem_id=problem_id,
                direction=verifier.direction.value,
                metric_key=verifier.metric_key,
                best_metric=_exact(best.metric_value or 0.0),
                verified_receipts=sum(map(len, attempts.values())),
                best_receipt_id=best.receipt_id,
            )
        )
    return tuple(rows)


def _rank(rows: Iterable[Row]) -> tuple[Row, ...]:
    """Rank arms within each track. Equal metrics share a rank (1, 1, 3)."""

    def merit(row: Row) -> Fraction:
        value = row.best_metric or Fraction(0)
        return value if row.direction == MetricDirection.MINIMIZE.value else -value

    groups: dict[tuple[str, str], list[Row]] = defaultdict(list)
    for row in rows:
        groups[row.pack_id, row.track].append(row)
    ranked: list[Row] = []
    for key in sorted(groups, key=lambda k: (PACK_IDS.index(k[0]), k[1])):
        scored = [row for row in groups[key] if row.best_metric is not None]
        placed = [replace(r, rank=1 + sum(merit(o) < merit(r) for o in scored)) for r in scored]
        ranked += sorted(placed, key=lambda r: (r.rank or 0, r.arm))
        ranked += sorted((r for r in groups[key] if r.best_metric is None), key=lambda r: r.arm)
    return tuple(ranked)


def _totals(rows: Sequence[Row]) -> tuple[PackTotal, ...]:
    totals: list[PackTotal] = []
    for pack_id in PACK_IDS:
        mine = [row for row in rows if row.pack_id == pack_id]
        if not mine:
            continue
        attempts, verified = (
            sum(r.attempts for r in mine),
            sum(r.verified_attempts for r in mine),
        )
        improvements = sum(r.verified_improvements for r in mine)
        spend = sum((r.spend_usd for r in mine), Fraction(0))
        totals.append(
            PackTotal(
                pack_id=pack_id,
                tracks_verified=len({r.track for r in mine if r.verified_attempts}),
                attempts=attempts,
                verified_attempts=verified,
                verified_pass_rate=_ratio(verified, attempts),
                verified_improvements=improvements,
                spend_usd=spend,
                verified_improvements_per_usd=_ratio(improvements, spend),
            )
        )
    return tuple(totals)


def build_scorecard(
    paths: Sequence[Path],
    pins: Pins,
    witness_pubkeys: Sequence[str] = (),
    *,
    all_tracks: bool = False,
) -> Scorecard:
    """Check every bundle and recompute the scorecard. Bundle order does not matter."""
    if not all(_HEX64.fullmatch(key) for key in witness_pubkeys):
        raise PackagerError("witness key: expected 64 lowercase hex digits")
    if not 1 <= len(paths) <= MAX_BUNDLES:
        raise PackagerError("bundle: expected between 1 and 32")
    bundles = sorted(map(_load, paths), key=lambda b: sorted(b.digests.items()))
    audit = _Audit(pins, tuple(witness_pubkeys))
    by_track = {(pin.pack_id, pin.track): pin for pin in pins.tracks}
    rows: list[Row] = []
    budgets: dict[tuple[str, str], _Budget] = {}
    scored: set[tuple[str, str, str]] = set()
    try:
        for number, bundle in enumerate(bundles, 1):
            where = f"bundle {number}"
            audit.check_registry(bundle, where)
            audit.check_problems(bundle.ledger, (pin.problem for pin in pins.tracks), where)
            if not _check_design(bundle.run, by_track, audit, where):
                continue
            for result in bundle.run.results:
                track = (result.pack_id, result.track_or_task)
                spot = f"{where} {track[0]} {track[1]}"
                audit.refuse(spot, "duplicate_arm_or_track", (result.arm_id, *track) in scored)
                scored.add((result.arm_id, *track))
                shared = budgets.setdefault(track, result.budget)
                audit.refuse(spot, "budget_mismatch", shared != result.budget)
                rows.append(_score(result, by_track[track], bundle.ledger, audit, spot))
            used = {p.receipt_id for r in bundle.run.results for p in r.anytime_trajectory}
            audit.refuse(where, "unreferenced_receipt", not bundle.ledger.receipts.keys() <= used)
        fp2 = _score_fp2(bundles, audit)
    except (ArithmeticError, ValueError):
        raise RefusedError("bundle: a value is out of range") from None

    verified = {(row.pack_id, row.track) for row in rows if row.verified_attempts}
    declared = {(row.pack_id, row.track) for row in rows}
    for key, pin in by_track.items():
        if (pin.required or all_tracks or key in declared) and key not in verified:
            audit.missing.add(Finding(f"{pin.pack_id} {pin.track}", "verified_receipt"))
    refused = bool(audit.findings)
    ranked = () if refused else _rank(rows)
    trusted = cast(dict[str, Object], pins.registry["packs"])
    return Scorecard(
        schema=SCHEMA,
        verdict="REFUSED" if refused else "INCOMPLETE" if audit.missing else "PUBLISHABLE",
        findings=tuple(sorted(audit.findings)),
        missing=tuple(sorted(audit.missing)),
        rows=ranked,
        packs=_totals(ranked),
        fp2=() if refused else fp2,
        pack_locks={
            pack_id: {key: trusted[pack_id][key] for key in ("lock_sha256", "pinned_base_sha")}
            for pack_id in PACK_IDS
        },
        witness_signers=tuple(sorted(audit.signers)),
        inputs=tuple(bundle.digests for bundle in bundles),
        limits=LIMITS,
    )


# Rendering -----------------------------------------------------------------


def _plain(value: object) -> object:
    if isinstance(value, Fraction):
        return {"exact": str(value), "value": float(value)}
    raise TypeError("unsupported value")


def _json(value: object) -> str:
    text = json.dumps(value, sort_keys=True, indent=2, allow_nan=False, default=_plain)
    return text + "\n"


def _show(value: Fraction | None, unit: str = "") -> str:
    if value is None:
        return "n/a"
    if value.denominator == 1 and abs(value) < 10**18:
        return f"{value.numerator:,}{unit}"
    return f"{float(value):.6g}{unit}"


def _table(head: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    return ["| " + " | ".join(row) + " |" for row in (head, ["---"] * len(head), *rows)] + [""]


def render_markdown(card: Scorecard) -> str:
    lines = [
        "# Phase 2 external frontier scorecard",
        "",
        f"**Verdict: {card.verdict}**",
        "",
        "![Improvement over the pinned baseline](scorecard.svg)",
        "",
    ]
    if card.missing:
        lines += ["## Missing evidence", "", "These figures are partial. Do not publish them.", ""]
        lines += [f"- {item.where}: {item.code}" for item in card.missing] + [""]
    for pack_id in PACK_IDS:
        rows = [row for row in card.rows if row.pack_id == pack_id]
        if not rows:
            continue
        lines += [f"## {pack_id}", ""]
        lines += _table(
            (
                *("Track", "Rank", "Arm", "Best", "Baseline", "Gain", "Ratio", "Verified"),
                *("Spend (USD)", "Improvements", "Improvements per USD"),
            ),
            (
                (
                    row.track,
                    str(row.rank or "n/a"),
                    f"`{row.arm}`",
                    _show(row.best_metric),
                    _show(row.baseline_metric),
                    _show(row.gain_over_baseline),
                    _show(row.improvement_ratio, "x"),
                    f"{row.verified_attempts}/{row.attempts}",
                    _show(row.spend_usd),
                    str(row.verified_improvements),
                    _show(row.verified_improvements_per_usd),
                )
                for row in rows
            ),
        )
        if any(row.proof_byte_reduction_ratio is not None for row in rows):
            lines += _table(
                ("Track", "Arm", "Proof byte reduction", "Prover cycle speedup"),
                (
                    (
                        row.track,
                        f"`{row.arm}`",
                        _show(row.proof_byte_reduction_ratio, "x"),
                        _show(row.prover_cycle_speedup_ratio, "x"),
                    )
                    for row in rows
                ),
            )
    if card.packs:
        lines += ["## Pack totals", ""]
        lines += _table(
            ("Pack", "Tracks", "Verified", "Pass rate", "Spend (USD)", "Improvements per USD"),
            (
                (
                    pack.pack_id,
                    str(pack.tracks_verified),
                    f"{pack.verified_attempts}/{pack.attempts}",
                    "n/a"
                    if pack.verified_pass_rate is None
                    else f"{float(pack.verified_pass_rate):.1%}",
                    _show(pack.spend_usd),
                    _show(pack.verified_improvements_per_usd),
                )
                for pack in card.packs
            ),
        )
    if card.fp2:
        lines += ["## FlashProve 2 receipts", "", "No baseline or spend is recorded for these.", ""]
        lines += _table(
            ("Problem", "Metric", "Direction", "Best", "Receipts"),
            (
                (
                    row.problem_id,
                    row.metric_key,
                    row.direction,
                    _show(row.best_metric),
                    str(row.verified_receipts),
                )
                for row in card.fp2
            ),
        )
    lines += ["## Provenance", ""]
    for pack_id, lock in card.pack_locks.items():
        lines.append(f"- {pack_id}: base `{lock['pinned_base_sha']}`, lock `{lock['lock_sha256']}`")
    lines += [f"- Witness signer: `{key}`" for key in card.witness_signers]
    lines += ["", "## Limits", "", *(f"- {item}" for item in card.limits)]
    return "\n".join(lines) + "\n"


def render_svg(card: Scorecard) -> str:
    """Draw one bar per ranked arm: its ratio to the pinned baseline, marked at 1x."""
    rows = [row for row in card.rows if row.rank is not None]
    top = max((r.improvement_ratio for r in rows if r.improvement_ratio), default=Fraction(1))
    scale = 420 / float(max(top, Fraction(1)))
    height = 120 + 44 * len(rows)
    out: list[str] = []

    def label(x: float, y: float, text: str, size: int = 12) -> None:
        out.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}">{html.escape(text)}</text>')

    label(20, 30, f"Phase 2 external frontier scorecard: {card.verdict}", 17)
    label(20, 52, "Improvement over the pinned baseline. Right of the dashed line is better.")
    for index, row in enumerate(rows):
        y = 76 + 44 * index
        label(20, y + 10, f"{row.pack_id}: {row.track}", 11)
        label(20, y + 25, f"#{row.rank} {row.arm}")
        if row.improvement_ratio is None:
            label(410, y + 19, f"{_show(row.best_metric)} (no pinned baseline)")
            continue
        width = float(row.improvement_ratio) * scale
        color = "#047857" if row.improvement_ratio > 1 else "#9ca3af"
        out.append(f'<rect x="400" y="{y}" width="{width:.1f}" height="28" fill="{color}"/>')
        label(408 + width, y + 19, _show(row.improvement_ratio, "x"))
    # The pack without a baseline comes last, so the line stops above its labels.
    charted = sum(row.improvement_ratio is not None for row in rows)
    if charted:
        x = 400 + scale
        out.append(
            f'<line x1="{x:.1f}" y1="66" x2="{x:.1f}" y2="{66 + 44 * charted}" '
            'stroke="#111827" stroke-dasharray="4 3"/>'
        )
    label(20, height - 16, "Ratios should not be compared between packs. See SCORECARD.md.", 11)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="940" height="{height}" '
        f'viewBox="0 0 940 {height}" role="img" font-family="sans-serif" fill="#111827">\n'
        "<title>Phase 2 external frontier scorecard</title>\n"
        f'<rect width="940" height="{height}" fill="#ffffff"/>\n' + "\n".join(out) + "\n</svg>\n"
    )


def _scan(text: str) -> None:
    """Refuse credentials, host paths, internal host names and patch text."""
    _firewall(text, detect_credential)
    if _HOST.search(text):
        raise RefusedError("output: internal host name")
    if _PATCH.search(text):
        raise RefusedError("output: patch text")


def render_bundle(card: Scorecard) -> dict[str, bytes]:
    """Render and scan every file. The manifest, which binds the others, comes last."""
    if card.verdict == "REFUSED":
        raise RefusedError("output: a refused scorecard is never published")
    try:
        texts = {
            "scorecard.json": _json(asdict(card)),
            "SCORECARD.md": render_markdown(card),
            "scorecard.svg": render_svg(card),
        }
    except (ValueError, ArithmeticError):
        raise RefusedError("output: a value cannot be rendered") from None
    files = {name: text.encode() for name, text in texts.items()}
    entries = {
        name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        for name, data in files.items()
    }
    texts[MANIFEST] = _json({"schema": MANIFEST_SCHEMA, "verdict": card.verdict, "files": entries})
    for text in texts.values():
        _scan(text)
    return files | {MANIFEST: texts[MANIFEST].encode()}


def publish_scorecard(
    paths: Sequence[Path],
    output: Path,
    pins: Pins,
    witness_pubkeys: Sequence[str] = (),
    *,
    all_tracks: bool = False,
) -> Scorecard:
    """Write the scorecard to the new directory ``output``, unless it is refused."""
    for path in paths:
        _check_output(output, path)
    card = build_scorecard(paths, pins, witness_pubkeys, all_tracks=all_tracks)
    if card.verdict != "REFUSED":
        publish(render_bundle(card), output)
    return card
