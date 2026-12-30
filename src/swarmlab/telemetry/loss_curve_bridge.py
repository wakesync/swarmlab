"""Build the loss-curve and decision-inbox page straight from SwarmLab run directories.

``loss_curve_ingestor`` reads episode rows that somebody has to write. This module makes those rows
from what ``FleetRunner`` records. One run directory holds:

==============================  ====================================================
``telemetry.sqlite``            ``TelemetryStore`` with exactly one run
``ledger/ledger.sqlite3``       problem, attempts and receipts, or instead of it
``ledger/<kind>/<id>.json``     the older file ledger, or
``ledger.jsonl``                one ``{"kind": ..., "record": ...}`` per line, or
``receipts.jsonl``              bare Witness receipts, without problem and attempts
``meta.json``                   optional ``arm`` and ``run_id``
==============================  ====================================================

Inputs are never written to: databases are read from private copies, so a run may still be going.

Attempts:

- Every finished leg is one attempt, whether or not it submitted a patch. So is an episode that made
  model calls and was then abandoned. Episodes still in flight are counted in the page's source line.
- A receipt decides the score. It must agree with the recorded verdict, and its signature is also
  checked against the attempt's patch and the problem's verifier command, for every replicate. Bare
  receipts allow no such check. With several replicates the worse middle score counts. They must
  come from separate replays, and passes must share environment, evidence level and acceptance.
- Without any ledger or receipts, a pass is self-reported and can be at most E2 LIMITED.
- The coordinator removes a signature when it overrules the Witness, for example for a vacuous
  oracle. Such a failure is shown without naming its receipt. An unsigned pass from an accepted
  sandbox is refused, and so is any receipt with half a signature or a leftover hostile proof.
- Without trusted Witness keys any valid signature counts, and the page says so.
- No artifact says whether a run repeats a task or transfers to a new one, or what the target is.
  The caller must say both.
- Runs of one arm and kind join into one curve, so they must not overlap in time. A run without
  telemetry does not say when it began or ended, so it cannot share a curve with another run.

Costs belong to one attempt each:

- ``usd`` and ``tokens`` add up its model turns and referee calls. As in ``anytime_aupc``, a free,
  held, nominal, failed or lost call has no metered price. One such attempt leaves the axis out of
  its whole curve, and the page says so. An attempt without any call costs a real 0.0.
- ``wall_s`` is the time since the previous attempt of the same model ended, or since the runner
  started, so the curve adds up to elapsed time even when attempts overlap.

Decisions are derived from budget stops, overruns, vacuous oracles, plateaus and streaks of passes
below E4. An item depends only on the events that triggered it. It stays the same item while the run
goes on, so a decision receipt copied earlier still applies.

The page counts two kinds of runs that may lack events. A run without a finish still goes on or was
cut off, so its curve is partial. A run that may hide lost events was not shown to be recorded with
gap tracking (``contracts/telemetry_stream.py``). A run that crashed and was restarted is refused.

Any problem refuses the whole page. Errors never repeat file content.
"""

from __future__ import annotations

import argparse
import math
import re
import shlex
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from pydantic import ValidationError

from swarmlab.contracts import (
    Attempt,
    EvidenceLevel,
    MetricDirection,
    Verdict,
    VerificationReceipt,
    canonical_sha256,
    sha256_text,
)
from swarmlab.contracts.invariants import max_evidence_level
from swarmlab.contracts.models import receipt_evidence_supported, verify_receipt_signature
from swarmlab.contracts.secret_guard import detect_credential
from swarmlab.contracts.telemetry_stream import check_stream
from swarmlab.telemetry.loss_curve_inbox import (
    MAX_POINTS,
    MAX_POINTS_PER_SERIES,
    DashboardError,
    DecisionCategory,
    DecisionInbox,
    DecisionItem,
    DecisionStatus,
    FrontierPoint,
    FrontierSeries,
    LossCurveDashboard,
    MetricSpec,
    Outcome,
    RunKind,
    export_dashboard,
)
from swarmlab.telemetry.loss_curve_ingestor import (
    MAX_LOG_FILE_BYTES,
    MAX_RECEIPT_FILE_BYTES,
    Episode,
    EpisodeKind,
    IngestError,
    _parse,  # pyright: ignore[reportPrivateUsage]
    _reason,  # pyright: ignore[reportPrivateUsage]
    apply_receipt_log,
    build_series,
    parse_receipt_log,
    parse_receipts,
    unpinned_note,
)
from swarmlab.telemetry.loss_curve_ingestor import (
    _read as _read_file,  # pyright: ignore[reportPrivateUsage]
)
from swarmlab.telemetry.phase1_packager import (
    MAX_JSON_BYTES,
    MAX_LEDGER_BYTES,
    MAX_RECORDS,
    MAX_ROW_BYTES,
    Events,
    Ledger,
    PackagerError,
    _directory,  # pyright: ignore[reportPrivateUsage]
    _entries,  # pyright: ignore[reportPrivateUsage]
    _read,  # pyright: ignore[reportPrivateUsage]
    _read_events,  # pyright: ignore[reportPrivateUsage]
    _read_ledger,  # pyright: ignore[reportPrivateUsage]
    _Source,  # pyright: ignore[reportPrivateUsage]
    _subdirectory,  # pyright: ignore[reportPrivateUsage]
    strict_object,
)
from swarmlab.telemetry.schema import EventKind, SourceRuntime, SwarmEvent
from swarmlab.telemetry.scrubber import find_leaks

MAX_RUNS = 16
MAX_SOURCE = 600  # The limit of ``LossCurveDashboard.source``.
PLATEAU_ATTEMPTS = 10
UNVERIFIED_PASSES = 3
OVERRUN_RATIO = 1.01  # The last calls before a stop may pass the cap by a little.
NOMINAL_USD = 1e-7  # Routers report prices up to this for calls they did not meter.
READ_TRIES = 5

_ARM = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,63}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_BUDGET_STOPS = ("cluster budget exhausted", "budget exhausted before first call")
# Why a leg ended without a verdict. Any other text stays private.
_NO_VERDICT = {
    "no_patch": Verdict.FAIL,
    "screen_rejected": Verdict.FAIL,
    "budget_exhausted": Verdict.FAIL,
    "max_turns": Verdict.FAIL,
    "llm_error": Verdict.ERROR,
    "worker_error": Verdict.ERROR,
    "witness_unavailable": Verdict.ERROR,
    "sensitive_patch": Verdict.ERROR,
}
_LEDGER_KINDS = ("problems", "attempts", "receipts")
_RACES = ("changed while being read", "unfinished transaction")

type Payload = Mapping[str, object]


class BridgeError(IngestError):
    """The run cannot be shown honestly. The message never repeats file content."""


@dataclass(frozen=True)
class RunInput:
    """One run directory. Without ``arm``, its ``meta.json`` must name one."""

    path: Path
    kind: EpisodeKind = EpisodeKind.REPEAT
    arm: str | None = None


@dataclass(frozen=True)
class Goal:
    """What the artifacts may not say. Whatever the ledger does say must agree."""

    target: float
    baseline: float | None = None
    metric_name: str | None = None
    direction: MetricDirection | None = None
    unit: str = ""


# Event fields --------------------------------------------------------------


def _text(data: Payload, key: str, role: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value:
        raise BridgeError(f"{role}: missing or invalid {key}")
    return value


def _digest(data: Payload, key: str, role: str) -> str:
    value = _text(data, key, role)
    if not _HEX64.fullmatch(value):
        raise BridgeError(f"{role}: invalid {key}")
    return value


def _number(data: Payload, key: str, role: str) -> float | None:
    value = data.get(key)
    if value is None:
        return None
    if type(value) not in (int, float) or not abs(cast(float, value)) <= 1e15:
        raise BridgeError(f"{role}: invalid {key}")
    return float(cast(float, value))


def _amount(data: Payload, key: str, role: str) -> float | None:
    value = _number(data, key, role)
    if value is not None and math.copysign(1.0, value) < 0:
        raise BridgeError(f"{role}: negative {key}")
    return value


def _count(data: Payload, key: str, role: str) -> int:
    value = data.get(key)
    if type(value) is not int or not 0 <= value <= 10**15:
        raise BridgeError(f"{role}: missing or invalid {key}")
    return value


def _time(ts_ms: int, role: str) -> datetime:
    try:
        return datetime.fromtimestamp(ts_ms / 1000, UTC)
    except (OverflowError, ValueError, OSError):
        raise BridgeError(f"{role}: event time is out of range") from None


def _utc(value: datetime, role: str) -> datetime:
    if value.utcoffset() is None:
        raise BridgeError(f"{role}: verified_at has no timezone")
    try:
        return value.astimezone(UTC)
    except OverflowError:
        raise BridgeError(f"{role}: verified_at is out of range") from None


# Episodes ------------------------------------------------------------------


@dataclass(frozen=True)
class _Judged:
    """An ``oracle.verdict`` event."""

    attempt_id: str
    receipt_id: str
    verdict: Verdict
    metric: float | None
    evidence: int
    accepted: bool
    replicates: int


@dataclass
class _Rollout:
    """What the events have said about one episode so far."""

    key: str
    problem_id: str
    model: str | None = None
    turns: int = 0
    next_turn: int = 0
    usd: list[float] = field(default_factory=list[float])
    tokens: int = 0
    # Whether every call had a price, and whether every call had a token count.
    priced: bool = True
    counted: bool = True
    judged: _Judged | None = None
    stop: str | None = None
    closed: bool = False
    # Position of the leg, or else of the latest event.
    seq: int = 0
    ts_ms: int = 0
    # When the runner process that wrote that event had started.
    started_ms: int | None = None

    def turn(self, data: Payload, role: str) -> None:
        number = _count(data, "turn", role)
        # An episode that was deferred starts again at 0 under the same id.
        if number not in (0, self.next_turn):
            self.priced = self.counted = False
        self.next_turn = number + 1
        self.turns += 1
        prompt = _count(data, "prompt_tokens", role)
        completion = _count(data, "completion_tokens", role)
        self.tokens += prompt + completion
        self.counted &= bool(prompt and completion) and data.get("cost_source") != "held"
        self.price(data, role)

    def price(self, data: Payload, role: str) -> None:
        cost = _amount(data, "cost_usd", role)
        self.usd.append(cost or 0.0)
        metered = data.get("cost_source") in ("provider", "pricing")
        self.priced &= metered and cost is not None and cost > NOMINAL_USD

    def referee(self, data: Payload, role: str) -> None:
        if data.get("cost_source") == "no_call" and _amount(data, "cost_usd", role) == 0:
            return
        self.counted = False  # Its tokens are not recorded.
        self.price(data, role)

    def close(self, data: Payload, role: str) -> None:
        spent = _amount(data, "spent_usd", role)
        if spent is None:
            raise BridgeError(f"{role}: missing spent_usd")
        stop = _text(data, "stop_reason", role)
        attempt = data.get("attempt_id")
        if attempt != (self.judged.attempt_id if self.judged else None):
            raise BridgeError(f"{role}: a leg and its verdict name different attempts")
        # A failed call is billed without a turn event. So is a turn whose event was lost.
        if stop == "llm_error" or spent > math.fsum(self.usd) + 1e-6:
            self.priced = self.counted = False
        self.stop, self.closed = stop, True


@dataclass(frozen=True)
class _Segment:
    """One runner process. A restarted daemon adds another to the same run."""

    started: SwarmEvent
    cap: float | None
    spent: list[tuple[SwarmEvent, float]] = field(default_factory=list[tuple[SwarmEvent, float]])


@dataclass
class _Trace:
    """One run, as its events tell it."""

    run_id: str
    role: str
    rollouts: dict[str, _Rollout] = field(default_factory=dict[str, _Rollout])
    segments: list[_Segment] = field(default_factory=list[_Segment])
    finished: SwarmEvent | None = None
    tracked: bool = False

    def add(self, event: SwarmEvent) -> None:
        data, name, role = cast(Payload, event.payload), event.payload.get("event"), self.role
        self.finished = None  # Only a finish in the last row ends the run.
        if event.kind is EventKind.RUN_LIFECYCLE:
            if data.get("phase") == "started":
                self.segments.append(_Segment(event, _amount(data, "max_budget_usd", role)))
            elif data.get("phase") == "finished":
                self.finished = event
            return
        leg = event.kind is EventKind.LEG_COMPLETED
        turn, verdict = event.kind is EventKind.LLM_TURN, event.kind is EventKind.ORACLE_VERDICT
        referee = name in ("referee.verdict", "referee.error")
        if not (leg or turn or verdict or referee):
            return
        key = _text(data, "leg_id" if leg else "rollout_id", role)
        problem = _text(data, "problem_id", role)
        rollout = self.rollouts.setdefault(key, _Rollout(key, problem))
        if rollout.closed:
            raise BridgeError(f"{role}: an episode goes on after its leg completed")
        if rollout.problem_id != problem:
            raise BridgeError(f"{role}: one episode names two problems")
        if event.model_id is not None:
            if rollout.model not in (None, event.model_id):
                raise BridgeError(f"{role}: one episode names two models")
            rollout.model = event.model_id
        rollout.seq, rollout.ts_ms = event.seq, event.ts_ms
        rollout.started_ms = self.segments[-1].started.ts_ms if self.segments else None
        if leg:
            rollout.close(data, role)
            if self.segments:
                spent = _amount(data, "spent_usd", role) or 0.0
                self.segments[-1].spent.append((event, spent))
        elif turn:
            rollout.turn(data, role)
        elif referee:
            rollout.referee(data, role)
        elif rollout.judged is not None:
            raise BridgeError(f"{role}: an episode has two verdicts")
        else:
            rollout.judged = _judged(data, role)

    def split(self) -> tuple[list[_Rollout], list[_Rollout]]:
        """Episodes that are over, in the order they ended, and those still in flight."""
        over, flying = list[_Rollout](), list[_Rollout]()
        restart = self.segments[-1].started.seq if self.segments else 0
        for rollout in sorted(self.rollouts.values(), key=lambda r: r.seq):
            ended = rollout.closed or self.finished is not None or rollout.seq < restart
            (over if ended else flying).append(rollout)
        return over, flying


def _judged(data: Payload, role: str) -> _Judged:
    try:
        verdict = Verdict(_text(data, "verdict", role))
    except ValueError:
        raise BridgeError(f"{role}: unknown verdict") from None
    accepted, evidence = data.get("security_acceptance"), _count(data, "evidence_level", role)
    if type(accepted) is not bool or evidence > max(EvidenceLevel):
        raise BridgeError(f"{role}: invalid evidence in a verdict")
    return _Judged(
        attempt_id=_digest(data, "attempt_id", role),
        receipt_id=_digest(data, "receipt_id", role),
        verdict=verdict,
        metric=_number(data, "metric_value", role),
        evidence=evidence,
        accepted=accepted,
        replicates=_count(data, "replicates", role),
    )


# Reading a run -------------------------------------------------------------


@dataclass
class _Run:
    arm: str
    kind: EpisodeKind
    role: str
    ledger: Ledger | None
    # Bare receipts come without the attempts and the problem that they should match.
    bare: bool = False
    trace: _Trace | None = None
    last_ms: int = 0


def _file_ledger(source: _Source) -> Ledger | None:
    """The one-file-per-record layout from before ``ledger.sqlite3``."""
    ledger, records, size = Ledger(), 0, 0
    with _subdirectory(source.fd, "ledger", f"{source.role} ledger") as root:
        present = _entries(root, f"{source.role} ledger")
        for kind in _LEDGER_KINDS:
            if kind not in present:
                continue
            role = f"{source.role} ledger {kind}"
            with _subdirectory(root, kind, role) as folder:
                names = _entries(folder, role)
                for name in sorted(n for n in names if n.endswith(".json") and n[0] != "."):
                    data = _read(folder, name, MAX_ROW_BYTES, role)
                    records, size = records + 1, size + len(data or b"")
                    if data is None or records > MAX_RECORDS or size > MAX_LEDGER_BYTES:
                        raise BridgeError(f"{role}: too many records or bytes")
                    ledger.add(kind, strict_object(data, role), role)
                    if name.removesuffix(".json") not in getattr(ledger, kind):
                        raise BridgeError(f"{role}: a file is not named after its record")
    return ledger if records else None


def _read_records(source: _Source, names: set[str]) -> tuple[Ledger | None, bool]:
    ledger = _read_ledger(source, names)
    if "ledger" in names:
        if ledger is None:
            ledger = _file_ledger(source)
        elif "ledger.jsonl" in names:
            with _subdirectory(source.fd, "ledger", f"{source.role} ledger") as folder:
                if not _entries(folder, f"{source.role} ledger").isdisjoint(_LEDGER_KINDS):
                    raise BridgeError(f"{source.role}: two ledgers")
    bare = source.read("receipts.jsonl", MAX_RECEIPT_FILE_BYTES)
    if bare is None:
        return ledger, False
    role = f"{source.role} receipts.jsonl"
    if ledger is not None:
        raise BridgeError(f"{role}: the run also has a ledger")
    ledger = Ledger()
    for receipt in parse_receipts(bare, role):
        if ledger.receipts.setdefault(receipt.receipt_id, receipt) is not receipt:
            raise BridgeError(f"{role}: duplicate receipt_id")
    return ledger, True


def _load(given: RunInput, role: str, ledger_only: bool) -> _Run:
    with _directory(given.path, role) as fd:
        source = _Source(fd, role)
        names = _entries(fd, role)
        # Events first: whatever they name was committed to the ledger before.
        events = _read_events(source)
        ledger, bare = _read_records(source, names)
        meta = source.object("meta.json") or {}
    named = meta.get("arm")
    arm = given.arm if given.arm is not None else named
    if not isinstance(arm, str) or not _ARM.fullmatch(arm):
        raise BridgeError(f"{role}: no valid arm given or in meta.json")
    if named is not None and named != arm:
        raise BridgeError(f"{role}: meta.json names another arm")
    run = _Run(arm, given.kind, role, ledger, bare)
    if events is None:
        if ledger is None:
            raise BridgeError(f"{role}: no telemetry and no receipts")
        if not ledger_only:
            raise BridgeError(f"{role}: no telemetry, so the cost of failed episodes is unknown")
        return run
    if meta.get("run_id") not in (None, events.run_id):
        raise BridgeError(f"{role}: meta.json names another run")
    if events.runtime != SourceRuntime.SWARMLAB_FIRECRACKER.value:
        raise BridgeError(f"{role}: the events are not from a SwarmLab run")
    return _with_events(run, events)


def _with_events(run: _Run, events: Events) -> _Run:
    run.trace = _Trace(events.run_id, f"{run.role} telemetry.sqlite")
    for event in events.rows:
        _time(event.ts_ms, run.trace.role)  # Refuses times that arithmetic cannot hold.
        run.trace.add(event)
    stream = check_stream((e.seq, e.kind.value, e.payload) for e in events.rows)
    if stream.restarted:
        raise BridgeError(f"{run.trace.role}: {stream.fault()}")
    run.trace.tracked = stream.tracked
    run.last_ms = max(event.ts_ms for event in events.rows)
    return run


def _load_steady(given: RunInput, role: str, ledger_only: bool) -> _Run:
    """Read again if the runner wrote at the same moment."""
    for left in reversed(range(READ_TRIES)):
        try:
            return _load(given, role, ledger_only)
        except PackagerError as error:
            if not left or not str(error).endswith(_RACES):
                raise
            time.sleep(0.05)
    raise AssertionError("unreachable")


# Evidence ------------------------------------------------------------------


@dataclass
class _Proofs:
    """Checks receipts of all runs, and collects those that rows name."""

    pubkeys: tuple[str, ...]
    named: list[VerificationReceipt] = field(default_factory=list[VerificationReceipt])
    # Ids of every receipt in any run, also of replicates that no row names.
    observed: set[str] = field(default_factory=set[str])
    nonces: set[str] = field(default_factory=set[str])
    unsigned_failures: int = 0

    def check(self, run: _Run, receipt: VerificationReceipt) -> None:
        role, book = f"{run.role} receipts", run.ledger or Ledger()
        problem = book.problems.get(receipt.problem_id)
        attempt = book.attempts.get(receipt.attempt_id)
        patch = command = None
        if not run.bare:
            if problem is None or attempt is None:
                raise BridgeError(f"{role}: a receipt has no attempt or problem record")
            if (attempt.problem_id, attempt.base_sha, receipt.replayed_from_base_sha) != (
                problem.problem_id,
                problem.base_sha,
                problem.base_sha,
            ):
                raise BridgeError(f"{role}: a receipt is for another problem or base commit")
            patch = sha256_text(attempt.patch_diff)
            command = sha256_text(shlex.join(problem.verifier.command))
            if receipt.patch_sha256 not in (None, patch) or receipt.command_sha256 not in (
                None,
                command,
            ):
                raise BridgeError(f"{role}: a receipt is for another patch or command")
        if receipt.request_nonce is not None:
            if receipt.request_nonce in self.nonces:
                raise BridgeError(f"{role}: two receipts share one Witness replay")
            self.nonces.add(receipt.request_nonce)
        ceiling = max_evidence_level(
            receipt.verdict, receipt.sandbox_kind, receipt.security_acceptance
        )
        if receipt.evidence_level > ceiling:
            raise BridgeError(f"{role}: a receipt claims more than its sandbox allows")
        passed = receipt.verdict is Verdict.PASS
        # Half a signature is not an unsigned receipt. It fails verification.
        signed = receipt.signature_hex is not None or receipt.signer_pubkey_hex is not None
        if signed:
            valid = verify_receipt_signature(
                receipt,
                trusted_pubkeys=self.pubkeys or None,
                expected_patch_sha256=patch,
                expected_command_sha256=command,
            )
        elif passed:
            needed = receipt.security_acceptance or bool(self.pubkeys)
            valid = not needed and receipt_evidence_supported(receipt)
        else:
            # The ceiling holds a failure at E0. It must not carry parts of a hostile proof.
            valid = receipt_evidence_supported(receipt)
        if not valid:
            raise BridgeError(f"{role}: no valid Witness signature")
        exit_code = problem is not None and problem.verifier.parse_mode == "exit_code"
        if signed and passed and exit_code and receipt.metric_value != 1:
            raise BridgeError(f"{role}: a nonzero exit was signed, so this is not a pass")

    def choose(self, run: _Run, samples: Sequence[VerificationReceipt]) -> VerificationReceipt:
        """The receipt that decides: any failure, or else the worse middle score."""
        for sample in samples:
            self.check(run, sample)
        replays = [s.run_id for s in samples if s.run_id is not None]
        if len(set(replays)) != len(replays):
            raise BridgeError(f"{run.role} receipts: two replicates share one run_id")
        # A failure is always E0 and may have no environment, so only passes can be compared.
        passed = [s for s in samples if s.verdict is Verdict.PASS]
        for name in ("environment_digest", "evidence_level", "security_acceptance"):
            if len({getattr(s, name) for s in passed}) > 1:
                raise BridgeError(f"{run.role} receipts: replicates differ in {name}")
        failed = [s for s in samples if s.verdict is not Verdict.PASS]
        if failed:
            return failed[0]
        if any(s.metric_value is None for s in samples):
            raise BridgeError(f"{run.role} receipts: a pass has no score")
        if len(samples) == 1:
            return samples[0]
        problem = run.ledger.problems.get(samples[0].problem_id) if run.ledger else None
        if problem is None:
            raise BridgeError(f"{run.role} receipts: replicates need their problem record")
        ranked = sorted(samples, key=lambda s: (s.metric_value or 0.0, s.receipt_id))
        minimize = problem.verifier.direction is MetricDirection.MINIMIZE
        return ranked[len(ranked) // 2 if minimize else (len(ranked) - 1) // 2]

    def claims(self, run: _Run, receipt: VerificationReceipt) -> dict[str, object]:
        """What the row says. The ingestor compares it with the receipt again."""
        claims: dict[str, object] = {"verdict": receipt.verdict}
        if receipt.security_acceptance and receipt.signature_hex is None:
            self.unsigned_failures += 1  # check() has refused any such pass.
            return claims
        dumped = receipt.model_dump_json().encode()
        self.named += parse_receipts(dumped, f"{run.role} receipts")
        return claims | {"receipt_id": receipt.receipt_id}


# Rows ----------------------------------------------------------------------


@dataclass
class _Rows:
    goals: Mapping[EpisodeKind, Goal]
    proofs: _Proofs
    rows: list[Episode] = field(default_factory=list[Episode])
    # Receipt ids that only telemetry names, by attempt. Nobody has seen those receipts.
    claimed: dict[str, str] = field(default_factory=dict[str, str])
    sizes: dict[tuple[object, ...], int] = field(default_factory=dict[tuple[object, ...], int])
    flying: int = 0
    flying_usd: float = 0.0
    ledger_only: int = 0
    unfinished: int = 0
    untracked: int = 0
    bare: int = 0

    def metric(self, run: _Run, problem_id: str) -> MetricSpec:
        goal = self.goals.get(run.kind)
        if goal is None:
            raise BridgeError(f"{run.kind.value} runs need a target")
        problem = run.ledger.problems.get(problem_id) if run.ledger else None
        baseline, name, direction = goal.baseline, goal.metric_name, goal.direction
        if problem is not None:
            baseline = self._agreed(run, "baseline", problem.baseline_metric, baseline)
            name = self._agreed(run, "metric name", problem.verifier.metric_key, name)
            direction = self._agreed(run, "direction", problem.verifier.direction, direction)
        if baseline is None or name is None or direction is None:
            raise BridgeError(f"{run.role}: the ledger lacks baseline, metric name or direction")
        try:
            return MetricSpec(
                name=name,
                unit=goal.unit,
                direction=direction,
                baseline=baseline,
                target=goal.target,
            )
        except ValidationError as error:
            raise BridgeError(f"{run.role}: metric: {_reason(error, MetricSpec)}") from None

    @staticmethod
    def _agreed[T](run: _Run, what: str, recorded: T | None, given: T | None) -> T | None:
        if recorded is not None and given is not None and recorded != given:
            raise BridgeError(f"{run.role}: the given {what} disagrees with the ledger")
        return given if recorded is None else recorded

    def add(self, run: _Run, problem_id: str, fields: Mapping[str, object]) -> None:
        curve = run.kind, run.arm, fields["model_version"]
        self.sizes[curve] = self.sizes.get(curve, 0) + 1
        if self.sizes[curve] > MAX_POINTS_PER_SERIES:
            raise BridgeError(f"{run.role}: more than {MAX_POINTS_PER_SERIES} attempts in a curve")
        if len(self.rows) >= MAX_POINTS:
            raise BridgeError(f"{run.role}: more than {MAX_POINTS} attempts in all")
        try:
            self.rows.append(
                Episode.model_validate(
                    {
                        "arm_id": run.arm,
                        "run_kind": run.kind,
                        "metric": self.metric(run, problem_id),
                        "problem_id": problem_id,
                        **fields,
                    }
                )
            )
        except ValidationError as error:
            raise BridgeError(f"{run.role}: an attempt: {_reason(error, Episode)}") from None
        except OverflowError:  # Pydantic lets this one out of a validator.
            raise BridgeError(f"{run.role}: an attempt: a time is out of range") from None

    def add_run(self, run: _Run) -> tuple[datetime, datetime]:
        """Add every attempt of the run and return when it began and ended."""
        before = len(self.rows)
        self.bare += run.bare
        if run.ledger is not None:
            self.proofs.observed.update(run.ledger.receipts)
        if run.trace is None:
            self._from_ledger(run)
            times = [row.recorded_at for row in self.rows[before:] if row.recorded_at]
            if not times:
                raise BridgeError(f"{run.role}: no attempts")
            return times[0], times[-1]
        self.unfinished += run.trace.finished is None
        self.untracked += not run.trace.tracked
        self._from_trace(run, run.trace)
        if len(self.rows) == before:
            raise BridgeError(f"{run.role}: no finished attempts yet")
        first = [r.started_ms for r in run.trace.rollouts.values() if r.started_ms is not None]
        first += [rollout.ts_ms for rollout in run.trace.rollouts.values()]
        return _time(min(first), run.role), _time(run.last_ms, run.role)

    def _from_trace(self, run: _Run, trace: _Trace) -> None:
        over, flying = trace.split()
        self.flying += len(flying)
        self.flying_usd += math.fsum(usd for rollout in flying for usd in rollout.usd)
        by_attempt = _by_attempt(run.ledger)
        judged = {r.judged.attempt_id for r in trace.rollouts.values() if r.judged}
        if trace.finished is not None and by_attempt.keys() - judged:
            raise BridgeError(f"{run.role}: receipts of attempts that the telemetry does not show")
        # An episode that failed before its first call names no model. With one model it is clear.
        models = {r.model for r in trace.rollouts.values() if r.model is not None}
        only = models.pop() if len(models) == 1 else None
        previous = dict[str | None, _Rollout]()
        for rollout in over:
            rollout.model = rollout.model or only
            start, last = rollout.started_ms, previous.get(rollout.model)
            if last is not None and last.started_ms == start:
                start = last.ts_ms
            previous[rollout.model] = rollout
            wall = None if start is None else (rollout.ts_ms - start) / 1000
            self.add(
                run,
                rollout.problem_id,
                {
                    "model_version": rollout.model or "unspecified",
                    "usd": math.fsum(rollout.usd) if rollout.priced else None,
                    "tokens": rollout.tokens if rollout.counted else None,
                    "wall_s": wall if wall is None or wall >= 0 else None,
                    "recorded_at": _time(rollout.ts_ms, trace.role),
                    **self._outcome(run, trace, rollout, by_attempt),
                },
            )

    def _outcome(
        self,
        run: _Run,
        trace: _Trace,
        rollout: _Rollout,
        by_attempt: Mapping[str, list[VerificationReceipt]],
    ) -> dict[str, object]:
        judged = rollout.judged
        if judged is None:
            stop = rollout.stop
            return {
                # Run and leg names can be too long for an id.
                "point_id": f"leg-{canonical_sha256([trace.run_id, rollout.key])[:24]}",
                "verdict": _NO_VERDICT.get(stop or "", Verdict.ERROR),
                "note": "Abandoned without a result"
                if stop is None
                else f"No submission: {stop if stop in _NO_VERDICT else 'other'}",
            }
        point: dict[str, object] = {"point_id": judged.attempt_id}
        if run.ledger is None:
            point["verdict"] = judged.verdict
            if judged.verdict is not Verdict.PASS:
                return point
            if self.proofs.pubkeys:
                raise BridgeError(f"{run.role}: a pass has no receipt to check")
            if judged.accepted or judged.evidence > EvidenceLevel.LIMITED:
                raise BridgeError(f"{run.role}: evidence above E2 LIMITED needs its receipt")
            self.claimed[judged.attempt_id] = judged.receipt_id
            return point | {
                "score": judged.metric,
                "evidence_level": EvidenceLevel(judged.evidence),
            }
        samples = by_attempt.get(judged.attempt_id, [])
        told = next((s for s in samples if s.receipt_id == judged.receipt_id), None)
        if told is None or len(samples) != judged.replicates:
            raise BridgeError(f"{run.role}: receipts of an attempt are missing")
        if (
            told.problem_id,
            told.verdict,
            told.metric_value,
            int(told.evidence_level),
            told.security_acceptance,
        ) != (
            rollout.problem_id,
            judged.verdict,
            judged.metric,
            judged.evidence,
            judged.accepted,
        ):
            raise BridgeError(f"{run.role}: telemetry and receipt disagree about a verdict")
        chosen = self.proofs.choose(run, samples)
        if chosen.verdict is not judged.verdict:
            if judged.verdict is not Verdict.PASS:
                raise BridgeError(f"{run.role}: replicates failed with different verdicts")
            raise BridgeError(f"{run.role}: a replicate failed but the attempt was passed")
        return point | self.proofs.claims(run, chosen)

    def _from_ledger(self, run: _Run) -> None:
        """Submitted attempts only, at the cost that the agent stored with each."""
        if run.bare:
            raise BridgeError(f"{run.role}: bare receipts hold no cost, so they need telemetry")
        self.ledger_only += 1
        book = run.ledger or Ledger()
        by_attempt = _by_attempt(book)
        if book.attempts.keys() != by_attempt.keys():
            raise BridgeError(f"{run.role}: attempts and receipts do not match")
        order = sorted(
            (max(s.verified_at for s in found), key) for key, found in by_attempt.items()
        )
        for at, key in order:
            receipt, attempt = self.proofs.choose(run, by_attempt[key]), book.attempts[key]
            usd, tokens = _stored_cost(attempt, run.role)
            self.add(
                run,
                receipt.problem_id,
                {
                    "point_id": key,
                    "model_version": attempt.model.model_name,
                    "usd": usd,
                    "tokens": tokens,
                    "recorded_at": at,
                    **self.proofs.claims(run, receipt),
                },
            )

    def level(self) -> dict[str, int]:
        """Leave a cost out of a whole curve if one of its attempts lacks it. Count the curves."""
        curves = defaultdict[tuple[str, ...], list[int]](list)
        for index, row in enumerate(self.rows):
            curves[row.run_kind.value, row.arm_id, row.model_version].append(index)
        dropped: dict[str, int] = {"usd": 0, "tokens": 0, "wall_s": 0}
        for indexes in curves.values():
            missing = {
                axis: None
                for axis in dropped
                if any(getattr(self.rows[i], axis) is None for i in indexes)
            }
            for axis in missing:
                dropped[axis] += 1
            for i in indexes:
                self.rows[i] = self.rows[i].model_copy(update=missing)
        return dropped

    def series(self) -> tuple[FrontierSeries, ...]:
        """Build the curves, with self-reported passes next to those that have a receipt.

        ``build_series`` takes either receipts for all passes or for none. So it gets each
        self-reported pass as an attempt without a result, and the claim is put back afterwards.
        """
        proofs = self.proofs.named
        ids = [*self.claimed.values(), *(receipt.receipt_id for receipt in proofs)]
        unseen = self.proofs.observed.isdisjoint(self.claimed.values())
        if len(set(ids)) != len(ids) or not unseen:
            raise BridgeError("receipts: two attempts name the same receipt")
        blank = {"verdict": Verdict.ERROR, "score": None, "evidence_level": None}
        rows = [r.model_copy(update=blank) if r.point_id in self.claimed else r for r in self.rows]
        built = build_series(rows, proofs, witness_pubkeys=self.proofs.pubkeys)
        claims = {row.point_id: row for row in self.rows if row.point_id in self.claimed}
        return tuple(self._restored(one, claims) for one in built) if claims else built

    def _restored(self, series: FrontierSeries, claims: Mapping[str, Episode]) -> FrontierSeries:
        points = list[FrontierPoint]()
        for point in series.points:
            row = claims.get(point.point_id)
            if row is not None:
                claim = {
                    "verdict": row.verdict,
                    "score": row.score,
                    "evidence_level": row.evidence_level,
                    "receipt_id": self.claimed[row.point_id],
                }
                try:
                    point = FrontierPoint.model_validate({**dict(point), **claim})
                except ValidationError as error:
                    reason = _reason(error, FrontierPoint)
                    raise BridgeError(f"a self-reported pass: {reason}") from None
            points.append(point)
        return FrontierSeries.model_validate({**dict(series), "points": tuple(points)})


def _by_attempt(ledger: Ledger | None) -> dict[str, list[VerificationReceipt]]:
    found = defaultdict[str, list[VerificationReceipt]](list)
    for _, receipt in sorted((ledger or Ledger()).receipts.items()):
        _utc(receipt.verified_at, "receipts")  # The id does not cover this field.
        found[receipt.attempt_id].append(receipt)
    return dict(found)


def _stored_cost(attempt: Attempt, role: str) -> tuple[float | None, int | None]:
    meta = attempt.metadata
    try:
        usd = float(meta.get("cost_usd", "0"))
        prompt, completion = (int(meta.get(f"{k}_tokens", "0")) for k in ("prompt", "completion"))
    except ValueError:
        raise BridgeError(f"{role}: an attempt has an invalid stored cost") from None
    if not 0 <= usd <= 1e15 or min(prompt, completion) < 0:
        raise BridgeError(f"{role}: an attempt has an invalid stored cost")
    # A stored zero may be a free route or a missing count, so it is not a measurement.
    failed_call = meta.get("run_status") == "llm_error"
    counted = prompt and completion and not failed_call and "referee_stopped" not in meta
    return (
        usd if usd > NOMINAL_USD and not failed_call else None,
        prompt + completion if counted else None,
    )


# Decisions -----------------------------------------------------------------


def _item(rule: str, anchor: object, **fields: object) -> DecisionItem:
    """An item whose id depends only on the rule and on what triggered it."""
    try:
        return DecisionItem.model_validate(
            {"item_id": f"{rule}-{canonical_sha256([rule, anchor])[:24]}", **fields}
        )
    except ValidationError as error:
        raise BridgeError(f"a decision: {_reason(error, DecisionItem)}") from None


def _dollars(usd: float) -> str:
    return f"${usd:,.2f}" if usd >= 0.01 or usd == 0 else f"${usd:.6f}"


def _run_items(run: _Run) -> Iterator[DecisionItem]:
    trace = run.trace
    if trace is None:
        return
    where = f"Run {trace.run_id}, {run.kind.value} task."
    if trace.finished is not None and trace.segments:
        summary = trace.finished.payload.get("summary")
        stop = cast(Payload, summary).get("stop_reason") if isinstance(summary, dict) else None
        cap = trace.segments[-1].cap or 0.0
        if stop in _BUDGET_STOPS:
            micros = math.ceil(round(cap * 1e6, 3))
            early = stop == _BUDGET_STOPS[1]
            yield _item(
                "budget-stop",
                [trace.run_id, trace.finished.event_sha256],
                category=DecisionCategory.SPEND_GO if micros else DecisionCategory.SPEC_TRADEOFF,
                urgency=1,
                title=f"{run.arm}: the run stopped at its {_dollars(cap)} budget",
                context=where + (" Not even one more model call fitted." if early else ""),
                recommendation="Raise the cap before running again."
                if early
                else "Approve one more run with the same cap, or reject to end this arm here.",
                impact="No further attempts are made until this is decided.",
                cost_usd_micros=micros,
                created_at=_time(trace.finished.ts_ms, trace.role),
            )
    for segment in trace.segments:
        total = 0.0
        for event, usd in segment.spent:
            total += usd
            if segment.cap is None or total <= segment.cap * OVERRUN_RATIO + 1e-6:
                continue
            yield _item(
                "budget-overrun",
                [trace.run_id, segment.started.event_sha256],
                category=DecisionCategory.NOVEL_FAILURE,
                urgency=0,
                title=f"{run.arm}: spend passed the {_dollars(segment.cap)} budget cap",
                context=f"{where} Finished attempts had cost {_dollars(total)} by then.",
                recommendation="Stop this arm and find out why the cap did not hold.",
                impact="Until then the cap does not limit what this arm can spend.",
                cost_usd_micros=0,
                created_at=_time(event.ts_ms, trace.role),
            )
            break
    for rollout in trace.split()[0]:
        judged = rollout.judged
        if judged is None or judged.verdict is not Verdict.REJECTED_VACUOUS:
            continue
        yield _item(
            "vacuous-oracle",
            [trace.run_id, judged.attempt_id],
            category=DecisionCategory.NOVEL_FAILURE,
            urgency=1,
            title=f"{run.arm}: an attempt was rejected because its check was vacuous",
            context=f"{where} First such attempt: {judged.attempt_id[:12]}.",
            recommendation="Review the verifier and its hostile mutants before trusting more passes.",
            impact="A verifier that accepts broken code can also pass attempts that solve nothing.",
            cost_usd_micros=0,
            created_at=_time(rollout.ts_ms, trace.role),
        )
        break  # One item per run: the verifier is the question, not each attempt.


def _series_items(
    series: FrontierSeries, times: Mapping[str, datetime | None]
) -> Iterator[DecisionItem]:
    metric, points = series.metric, series.points
    best = series.running_best()[-1]
    where = f"Model {series.model_version}, {series.run_kind.value.replace('_', ' ')}."
    stalled = 0
    for outcome in reversed(series.outcomes()):
        if outcome is Outcome.ADVANCE:
            break
        stalled += 1
    done = best == metric.target or metric.better(best, metric.target)
    # Attempts at different transfer problems do not share a frontier that could stall.
    if series.run_kind is RunKind.REPEAT_TASK and stalled >= PLATEAU_ATTEMPTS and not done:
        first = len(points) - stalled
        yield _item(
            "plateau",
            [series.series_id, points[first].point_id],
            category=DecisionCategory.SPEC_TRADEOFF,
            urgency=2,
            title=f"{series.ablation_group}: no progress in {PLATEAU_ATTEMPTS} attempts",
            context=f"{where} The best score is {best:g} and the target is {metric.target:g}.",
            recommendation="Stop this arm, or change its model, prompt or target before it goes on.",
            impact="Each further attempt costs money and has lately gained nothing.",
            cost_usd_micros=0,
            created_at=times[points[first + PLATEAU_ATTEMPTS - 1].point_id],
        )
    streak = list[str]()
    for point in points:
        if point.evidence_level is EvidenceLevel.VERIFIED_ORACLE:
            streak.clear()
        elif point.verdict is Verdict.PASS:
            streak.append(point.point_id)
        elif len(streak) < UNVERIFIED_PASSES:
            streak.clear()  # A full streak stays, as a failure does not verify its passes.
    if len(streak) >= UNVERIFIED_PASSES:
        yield _item(
            "unverified-passes",
            [series.series_id, streak[0]],
            category=DecisionCategory.SPEC_TRADEOFF,
            urgency=1,
            title=f"{series.ablation_group}: {UNVERIFIED_PASSES} passes in a row are below E4",
            context=f"{where} None of them is a verified oracle result.",
            recommendation="Replay the best of them on an accepted Witness before using the score.",
            impact="The curve may show progress that a trusted replay would not confirm.",
            cost_usd_micros=0,
            created_at=times[streak[UNVERIFIED_PASSES - 1]],
        )


_UNDECIDED: dict[str, object] = {
    "status": DecisionStatus.PENDING,
    "decided_at": None,
    "decision_note": "",
    "revision": 0,
    "last_transition_ts": None,
}


def _merge(inbox: DecisionInbox, items: Iterable[DecisionItem]) -> DecisionInbox:
    """Add new items. One that is already there keeps its decision, but must be the same item."""
    known = {item.item_id: item for item in inbox.items}
    for item in items:
        old = known.get(item.item_id)
        if old is None:
            try:
                inbox = inbox.add(item)
            except DashboardError as error:
                raise BridgeError(f"inbox: {error}") from None
        elif DecisionItem.model_validate({**dict(old), **_UNDECIDED}) != item:
            raise BridgeError("inbox: an item differs from the one that the runs give")
    return inbox


# Dashboard -----------------------------------------------------------------


@dataclass(frozen=True)
class _Chunk:
    """The rows of one run, and when it began and ended."""

    run: _Run
    began: datetime
    ended: datetime
    rows: list[Episode]


def _in_order(chunks: Iterable[_Chunk]) -> list[_Chunk]:
    """Runs by start time. Runs of one arm form one curve, so they must not overlap."""
    ordered = sorted(chunks, key=lambda c: (c.began, c.ended, c.run.arm, c.rows[0].point_id))
    curves = Counter((chunk.run.kind, chunk.run.arm) for chunk in ordered)
    for chunk in ordered:
        # Its times are those of its receipts, which do not show when the run was going.
        if chunk.run.trace is None and curves[chunk.run.kind, chunk.run.arm] > 1:
            raise BridgeError(
                f"{chunk.run.role}: without telemetry it cannot join another run of the same arm"
            )
    ends = dict[tuple[EpisodeKind, str], datetime]()
    for chunk in ordered:
        key = chunk.run.kind, chunk.run.arm
        if key in ends and chunk.began < ends[key]:
            raise BridgeError(f"{chunk.run.role}: overlaps another run of the same arm in time")
        ends[key] = chunk.ended
    return ordered


def _notes(rows: _Rows, dropped: Mapping[str, int]) -> Iterator[str]:
    """What the page would otherwise leave out silently."""
    if rows.flying:
        yield (
            f"Episodes still in flight, not shown: {rows.flying}, "
            f"with {_dollars(rows.flying_usd)} of recorded model cost."
        )
    for axis, count in dropped.items():
        if count:
            yield f"Curves without {axis}, because an attempt lacks it: {count}."
    if rows.ledger_only:
        yield (
            f"Runs without telemetry: {rows.ledger_only}. "
            "Episodes that submitted nothing are missing there, and so is their cost."
        )
    if rows.bare:
        yield f"Runs whose receipts could not be matched to a patch: {rows.bare}."
    if rows.proofs.unsigned_failures:
        yield f"Failures without a Witness signature: {rows.proofs.unsigned_failures}."
    yield from unpinned_note(rows.proofs.named, rows.proofs.pubkeys)


def _with_warnings(rows: _Rows, source: str, notes: Sequence[str]) -> str:
    """Add what the telemetry cannot show. The operator's own words give way, visibly."""
    if rows.unfinished:
        notes = [*notes, f"Partial runs: {rows.unfinished}."]
    if rows.untracked:
        notes = [*notes, f"May hide lost events: {rows.untracked} runs."]
    room = MAX_SOURCE - len(" ".join(["", *notes]))
    if len(source) > room:
        if find_leaks(source) or detect_credential(source) is not None:
            raise BridgeError("source: holds a credential or an identifier not for publication")
        source = f"{source[: max(0, room - 3)].rpartition(' ')[0].rstrip()}..."
    return " ".join([source, *notes])


def collect(
    runs: Sequence[RunInput],
    goals: Mapping[EpisodeKind, Goal],
    *,
    title: str,
    source: str,
    witness_pubkeys: Sequence[str] = (),
    ledger_only: bool = False,
    inbox: Path | None = None,
    receipt_log: Path | None = None,
    as_of: datetime | None = None,
) -> LossCurveDashboard:
    """Read every run and return a validated dashboard, or refuse all of them.

    ``ledger_only`` admits runs without telemetry, whose failed episodes left no cost behind.
    """
    if not 1 <= len(runs) <= MAX_RUNS:
        raise BridgeError(f"runs: expected 1 to {MAX_RUNS}")
    if not all(_HEX64.fullmatch(key) for key in witness_pubkeys):
        raise BridgeError("witness-pubkey: expected 64 lowercase hex characters")
    rows = _Rows(goals, _Proofs(tuple(witness_pubkeys)))
    chunks, seen = list[_Chunk](), set[str]()
    for number, given in enumerate(runs, 1):
        try:
            run = _load_steady(given, f"run {number}", ledger_only)
        except PackagerError as error:
            raise BridgeError(str(error)) from None
        if run.trace is not None:
            if run.trace.run_id in seen:
                raise BridgeError(f"{run.role}: the same run is given twice")
            seen.add(run.trace.run_id)
        start = len(rows.rows)
        began, ended = rows.add_run(run)
        chunks.append(_Chunk(run, began, ended, rows.rows[start:]))
    chunks = _in_order(chunks)
    rows.rows = [row for chunk in chunks for row in chunk.rows]
    dropped = rows.level()
    proofs = rows.proofs.named
    series = rows.series()

    times = {row.point_id: row.recorded_at for row in rows.rows}
    decisions = DecisionInbox()
    if inbox is not None:
        decisions = _parse(DecisionInbox, _read_file(inbox, MAX_JSON_BYTES, "inbox"), "inbox")
    derived = [item for chunk in chunks for item in _run_items(chunk.run)]
    derived += [item for one in series for item in _series_items(one, times)]
    decisions = _merge(decisions, derived)
    if receipt_log is not None:
        log = _read_file(receipt_log, MAX_LOG_FILE_BYTES, "apply-receipts")
        decisions = apply_receipt_log(decisions, parse_receipt_log(log))

    latest = max(
        [
            *(chunk.ended for chunk in chunks),
            *(_utc(receipt.verified_at, "receipts") for receipt in proofs),
            *(item.last_transition_ts or item.created_at for item in decisions.items),
        ]
    )
    as_of = latest if as_of is None else as_of
    if as_of.utcoffset() is None:
        raise BridgeError("as-of: needs a timezone")
    if as_of < latest:
        raise BridgeError("as-of: earlier than the latest time in the inputs")
    notes = list(_notes(rows, dropped))
    try:
        board = LossCurveDashboard(
            title=title,
            source=" ".join([source, *notes]),
            as_of=as_of,
            series=series,
            inbox=decisions,
        )
        # Only now, so that an invalid source is refused and not shortened into a valid one.
        return LossCurveDashboard.model_validate(
            {**dict(board), "source": _with_warnings(rows, source, notes)}
        )
    except ValidationError as error:
        raise BridgeError(f"dashboard: {_reason(error, LossCurveDashboard)}") from None
    except OverflowError:
        raise BridgeError("as-of: out of range") from None


# Command line --------------------------------------------------------------


def _run_argument(kind: EpisodeKind) -> Callable[[str], RunInput]:
    def parse(text: str) -> RunInput:
        arm, found, path = text.partition("=")
        named = bool(found and _ARM.fullmatch(arm))
        if not (path if named else text):  # An empty path would mean the current directory.
            raise argparse.ArgumentTypeError("the run directory is empty")
        return RunInput(Path(path), kind, arm) if named else RunInput(Path(text), kind)

    return parse


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m swarmlab.telemetry.loss_curve_bridge",
        description="Build the static loss-curve and decision-inbox page from run directories.",
        allow_abbrev=False,
    )
    for kind, what in (
        (EpisodeKind.REPEAT, "run on the task itself"),
        (EpisodeKind.TRANSFER, "run on a new task"),
    ):
        prefix = "" if kind is EpisodeKind.REPEAT else "transfer-"
        parser.add_argument(
            f"--{kind.value}",
            type=_run_argument(kind),
            action="append",
            default=[],
            metavar="[ARM=]DIR",
            help=f"{what}; without ARM, its meta.json names the arm; repeatable",
        )
        parser.add_argument(
            f"--{prefix}target", type=float, metavar="SCORE", help="score that counts as solved"
        )
        parser.add_argument(
            f"--{prefix}baseline", type=float, metavar="SCORE", help="if the ledger has none"
        )
        parser.add_argument(f"--{prefix}metric-name", metavar="NAME", help="if there is no ledger")
        parser.add_argument(
            f"--{prefix}direction",
            choices=[direction.value for direction in MetricDirection],
            help="if there is no ledger",
        )
        parser.add_argument(f"--{prefix}unit", default="")
    parser.add_argument(
        "--witness-pubkey",
        action="append",
        default=[],
        metavar="HEX",
        help="trusted Witness key, 64 lowercase hex; passes must then be signed by one of them",
    )
    parser.add_argument(
        "--ledger-only",
        action="store_true",
        help="accept runs without telemetry, although failed episodes are then missing",
    )
    parser.add_argument("--inbox", type=Path, metavar="JSON", help="decision inbox to add to")
    parser.add_argument(
        "--apply-receipts", type=Path, metavar="JSONL", help="copied decision receipts, in order"
    )
    parser.add_argument("--title", required=True)
    parser.add_argument("--source", required=True, help="where the numbers come from")
    parser.add_argument(
        "--as-of",
        type=datetime.fromisoformat,
        metavar="TIME",
        help="page date with timezone, by default the latest time in the inputs",
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="must not exist yet")
    return parser


def _goals(args: argparse.Namespace) -> dict[EpisodeKind, Goal]:
    options, goals = cast(dict[str, object], vars(args)), dict[EpisodeKind, Goal]()
    for kind, prefix in ((EpisodeKind.REPEAT, ""), (EpisodeKind.TRANSFER, "transfer_")):
        target = options[f"{prefix}target"]
        if target is None:
            continue
        direction = options[f"{prefix}direction"]
        goals[kind] = Goal(
            target=cast(float, target),
            baseline=cast(float | None, options[f"{prefix}baseline"]),
            metric_name=cast(str | None, options[f"{prefix}metric_name"]),
            direction=None if direction is None else MetricDirection(direction),
            unit=cast(str, options[f"{prefix}unit"]),
        )
    return goals


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    runs = cast(list[RunInput], [*args.repeat, *args.transfer])
    try:
        output = args.out_dir.resolve()
        if any(output.is_relative_to(run.path.resolve()) for run in runs):
            raise BridgeError("out-dir: lies inside a run directory")
        board = collect(
            runs,
            _goals(args),
            title=args.title,
            source=args.source,
            witness_pubkeys=args.witness_pubkey,
            ledger_only=args.ledger_only,
            inbox=args.inbox,
            receipt_log=args.apply_receipts,
            as_of=args.as_of,
        )
        export_dashboard(board, args.out_dir)
    except (OSError, RuntimeError):  # A symlink loop is a RuntimeError in Python 3.12.
        sys.stderr.write("error: a path cannot be read or written\n")
        return 1
    except ValueError as error:
        sys.stderr.write(f"error: {error}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
