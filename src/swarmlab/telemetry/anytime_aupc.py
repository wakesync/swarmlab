"""Did technique X reach the target sooner or cheaper than technique Y?

Reads a finished ``rsi/bakeoff.py`` study root without changing it:

======================================  ==============================================
``attempts/<run_id>.jsonl``             launch record: arm, pack, seed, budget and
                                        problem digest, written before the run starts
``<run_id>/telemetry.sqlite``           ``FleetRunner`` events in a ``TelemetryStore``
``<run_id>/status.json``                ``FleetRunner.write_status``
``<run_id>/ledger/ledger.sqlite3``      problem, attempts, receipts and their batches
======================================  ==============================================

The older one-file-per-record ledger is not read.

Here "anytime" refers to anytime performance-cost curves (AUPC), evaluated on a finished study. The
decision is a fixed-sample paired bootstrap plus a conservative bounded-difference test. It is not
anytime-valid: there is no sequential stopping rule and no confidence sequence. Fix the number of
pairs in advance, and do not repeat the analysis on a growing study until a winner appears.

``rsi/controlled_ab.py`` (added to main by PR #250) answers a similar question another way. It runs
a new trial through a trusted adapter, under one pack lock with fixed caps, holds the last best
verified score to the cap, and applies a sign test to who won each seed. Use it when the trial can
still be planned. Use this module for bake-offs that already ran: it reads what the fleet recorded,
handles several problems and early stops, and compares how large the differences are.

Identity: the launch record, ledger, telemetry and budget cap of a run must agree with each other.
Each attempt must belong to the same episode in its events, in the final legs and in
``status.json``. Its receipts must support the score that the runner recorded for it. Events of an
episode must lie between the run's start and the episode's own ``leg.completed``, if that was
recorded, and keep the runner's order: VM start, each model turn before the tools it called, VM end,
verification start, screen, verdict. A verdict cannot be stamped before its receipts'
``verified_at``. Nothing may change sides with a verdict in event order but not in time. The runner
sends at most one frontier update per verdict, after it, so there can never be more updates than
verdicts so far.

Only a stale-patch port calls the model after VM end. Such late turns count when they happened. They
must follow a turn of the session, continue its numbers without a gap, call no tool and precede the
episode's verification start and screen. If there are any, there must be exactly as many as the
``stale_port_attempted`` of the episode's own ``leg.completed``: a port without a turn may be a
failed call of unknown price. If that event is lost, or its ``stale_port_attempted``,
``stale_port_succeeded`` or ``stale_rebase_merged`` is missing or not a count, or more ports
succeeded than were attempted, no late turn is allowed. The counters are compared with nothing else.
So if a port has no turn, because its call failed or did not fit the budget, a session turn that
slipped behind VM end can pass for it unnoticed, unless a tool event follows that turn. If no late
turn is recorded at all, a port without a turn is not noticed here either; only the episode's status
or the budget meter can then show a failed call.

Three records limit how the events of different episodes interleave. A screen whose ``reference`` is
not the baseline must follow the screen of an attempt that was published with that score, and cannot
be stamped before the receipts of that attempt. For a published screen attempt, only sources earlier
in ledger order qualify. For an unpublished one, any source may qualify. One matching source whose
screen and receipts fit is enough; we do not check its predecessors. The attempt's verdict event may
still come later, and a reference may be out of date, so neither is a conflict. For each event with
a FleetRunner ``agent_id``, we take the worker slot and episode number from that tag alone. We check
that a turn, screen or verdict does not follow an event of a later episode on the same slot. With
queued verification, or if status is unavailable, only turns must pass that check. An absent or
unrecognized tag skips the check for that event even if other events identify its slot. A turn can
then move across a verdict unnoticed, including one that supplied its seed. A screen cannot be
stamped before its own attempt was created.

Within an episode, ``witness.saved`` with the reason ``screen_below_promotion_bar`` must follow an
answered screen of the same attempt. It is not a call itself. Other reasons for it say nothing about
a screen.

These time checks assume that the coordinator's clock, which stamps attempts, receipts and events,
never steps back. If it does, a healthy run can lose axes or be excluded, because that looks the
same as a wrong stamp. Only ``tick`` comes from a clock that cannot go back.

The run's start must be its first event. A run that recorded anything earlier is excluded, even if
that was only the runner's warning about a missing Witness host.

What remains trusted is the interleaving that none of this fixes. An event that was moved and given
a fitting new time is then not noticed if it still lies between its own episode's neighbouring
events. That can shift a result: by a screen or a verdict, and by a model turn that no tool event
follows. Any event may also be lost, and the order that it showed is then no longer checked.

Several records could show more about that order, but are not compared with it: seeds, seed scores
and attempt parents, ledger publication order apart from that screen-reference check, final leg
order, the attempt that a frontier update or niche event names, the references in
``niche_reference`` and ``witness.saved``, board posts and reads, and Witness admission timings. So
a screen that beat only a niche score, for example, may be moved before the publication of that
score without notice.

Token counts of an episode that submitted nothing are trusted too. None of the records is signed, so
someone who rewrites all of them consistently is not detected either.

Records that no result depends on are not compared at all: the score in a frontier update, promotion
decisions, screened patch digests, worker identities beyond the slot and episode number, and Witness
identities.

The arm and the seed of a run come only from its launch record, which is trusted: no other record
repeats them, so swapped labels would swap the result unnoticed. It does not say which models were
planned, so that cannot be compared either.

The writer records no study id and no pack lock digest. Matching names, seeds and problem digests
therefore cannot prove that two runs belong to one study. The problem digest covers the base commit,
verifier command and frozen paths. If launch records do carry ``pack_lock_sha256``, all runs of a
problem must agree on it. The launch record's ``observation_digest`` is not recomputed here:
``rsi/bakeoff.py --report`` does that.

What the events can supply, per axis:

- ``usd``: ``cost_usd`` of each model turn, summed in whole picodollars. Every call must have a
  metered price, or unmetered work would look like a saving. The axis is therefore unavailable if
  any turn is free, is booked at a reserved ceiling (``held``), or has a price of zero or a nominal
  one of at most 1e-7 dollars. A failed call or a referee event makes it unavailable too, whatever
  the budget meter says: neither has a turn event with a price. So does a run with model turns
  whose total in ``status.json`` is zero.
- ``tokens``: prompt plus completion tokens of each turn. The runner writes a missing count as 0,
  so a zero count makes the axis unavailable, as does a failed call or a referee event.
- ``witness_calls``: verifications that a Witness answered, read from each receipt, and screens that
  it answered, read from their events. Hostile-mutant replays inside one verification are not
  recorded one by one, so not counted.
- ``wall_s``: event time since the run started. A writer thread stamps it slightly late.

The runner leaves a gap in the event numbers where it lost events, and a run with a gap is refused.
Older runs show no gap, which the report says. Turn numbers must therefore also start at 0 without
gaps in every episode, and match the totals stored with each submitted attempt. What remains
invisible in an older run is the loss of the last free turns of an episode that submitted nothing,
of a free referee's only event, or of every screen event. ``contracts/telemetry_stream.py`` lists
the losses that leave no mark in newer runs either.

Costs count every attempt, passed or not. Progress counts only attempts whose receipts pass. With
more than one replicate, each receipt must name its own Witness run, or the attempt is unverified. A
receipt listed twice is refused. Ledgers older than those run ids therefore count only attempts
with a single receipt.

Receipts: the Witness signature covers problem, base commit, patch, command, environment, metric,
outcome and ``security_acceptance``. Among the fields it does not cover are ``attempt_id``,
``evidence_level``, ``sandbox_kind`` and ``verified_at``. An attempt is therefore tied to a signed
receipt by its patch digest. ``verified_at`` only serves to refuse a verdict that precedes it, or a
screen that refers to its score too early.
An unsigned receipt only shows that its content still matches its identifier: anyone who can write
the ledger could have made it. It therefore supports at most ``LIMITED`` evidence, and none at all
once the caller names trusted keys. Costs, event order and launch records are never signed.

Statistics: one run is one observation, and runs pair by problem and seed. Progress is the best
verified score so far, as a fraction of the way from the baseline to the target, held within 0
and 1. Both metrics stop at the pair's horizon, the smaller of the two final costs, so nothing is
extrapolated. Differences are divided by the horizon, so each lies between -1 and 1 and positive
favours X. A run that never reached the target is censored at the cost it really used.

The reported interval is a paired percentile bootstrap, stretched by the Student correction. It is
approximate: it cannot see a rare large loss that the sample happens to miss. It never names a
winner alone. ``conservative_p`` must agree, and that test holds for any independent differences
between -1 and 1.

The rule is safe but weak in small studies. On one fixed problem with independent pairs, constant
savings and no exclusions, 20 pairs need a saving of about 25 percent of the shared budget to name a
winner, 50 pairs about 10 percent, and 200 pairs about 2.5 percent. With 20 or more usable problems
each problem's mean counts once, however many pairs it has, so 200 pairs over 20 problems still need
about 25 percent. The bake-off default of eight pools on one problem can never name a winner.

The shared budget is the pair's horizon. Noise, exclusions and problems of unequal size can raise
those figures; tests/test_anytime_aupc.py has measured rates for noisy savings. Seeds pair the runs,
but do not make them independent.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import shlex
import sqlite3
import stat
from collections import Counter, defaultdict
from collections.abc import Generator, Iterable, Mapping, Sequence
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from statistics import NormalDist, fmean
from typing import Final, Literal, cast, get_args

from swarmlab.contracts import (
    Attempt,
    EvidenceLevel,
    LedgerError,
    LedgerStore,
    MetricDirection,
    ProblemSpec,
    SandboxKind,
    Verdict,
    VerificationReceipt,
    attempt_id_matches_content,
    canonical_sha256,
    receipt_id_matches_content,
    sha256_text,
)
from swarmlab.contracts.ledger_db import DB_NAME, SCHEMA_VERSION, STOP_SCHEMA_VERSION
from swarmlab.contracts.models import receipt_evidence_supported
from swarmlab.contracts.telemetry_stream import UNTRACKED, check_stream
from swarmlab.telemetry.limits import confined, read_artifact
from swarmlab.telemetry.schema import EventKind, SwarmEvent

__all__ = [
    "AXES",
    "METRICS",
    "MIN_PAIRS",
    "MIN_PAIRS_PER_PROBLEM",
    "Axis",
    "ComparisonRefused",
    "Metric",
    "Plan",
    "Report",
    "analyze",
    "bootstrap_interval",
    "conservative_p",
    "normalized_area",
    "progress",
    "render_json",
    "render_markdown",
]

type Axis = Literal["usd", "tokens", "witness_calls", "wall_s"]
type Metric = Literal["cost_to_target", "aupc"]
type VerdictName = Literal["x_better", "y_better", "inconclusive", "insufficient_data"]
type Row = dict[str, object]

AXES: Final[tuple[Axis, ...]] = get_args(Axis.__value__)
METRICS: Final[tuple[Metric, ...]] = get_args(Metric.__value__)
SCHEMA: Final = "swarmlab.anytime-aupc.v1"

# From the simulated coverage of bootstrap_interval(), tabled in tests/test_anytime_aupc.py.
MIN_PAIRS: Final = 20
MIN_PAIRS_PER_PROBLEM: Final = 5
DRAWS: Final = 4000
LEVEL: Final = 0.95

MAX_RUNS: Final = 4096
MAX_LAUNCH_BYTES: Final = 64 * 1024
MAX_STATUS_BYTES: Final = 16 * 1024 * 1024
MAX_DB_BYTES: Final = 256 * 1024 * 1024
MAX_ROWS: Final = 200_000
MAX_DECODED_BYTES: Final = 256 * 1024 * 1024
MAX_FIELD_BYTES: Final = 16 * 1024 * 1024
MAX_SQL_TICKS: Final = 1_000_000  # One per 1,000 SQLite steps.
MAX_USD: Final = 1e9
MAX_COUNT: Final = 2**53

_NAME: Final = re.compile(r"[a-z0-9][a-z0-9._-]{0,127}")
_HEX64: Final = re.compile(r"[0-9a-f]{64}")
_PLANNED_STOPS: Final = ("episodes complete", "cluster budget exhausted")
# The runner also says this when the budget left over is too small for another call.
_NO_CALL_FITS: Final = "budget exhausted before first call"
# Whole units per axis, so that equal costs compare equal: picodollars and milliseconds.
_UNITS: Final[dict[Axis, int]] = {
    "usd": 10**12,
    "tokens": 1,
    "witness_calls": 1,
    "wall_s": 1000,
}
_METER_STEP: Final = 10**4  # status.json rounds the meter to eight decimals.
# A paid turn at or below this many dollars has a placeholder price, not a metered one.
_NOMINAL_USD: Final = 1e-7
_EPSILON: Final = 1e-9  # Rounding noise must not decide a winner.
# Fixed in advance, as conservative_p() requires.
_BETS: Final = (0.5, 0.75, 0.95)
ANYTIME_NOTE: Final = (
    "Anytime refers to anytime performance-cost curves (AUPC), evaluated on a finished study. The "
    "decision is a fixed-sample paired bootstrap plus a conservative bounded-difference test. It "
    "is not anytime-valid: there is no sequential stopping rule and no confidence sequence."
)
# Held to the real functions by a test.
POWER_NOTE: Final = (
    "The rule is safe but weak in small studies. On one fixed problem with independent pairs, "
    "constant savings and no exclusions, 20 pairs need a saving of about 25 percent of the shared "
    "budget to name a winner, 50 pairs about 10 percent, and 200 pairs about 2.5 percent. With 20 "
    "or more usable problems each problem's mean counts once, however many pairs it has, so 200 "
    "pairs over 20 problems still need about 25 percent. The bake-off default of eight pools on "
    "one problem can never name a winner."
)
# Environment digests from harness/live_agent.py, which this layer may not import.
_NOT_EXECUTED: Final = sha256_text("swarmlab:remote-witness:not-executed:v1")
_UNATTESTED: Final = sha256_text("swarmlab:remote-witness:unattested:v1")
# An episode can end like this before its first completed model turn.
_TURNLESS: Final = ("worker_error", "budget_exhausted", "llm_error")
_LOW_EVIDENCE: Final = "evidence below the floor"
_BAD_SIGNATURE: Final = "signature is invalid or its key is not trusted"
_NO_PROOF: Final = "evidence has no signed proof"
_TURN_ORDER: Final = "a model turn is missing or out of order within its own episode"
_LATE_VERDICT: Final = "a frontier update precedes the verdict that caused it"
_NOT_SEPARATE: Final = "replicates are not shown to be separate Witness runs"
# What a misplaced event of each kind can change.
type _Kind = Literal["turn", "screen", "verdict"]
_CHANGES: Final[dict[_Kind, tuple[Axis, ...]]] = {
    "turn": ("usd", "tokens"),
    "screen": ("witness_calls",),
    "verdict": AXES,
}
_SAVED_BY_SCREEN: Final = ("witness.saved", "screen_below_promotion_bar")
_LAUNCH_KEYS: Final = {"run_id", "arm", "pack", "seed", "budget", "problem_digest"}
_LEDGER_TABLES: Final = {
    "meta": "key TEXT, value TEXT",
    "records": "kind TEXT, id TEXT, body BLOB",
    "batches": "seq INTEGER, publication_id TEXT, problem_id TEXT, attempt_id TEXT, "
    "receipt_ids TEXT, decision TEXT",
}
_EVENT_TABLES: Final = {
    "events": "run_id TEXT, seq INTEGER, tick INTEGER, kind TEXT, event_json TEXT, "
    "event_sha256 TEXT",
}


class ComparisonRefused(ValueError):
    """The two arms must not be compared. The message never quotes file contents."""


class _Unusable(ValueError):
    """One run cannot be observed. The message is fixed text, safe to report."""


@dataclass(frozen=True)
class Plan:
    """What the caller fixes before looking at the results."""

    arm_x: str
    arm_y: str
    targets: Mapping[str, float]
    primary_axis: Axis
    primary_metric: Metric
    evidence_floor: EvidenceLevel = EvidenceLevel.LIMITED
    min_replicates: int = 1
    trusted_keys: tuple[str, ...] = ()
    require_signed: bool = False
    seed: int = 0

    def __post_init__(self) -> None:
        if self.arm_x == self.arm_y:
            raise ComparisonRefused("the two arms must differ")
        if not all(_NAME.fullmatch(name) for name in (self.arm_x, self.arm_y, *self.targets)):
            raise ComparisonRefused("invalid arm or problem name")
        if self.primary_axis not in AXES or self.primary_metric not in METRICS:
            raise ComparisonRefused("unknown primary axis or metric")
        if not all(math.isfinite(value) for value in self.targets.values()):
            raise ComparisonRefused("targets must be finite")
        if self.evidence_floor < EvidenceLevel.LIMITED:
            raise ComparisonRefused("the evidence floor cannot be below limited")
        if self.min_replicates < 1:
            raise ComparisonRefused("at least one replicate is required")
        if not all(_HEX64.fullmatch(key) for key in self.trusted_keys):
            raise ComparisonRefused("a trusted key must be 64 lowercase hex digits")
        if self.require_signed and not self.trusted_keys:
            raise ComparisonRefused("requiring signatures needs at least one trusted key")

    @property
    def signatures_required(self) -> bool:
        """Naming trusted keys is enough: an unsigned receipt matches none of them."""
        return self.require_signed or bool(self.trusted_keys)


@dataclass(frozen=True)
class PairResult:
    """One pair on one axis. ``cost`` is None when that run never reached the target."""

    problem: str
    seed: int
    excluded: str | None
    horizon: float | None = None
    end_x: float | None = None
    end_y: float | None = None
    cost_x: float | None = None
    cost_y: float | None = None
    aupc_x: float | None = None
    aupc_y: float | None = None
    # Positive favours X. Fractions of the horizon.
    cost_saving: float | None = None
    aupc_gain: float | None = None


@dataclass(frozen=True)
class ArmOnAxis:
    """Over the usable pairs of one axis."""

    reached: int
    reached_within_horizon: int
    censored: int
    mean_cost_capped_at_horizon: float | None
    mean_aupc: float | None


@dataclass(frozen=True)
class Comparison:
    metric: Metric
    exploratory: bool
    verdict: VerdictName
    reason: str
    estimate: float | None
    ci_low: float | None
    ci_high: float | None
    # Two-sided. A winner needs at most 1 - LEVEL here as well as an interval clear of zero.
    conservative_p: float | None


@dataclass(frozen=True)
class AxisReport:
    axis: Axis
    usable_pairs: int
    exclusions: dict[str, int]
    resampled: str
    x: ArmOnAxis
    y: ArmOnAxis
    comparisons: tuple[Comparison, ...]
    pairs: tuple[PairResult, ...]


@dataclass(frozen=True)
class ArmRuns:
    name: str
    launched: int
    unusable: dict[str, int]
    attempts: int
    verified: int
    verified_with_trusted_signature: int
    unverified: dict[str, int]
    stops: dict[str, int]
    # Episodes that a plateau referee ended, whatever the run's own stop reason says.
    referee_stopped_episodes: int
    turn_cost_sources: dict[str, int]


@dataclass(frozen=True)
class ProblemInfo:
    problem_sha256: str
    direction: str | None
    baseline: float | None
    target: float


@dataclass(frozen=True)
class Report:
    schema: str
    verdict: VerdictName
    reason: str
    claim: str
    primary_axis: Axis
    primary_metric: Metric
    x: ArmRuns
    y: ArmRuns
    problems: dict[str, ProblemInfo]
    planned_pairs: int
    min_pairs: int
    min_pairs_per_problem: int
    confidence_level: float
    bootstrap_draws: int
    seed: int
    evidence_floor: str
    min_replicates: int
    signatures_required: bool
    axes: tuple[AxisReport, ...]
    notices: tuple[str, ...]


# ---------------------------------------------------------------------------
# Untrusted input
# ---------------------------------------------------------------------------


def _reject_constant(_: str) -> object:
    raise ValueError("non-finite number")


def _unique(items: list[tuple[str, object]]) -> Row:
    row = dict(items)
    if len(row) != len(items):
        raise ValueError("repeated key")
    return row


def _object(raw: str | bytes) -> Row:
    value: object = json.loads(raw, parse_constant=_reject_constant, object_pairs_hook=_unique)
    return _row(value)


def _row(value: object) -> Row:
    if not isinstance(value, dict):
        raise ValueError("expected an object")
    return cast(Row, value)


def _amount(value: object) -> float | None:
    """A finite, non-negative number, or None."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) and number >= 0 else None


def _count(value: object) -> int | None:
    return value if type(value) is int and 0 <= value < MAX_COUNT else None


@dataclass(frozen=True)
class _Launch:
    run_id: str
    arm: str
    pack: str
    seed: int
    budget: float
    problem_sha256: str
    lock_sha256: str | None
    failed: bool

    @property
    def block(self) -> tuple[str, int]:
        return self.pack, self.seed


def _read_launch(root: Path, name: str) -> _Launch:
    try:
        raw = read_artifact(root, Path("attempts") / name, MAX_LAUNCH_BYTES)
        rows = [_object(line) for line in raw.splitlines() if line.strip()]
    except (ValueError, RecursionError):
        raise ComparisonRefused("a launch record is unreadable or invalid") from None
    if not 1 <= len(rows) <= 2:
        raise ComparisonRefused("a launch record does not describe exactly one launch")
    start = rows[0]
    if start.keys() - {"pack_lock_sha256"} != _LAUNCH_KEYS:
        raise ComparisonRefused("a launch record has missing or unexpected fields")
    run_id, arm, pack = (start.get(key) for key in ("run_id", "arm", "pack"))
    seed, budget, lock = start.get("seed"), _amount(start.get("budget")), None
    digest = start.get("problem_digest")
    if not all(isinstance(v, str) and _NAME.fullmatch(v) for v in (run_id, arm, pack)):
        raise ComparisonRefused("a launch record has an invalid run, arm or problem name")
    if name != f"{run_id}.jsonl":
        raise ComparisonRefused("a launch record names another run, so a run id is duplicated")
    if type(seed) is not int or abs(seed) >= MAX_COUNT or budget is None:
        raise ComparisonRefused("a launch record has an invalid seed or budget")
    if not isinstance(digest, str) or not _HEX64.fullmatch(digest):
        raise ComparisonRefused("a launch record has no valid problem digest")
    if "pack_lock_sha256" in start:
        lock = start["pack_lock_sha256"]
        if not isinstance(lock, str) or not _HEX64.fullmatch(lock):
            raise ComparisonRefused("a launch record has an invalid pack lock digest")
    failed = len(rows) == 1  # The launcher itself was interrupted.
    if not failed:
        ((key, value), *others) = rows[1].items() or [("", None)]
        failed = key == "failure"
        sealed = key == "observation_digest" and _HEX64.fullmatch(str(value))
        if others or not isinstance(value, str) or not (failed or sealed):
            raise ComparisonRefused("a launch record does not end with an outcome")
    return _Launch(str(run_id), str(arm), str(pack), seed, budget, digest, lock, failed)


def _read_launches(root: Path, plan: Plan) -> dict[str, dict[tuple[str, int], _Launch]]:
    try:
        directory = confined(root, Path("attempts"))
        with os.scandir(directory) as found:
            names = sorted(e.name for e, _ in zip(found, range(MAX_RUNS + 1), strict=False))
    except (OSError, ValueError):
        raise ComparisonRefused("the study has no readable attempts directory") from None
    if len(names) > MAX_RUNS:
        raise ComparisonRefused("the study has too many launch records")
    arms: dict[str, dict[tuple[str, int], _Launch]] = {plan.arm_x: {}, plan.arm_y: {}}
    for name in names:
        if not name.endswith(".jsonl"):
            continue
        launch = _read_launch(root, name)
        if launch.arm not in arms:
            continue
        if launch.block in arms[launch.arm]:
            raise ComparisonRefused("two runs claim the same arm, problem and seed")
        arms[launch.arm][launch.block] = launch
    if not all(arms.values()):
        raise ComparisonRefused("an arm has no launch record")
    launches = [launch for runs in arms.values() for launch in runs.values()]
    for pack in {launch.pack for launch in launches}:
        same = [launch for launch in launches if launch.pack == pack]
        if len({launch.problem_sha256 for launch in same}) > 1:
            raise ComparisonRefused("problem digests differ between runs of one problem")
        if len({launch.lock_sha256 for launch in same}) > 1:
            raise ComparisonRefused("pack lock digests differ or are missing in some runs")
        if pack not in plan.targets:
            raise ComparisonRefused("a problem in the study has no target")
    for block, launch in arms[plan.arm_x].items():
        other = arms[plan.arm_y].get(block)
        if other is not None and other.budget != launch.budget:
            raise ComparisonRefused("the runs of a pair had different budgets")
    return arms


@dataclass(frozen=True)
class _Ledger:
    problem: ProblemSpec | None
    attempts: dict[str, Attempt]
    receipts: dict[str, VerificationReceipt]
    batches: dict[str, list[str]]


@contextmanager
def _database(
    root: Path, relative: Path, tables: Mapping[str, str]
) -> Generator[sqlite3.Connection]:
    """Open a closed database read-only, once its size, tables and columns are as expected.

    ``immutable=1`` keeps SQLite from creating sidecar files, but it also ignores existing ones, so
    a database that has any is refused.
    """
    name = relative.name
    try:
        path = confined(root, relative)

        def stamp() -> tuple[int, int, int]:
            try:
                info = os.lstat(path)  # Never the target of a link that was swapped in.
            except FileNotFoundError:
                raise _Unusable(f"no {name}") from None
            if not stat.S_ISREG(info.st_mode):
                raise _Unusable(f"{name} is not a regular file")
            if any(os.path.lexists(f"{path}{suffix}") for suffix in ("-wal", "-shm", "-journal")):
                raise _Unusable(f"{name} was not closed cleanly")
            return info.st_ino, info.st_size, info.st_mtime_ns

        before = stamp()
        if before[1] > MAX_DB_BYTES:
            raise _Unusable(f"{name} is over the size limit")
        uri = path.absolute().as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            db.execute("PRAGMA trusted_schema=OFF")
            db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_FIELD_BYTES)
            ticks = iter(range(MAX_SQL_TICKS))
            db.set_progress_handler(lambda: int(next(ticks, None) is None), 1000)
            for table, columns in tables.items():
                _check_table(db, name, table, columns)
            yield db
        if stamp() != before:
            raise _Unusable(f"{name} changed while it was read")
    except (_Unusable, ComparisonRefused):
        raise
    except (LedgerError, OSError, ValueError, TypeError, RecursionError, sqlite3.Error):
        raise _Unusable(f"{name} is unreadable or fails its own checks") from None


def _check_table(db: sqlite3.Connection, name: str, table: str, columns: str) -> None:
    """Only an ordinary table with the writer's columns, storage types and a bounded size."""
    kind = db.execute(
        "SELECT type FROM pragma_table_list WHERE schema='main' AND name=?", (table,)
    ).fetchall()
    found = db.execute("SELECT name, type, hidden FROM pragma_table_xinfo(?)", (table,)).fetchall()
    expected = [(*column.split(), 0) for column in columns.split(", ")]
    if kind != [("table",)] or found != expected:
        raise _Unusable(f"{name} does not have the expected tables")
    names = [column for column, _, _ in expected]
    typed = " AND ".join(f"typeof({column})='{kind.lower()}'" for column, kind, _ in expected)
    size = "+".join(f"length(CAST({column} AS BLOB))" for column in names)
    rows, valid, decoded = db.execute(
        f"SELECT COUNT(*), TOTAL({typed}), TOTAL({size}) FROM {table}"
    ).fetchone()
    if rows > MAX_ROWS or decoded > MAX_DECODED_BYTES:
        raise _Unusable(f"{name} holds too much data")
    if valid != rows:
        raise _Unusable(f"{name} has a value of the wrong type")


def _read_ledger(root: Path, launch: _Launch) -> _Ledger:
    problems: list[ProblemSpec] = []
    attempts: dict[str, Attempt] = {}
    receipts: dict[str, VerificationReceipt] = {}
    batches: dict[str, list[str]] = {}
    with _database(root, Path(launch.run_id) / "ledger" / DB_NAME, _LEDGER_TABLES) as db:
        version = db.execute("SELECT value FROM meta WHERE key='schema'").fetchall()
        if version not in ([(SCHEMA_VERSION,)], [(STOP_SCHEMA_VERSION,)]):
            raise _Unusable("ledger has an unsupported schema")
        seen: set[tuple[str, str]] = set()
        for kind, key, body in db.execute("SELECT kind, id, body FROM records ORDER BY kind, id"):
            if (kind, key) in seen:
                raise ComparisonRefused("a ledger holds two records with one id")
            seen.add((kind, key))
            # Also checks that the bytes are canonical.
            path = Path(f"{kind}/{key}.json")
            if kind == "problems":
                problems.append(LedgerStore.decode(path, body, ProblemSpec))
                matches = problems[-1].problem_id == key
            elif kind == "attempts":
                attempts[key] = attempt = LedgerStore.decode(path, body, Attempt)
                matches = attempt.attempt_id == key and attempt_id_matches_content(attempt)
            elif kind == "receipts":
                receipts[key] = receipt = LedgerStore.decode(path, body, VerificationReceipt)
                matches = receipt.receipt_id == key and receipt_id_matches_content(receipt)
            else:
                matches = False
            if not matches:
                raise _Unusable("ledger record does not match its identifier")
        for problem_id, attempt_id, raw in db.execute(
            "SELECT problem_id, attempt_id, receipt_ids FROM batches ORDER BY seq"
        ):
            if problem_id != launch.pack:
                raise _Unusable("ledger publication belongs to another problem")
            if attempt_id in batches:
                raise ComparisonRefused("an attempt was published twice in one run")
            listed: object = json.loads(raw)
            ids = [str(i) for i in cast(list[object], listed)] if isinstance(listed, list) else []
            if len(set(ids)) != len(ids):
                raise ComparisonRefused("a receipt is listed twice for one attempt")
            if not ids or any(
                i not in receipts or receipts[i].attempt_id != attempt_id for i in ids
            ):
                raise _Unusable("ledger publication does not match its receipts")
            batches[attempt_id] = ids
    if batches.keys() != attempts.keys():
        raise _Unusable("ledger attempts and publications differ")
    if receipts.keys() != {key for ids in batches.values() for key in ids}:
        raise _Unusable("ledger holds a receipt that no publication lists")
    if len(problems) > 1 or any(a.problem_id != launch.pack for a in attempts.values()):
        raise _Unusable("ledger does not hold exactly one problem")
    if attempts and not problems:
        raise _Unusable("ledger attempts have no problem record")
    problem = problems[0] if problems else None
    if problem is not None and (
        problem.problem_id != launch.pack
        or canonical_sha256(problem.model_dump(mode="json")) != launch.problem_sha256
    ):
        raise ComparisonRefused("a ledger holds another problem than its launch record")
    return _Ledger(problem, attempts, receipts, batches)


def _read_events(root: Path, launch: _Launch) -> list[SwarmEvent]:
    events: list[SwarmEvent] = []
    with _database(root, Path(launch.run_id) / "telemetry.sqlite", _EVENT_TABLES) as db:
        for run_id, body, digest in db.execute(
            "SELECT run_id, event_json, event_sha256 FROM events ORDER BY run_id, seq"
        ):
            # Refuse repeated keys first: the digest covers only the value that a parser keeps.
            # Construction then checks the digest against the content.
            event = SwarmEvent.model_validate(_object(body))
            if event.event_sha256 != digest:
                raise _Unusable("telemetry event does not match its digest")
            if not event.run_id == run_id == launch.run_id:
                raise _Unusable("telemetry holds another run")
            events.append(event)
    if [e.seq for e in events] != list(range(1, len(events) + 1)):
        raise _Unusable("telemetry has missing events")
    if any(e.ts_ms >= MAX_COUNT for e in events):
        raise _Unusable("telemetry has an invalid time")
    return events


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Step:
    """A verified score and what the run had used when its verdict was recorded."""

    value: float
    cost: dict[Axis, int]


@dataclass
class _Episode:
    """What the events have said about one episode so far."""

    key: str
    model: str | None
    turns: int = 0
    prompt: int = 0
    completion: int = 0
    usd: int = 0  # Picodollars.
    attempt_id: str | None = None
    judged: bool = False
    # Tool calls that the latest turn may still make, and whether the research VM is gone.
    tools_left: int = 0
    vm_gone: bool = False
    # Model turns after that. Only a stale-patch port makes any.
    late_turns: int = 0
    # Sequence numbers of its latest model turn, and of its latest event before the verdict.
    last_turn: int = 0
    last_seen: int = 0
    # The score the runner accepted, and the one it put in the leg.
    median: object = None
    best: object = None


@dataclass(frozen=True)
class _Leg:
    """The runner's own record of a finished episode."""

    attempt_id: str | None
    stop_reason: str
    spent_usd: float
    best: float | None


@dataclass(frozen=True)
class _Status:
    """What only status.json records."""

    spent_usd: float | None = None
    # The runner's own evidence floor. Unless it is known, assume the highest one there is.
    floor: EvidenceLevel = EvidenceLevel.VERIFIED_ORACLE
    # Whether verifications are queued, so that a worker slot may start its next episode early.
    queued: bool = True


@dataclass
class _Run:
    launch: _Launch
    problem: ProblemSpec | None
    steps: list[_Step] = field(default_factory=list[_Step])
    total: dict[Axis, int] = field(default_factory=lambda: dict.fromkeys(AXES, 0))
    missing: dict[Axis, str] = field(default_factory=dict[Axis, str])
    stop: str = "other"
    attempts: int = 0
    signed: int = 0
    unverified: Counter[str] = field(default_factory=Counter[str])
    environments: set[str] = field(default_factory=set[str])
    cost_sources: Counter[str] = field(default_factory=Counter[str])
    episodes: dict[str, _Episode] = field(default_factory=dict[str, _Episode])
    # Which episode each attempt belongs to.
    owners: dict[str, str] = field(default_factory=dict[str, str])
    # The score that each attempt's receipts support.
    scores: dict[str, float | None] = field(default_factory=dict[str, float | None])
    # Evidence of attempts whose receipts support a score that the runner did not record.
    unrecorded: list[EvidenceLevel] = field(default_factory=list[EvidenceLevel])
    referee_stops: set[str] = field(default_factory=set[str])
    tracked: bool = False

    def lack(self, reason: str, *axes: Axis) -> None:
        for axis in axes:
            self.missing.setdefault(axis, reason)

    def lack_failed_call(self) -> None:
        self.lack("a model call failed and its tokens are not recorded", "tokens")
        self.lack("a model call failed and its price is not recorded", "usd")

    def lack_referee(self) -> None:
        self.lack("a referee ran and its tokens are not recorded", "tokens")
        self.lack("a referee ran and its price is not recorded", "usd")


def _supported(
    problem: ProblemSpec, attempt: Attempt, samples: Sequence[VerificationReceipt]
) -> tuple[float | None, str]:
    """The score that the runner's own rule gives these receipts, or None and why there is none.

    Follows ``measured_candidate`` in harness/live_agent.py, which this layer may not import, at
    the lowest evidence floor that the runner accepts.
    """
    patch, command = (
        sha256_text(attempt.patch_diff),
        sha256_text(shlex.join(problem.verifier.command)),
    )
    values: list[float] = []
    for r in samples:
        if r.verdict is not Verdict.PASS:
            return None, f"verdict {r.verdict.value}"
        if r.metric_value is None or not math.isfinite(r.metric_value):
            return None, "no finite score"
        if not r.security_acceptance or r.sandbox_kind is not SandboxKind.OPENSWARM_FIRECRACKER:
            return None, "not security accepted"
        if r.environment_digest in (_NOT_EXECUTED, _UNATTESTED):
            return None, "no Witness result was accepted"
        if r.evidence_level < EvidenceLevel.LIMITED:
            return None, _LOW_EVIDENCE
        if (
            (r.problem_id, r.replayed_from_base_sha) != (problem.problem_id, problem.base_sha)
            or attempt.base_sha != problem.base_sha
            or r.patch_sha256 not in (None, patch)
            or r.command_sha256 not in (None, command)
        ):
            return None, "receipt is for another problem, base, patch or command"
        # One gate judges every replicate, so accepted ones share both of these.
        if (r.environment_digest, r.evidence_level) != (
            samples[0].environment_digest,
            samples[0].evidence_level,
        ):
            return None, "Witness environment or evidence changed between replicates"
        if r.signature_hex and problem.verifier.parse_mode == "exit_code" and r.metric_value != 1:
            return None, "a nonzero exit was signed, so this is not a pass"
        if not receipt_evidence_supported(r):
            partly_signed = r.signature_hex or r.signer_pubkey_hex
            return None, _BAD_SIGNATURE if partly_signed else _NO_PROOF
        values.append(r.metric_value)
    for ids in ([_replay_id(r) for r in samples], [r.request_nonce for r in samples]):
        known = [i for i in ids if i is not None]
        if len(set(known)) != len(known):
            return None, _NOT_SEPARATE
    # The worse middle replicate, as in core/relay.py witnessed_median.
    values.sort()
    minimize = problem.verifier.direction is MetricDirection.MINIMIZE
    return values[len(values) // 2 if minimize else (len(values) - 1) // 2], ""


def _judge(
    problem: ProblemSpec, attempt: Attempt, samples: Sequence[VerificationReceipt], plan: Plan
) -> tuple[float | None, str]:
    """The attempt's verified score under the caller's policy, or None and why it has none."""
    value, why = _supported(problem, attempt, samples)
    if value is None:
        return None, why
    if samples[0].evidence_level < plan.evidence_floor:
        return None, _LOW_EVIDENCE
    if plan.signatures_required and not all(r.signature_hex for r in samples):
        return None, "not signed"
    if not all(
        receipt_evidence_supported(
            r, trusted_pubkeys=plan.trusted_keys or None, require_signed=plan.require_signed
        )
        for r in samples
    ):
        return None, _BAD_SIGNATURE
    if len(samples) < plan.min_replicates:
        return None, "too few replicates"
    # Stricter than the runner: two receipts show two observations only if each names its own run.
    if len(samples) > 1 and None in map(_replay_id, samples):
        return None, _NOT_SEPARATE
    return value, ""


def _replay_id(receipt: VerificationReceipt) -> str | None:
    """The Witness run id, or None if it is absent or blank."""
    return (receipt.run_id or "").strip() or None


def _answered(receipt: VerificationReceipt) -> bool | None:
    """Whether a Witness replied, or None if the receipt does not say.

    The runner stores the Witness run id of every accepted reply, and a fixed environment digest
    when it got no reply or rejected the one it got.
    """
    if receipt.environment_digest == _NOT_EXECUTED:
        return False
    return True if _replay_id(receipt) or receipt.environment_digest == _UNATTESTED else None


def _screen_answered(data: Mapping[str, object]) -> bool | None:
    """Whether a Witness replied to a screen, or None if the event contradicts itself.

    With a reply the runner records the node and the VM's running time. Without one there is no
    node, time, pass or score.
    """
    node, spent = data.get("node"), _amount(data.get("vm_wall_ms"))
    if isinstance(node, str) and node.strip() and spent:
        return True
    silent = node is None and spent == 0 and data.get("passed") is False
    return False if silent and data.get("metric", 0) is None else None


def _picodollars(usd: float) -> int:
    return int((Decimal(repr(usd)) * _UNITS["usd"]).to_integral_value())


def _observe(root: Path, launch: _Launch, ledger: _Ledger, plan: Plan) -> _Run:
    events = _read_events(root, launch)
    lifecycle = [e for e in events if e.kind is EventKind.RUN_LIFECYCLE]
    phases = [e.payload.get("phase") for e in lifecycle]
    if phases.count("started") != 1 or phases.count("finished") != 1:
        raise _Unusable("telemetry does not show one start and one finish")
    first, last = lifecycle[phases.index("started")], events[-1]
    if last.payload.get("phase") != "finished" or last is not lifecycle[-1]:
        raise _Unusable("telemetry does not end with the run's finish")
    if first is not events[0]:
        raise _Unusable("telemetry has an event from before the run started")
    if first.payload.get("problems") != [launch.pack]:
        raise _Unusable("run did not work on exactly its launch problem")
    if _amount(first.payload.get("max_budget_usd")) != launch.budget:
        raise ComparisonRefused("a run's real budget cap differs from its launch record")
    run = _Run(launch, ledger.problem, attempts=len(ledger.batches))
    run.tracked = check_stream((e.seq, e.kind.value, e.payload) for e in events).tracked
    verdicts = [e.payload for e in events if e.kind is EventKind.ORACLE_VERDICT]
    if len({str(data.get("attempt_id")) for data in verdicts}) != len(verdicts):
        raise ComparisonRefused("an attempt has two verdicts in one run")
    if len({str(data.get("rollout_id")) for data in verdicts}) != len(verdicts):
        raise _Unusable("an episode has two verdicts")
    # Attempts whose verification began but has no outcome yet, were judged, or were screened.
    pending: set[str] = set()
    judged: dict[str, bool] = {}
    screened: set[str] = set()
    completed: set[str] = set()
    clock = first.ts_ms
    tick = 0
    # Latest time of any verdict, and of any event that adds a cost, verdicts included.
    last_verdict = last_cost = first.ts_ms
    frontier_updates = 0
    late_verdict = False
    for event in events:
        data, name = event.payload, event.payload.get("event")
        if event.ts_ms < clock:
            run.lack("the clock went backwards", "wall_s")
        if event.tick < tick:
            # The one writer thread takes this from a clock that cannot go back.
            run.lack("events are out of their recorded order", *AXES)
        tick = max(tick, event.tick)
        clock = max(clock, event.ts_ms)
        run.total["wall_s"] = clock - first.ts_ms
        turn, verdict = event.kind is EventKind.LLM_TURN, event.kind is EventKind.ORACLE_VERDICT
        referee = name in ("referee.verdict", "referee.error")
        leg = event.kind is EventKind.LEG_COMPLETED
        research = event.kind in (EventKind.TOOL_EXEC, EventKind.VM_LIFECYCLE)
        if name == "frontier.update":
            frontier_updates += 1
            if frontier_updates > len(judged):
                # Some verdict is recorded too late. Its calls are counted there as well.
                late_verdict = True
                run.lack(_LATE_VERDICT, "wall_s", "witness_calls")
            continue
        known = turn or verdict or referee or leg or research
        if not known and name not in ("oracle.started", "witness.screen"):
            continue
        if leg:
            completed.add(str(data.get("leg_id")))
            continue
        episode = _episode(run, event)
        if episode.key in completed:
            raise _Unusable("an episode goes on after its leg completed")
        if (research or referee) and episode.attempt_id in screened:
            run.lack("a screen precedes the end of its own research", "witness_calls")
        if not verdict:
            episode.last_seen = event.seq
        elif late_verdict and any(
            other.last_turn > episode.last_seen for other in run.episodes.values()
        ):
            # Other episodes spent money where this verdict may really belong.
            run.lack(_LATE_VERDICT, "usd", "tokens")
        if research:
            _check_research(run, episode, event)
            continue
        if turn or verdict or name == "witness.screen":
            # A cost and a verdict in the wrong order would give that verdict the wrong cost.
            if event.ts_ms < (last_cost if verdict else last_verdict):
                run.lack("events around a verdict are out of time order", *AXES)
            last_cost = max(last_cost, event.ts_ms)
            last_verdict = max(last_verdict, event.ts_ms) if verdict else last_verdict
        if turn:
            if episode.attempt_id is not None:
                reason = "a model turn follows the verification of its own episode"
                run.lack(reason, "usd", "tokens")
                if episode.attempt_id in screened:
                    run.lack(reason, "witness_calls")  # Either of the two may be misplaced.
            episode.last_turn = event.seq
            _add_turn(run, episode, data)
            continue
        if referee:
            run.lack_referee()
            if data.get("stop") is True:
                run.referee_stops.add(episode.key)
            continue
        attempt_id = _bind(run, episode, data)
        if name == "oracle.started":
            if attempt_id in screened:
                run.lack("a screen precedes the start of its own verification", "witness_calls")
            pending.add(attempt_id)
        elif name == "witness.screen":
            if attempt_id in screened:
                run.lack("a screen was recorded twice", "witness_calls")
                continue
            screened.add(attempt_id)
            answered = _screen_answered(data)
            if answered is None:
                run.lack(
                    "a screen contradicts itself on whether a Witness answered", "witness_calls"
                )
            run.total["witness_calls"] += answered is True
            if data.get("escalated") is False:
                pending.discard(attempt_id)
        else:
            pending.discard(attempt_id)
            judged[attempt_id] = _add_verdict(run, episode, attempt_id, event, ledger, plan)
    if judged.keys() != ledger.batches.keys():
        raise _Unusable("telemetry and ledger describe different attempts")
    if pending:
        run.lack("a verification started but its outcome was not recorded", "witness_calls")
    if screened and any(reply and key not in screened for key, reply in judged.items()):
        run.lack("a screen was not recorded", "witness_calls")
    reports = [e.payload for e in events if e.kind is EventKind.LEG_COMPLETED]
    if any(report.get("problem_id") != launch.pack for report in reports):
        raise _Unusable("a leg event belongs to another problem")
    status = _settle(run, last.payload.get("summary"), reports, root)
    _check_interleaving(run, events, ledger, queued=status.queued)
    return run


def _kind(event: SwarmEvent) -> _Kind | None:
    if event.kind is EventKind.LLM_TURN:
        return "turn"
    if event.kind is EventKind.ORACLE_VERDICT:
        return "verdict"
    return "screen" if event.payload.get("event") == "witness.screen" else None


def _milliseconds(when: datetime) -> int:
    return math.floor(when.timestamp() * 1000)


def _check_interleaving(
    run: _Run, events: Sequence[SwarmEvent], ledger: _Ledger, *, queued: bool
) -> None:
    """Check the order of events against the records that limit it. The docstring lists them.

    One process queued all events for one writer, so if one action had to end before another began,
    their events are in that order too.
    """
    baseline = ledger.problem.baseline_metric if ledger.problem else None
    order = list(ledger.batches)
    position = {e.payload.get("attempt_id"): e.seq for e in events if _kind(e) == "screen"}
    answered: set[tuple[object, object]] = set()
    # Per worker slot, what the events of each episode so far can change.
    slots: dict[str, dict[int, set[Axis]]] = defaultdict(lambda: defaultdict(set))

    def fits(source: str, screen: SwarmEvent) -> bool:
        """Whether this attempt can have been published before the screen was recorded."""
        verified = (ledger.receipts[key].verified_at for key in ledger.batches[source])
        return position.get(source, 0) < screen.seq and screen.ts_ms >= max(
            map(_milliseconds, verified)
        )

    for event in events:
        data, kind = event.payload, _kind(event)
        own: tuple[Axis, ...] = _CHANGES[kind] if kind else ()
        key, attempt_id = data.get("rollout_id"), data.get("attempt_id")
        slot = re.fullmatch(r"(slot-[0-9]+)-[0-9a-f]{8}-([0-9]{6,})", event.agent_id or "")
        if slot and isinstance(key, str) and key in run.episodes:
            seen, number = slots[slot[1]], int(slot[2])
            later = [axes for other, axes in seen.items() if other > number]
            if later and (kind == "turn" or (kind and not queued)):
                run.lack("episodes of one worker slot overlap", *own, *set[Axis]().union(*later))
            seen[number].update(own)
        # Sent right after the screen whose result made a verification unnecessary.
        saved = (data.get("event"), data.get("reason")) == _SAVED_BY_SCREEN
        named = isinstance(key, str) and isinstance(attempt_id, str)
        if saved and not (named and (key, attempt_id) in answered):
            run.lack("a saved verification has no earlier screen", "witness_calls")
        if kind != "screen":
            continue
        if _screen_answered(data):
            answered.add((key, attempt_id))
        attempt = ledger.attempts.get(str(attempt_id))
        if attempt and event.ts_ms < _milliseconds(attempt.created_at):
            run.lack("a screen is stamped before its attempt was created", *own)
        score = data.get("reference")
        # A run that published nothing does not record its baseline either.
        if baseline is None or score is None or score == baseline:
            continue
        # Only attempts published before the screen's own can have set the score.
        before = order[: order.index(attempt.attempt_id)] if attempt else order
        if not any(run.scores[a] == score and fits(a, event) for a in before):
            run.lack("a screen conflicts with the publication evidence for its reference", *own)


def _is_episode(key: object, launch: _Launch) -> bool:
    return isinstance(key, str) and bool(
        re.fullmatch(rf"{re.escape(launch.run_id)}-[0-9a-f]{{8}}-[0-9]{{6,}}", key)
    )


def _episode(run: _Run, event: SwarmEvent) -> _Episode:
    """The episode an event belongs to, bound to this run and problem as in rsi/bakeoff.py."""
    key = event.payload.get("rollout_id")
    if (
        not isinstance(key, str)
        or not _is_episode(key, run.launch)
        or event.vm_id != f"{key}-vm"
        or event.payload.get("problem_id") != run.launch.pack
    ):
        raise _Unusable("telemetry event belongs to another run, episode or problem")
    episode = run.episodes.setdefault(key, _Episode(key, event.model_id))
    if event.model_id is None or event.model_id != episode.model:
        raise _Unusable("events of one episode name different models or none")
    if episode.judged:
        raise _Unusable("an episode goes on after its verdict")
    return episode


def _bind(run: _Run, episode: _Episode, data: Mapping[str, object]) -> str:
    """An episode submits at most one attempt, and every event must name the same one."""
    attempt_id = data.get("attempt_id")
    if (
        not isinstance(attempt_id, str)
        or episode.attempt_id not in (None, attempt_id)
        or run.owners.setdefault(attempt_id, episode.key) != episode.key
    ):
        raise _Unusable("events disagree on which episode an attempt belongs to")
    episode.attempt_id = attempt_id
    return attempt_id


def _add_verdict(
    run: _Run,
    episode: _Episode,
    attempt_id: str,
    event: SwarmEvent,
    ledger: _Ledger,
    plan: Plan,
) -> bool:
    """Book one verification, and return whether a Witness answered any part of it."""
    data: Mapping[str, object] = event.payload
    batch = ledger.batches.get(attempt_id)
    if batch is None or ledger.problem is None or data.get("receipt_id") not in batch:
        raise _Unusable("telemetry and ledger describe different attempts")
    if data.get("replicates") != len(batch):
        raise _Unusable("telemetry and ledger disagree about replicates")
    attempt, samples = ledger.attempts[attempt_id], [ledger.receipts[key] for key in batch]
    chosen = ledger.receipts[str(data["receipt_id"])]
    if attempt.model.model_name != episode.model or (
        data.get("verdict"),
        data.get("metric_value"),
        data.get("evidence_level"),
        data.get("security_acceptance"),
    ) != (
        chosen.verdict.value,
        chosen.metric_value,
        int(chosen.evidence_level),
        chosen.security_acceptance,
    ):
        raise _Unusable("telemetry and ledger disagree about a verdict or its model")
    # One process stamps both, the receipt first.
    if event.ts_ms < max(_milliseconds(r.verified_at) for r in samples):
        raise _Unusable("a verdict is recorded before its receipts were verified")
    episode.judged = True
    _check_turns(run, episode, attempt)
    replies = [_answered(r) for r in samples]
    if None in replies:
        run.lack("a receipt does not say whether a Witness answered", "witness_calls")
    if "witness_node" not in data or (data["witness_node"] is not None) is not _answered(chosen):
        run.lack("telemetry and receipt disagree on whether a Witness answered", "witness_calls")
    run.total["witness_calls"] += replies.count(True)
    # The runner records the score it accepted, or null. Its receipts must give the same one.
    supported = run.scores[attempt_id] = _supported(ledger.problem, attempt, samples)[0]
    median = data.get("median")
    if median not in (None, supported):
        raise _Unusable("receipts do not support the score that the runner recorded")
    if median is None and supported is not None:
        run.unrecorded.append(chosen.evidence_level)
    episode.median = episode.best = median
    if median is None and chosen.verdict is Verdict.PASS:
        episode.best = chosen.metric_value
    value, why = _judge(ledger.problem, attempt, samples, plan)
    if value is None:
        run.unverified[why] += 1
    else:
        run.signed += bool(plan.trusted_keys) and all(r.signature_hex for r in samples)
        run.environments.add(samples[0].environment_digest)
        run.steps.append(_Step(value, dict(run.total)))
    return any(replies)


def _check_research(run: _Run, episode: _Episode, event: SwarmEvent) -> None:
    """Use VM and tool events only to notice a model turn that is out of place."""
    if event.kind is EventKind.TOOL_EXEC:
        episode.tools_left -= 1
        misplaced = episode.tools_left < 0
    else:
        misplaced = event.payload.get("phase") == "started" and episode.turns > 0
        episode.vm_gone |= event.payload.get("phase") == "deleted"
    if misplaced:
        run.lack(_TURN_ORDER, "usd", "tokens")


def _add_turn(run: _Run, episode: _Episode, data: Mapping[str, object]) -> None:
    source = data.get("cost_source")
    known = source in ("provider", "pricing", "free")
    run.cost_sources[str(source) if known or source == "held" else "unknown"] += 1
    cost = _amount(data.get("cost_usd"))
    if not known or cost is None:
        run.lack("a model turn has no known price", "usd")
    elif (cost > 0) is (source == "free"):
        run.lack("a model turn contradicts itself about its price", "usd")
    elif source == "free":
        run.lack("a free model turn has no metered price", "usd")
    elif cost <= _NOMINAL_USD:
        run.lack("a model turn has only a nominal price", "usd")
    usd = _picodollars(min(cost or 0.0, MAX_USD))
    run.total["usd"] += usd
    prompt, completion = (
        _count(data.get(key)) or 0 for key in ("prompt_tokens", "completion_tokens")
    )
    if source == "held" or not (prompt and completion):
        run.lack("a model turn has no complete token count", "tokens")
    run.total["tokens"] += prompt + completion
    if run.total["usd"] >= _picodollars(MAX_USD) or run.total["tokens"] >= MAX_COUNT:
        raise _Unusable("cost totals are out of range")
    if type(data.get("turn")) is not int or data["turn"] != episode.turns:
        run.lack("a model turn was not recorded", "usd", "tokens")
    # A call that the model wrote as text is not listed, but there is at most one of those.
    calls = data.get("tool_calls")
    episode.tools_left = max(1, len(cast(list[object], calls))) if isinstance(calls, list) else 1
    if episode.vm_gone:
        # A port runs no tools. _settle() holds the number of these turns to the leg's counters.
        episode.late_turns += 1
        episode.tools_left = 0
        if not episode.turns:
            run.lack(_TURN_ORDER, "usd", "tokens")
    episode.turns += 1
    episode.prompt += prompt
    episode.completion += completion
    episode.usd += usd


def _adds_up(recorded: float | None, usd: int, turns: int) -> bool:
    """Whether a recorded sum matches its turns.

    The runner adds floats and rounds a sum once, to eight decimals. Allow for that and no more.
    """
    if recorded is None or recorded >= MAX_USD:
        return False
    return abs(_picodollars(recorded) - usd) <= _METER_STEP // 2 + turns


def _check_turns(run: _Run, episode: _Episode, attempt: Attempt) -> None:
    """Compare the turns seen with the totals that the agent stored in its attempt."""
    meta = attempt.metadata
    if meta.get("referee_stopped") == "true":
        run.referee_stops.add(episode.key)
        run.lack_referee()
    # A failed call is counted there, but it has no turn event.
    failed = meta.get("run_status") == "llm_error"
    if failed:
        run.lack_failed_call()
    turns = episode.turns + failed
    stored = [meta.get(key) for key in ("turns", "prompt_tokens", "completion_tokens")]
    try:
        spent = _amount(float(meta.get("cost_usd", "")))
    except ValueError:
        spent = None
    if stored != [str(turns), str(episode.prompt), str(episode.completion)] or not _adds_up(
        spent, episode.usd, episode.turns
    ):
        run.lack("model turns do not match the totals stored with the attempt", "usd", "tokens")


def _ports(report: Mapping[str, object]) -> int:
    """How many model turns may follow VM end, by the episode's own ``leg.completed``."""
    attempted, succeeded, merged = (
        _count(report.get(key))
        for key in ("stale_port_attempted", "stale_port_succeeded", "stale_rebase_merged")
    )
    if attempted is None or succeeded is None or merged is None or succeeded > attempted:
        return 0
    return attempted


def _leg(value: object) -> tuple[str, _Leg]:
    row = _row(value)
    key, attempt_id, stop = row["leg_id"], row["attempt_id"], row["stop_reason"]
    spent, best = _amount(row["spent_usd"]), row["leg_best"]
    if (
        not isinstance(key, str)
        or not isinstance(stop, str)
        or not isinstance(attempt_id, str | None)
        or not isinstance(best, float | int | None)
        or spent is None
    ):
        raise ValueError("invalid leg")
    return key, _Leg(attempt_id, stop, spent, best)


def _legs(summary: Row) -> dict[str, _Leg]:
    listed = summary["legs"]
    if not isinstance(listed, list):
        raise ValueError("legs must be a list")
    legs = [_leg(value) for value in cast(list[object], listed)]
    if len(dict(legs)) != len(legs):
        raise ValueError("repeated leg")
    return dict(legs)


def _settle(
    run: _Run, summary: object, reports: Sequence[Mapping[str, object]], root: Path
) -> _Status:
    """Check what the events showed against the runner's own final records."""
    try:
        final = _row(summary)
        legs = _legs(final)
        stop, episodes, count = (
            final[key] for key in ("stop_reason", "episodes_finished", "submitted")
        )
        reported = [_leg(dict(report)) for report in reports]
    except (ValueError, KeyError):
        raise _Unusable("final summary or a leg record is missing or invalid") from None
    if len(legs) != episodes or not run.episodes.keys() <= legs.keys():
        raise _Unusable("final summary and telemetry disagree about episodes")
    # The middle part of an episode id is drawn once per runner process.
    if (
        not all(_is_episode(key, run.launch) for key in legs)
        or len({key.rsplit("-", 1)[0] for key in legs}) > 1
    ):
        raise _Unusable("final summary lists episodes of another run or process")
    submitted = {key: leg.attempt_id for key, leg in legs.items() if leg.attempt_id is not None}
    if count != len(submitted) or count != run.attempts:
        raise _Unusable("final summary and ledger disagree about submissions")
    if submitted != {e.key: e.attempt_id for e in run.episodes.values() if e.judged}:
        raise _Unusable("final legs and verdicts disagree on which episode made an attempt")
    # An event may be lost, so a missing report proves nothing. A different one does.
    if len(dict(reported)) != len(reported) or any(legs.get(key) != leg for key, leg in reported):
        raise _Unusable("a leg event contradicts the final legs")
    if any(
        leg.best != (run.episodes[key].best if key in run.episodes else None)
        for key, leg in legs.items()
    ):
        raise _Unusable("final legs and verdicts disagree about a score")
    if any(
        report["metric"] != (run.episodes[key].median if key in run.episodes else None)
        for (key, _), report in zip(reported, reports, strict=True)
        if "metric" in report
    ):
        raise _Unusable("a leg event and its verdict disagree about a score")
    status = _read_status(root, run.launch, final, legs)
    # Only a higher floor of the runner's own explains a score that it did not record.
    if any(level >= status.floor for level in run.unrecorded):
        raise _Unusable("receipts support a score that the runner did not record")
    if stop in _PLANNED_STOPS or (stop == _NO_CALL_FITS and run.total["usd"] > 0):
        run.stop = "planned"
    ports = {key: _ports(report) for (key, _), report in zip(reported, reports, strict=True)}
    for key, leg in legs.items():
        episode = run.episodes.get(key) or _Episode(key, None)
        if episode.late_turns not in (0, ports.get(key, 0)):
            run.lack(_TURN_ORDER, "usd", "tokens")
        if not episode.turns and leg.stop_reason not in _TURNLESS:
            run.lack("a model turn was not recorded", "usd", "tokens")
        if leg.stop_reason == "llm_error":
            run.lack_failed_call()
        if not _adds_up(leg.spent_usd, episode.usd, episode.turns):
            run.lack("model turns do not add up to an episode's recorded spend", "usd", "tokens")
    if status.spent_usd is None:
        run.lack("status.json does not confirm the total spend", "usd", "tokens")
    elif not _adds_up(status.spent_usd, run.total["usd"], run.cost_sources.total()):
        run.lack("model turns do not add up to the budget meter", "usd", "tokens")
    elif status.spent_usd == 0 and run.cost_sources:
        # Rounding to eight decimals can hide nominal prices.
        run.lack("the budget meter shows no spend for the model turns", "usd")
    return status


def _read_status(root: Path, launch: _Launch, final: Row, legs: Mapping[str, _Leg]) -> _Status:
    """The budget meter's total, which also holds spend that no turn event shows, and the floor.

    The total is None if status.json is missing, damaged or from before the end. One that
    contradicts the final summary makes the run unusable.
    """
    try:
        relative = Path(launch.run_id) / "status.json"
        status = _object(read_artifact(root, relative, MAX_STATUS_BYTES))
        summary, budget = _row(status["summary"]), _row(status["budget"])
        run_id, listed = status["run_id"], _legs(summary)
        keys = ("episodes_finished", "submitted", "cost_usd", "stop_reason")
        current = len(listed) == len(legs) and all(summary[key] == final[key] for key in keys)
        cap, spent = _amount(budget["cap_usd"]), _amount(budget["spent_usd"])
        # The runner writes its floor only if it is not the default.
        floor = EvidenceLevel[str(status.get("evidence_floor", "limited")).upper()]
    except (ValueError, KeyError, RecursionError):
        return _Status()
    if run_id != launch.run_id or any(legs.get(key) != leg for key, leg in listed.items()):
        raise _Unusable("status.json contradicts the final summary")
    if cap != launch.budget:
        raise ComparisonRefused("a run's real budget cap differs from its launch record")
    # The runner adds this field only when it queues verifications.
    return _Status(spent if current else None, floor, "pending_verifies" in status)


# ---------------------------------------------------------------------------
# Curves
# ---------------------------------------------------------------------------


def progress(value: float, baseline: float, target: float, *, minimize: bool) -> float:
    """Fraction of the way from the baseline to the target, held within 0 and 1."""
    if value <= target if minimize else value >= target:
        return 1.0
    if value >= baseline if minimize else value <= baseline:
        return 0.0
    # Strictly between the two. Halving keeps an extreme span finite, and rounding up to 1
    # must not turn a near miss into a hit.
    scale = 1.0 if math.isfinite(target - baseline) else 0.5
    done = (value * scale - baseline * scale) / (target * scale - baseline * scale)
    return min(done, math.nextafter(1.0, 0.0))


def normalized_area(curve: Sequence[tuple[float, float]], start: float, horizon: float) -> float:
    """Mean height up to ``horizon`` of a best-so-far step curve of ``(cost, level)`` points."""
    if not (math.isfinite(horizon) and horizon > 0):
        raise ValueError("the horizon must be positive and finite")
    parts: list[float] = []
    at, level = 0.0, start
    for cost, height in curve:
        if cost < at:
            raise ValueError("cumulative cost must not decrease")
        if cost >= horizon:
            break
        parts.append(level * ((cost - at) / horizon))
        at, level = cost, max(level, height)
    parts.append(level * ((horizon - at) / horizon))
    return min(1.0, math.fsum(parts))


def _curve(
    run: _Run, axis: Axis, problem: ProblemSpec, target: float
) -> tuple[float, list[tuple[int, float]], int | None]:
    """Starting level, progress steps, and the cost at which the target was reached."""
    baseline = problem.baseline_metric
    assert baseline is not None
    minimize = problem.verifier.direction is MetricDirection.MINIMIZE
    start = progress(baseline, baseline, target, minimize=minimize)
    curve = [
        (s.cost[axis], progress(s.value, baseline, target, minimize=minimize)) for s in run.steps
    ]
    reached = 0 if start == 1 else next((cost for cost, level in curve if level == 1), None)
    return start, curve, reached


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def _student(probability: float, dof: int) -> float:
    """Student quantile by the Cornish-Fisher series. Within 0.1% from 15 degrees of freedom."""
    z = NormalDist().inv_cdf(probability)
    first = (z**3 + z) / 4
    second = (5 * z**5 + 16 * z**3 + 3 * z) / 96
    third = (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / 384
    return z + first / dof + second / dof**2 + third / dof**3


def bootstrap_interval(
    groups: Sequence[Sequence[float]], *, seed: str, draws: int = DRAWS
) -> tuple[float, float]:
    """Interval for the mean of the group means, resampling inside every group."""
    size = sum(map(len, groups))
    dof = size - len(groups)
    if dof < 1:
        raise ValueError("not enough observations to resample")
    rng = random.Random(seed)
    centre = fmean(map(fmean, groups))
    means = sorted(
        fmean([math.fsum(rng.choices(g, k=len(g))) / len(g) for g in groups]) for _ in range(draws)
    )
    tail = (1 - LEVEL) / 2
    stretch = _student(1 - tail, dof) / NormalDist().inv_cdf(1 - tail) * math.sqrt(size / dof)
    low, high = means[math.ceil(tail * draws) - 1], means[math.ceil((1 - tail) * draws) - 1]
    return (
        max(-1.0, centre + (low - centre) * stretch),
        min(1.0, centre + (high - centre) * stretch),
    )


def conservative_p(groups: Sequence[Sequence[float]]) -> float:
    """One-sided p-value for "the mean of the group means is above zero".

    Holds for any independent values between -1 and 1, however skewed and at any sample size. If
    the mean is not above zero, the expected product of ``1 + bet * weight * value`` is at most 1,
    and so is the average over fixed bets. By Markov's inequality that average exceeds ``1 / p``
    with a probability of at most ``p``.
    """
    smallest = min(map(len, groups))
    if not smallest or any(not -1 <= value <= 1 for group in groups for value in group):
        raise ValueError("values must lie between -1 and 1, with no empty group")
    # Each group counts equally, so values from small groups weigh more. The largest weight is 1.
    logs = [
        math.fsum(math.log1p(bet * smallest / len(g) * value) for g in groups for value in g)
        for bet in _BETS
    ]
    # In logs, because the product overflows for large samples.
    top = max(logs)
    mean = top + math.log(math.fsum(math.exp(log - top) for log in logs) / len(logs))
    return math.exp(-max(0.0, mean))


def _compare(axis: Axis, metric: Metric, pairs: Sequence[PairResult], plan: Plan) -> Comparison:
    usable: dict[str, list[float]] = defaultdict(list)
    lost: Counter[str] = Counter()
    for pair in pairs:
        value = pair.cost_saving if metric == "cost_to_target" else pair.aupc_gain
        if value is None:
            lost[pair.problem] += 1
        else:
            usable[pair.problem].append(value)
    exploratory = (axis, metric) != (plan.primary_axis, plan.primary_metric)
    count = sum(map(len, usable.values()))
    names = sorted({pair.problem for pair in pairs})
    estimate = fmean([fmean(usable[n]) for n in names if n in usable]) if usable else None

    def result(
        verdict: VerdictName,
        reason: str,
        low: float | None = None,
        high: float | None = None,
        p: float | None = None,
    ) -> Comparison:
        return Comparison(metric, exploratory, verdict, reason, estimate, low, high, p)

    if count < MIN_PAIRS:
        reason = f"{count} usable pairs, {MIN_PAIRS} needed"
        return result("insufficient_data", reason)
    by_problem = _by_problem(pairs)
    if not by_problem and min(len(usable[n]) for n in names) < MIN_PAIRS_PER_PROBLEM:
        reason = f"a problem has fewer than {MIN_PAIRS_PER_PROBLEM} usable pairs"
        return result("insufficient_data", reason)

    def groups(fill: float) -> list[list[float]]:
        # An excluded pair may hide any outcome, so it counts as the worst one for this side.
        filled = [usable[n] + [fill] * lost[n] for n in names]
        return [[fmean(group) for group in filled]] if by_problem else filled

    seed = f"{plan.seed}:{axis}:{metric}"
    worst, best = groups(-1.0), groups(1.0)
    low, high = bootstrap_interval(worst, seed=seed)
    if lost:
        high = bootstrap_interval(best, seed=seed)[1]
    p = min(1.0, 2 * min(conservative_p(worst), conservative_p([[-v for v in g] for g in best])))
    reached_x = sum(p.cost_x is not None for p in pairs if p.excluded is None)
    reached_y = sum(p.cost_y is not None for p in pairs if p.excluded is None)
    if low <= _EPSILON and high >= -_EPSILON:
        return result("inconclusive", "the interval includes zero", low, high, p)
    ahead, behind = ("X", "Y") if low > _EPSILON else ("Y", "X")
    if p > 1 - LEVEL:
        reason = (
            f"the approximate interval favours {ahead}, but the conservative check does not "
            "confirm it"
        )
        return result("inconclusive", reason, low, high, p)
    if (reached_x < reached_y) if ahead == "X" else (reached_y < reached_x):
        reason = f"{ahead} was ahead up to the horizon, but reached the target in fewer runs"
        return result("inconclusive", reason, low, high, p)
    reason = f"the interval and the conservative check both favour {ahead} over {behind}"
    return result("x_better" if ahead == "X" else "y_better", reason, low, high, p)


def _by_problem(pairs: Sequence[PairResult]) -> bool:
    """Enough problems to resample whole problems and so speak about others like them."""
    return len({pair.problem for pair in pairs if pair.excluded is None}) >= MIN_PAIRS


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _pair(
    block: tuple[str, int],
    sides: Sequence[_Run | str],
    axis: Axis,
    problem: ProblemSpec | None,
    plan: Plan,
) -> PairResult:
    pack, seed = block
    for label, side in zip("XY", sides, strict=True):
        if isinstance(side, str):
            return PairResult(pack, seed, f"{label}: {side}")
        if axis in side.missing:
            return PairResult(pack, seed, f"{label}: {side.missing[axis]}")
    x, y = cast(Sequence[_Run], sides)
    if problem is None:
        return PairResult(pack, seed, "no run of this problem recorded its specification")
    unit = _UNITS[axis]
    horizon = min(x.total[axis], y.total[axis])
    if horizon <= 0:
        return PairResult(pack, seed, "a run used nothing on this axis")
    target = plan.targets[pack]
    start, curve_x, cost_x = _curve(x, axis, problem, target)
    _, curve_y, cost_y = _curve(y, axis, problem, target)
    capped = [min(horizon, horizon if c is None else c) for c in (cost_x, cost_y)]
    area_x = normalized_area(curve_x, start, horizon)
    area_y = normalized_area(curve_y, start, horizon)
    return PairResult(
        problem=pack,
        seed=seed,
        excluded=None,
        horizon=horizon / unit,
        end_x=x.total[axis] / unit,
        end_y=y.total[axis] / unit,
        cost_x=None if cost_x is None else cost_x / unit,
        cost_y=None if cost_y is None else cost_y / unit,
        aupc_x=area_x,
        aupc_y=area_y,
        cost_saving=(capped[1] - capped[0]) / horizon,
        aupc_gain=area_x - area_y,
    )


def _arm_on_axis(pairs: Sequence[PairResult], side: Literal["x", "y"]) -> ArmOnAxis:
    usable = [(p.horizon, p) for p in pairs if p.horizon is not None]
    costs = [(horizon, p.cost_x if side == "x" else p.cost_y) for horizon, p in usable]
    areas = [p.aupc_x if side == "x" else p.aupc_y for _, p in usable]
    reached = sum(cost is not None for _, cost in costs)
    capped = [horizon if cost is None else min(horizon, cost) for horizon, cost in costs]
    return ArmOnAxis(
        reached=reached,
        reached_within_horizon=sum(c is not None and c <= h for h, c in costs),
        censored=len(costs) - reached,
        mean_cost_capped_at_horizon=fmean(capped) if capped else None,
        mean_aupc=fmean([area for area in areas if area is not None]) if areas else None,
    )


def _axis_report(axis: Axis, pairs: Sequence[PairResult], plan: Plan) -> AxisReport:
    return AxisReport(
        axis=axis,
        usable_pairs=sum(pair.excluded is None for pair in pairs),
        exclusions=dict(sorted(Counter(p.excluded for p in pairs if p.excluded).items())),
        resampled="problems" if _by_problem(pairs) else "runs within each problem",
        x=_arm_on_axis(pairs, "x"),
        y=_arm_on_axis(pairs, "y"),
        comparisons=tuple(_compare(axis, metric, pairs, plan) for metric in METRICS),
        pairs=tuple(pairs),
    )


def _tally(counts: Iterable[str] | Mapping[str, int]) -> dict[str, int]:
    return dict(sorted(Counter(counts).items()))


def _arm_runs(name: str, sides: Sequence[_Run | str]) -> ArmRuns:
    runs = [side for side in sides if isinstance(side, _Run)]
    return ArmRuns(
        name=name,
        launched=len(sides),
        unusable=_tally(side for side in sides if isinstance(side, str)),
        attempts=sum(run.attempts for run in runs),
        verified=sum(len(run.steps) for run in runs),
        verified_with_trusted_signature=sum(run.signed for run in runs),
        unverified=_tally(sum((run.unverified for run in runs), Counter[str]())),
        stops=_tally(run.stop for run in runs),
        referee_stopped_episodes=sum(len(run.referee_stops) for run in runs),
        turn_cost_sources=_tally(sum((run.cost_sources for run in runs), Counter[str]())),
    )


def _load(
    root: Path, arms: Mapping[str, Mapping[tuple[str, int], _Launch]], plan: Plan
) -> dict[str, dict[tuple[str, int], _Run | str]]:
    """Every launched run, or the reason it cannot be used."""
    out: dict[str, dict[tuple[str, int], _Run | str]] = {name: {} for name in arms}
    owners: set[str] = set()
    for name, launches in arms.items():
        for block, launch in sorted(launches.items()):
            try:
                if launch.failed:
                    raise _Unusable("launch record reports a failure or was never closed")
                ledger = _read_ledger(root, launch)
                replays = [key for r in ledger.receipts.values() if (key := _replay_id(r))]
                ids = {*ledger.attempts, *ledger.receipts, *replays}
                if len(set(replays)) != len(replays) or not owners.isdisjoint(ids):
                    raise ComparisonRefused("an attempt, receipt or Witness run is used twice")
                owners |= ids
                out[name][block] = _observe(root, launch, ledger, plan)
            except _Unusable as exc:
                out[name][block] = str(exc)
    return out


def analyze(root: Path, plan: Plan) -> Report:
    """Compare two arms of one study. Raises :class:`ComparisonRefused` if they must not be."""
    arms = _read_launches(root, plan)
    runs = _load(root, arms, plan)
    blocks = sorted({block for launches in arms.values() for block in launches})
    specs: dict[str, ProblemSpec] = {}
    for side in (side for loaded in runs.values() for side in loaded.values()):
        if isinstance(side, _Run) and side.problem is not None:
            specs[side.launch.pack] = side.problem
    if any(spec.baseline_metric is None for spec in specs.values()):
        raise ComparisonRefused("a problem has no baseline, so progress has no start")
    absent = "no launch record for this block"
    paired = {b: [runs[a].get(b, absent) for a in (plan.arm_x, plan.arm_y)] for b in blocks}
    axes = tuple(
        _axis_report(axis, [_pair(b, paired[b], axis, specs.get(b[0]), plan) for b in blocks], plan)
        for axis in AXES
    )
    primary_axis = next(report for report in axes if report.axis == plan.primary_axis)
    primary = next(c for c in primary_axis.comparisons if not c.exploratory)
    x, y = (_arm_runs(a, list(runs[a].values())) for a in (plan.arm_x, plan.arm_y))
    launches = [launch for group in arms.values() for launch in group.values()]
    problems = {
        launch.pack: ProblemInfo(
            launch.problem_sha256,
            spec.verifier.direction.value if (spec := specs.get(launch.pack)) else None,
            spec.baseline_metric if spec else None,
            float(plan.targets[launch.pack]),
        )
        for launch in sorted(launches, key=lambda item: item.pack)
    }
    return Report(
        schema=SCHEMA,
        verdict=primary.verdict,
        reason=primary.reason,
        claim=(
            "Applies to problems like these: whole problems were resampled."
            if primary_axis.resampled == "problems"
            else "Applies to repeat runs on these problems only, not to other problems."
        ),
        primary_axis=plan.primary_axis,
        primary_metric=plan.primary_metric,
        x=x,
        y=y,
        problems=problems,
        planned_pairs=len(blocks),
        min_pairs=MIN_PAIRS,
        min_pairs_per_problem=MIN_PAIRS_PER_PROBLEM,
        confidence_level=LEVEL,
        bootstrap_draws=DRAWS,
        seed=plan.seed,
        evidence_floor=plan.evidence_floor.name.lower(),
        min_replicates=plan.min_replicates,
        signatures_required=plan.signatures_required,
        axes=axes,
        notices=tuple(_notices(launches, paired, primary_axis, problems, (x, y))),
    )


def _notices(
    launches: Sequence[_Launch],
    paired: Mapping[tuple[str, int], Sequence[_Run | str]],
    primary: AxisReport,
    problems: Mapping[str, ProblemInfo],
    arms: tuple[ArmRuns, ArmRuns],
) -> list[str]:
    out = [
        ANYTIME_NOTE,
        "Costs, event order and launch records come from the coordinator and are not signed.",
        "No study id is recorded. Matching names, seeds and digests cannot prove that these runs "
        "belong to one study.",
        POWER_NOTE,
        "The interval is approximate and can miss rare large losses, so it does not name a winner "
        "alone. The conservative check holds for any independent differences, and often leaves "
        "small real ones unconfirmed.",
    ]
    if any(arm.verified > arm.verified_with_trusted_signature for arm in arms):
        out.append(
            "Some verified scores have no signature checked against a trusted key. They are only "
            "as trustworthy as whoever can write the ledger."
        )
    loaded = [side for pair in paired.values() for side in pair if isinstance(side, _Run)]
    if old := sum(not run.tracked for run in loaded):
        out.append(f"{old} of {len(loaded)} runs: {UNTRACKED}")
    for pack in sorted({launch.pack for launch in launches if launch.lock_sha256 is None}):
        out.append(
            f"No pack lock digest is recorded for {pack}. Only its problem digest was compared."
        )
    for info in problems.values():
        if info.baseline is not None and (
            progress(
                info.baseline, info.baseline, info.target, minimize=info.direction == "minimize"
            )
            == 1
        ):
            out.append("A target is already met by the baseline, so its pairs are all ties.")
            break
    if any(arm.turn_cost_sources.get("pricing") for arm in arms):
        out.append("Some dollar costs are tokens times a configured price, not a provider's bill.")
    early = [arm.stops.get("other", 0) for arm in arms]
    if any(early):
        out.append(
            f"Informative censoring is possible: {early[0]} X runs and {early[1]} Y runs stopped "
            "before their episode target or budget."
        )
    referee = [arm.referee_stopped_episodes for arm in arms]
    if any(referee):
        out.append(
            f"Informative censoring is possible: a plateau referee ended {referee[0]} X episodes "
            f"and {referee[1]} Y episodes because of their progress."
        )
    late = [arm.reached - arm.reached_within_horizon for arm in (primary.x, primary.y)]
    if any(late):
        out.append(
            f"On the primary axis {late[0]} X runs and {late[1]} Y runs reached the target only "
            "after the other run of their pair had ended. That counts as not reached in time."
        )
    mixed = 0
    for sides in paired.values():
        seen = [side.environments for side in sides if isinstance(side, _Run)]
        mixed += len(set[str]().union(*seen)) > 1
    if mixed:
        out.append(f"{mixed} pairs were verified in more than one Witness environment.")
    return out


def render_json(report: Report) -> str:
    return json.dumps(asdict(report), indent=2, sort_keys=True, allow_nan=False) + "\n"


def _md(text: str) -> str:
    """Escape a name: no markup, HTML, table breaks, mentions or links."""
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return re.sub(r"([\\`*_\[\]|~#@!])", r"\\\1", " ".join(text.split()))


def _show(value: float | None, digits: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{digits}g}"


_VERDICTS: Final[dict[VerdictName, str]] = {
    "x_better": "X better",
    "y_better": "Y better",
    "inconclusive": "inconclusive",
    "insufficient_data": "insufficient data",
}


def render_markdown(report: Report) -> str:
    lines = [
        f"# {_VERDICTS[report.verdict]}",
        "",
        f"X is {_md(report.x.name)}, Y is {_md(report.y.name)}. "
        f"Primary: {_md(report.primary_metric)} on {_md(report.primary_axis)}. "
        f"Reason: {report.reason}.",
        "",
        f"{report.claim} Positive numbers favour X, as a fraction of each pair's horizon.",
        "",
        "| Axis | Metric | Role | Pairs | Estimate | Approximate 95% interval "
        "| Conservative p | Verdict |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for axis in report.axes:
        for c in axis.comparisons:
            interval = "n/a" if c.ci_low is None else f"{_show(c.ci_low)} to {_show(c.ci_high)}"
            lines.append(
                f"| {_md(axis.axis)} | {_md(c.metric)} | "
                f"{'exploratory' if c.exploratory else 'primary'} | "
                f"{axis.usable_pairs}/{report.planned_pairs} | {_show(c.estimate)} | {interval} | "
                f"{_show(c.conservative_p)} | {_VERDICTS[c.verdict]} |"
            )
    lines += [
        "",
        "## Reaching the target",
        "",
        "| Axis | Arm | Reached | Within horizon | Censored | Mean cost, capped at horizon "
        "| Mean AUPC |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for axis in report.axes:
        for label, arm in (("X", axis.x), ("Y", axis.y)):
            lines.append(
                f"| {_md(axis.axis)} | {label} | {arm.reached}/{axis.usable_pairs} | "
                f"{arm.reached_within_horizon} | {arm.censored} | "
                f"{_show(arm.mean_cost_capped_at_horizon)} | {_show(arm.mean_aupc)} |"
            )
    lines += ["", "## Problems", ""]
    for name, info in report.problems.items():
        lines.append(
            f"- {_md(name)}: {info.direction or 'direction not recorded'}, baseline "
            f"{_show(info.baseline, 6)}, target {_show(info.target, 6)}, "
            f"digest {info.problem_sha256[:12]}"
        )
    lines += ["", "## Excluded", ""]
    excluded = [
        f"- {_md(axis.axis)}: {count} pairs, {_md(reason)}"
        for axis in report.axes
        for reason, count in axis.exclusions.items()
    ]
    excluded += [
        f"- {label}: {count} of {arm.attempts} attempts gave no progress, {_md(reason)}"
        for label, arm in (("X", report.x), ("Y", report.y))
        for reason, count in arm.unverified.items()
    ]
    lines += excluded or ["Nothing."]
    lines += ["", "## Notices", "", *(f"- {_md(notice)}" for notice in report.notices), ""]
    lines.append(
        f"Bootstrap: {report.bootstrap_draws} draws, seed {report.seed}. An excluded pair counts "
        f"as the worst case for each end of the interval. No winner below {report.min_pairs} pairs."
    )
    return "\n".join(lines) + "\n"
