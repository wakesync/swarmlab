"""Package a Phase 1 matched-budget A/B/C benchmark into an external-safe bundle.

Input is one experiment directory::

    config.json                 problem_id, baseline_s or baseline_metric, episodes, ...
    results.json                optional claims, compared with the recomputed totals
    arm_a_solo/                 (or arm_a_strong_solo)
    arm_b_uncoordinated_parallel/
    arm_c_coordinated_swarm/
        meta.json               run status, wall time and router counters
        report.json             optional claims, compared like results.json
        telemetry.sqlite        SwarmEvent store
        ledger.jsonl            optional, one {"kind": ..., "record": ...} per line, where
                                kind is problems, attempts or receipts
        ledger/ledger.sqlite3   optional, the live ledger, instead of ledger.jsonl

Every metric comes from the event store and the ledger. ``results.json`` and
``report.json`` are only ever compared with it. A difference is published as a
discrepancy and never as a winner. Damaged evidence, a credential or a host path in the
output refuses the whole bundle.

Router counters give one measured total per arm. Points inside an arm are estimated by
sharing that total out by model tokens, and the bundle says so.

The credential detector lives in the harness layer, which telemetry may not import, so
the caller passes it in. Errors name an input role and a fixed reason, never a path or
file content.
"""

from __future__ import annotations

import hashlib
import html
import json
import math
import os
import re
import secrets
import shlex
import sqlite3
import stat
from collections import Counter, defaultdict
from collections.abc import Callable, Generator, Iterable, Sequence
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

from swarmlab.contracts import (
    Attempt,
    EvidenceLevel,
    MetricDirection,
    ProblemSpec,
    Verdict,
    VerificationReceipt,
    attempt_id_matches_content,
    receipt_id_matches_content,
    sha256_text,
)
from swarmlab.contracts._telemetry_text import scrub_telemetry_text
from swarmlab.contracts.atomic import atomic_place_new
from swarmlab.contracts.models import verify_receipt_signature
from swarmlab.contracts.telemetry_stream import UNTRACKED, check_stream
from swarmlab.telemetry.limits import bounded
from swarmlab.telemetry.schema import EventKind, SourceRuntime, SwarmEvent

SCHEMA = "swarmlab-phase1-receipt-package/v1"
MANIFEST_SCHEMA = "swarmlab-phase1-bundle-manifest/v1"
MANIFEST = "bundle_manifest.json"

EXIT_OK, EXIT_REFUSED, EXIT_INCOMPLETE, EXIT_INPUT = 0, 1, 2, 4

SOLO, PARALLEL, SWARM = "arm_a_solo", "arm_b_uncoordinated_parallel", "arm_c_coordinated_swarm"
ARMS = {
    SOLO: "Arm A: solo",
    PARALLEL: "Arm B: uncoordinated parallel",
    SWARM: "Arm C: coordinated swarm",
}
ALIASES = {name: name for name in ARMS} | {"arm_a_strong_solo": SOLO}

MAX_JSON_BYTES = 8 * 1024 * 1024
MAX_LEDGER_BYTES = 64 * 1024 * 1024
MAX_DB_BYTES = 256 * 1024 * 1024
MAX_ROW_BYTES = 4 * 1024 * 1024
MAX_EVENTS = 200_000
MAX_RECORDS = 20_000
MAX_EPISODES = 2_000
MAX_DEPTH = 48
MAX_ENTRIES = 10_000
_SQLITE_STEP = 100_000
_SQLITE_MAX_CALLS = 5_000

type Object = dict[str, object]
type Detector = Callable[[str], str | None]

_PROBLEM_ID = re.compile(r"[a-z0-9][a-z0-9._-]{0,127}")
_LABEL = re.compile(r"[a-z0-9_]{1,40}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_UTC = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")
# Any absolute path, a known root even after ':' or '/', a home shorthand, a drive letter.
_HOST_PATH = re.compile(
    r"(?<![\w.:/<])/[\w.-]"
    r"|(?<![\w.<])/(?:home|Users|root|tmp|var|srv|mnt|opt|etc|usr|private|proc|dev|run|media)\b"
    r"|(?<!\w)~/|(?<![A-Za-z])[A-Za-z]:\\|file:/"
)

LIMITS = (
    "Each arm ran once. The verdict has no confidence interval and no significance test.",
    "Event digests detect damage and careless edits. They are not signatures. Only Witness signatures checked against a pinned key show who made a measurement.",
    "Router totals are the change in shared router counters while an arm ran. Any other traffic on that router is counted too.",
    "Arms match on episode count and configured budget. Their measured spend and wall time can differ, so the comparison at equal spend is given as well.",
    "Best metric means the best promoted one. An episode can measure better than the frontier by less than the runner's noise floor and not be promoted. The curves in summary.json keep every measurement.",
    "A patch counts as a duplicate only when its bytes are identical to an earlier patch in the same arm. Rejected patches that never reached the ledger are not counted.",
)


class PackagerError(ValueError):
    """Unusable input or output. The message never holds a path or file content."""

    exit_code = EXIT_INPUT


class RefusedError(PackagerError):
    """Damaged evidence or unsafe output. Nothing is published."""

    exit_code = EXIT_REFUSED


# Strict decoding -----------------------------------------------------------


def _unique(items: list[tuple[str, object]]) -> Object:
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate key")
    return result


def _finite(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("non-finite number")
    return value


def _check_depth(value: object, depth: int = 0) -> None:
    if depth > MAX_DEPTH:
        raise ValueError("nested too deeply")
    if isinstance(value, dict):
        for child in cast(Object, value).values():
            _check_depth(child, depth + 1)
    elif isinstance(value, list):
        for child in cast(list[object], value):
            _check_depth(child, depth + 1)


def strict_object(data: bytes | str, role: str) -> Object:
    """Decode one JSON object. Duplicate keys, NaN, infinity and deep nesting are errors."""
    try:
        text = data.decode("utf-8") if isinstance(data, bytes) else data
        value: object = json.loads(
            text, object_pairs_hook=_unique, parse_constant=_finite, parse_float=_finite
        )
        _check_depth(value)
    except (ValueError, RecursionError):
        raise PackagerError(f"{role}: invalid JSON") from None
    if not isinstance(value, dict):
        raise PackagerError(f"{role}: expected a JSON object")
    return cast(Object, value)


def _number(source: Object, key: str, role: str) -> float | None:
    value = source.get(key)
    if value is None:
        return None
    if type(value) not in (int, float) or abs(cast(float, value)) > 1e15:
        raise PackagerError(f"{role}: invalid number in {key}")
    return float(cast(float, value))


def _count(source: Object, key: str, role: str) -> int | None:
    value = source.get(key)
    if value is None:
        return None
    if type(value) is not int or not 0 <= value <= 10**15:
        raise PackagerError(f"{role}: invalid count in {key}")
    return value


def _child(source: Object, key: str, role: str) -> Object:
    value = source.get(key)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise PackagerError(f"{role}: {key} is not an object")
    return cast(Object, value)


# Confined reads ------------------------------------------------------------

_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


@contextmanager
def _directory(path: Path, role: str) -> Generator[int]:
    """Open a directory one component at a time, following no symlink."""
    if ".." in path.parts:
        raise PackagerError(f"{role}: parent traversal refused")
    full = path.absolute()
    fd = -1
    try:
        try:
            fd = os.open(full.anchor, _DIR_FLAGS)
            for part in full.parts[1:]:
                child = os.open(part, _DIR_FLAGS, dir_fd=fd)
                os.close(fd)
                fd = child
        except (OSError, ValueError):
            raise PackagerError(f"{role}: missing directory or symlink") from None
        yield fd
    finally:
        if fd >= 0:
            os.close(fd)


@contextmanager
def _subdirectory(parent: int, name: str, role: str) -> Generator[int]:
    try:
        fd = os.open(name, _DIR_FLAGS, dir_fd=parent)
    except OSError:
        raise PackagerError(f"{role}: not a plain directory") from None
    try:
        yield fd
    finally:
        os.close(fd)


def _entries(folder: int, role: str) -> set[str]:
    try:
        names = os.listdir(folder)
    except OSError:
        raise PackagerError(f"{role}: unreadable directory") from None
    if len(names) > MAX_ENTRIES:
        raise PackagerError(f"{role}: too many entries")
    return set(names)


def _read(folder: int, name: str, limit: int, role: str) -> bytes | None:
    """Read a bounded regular file, or return None when it does not exist."""
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder)
    except FileNotFoundError:
        return None
    except OSError:
        raise PackagerError(f"{role}: unreadable or symlink") from None
    with os.fdopen(fd, "rb") as handle:
        try:
            before = os.fstat(fd)
            if not stat.S_ISREG(before.st_mode):
                raise PackagerError(f"{role}: not a regular file")
            data = bounded(handle, limit)
            after = os.fstat(fd)
        except OSError:
            raise PackagerError(f"{role}: unreadable") from None
        except PackagerError:
            raise
        except ValueError:
            raise PackagerError(f"{role}: size limit exceeded") from None
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise PackagerError(f"{role}: changed while being read")
    return data


@dataclass
class _Source:
    """One open input directory. Records the digest of every file it reads."""

    fd: int
    role: str
    digests: dict[str, str] = field(default_factory=dict[str, str])

    def read(self, name: str, limit: int) -> bytes | None:
        data = _read(self.fd, name, limit, f"{self.role} {name}")
        if data is not None:
            self.digests[name] = hashlib.sha256(data).hexdigest()
        return data

    def object(self, name: str) -> Object | None:
        data = self.read(name, MAX_JSON_BYTES)
        return None if data is None else strict_object(data, f"{self.role} {name}")

    @contextmanager
    def database(self, name: str) -> Generator[sqlite3.Connection | None]:
        """Open a private copy, so SQLite never touches the input directory."""
        role = f"{self.role} {name}"
        main = self.read(name, MAX_DB_BYTES)
        # The shared-memory index is rebuilt from the WAL, but must still be a plain file.
        self.read(name + "-shm", MAX_DB_BYTES)
        self.digests.pop(name + "-shm", None)
        journal = self.read(name + "-journal", MAX_DB_BYTES)
        wal = self.read(name + "-wal", MAX_DB_BYTES)
        if main is None:
            if wal or journal:
                raise PackagerError(f"{role}: journal without a database")
            yield None
            return
        if journal:
            raise PackagerError(f"{role}: unfinished transaction")
        if wal and self.read(name, MAX_DB_BYTES) != main:
            raise PackagerError(f"{role}: changed while being read")
        with TemporaryDirectory(prefix="swarmlab-phase1-") as tmp:
            copy = Path(tmp) / "copy.sqlite"
            copy.write_bytes(main)
            connection: sqlite3.Connection | None = None
            try:
                if wal:
                    Path(tmp, "copy.sqlite-wal").write_bytes(wal)
                    merged = sqlite3.connect(copy, isolation_level=None)
                    try:
                        _confine(merged)
                        merged.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
                    finally:
                        merged.close()
                uri = f"{copy.as_uri()}?mode=ro&immutable=1"
                connection = sqlite3.connect(uri, uri=True, isolation_level=None)
                _confine(connection)
                if connection.execute("PRAGMA quick_check(1)").fetchone() != ("ok",):
                    raise PackagerError(f"{role}: damaged database")
                yield connection
            except (sqlite3.Error, OverflowError):
                raise PackagerError(f"{role}: damaged or oversized database") from None
            finally:
                if connection is not None:
                    connection.close()


def _confine(connection: sqlite3.Connection) -> None:
    calls = 0

    def expired() -> int:
        nonlocal calls
        calls += 1
        return int(calls > _SQLITE_MAX_CALLS)

    connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_ROW_BYTES)
    connection.set_progress_handler(expired, _SQLITE_STEP)
    connection.execute("PRAGMA trusted_schema=OFF")


def _rows(cursor: sqlite3.Cursor, limit: int, role: str) -> list[tuple[object, ...]]:
    """Fetch rows within a count and byte budget. A computed column can outgrow the file."""
    rows: list[tuple[object, ...]] = []
    size = 0
    for row in cursor:
        size += sum(len(value) for value in row if isinstance(value, str | bytes))
        if len(rows) >= limit or size > MAX_DB_BYTES:
            raise PackagerError(f"{role}: too many rows or bytes")
        rows.append(row)
    return rows


def _plain_table(connection: sqlite3.Connection, name: str) -> bool:
    row = connection.execute("SELECT type, sql FROM sqlite_schema WHERE name=?", (name,)).fetchone()
    return (
        row is not None
        and row[0] == "table"
        and re.match(r"\s*CREATE\s+TABLE\b", str(row[1]), re.IGNORECASE) is not None
    )


# Configuration -------------------------------------------------------------


@dataclass(frozen=True)
class Config:
    problem_id: str
    direction: str | None
    baseline: float
    unit: str
    episodes: int
    noise_floor_ratio: float
    parallel_concurrency: int | None
    max_budget_usd: float | None
    per_run_budget_usd: float | None
    max_turns: int | None
    created_utc: str | None


def _firewall(text: str, detect: Detector) -> None:
    if not text.isascii() or any((ord(c) < 32 and c != "\n") or ord(c) == 127 for c in text):
        raise RefusedError("output: control or non-ASCII character")
    if _HOST_PATH.search(text):
        raise RefusedError("output: host path")
    try:
        leaks = scrub_telemetry_text(text)[1]
    except ValueError:
        leaks = 1
    if leaks or detect(text) is not None:
        raise RefusedError("output: credential or private identifier")


def _read_config(raw: Object, detect: Detector) -> Config:
    role = "config.json"
    problem = raw.get("problem_id")
    if not isinstance(problem, str):
        raise PackagerError(f"{role}: missing problem_id")
    _firewall(problem, detect)
    if not _PROBLEM_ID.fullmatch(problem):
        raise PackagerError(f"{role}: invalid problem_id")
    seconds, plain = _number(raw, "baseline_s", role), _number(raw, "baseline_metric", role)
    baseline = plain if seconds is None else seconds
    if baseline is None or (plain is not None and seconds is not None and plain != seconds):
        raise PackagerError(f"{role}: missing or conflicting baseline")
    direction = raw.get("direction")
    if direction is None and seconds is not None:
        direction = "minimize"  # A duration in seconds: lower is better.
    if direction not in (None, "minimize", "maximize"):
        raise PackagerError(f"{role}: invalid direction")
    episodes = _count(raw, "episodes", role)
    if episodes is None or not 1 <= episodes <= MAX_EPISODES:
        raise PackagerError(f"{role}: missing or invalid episodes")
    noise = _number(raw, "noise_floor_ratio", role) or 0.0
    if not 0 <= noise <= 0.5:
        raise PackagerError(f"{role}: invalid noise_floor_ratio")
    created = raw.get("created_utc")
    if created is not None and not (isinstance(created, str) and _UTC.fullmatch(created)):
        raise PackagerError(f"{role}: invalid created_utc")
    return Config(
        problem_id=problem,
        direction=cast(str | None, direction),
        baseline=baseline,
        unit="s" if seconds is not None else "",
        episodes=episodes,
        noise_floor_ratio=noise,
        parallel_concurrency=_count(raw, "parallel_concurrency", role),
        max_budget_usd=_number(raw, "max_budget_usd", role),
        per_run_budget_usd=_number(raw, "per_run_budget_usd", role),
        max_turns=_count(raw, "max_turns", role),
        created_utc=created,
    )


# Evidence ------------------------------------------------------------------


@dataclass
class Ledger:
    problems: dict[str, ProblemSpec] = field(default_factory=dict[str, ProblemSpec])
    attempts: dict[str, Attempt] = field(default_factory=dict[str, Attempt])
    receipts: dict[str, VerificationReceipt] = field(default_factory=dict[str, VerificationReceipt])

    def add(self, kind: object, record: Object, role: str) -> None:
        try:
            if kind == "problems":
                problem = ProblemSpec.model_validate(record)
                fresh = self.problems.setdefault(problem.problem_id, problem) is problem
            elif kind == "attempts":
                attempt = Attempt.model_validate(record)
                if not attempt_id_matches_content(attempt):
                    raise RefusedError(f"{role}: attempt does not match its ID")
                fresh = self.attempts.setdefault(attempt.attempt_id, attempt) is attempt
            elif kind == "receipts":
                receipt = VerificationReceipt.model_validate(record)
                if not receipt_id_matches_content(receipt):
                    raise RefusedError(f"{role}: receipt does not match its ID")
                fresh = self.receipts.setdefault(receipt.receipt_id, receipt) is receipt
            else:
                raise PackagerError(f"{role}: unknown record kind")
        except PackagerError:
            raise
        except (ValueError, TypeError, RecursionError):
            raise RefusedError(f"{role}: invalid ledger record") from None
        if not fresh:
            raise RefusedError(f"{role}: duplicate ledger record")


def _read_ledger(source: _Source, names: set[str]) -> Ledger | None:
    ledger = Ledger()
    lines = source.read("ledger.jsonl", MAX_LEDGER_BYTES)
    if lines is not None:
        role = f"{source.role} ledger.jsonl"
        rows = lines.removesuffix(b"\n").split(b"\n") if lines else []
        if len(rows) > MAX_RECORDS:
            raise PackagerError(f"{role}: too many records")
        for row in rows:
            entry = strict_object(row, role)
            if entry.keys() != {"kind", "record"}:
                raise PackagerError(f"{role}: expected kind and record")
            ledger.add(entry["kind"], _child(entry, "record", role), role)
    if "ledger" not in names:
        return None if lines is None else ledger
    with _subdirectory(source.fd, "ledger", f"{source.role} ledger") as fd:
        nested = _Source(fd, f"{source.role} ledger")
        role = f"{nested.role} ledger.sqlite3"
        with nested.database("ledger.sqlite3") as db:
            if db is None:
                return None if lines is None else ledger
            if lines is not None:
                raise PackagerError(f"{source.role}: two ledgers")
            if not _plain_table(db, "records"):
                raise PackagerError(f"{role}: no records table")
            query = "SELECT kind, body FROM records ORDER BY kind, id"
            found = _rows(db.execute(query), MAX_RECORDS, role)
        for kind, body in found:
            if not isinstance(body, bytes):
                raise PackagerError(f"{role}: invalid record")
            ledger.add(kind, strict_object(body, role), role)
        source.digests.update({f"ledger/{k}": v for k, v in nested.digests.items()})
    return ledger


@dataclass(frozen=True)
class Events:
    run_id: str
    runtime: str | None
    rows: tuple[SwarmEvent, ...]

    def of(self, kind: EventKind) -> list[SwarmEvent]:
        return [event for event in self.rows if event.kind is kind]


def _read_events(source: _Source) -> Events | None:
    role = f"{source.role} telemetry.sqlite"
    with source.database("telemetry.sqlite") as db:
        if db is None:
            return None
        if not _plain_table(db, "events"):
            raise PackagerError(f"{role}: no events table")
        query = (
            "SELECT run_id, seq, tick, kind, event_json, event_sha256 FROM events "
            "ORDER BY run_id, seq"
        )
        rows = _rows(db.execute(query), MAX_EVENTS, role)
        runtimes: list[tuple[object, object]] = []
        if _plain_table(db, "run_provenance"):
            runtimes = db.execute(
                "SELECT run_id, source_runtime FROM run_provenance LIMIT 2"
            ).fetchall()
    if not rows:
        return None
    events: list[SwarmEvent] = []
    for expected, (run_id, seq, tick, kind, body, digest) in enumerate(rows, 1):
        if not isinstance(body, str):
            raise PackagerError(f"{role}: invalid event")
        decoded = strict_object(body, role)
        try:
            event = SwarmEvent.model_validate(decoded)
        except (ValueError, TypeError, RecursionError):
            raise RefusedError(f"{role}: event does not match its digest or schema") from None
        columns = (event.run_id, event.seq, event.tick, event.kind.value, event.event_sha256)
        if columns != (run_id, seq, tick, kind, digest):
            raise RefusedError(f"{role}: event does not match its row")
        if event.run_id != rows[0][0]:
            raise RefusedError(f"{role}: more than one run")
        if event.seq != expected:
            raise RefusedError(f"{role}: missing events")
        events.append(event)
    known = {item.value for item in SourceRuntime}
    runtime = runtimes[0][1] if len(runtimes) == 1 and runtimes[0][0] == rows[0][0] else None
    return Events(
        events[0].run_id,
        runtime if isinstance(runtime, str) and runtime in known else None,
        tuple(events),
    )


# Arm recomputation ---------------------------------------------------------


@dataclass(frozen=True)
class Discrepancy:
    source: str
    arm: str | None
    field: str
    supplied: float | str | None
    recomputed: float | str | None


@dataclass(frozen=True)
class Point:
    episode: int
    spend_usd: float | None
    wall_min: float
    metric: float | None
    promoted: bool
    best: float
    stop_reason: str
    attempt_id: str | None
    parent_attempt_id: str | None


@dataclass(frozen=True)
class Patches:
    known: int
    duplicates: int | None
    duplicate_rate: float | None
    dead_end_repeats: int | None
    dead_end_repeat_rate: float | None


@dataclass(frozen=True)
class Niches:
    count: int
    distinct_results: int
    shannon_diversity: float


@dataclass(frozen=True)
class Promotion:
    episode: int
    attempt_id: str | None
    metric: float
    receipt_ids: tuple[str, ...]
    accepted: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class Provenance:
    ledger_present: bool
    receipts: int
    pinned_signatures: int
    unpinned_signatures: int
    invalid_signatures: int
    unsigned: int
    promotions_accepted: int
    promotions_unaccepted: int
    promotions: tuple[Promotion, ...]
    verified: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class Arm:
    label: str
    complete: bool
    incomplete_reasons: tuple[str, ...]
    episodes: int
    best_metric: float | None
    improvement: float | None
    promotions: int
    spend_usd: float | None
    spend_basis: str
    over_budget: bool | None
    router_requests: int | None
    wall_min: float | None
    patches: Patches
    niches: Niches
    board_posts: int
    board_reads: int | None
    stop_reasons: dict[str, int]
    provenance: Provenance
    curve: tuple[Point, ...]
    inputs: dict[str, str]


@dataclass
class _Audit:
    """State shared by the arms of one experiment."""

    config: Config
    minimize: bool
    pubkeys: tuple[str, ...]
    discrepancies: list[Discrepancy] = field(default_factory=list[Discrepancy])
    owners: dict[str, str] = field(default_factory=dict[str, str])
    untracked: list[str] = field(default_factory=list[str])

    def better(self, left: float, right: float) -> bool:
        return left < right if self.minimize else left > right

    def differ(
        self,
        source: str,
        arm: str | None,
        name: str,
        supplied: float | str | None,
        recomputed: float | str | None,
    ) -> None:
        self.discrepancies.append(Discrepancy(source, arm, name, supplied, recomputed))

    def claim(self, arm: str, kind: str, value: str) -> None:
        """Evidence belongs to one arm. The same run, attempt or replay in two is a copy."""
        if self.owners.setdefault(f"{kind}:{value}", arm) != arm:
            self.differ("evidence", arm, f"{kind} shared between arms", None, None)


@dataclass(frozen=True)
class _Leg:
    event: SwarmEvent
    metric: float | None
    promoted: bool
    attempt_id: str | None
    parent_id: str | None
    replicates: int
    stop_reason: str
    niche: str | None


def _leg(event: SwarmEvent, role: str) -> _Leg:
    payload = cast(Object, event.payload)
    promoted = payload.get("promoted")
    if type(promoted) is not bool:
        raise PackagerError(f"{role}: invalid promoted flag")
    ids: list[str | None] = []
    for key in ("attempt_id", "parent_attempt_id"):
        value = payload.get(key)
        if value is not None and not (isinstance(value, str) and _HEX64.fullmatch(value)):
            raise PackagerError(f"{role}: invalid {key}")
        ids.append(value)
    reason, niche = payload.get("stop_reason"), payload.get("result_niche_key")
    metric = _number(payload, "metric", role)
    if promoted and (metric is None or ids[0] is None):
        raise RefusedError(f"{role}: promotion without a metric or attempt")
    return _Leg(
        event=event,
        metric=metric,
        promoted=promoted,
        attempt_id=ids[0],
        parent_id=ids[1],
        replicates=_count(payload, "replicates", role) or 0,
        stop_reason=reason if isinstance(reason, str) and _LABEL.fullmatch(reason) else "other",
        niche=niche if isinstance(niche, str) else None,
    )


def _spend(
    meta: Object, events: Events, legs: Sequence[_Leg], role: str
) -> tuple[list[float | None], float | None, str, int | None]:
    """Return spend at each leg, the arm total, its basis and the router request count."""
    before, after = _child(meta, "router_before", role), _child(meta, "router_after", role)
    start, end = _number(before, "equiv_cost_usd", role), _number(after, "equiv_cost_usd", role)
    first, last = _count(before, "requests", role), _count(after, "requests", role)
    requests = last - first if first is not None and last is not None and last >= first else None
    turns = events.of(EventKind.LLM_TURN)

    def running(weights: list[float]) -> list[float]:
        # Every turn up to a leg's end counts, including turns of legs still running.
        result: list[float] = []
        total, position = 0.0, 0
        for leg in legs:
            while position < len(turns) and turns[position].seq <= leg.event.seq:
                total += weights[position]
                position += 1
            result.append(total)
        return result

    if start is not None and end is None:
        return [None] * len(legs), None, "router_total_pending", None
    if start is None or end is None:
        costs = [_number(cast(Object, t.payload), "cost_usd", role) for t in turns]
        known = [c for c in costs if c is not None]
        if not known or len(known) != len(costs) or min(known) < 0:
            return [None] * len(legs), None, "not_recorded", requests
        return list(running(known)), math.fsum(known), "telemetry_cost", requests
    if end < start:
        return [None] * len(legs), None, "router_counter_reset", None
    total = end - start
    weights = [
        float(
            (_count(cast(Object, t.payload), "prompt_tokens", role) or 0)
            + (_count(cast(Object, t.payload), "completion_tokens", role) or 0)
        )
        for t in turns
    ]
    whole = math.fsum(weights)
    if whole > 0:
        shares = [value / whole for value in running(weights)]
        basis = "router_total_shared_by_tokens"
    else:
        shares = [(index + 1) / len(legs) for index in range(len(legs))]
        basis = "router_total_shared_by_episode"
    return [total * min(1.0, share) for share in shares], total, basis, requests


def _patches(legs: Sequence[_Leg], ledger: Ledger | None) -> Patches:
    seen: set[str] = set()
    dead: set[str] = set()
    known = duplicates = repeats = 0
    for leg in legs:
        attempt = ledger.attempts.get(leg.attempt_id or "") if ledger else None
        if attempt is None:
            continue
        digest = sha256_text(attempt.patch_diff)
        known += 1
        duplicates += digest in seen
        repeats += digest in dead
        seen.add(digest)
        if not leg.promoted:
            dead.add(digest)
    if not known:
        return Patches(0, None, None, None, None)
    return Patches(known, duplicates, duplicates / known, repeats, repeats / known)


def _niches(legs: Sequence[_Leg], events: Events) -> Niches:
    results = Counter(leg.niche for leg in legs if leg.niche is not None)
    total = sum(results.values())
    entropy = -math.fsum(n / total * math.log(n / total) for n in results.values())
    inserted = sum(
        event.payload.get("name") == "niche_inserted"
        for event in events.of(EventKind.METRIC_SAMPLE)
    )
    return Niches(inserted or len(results), len(results), max(0.0, entropy))


def _witnessed_median(values: Sequence[float], minimize: bool) -> float:
    """Take the worse middle value of an even set, as the promotion rule does."""
    ordered = sorted(values)
    return ordered[len(ordered) // 2 if minimize else (len(ordered) - 1) // 2]


def _signature(receipt: VerificationReceipt, ledger: Ledger, pubkeys: tuple[str, ...]) -> str:
    if receipt.signature_hex is None:
        return "unsigned"
    attempt = ledger.attempts.get(receipt.attempt_id)
    problem = ledger.problems.get(receipt.problem_id)
    if attempt is None or problem is None:
        return "invalid"  # The signed patch and command have nothing to be checked against.
    patch = sha256_text(attempt.patch_diff)
    command = sha256_text(shlex.join(problem.verifier.command))

    def valid(keys: tuple[str, ...] | None) -> bool:
        return verify_receipt_signature(
            receipt,
            trusted_pubkeys=keys,
            expected_patch_sha256=patch,
            expected_command_sha256=command,
        )

    if pubkeys and valid(pubkeys):
        return "pinned"
    return "unpinned" if valid(None) else "invalid"


def _provenance(
    name: str, legs: Sequence[_Leg], events: Events, ledger: Ledger | None, audit: _Audit
) -> Provenance:
    book = ledger or Ledger()
    signatures = {rid: _signature(r, book, audit.pubkeys) for rid, r in book.receipts.items()}
    by_attempt: dict[str, list[VerificationReceipt]] = defaultdict(list)
    for receipt in book.receipts.values():
        by_attempt[receipt.attempt_id].append(receipt)
        if receipt.request_nonce is not None:
            audit.claim(name, "witness replay", receipt.request_nonce)
    verdicts: dict[str, list[Object]] = defaultdict(list)
    for event in events.of(EventKind.ORACLE_VERDICT):
        verdicts[str(event.payload.get("attempt_id"))].append(cast(Object, event.payload))
    problem = book.problems.get(audit.config.problem_id)

    def problems(leg: _Leg) -> list[str]:
        """Explain why the evidence for one passing attempt is not acceptable."""
        found: list[str] = []
        attempt = book.attempts.get(leg.attempt_id or "")
        receipts = by_attempt.get(leg.attempt_id or "", [])
        decisions = verdicts.get(leg.attempt_id or "", [])
        # One rejection outweighs any number of passes, whatever their order.
        if not decisions or any(
            d.get("verdict") != "pass" or d.get("security_acceptance") is not True
            for d in decisions
        ):
            found.append("no_accepted_oracle_verdict")
        if problem is None:
            found.append("missing_problem")
        if attempt is None:
            found.append("missing_attempt")
        elif attempt.problem_id != audit.config.problem_id:
            found.append("wrong_problem")
        elif problem is not None and attempt.base_sha != problem.base_sha:
            found.append("wrong_base")
        if not receipts:
            return [*found, "missing_receipt"]
        if len(receipts) < leg.replicates:
            found.append("missing_replicates")
        if any(
            r.verdict is not Verdict.PASS
            or not r.security_acceptance
            or r.evidence_level < EvidenceLevel.LIMITED
            for r in receipts
        ):
            found.append("receipt_not_accepted")
        if any(
            r.problem_id != audit.config.problem_id
            or (problem is not None and r.replayed_from_base_sha != problem.base_sha)
            for r in receipts
        ):
            found.append("receipt_for_other_work")
        nonces = [r.request_nonce for r in receipts if r.request_nonce is not None]
        if len(set(nonces)) != len(nonces):
            found.append("repeated_witness_replay")
        states = {signatures[r.receipt_id] for r in receipts}
        found += [f"signature_{state}" for state in sorted(states - {"pinned"})]
        return found

    promotions: list[Promotion] = []
    supported, unverified = False, False
    for episode, leg in enumerate(legs, 1):
        if leg.metric is None:
            continue
        if leg.attempt_id is None:
            unverified = True
            continue
        receipts = by_attempt.get(leg.attempt_id, [])
        values = [r.metric_value for r in receipts if r.metric_value is not None]
        if values:
            median = _witnessed_median(values, audit.minimize)
            if not math.isclose(median, leg.metric, rel_tol=1e-9, abs_tol=1e-12):
                audit.differ(
                    "telemetry.sqlite", name, f"episode {episode} metric", leg.metric, median
                )
        reasons = problems(leg)
        supported |= not reasons
        if leg.promoted:
            ids = tuple(sorted(r.receipt_id for r in receipts))
            promotions.append(
                Promotion(episode, leg.attempt_id, leg.metric, ids, not reasons, tuple(reasons))
            )
        elif reasons:
            unverified = True  # The curve publishes this number too.
    counts = Counter(signatures.values())
    accepted = sum(p.accepted for p in promotions)
    problems_found: list[str] = []
    if not supported:
        problems_found.append("no_verified_metric")
    if accepted != len(promotions):
        problems_found.append("unaccepted_promotions")
    if unverified:
        problems_found.append("unverified_measurements")
    if counts["invalid"]:
        problems_found.append("invalid_signatures")
    if events.runtime != SourceRuntime.SWARMLAB_FIRECRACKER.value:
        problems_found.append("runtime_not_firecracker")
    return Provenance(
        ledger_present=ledger is not None,
        receipts=len(book.receipts),
        pinned_signatures=counts["pinned"],
        unpinned_signatures=counts["unpinned"],
        invalid_signatures=counts["invalid"],
        unsigned=counts["unsigned"],
        promotions_accepted=accepted,
        promotions_unaccepted=len(promotions) - accepted,
        promotions=tuple(promotions),
        verified=not problems_found,
        reasons=tuple(problems_found),
    )


_NO_PROVENANCE = Provenance(False, 0, 0, 0, 0, 0, 0, 0, (), False, ("no_verified_metric",))


def _missing_arm(name: str, reasons: tuple[str, ...], inputs: dict[str, str]) -> Arm:
    return Arm(
        label=ARMS[name],
        complete=False,
        incomplete_reasons=reasons,
        episodes=0,
        best_metric=None,
        improvement=None,
        promotions=0,
        spend_usd=None,
        spend_basis="not_recorded",
        over_budget=None,
        router_requests=None,
        wall_min=None,
        patches=Patches(0, None, None, None, None),
        niches=Niches(0, 0, 0.0),
        board_posts=0,
        board_reads=None,
        stop_reasons={},
        provenance=_NO_PROVENANCE,
        curve=(),
        inputs=inputs,
    )


def _check_design(name: str, events: Events, audit: _Audit) -> None:
    """Compare the run's own settings with the config."""
    config = audit.config
    for event in events.of(EventKind.RUN_LIFECYCLE):
        payload = cast(Object, event.payload)
        if payload.get("phase") != "started":
            continue
        width = _count(payload, "concurrency", f"{name} telemetry.sqlite")
        planned = 1 if name == SOLO else config.parallel_concurrency
        if width is not None and planned is not None and width != planned:
            audit.differ("config.json", name, "concurrency", planned, width)
        cap = _number(payload, "max_budget_usd", f"{name} telemetry.sqlite")
        if None not in (cap, config.max_budget_usd) and cap != config.max_budget_usd:
            audit.differ("config.json", name, "max_budget_usd", config.max_budget_usd, cap)


def _check_lineage(name: str, legs: Sequence[_Leg], ledger: Ledger | None, audit: _Audit) -> None:
    """A parent from elsewhere means the arm did not start from the shared baseline."""
    own = {leg.attempt_id for leg in legs}
    earlier: set[str] = set()
    for episode, leg in enumerate(legs, 1):
        # An episode with no attempt names only its seed. It can fail before the seed's
        # own episode is logged, so for it any attempt of this arm will do.
        allowed = own if leg.attempt_id is None else earlier
        if leg.parent_id is not None and leg.parent_id not in allowed:
            audit.differ("telemetry.sqlite", name, f"episode {episode} outside parent", None, None)
        attempt = ledger.attempts.get(leg.attempt_id or "") if ledger else None
        if attempt is not None:
            parent = attempt.parent_attempt_id
            if parent is not None and parent not in earlier:
                audit.differ("ledger", name, f"episode {episode} outside parent", None, None)
            if parent != leg.parent_id:
                audit.differ("ledger", name, f"episode {episode} parent", None, None)
        if leg.attempt_id is not None:
            earlier.add(leg.attempt_id)


def _check_problems(ledgers: dict[str, Ledger], audit: _Audit) -> None:
    """Every arm must have had the same code, the same path rules and the same verifier."""
    first: Object | None = None
    for name, ledger in ledgers.items():
        problem = ledger.problems.get(audit.config.problem_id)
        if problem is None:
            continue
        identity: Object = {
            "repo_url": problem.repo_url,
            "base_sha": problem.base_sha,
            "allowed_paths": problem.allowed_paths,
            "frozen_paths": problem.frozen_paths,
        }
        # Taken from the model, so a field added to the verifier is compared too.
        for key, value in problem.verifier.model_dump().items():
            identity[f"verifier.{key}"] = value
        first = first or identity
        for key, value in identity.items():
            if value != first[key]:
                # The values can hold paths, so only the field is named.
                audit.differ("ledger", name, f"{key} differs between arms", None, None)


def _compute_arm(
    name: str,
    source: _Source,
    meta: Object,
    report: Object,
    events: Events,
    ledger: Ledger | None,
    audit: _Audit,
) -> Arm:
    role, config = f"{name} telemetry.sqlite", audit.config
    audit.claim(name, "run", events.run_id)
    for key, expected in (("run_id", events.run_id), ("arm", None)):
        value = meta.get(key)
        if key == "arm" and isinstance(value, str):
            value, expected = ALIASES.get(value), name
        if value is not None and value != expected:
            audit.differ("meta.json", name, key, None, None)
    legs = [_leg(event, role) for event in events.of(EventKind.LEG_COMPLETED)]
    if len(legs) > MAX_EPISODES:
        raise PackagerError(f"{role}: too many episodes")
    for leg in legs:
        if leg.event.payload.get("problem_id") != config.problem_id:
            raise RefusedError(f"{role}: episode for another problem")
        if leg.attempt_id is not None:
            audit.claim(name, "attempt", leg.attempt_id)

    _check_design(name, events, audit)
    stream = check_stream((e.seq, e.kind.value, e.payload) for e in events.rows)
    if not stream.tracked:
        audit.untracked.append(name)
    outcome = meta if "status" in meta or "returncode" in meta else report
    reasons: list[str] = []
    if outcome.get("status", "done") != "done" or outcome.get("returncode") != 0:
        reasons.append("run_not_successful")
    if stream.restarted:
        reasons.append("restarted_without_finish")
    elif not stream.finished:
        reasons.append("no_finish_event")
    if len(legs) < config.episodes:
        reasons.append("fewer_episodes_than_budget")
    elif len(legs) > config.episodes:
        audit.differ("config.json", name, "episodes", config.episodes, len(legs))

    started = _number(meta, "started_epoch_s", f"{name} meta.json")
    ended = _number(meta, "finished_epoch_s", f"{name} meta.json")
    wall = _number(meta, "wall_s", f"{name} meta.json")
    if started is None:
        started = events.rows[0].ts_ms / 1000
    if ended is not None and wall is not None and abs(ended - started - wall) > 1:
        audit.differ("meta.json", name, "wall_s", wall, ended - started)
    if wall is None:
        wall = (events.rows[-1].ts_ms / 1000 if ended is None else ended) - started
    if wall < 0:
        raise RefusedError(f"{name} meta.json: negative wall time")

    spends, total, basis, requests = _spend(meta, events, legs, f"{name} meta.json")
    best = config.baseline
    curve: list[Point] = []
    for episode, (leg, spend) in enumerate(zip(legs, spends, strict=True), 1):
        elapsed = leg.event.ts_ms / 1000 - started
        if not -1 <= elapsed <= wall + 60:
            audit.differ("meta.json", name, f"episode {episode} outside wall time", wall, elapsed)
        if leg.promoted and leg.metric is not None and audit.better(leg.metric, best):
            best = leg.metric
        curve.append(
            Point(
                episode=episode,
                spend_usd=spend,
                wall_min=max(0.0, elapsed) / 60,
                metric=leg.metric,
                promoted=leg.promoted,
                best=best,
                stop_reason=leg.stop_reason,
                attempt_id=leg.attempt_id,
                parent_attempt_id=leg.parent_id,
            )
        )
    for event in events.of(EventKind.FRONTIER_UPDATE):
        value = _number(cast(Object, event.payload), "best_metric", role)
        if value is not None and audit.better(value, best):
            # A finished leg must exist for every frontier value. A running arm may lag.
            if not reasons:
                audit.differ("telemetry.sqlite", name, "frontier best", value, best)
            break
    if not reasons:
        _check_lineage(name, legs, ledger, audit)
    problem = ledger.problems.get(config.problem_id) if ledger else None
    if problem and problem.baseline_metric not in (None, config.baseline):
        audit.differ("ledger", name, "baseline", problem.baseline_metric, config.baseline)
    reads, cap = len(events.of(EventKind.BOARD_READ)), config.max_budget_usd
    return Arm(
        label=ARMS[name],
        complete=not reasons,
        incomplete_reasons=tuple(reasons),
        episodes=len(legs),
        best_metric=best,
        improvement=config.baseline - best if audit.minimize else best - config.baseline,
        promotions=sum(leg.promoted for leg in legs),
        spend_usd=total,
        spend_basis=basis,
        over_budget=None if total is None or cap is None else total > cap,
        router_requests=requests,
        wall_min=wall / 60,
        patches=_patches(legs, ledger),
        niches=_niches(legs, events),
        board_posts=len(events.of(EventKind.BOARD_POST)),
        # The fleet runner does not log reads as events, so zero events means unknown.
        board_reads=reads or None,
        stop_reasons=dict(sorted(Counter(leg.stop_reason for leg in legs).items())),
        provenance=_provenance(name, legs, events, ledger, audit),
        curve=tuple(curve),
        inputs=dict(sorted(source.digests.items())),
    )


# Supplied claims -----------------------------------------------------------


def _check_claims(source: str, name: str, claims: Object, arm: Arm, audit: _Audit) -> None:
    """Compare supplied totals with the recomputed arm, within the runner's rounding."""
    best, gain, spend = arm.best_metric, arm.improvement, arm.spend_usd
    speedup = audit.config.baseline / best if audit.minimize and best else None
    expected: tuple[tuple[tuple[str, ...], float | None, float], ...] = (
        (("episodes_completed", "episodes"), arm.episodes, 0),
        (("promotions",), arm.promotions, 0),
        (("baseline_s", "baseline_metric"), audit.config.baseline, 1e-9),
        (("best_verified_s", "best_verified_metric", "best_metric"), best, 1e-6),
        (("improvement_s", "improvement"), gain, 1e-4),
        (("speedup_x",), speedup, 1e-4),
        (("wall_min",), arm.wall_min, 0.01),
        (("router_equiv_usd", "spend_usd"), spend, 1e-4),
        (("delta_s_per_equiv_usd",), gain / spend if gain is not None and spend else None, 2e-4),
        (("router_requests",), arm.router_requests, 0),
        (("niche_count",), arm.niches.count, 0),
        (("board_posts",), arm.board_posts, 0),
        (("board_reads",), arm.board_reads, 0),
    )
    for keys, value, tolerance in expected:
        for key in keys:
            supplied = _number(claims, key, source)
            if supplied is None or (value is None and key == "board_reads"):
                continue
            if value is None or abs(supplied - value) > tolerance + 1e-12:
                audit.differ(source, name, key, supplied, value)
    counts = claims.get("verdict_counts")
    if counts is not None and counts != arm.stop_reasons:
        audit.differ(source, name, "verdict_counts", None, None)
    curve = claims.get("curve")
    if curve is None:
        return
    if not isinstance(curve, list):
        raise PackagerError(f"{source}: curve is not a list")
    points = cast(list[object], curve)
    if len(points) != len(arm.curve):
        audit.differ(source, name, "curve length", len(points), len(arm.curve))
        return
    for item, point in zip(points, arm.curve, strict=True):
        if not isinstance(item, dict):
            raise PackagerError(f"{source}: invalid curve point")
        entry = cast(Object, item)
        for key, value, tolerance in (
            ("episode", point.episode, 0),
            ("best_so_far", point.best, 1e-6),
            ("metric", point.metric, 1e-6),
            ("elapsed_min", point.wall_min, 0.01),
        ):
            supplied = _number(entry, key, source)
            if supplied is not None and (value is None or abs(supplied - value) > tolerance + 1e-9):
                audit.differ(source, name, f"episode {point.episode} {key}", supplied, value)
        if entry.get("promoted", point.promoted) is not point.promoted:
            audit.differ(source, name, f"episode {point.episode} promoted", None, None)


def _check_results(results: Object, arms: dict[str, Arm], audit: _Audit) -> None:
    source = "results.json"
    if results.get("problem_id", audit.config.problem_id) != audit.config.problem_id:
        audit.differ(source, None, "problem_id", None, None)
    for key in ("baseline_s", "baseline_metric"):
        value = _number(results, key, source)
        if value is not None and value != audit.config.baseline:
            audit.differ(source, None, key, value, audit.config.baseline)
    listed = results.get("arms", [])
    if not isinstance(listed, list):
        raise PackagerError(f"{source}: arms is not a list")
    seen: set[str] = set()
    for item in cast(list[object], listed):
        claims = cast(Object, item) if isinstance(item, dict) else {}
        label = claims.get("arm")
        name = ALIASES.get(label) if isinstance(label, str) else None
        if name is None or name in seen:
            raise PackagerError(f"{source}: unknown or repeated arm")
        seen.add(name)
        if arms[name].complete:
            _check_claims(source, name, claims, arms[name], audit)
        elif not arms[name].inputs:
            audit.differ(source, name, "arm without evidence", None, None)


# Verdict -------------------------------------------------------------------


@dataclass(frozen=True)
class Comparison:
    """Advantages are positive when the coordinated swarm is better."""

    outcome: str
    solo: float
    parallel: float
    swarm: float
    advantage_over_solo: float
    advantage_over_parallel: float


@dataclass(frozen=True)
class EqualSpend:
    spend_usd: float
    comparison: Comparison


@dataclass(frozen=True)
class Summary:
    schema: str
    verdict: str
    verdict_detail: str
    direction: str
    design: Config
    comparison: Comparison | None
    equal_spend: EqualSpend | None
    arms: dict[str, Arm]
    discrepancies: tuple[Discrepancy, ...]
    inputs: dict[str, str]
    limits: tuple[str, ...]

    @property
    def exit_code(self) -> int:
        forged = any(arm.provenance.invalid_signatures for arm in self.arms.values())
        if self.discrepancies or forged or self.verdict == "UNVERIFIED_PROVENANCE":
            return EXIT_REFUSED
        return EXIT_INCOMPLETE if self.verdict == "INCOMPLETE" else EXIT_OK


def _compare(solo: float, parallel: float, swarm: float, audit: _Audit) -> Comparison:
    sign = 1 if audit.minimize else -1
    over_solo, over_parallel = sign * (solo - swarm), sign * (parallel - swarm)
    rival = parallel if audit.better(parallel, solo) else solo
    edge, margin = min(over_solo, over_parallel), audit.config.noise_floor_ratio * abs(rival)
    outcome = "SWARM_WINS" if edge > margin else "NO_SWARM_EDGE" if edge < -margin else "TIE"
    return Comparison(outcome, solo, parallel, swarm, over_solo, over_parallel)


def _final(arms: dict[str, Arm], audit: _Audit) -> Comparison | None:
    a, b, c = (arms[name].best_metric for name in ARMS)
    if a is None or b is None or c is None or not all(arm.complete for arm in arms.values()):
        return None
    return _compare(a, b, c, audit)


def _equal_spend(arms: dict[str, Arm], audit: _Audit) -> EqualSpend | None:
    """Compare the arms at the spend of the cheapest one."""
    totals = [arm.spend_usd for arm in arms.values() if arm.spend_usd is not None]
    if len(totals) != len(arms) or len({arm.spend_basis for arm in arms.values()}) != 1:
        return None
    limit = min(totals)

    def best(arm: Arm) -> float:
        value = audit.config.baseline
        for point in arm.curve:
            if point.spend_usd is not None and point.spend_usd <= limit * (1 + 1e-9):
                value = point.best
        return value

    a, b, c = (best(arms[name]) for name in ARMS)
    return EqualSpend(limit, _compare(a, b, c, audit))


_DETAIL = {
    "DISCREPANCY": "Supplied figures or evidence disagree with the recomputed ones. No winner is declared.",
    "UNVERIFIED_PROVENANCE": "At least one arm lacks accepted Witness evidence signed by a pinned key. No winner is declared.",
    "SWARM_WINS": "The coordinated swarm beat both the solo arm and the uncoordinated parallel arm.",
    "NO_SWARM_EDGE": "The coordinated swarm did worse than the better of the other two arms.",
    "TIE": "The coordinated swarm matched the better of the other two arms within the noise floor.",
}


def _judge(arms: dict[str, Arm], final: Comparison | None, audit: _Audit) -> tuple[str, str]:
    if final is None:
        waiting = ", ".join(name for name, arm in arms.items() if not arm.complete)
        return "INCOMPLETE", f"Not finished: {waiting}. No winner is declared."
    if audit.discrepancies:
        verdict = "DISCREPANCY"
    elif not all(arm.provenance.verified for arm in arms.values()):
        verdict = "UNVERIFIED_PROVENANCE"
    else:
        verdict = final.outcome
    return verdict, _DETAIL[verdict]


_RUNNER_VERDICTS = {
    "SWARM_WINS",
    "SWARM_DID_NOT_WIN",
    "MIXED_BEATS_PARALLEL_ONLY",
    "INCOMPLETE",
    "UNVERIFIED_PROVENANCE",
    "NO_SWARM_EDGE",
    "TIE",
}


def _check_verdict(claimed: object, final: Comparison | None, audit: _Audit) -> None:
    if claimed is None:
        return
    label = claimed if isinstance(claimed, str) and claimed in _RUNNER_VERDICTS else "other"
    actual = "INCOMPLETE" if final is None else final.outcome
    if label in (actual, "UNVERIFIED_PROVENANCE"):
        return
    if final is not None:
        # Two older labels have no counterpart here. Each still has to fit the figures.
        solo, parallel = final.advantage_over_solo, final.advantage_over_parallel
        if label == "SWARM_DID_NOT_WIN" and min(solo, parallel) <= 0:
            return
        if label == "MIXED_BEATS_PARALLEL_ONLY" and parallel > 0 >= solo:
            return
    audit.differ("results.json", None, "verdict", label, actual)


# Assembly ------------------------------------------------------------------


@dataclass
class _Loaded:
    source: _Source
    meta: Object
    report: Object
    events: Events | None
    ledger: Ledger | None


def _load_arm(root: int, folder: str, name: str) -> _Loaded:
    with _subdirectory(root, folder, name) as fd:
        source = _Source(fd, name)
        names = _entries(fd, name)
        return _Loaded(
            source,
            source.object("meta.json") or {},
            source.object("report.json") or {},
            _read_events(source),
            _read_ledger(source, names),
        )


def _direction(config: Config, loaded: Iterable[_Loaded]) -> str:
    found = {config.direction} - {None}
    for item in loaded:
        problem = item.ledger.problems.get(config.problem_id) if item.ledger else None
        if problem is not None:
            found.add(problem.verifier.direction.value)
    if len(found) > 1:
        raise RefusedError("config.json: direction differs from the ledger")
    if not found:
        raise PackagerError("config.json: missing direction")
    return cast(str, found.pop())


def build_summary(
    experiment: Path, detect: Detector, witness_pubkeys: Sequence[str] = ()
) -> Summary:
    """Recompute every arm of ``experiment`` and judge the result."""
    if not all(_HEX64.fullmatch(key) for key in witness_pubkeys):
        raise PackagerError("witness key: expected 64 lowercase hex digits")
    try:
        with _directory(experiment, "experiment") as fd:
            root = _Source(fd, "experiment")
            raw = root.object("config.json")
            if raw is None:
                raise PackagerError("config.json: missing")
            config = _read_config(raw, detect)
            results = root.object("results.json")
            loaded: dict[str, _Loaded] = {}
            for folder in sorted(n for n in _entries(fd, "experiment") if n.startswith("arm_")):
                name = ALIASES.get(folder)
                if name is None or name in loaded:
                    raise PackagerError("experiment: unknown or repeated arm directory")
                loaded[name] = _load_arm(fd, folder, name)
    except OSError:
        raise PackagerError("experiment: cannot make a private copy") from None

    direction = _direction(config, loaded.values())
    minimize = direction == MetricDirection.MINIMIZE.value
    audit = _Audit(config, minimize, tuple(witness_pubkeys))
    ledgers = {n: loaded[n].ledger for n in ARMS if n in loaded}
    _check_problems({n: book for n, book in ledgers.items() if book is not None}, audit)
    arms: dict[str, Arm] = {}
    for name in ARMS:
        item = loaded.get(name)
        if item is None:
            arms[name] = _missing_arm(name, ("no_arm_directory",), {})
        elif item.events is None:
            arms[name] = _missing_arm(name, ("no_telemetry",), item.source.digests)
        else:
            arms[name] = _compute_arm(
                name, item.source, item.meta, item.report, item.events, item.ledger, audit
            )
            if arms[name].complete:
                _check_claims("report.json", name, item.report, arms[name], audit)
    final = _final(arms, audit)
    if results is not None:
        _check_results(results, arms, audit)
        _check_verdict(results.get("verdict"), final, audit)
    verdict, detail = _judge(arms, final, audit)
    equal = None if final is None else _equal_spend(arms, audit)
    if final and equal and verdict == final.outcome != equal.comparison.outcome:
        detail += f" At equal spend the outcome is {equal.comparison.outcome} instead."
    return Summary(
        schema=SCHEMA,
        verdict=verdict,
        verdict_detail=detail,
        direction=direction,
        design=config,
        comparison=final,
        equal_spend=equal,
        arms=arms,
        discrepancies=tuple(audit.discrepancies),
        inputs=dict(sorted(root.digests.items())),
        limits=(*LIMITS, *(f"{name}: {UNTRACKED}" for name in audit.untracked)),
    )


# Rendering -----------------------------------------------------------------


def _text(value: float | str | None, unit: str = "") -> str:
    if value is None:
        return "not recorded"
    if isinstance(value, str):
        return value
    return f"{value:.6g}{unit}"


def _rate(count: int | None, rate: float | None, known: int) -> str:
    if count is None or rate is None:
        return "not recorded"
    return f"{rate:.1%} ({count}/{known})"


def _table(head: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    lines = [head, ["---"] * len(head), *rows]
    return ["| " + " | ".join(line) + " |" for line in lines] + [""]


def _comparison_lines(title: str, item: Comparison, unit: str) -> list[str]:
    return [
        f"{title}: `{item.outcome}`",
        "",
        f"- Solo {_text(item.solo, unit)}, parallel {_text(item.parallel, unit)}, swarm {_text(item.swarm, unit)}",
        f"- Swarm advantage over solo: {item.advantage_over_solo:+.6g}{unit}",
        f"- Swarm advantage over parallel: {item.advantage_over_parallel:+.6g}{unit}",
        "",
    ]


def render_markdown(summary: Summary) -> str:
    unit, arms = summary.design.unit, summary.arms
    lines = [
        "# Phase 1 matched-budget benchmark",
        "",
        f"**Verdict: {summary.verdict}**",
        "",
        summary.verdict_detail,
        "",
        f"- Problem: `{summary.design.problem_id}`",
        f"- Direction: {summary.direction}, baseline {_text(summary.design.baseline, unit)}",
        f"- Planned episodes per arm: {summary.design.episodes}",
        f"- Noise floor ratio: {summary.design.noise_floor_ratio:g}",
        "",
        "![Best metric by spend, episode and time](curves.svg)",
        "",
        "## Comparison",
        "",
    ]
    if summary.comparison is None:
        lines += ["Withheld until all three arms finish.", ""]
    else:
        if summary.verdict != summary.comparison.outcome:
            lines += ["These figures did not pass every check. They are not a result.", ""]
        lines += _comparison_lines("Final metrics", summary.comparison, unit)
        if summary.equal_spend is not None:
            title = f"At equal spend (${summary.equal_spend.spend_usd:.2f})"
            lines += _comparison_lines(title, summary.equal_spend.comparison, unit)
    rows: list[tuple[str, Callable[[Arm], str]]] = [
        ("Complete", lambda a: "yes" if a.complete else "no: " + ", ".join(a.incomplete_reasons)),
        ("Best metric", lambda a: _text(a.best_metric, unit)),
        ("Improvement on baseline", lambda a: _text(a.improvement, unit)),
        ("Episodes", lambda a: str(a.episodes)),
        ("Promotions", lambda a: str(a.promotions)),
        ("Spend (USD)", lambda a: _text(a.spend_usd)),
        ("Spend basis", lambda a: a.spend_basis),
        (
            "Over configured budget",
            lambda a: "not recorded" if a.over_budget is None else "yes" if a.over_budget else "no",
        ),
        ("Wall time (min)", lambda a: _text(a.wall_min)),
        (
            "Duplicate patches",
            lambda a: _rate(a.patches.duplicates, a.patches.duplicate_rate, a.patches.known),
        ),
        (
            "Dead-end repeats",
            lambda a: _rate(
                a.patches.dead_end_repeats, a.patches.dead_end_repeat_rate, a.patches.known
            ),
        ),
        ("Niches", lambda a: str(a.niches.count)),
        ("Niche diversity (nats)", lambda a: _text(a.niches.shannon_diversity)),
        ("Board posts", lambda a: str(a.board_posts)),
        ("Board reads", lambda a: _text(a.board_reads)),
    ]
    head = ("Measure", *(arm.label for arm in arms.values()))
    lines += ["## Arms", ""]
    lines += _table(head, ((label, *map(show, arms.values())) for label, show in rows))
    audit_rows: list[tuple[str, Callable[[Provenance], str]]] = [
        ("Verified", lambda p: "yes" if p.verified else "no: " + ", ".join(p.reasons)),
        ("Receipts", lambda p: str(p.receipts)),
        ("Signed, pinned signer", lambda p: str(p.pinned_signatures)),
        ("Signed, unknown signer", lambda p: str(p.unpinned_signatures)),
        ("Invalid signature", lambda p: str(p.invalid_signatures)),
        ("Unsigned", lambda p: str(p.unsigned)),
        ("Accepted promotions", lambda p: str(p.promotions_accepted)),
        ("Unaccepted promotions", lambda p: str(p.promotions_unaccepted)),
    ]
    lines += ["## Witness provenance", ""]
    lines += _table(
        head, ((label, *(show(a.provenance) for a in arms.values())) for label, show in audit_rows)
    )
    lines += ["## Discrepancies", ""]
    if summary.discrepancies:
        lines += _table(
            ("Source", "Arm", "Field", "Supplied", "Recomputed"),
            (
                (d.source, d.arm or "all", d.field, _text(d.supplied), _text(d.recomputed))
                for d in summary.discrepancies
            ),
        )
    else:
        lines += ["None found.", ""]
    lines += ["## Limits", "", *(f"- {item}" for item in summary.limits)]
    return "\n".join(lines) + "\n"


_STYLE = {SOLO: ("#b45309", ""), PARALLEL: ("#2563eb", "7 4"), SWARM: ("#047857", "2 3")}
_PANEL_W, _PANEL_H, _TOP, _LEFT, _STRIDE = 300, 260, 90, 75, 390


def render_svg(summary: Summary) -> str:
    """Draw best metric against spend, episode and wall time as one static image."""
    baseline = summary.design.baseline
    panels: tuple[tuple[str, Callable[[Point], float | None]], ...] = (
        ("Router spend (USD)", lambda p: p.spend_usd),
        ("Episodes completed", lambda p: float(p.episode)),
        ("Wall-clock minutes", lambda p: p.wall_min),
    )
    values = [baseline, *(p.best for arm in summary.arms.values() for p in arm.curve)]
    low, high = min(values), max(values)
    pad = (high - low) * 0.06 or abs(high) * 0.05 or 1.0
    low, high = low - pad, high + pad
    out: list[str] = []

    def label(x: float, y: float, text: str, anchor: str = "start", size: int = 12) -> None:
        out.append(
            f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-size="{size}">'
            f"{html.escape(text)}</text>"
        )

    label(_LEFT, 26, f"{summary.design.problem_id}: {summary.verdict}", size=17)
    for index, (name, arm) in enumerate(summary.arms.items()):
        color, dash = _STYLE[name]
        x = _LEFT + index * _STRIDE
        out.append(
            f'<line x1="{x}" y1="50" x2="{x + 32}" y2="50" stroke="{color}" '
            f'stroke-width="2.5" stroke-dasharray="{dash or "none"}"/>'
        )
        label(x + 40, 54, arm.label + ("" if arm.complete else " (incomplete)"))
    better = "lower" if summary.direction == "minimize" else "higher"
    for index, (title, axis) in enumerate(panels):
        left, bottom = _LEFT + index * _STRIDE, _TOP + _PANEL_H
        xs = [x for a in summary.arms.values() for p in a.curve if (x := axis(p)) is not None]
        width = max(xs, default=0.0) or 1.0

        def across(value: float, left: int = left, width: float = width) -> float:
            return left + _PANEL_W * value / width

        def down(value: float) -> float:
            return _TOP + _PANEL_H * (high - value) / (high - low)

        out.append(
            f'<rect x="{left}" y="{_TOP}" width="{_PANEL_W}" height="{_PANEL_H}" '
            'fill="none" stroke="#9ca3af"/>'
        )
        for step in range(5):
            value = low + (high - low) * step / 4
            out.append(
                f'<line x1="{left}" y1="{down(value):.1f}" x2="{left + _PANEL_W}" '
                f'y2="{down(value):.1f}" stroke="#e5e7eb"/>'
            )
            label(left - 6, down(value) + 4, f"{value:.4g}", "end", 11)
            label(across(width * step / 4), bottom + 17, f"{width * step / 4:.4g}", "middle", 11)
        label(left + _PANEL_W / 2, bottom + 38, title, "middle")
        for name, arm in summary.arms.items():
            points = [(x, p.best) for p in arm.curve if (x := axis(p)) is not None]
            if not points:
                continue
            color, dash = _STYLE[name]
            path = f"M{across(0):.1f} {down(baseline):.1f}" + "".join(
                f"H{across(x):.1f}V{down(best):.1f}" for x, best in points
            )
            out.append(
                f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2.5" '
                f'stroke-dasharray="{dash or "none"}"/>'
            )
    unit = f" ({summary.design.unit})" if summary.design.unit else ""
    foot = _TOP + _PANEL_H + 64
    label(_LEFT, foot, f"Vertical axis: best promoted metric{unit}, {better} is better.")
    label(_LEFT, foot + 18, "Spend within an arm is estimated. Arms with no spend are not drawn.")
    size = f'width="1180" height="{foot + 34}" viewBox="0 0 1180 {foot + 34}"'
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" {size} role="img" '
        'font-family="sans-serif" fill="#111827">\n<title>Best metric by arm</title>\n'
        f'<rect width="1180" height="{foot + 34}" fill="#ffffff"/>\n'
        + "\n".join(out)
        + "\n</svg>\n"
    )


# Publication ---------------------------------------------------------------


def _json(value: object) -> str:
    return json.dumps(value, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + "\n"


def render_bundle(summary: Summary, detect: Detector) -> dict[str, bytes]:
    """Render every file, scan it and return the bytes with the manifest last."""
    try:
        texts = {
            "summary.json": _json(asdict(summary)),
            "SUMMARY.md": render_markdown(summary),
            "curves.svg": render_svg(summary),
        }
    except (ValueError, OverflowError, ZeroDivisionError):
        raise RefusedError("output: a value cannot be rendered") from None
    files = {name: text.encode("utf-8") for name, text in texts.items()}
    entries = {
        name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        for name, data in files.items()
    }
    texts[MANIFEST] = _json(
        {"schema": MANIFEST_SCHEMA, "verdict": summary.verdict, "files": entries}
    )
    for text in texts.values():
        _firewall(text, detect)
    files[MANIFEST] = texts[MANIFEST].encode("utf-8")
    return files


def _check_output(output: Path, experiment: Path) -> None:
    if ".." in output.parts or not output.name:
        raise PackagerError("output: invalid path")
    if output.absolute().is_relative_to(experiment.absolute()):
        raise PackagerError("output: inside the experiment directory")
    with _directory(output.absolute().parent, "output parent") as parent:
        try:
            os.stat(output.name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            return
        except (OSError, ValueError):
            raise PackagerError("output: invalid path") from None
    raise PackagerError("output: already exists")


def publish(files: dict[str, bytes], output: Path) -> None:
    """Place the files in a new directory in one step, or leave nothing behind."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    with _directory(output.absolute().parent, "output parent") as parent:
        staging = f".phase1-{secrets.token_hex(8)}"
        placed = False
        try:
            os.mkdir(staging, 0o755, dir_fd=parent)
            with _subdirectory(parent, staging, "output") as folder:
                for name, data in files.items():
                    with os.fdopen(os.open(name, flags, 0o644, dir_fd=folder), "wb") as handle:
                        handle.write(data)
                        handle.flush()
                        os.fsync(handle.fileno())
                os.fsync(folder)
            # Naming the parent by its open handle keeps a swapped path out of the rename.
            handle_path = Path(f"/proc/self/fd/{parent}")
            base = handle_path if handle_path.is_dir() else output.absolute().parent
            atomic_place_new(base / staging, base / output.name)
            placed = True
            os.fsync(parent)
        except FileExistsError:
            raise PackagerError("output: already exists") from None
        except OSError:
            raise PackagerError("output: cannot be written") from None
        finally:
            if not placed:
                _discard(parent, staging, files)


def _discard(parent: int, staging: str, names: Iterable[str]) -> None:
    with suppress(OSError, PackagerError):
        with _subdirectory(parent, staging, "output") as folder:
            for name in names:
                with suppress(FileNotFoundError):
                    os.unlink(name, dir_fd=folder)
        os.rmdir(staging, dir_fd=parent)


def package_experiment(
    experiment: Path, output: Path, *, detect: Detector, witness_pubkeys: Sequence[str] = ()
) -> Summary:
    """Write the bundle for ``experiment`` to the new directory ``output``."""
    _check_output(output, experiment)
    summary = build_summary(experiment, detect, witness_pubkeys)
    publish(render_bundle(summary, detect), output)
    return summary
