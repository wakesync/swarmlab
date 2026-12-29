"""One private SQLite file per run. No network, worker or git operations.

Ownership is a predicate on durable rows, not a second fallible lock table.
Use the returned generation as a fencing token. Create sessions by their
journal key; delete idempotently before acknowledging cleanup. Never replay
an ambiguous call. Fence old workers before reporting an absent remote ref.
STOP is sticky for the run once observed. PR 4 enforces budget.tokens.
"""

import math
import os
import re
import sqlite3
import stat
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import closing, contextmanager, suppress
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, cast

from swarmlab.cluster._ticket_bounded import (
    MAX_JSON_DEPTH,
    MAX_SQLITE_DB_BYTES,
    MAX_SQLITE_LENGTH,
    MAX_SQLITE_WAL_BYTES,
    check_json_depth,
    is_str,
    require_bounded_str,
    require_finite_float,
    require_int,
    sanitize_bounded_text,
    strict_json_loads,
)
from swarmlab.contracts.hashing import canonical_json
from swarmlab.contracts.work_ticket import (
    TicketLintError,
    WorkTicket,
    decode_ticket,
    lint_tickets,
    ticket_json,
)

MAX_DB_BYTES = MAX_SQLITE_DB_BYTES
MAX_WAL_BYTES = MAX_SQLITE_WAL_BYTES
MAX_CAP_VALUE = 1_000_000_000
MAX_TICKETS_PER_RUN = 10_000
MAX_JOURNAL_ROWS = 200_000
MAX_INTENT_ROWS = 200_000
MAX_FEEDBACK_BYTES = 64 * 1024
MAX_KEY_LEN = 512
MAX_OWNER_LEN = 256
MAX_BRANCH_LEN = 256
MAX_KIND_LEN = 128
MAX_LEASE_SECONDS = 7 * 24 * 3600.0
MAX_OPEN_PR_FILES = 10_000
MAX_FROZEN_PATHS = 4096
SQLITE_BUSY_TIMEOUT_MS = 30_000
MAX_INIT_LOCK_RETRIES = 10
MAX_SPEND_USD = MAX_CAP_VALUE / 100.0


class State(StrEnum):
    DRAFT = "draft"
    READY = "ready"
    LEASED = "leased"
    CHECKING = "checking"
    REVIEW = "review"
    MERGE_READY = "merge_ready"
    BATCHED = "batched"
    MERGED = "merged"
    HELD = "held"
    FAILED = "failed"


ACTIVE = (State.LEASED, State.CHECKING, State.REVIEW, State.MERGE_READY, State.BATCHED)
QUEUE = ACTIVE[2:]
END = (State.HELD, State.FAILED)
EDGES = {
    State.DRAFT: (State.READY, *END),
    State.READY: (State.LEASED, *END),
    State.LEASED: (State.CHECKING, State.READY, *END),
    State.CHECKING: (State.REVIEW, State.READY, *END),
    State.REVIEW: (State.MERGE_READY, State.READY, *END),
    State.MERGE_READY: (State.BATCHED, State.CHECKING, *END),
    State.BATCHED: (State.MERGED, State.MERGE_READY, State.CHECKING, State.READY, *END),
    State.MERGED: (),
    State.HELD: (State.READY,),
    State.FAILED: (),
}


def transition(source: State, target: State) -> State:
    if target not in EDGES[source]:
        raise ValueError(f"illegal transition {source} -> {target}")
    return target


def overlap(a: str, b: str) -> bool:
    left, right = a.rstrip("/").casefold() + "/", b.rstrip("/").casefold() + "/"
    return left.startswith(right) or right.startswith(left)


@dataclass(frozen=True)
class Entry:
    ticket: WorkTicket
    state: State
    generation: int
    failures: int
    infra: int
    feedback: str
    expires: float
    locked: bool
    patch: str

    @property
    def strong(self) -> bool:
        return self.ticket.risk == "sensitive" or self.failures >= 2

    @property
    def branch(self) -> str:
        return f"ticket/{self.ticket.id}/{self.generation}"

    def retry(self, infrastructure: bool) -> State:
        if infrastructure:
            return State.READY if self.infra < 2 else State.HELD
        if self.strong or self.failures + 1 >= self.ticket.budget.attempts:
            return State.HELD
        return State.READY


def candidates(entries: Sequence[Entry], cap: int) -> list[Entry]:
    require_int(cap, "cap", min_value=0, max_value=MAX_CAP_VALUE)
    if len(entries) > MAX_TICKETS_PER_RUN:
        raise ValueError(f"ticket count exceeds {MAX_TICKETS_PER_RUN}")
    if sum(e.state in QUEUE for e in entries) >= cap:
        return []
    merged = {e.ticket.id for e in entries if e.state == State.MERGED}
    locks = [(e.ticket.id, p) for e in entries if e.locked for p in e.ticket.owned_files]
    eligible = [
        e
        for e in entries
        if e.state == State.READY
        and merged.issuperset(e.ticket.depends_on)
        and not any(
            owner != e.ticket.id and overlap(p, q)
            for owner, p in locks
            for q in e.ticket.owned_files
        )
    ]

    def downstream(root: Entry) -> int:
        seen = {root.ticket.id}
        while True:
            more = {
                e.ticket.id
                for e in entries
                if e.state not in (*END, State.MERGED) and seen.intersection(e.ticket.depends_on)
            }
            if more <= seen:
                return len(seen) - 1
            seen.update(more)

    # Stable sort preserves admission time and id order.
    return sorted(eligible, key=downstream, reverse=True)


def lint_admission(
    entries: Sequence[Entry],
    tickets: Sequence[WorkTicket],
    open_pr_files: Sequence[str] = (),
    frozen: Sequence[str] = (),
) -> tuple[TicketLintError, ...]:
    """Lint new tickets together with the run's own, so dependencies and IDs resolve.

    Open PR files and extra frozen paths apply to work that has not started. This run's own
    batch PRs are open PRs too, but file locks already cover them, so their files do not count.
    """
    ours = [p for e in entries if e.state == State.BATCHED for p in e.ticket.owned_files]
    others = [f for f in open_pr_files if not any(overlap(f, p) for p in ours)]
    waiting = [e.ticket for e in entries if e.state in (State.DRAFT, State.READY)]
    everything = lint_tickets([*(e.ticket for e in entries), *tickets])
    unstarted = lint_tickets([*waiting, *tickets], open_pr_files=others, extra_frozen_paths=frozen)
    scoped = [e for e in unstarted.errors if e.code in ("open_pr_overlap", "frozen_path")]
    return tuple(sorted({*everything.errors, *scoped}))


@dataclass(frozen=True)
class Recovery:
    sessions: tuple[str, ...]
    pushes: tuple[tuple[str, str, str], ...]  # operation key, branch, expected SHA
    stopped: bool


@dataclass(frozen=True)
class Record:
    """One append-only journal row. Every transition writes one with ``kind='state'``."""

    seq: int
    at: float
    kind: str
    ticket_id: str
    generation: int
    body: dict[str, Any]


@dataclass(frozen=True)
class Charge:
    """One model intent. ``cents`` is list-price equivalent; ``phase`` is the ticket state."""

    key: str
    ticket_id: str
    generation: int
    phase: str
    cents: int
    strong: bool


@dataclass(frozen=True)
class Push:
    """One push intent. ``status`` is ``open``, ``absent`` or the remote SHA observed."""

    key: str
    ticket_id: str
    branch: str
    sha: str
    status: str


_SHA = re.compile("[0-9a-f]{40}(?:[0-9a-f]{24})?")
_SCHEMA = """
CREATE TABLE IF NOT EXISTS run(stopped INTEGER, backlog INTEGER, strong INTEGER,
    cents INTEGER, calls INTEGER);
CREATE TABLE IF NOT EXISTS tickets(id TEXT PRIMARY KEY, body TEXT, admitted REAL,
    state TEXT DEFAULT 'draft', generation INTEGER DEFAULT 0, failures INTEGER DEFAULT 0,
    infra INTEGER DEFAULT 0, feedback TEXT DEFAULT '', expires REAL DEFAULT 0,
    locked INTEGER DEFAULT 0, patch TEXT DEFAULT '',
    reserve INTEGER DEFAULT 0, premium INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS intents(key TEXT PRIMARY KEY, id TEXT, generation INTEGER,
    kind TEXT, branch TEXT, sha TEXT, cents INTEGER, strong INTEGER, status TEXT,
    remote_id TEXT DEFAULT '', settled INTEGER NOT NULL DEFAULT 1);
CREATE TABLE IF NOT EXISTS journal(seq INTEGER PRIMARY KEY AUTOINCREMENT, at REAL,
    kind TEXT, id TEXT, generation INTEGER, body TEXT);
CREATE TABLE IF NOT EXISTS review_owners(id TEXT PRIMARY KEY, owner TEXT);
"""


def model_cents(usd: float) -> int:
    """Round confirmed nonnegative spend up, including sub-cent calls."""
    amount = require_finite_float(usd, "usd", min_value=0.0, max_value=MAX_SPEND_USD)
    return 0 if amount == 0 else max(1, math.ceil(amount * 100 - 1e-12))


def _check_db_files(path: Path) -> None:
    raw = os.fspath(path)
    if "\x00" in raw:
        raise ValueError("database path must not contain NUL bytes")
    checks = (
        (path, MAX_DB_BYTES, "database"),
        (Path(f"{raw}-wal"), MAX_WAL_BYTES, "WAL"),
        (Path(f"{raw}-journal"), MAX_WAL_BYTES, "journal"),
        (Path(f"{raw}-shm"), MAX_WAL_BYTES, "shm"),
    )
    for target, limit, label in checks:
        with suppress(FileNotFoundError):
            info = os.lstat(os.fspath(target))
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f"refusing non-regular {label} file or symlink")
            if info.st_size > limit:
                raise ValueError(f"{label} file exceeds {limit} bytes")


class TicketStore:
    def __init__(
        self,
        path: Path,
        *,
        clock: Callable[[], float] = time.time,
        stop_file: Path | None = None,
        backlog: int = 8,
        strong_calls: int = 100,
        run_cents: int = 4000,
        run_calls: int = 1000,
        review_calls: int = 10,
    ) -> None:
        caps = (backlog, strong_calls, run_cents, run_calls, review_calls)
        if any(type(v) is not int or not 0 <= v <= MAX_CAP_VALUE for v in caps):
            raise ValueError("caps must be nonnegative integers within bounds")
        self.path = path
        self.clock = clock
        self.stop_file = stop_file or path.with_name("STOP")
        if "\x00" in os.fspath(self.stop_file):
            raise ValueError("stop file path must not contain NUL bytes")
        _check_db_files(self.path)
        for attempt in range(MAX_INIT_LOCK_RETRIES):
            try:
                with closing(self._connect()) as db:
                    db.execute("PRAGMA journal_mode=WAL")
                    db.executescript(_SCHEMA)
                with self._transaction() as db:
                    if not any(r[1] == "reviews" for r in db.execute("PRAGMA table_info(run)")):
                        db.execute("ALTER TABLE run ADD COLUMN reviews INTEGER DEFAULT 10")
                        # Legacy calls recorded the staged SHA only after writer exit.
                        db.execute(
                            "UPDATE intents SET status=CASE WHEN sha='' THEN 'leased' "
                            "ELSE 'review' END WHERE kind='model' AND status='open'"
                        )
                    if not any(
                        r[1] == "remote_id" for r in db.execute("PRAGMA table_info(intents)")
                    ):
                        db.execute("ALTER TABLE intents ADD COLUMN remote_id TEXT DEFAULT ''")
                    # Legacy rows may already be settled. Never refund them on replay.
                    if not any(r[1] == "settled" for r in db.execute("PRAGMA table_info(intents)")):
                        db.execute(
                            "ALTER TABLE intents ADD COLUMN settled INTEGER NOT NULL DEFAULT 1"
                        )
                    db.execute(
                        "INSERT INTO run SELECT 0,?,?,?,?,? WHERE NOT EXISTS (SELECT 1 FROM run)",
                        caps,
                    )
                break
            except sqlite3.OperationalError as exc:
                if attempt == MAX_INIT_LOCK_RETRIES - 1 or "database is locked" not in str(exc):
                    raise
                time.sleep(0.01 * (attempt + 1))

    def _now(self) -> float:
        return require_finite_float(self.clock(), "clock")

    def _stop_file_present(self) -> bool:
        try:
            os.lstat(os.fspath(self.stop_file))
            return True
        except FileNotFoundError:
            return False
        except OSError:
            return True

    def _connect(self) -> sqlite3.Connection:
        _check_db_files(self.path)
        db = sqlite3.connect(self.path, timeout=SQLITE_BUSY_TIMEOUT_MS / 1000.0)
        try:
            if hasattr(sqlite3, "SQLITE_LIMIT_LENGTH") and hasattr(db, "setlimit"):
                db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_SQLITE_LENGTH)
            db.execute(f"PRAGMA busy_timeout={SQLITE_BUSY_TIMEOUT_MS}")
        except BaseException:
            db.close()
            raise
        return db

    @contextmanager
    def _transaction(self) -> Generator[sqlite3.Connection]:
        with closing(self._connect()) as db, db:
            db.row_factory = sqlite3.Row
            db.create_function("run_now", 0, self._now)
            db.execute("BEGIN IMMEDIATE")
            yield db

    @staticmethod
    def _entries(db: sqlite3.Connection) -> list[Entry]:
        rows = db.execute(
            "SELECT * FROM tickets ORDER BY admitted,id LIMIT ?", (MAX_TICKETS_PER_RUN + 1,)
        ).fetchall()
        if len(rows) > MAX_TICKETS_PER_RUN:
            raise ValueError(f"ticket store exceeds {MAX_TICKETS_PER_RUN} tickets")
        return [
            Entry(
                decode_ticket(
                    strict_json_loads(
                        r["body"], max_bytes=MAX_SQLITE_LENGTH, max_depth=MAX_JSON_DEPTH
                    )
                ),
                State(r["state"]),
                r["generation"],
                r["failures"],
                r["infra"],
                r["feedback"],
                r["expires"],
                bool(r["locked"]),
                r["patch"],
            )
            for r in rows
        ]

    def entries(self) -> list[Entry]:
        with self._transaction() as db:
            return self._entries(db)

    def seed(
        self,
        tickets: Sequence[WorkTicket],
        open_pr_files: Sequence[str] = (),
        frozen: Sequence[str] = (),
    ) -> None:
        with self._transaction() as db:
            self._seed(db, self._entries(db), tickets, open_pr_files, frozen)

    def admit(
        self,
        tickets: Sequence[WorkTicket],
        refusals: Mapping[str, str],
        open_pr_files: Sequence[str] = (),
        frozen: Sequence[str] = (),
    ) -> None:
        """Add checked tickets as ready, or held for the reason in ``refusals``, or add none.

        Takes over identical drafts left by an interrupted ``seed``.
        """
        sanitized_refusals = {
            ticket_id: sanitize_bounded_text(
                refusal, "refusal", max_bytes=MAX_FEEDBACK_BYTES, allow_empty=True
            )
            for ticket_id, refusal in refusals.items()
        }
        ids = {t.id for t in tickets}
        with self._changing() as db:
            entries = self._entries(db)
            drafts = [e for e in entries if e.state == State.DRAFT and e.ticket in tickets]
            for e in drafts:
                db.execute("DELETE FROM tickets WHERE id=?", (e.ticket.id,))
            kept = [e for e in entries if e not in drafts]
            self._seed(db, kept, tickets, open_pr_files, frozen)
            for e in self._entries(db):
                if e.ticket.id in ids:
                    refusal = sanitized_refusals.get(e.ticket.id, "")
                    self._move(db, e, State.HELD if refusal else State.READY)
                    db.execute("UPDATE tickets SET feedback=? WHERE id=?", (refusal, e.ticket.id))

    def _seed(
        self,
        db: sqlite3.Connection,
        entries: Sequence[Entry],
        tickets: Sequence[WorkTicket],
        open_pr_files: Sequence[str],
        frozen: Sequence[str],
    ) -> None:
        if len(entries) + len(tickets) > MAX_TICKETS_PER_RUN:
            raise ValueError(f"ticket store exceeds {MAX_TICKETS_PER_RUN} tickets")
        if len(open_pr_files) > MAX_OPEN_PR_FILES:
            raise ValueError(f"open_pr_files exceeds {MAX_OPEN_PR_FILES} entries")
        if len(frozen) > MAX_FROZEN_PATHS:
            raise ValueError(f"frozen paths exceeds {MAX_FROZEN_PATHS} entries")
        errors = lint_admission(entries, tickets, open_pr_files, frozen)
        if errors:
            raise ValueError(errors)
        now = self._now()
        db.executemany(
            "INSERT INTO tickets(id,body,admitted) VALUES(?,?,?)",
            [(t.id, ticket_json(t), now) for t in tickets],
        )

    def _current(self, db: sqlite3.Connection, e: Entry) -> None:
        if e not in self._entries(db) or (e.state == State.LEASED and e.expires <= self._now()):
            raise ValueError("stale entry")

    @staticmethod
    def _log(
        db: sqlite3.Connection, ticket: str, generation: int, kind: str, body: Mapping[str, object]
    ) -> None:
        if not isinstance(cast(object, body), Mapping):
            raise ValueError("journal body must be a mapping")
        check_json_depth(body, MAX_JSON_DEPTH)
        try:
            payload = canonical_json(dict(body))
        except RecursionError as exc:
            raise ValueError(f"JSON nesting depth exceeds {MAX_JSON_DEPTH}") from exc
        if len(payload.encode("utf-8")) > MAX_SQLITE_LENGTH:
            raise ValueError(f"journal payload exceeds {MAX_SQLITE_LENGTH} bytes")
        # Verify write/read symmetry with records() before persisting to SQLite.
        strict_json_loads(payload, max_bytes=MAX_SQLITE_LENGTH, max_depth=MAX_JSON_DEPTH)
        db.execute(
            "INSERT INTO journal(at,kind,id,generation,body) VALUES(run_now(),?,?,?,?)",
            (kind, ticket, generation, payload),
        )

    @staticmethod
    def _move(db: sqlite3.Connection, e: Entry, target: State, retain: bool = False) -> None:
        transition(e.state, target)
        db.execute(
            "UPDATE tickets SET state=?,locked=?,expires=0,reserve=0,premium=0 WHERE id=?",
            (target, target in ACTIVE or retain, e.ticket.id),
        )
        TicketStore._log(
            db,
            e.ticket.id,
            e.generation + (target == State.LEASED),
            "state",
            {"from": e.state.value, "to": target.value},
        )
        # Any move ends the review, so its owner can no longer record a result.
        db.execute("DELETE FROM review_owners WHERE id=?", (e.ticket.id,))
        if target != State.LEASED:
            db.execute(
                "UPDATE intents SET status='cleanup' WHERE id=? AND kind='vm' AND status='open'",
                (e.ticket.id,),
            )

    @staticmethod
    def _pending(db: sqlite3.Connection, e: Entry) -> bool:
        return bool(
            db.execute(
                "SELECT 1 FROM intents WHERE id=? AND kind='push' AND status='open'",
                (e.ticket.id,),
            ).fetchone()
        )

    @staticmethod
    def _owned(db: sqlite3.Connection, e: Entry, owner: str) -> None:
        row = db.execute("SELECT owner FROM review_owners WHERE id=?", (e.ticket.id,)).fetchone()
        if row is None or row["owner"] != owner:
            raise ValueError("review ownership lost")

    @staticmethod
    def _distinct(entries: Sequence[Entry]) -> None:
        ids = [e.ticket.id for e in entries]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("batch needs at least one ticket and no duplicates")

    @contextmanager
    def _changing(self, *entries: Entry) -> Generator[sqlite3.Connection]:
        with self._transaction() as db:
            if not self._sweep(db):
                for e in entries:
                    self._current(db, e)
                yield db
                return
        # Commit sticky STOP and cancellations before rejecting the caller.
        raise ValueError("run stopped")

    def requeue(self, e: Entry) -> None:
        """Planner resets failure counters, never generation or cumulative charges."""
        with self._changing(e) as db:
            if e.state not in (State.HELD, State.DRAFT):
                raise ValueError("only held or draft tickets can be requeued")
            self._move(db, e, State.READY)
            db.execute(
                "UPDATE tickets SET failures=0,infra=0,feedback='' WHERE id=?", (e.ticket.id,)
            )

    def rebase(self, e: Entry, base_sha: str) -> Entry:
        """Point a ticket that nobody is working on at a new base. Check that base first."""
        if not _SHA.fullmatch(base_sha):
            raise ValueError("invalid base SHA")
        with self._changing(e) as db:
            if e.state not in (State.DRAFT, State.READY, State.HELD):
                raise ValueError("only waiting tickets can be rebased")
            body = ticket_json(replace(e.ticket, base_sha=base_sha))
            db.execute("UPDATE tickets SET body=? WHERE id=?", (body, e.ticket.id))
            self._log(
                db,
                e.ticket.id,
                e.generation,
                "rebased",
                {"from": e.ticket.base_sha, "to": base_sha},
            )
            return next(x for x in self._entries(db) if x.ticket.id == e.ticket.id)

    def advance(
        self, e: Entry, target: State, *, patch: str = "", owner: str | None = None
    ) -> None:
        """Move forward. ``owner`` requires that the caller still owns the ticket's review."""
        with self._changing(e) as db:
            if owner is not None:
                self._owned(db, e, owner)
            if target == State.LEASED or (target == State.READY and e.state != State.DRAFT):
                raise ValueError("use claim or retry")
            if self._pending(db, e):
                raise ValueError("reconcile push first")
            if target == State.CHECKING:
                if not _SHA.fullmatch(patch):
                    raise ValueError("durable patch SHA required")
                db.execute("UPDATE tickets SET patch=? WHERE id=?", (patch, e.ticket.id))
            self._move(db, e, target)

    def hold(self, e: Entry, feedback: str) -> None:
        """Stop automatic work and record why, so the planner can split or requeue."""
        clean_feedback = sanitize_bounded_text(feedback, "feedback", max_bytes=MAX_FEEDBACK_BYTES)
        with self._changing(e) as db:
            if self._pending(db, e):
                raise ValueError("reconcile push first")
            self._move(db, e, State.HELD)
            db.execute("UPDATE tickets SET feedback=? WHERE id=?", (clean_feedback, e.ticket.id))

    def batch(self, entries: Sequence[Entry], body: Mapping[str, object]) -> None:
        """Put every entry in one batch, or none. Batched entries may move to a new batch."""
        self._distinct(entries)
        with self._changing(*entries) as db:
            for e in entries:
                if e.state not in (State.MERGE_READY, State.BATCHED) or self._pending(db, e):
                    raise ValueError("batch requires merge-ready tickets with no pending push")
                if e.state == State.MERGE_READY:
                    self._move(db, e, State.BATCHED)
                self._log(db, e.ticket.id, e.generation, "batch", body)

    def return_batch_to_checking(self, entries: Sequence[Entry], base_sha: str) -> None:
        """Send every approved entry back for a check and review on ``base_sha``, or none."""
        self._distinct(entries)
        if not _SHA.fullmatch(base_sha):
            raise ValueError("invalid base SHA")
        with self._changing(*entries) as db:
            for e in entries:
                if e.state not in (State.MERGE_READY, State.BATCHED) or self._pending(db, e):
                    raise ValueError("only approved tickets with no pending push can go back")
                body = ticket_json(replace(e.ticket, base_sha=base_sha))
                db.execute("UPDATE tickets SET body=? WHERE id=?", (body, e.ticket.id))
                self._move(db, e, State.CHECKING)

    def record_merged(self, entries: Sequence[Entry]) -> None:
        """Record that a human merged every batched entry, or change none."""
        self._distinct(entries)
        with self._changing(*entries) as db:
            for e in entries:
                if self._pending(db, e):
                    raise ValueError("reconcile push first")
                self._move(db, e, State.MERGED)

    def claim_review(self, e: Entry, owner: str) -> bool:
        """Give ``owner`` the only right to review this ticket until it is released or moves.

        False means the run is stopped or another review is running. Ownership never times
        out, because a slow reviewer may still return a rejection. After a crash,
        ``recover(restart=True)`` clears it.
        """
        require_bounded_str(owner, "owner", max_bytes=MAX_OWNER_LEN, allow_newlines=False)
        with self._transaction() as db:
            if self._sweep(db):
                return False
            self._current(db, e)
            if e.state != State.REVIEW:
                raise ValueError("only a ticket in review can be reviewed")
            return bool(
                db.execute(
                    "INSERT INTO review_owners(id,owner) VALUES(?,?) ON CONFLICT DO NOTHING",
                    (e.ticket.id, owner),
                ).rowcount
            )

    def release_review(self, e: Entry, owner: str) -> None:
        """Give up ownership. Does nothing if ``owner`` no longer holds it."""
        with self._transaction() as db:
            db.execute("DELETE FROM review_owners WHERE id=? AND owner=?", (e.ticket.id, owner))

    def append(
        self, e: Entry, kind: str, body: Mapping[str, object], *, owner: str | None = None
    ) -> None:
        """Journal a fact about a current entry. Works after STOP, so paid results survive.

        ``owner`` makes the write conditional on still owning the ticket's review.
        """
        require_bounded_str(kind, "kind", max_bytes=MAX_KIND_LEN, allow_newlines=False)
        if kind in ("state", "batch"):
            raise ValueError("invalid record kind")
        with self._transaction() as db:
            self._current(db, e)
            if owner is not None:
                self._owned(db, e, owner)
            self._log(db, e.ticket.id, e.generation, kind, body)

    def records(self, *kinds: str, ticket_id: str | None = None) -> tuple[Record, ...]:
        """Journal rows in commit order, optionally limited to some kinds or one ticket."""
        with self._transaction() as db:
            rows = db.execute(
                "SELECT * FROM journal WHERE ? IS NULL OR id=? ORDER BY seq LIMIT ?",
                (ticket_id, ticket_id, MAX_JOURNAL_ROWS + 1),
            ).fetchall()
        if len(rows) > MAX_JOURNAL_ROWS:
            raise ValueError(f"journal exceeds {MAX_JOURNAL_ROWS} rows")
        return tuple(
            Record(
                r["seq"],
                r["at"],
                r["kind"],
                r["id"],
                r["generation"],
                cast(
                    dict[str, Any],
                    strict_json_loads(
                        r["body"], max_bytes=MAX_SQLITE_LENGTH, max_depth=MAX_JSON_DEPTH
                    ),
                ),
            )
            for r in rows
            if not kinds or r["kind"] in kinds
        )

    def charges(self) -> tuple[Charge, ...]:
        with self._transaction() as db:
            rows = db.execute(
                "SELECT * FROM intents WHERE kind='model' ORDER BY rowid LIMIT ?",
                (MAX_INTENT_ROWS + 1,),
            ).fetchall()
        if len(rows) > MAX_INTENT_ROWS:
            raise ValueError(f"model intents exceed {MAX_INTENT_ROWS} rows")
        return tuple(
            Charge(r["key"], r["id"], r["generation"], r["status"], r["cents"], bool(r["strong"]))
            for r in rows
        )

    def pushes(self) -> tuple[Push, ...]:
        with self._transaction() as db:
            rows = db.execute(
                "SELECT * FROM intents WHERE kind='push' ORDER BY rowid LIMIT ?",
                (MAX_INTENT_ROWS + 1,),
            ).fetchall()
        if len(rows) > MAX_INTENT_ROWS:
            raise ValueError(f"push intents exceed {MAX_INTENT_ROWS} rows")
        return tuple(Push(r["key"], r["id"], r["branch"], r["sha"], r["status"]) for r in rows)

    def push_intents(self, entries: Sequence[Entry], branch: str, sha: str) -> tuple[str, ...]:
        """Record one push of commit ``sha`` for every ticket on ``branch``, or for none.

        Only a non-empty result authorizes the push. An empty one means the run is stopped.
        """
        if not entries or not is_str(sha) or not _SHA.fullmatch(sha):
            raise ValueError("invalid push intent")
        require_bounded_str(branch, "branch", max_bytes=MAX_BRANCH_LEN, allow_newlines=False)
        with self._transaction() as db:
            if self._sweep(db):
                return ()
            keys: list[str] = []
            for e in entries:
                self._current(db, e)
                if e.state not in QUEUE or self._pending(db, e):
                    raise ValueError("push requires checked tickets with no pending push")
                count = db.execute(
                    "SELECT count(*) FROM intents WHERE kind='push' AND id=?", (e.ticket.id,)
                ).fetchone()[0]
                keys.append(f"push/{branch}/{e.ticket.id}/{count}")
                db.execute(
                    "INSERT INTO intents(key,id,generation,kind,branch,sha,cents,strong,status,"
                    "remote_id) VALUES(?,?,?,'push',?,?,0,0,'open','')",
                    (keys[-1], e.ticket.id, e.generation, branch, sha),
                )
            return tuple(keys)

    def limit_run(self, cents: int) -> None:
        """A restart may lower but never replenish the run allowance."""
        require_int(cents, "cents", min_value=1, max_value=MAX_CAP_VALUE)
        with self._transaction() as db:
            db.execute("UPDATE run SET cents=min(cents,?)", (cents,))

    def is_stopped(self) -> bool:
        """Read-only STOP check without sweeping active leases."""
        if self._stop_file_present():
            return True
        with self._transaction() as db:
            return bool(db.execute("SELECT stopped FROM run").fetchone()[0])

    def retry(
        self,
        e: Entry,
        feedback: str,
        *,
        infrastructure: bool = False,
        record: tuple[str, Mapping[str, object]] | None = None,
    ) -> None:
        clean_feedback = sanitize_bounded_text(feedback, "feedback", max_bytes=MAX_FEEDBACK_BYTES)
        if e.state not in (*ACTIVE[:3], State.BATCHED):
            raise ValueError("not retryable")
        if record is not None:
            kind, _ = record
            require_bounded_str(kind, "kind", max_bytes=MAX_KIND_LEN, allow_newlines=False)
            if kind in ("state", "batch"):
                raise ValueError("invalid record kind")
        with self._changing(e) as db:
            if self._pending(db, e):
                raise ValueError("reconcile push first")
            if record is not None:
                self._log(db, e.ticket.id, e.generation, record[0], record[1])
            self._retry(db, e, clean_feedback, infrastructure)

    def extend_lease(self, e: Entry, min_expires: float) -> Entry:
        """Extend an active LEASED entry's lease expiry under strict fencing."""
        target_expires = require_finite_float(min_expires, "min_expires")
        with self._changing(e) as db:
            if e.state != State.LEASED:
                raise ValueError("only leased entries can extend lease")
            new_expires = max(e.expires, target_expires)
            if new_expires <= self._now():
                raise ValueError("lease expiry must be in the future")
            db.execute("UPDATE tickets SET expires=? WHERE id=?", (new_expires, e.ticket.id))
            return next(x for x in self._entries(db) if x.ticket.id == e.ticket.id)

    def release_unbilled_model(self, e: Entry, key: str) -> None:
        """Refund cents only, retaining the call and phase for quota accounting."""
        try:
            self.reconcile_model_cost(e, key, 0)
        except ValueError as exc:
            if str(exc) != "stale entry":
                raise
            # Expiry wins the race: only a current caller may release funds.

    def reconcile_model_cost(self, e: Entry, key: str, actual_cents: int) -> bool:
        """Replace a current model reservation once, then accept only increases.

        Returns True when both run-level and ticket-level cent caps still hold.
        Even equal settlement seals the reservation against a later refund.
        Enforces strict generation, state, and lease fencing via ``_current``.
        """
        if type(actual_cents) is not int or not 0 <= actual_cents <= MAX_CAP_VALUE:
            raise ValueError("invalid actual cents")
        with self._transaction() as db:
            self._current(db, e)
            if e.state not in (State.LEASED, State.REVIEW):
                raise ValueError("stale entry")
            row = db.execute(
                "SELECT cents,settled,status FROM intents WHERE key=? AND id=? AND generation=? AND kind='model'",
                (key, e.ticket.id, e.generation),
            ).fetchone()
            if row is None:
                raise ValueError("unknown model intent")
            if row["status"] != e.state:
                raise ValueError("stale entry")
            if not row["settled"] or actual_cents > row["cents"]:
                db.execute("UPDATE intents SET cents=?,settled=1 WHERE key=?", (actual_cents, key))
            run = db.execute("SELECT * FROM run").fetchone()
            spent, local = db.execute(
                "SELECT total(cents), total(cents) FILTER (WHERE id=?) "
                "FROM intents WHERE kind='model'",
                (e.ticket.id,),
            ).fetchone()
            return bool(spent <= run["cents"] and local <= round(e.ticket.budget.usd * 100, 8))

    def record_late_model_cost(self, e: Entry, key: str, actual_cents: int) -> bool:
        """Persist upward actual integer-cent spend for an already-recorded model intent.

        Unlike :meth:`reconcile_model_cost`, this updates the ``cents`` ledger on an
        already-recorded ``(e.ticket.id, e.generation, key)`` model intent even after the
        lease has expired or the ticket has moved on. It NEVER transitions ticket state,
        leases, locks, or counters; strict fencing on ``retry()`` and ``advance()``
        stays completely intact. Never lowers an existing charge or inserts new rows.
        Returns True when both run-level and ticket-level cent caps still hold.
        """
        if type(actual_cents) is not int or not 0 <= actual_cents <= MAX_CAP_VALUE:
            raise ValueError("invalid actual cents")
        if not is_str(key) or not key or len(key) > MAX_KEY_LEN or "\x00" in key:
            raise ValueError("unknown model intent")
        with self._transaction() as db:
            row = db.execute(
                "SELECT cents,settled,status FROM intents WHERE key=? AND id=? AND generation=? AND kind='model'",
                (key, e.ticket.id, e.generation),
            ).fetchone()
            if row is None:
                raise ValueError("unknown model intent")
            # A late response cannot free capacity, even if it races a live settlement.
            db.execute(
                "UPDATE intents SET cents=max(cents,?),settled=1 WHERE key=?", (actual_cents, key)
            )
            run = db.execute("SELECT * FROM run").fetchone()
            spent, local = db.execute(
                "SELECT total(cents), total(cents) FILTER (WHERE id=?) "
                "FROM intents WHERE kind='model'",
                (e.ticket.id,),
            ).fetchone()
            return bool(spent <= run["cents"] and local <= round(e.ticket.budget.usd * 100, 8))

    def _retry(self, db: sqlite3.Connection, e: Entry, feedback: str, infra: bool) -> None:
        target = e.retry(infra)
        self._move(db, e, target, retain=target == State.READY)
        db.execute(
            "UPDATE tickets SET failures=failures+?,infra=infra+?,feedback=? WHERE id=?",
            (not infra, infra, e.feedback if infra and e.feedback else feedback, e.ticket.id),
        )

        if target == State.READY:
            ready = replace(e, state=target, failures=e.failures + int(not infra))
            self._hold_exhausted(db, ready)

    def _hold_exhausted(self, db: sqlite3.Connection, e: Entry, cents: int = 1) -> None:
        if not self._affords(db, e, cents, e.strong, reservations=False):
            self._move(db, e, State.HELD)
            reason = "call or dollar budget exhausted"
            if e.strong and self._affords(db, e, cents, False, reservations=False):
                reason = "strong call budget exhausted"
            db.execute("UPDATE tickets SET feedback=? WHERE id=?", (reason, e.ticket.id))

    @staticmethod
    def _affords(
        db: sqlite3.Connection, e: Entry, cents: int, strong: bool, *, reservations: bool = True
    ) -> bool:
        run = db.execute("SELECT * FROM run").fetchone()
        spent, calls, premium, local, turns = db.execute(
            "SELECT total(cents),count(*),total(strong),total(cents) FILTER (WHERE id=?),"
            "count(*) FILTER (WHERE id=? AND generation=? AND status=?) "
            "FROM intents WHERE kind='model'",
            (e.ticket.id, e.ticket.id, e.generation, e.state),
        ).fetchone()
        reserved, slots, high = db.execute(
            "SELECT total(reserve),count(*),total(premium) FROM tickets "
            "WHERE reserve>0 AND id!=? AND ?",
            (e.ticket.id, reservations),
        ).fetchone()
        return (
            spent + reserved + cents <= run["cents"]
            and calls + slots < run["calls"]
            and premium + high + strong <= run["strong"]
            and local + cents <= round(e.ticket.budget.usd * 100, 8)
            and turns < (run["reviews"] if e.state == State.REVIEW else e.ticket.budget.turns)
        )

    def claimable(self) -> list[Entry]:
        """Ready tickets that dependencies, file locks and the backlog cap let start now."""
        with self._transaction() as db:
            cap = db.execute("SELECT backlog FROM run").fetchone()[0]
            return candidates(self._entries(db), cap)

    def claim(
        self,
        first_call_cents: int = 1,
        *,
        lease_seconds: float | None = None,
        base_sha: str | None = None,
    ) -> Entry | None:
        """Hold one call until converted to an intent or the lease ends.

        ``base_sha`` limits the claim to tickets already on that base.
        """
        if type(first_call_cents) is not int or not 1 <= first_call_cents <= MAX_CAP_VALUE:
            raise ValueError("invalid reservation")
        if lease_seconds is not None and (
            type(lease_seconds) not in (int, float)
            or not math.isfinite(lease_seconds)
            or not 0 < lease_seconds <= MAX_LEASE_SECONDS
        ):
            raise ValueError("invalid lease_seconds")
        if base_sha is not None and (not is_str(base_sha) or not _SHA.fullmatch(base_sha)):
            raise ValueError("invalid base SHA")
        with self._transaction() as db:
            if self._sweep(db):
                return None
            for ready in self._entries(db):
                if ready.state == State.READY:
                    # Retries must afford this call to retain locks. An oversized
                    # estimate should only skip a never-claimed ticket, not hold it.
                    need = first_call_cents if ready.generation else 1
                    self._hold_exhausted(db, ready, need)
            cap = db.execute("SELECT backlog FROM run").fetchone()[0]
            for e in candidates(self._entries(db), cap):
                if base_sha is not None and e.ticket.base_sha != base_sha:
                    continue
                if not self._affords(db, e, first_call_cents, e.strong):
                    continue
                self._move(db, e, State.LEASED)
                ttl = (
                    e.ticket.budget.wall_seconds if lease_seconds is None else float(lease_seconds)
                )
                db.execute(
                    "UPDATE tickets SET generation=generation+1,expires=?,patch='',"
                    "reserve=?,premium=? WHERE id=?",
                    (
                        self._now() + ttl,
                        first_call_cents,
                        e.strong,
                        e.ticket.id,
                    ),
                )
                return next(x for x in self._entries(db) if x.ticket.id == e.ticket.id)
        return None

    def intent(
        self,
        e: Entry,
        key: str,
        kind: Literal["vm", "model", "push"],
        *,
        cents: int = 0,
        strong: bool = False,
    ) -> bool:
        """Only True authorizes execution. Charge worst-case integer cents permanently."""
        if (
            type(cents) is not int
            or not 0 <= cents <= MAX_CAP_VALUE
            or (kind != "model" and (cents or strong))
        ):
            raise ValueError("invalid intent charge")
        require_bounded_str(key, "key", max_bytes=MAX_KEY_LEN, allow_newlines=False)
        with self._transaction() as db:
            if self._sweep(db):
                return False
            self._current(db, e)
            if e.state not in ACTIVE[:3] or self._pending(db, e):
                raise ValueError("invalid intent")
            if kind == "model":
                strong = bool(strong) or e.strong or e.state == State.REVIEW
                if e.state not in (State.LEASED, State.REVIEW):
                    raise ValueError("model requires writer or review phase")
                if not cents or not self._affords(db, e, cents, strong):
                    return False
            elif kind == "push":
                if e.state != State.CHECKING:
                    raise ValueError("push requires staged patch")
            elif kind != "vm":
                raise ValueError("unknown action")
            inserted = db.execute(
                "INSERT INTO intents(key,id,generation,kind,branch,sha,cents,strong,status,"
                "remote_id,settled) VALUES(?,?,?,?,?,?,?,?,?,'',0) ON CONFLICT DO NOTHING",
                (
                    key,
                    e.ticket.id,
                    e.generation,
                    kind,
                    e.branch,
                    e.patch,
                    cents,
                    strong,
                    e.state if kind == "model" else "open",
                ),
            ).rowcount
            if inserted and kind == "model":
                db.execute("UPDATE tickets SET reserve=0,premium=0 WHERE id=?", (e.ticket.id,))
            return bool(inserted)

    def reconcile(self, key: str, remote_sha: str | None) -> None:
        """A match moves a checking ticket to review and leaves later states alone.

        Absence permits retry. Any other remote SHA holds the ticket for inspection.
        """
        require_bounded_str(key, "key", max_bytes=MAX_KEY_LEN, allow_newlines=False)
        with self._transaction() as db:
            row = db.execute(
                "SELECT * FROM intents WHERE key=? AND kind='push' AND status='open'", (key,)
            ).fetchone()
            if not row:
                raise ValueError("no pending push")
            e = next(x for x in self._entries(db) if x.ticket.id == row["id"])
            if remote_sha is not None:
                if not _SHA.fullmatch(remote_sha):
                    raise ValueError("invalid remote SHA")
                if remote_sha != row["sha"]:
                    self._move(db, e, State.HELD)
                elif e.state == State.CHECKING:
                    self._move(db, e, State.REVIEW)
            db.execute("UPDATE intents SET status=? WHERE key=?", (remote_sha or "absent", key))

    def bind_remote_session(self, e: Entry, key: str, remote_id: str) -> None:
        """Durably bind a remote VM session ID to an existing VM intent."""
        if (
            not is_str(key)
            or not is_str(remote_id)
            or not key
            or not remote_id
            or len(key) > MAX_KEY_LEN
            or len(remote_id) > MAX_KEY_LEN
            or "\x00" in key
            or "\x00" in remote_id
        ):
            raise ValueError("invalid remote session binding")
        with self._transaction() as db:
            row = db.execute(
                "SELECT status, remote_id FROM intents "
                "WHERE key=? AND id=? AND generation=? AND kind='vm'",
                (key, e.ticket.id, e.generation),
            ).fetchone()
            if row is None or row["status"] == "done":
                raise ValueError("unknown or closed vm intent")
            if row["remote_id"] and row["remote_id"] != remote_id:
                raise ValueError("vm intent already bound to a different remote session")
            db.execute("UPDATE intents SET remote_id=? WHERE key=?", (remote_id, key))

    def remote_session_id(self, key: str) -> str | None:
        """Return the durably bound remote VM session ID for ``key``, if any."""
        if not is_str(key) or not key or len(key) > MAX_KEY_LEN or "\x00" in key:
            return None
        with self._transaction() as db:
            row = db.execute(
                "SELECT remote_id FROM intents WHERE key=? AND kind='vm'",
                (key,),
            ).fetchone()
            if row is None:
                return None
            val = row["remote_id"]
            return val if isinstance(val, str) and val else None

    def pending_remote_sessions(self) -> tuple[tuple[str, str], ...]:
        """Return ``(key, remote_id)`` pairs for VM intents pending cleanup."""
        with self._transaction() as db:
            rows = db.execute(
                "SELECT key, remote_id FROM intents "
                "WHERE kind='vm' AND status='cleanup' ORDER BY key LIMIT ?",
                (MAX_INTENT_ROWS + 1,),
            ).fetchall()
        if len(rows) > MAX_INTENT_ROWS:
            raise ValueError(f"pending remote sessions exceed {MAX_INTENT_ROWS} rows")
        return tuple((str(r["key"]), str(r["remote_id"] or "")) for r in rows)

    def cleaned(self, key: str) -> None:
        """Acknowledge a VM that is already deleted, whether or not cleanup was requested."""
        require_bounded_str(key, "key", max_bytes=MAX_KEY_LEN, allow_newlines=False)
        with self._transaction() as db:
            db.execute(
                "UPDATE intents SET status='done' "
                "WHERE key=? AND kind='vm' AND status IN ('open','cleanup')",
                (key,),
            )

    def _sweep(self, db: sqlite3.Connection, stop: bool = False) -> bool:
        if stop or self._stop_file_present():
            db.execute("UPDATE run SET stopped=1")
        stopped = bool(db.execute("SELECT stopped FROM run").fetchone()[0])
        now = self._now()
        for e in self._entries(db):
            if e.state != State.LEASED:
                continue
            if stopped:
                self._move(db, e, State.READY)
            elif e.expires <= now:
                self._retry(db, e, "lease expired", True)
        if stopped:
            db.execute("UPDATE tickets SET locked=0 WHERE state='ready'")
            db.execute("UPDATE intents SET status='cleanup' WHERE kind='vm' AND status='open'")
        return stopped

    def stop_all(self) -> Recovery:
        return self.recover(stop=True)

    def recover(self, *, stop: bool = False, restart: bool = False) -> Recovery:
        """Poll live cleanup; only cold coordinators may reclaim non-worker VMs and reviews."""
        with self._transaction() as db:
            stopped = self._sweep(db, stop)
            if restart:
                db.execute("DELETE FROM review_owners")
                db.execute(
                    "UPDATE intents SET status='cleanup' WHERE kind='vm' AND status='open' "
                    "AND id NOT IN (SELECT id FROM tickets WHERE state='leased')"
                )
            sessions = db.execute(
                "SELECT key FROM intents WHERE status='cleanup' ORDER BY key LIMIT ?",
                (MAX_INTENT_ROWS + 1,),
            ).fetchall()
            if len(sessions) > MAX_INTENT_ROWS:
                raise ValueError(f"cleanup sessions exceed {MAX_INTENT_ROWS} rows")
            pushes = db.execute(
                "SELECT key,branch,sha FROM intents WHERE kind='push' AND status='open' "
                "ORDER BY key LIMIT ?",
                (MAX_INTENT_ROWS + 1,),
            ).fetchall()
            if len(pushes) > MAX_INTENT_ROWS:
                raise ValueError(f"open pushes exceed {MAX_INTENT_ROWS} rows")
            return Recovery(
                tuple(r[0] for r in sessions),
                tuple((r[0], r[1], r[2]) for r in pushes),
                stopped,
            )
