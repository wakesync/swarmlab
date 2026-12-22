"""One private SQLite file per run. No network, worker or git operations.

Ownership is a predicate on durable rows, not a second fallible lock table.
Use the returned generation as a fencing token. Create sessions by their
journal key; delete idempotently before acknowledging cleanup. Never replay
an ambiguous call. Fence old workers before reporting an absent remote ref.
"""

import json
import re
import sqlite3
import time
from collections.abc import Callable, Generator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Literal

from swarmlab.contracts.work_ticket import WorkTicket, decode_ticket, lint_tickets, ticket_json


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
    State.MERGE_READY: (State.BATCHED, *END),
    State.BATCHED: (State.MERGED, State.MERGE_READY, *END),
    State.MERGED: (),
    State.HELD: (),
    State.FAILED: (),
}


def transition(source: State, target: State) -> State:
    if target not in EDGES[source]:
        raise ValueError(f"illegal transition {source} -> {target}")
    return target


def overlap(a: str, b: str) -> bool:
    left, right = a.casefold() + "/", b.casefold() + "/"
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
            more = {e.ticket.id for e in entries if seen.intersection(e.ticket.depends_on)}
            if more <= seen:
                return len(seen) - 1
            seen.update(more)

    # Stable sort preserves admission time and id order.
    return sorted(eligible, key=downstream, reverse=True)


@dataclass(frozen=True)
class Recovery:
    sessions: tuple[str, ...]
    pushes: tuple[tuple[str, str, str], ...]  # operation key, branch, expected SHA
    stopped: bool


_SCHEMA = """
CREATE TABLE IF NOT EXISTS run(stopped INTEGER, backlog INTEGER, strong INTEGER,
    cents INTEGER, calls INTEGER);
CREATE TABLE IF NOT EXISTS tickets(id TEXT PRIMARY KEY, body TEXT, admitted REAL,
    state TEXT DEFAULT 'draft', generation INTEGER DEFAULT 0, failures INTEGER DEFAULT 0,
    infra INTEGER DEFAULT 0, feedback TEXT DEFAULT '', expires REAL DEFAULT 0,
    locked INTEGER DEFAULT 0, patch TEXT DEFAULT '',
    reserve INTEGER DEFAULT 0, premium INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS intents(key TEXT PRIMARY KEY, id TEXT, generation INTEGER,
    kind TEXT, branch TEXT, sha TEXT, cents INTEGER, strong INTEGER, status TEXT);
"""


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
    ) -> None:
        self.path = path
        self.clock = clock
        self.stop_file = stop_file or path.with_name("STOP")
        with closing(sqlite3.connect(path, timeout=30)) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(_SCHEMA)
        with self._transaction() as db:
            db.execute(
                "INSERT INTO run SELECT 0,?,?,?,? WHERE NOT EXISTS (SELECT 1 FROM run)",
                (backlog, strong_calls, run_cents, run_calls),
            )

    @contextmanager
    def _transaction(self) -> Generator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN IMMEDIATE")
            yield db

    @staticmethod
    def _entries(db: sqlite3.Connection) -> list[Entry]:
        return [
            Entry(
                decode_ticket(json.loads(r["body"])),
                State(r["state"]),
                r["generation"],
                r["failures"],
                r["infra"],
                r["feedback"],
                r["expires"],
                bool(r["locked"]),
                r["patch"],
            )
            for r in db.execute("SELECT * FROM tickets ORDER BY admitted,id")
        ]

    def entries(self) -> list[Entry]:
        with self._transaction() as db:
            return self._entries(db)

    def seed(self, tickets: Sequence[WorkTicket]) -> None:
        with self._transaction() as db:
            report = lint_tickets([*(e.ticket for e in self._entries(db)), *tickets])
            if report.errors:
                raise ValueError(report.errors)
            now = self.clock()
            db.executemany(
                "INSERT INTO tickets(id,body,admitted) VALUES(?,?,?)",
                [(t.id, ticket_json(t), now) for t in tickets],
            )

    def _current(self, db: sqlite3.Connection, e: Entry) -> None:
        if e not in self._entries(db) or (e.state == State.LEASED and e.expires <= self.clock()):
            raise ValueError("stale entry")

    @staticmethod
    def _move(db: sqlite3.Connection, e: Entry, target: State, retain: bool = False) -> None:
        transition(e.state, target)
        db.execute(
            "UPDATE tickets SET state=?,locked=?,expires=0,reserve=0,premium=0 WHERE id=?",
            (target, target in ACTIVE or retain, e.ticket.id),
        )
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

    def advance(self, e: Entry, target: State, *, patch: str = "") -> None:
        with self._transaction() as db:
            self._current(db, e)
            if target == State.LEASED or (target == State.READY and e.state != State.DRAFT):
                raise ValueError("use claim or retry")
            if self._pending(db, e):
                raise ValueError("reconcile push first")
            if target == State.CHECKING:
                if not re.fullmatch("[0-9a-f]{40}", patch):
                    raise ValueError("durable patch SHA required")
                db.execute("UPDATE tickets SET patch=? WHERE id=?", (patch, e.ticket.id))
            self._move(db, e, target)

    def retry(self, e: Entry, feedback: str, *, infrastructure: bool = False) -> None:
        with self._transaction() as db:
            self._current(db, e)
            if not feedback or e.state not in ACTIVE[:3] or self._pending(db, e):
                raise ValueError("not retryable")
            self._retry(db, e, feedback, infrastructure)

    def _retry(self, db: sqlite3.Connection, e: Entry, feedback: str, infra: bool) -> None:
        target = e.retry(infra)
        self._move(db, e, target, retain=target == State.READY)
        db.execute(
            "UPDATE tickets SET failures=failures+?,infra=infra+?,feedback=? WHERE id=?",
            (not infra, infra, e.feedback if infra and e.feedback else feedback, e.ticket.id),
        )

    @staticmethod
    def _affords(db: sqlite3.Connection, e: Entry, cents: int, strong: bool) -> bool:
        run = db.execute("SELECT * FROM run").fetchone()
        spent, calls, premium, local, turns = db.execute(
            "SELECT total(cents),count(*),total(strong),total(cents) FILTER (WHERE id=?),"
            "count(*) FILTER (WHERE id=?) FROM intents WHERE kind='model'",
            (e.ticket.id, e.ticket.id),
        ).fetchone()
        reserved, slots, high = db.execute(
            "SELECT total(reserve),count(*),total(premium) FROM tickets WHERE reserve>0 AND id!=?",
            (e.ticket.id,),
        ).fetchone()
        return (
            spent + reserved + cents <= run["cents"]
            and calls + slots < run["calls"]
            and premium + high + strong <= run["strong"]
            and local + cents <= round(e.ticket.budget.usd * 100, 8)
            and turns < e.ticket.budget.turns
        )

    def claim(self, first_call_cents: int = 1) -> Entry | None:
        """Hold one call until converted to an intent or the lease ends."""
        if type(first_call_cents) is not int or first_call_cents <= 0:
            raise ValueError("invalid reservation")
        with self._transaction() as db:
            if self._sweep(db):
                return None
            cap = db.execute("SELECT backlog FROM run").fetchone()[0]
            for e in candidates(self._entries(db), cap):
                if not self._affords(db, e, first_call_cents, e.strong):
                    continue
                self._move(db, e, State.LEASED)
                db.execute(
                    "UPDATE tickets SET generation=generation+1,expires=?,patch='',"
                    "reserve=?,premium=? WHERE id=?",
                    (
                        self.clock() + e.ticket.budget.wall_seconds,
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
        with self._transaction() as db:
            if self._sweep(db):
                return False
            self._current(db, e)
            if not key or e.state not in ACTIVE[:3] or self._pending(db, e):
                raise ValueError("invalid intent")
            if kind == "model":
                strong = bool(strong) or e.strong or e.state == State.REVIEW
                if type(cents) is not int or cents <= 0 or not self._affords(db, e, cents, strong):
                    return False
            elif kind == "push":
                if e.state != State.CHECKING:
                    raise ValueError("push requires staged patch")
            elif kind != "vm":
                raise ValueError("unknown action")
            inserted = db.execute(
                "INSERT INTO intents VALUES(?,?,?,?,?,?,?,?,'open') ON CONFLICT DO NOTHING",
                (key, e.ticket.id, e.generation, kind, e.branch, e.patch, cents, strong),
            ).rowcount
            if inserted and kind == "model":
                db.execute("UPDATE tickets SET reserve=0,premium=0 WHERE id=?", (e.ticket.id,))
            return bool(inserted)

    def reconcile(self, key: str, remote_sha: str | None) -> None:
        """Match advances to review; absence permits retry; conflict requires inspection."""
        with self._transaction() as db:
            row = db.execute(
                "SELECT * FROM intents WHERE key=? AND kind='push' AND status='open'", (key,)
            ).fetchone()
            if not row:
                raise ValueError("no pending push")
            e = next(x for x in self._entries(db) if x.ticket.id == row["id"])
            if remote_sha is not None:
                if not re.fullmatch("[0-9a-f]{40}", remote_sha):
                    raise ValueError("invalid remote SHA")
                self._move(db, e, State.REVIEW if remote_sha == row["sha"] else State.HELD)
            db.execute("UPDATE intents SET status=? WHERE key=?", (remote_sha or "absent", key))

    def cleaned(self, key: str) -> None:
        with self._transaction() as db:
            db.execute("UPDATE intents SET status='done' WHERE key=? AND status='cleanup'", (key,))

    def _sweep(self, db: sqlite3.Connection, stop: bool = False) -> bool:
        if stop or self.stop_file.exists():
            db.execute("UPDATE run SET stopped=1")
        stopped = bool(db.execute("SELECT stopped FROM run").fetchone()[0])
        for e in self._entries(db):
            if e.state != State.LEASED:
                continue
            if stopped:
                self._move(db, e, State.READY)
            elif e.expires <= self.clock():
                self._retry(db, e, "lease expired", True)
                db.execute("UPDATE tickets SET locked=0 WHERE id=?", (e.ticket.id,))
        if stopped:
            db.execute("UPDATE intents SET status='cleanup' WHERE kind='vm' AND status='open'")
        return stopped

    def stop_all(self) -> Recovery:
        return self.recover(stop=True)

    def recover(self, *, stop: bool = False) -> Recovery:
        with self._transaction() as db:
            stopped = self._sweep(db, stop)
            # On coordinator restart only unexpired worker leases can still own VMs.
            db.execute(
                "UPDATE intents SET status='cleanup' WHERE kind='vm' AND status='open' "
                "AND id NOT IN (SELECT id FROM tickets WHERE state='leased')"
            )
            sessions = db.execute("SELECT key FROM intents WHERE status='cleanup' ORDER BY key")
            pushes = db.execute(
                "SELECT key,branch,sha FROM intents WHERE kind='push' AND status='open' ORDER BY key"
            )
            return Recovery(
                tuple(r[0] for r in sessions),
                tuple((r[0], r[1], r[2]) for r in pushes),
                stopped,
            )
