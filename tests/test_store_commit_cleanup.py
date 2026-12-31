"""A failed transaction must not strand a writer or absorb the next write."""

from __future__ import annotations

import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from types import FrameType
from typing import Any

import pytest

from swarmlab.cluster import BoardStore, CoordinatorStateStore, ShardPlacement
from swarmlab.telemetry import SourceRuntime, TelemetryStore

Store = BoardStore | CoordinatorStateStore | TelemetryStore


class Fault:
    """Inject once, after a real BEGIN or insert, or just before COMMIT."""

    def __init__(self, db: sqlite3.Connection, stage: str, stuck: bool) -> None:
        self.db, self.stage, self.stuck = db, stage, stuck
        self.cause: BaseException = (
            KeyboardInterrupt()
            if stage in ("begin", "interrupt")
            else sqlite3.OperationalError(stage)
        )
        self.rollbacks = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self.db, name)

    def execute(self, sql: str, *args: Any) -> sqlite3.Cursor:
        if sql == "ROLLBACK":
            self.rollbacks += 1
            if self.stuck:
                raise sqlite3.OperationalError("undo refused")
        if sql == "COMMIT" and self.stage in ("commit", "interrupt", "automatic"):
            if self.stage == "automatic":
                # A real constraint violation ends the entire transaction.
                with pytest.raises(sqlite3.IntegrityError):
                    self.db.execute("INSERT OR ROLLBACK INTO probe VALUES (1)")
                assert not self.db.in_transaction
            self.stage = ""
            raise self.cause
        cursor = self.db.execute(sql, *args)
        if (
            (self.stage == "landed" and sql == "COMMIT")
            or (self.stage == "begin" and sql == "BEGIN IMMEDIATE")
            or (self.stage == "body" and sql.lstrip().startswith("INSERT"))
        ):
            self.stage = ""
            raise self.cause
        return cursor


def write(store: Store, kind: str) -> None:
    if isinstance(store, BoardStore):
        store.post_milestone("checkpoint")
    elif isinstance(store, CoordinatorStateStore):
        store.register_placements(
            [
                ShardPlacement(
                    run_id="run",
                    node_id="node",
                    cohort_id="group",
                    slot_start=0,
                    slot_count=1,
                    estimated_ram_gib=1.0,
                    budget_cap_micros=1,
                    cgroup_cpu_weight=100,
                    cgroup_cpu_quota_pct=100,
                )
            ]
        )
    elif kind == "append":
        store.append("run", kind="llm.turn", tick=0, ts_ms=0, payload={"turn": 1})
    else:
        with store.atomic_import("run", SourceRuntime.SYNTHETIC, None):
            store.append("run", kind="llm.turn", tick=0, ts_ms=0, payload={"turn": 1})


def open_store(path: Path, kind: str) -> Store:
    if kind == "board":
        with CoordinatorStateStore(path, run_id="run"):
            pass
        return BoardStore(path, run_id="run")
    if kind == "coordinator":
        return CoordinatorStateStore(path, run_id="run")
    return TelemetryStore(path)


@pytest.mark.parametrize("kind", ["board", "coordinator", "import", "append"])
@pytest.mark.parametrize(
    ("stage", "stuck"),
    [
        ("commit", False),
        ("commit", True),
        ("interrupt", False),
        ("automatic", False),
        ("body", False),
        ("body", True),
        ("begin", False),
    ],
)
def test_transaction_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, stage: str, stuck: bool
) -> None:
    path = tmp_path / "store.db"
    store = open_store(path, kind)
    with store, closing(sqlite3.connect(path, timeout=0, isolation_level=None)) as peer:
        peer.execute("CREATE TABLE probe(id INTEGER PRIMARY KEY)")
        peer.execute("INSERT INTO probe VALUES (1)")
        before = list(peer.iterdump())
        fault = Fault(store._conn, stage, stuck)
        monkeypatch.setattr(store, "_db" if isinstance(store, TelemetryStore) else "_conn", fault)
        with pytest.raises(type(fault.cause)) as caught:
            write(store, kind)
        assert caught.value is fault.cause
        assert fault.rollbacks == (0 if stage == "automatic" else 1)
        assert list(peer.iterdump()) == before
        peer.execute("INSERT INTO probe VALUES (2)")
        if stuck:
            assert any("undo refused" in note for note in caught.value.__notes__)
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                fault.db.execute("SELECT 1")
            with pytest.raises(RuntimeError, match="store is unusable"):
                write(store, kind)
        else:
            assert store._conn is fault
            assert not fault.db.in_transaction
            write(store, kind)
            table = {"board": "posts", "coordinator": "shards"}.get(kind, "events")
            assert peer.execute(f"SELECT COUNT(*) FROM {table}").fetchone() == (1,)


def test_nested_import_does_not_undo_the_outer_transaction(tmp_path: Path) -> None:
    with TelemetryStore(tmp_path / "store.db") as store:
        with store.atomic_import("outer", SourceRuntime.SYNTHETIC, None):
            with (
                pytest.raises(sqlite3.OperationalError),
                store.atomic_import("inner", SourceRuntime.SYNTHETIC, None),
            ):
                pytest.fail("nested import entered")
            assert store._conn.in_transaction
        assert store.run_ids() == ("outer",)


@pytest.mark.parametrize("kind", ["board", "coordinator", "import", "append"])
@pytest.mark.parametrize("stuck", [False, True])
def test_sqlite_refuses_transaction(tmp_path: Path, kind: str, stuck: bool) -> None:
    refused: list[str] = []

    def authorize(
        action: int, op: str | None, _arg: str | None, _db: str | None, _source: str | None
    ) -> int:
        if action == sqlite3.SQLITE_TRANSACTION and (
            op == "COMMIT" or (stuck and op == "ROLLBACK")
        ):
            refused.append(op)
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    path = tmp_path / "store.db"
    with open_store(path, kind) as store, closing(sqlite3.connect(path, timeout=0)) as peer:
        before = list(peer.iterdump())
        db = store._conn
        db.set_authorizer(authorize)
        with pytest.raises(sqlite3.DatabaseError) as caught:
            write(store, kind)
        assert caught.value.sqlite_errorcode == sqlite3.SQLITE_AUTH
        assert refused == (["COMMIT", "ROLLBACK"] if stuck else ["COMMIT"])
        assert list(peer.iterdump()) == before
        peer.execute("CREATE TABLE probe(id INTEGER PRIMARY KEY)")
        if stuck:
            assert any("ROLLBACK" in note for note in caught.value.__notes__)
            with pytest.raises(RuntimeError, match="store is unusable"):
                write(store, kind)
        else:
            db.set_authorizer(None)
            write(store, kind)
            assert not db.in_transaction


@pytest.mark.parametrize(("kind", "table"), [("board", "posts"), ("coordinator", "shards")])
def test_landed_commit_still_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, table: str
) -> None:
    path = tmp_path / "store.db"
    with open_store(path, kind) as store, closing(sqlite3.connect(path, timeout=0)) as peer:
        fault = Fault(store._conn, "landed", False)
        monkeypatch.setattr(store, "_conn", fault)
        with pytest.raises(sqlite3.OperationalError) as caught:
            write(store, kind)
        assert caught.value is fault.cause
        assert fault.rollbacks == 0
        assert peer.execute(f"SELECT COUNT(*) FROM {table}").fetchone() == (1,)
        write(store, kind)


def test_interrupt_at_each_append_boundary_keeps_acknowledged_events(tmp_path: Path) -> None:
    """Interrupt one more trace event each run, including context manager handoffs."""
    previous = sys.gettrace()
    for target in range(1, 129):
        seen = 0

        def interrupt(frame: FrameType, event: str, _arg: object, target: int = target) -> Any:
            nonlocal seen
            if frame.f_code is TelemetryStore.append.__code__ or frame.f_globals.get(
                "__name__"
            ) in ("contextlib", "swarmlab.contracts.sqlite_cleanup"):
                if event in ("call", "line", "return"):
                    seen += 1
                    if seen == target:
                        sys.settrace(None)
                        raise KeyboardInterrupt
                return interrupt
            return None

        path = tmp_path / f"{target}.db"
        with TelemetryStore(path) as store:
            try:
                sys.settrace(interrupt)
                write(store, "append")
            except KeyboardInterrupt:
                # Keep the exception (and any unfinished generator) alive during the next write.
                store.append("run", kind="llm.turn", tick=0, ts_ms=0, payload={"turn": 2})
                acknowledged = 2
            else:
                acknowledged = 1
            finally:
                sys.settrace(previous)
        with TelemetryStore(path) as reopened:
            assert acknowledged in [e.payload["turn"] for e in reopened.iter_events("run")], target
        if acknowledged == 1:
            assert seen > 0
            return
    pytest.fail("append trace exceeded the test bound")
