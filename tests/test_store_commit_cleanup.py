"""A failed transaction must not strand a writer or absorb the next write."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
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
        if (self.stage == "begin" and sql == "BEGIN IMMEDIATE") or (
            self.stage == "body" and sql.lstrip().startswith("INSERT")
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
    store: Store
    if kind == "board":
        with CoordinatorStateStore(path, run_id="run"):
            pass
        store = BoardStore(path, run_id="run")
    elif kind == "coordinator":
        store = CoordinatorStateStore(path, run_id="run")
    else:
        store = TelemetryStore(path)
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
