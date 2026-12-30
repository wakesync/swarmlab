"""The fleet telemetry writer always closes within one total bound and reports lost events.

Blocked store calls wait for an event, and the bound is tested with a fake clock.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from swarmlab.cluster import fleet_runner
from swarmlab.cluster.fleet_runner import _TelemetryWriter
from swarmlab.contracts.hashing import CanonicalizationError
from swarmlab.telemetry.schema import SourceRuntime
from swarmlab.telemetry.store import TelemetryStore
from test_fleet_deferral import Trace

WAIT_S = 10.0
RUN_S = 60.0
SHORT_S = 0.05


class Gate:
    """Blocks one TelemetryStore method until it is opened."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, method: str) -> None:
        self.entered, self.opened = threading.Event(), threading.Event()
        real: Callable[..., Any] = getattr(TelemetryStore, method)

        def blocked(store: TelemetryStore, *args: Any, **kwargs: Any) -> Any:
            if threading.current_thread().name == "fleet-telemetry":
                self.entered.set()
                assert self.opened.wait(60)
            return real(store, *args, **kwargs)

        monkeypatch.setattr(TelemetryStore, method, blocked)


@pytest.fixture
def gate(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[str], Gate]]:
    gates: list[Gate] = []

    def make(method: str) -> Gate:
        gates.append(Gate(monkeypatch, method))
        return gates[-1]

    yield make
    for item in gates:
        item.opened.set()
    for thread in threading.enumerate():
        if thread.name == "fleet-telemetry":
            thread.join(WAIT_S)


def short_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    # raising=False: on the code before the fix the test must fail on the hang itself.
    monkeypatch.setattr(_TelemetryWriter, "_CLOSE_S", SHORT_S, raising=False)


def emit(writer: _TelemetryWriter, *numbers: int) -> None:
    for number in numbers:
        writer.emit("llm.turn", {"turn": number})


def bounded[T](call: Callable[[], T], limit_s: float = WAIT_S) -> T:
    """Run ``call`` on a thread, so that a hang fails the test instead of the whole suite."""
    results: list[T] = []
    errors: list[BaseException] = []

    def target() -> None:
        try:
            results.append(call())
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(limit_s)
    assert not thread.is_alive(), f"still running after {limit_s:g} s"
    if errors:
        raise errors[0]
    return results[0]


class BrokenHandler(logging.Handler):
    """A log sink that fails on the loss report."""

    def __init__(self) -> None:
        super().__init__()
        self.reports: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        if "Telemetry of run" in record.getMessage():
            self.reports.append(record.getMessage())
            raise RuntimeError("log sink failed")


@pytest.fixture
def broken_handler() -> Iterator[BrokenHandler]:
    handler, logger = BrokenHandler(), logging.getLogger(fleet_runner.__name__)
    logger.addHandler(handler)
    yield handler
    logger.removeHandler(handler)


def stored(path: Path) -> list[object]:
    with TelemetryStore(path) as store:
        return [event.payload["turn"] for event in store.iter_events("run")]


def losses(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if "Telemetry of run" in r.getMessage()]


def finish(writer: _TelemetryWriter, blocked: Gate) -> None:
    blocked.opened.set()
    writer._thread.join(WAIT_S)
    assert not writer._thread.is_alive()


def test_close_returns_with_a_blocked_append_and_a_full_queue(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    gate: Callable[[str], Gate],
) -> None:
    short_bound(monkeypatch)
    blocked = gate("append")
    writer = _TelemetryWriter(tmp_path / "e.db", "run")
    emit(writer, 0)
    assert blocked.entered.wait(WAIT_S)
    writer._queue.maxsize = 2
    emit(writer, 1, 2, 3)
    assert writer._queue.full()
    bounded(writer.close)  # Before the fix: the full queue never takes the end marker.
    (message,) = losses(caplog)
    assert "4 of 4 events not stored (writer still busy" in message
    # Events reported as lost stay lost. Only the append already in progress may land.
    finish(writer, blocked)
    assert stored(tmp_path / "e.db") == [0]


def test_close_returns_with_a_blocked_append_and_an_empty_queue(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    gate: Callable[[str], Gate],
) -> None:
    short_bound(monkeypatch)
    blocked = gate("append")
    writer = _TelemetryWriter(tmp_path / "e.db", "run")
    emit(writer, 0)
    assert blocked.entered.wait(WAIT_S) and writer._queue.empty()
    bounded(writer.close)
    (message,) = losses(caplog)
    assert "1 of 1 events not stored (writer still busy" in message
    finish(writer, blocked)


@pytest.mark.parametrize("queued", [2, 3], ids=["room-for-marker", "full"])
def test_a_slow_writer_still_flushes_everything_in_order(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    gate: Callable[[str], Gate],
    queued: int,
) -> None:
    blocked = gate("append")
    writer = _TelemetryWriter(tmp_path / "e.db", "run")
    emit(writer, 0)
    assert blocked.entered.wait(WAIT_S)
    writer._queue.maxsize = 3
    emit(writer, *range(1, queued + 1))
    closing = threading.Thread(target=writer.close, daemon=True)
    closing.start()
    limit = time.monotonic() + WAIT_S
    while writer._deadline is None:
        assert time.monotonic() < limit, "close() never began"
        time.sleep(0.001)
    blocked.opened.set()
    closing.join(WAIT_S)
    assert not closing.is_alive() and not writer._thread.is_alive()
    assert stored(tmp_path / "e.db") == list(range(queued + 1)) and not losses(caplog)


def test_failed_appends_are_counted_and_the_rest_is_stored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    real = TelemetryStore.append

    def flaky(store: TelemetryStore, *args: Any, **kwargs: Any) -> Any:
        if kwargs["payload"]["turn"] == 1:
            raise OSError("disk full")
        return real(store, *args, **kwargs)

    monkeypatch.setattr(TelemetryStore, "append", flaky)
    writer = _TelemetryWriter(tmp_path / "e.db", "run")
    emit(writer, 0, 1, 2)
    bounded(writer.close)
    assert stored(tmp_path / "e.db") == [0, 2]
    (message,) = losses(caplog)
    assert "1 of 3 events not stored (refused or failed)" in message


def test_store_that_blocks_while_opening(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    gate: Callable[[str], Gate],
) -> None:
    short_bound(monkeypatch)
    blocked = gate("__init__")
    wait = threading.Event.wait

    def no_ready_wait(event: threading.Event, timeout: float | None = None) -> bool:
        return wait(event, 0 if timeout == 10 else timeout)  # Only the constructor waits 10 s.

    with monkeypatch.context() as patch:
        patch.setattr(threading.Event, "wait", no_ready_wait)
        writer = _TelemetryWriter(tmp_path / "e.db", "run")
    assert blocked.entered.wait(WAIT_S)
    emit(writer, 0, 1)
    bounded(writer.close)
    (message,) = losses(caplog)
    assert "2 of 2 events not stored (writer still busy" in message
    finish(writer, blocked)
    assert stored(tmp_path / "e.db") == []


def test_store_that_blocks_while_closing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    gate: Callable[[str], Gate],
) -> None:
    blocked = gate("close")
    writer = _TelemetryWriter(tmp_path / "e.db", "run")
    clock = FakeClock(monkeypatch, writer)
    emit(writer, 0)
    reached: list[bool] = []
    clock.at_bound = lambda: reached.append(blocked.entered.wait(WAIT_S))
    bounded(writer.close)
    assert reached == [True] and clock.waits == [30.0]
    (message,) = losses(caplog)
    assert "0 of 1 events not stored (writer still busy" in message
    clock.finish(blocked)
    assert stored(tmp_path / "e.db") == [0]


class FakeClock:
    """Stands in for the time module and the writer thread: join() only moves the clock."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, writer: _TelemetryWriter) -> None:
        # Never before the real start, so an event processed during the switch keeps a valid
        # tick. A whole number keeps the arithmetic exact.
        self.start = self.now = float(math.ceil(writer._started))
        self.waits: list[float] = []
        self.at_bound: Callable[[], None] = lambda: None
        self.thread = writer._thread
        monkeypatch.setattr(
            fleet_runner, "time", SimpleNamespace(monotonic=lambda: self.now, time=time.time)
        )
        monkeypatch.setattr(writer, "_thread", self)

    def join(self, timeout: float) -> None:
        self.waits.append(timeout)
        self.now += timeout
        self.at_bound()

    def is_alive(self) -> bool:
        return self.thread.is_alive()

    def finish(self, blocked: Gate) -> None:
        blocked.opened.set()
        self.thread.join(WAIT_S)
        assert not self.thread.is_alive()


@pytest.mark.parametrize("in_time", [True, False], ids=["at-the-bound", "beyond-the-bound"])
def test_the_bound_is_30_s_in_total(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    gate: Callable[[str], Gate],
    in_time: bool,
) -> None:
    blocked = gate("append")
    writer = _TelemetryWriter(tmp_path / "e.db", "run")
    emit(writer, 0)
    assert blocked.entered.wait(WAIT_S)
    writer._queue.maxsize = 1
    emit(writer, 1)
    clock = FakeClock(monkeypatch, writer)
    if in_time:
        clock.at_bound = lambda: clock.finish(blocked)
    bounded(writer.close)
    assert clock.waits == [30.0] and clock.now - clock.start == 30.0
    assert len(losses(caplog)) == (0 if in_time else 1)
    clock.finish(blocked)
    bounded(writer.close)
    assert clock.waits == [30.0, 0.0] and len(losses(caplog)) == (0 if in_time else 1)
    assert stored(tmp_path / "e.db") == ([0, 1] if in_time else [0])


def test_a_later_close_only_gets_the_time_that_is_left(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    gate: Callable[[str], Gate],
) -> None:
    blocked = gate("append")
    writer = _TelemetryWriter(tmp_path / "e.db", "run")
    emit(writer, 0)
    assert blocked.entered.wait(WAIT_S)
    clock = FakeClock(monkeypatch, writer)
    join = clock.join

    def interrupted(timeout: float) -> None:
        clock.now += 20.0
        raise KeyboardInterrupt

    monkeypatch.setattr(clock, "join", interrupted)
    with pytest.raises(KeyboardInterrupt):
        bounded(writer.close)
    monkeypatch.setattr(clock, "join", join)
    bounded(writer.close)
    assert clock.waits == [10.0] and len(losses(caplog)) == 1
    clock.finish(blocked)


def test_two_threads_close_a_blocked_writer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    gate: Callable[[str], Gate],
) -> None:
    short_bound(monkeypatch)
    blocked = gate("append")
    writer = _TelemetryWriter(tmp_path / "e.db", "run")
    emit(writer, 0)
    assert blocked.entered.wait(WAIT_S)
    start = threading.Barrier(2)

    def close() -> None:
        start.wait(WAIT_S)
        writer.close()

    closing = [threading.Thread(target=close, daemon=True) for _ in range(2)]
    for thread in closing:
        thread.start()
    for thread in closing:
        thread.join(WAIT_S)
    assert not any(thread.is_alive() for thread in closing)
    assert len(losses(caplog)) == 1
    finish(writer, blocked)


def test_normal_close_stores_all_and_closes_once_on_the_owning_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    owners: list[threading.Thread] = []
    real = TelemetryStore.close

    def close(store: TelemetryStore) -> None:
        owners.append(threading.current_thread())
        real(store)

    with monkeypatch.context() as patch:
        patch.setattr(TelemetryStore, "close", close)
        writer = _TelemetryWriter(tmp_path / "e.db", "run")
        emit(writer, *range(50))
        bounded(writer.close)
        bounded(writer.close)
    assert owners == [writer._thread] and not writer._thread.is_alive()
    assert stored(tmp_path / "e.db") == list(range(50)) and not losses(caplog)


def test_an_event_after_close_is_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    gate: Callable[[str], Gate],
) -> None:
    blocked = gate("append")
    writer = _TelemetryWriter(tmp_path / "e.db", "run")
    emit(writer, 0)
    assert blocked.entered.wait(WAIT_S)
    clock = FakeClock(monkeypatch, writer)

    def late() -> None:  # close() has begun, and the writer then finishes in time.
        emit(writer, 1)
        clock.finish(blocked)

    clock.at_bound = late
    bounded(writer.close)
    (message,) = losses(caplog)
    assert "1 of 2 events not stored" in message
    emit(writer, 2)
    assert writer._queue.empty() and stored(tmp_path / "e.db") == [0]


def test_an_event_between_snapshot_and_log_call_does_not_change_the_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def fail(*args: Any, **kwargs: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(TelemetryStore, "append", fail)
    writer = _TelemetryWriter(tmp_path / "e.db", "run")
    emit(writer, 0)
    late: list[str] = []

    def get_logger(name: str) -> logging.Logger:  # Called after the snapshot was taken.
        assert writer._reported
        late.append(name)
        emit(writer, 1)
        return logging.getLogger(name)

    monkeypatch.setattr(fleet_runner, "logging", SimpleNamespace(getLogger=get_logger))
    bounded(writer.close)
    bounded(writer.close)
    (message,) = losses(caplog)
    assert len(late) == 1 and writer._emitted == 2
    assert "1 of 1 events not stored" in message


def test_a_failing_log_handler_does_not_escape_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, broken_handler: BrokenHandler
) -> None:
    def fail(*args: Any, **kwargs: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(TelemetryStore, "append", fail)
    writer = _TelemetryWriter(tmp_path / "e.db", "run")
    emit(writer, 0)
    bounded(writer.close)
    assert len(broken_handler.reports) == 1 and not writer._thread.is_alive()


def test_run_keeps_its_result_when_the_loss_report_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gate: Callable[[str], Gate],
    broken_handler: BrokenHandler,
) -> None:
    short_bound(monkeypatch)
    gate("append")
    runner = Trace(tmp_path).runner(concurrency=1, episodes=1, telemetry_db=tmp_path / "e.db")
    stopped: list[bool] = []
    monkeypatch.setattr(runner, "_board_stop", lambda: stopped.append(True))
    summary = bounded(runner.run, RUN_S)
    assert summary.stop_reason == "episodes complete" and stopped == [True]
    assert len(broken_handler.reports) == 1


def test_run_ends_normally_when_telemetry_is_stuck(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    gate: Callable[[str], Gate],
) -> None:
    """Telemetry is best-effort: summary and status keep their result, the log has the loss."""
    short_bound(monkeypatch)
    blocked = gate("append")
    status = tmp_path / "status.json"
    runner = Trace(tmp_path).runner(
        concurrency=1, episodes=1, telemetry_db=tmp_path / "e.db", status_path=status
    )
    stopped: list[bool] = []
    monkeypatch.setattr(runner, "_board_stop", lambda: stopped.append(True))
    with caplog.at_level(logging.ERROR):
        summary = bounded(runner.run, RUN_S)
    assert summary.stop_reason == "episodes complete" and stopped == [True]
    assert json.loads(status.read_text())["summary"]["stop_reason"] == "episodes complete"
    (message,) = losses(caplog)
    assert "writer still busy" in message
    writer = runner._telemetry
    assert writer is not None
    finish(writer, blocked)
    with TelemetryStore(tmp_path / "e.db") as store:
        phases = [event.payload.get("phase") for event in store.iter_events(runner._config.run_id)]
    assert phases == ["started"]  # No finished event, so readers see an unfinished stream.


EXIT = """
import sys, threading
from pathlib import Path
from swarmlab.cluster.fleet_runner import _TelemetryWriter
from swarmlab.telemetry.store import TelemetryStore

entered = threading.Event()
def append(*args, **kwargs):
    entered.set()
    threading.Event().wait()
TelemetryStore.append = append
_TelemetryWriter._CLOSE_S = 0.05
writer = _TelemetryWriter(Path(sys.argv[1]), "run")
writer.emit("llm.turn", {"turn": 0})
assert entered.wait(10)
writer._queue.maxsize = 1
writer.emit("llm.turn", {"turn": 1})
writer.close()
assert writer._thread.is_alive()
"""


@pytest.mark.slow
def test_the_process_exits_while_the_writer_is_still_blocked(tmp_path: Path) -> None:
    done = subprocess.run(
        [sys.executable, "-B", "-c", EXIT, str(tmp_path / "e.db")],
        env={**os.environ, "PYTHONPATH": str(Path(fleet_runner.__file__).parents[2])},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert done.returncode == 0, done.stderr
    assert "2 of 2 events not stored" in done.stderr


def fail_the_second_commit(path: Path) -> None:
    """Real SQLite: a deferred foreign key fails at COMMIT and leaves the transaction open."""
    with TelemetryStore(path), closing(sqlite3.connect(path)) as db, db:
        db.execute(
            "CREATE TABLE owed (run_id TEXT REFERENCES runs(run_id) DEFERRABLE INITIALLY DEFERRED)"
        )
        db.execute(
            "CREATE TRIGGER fail AFTER INSERT ON events WHEN json_extract(NEW.event_json,"
            " '$.payload.turn') = 1 BEGIN INSERT INTO owed VALUES ('no such run'); END"
        )


def test_a_failed_commit_loses_only_its_own_event(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    fail_the_second_commit(tmp_path / "e.db")
    writer = _TelemetryWriter(tmp_path / "e.db", "run")
    emit(writer, 0, 1, 2, 3)
    bounded(writer.close)
    assert stored(tmp_path / "e.db") == [0, 2, 3]
    (message,) = losses(caplog)
    assert "1 of 4 events not stored" in message


class CommitFault:
    """A connection whose second COMMIT reports an error. ``how`` is what really happened."""

    def __init__(self, real: sqlite3.Connection, how: str) -> None:
        self.real, self.how, self.commits = real, how, 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self.real, name)

    def execute(self, sql: str, *args: Any) -> Any:
        self.commits += sql == "COMMIT"
        if sql == "COMMIT" and self.commits == 2:
            if self.how in ("rolled back", "landed"):
                self.real.execute("ROLLBACK" if self.how == "rolled back" else "COMMIT")
            raise sqlite3.OperationalError("disk I/O error")
        if sql == "ROLLBACK" and self.how.startswith("stuck"):
            raise sqlite3.OperationalError("no rollback")
        return self.real.execute(sql, *args)

    def close(self) -> None:
        self.real.close()
        if self.how == "stuck, close fails":
            raise sqlite3.OperationalError("no close")


@pytest.mark.parametrize(
    ("how", "expected"),
    [
        ("open", [0, 2]),
        ("rolled back", [0, 2]),
        ("landed", [0, 1, 2]),  # Not appended a second time.
        ("stuck", [0]),
        ("stuck, close fails", [0]),
    ],
)
def test_store_after_a_failed_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str, expected: list[int]
) -> None:
    def append(turn: int) -> None:
        store.append("run", kind="llm.turn", tick=0, ts_ms=0, payload={"turn": turn})

    with TelemetryStore(tmp_path / "e.db") as store:
        fault = CommitFault(store._conn, how)
        monkeypatch.setattr(store, "_conn", fault)
        append(0)
        with pytest.raises(sqlite3.OperationalError, match="disk I/O error"):
            append(1)
        if how.startswith("stuck"):
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                append(2)
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                store.count_events("run")  # Must not show rows that were never committed.
        else:
            append(2)
    assert stored(tmp_path / "e.db") == expected


def test_a_failed_append_leaves_the_transaction_of_an_import_alone(tmp_path: Path) -> None:
    fields: dict[str, Any] = {"kind": "llm.turn", "tick": 0, "ts_ms": 0}
    with TelemetryStore(tmp_path / "e.db") as store:
        with store.atomic_import("run", SourceRuntime.SYNTHETIC, None):
            store.append("run", payload={"turn": 0}, **fields)
            with pytest.raises(CanonicalizationError):
                store.append("run", payload={"turn": object()}, **fields)
            assert store._conn.in_transaction
            store.append("run", payload={"turn": 1}, **fields)
        with (
            pytest.raises(OSError, match="stop"),
            store.atomic_import("other", SourceRuntime.SYNTHETIC, None),
        ):
            store.append("other", payload={"turn": 0}, **fields)
            raise OSError("stop")
        assert store.run_ids() == ("run",)
    assert stored(tmp_path / "e.db") == [0, 1]
