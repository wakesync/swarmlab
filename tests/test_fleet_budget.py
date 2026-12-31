"""P2-BUG-01: real SQLite and process exits, no provider or worker traffic."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import re
import shutil
import sqlite3
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock

import pytest

from swarmlab.cluster import fleet_budget, fleet_runner
from swarmlab.cluster.fleet_board import FleetBoardConfig
from swarmlab.cluster.fleet_budget import FleetBudgetError
from swarmlab.cluster.fleet_runner import FleetRunner
from swarmlab.contracts.board import BoardValidationError
from swarmlab.contracts.ed25519 import keypair_from_seed
from swarmlab.contracts.ledger_db import SnapshotLockTimeoutError, transaction
from swarmlab.harness.live_agent import BudgetMeter
from test_gateway_lease import WORKER_TOKEN, fake_pool, fleet_config
from test_ledger_transactions import Hooked
from test_referee_cost import _body, _client
from test_run1_staging import _fleet_args

FORK = mp.get_context("fork")


def _exit_at(target: Callable[[], None], code: int) -> None:
    proc = FORK.Process(target=target)
    proc.start()
    proc.join(10)
    if proc.is_alive():
        proc.kill()
        proc.join()
    assert proc.exitcode == code


def _record(root: Path) -> Path:
    (path,) = root.glob("*.fleet-budget-*.sqlite3")
    return path


@pytest.mark.parametrize("board", [False, True])
def test_restart_after_exit(tmp_path: Path, board: bool) -> None:
    config = fleet_config(
        tmp_path,
        None,
        board=FleetBoardConfig(db_path=tmp_path / "board.db", keypair=keypair_from_seed(bytes(32)))
        if board
        else None,
    )

    def first() -> None:
        runner = FleetRunner(config)
        runner._board_start()
        child = BudgetMeter(1, parent=runner.budget)
        assert child.reserve(0.8)
        child.settle(0.8, 0.75)
        os._exit(73)

    _exit_at(first, 73)
    second = FleetRunner(config)
    second._board_start()
    try:
        assert second.budget.spent_usd == 0.75
        assert not second.budget.reserve(0.5)
        assert second.budget.reserve(0.25)
    finally:
        second._board_stop()
    assert FleetRunner(replace(config, board=None)).budget.spent_usd == 1
    assert FleetRunner(replace(config, run_id="other")).budget.spent_usd == 0


def _hook(patch: pytest.MonkeyPatch, hook: Callable[[str, str], None]) -> None:
    connect = sqlite3.connect

    def hooked(*args: Any, **kwargs: Any) -> Hooked:
        return Hooked(connect(*args, **kwargs), hook)

    patch.setattr(sqlite3, "connect", hooked)


@pytest.mark.parametrize("operation", ["reserve", "settle", "release", "hold", "overrun"])
@pytest.mark.parametrize("edge", ["before", "after"])
def test_crash_edges(tmp_path: Path, operation: str, edge: str) -> None:
    # Every statement boundary, including both sides of COMMIT. Hold has
    # no SQL: its durable outcome is already present before the method runs.
    for step in range(1, 20):
        config = fleet_config(tmp_path / str(step), None)

        def crash(config: Any = config, step: int = step) -> None:
            meter = FleetRunner(config)._budget
            meter.take_over()
            if operation != "reserve":
                assert meter.reserve(0.75)
            count = 0

            def stop(when: str, sql: str) -> None:
                nonlocal count
                if when == edge:
                    count += 1
                    if step == count:
                        os._exit(74 if sql == "COMMIT" and edge == "after" else 73)

            with pytest.MonkeyPatch.context() as patch:
                _hook(patch, stop)
                stop("before", "call")
                if operation == "reserve":
                    assert meter.reserve(0.75)
                elif operation == "settle":
                    meter.settle(0.75, 0.25)
                elif operation == "release":
                    meter.release(0.75)
                elif operation == "hold":
                    meter.hold(0.75)
                else:
                    meter.settle(0.75, 0.875)
                os._exit(75)

        proc = FORK.Process(target=crash)
        proc.start()
        proc.join(10)
        assert proc.exitcode in (73, 74, 75)
        committed = proc.exitcode != 73
        expected = (
            {"reserve": 0.75, "settle": 0.25, "release": 0, "hold": 0.75, "overrun": 0.875}[
                operation
            ]
            if committed
            else (0 if operation == "reserve" else 0.75)
        )
        recovered = FleetRunner(config).budget
        assert recovered.spent_usd == expected
        assert recovered.held_usd == (0.75 if expected == 0.75 else 0)
        assert recovered.reserved_usd == 0
        assert recovered.overrun_usd == (0.125 if expected == 0.875 else 0)
        assert recovered.reserve(0.125) == (expected != 0.875)
        if proc.exitcode == 75:
            break
    else:
        pytest.fail("crash sweep never completed")


def test_unwritable_reservation_never_sends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    meter = FleetRunner(fleet_config(tmp_path, None)).budget
    sent: list[object] = []

    def refuse(when: str, sql: str) -> None:
        if when == "before" and sql == "COMMIT":
            raise sqlite3.OperationalError("disk full")

    def send(request: object) -> Any:
        sent.append(request)
        pytest.fail("sent without a committed reservation")

    client = _client("stub", send)
    _hook(monkeypatch, refuse)
    with pytest.raises(FleetBudgetError, match="budget"):
        client.complete([{"role": "user", "content": "stub"}], budget=BudgetMeter(1, parent=meter))
    assert not sent and meter.reserved_usd == 0


def test_overrun_stops_even_with_higher_cap(tmp_path: Path) -> None:
    config = fleet_config(tmp_path, None)
    meter = FleetRunner(config).budget
    assert meter.reserve(0.125)
    meter.settle(0.125, 0.25)
    resumed = FleetRunner(replace(config, max_budget_usd=10), pool=fake_pool())
    assert resumed.budget.exhausted and not resumed.budget.reserve(0.01)
    summary = resumed.run()
    assert summary.episodes_started == 0 and summary.stop_reason == "cluster budget overrun"
    assert cast(dict[str, object], resumed.status()["budget"])["overrun_usd"] == 0.125


def test_cap_changes_and_live_ownership(tmp_path: Path) -> None:
    config = fleet_config(tmp_path, None)
    one = FleetRunner(config).budget
    assert one.reserve(0.8)
    two = FleetRunner(replace(config, max_budget_usd=0.6))._budget
    two.take_over()
    assert two.spent_usd == 0.8 and two.held_calls == 1 and two.exhausted
    assert not one.reserve(0.01)
    with pytest.raises(FleetBudgetError):
        two.release(0.8)
    one.settle(0.8, 0.5)
    assert two.remaining_usd == 0.1
    assert not two.reserve(0.10001) and two.reserve(0.1)
    two.release(0.1)
    with pytest.raises(FleetBudgetError):
        two.release(0.1)
    three = FleetRunner(replace(config, max_budget_usd=2)).budget
    assert not three.reserve(1.51) and three.reserve(1.5)
    three.settle(1.5, float("nan"))
    assert three.held_usd == 1.5 and three.spent_usd == 2


def test_threads(tmp_path: Path) -> None:
    meter = FleetRunner(fleet_config(tmp_path, None)).budget
    start = threading.Barrier(12, timeout=5)

    def reserve(_: int) -> bool:
        start.wait()
        return meter.reserve(0.1)

    with ThreadPoolExecutor(12) as pool:
        assert sum(pool.map(reserve, range(12))) == 10
    assert meter.reserved_usd == 1 and meter.spent_usd == 0


def test_processes(tmp_path: Path) -> None:
    config = fleet_config(tmp_path, None)
    start = FORK.Barrier(2, timeout=5)

    def reserve() -> None:
        meter = FleetRunner(config).budget
        start.wait()
        admitted = meter.reserve(0.6)
        start.wait()
        os._exit(73 + int(admitted))

    procs = [FORK.Process(target=reserve) for _ in range(2)]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(10)
    assert {proc.exitcode for proc in procs} == {73, 74}
    assert FleetRunner(config).budget.spent_usd == 0.6


@pytest.mark.parametrize(
    "fault", ["missing", "damaged", "foreign", "row", "amount", "identity", "nonascii", "nontext"]
)
def test_record_integrity(tmp_path: Path, fault: str) -> None:
    config = fleet_config(tmp_path, None)
    meter = FleetRunner(config).budget
    assert meter.reserve(0.75)
    path = _record(config.ledger_root)
    if fault == "missing":
        path.unlink()
    elif fault == "damaged":
        path.write_bytes(b"broken")
    elif fault == "foreign":
        other = fleet_config(tmp_path / "other", None)
        FleetRunner(other)
        shutil.copyfile(_record(other.ledger_root), path)
    elif fault == "nontext":
        # STRICT rejects non-text digests on write. Simulate a rebuilt table
        # whose digest column no longer enforces that constraint.
        with closing(sqlite3.connect(path, isolation_level=None)) as db:
            db.execute("ALTER TABLE budget RENAME TO original")
            db.execute("CREATE TABLE budget AS SELECT id, body, 42 AS digest FROM original")
            assert db.execute("SELECT typeof(digest) FROM budget").fetchone() == ("integer",)
        with pytest.raises(FleetBudgetError, match="budget"):
            _ = meter.spent_usd
    elif fault == "nonascii":
        with closing(sqlite3.connect(path, isolation_level=None)) as db:
            db.execute("UPDATE budget SET digest=?", ("\u00e9",))
    elif fault == "identity":
        with transaction(config.ledger_root, write=True) as db:
            db.execute("DELETE FROM meta WHERE key LIKE 'fleet-budget-v1:%'")
    else:
        with closing(sqlite3.connect(path, isolation_level=None)) as db:
            db.execute(
                "DELETE FROM budget" if fault == "row" else "UPDATE budget SET body='1 0 0 0 0'"
            )
    with pytest.raises(FleetBudgetError, match="budget"):
        FleetRunner(config)
    if fault != "identity":
        with pytest.raises(FleetBudgetError, match="budget"):
            meter.reserve(0.1)


@pytest.mark.parametrize("source", ["board", "telemetry"])
def test_preexisting_run_without_budget(tmp_path: Path, source: str) -> None:
    db_path = tmp_path / "evidence.db"
    with closing(sqlite3.connect(db_path, isolation_level=None)) as db:
        if source == "board":
            board = FleetBoardConfig(db_path=db_path, keypair=keypair_from_seed(bytes(32)))
            db.execute(
                "CREATE TABLE board_meta AS SELECT ? AS run_id, ? AS pubkey_hex",
                ("gw-run", board.keypair.public_key_hex),
            )
            config = fleet_config(tmp_path, None, board=board)
        else:
            db.execute("CREATE TABLE runs AS SELECT ? AS run_id", ("gw-run",))
            config = fleet_config(tmp_path, None, telemetry_db=db_path)
    with pytest.raises(FleetBudgetError, match="budget"):
        FleetRunner(config)


@pytest.mark.parametrize("edge", ["before", "after"])
def test_uncertain_refund(tmp_path: Path, edge: str) -> None:
    config = fleet_config(tmp_path, None)
    meter = FleetRunner(config).budget
    assert meter.reserve(0.75)

    def fail(when: str, sql: str) -> None:
        if when == edge and sql == "COMMIT":
            raise sqlite3.OperationalError("uncertain commit")

    with pytest.MonkeyPatch.context() as patch:
        _hook(patch, fail)
        with pytest.raises(FleetBudgetError):
            meter.release(0.75)
    with pytest.raises(FleetBudgetError):
        meter.release(0.75)
    assert FleetRunner(config).budget.spent_usd == (0.75 if edge == "before" else 0)


def test_meter_guards(tmp_path: Path) -> None:
    config = fleet_config(tmp_path, None)
    meter = FleetRunner(config).budget
    with pytest.raises(ValueError, match="non-negative"):
        meter.reserve(-0.1)
    assert meter.reserve(0.3) and meter.remaining_usd == 0.7
    meter.settle(0.3, 0.1)
    assert meter.held_calls == 0
    for value in (float("inf"), -1.0):
        assert meter.reserve(0.2)
        meter.settle(0.2, value)
    assert meter.held_calls == 2 and meter.held_usd == 0.4
    assert FleetRunner(config).budget.spent_usd == 0.5

    def inherited() -> None:
        with pytest.raises(FleetBudgetError, match="fork"):
            meter.reserve(0.1)
        os._exit(73)

    _exit_at(inherited, 73)


def test_storage_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = fleet_config(tmp_path, None)
    meter = FleetRunner(config).budget
    sql: list[str] = []
    _hook(monkeypatch, lambda when, statement: sql.append(statement) if when == "before" else None)
    assert meter.reserve(0.3)
    assert sql.index("PRAGMA synchronous=EXTRA") < sql.index("BEGIN IMMEDIATE")
    path = _record(config.ledger_root)
    other = path.rename(tmp_path / "other.db")
    path.symlink_to(other)
    with pytest.raises(FleetBudgetError, match="symlink"):
        meter.reserve(0.1)
    path.unlink()
    other.rename(path)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    with pytest.raises(FleetBudgetError, match="journal mode"):
        meter.reserve(0.1)


def test_board_key_before_cap_change(tmp_path: Path) -> None:
    board = FleetBoardConfig(db_path=tmp_path / "board.db", keypair=keypair_from_seed(bytes(32)))
    config = fleet_config(tmp_path, None, board=board)
    first = FleetRunner(config)
    first._board_start()
    first._board_stop()
    with pytest.raises(BoardValidationError, match="pubkey"):
        FleetRunner(
            replace(
                config,
                board=replace(board, keypair=keypair_from_seed(bytes([1]) * 32)),
                max_budget_usd=2,
            )
        )
    assert first.budget.cap_usd == 1


@pytest.mark.parametrize("board", [True, False])
def test_same_second(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, board: bool) -> None:
    monkeypatch.setenv("SWARMLAB_WORKER_TOKEN", WORKER_TOKEN)
    args = _fleet_args(tmp_path, *(["--board-db", str(tmp_path / "board.db")] if board else []))
    stamp = "fleet-20200101t000000z" if board else "fleet-20200101T000000Z"
    clock = Mock()
    clock.now.return_value.strftime.return_value = stamp
    monkeypatch.setattr(fleet_runner, "datetime", clock)
    configs = [
        fleet_runner.config_from_args(fleet_runner.build_parser().parse_args(args))
        for _ in range(2)
    ]
    assert configs[0].run_id != configs[1].run_id
    assert all(re.fullmatch(stamp + r"-[0-9a-f]{8}", cfg.run_id) for cfg in configs)
    monkeypatch.undo()
    assert all(FleetRunner(cfg).budget.reserve(0.6) for cfg in configs)


@pytest.mark.parametrize("source", ["status", "snapshot", "journal"])
def test_legacy_files(tmp_path: Path, source: str) -> None:
    status = tmp_path / "status.json"
    journals = tmp_path / "journals"
    journals.mkdir()
    config = fleet_config(tmp_path, None, status_path=status, journal_dir=journals, run_id="gw.run")
    if source == "journal":
        (journals / "gw.run-deadbeef-000000.jsonl").touch()
    else:
        path = status if source == "status" else tmp_path / "status.json.runs" / "deadbeef.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({"run_id": "gw.run"}))
    with pytest.raises(
        FleetBudgetError, match=r"older run.*fleet-budget-.*\.sqlite3.*new --run-id"
    ):
        FleetRunner(config)
    for run_id in ("gw", "gw-run", "gw.run-other"):
        fresh = replace(config, run_id=run_id)
        first = FleetRunner(fresh)
        first.write_status()
        (journals / f"{run_id}-{first.generation}-000000.jsonl").touch()
        assert first.budget.reserve(0.1)
        assert FleetRunner(fresh).budget.spent_usd == 0.1


def test_orphan_and_loss(tmp_path: Path) -> None:
    config = fleet_config(tmp_path, None)

    def incomplete() -> None:
        def crash(when: str, sql: str) -> None:
            if when == "after" and sql.startswith("INSERT OR REPLACE INTO budget"):
                os._exit(73)

        with pytest.MonkeyPatch.context() as patch:
            _hook(patch, crash)
            FleetRunner(config)

    _exit_at(incomplete, 73)
    # A remnant from enrollment is more specific than legacy run evidence.
    status = tmp_path / "status.json"
    status.write_text(json.dumps({"run_id": config.run_id}))
    with pytest.raises(
        FleetBudgetError, match=r"unfinished enrollment.*fleet-budget-.*new --run-id"
    ):
        FleetRunner(replace(config, status_path=status))
    other = fleet_config(tmp_path / "second", None)
    FleetRunner(other)
    _record(other.ledger_root).unlink()
    with pytest.raises(FleetBudgetError, match=r"lost .*fleet-budget-.*new --run-id"):
        FleetRunner(other)


def test_exclusive_create(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = fleet_config(tmp_path, None)
    touch = Path.touch

    def race(path: Path, mode: int = 0o666, exist_ok: bool = True) -> None:
        if ".fleet-budget-" in path.name:
            touch(path)
        touch(path, mode, exist_ok)

    monkeypatch.setattr(Path, "touch", race)
    with pytest.raises(FleetBudgetError, match="unfinished enrollment"):
        FleetRunner(config)


def test_free_zero_cap(tmp_path: Path) -> None:
    runner = FleetRunner(fleet_config(tmp_path, None, max_budget_usd=0), pool=fake_pool())
    assert not runner.budget.reserve(0.01)
    assert runner.budget.reserve(0)
    runner.budget.settle(0, 0)
    assert runner.run().episodes_finished == 1


def test_busy_start_and_reserve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = fleet_config(tmp_path, None)
    meter = FleetRunner(config).budget
    assert fleet_budget.STARTUP_LOCK_TIMEOUT_S > 5
    monkeypatch.setattr(fleet_budget, "STARTUP_LOCK_TIMEOUT_S", 0.02)
    monkeypatch.setattr(fleet_runner, "config_from_args", Mock(return_value=config))
    with closing(sqlite3.connect(_record(config.ledger_root))) as db:
        db.execute("BEGIN EXCLUSIVE")
        assert fleet_runner.main(_fleet_args(tmp_path)) == 0
        out, err = capsys.readouterr()
        assert "retry later" in err and "snapshot_lock_timeout" in out
        with pytest.raises(SnapshotLockTimeoutError):
            _client("stub", lambda _: pytest.fail("sent without admission")).complete(
                [{"role": "user", "content": "stub"}], budget=meter
            )
    assert meter.remaining_usd == 1


def test_busy_settle_keeps_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    config = fleet_config(tmp_path, None)
    meter = FleetRunner(config).budget
    monkeypatch.setattr(fleet_budget, "STARTUP_LOCK_TIMEOUT_S", 0.02)
    with closing(sqlite3.connect(_record(config.ledger_root))) as db:

        def send(_: object) -> Any:
            db.execute("BEGIN EXCLUSIVE")
            return _body({"content": "answer"}, 0.0001)

        reply = _client("stub", send).complete([{"role": "user", "content": "stub"}], budget=meter)
        assert reply.content == "answer"
    assert "retaining full ceiling" in caplog.text
    assert meter.held_calls == 1 and meter.spent_usd == meter.held_usd > 0.0001
    assert FleetRunner(config).budget.spent_usd == meter.spent_usd


def test_busy_read_after_episode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    runner = FleetRunner(fleet_config(tmp_path, None, episodes=3), pool=fake_pool())

    def busy(when: str, sql: str) -> None:
        nonlocal fired
        if (
            not fired
            and when == "before"
            and sql.startswith("SELECT body,digest")
            and runner.summary.episodes_started
        ):
            fired = True
            raise sqlite3.OperationalError("database is locked")

    fired = False
    _hook(monkeypatch, busy)
    summary = runner.run()
    assert fired and "Budget stop check skipped" in caplog.text
    assert summary.episodes_finished == 3 and not summary.slot_failures


def test_busy_ticker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "status.json"
    runner = FleetRunner(fleet_config(tmp_path, None, status_path=path), pool=fake_pool())

    # The first tick reads the epoch before attempting the status snapshot.
    def busy(when: str, sql: str) -> None:
        nonlocal fired
        if fired < 2 and when == "before" and sql.startswith("SELECT body,digest"):
            fired += 1
            raise sqlite3.OperationalError("database table is locked")

    fired = 0
    _hook(monkeypatch, busy)
    stop = Mock()
    stop.wait.side_effect = [False, False, True]
    runner._status_ticker(stop)
    assert fired == 2 and "Budget stop check skipped" in caplog.text
    assert "Status snapshot skipped" in caplog.text
    assert json.loads(path.read_text())["run_id"] == "gw-run"


@pytest.mark.parametrize("failure", ["locked", "before", "after"])
def test_unconfirmed_overrun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, failure: str
) -> None:
    config = fleet_config(tmp_path, None)
    runner = FleetRunner(config, pool=fake_pool())
    meter = runner._budget
    assert meter.reserve(0.1) and meter.reserve(0.02)
    monkeypatch.setattr(fleet_budget, "STARTUP_LOCK_TIMEOUT_S", 0.02)
    monkeypatch.setattr(fleet_budget, "_READ_TIMEOUT_S", 0.02)
    attempts = 0

    def interrupt(when: str, sql: str) -> None:
        nonlocal attempts
        if sql == "COMMIT" and when == failure:
            attempts += 1
            raise sqlite3.OperationalError("commit outcome unknown")

    with closing(sqlite3.connect(_record(config.ledger_root))) as blocker:
        if failure == "locked":
            blocker.execute("BEGIN EXCLUSIVE")
        with pytest.MonkeyPatch.context() as patch:
            _hook(patch, interrupt)
            meter.settle(0.1, 0.9)
        assert attempts == int(failure != "locked")
        if failure != "locked":
            blocker.execute("BEGIN EXCLUSIVE")
        assert meter.status()["overrun_usd"] == 0.8 and meter.spent_usd == 0.9
        assert meter.stop_reason(starting=False) == "cluster budget overrun"
        assert meter.exhausted and not meter.reserve(0.01)
    assert any(r.levelname == "ERROR" and "0.8 USD" in r.getMessage() for r in caplog.records)
    assert not meter.reserve(0.01)
    with pytest.raises(FleetBudgetError):
        meter.settle(0.1, 0.9)
    # An unrelated live call finishing cannot clear or duplicate the excess.
    meter.settle(0.02, 0.01)
    assert meter.spent_usd == 0.91 and meter.overrun_usd == 0.8
    assert not meter.reserve(0.01)
    summary = runner.run()
    assert summary.stop_reason == "cluster budget overrun" and not summary.episodes_started
    recovered = FleetRunner(config).budget
    assert recovered.overrun_usd == (0.8 if failure == "after" else 0)
    assert recovered.spent_usd == (0.91 if failure == "after" else 0.11)


def test_overrun_aborts_three_episodes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(fleet_budget, "STARTUP_LOCK_TIMEOUT_S", 0.03)
    monkeypatch.setattr(fleet_budget, "_READ_TIMEOUT_S", 0.03)
    sent: list[object] = []

    def send(request: object) -> Any:
        sent.append(request)
        blocker.execute("BEGIN EXCLUSIVE")
        return _body(
            {
                "content": None,
                "tool_calls": [
                    {
                        "id": "done",
                        "type": "function",
                        "function": {"name": "finish", "arguments": '{"summary":"done"}'},
                    }
                ],
            },
            0.9,
        )

    config = fleet_config(
        tmp_path, None, episodes=3, llm_factory=Mock(return_value=_client("stub", send))
    )
    runner = FleetRunner(config, pool=fake_pool())
    monkeypatch.setattr(fleet_runner, "config_from_args", Mock(return_value=config))
    monkeypatch.setattr(fleet_runner, "FleetRunner", Mock(return_value=runner))
    with closing(sqlite3.connect(_record(config.ledger_root), check_same_thread=False)) as blocker:
        assert fleet_runner.main(_fleet_args(tmp_path)) == 1
    summary = json.loads(capsys.readouterr().out)
    assert summary["stop_reason"] == "cluster budget overrun"
    assert len(sent) == summary["episodes_started"] == summary["episodes_finished"] == 1
    assert summary["cost_usd"] == 0.9 and not summary["errors"]


@pytest.mark.parametrize(
    "text", ["", '{"run_id":', '{"run_id":[]}'], ids=["empty", "partial", "deep"]
)
def test_bad_status_guidance(tmp_path: Path, text: str, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "broken.json"
    path.write_text(text)
    config = fleet_config(tmp_path, None, status_path=path)
    if text.endswith("}"):
        # Decoder depth limits differ across Python builds.
        monkeypatch.setattr(fleet_budget, "json", Mock(loads=Mock(side_effect=RecursionError)))
    with pytest.raises(FleetBudgetError, match=r"broken.json.*move.*--status-path"):
        FleetRunner(config)
    assert FleetRunner(replace(config, status_path=tmp_path / "other.json")).budget.spent_usd == 0


def test_read_deadline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = fleet_config(tmp_path, None)
    meter = FleetRunner(config)._budget
    meter.take_over()
    assert fleet_budget._READ_TIMEOUT_S == 2 and fleet_budget.STARTUP_LOCK_TIMEOUT_S == 60
    real = sqlite3.connect
    timeouts: list[float] = []

    def observe(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        timeouts.append(kwargs["timeout"])
        return real(*args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", observe)
    meter.status(required=False)
    meter.stop_reason(starting=False, required=False)
    meter.stop_reason(starting=True, required=True)
    assert meter.reserve(0.1)
    meter.settle(0.1, 0.01)
    assert len(timeouts) == 5
    assert all(0 < t <= 2 for t in timeouts[:2])
    assert all(59 < t <= 60 for t in timeouts[2:])

    # Force all readers to contend for one mutex and one locked file. They
    # share a time horizon, rather than multiplying the writer's wait by six.
    monkeypatch.setattr(fleet_budget, "_READ_TIMEOUT_S", 0.2)
    monkeypatch.setattr(fleet_budget, "STARTUP_LOCK_TIMEOUT_S", 2.0)
    start = threading.Barrier(7, timeout=5)
    reading = threading.Event()
    writer = threading.Event()

    def read() -> None:
        start.wait()
        try:
            meter.status(required=False)
        except SnapshotLockTimeoutError:
            return
        assert writer.is_set()  # The lock was released only once the writer got through.

    with ThreadPoolExecutor(7) as pool, closing(real(_record(config.ledger_root))) as db:
        db.execute("BEGIN EXCLUSIVE")

        def notify(*args: Any, **kwargs: Any) -> sqlite3.Connection:
            if kwargs["timeout"] == 2:
                writer.set()
            else:
                reading.set()
            return observe(*args, **kwargs)

        monkeypatch.setattr(sqlite3, "connect", notify)
        reads = [pool.submit(read) for _ in range(6)]
        start.wait()
        assert reading.wait(1)
        admission = pool.submit(meter.reserve, 0.1)
        assert writer.wait(0.8)
        db.rollback()
        assert admission.result(timeout=2)
        for job in reads:
            job.result(timeout=1)
    meter.settle(0.1, 0.05)
    assert meter.spent_usd == 0.06


def _delay_budget_read(
    patch: pytest.MonkeyPatch,
    path: Path,
    when: Callable[[], bool],
) -> list[threading.Timer]:
    """Hold a real exclusive lock longer than the short deadline on exactly one open."""
    patch.setattr(fleet_budget, "_READ_TIMEOUT_S", 0.02)
    patch.setattr(fleet_budget, "STARTUP_LOCK_TIMEOUT_S", 2.0)
    connect = sqlite3.connect
    timers: list[threading.Timer] = []

    def delay(database: str, **kwargs: Any) -> sqlite3.Connection:
        if not timers and path.name in str(database) and when():
            blocker = connect(path, check_same_thread=False)
            blocker.execute("BEGIN EXCLUSIVE")
            timer = threading.Timer(0.15, blocker.close)
            timers.append(timer)
            timer.start()
        return connect(database, **kwargs)

    patch.setattr(sqlite3, "connect", delay)
    return timers


def test_refinement_waits_for_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from swarmlab.contracts.harness_policy import HarnessPolicy
    from test_harness_policy_live_wiring import PolicyAwareClient, _agent
    from test_two_stage_witness import _tool_turn

    config = fleet_config(tmp_path, None)
    runner = FleetRunner(config)
    client = PolicyAwareClient([_tool_turn("finish", {"summary": "pass"})])
    agent = _agent(
        tmp_path / "episode",
        client,
        policy=HarnessPolicy(
            continue_after_pass=True, refinement_turns=1, max_turns=4, turn0_brief_enabled=False
        ),
    )
    agent.budget._parent = runner.budget
    timers = _delay_budget_read(monkeypatch, _record(config.ledger_root), lambda: client.calls > 0)
    outcome = agent.run()
    assert timers and outcome.status == "submitted" and outcome.attempt is not None
    assert outcome.refinement_turns_used == 1 and outcome.turns == 2


@pytest.mark.parametrize("uncertain", [False, True])
def test_last_episode_overrun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, uncertain: bool
) -> None:
    config = fleet_config(tmp_path, None)
    runner = FleetRunner(config, pool=fake_pool())
    meter = runner._budget
    original = meter.stop_reason
    skipped = False

    def check(*, starting: bool, **kwargs: Any) -> str | None:
        nonlocal skipped
        if not starting and not skipped:
            assert runner.summary.episodes_finished == 1
            assert meter.reserve(0.1)

            def fail(when: str, sql: str) -> None:
                if uncertain and when == "before" and sql == "COMMIT":
                    raise sqlite3.OperationalError("database is locked")

            with pytest.MonkeyPatch.context() as patch:
                _hook(patch, fail)
                meter.settle(0.1, 0.9)
            skipped = True
            raise SnapshotLockTimeoutError("skip the last periodic check")
        return original(starting=starting, **kwargs)

    monkeypatch.setattr(meter, "stop_reason", check)
    fallback = Mock(wraps=runner._end_reason)
    monkeypatch.setattr(runner, "_end_reason", fallback)
    summary = runner.run()
    fallback.assert_not_called()
    assert skipped and summary.stop_reason == "cluster budget overrun"
    assert summary.episodes_finished == 1 and meter.overrun_usd == 0.8


def test_required_final_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "status.json"
    config = fleet_config(tmp_path, None, status_path=path)
    runner = FleetRunner(config, pool=fake_pool())
    timers = _delay_budget_read(
        monkeypatch, _record(config.ledger_root), lambda: runner._phase == "stopped"
    )
    summary = runner.run()
    assert timers and summary.stop_reason == "episodes complete"
    assert json.loads(path.read_text())["summary"]["stop_reason"] == "episodes complete"


@pytest.mark.parametrize("phase", ["draining_normal", "stopped"])
def test_final_timeout_is_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], phase: str
) -> None:
    # Isolate the stop read: a second timeout in write_status must not mask its loss.
    status_path = tmp_path / "status.json" if phase == "stopped" else None
    config = fleet_config(
        tmp_path, None, status_path=status_path, telemetry_db=tmp_path / "events.db"
    )
    runner = FleetRunner(config, pool=fake_pool())
    timers = _delay_budget_read(
        monkeypatch, _record(config.ledger_root), lambda: runner._phase == phase
    )
    monkeypatch.setattr(fleet_budget, "STARTUP_LOCK_TIMEOUT_S", 0.06)
    monkeypatch.setattr(fleet_runner, "config_from_args", Mock(return_value=config))
    monkeypatch.setattr(fleet_runner, "FleetRunner", Mock(return_value=runner))
    assert fleet_runner.main(_fleet_args(tmp_path)) == 1
    assert timers
    timers[0].join(1)
    summary = json.loads(capsys.readouterr().out)
    assert summary["stop_reason"] == "final budget snapshot unavailable"
    assert runner.summary.infrastructure_error == "snapshot_lock_timeout"
    from swarmlab.telemetry.store import TelemetryStore

    with TelemetryStore(tmp_path / "events.db") as telemetry:
        terminal = list(telemetry.iter_events(config.run_id))[-1].payload
    assert terminal["phase"] == "finished"
    assert cast(dict[str, object], terminal["summary"])["stop_reason"] == summary["stop_reason"]


def test_exhausted_does_not_serialize_writers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    meter = FleetRunner(fleet_config(tmp_path, None))._budget
    assert meter.reserve(1)
    reading = threading.Event()
    release = threading.Event()

    # Hold the completed read just before it returns. A concurrent settlement
    # must be able to land and the reader must discard its old snapshot.
    def pause(when: str, sql: str) -> None:
        if when == "after" and sql == "COMMIT" and not reading.is_set():
            reading.set()
            assert release.wait(5)

    _hook(monkeypatch, pause)
    with ThreadPoolExecutor(3) as pool:
        check = pool.submit(lambda: meter.exhausted)
        try:
            assert reading.wait(2)
            pool.submit(meter.settle, 1, 0.2).result(timeout=2)
            status = pool.submit(meter.status, required=False).result(timeout=2)
            assert status["spent_usd"] == 0.2 and status["held_calls"] == 0
        finally:
            release.set()
        assert not check.result(timeout=2)


# Independent end-of-run oracle. A worker failure propagates after cleanup, unless
# a budget reason outranks it. Jail failures use the CLI's stderr-only path.
_COMPLETE = "episodes complete"
_EMPTY = "cluster budget exhausted"
_REFUSED = "budget exhausted before first call"
_OPERATOR = "signal 15"
_JAIL = fleet_runner._JAIL_ERROR
_SLOT = "worker slot-00: RuntimeError"
_OVERRUN = "cluster budget overrun"
_TIMEOUT = "final budget snapshot unavailable"
_INVALID = "invalid final budget record"
_INITIAL = {
    "none": "",
    "exhausted": _EMPTY,
    "refused": _REFUSED,
    "operator": _OPERATOR,
    "jail": _JAIL,
    "slot": _SLOT,
}
# Columns: fine, exhausted, overrun, timeout, damaged.
_ENDINGS = {
    "none": (_COMPLETE, _EMPTY, _OVERRUN, _TIMEOUT, _INVALID),
    "exhausted": (_EMPTY, _EMPTY, _OVERRUN, _TIMEOUT, _INVALID),
    "refused": (_REFUSED, _REFUSED, _OVERRUN, _TIMEOUT, _INVALID),
    "operator": (_OPERATOR, _OPERATOR, _OVERRUN, _TIMEOUT, _INVALID),
    "jail": (_JAIL, _JAIL, _JAIL, _JAIL, _JAIL),
    "slot": (_SLOT, _SLOT, _OVERRUN, _TIMEOUT, _INVALID),
}
_STATES = ("fine", "exhausted", "overrun", "timeout", "damaged")


@pytest.mark.parametrize("prior", list(_ENDINGS))
@pytest.mark.parametrize("state", _STATES)
@pytest.mark.parametrize("publication", ["ok", "ledger", "shared"])
def test_endings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    prior: str,
    state: str,
    publication: str,
) -> None:
    from swarmlab.telemetry.store import TelemetryStore

    path = tmp_path / "status.json"
    events = tmp_path / "events.db"
    config = fleet_config(tmp_path, None, status_path=path, telemetry_db=events)
    runner = FleetRunner(config, pool=fake_pool())
    meter = runner.budget
    record = _record(config.ledger_root)
    own = tmp_path / "status.json.runs" / f"{runner.generation}.json"
    expected = _ENDINGS[prior][_STATES.index(state)]
    code = 2 if expected == _JAIL else int(expected in (_TIMEOUT, _INVALID, _OVERRUN))
    monkeypatch.setattr(fleet_runner, "config_from_args", Mock(return_value=config))
    monkeypatch.setattr(fleet_runner, "FleetRunner", Mock(return_value=runner))
    original = runner._replace_status

    def publish(target: Path, body: dict[str, object]) -> None:
        if target == path and publication == "shared" and runner._phase == "stopped":
            raise BlockingIOError("shared file locked")
        original(target, body)

    monkeypatch.setattr(runner, "_replace_status", publish)

    def drain(_: int) -> None:
        # Leave the call open across stop(), then bill it in the drain. The
        # runner still owns the executor, stop logic, telemetry and publication.
        assert runner._claim_episode("slot-00") == 0
        ceiling = 0.6 if state == "overrun" else 1.0
        assert meter.reserve(ceiling)
        if prior == "refused":
            assert not meter.reserve(0.6)
        if prior not in ("none", "slot"):
            runner.stop(_INITIAL[prior])
        meter.settle(ceiling, {"overrun": 0.9, "exhausted": 1.0}.get(state, 0.1))
        # Only shorten waits on locks injected after settlement, never startup.
        if state == "timeout":
            monkeypatch.setattr(fleet_budget, "STARTUP_LOCK_TIMEOUT_S", 0.03)
            locked_budget.execute("BEGIN EXCLUSIVE")
        elif state == "damaged":
            locked_budget.execute("DELETE FROM budget")
            locked_budget.commit()
        if publication == "ledger":
            monkeypatch.setattr(fleet_runner, "STARTUP_LOCK_TIMEOUT_S", 0.03)
            locked_ledger.execute("BEGIN IMMEDIATE")
        if prior == "slot":
            raise RuntimeError("dead slot")

    monkeypatch.setattr(runner, "_worker_loop", drain)
    with (
        closing(sqlite3.connect(record, check_same_thread=False)) as locked_budget,
        closing(
            sqlite3.connect(config.ledger_root / "ledger.sqlite3", check_same_thread=False)
        ) as locked_ledger,
    ):
        if expected == _SLOT:
            with pytest.raises(RuntimeError, match="dead slot"):
                fleet_runner.main(_fleet_args(tmp_path))
        else:
            assert fleet_runner.main(_fleet_args(tmp_path)) == code
    assert runner.summary.stop_reason == expected
    assert runner._phase == "stopped"
    if expected == _OVERRUN and _INITIAL[prior]:
        assert f"Final overrun replaces stop reason: {_INITIAL[prior]}" in caplog.text
    out, err = capsys.readouterr()
    with TelemetryStore(events) as store:
        terminal = [
            e.payload
            for e in store.iter_events(config.run_id)
            if e.payload.get("phase") == "finished"
        ]
    assert len(terminal) == 1
    summary = runner.summary.to_dict()
    assert terminal[0]["summary"] == summary
    if expected == _SLOT or code == 2:
        assert not out
        if code == 2:
            assert _JAIL in err
    else:
        assert json.loads(out) == summary
    # With no readable balance a terminal write is impossible; both paths
    # retain the initial nonterminal snapshot, independent of mirror faults.
    readable = state not in ("timeout", "damaged")
    assert json.loads(own.read_bytes())["summary"]["stop_reason"] == (expected if readable else "")
    assert json.loads(path.read_bytes())["summary"]["stop_reason"] == (
        expected if readable and publication == "ok" else ""
    )
    if readable:
        assert json.loads(own.read_bytes())["summary"] == summary
        if publication == "ok":
            assert json.loads(path.read_bytes())["summary"] == summary
            assert runner.summary.infrastructure_error is None
        else:
            assert runner.summary.infrastructure_error == "shared_status_unavailable"
            assert "Shared status update failed" in caplog.text
    else:
        assert runner.summary.infrastructure_error == (
            "invalid_budget_record" if state == "damaged" else "snapshot_lock_timeout"
        )


def test_damage_only_on_terminal_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from swarmlab.telemetry.store import TelemetryStore

    events = tmp_path / "events.db"
    config = fleet_config(tmp_path, None, status_path=tmp_path / "status.json", telemetry_db=events)
    runner = FleetRunner(config, pool=fake_pool())
    status = runner._budget.status

    def fail(*, required: bool) -> dict[str, float | int]:
        if required:
            raise FleetBudgetError("damaged record")
        return status(required=required)

    monkeypatch.setattr(runner._budget, "status", fail)
    monkeypatch.setattr(fleet_runner, "config_from_args", Mock(return_value=config))
    monkeypatch.setattr(fleet_runner, "FleetRunner", Mock(return_value=runner))
    assert fleet_runner.main(_fleet_args(tmp_path)) == 1
    summary = json.loads(capsys.readouterr().out)
    assert summary["stop_reason"] == _INVALID
    with TelemetryStore(events) as store:
        terminal = list(store.iter_events(config.run_id))[-1].payload
    assert terminal["phase"] == "finished" and terminal["summary"] == summary


@pytest.mark.parametrize(
    "stop", [_OPERATOR, _JAIL, _REFUSED], ids=["operator", "jail", "second-slot"]
)
def test_overrun_after_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], stop: str
) -> None:
    # The other slot's real episode meter refuses its first reservation.
    # The provider replies only after that refusal or an explicit stop.
    calls: list[object] = []

    def send(request: object) -> Any:
        calls.append(request)
        if stop != _REFUSED:
            runner.stop(stop)
        assert runner._stop.wait(5)
        assert runner.summary.stop_reason == stop
        return _body(
            {
                "content": None,
                "tool_calls": [
                    {
                        "id": "done",
                        "type": "function",
                        "function": {"name": "finish", "arguments": '{"summary":"done"}'},
                    }
                ],
            },
            0.9,
        )

    client = _client("stub", send)
    monkeypatch.setattr(client, "_reservation", Mock(return_value=0.6))
    n = 2 if stop == _REFUSED else 1
    config = fleet_config(
        tmp_path, None, episodes=n, concurrency=n, llm_factory=Mock(return_value=client)
    )
    runner = FleetRunner(config, pool=fake_pool())
    monkeypatch.setattr(fleet_runner, "config_from_args", Mock(return_value=config))
    monkeypatch.setattr(fleet_runner, "FleetRunner", Mock(return_value=runner))
    assert fleet_runner.main(_fleet_args(tmp_path)) == (2 if stop == _JAIL else 1)
    assert len(calls) == 1 and runner.budget.overrun_usd == 0.3
    assert runner.summary.stop_reason == (_JAIL if stop == _JAIL else _OVERRUN)
    if stop != _JAIL:
        assert json.loads(capsys.readouterr().out)["stop_reason"] == _OVERRUN


def test_one_serialized_read_after_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    meter = FleetRunner(fleet_config(tmp_path, None))._budget
    assert meter.reserve(0.5) and meter.reserve(0.4)
    first, second = threading.Event(), threading.Event()
    resume, finish = threading.Event(), threading.Event()
    reads: list[bool] = []

    def pause(when: str, sql: str) -> None:
        if when == "before" and sql == "BEGIN":
            reads.append(meter._mutex.locked())
            if len(reads) == 1:
                first.set()
                assert resume.wait(5)
            else:
                second.set()
                assert finish.wait(5)

    _hook(monkeypatch, pause)
    with ThreadPoolExecutor(2) as pool:
        check = pool.submit(meter.status, required=True)
        try:
            assert first.wait(2)
            pool.submit(meter.settle, 0.5, 0.25).result(timeout=2)
            resume.set()
            assert second.wait(2)
            waiting = pool.submit(meter.settle, 0.4, 0.2)
            assert reads == [False, True] and not waiting.done()
        finally:
            resume.set()
            finish.set()
        assert check.result(timeout=2)["spent_usd"] == 0.25
        waiting.result(timeout=2)
    assert len(reads) == 2
    assert meter.spent_usd == 0.45


def test_peer_overrun_during_final_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = fleet_config(tmp_path, None, status_path=tmp_path / "status.json")
    runner = FleetRunner(config, pool=fake_pool())
    peer = FleetRunner(config).budget
    assert peer.reserve(0.1)
    status = runner._budget.status

    def finish(*, required: bool) -> dict[str, float | int]:
        if required:
            peer.settle(0.1, 0.9)
        return status(required=required)

    monkeypatch.setattr(runner._budget, "status", finish)
    assert runner.run().stop_reason == _OVERRUN
    assert json.loads((tmp_path / "status.json").read_bytes())["summary"]["stop_reason"] == _OVERRUN


def test_board_resume_rejects_another_ledger(tmp_path: Path) -> None:
    board = FleetBoardConfig(db_path=tmp_path / "board.db", keypair=keypair_from_seed(bytes(32)))
    config = fleet_config(tmp_path, None, board=board)
    first = FleetRunner(config)
    first._board_start()
    try:
        assert first.budget.reserve(0.75)
        first.budget.settle(0.75, 0.75)
    finally:
        first._board_stop()
    with pytest.raises(FleetBudgetError, match="older run without a budget record or lost record"):
        FleetRunner(replace(config, ledger_root=tmp_path / "second" / "ledger"))
    assert not FleetRunner(config).budget.reserve(0.5)


def test_fallback_sees_unconfirmed_overrun(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    meter = FleetRunner(fleet_config(tmp_path, None))._budget
    assert meter.reserve(0.1)
    settling = failed = False

    def interrupt(when: str, sql: str) -> None:
        nonlocal settling, failed
        if sql != "COMMIT":
            return
        if when == "after" and not settling:
            # The optimistic read has landed but has not checked its revision.
            settling = True
            meter.settle(0.1, 0.9)
        elif when == "before" and settling and not failed:
            failed = True
            raise sqlite3.OperationalError("database is locked")

    _hook(monkeypatch, interrupt)
    status = meter.status(required=False)
    assert failed and status["overrun_usd"] == 0.8 and status["spent_usd"] == 0.9
    assert not meter.reserve(0.01)


@pytest.mark.parametrize("contended", [False, True], ids=["free", "held"])
def test_completed_read_at_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contended: bool
) -> None:
    meter = FleetRunner(fleet_config(tmp_path, None))._budget
    assert meter.reserve(0.75)
    meter.settle(0.75, 0.5)
    clock = Mock()
    clock.monotonic.return_value = 0.0
    monkeypatch.setattr(fleet_budget, "time", clock)

    # Record blocking attempts instead of sleeping if the deadline guard regresses.
    waits: list[float] = []
    mutex = meter._mutex

    def acquire(blocking: bool = True, timeout: float = -1.0) -> bool:
        if not blocking:
            return mutex.acquire(blocking=False)
        waits.append(timeout)
        return False

    monkeypatch.setattr(meter, "_mutex", Mock(acquire=acquire, release=mutex.release))

    def expire(when: str, sql: str) -> None:
        if when == "after" and sql == "COMMIT":
            clock.monotonic.return_value = fleet_budget._READ_TIMEOUT_S + 1
            if contended:
                assert meter._mutex.acquire(blocking=False)

    _hook(monkeypatch, expire)
    if contended:
        try:
            with pytest.raises(SnapshotLockTimeoutError, match="budget busy"):
                meter.status(required=False)
        finally:
            meter._mutex.release()
    else:
        assert meter.status(required=False)["spent_usd"] == 0.5
    assert clock.monotonic.return_value > fleet_budget._READ_TIMEOUT_S
    assert waits == []


def test_contended_read_waits_only_for_remaining_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    meter = FleetRunner(fleet_config(tmp_path, None))._budget
    clock = Mock()
    clock.monotonic.return_value = 0.0
    monkeypatch.setattr(fleet_budget, "time", clock)
    busy = Mock()
    busy.acquire.return_value = False

    def contend(when: str, sql: str) -> None:
        if when == "after" and sql == "COMMIT":
            clock.monotonic.return_value = fleet_budget._READ_TIMEOUT_S - 0.25
            monkeypatch.setattr(meter, "_mutex", busy)

    _hook(monkeypatch, contend)
    with pytest.raises(SnapshotLockTimeoutError, match="budget busy"):
        meter.status(required=False)
    busy.acquire.assert_called_with(timeout=0.25)
