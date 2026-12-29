"""P2-BUG-01: real SQLite and process exits, no provider or worker traffic."""

from __future__ import annotations

import multiprocessing as mp
import os
import shutil
import sqlite3
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from swarmlab.cluster.fleet_board import FleetBoardConfig
from swarmlab.cluster.fleet_budget import FleetBudgetError
from swarmlab.cluster.fleet_runner import FleetRunner
from swarmlab.contracts.ed25519 import keypair_from_seed
from swarmlab.contracts.ledger_db import transaction
from swarmlab.harness.live_agent import BudgetMeter
from test_gateway_lease import fake_pool, fleet_config
from test_ledger_transactions import Hooked
from test_referee_cost import _client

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
            meter = FleetRunner(config).budget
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
    assert summary.episodes_started == 0 and summary.stop_reason == "cluster budget exhausted"


def test_cap_changes_and_live_ownership(tmp_path: Path) -> None:
    config = fleet_config(tmp_path, None)
    one = FleetRunner(config).budget
    assert one.reserve(0.8)
    two = FleetRunner(replace(config, max_budget_usd=0.6)).budget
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


@pytest.mark.parametrize("fault", ["missing", "damaged", "foreign", "row", "amount", "identity"])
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
