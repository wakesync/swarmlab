"""Runner handoff against real board, ledger and budget databases."""

from __future__ import annotations

import logging
import multiprocessing
import os
import socket
import sqlite3
from collections.abc import Callable, Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from swarmlab.cluster import board, coordinator, fleet_budget
from swarmlab.cluster.fleet_board import FleetBoardConfig
from swarmlab.cluster.fleet_budget import FleetBudget, FleetBudgetError, TakeoverError
from swarmlab.cluster.fleet_runner import FleetRunner
from swarmlab.contracts.board import BoardValidationError, RunnerReplacedError
from swarmlab.contracts.ed25519 import keypair_from_seed
from swarmlab.contracts.ledger_db import DB_NAME, LedgerDatabaseError, SnapshotLockTimeoutError
from swarmlab.core.cluster_coordinator import Evidence
from test_gateway_lease import fake_pool, fleet_config
from test_ledger_transactions import Hooked

_KEY = keypair_from_seed(bytes(32))
_MAX = 10**18 - 1


def _runner(root: Path, name: str | None = "a.db", *, seed: int = 0, **options: Any) -> FleetRunner:
    key = keypair_from_seed(bytes([seed]) * 32) if seed else _KEY
    config = FleetBoardConfig(root / name, key) if name else None
    return FleetRunner(fleet_config(root, None, board=config, **options), pool=fake_pool())


@contextmanager
def _live(root: Path, name: str | None = "a.db", **options: Any) -> Generator[FleetRunner]:
    runner = _runner(root, name, **options)
    runner._board_start()
    try:
        yield runner
    finally:
        runner._board_stop()


def _note(runner: FleetRunner) -> int:
    assert runner.board is not None
    return runner.board.store.post_coordinator_note("note", channel="dead-ends", tags=()).seq


def _dump(path: Path) -> list[str]:
    with closing(sqlite3.connect(path)) as db:
        return list(db.iterdump())


@pytest.mark.parametrize(
    "op", ["place", "lease", "bind", "spend", "post", "receipt_note", "note", "milestone"]
)
def test_old_runner_is_refused(tmp_path: Path, op: str) -> None:
    with _live(tmp_path) as old, _live(tmp_path) as new:
        assert old.board and new.board
        # Use successor identities so that a retired token or lease cannot mask a missing fence.
        slot = new.board.open_episode(
            lease_id="one", agent_id="agent", vm_id="vm", node_id="node", slot_index=0
        )
        store, coord = old.board.store, old.board._coord

        def lease(c: coordinator.CoordinatorStateStore) -> None:
            c.acquire_lease(
                lease_id="two",
                run_id="gw-run",
                node_id="node",
                slot_index=1,
                cohort_id="fleet",
                agent_id="second",
                vm_id="vm2",
                expires_at=datetime.now(UTC) + timedelta(hours=1),
            )

        if op == "bind":
            lease(new.board._coord)
        identity = ("attempt", "problem")
        before = _dump(tmp_path / "a.db")
        with pytest.raises(RunnerReplacedError):
            if op == "place":
                old.board._ensure_placement("other")
            elif op == "lease":
                lease(coord)
            elif op == "bind":
                store.register_slot(
                    lease_id="two",
                    agent_id="second",
                    vm_id="vm2",
                    node_id="node",
                    cohort_id="fleet",
                    role="researcher",
                    board_scope="isolated",
                )
            elif op == "spend":
                coord.record_shard_spend("gw-run", "node", "fleet", 0)
            elif op == "post":
                store.post_message(slot.token, "hello")
            elif op == "receipt_note":
                store.post_receipt_note(
                    slot.token,
                    "result",
                    evidence=Evidence("failure", identity, identity, "fail"),
                    channel="dead-ends",
                    tags=(),
                )
            elif op == "note":
                _note(old)
            else:
                store.post_milestone("done")
        assert _dump(tmp_path / "a.db") == before


def test_old_runner_cannot_reserve(tmp_path: Path) -> None:
    one, two = (_runner(tmp_path, None)._budget for _ in range(2))
    assert one.reserve(0.1) and two.reserve(0.2)
    assert not one.reserve(0.1)
    assert (two.spent_usd, two.reserved_usd, two.held_calls) == (0.1, 0.2, 1)
    observer = _runner(tmp_path, None)._budget
    assert observer.spent_usd == 0.3 and observer.held_calls == 2
    with pytest.raises(RunnerReplacedError):
        one.take_over()


@pytest.mark.parametrize("op", ["release", "revoke_slot", "revoke_agent"])
def test_old_cleanup_spares_the_successor(tmp_path: Path, op: str) -> None:
    with _live(tmp_path) as old, _live(tmp_path) as new:
        assert old.board and new.board
        slot = new.board.open_episode(
            lease_id="one", agent_id="agent", vm_id="vm", node_id="node", slot_index=0
        )
        if op == "release":
            assert not old.board._coord.release_lease(slot.lease_id)
        elif op == "revoke_slot":
            assert not old.board.store.revoke_slot(slot.token)
        else:
            assert not old.board.store.revoke_agent(slot.agent_id)
        assert new.board.store.post_message(slot.token, "still live").seq == 1


@pytest.mark.parametrize(
    ("case", "spent", "held", "overrun"),
    [("refund", 0.1, 0, 0), ("overrun", 0.6, 0, 0.2), ("unknown", 0.4, 1, 0)],
)
def test_open_call_books_real_cost(
    tmp_path: Path, case: str, spent: float, held: int, overrun: float
) -> None:
    one = _runner(tmp_path, None)._budget
    assert one.reserve(0.4)
    two = _runner(tmp_path, None)._budget
    two.take_over()
    if case == "unknown":
        one.hold(0.4)
    else:
        one.settle(0.4, spent)
    assert (two.spent_usd, two.held_calls, two.overrun_usd) == (spent, held, overrun)
    assert one.reserved_usd == 0
    assert two.reserve(0.1) is (not overrun)


def _interrupt(
    patch: pytest.MonkeyPatch, target: str, edge: str, action: Callable[[], None]
) -> None:
    connect = sqlite3.connect

    def hooked(path: str, **kwargs: Any) -> Any:
        db = connect(path, **kwargs)
        if target not in str(path):
            return db

        def hook(when: str, sql: str) -> None:
            if when == edge and sql == "COMMIT":
                action()

        return Hooked(db, hook)

    patch.setattr(sqlite3, "connect", hooked)


def _crash(root: Path, name: str, target: str, edge: str) -> None:
    successor = _runner(root, name)
    _interrupt(pytest.MonkeyPatch(), target, edge, lambda: os._exit(71))
    successor._budget.take_over()


@pytest.mark.parametrize(("previous", "own"), [("a.db", "z.db"), ("z.db", "a.db")])
@pytest.mark.parametrize("target", ["a.db", "z.db", "fleet-budget"])
@pytest.mark.parametrize("edge", ["before", "after"])
def test_takeover_crash_points(
    tmp_path: Path, previous: str, own: str, target: str, edge: str
) -> None:
    with _live(tmp_path, previous) as old:
        assert old.budget.reserve(0.1)
        # Spawn: the dead process must not inherit SQLite handles from the live runner.
        proc = multiprocessing.get_context("spawn").Process(
            target=_crash, args=(tmp_path, own, target, edge)
        )
        proc.start()
        proc.join(20)
        if proc.is_alive():
            proc.kill()
            proc.join()
        assert proc.exitcode == 71
        order = ["a.db", "z.db", "fleet-budget"]
        landed = order[: order.index(target) + int(edge == "after")]
        if previous in landed:
            with pytest.raises(RunnerReplacedError):
                _note(old)
        else:
            assert _note(old) == 1
        assert old.budget.reserve(0.1) is ("fleet-budget" not in landed)
        with _live(tmp_path, own) as fresh:
            assert fresh._budget.take_over() == (3 if landed else 2)
            assert fresh.budget.spent_usd == (0.1 if "fleet-budget" in landed else 0.2)
            assert _note(fresh) == 1 and fresh.budget.reserve(0.1)
            assert not old.budget.reserve(0.1)
            with pytest.raises(RunnerReplacedError):
                _note(old)


@pytest.mark.parametrize("edge", ["before", "after"])
def test_uncertain_takeover_never_runs(tmp_path: Path, edge: str) -> None:
    def fail() -> None:
        raise sqlite3.OperationalError("disk I/O error")

    with _live(tmp_path) as old:
        candidate = _runner(tmp_path)
        with pytest.MonkeyPatch.context() as patch:
            _interrupt(patch, "fleet-budget", edge, fail)
            with pytest.raises(TakeoverError):
                candidate._board_start()
        assert candidate.board is None
        with pytest.raises(TakeoverError, match="earlier takeover"):
            candidate.budget.reserve(0.1)
        with pytest.raises(TakeoverError):
            candidate._board_start()
        assert old.budget.reserve(0.1) is (edge == "before")
        with _live(tmp_path) as fresh:
            assert fresh._budget.take_over() == 3 and _note(fresh) == 1


@pytest.mark.parametrize("store", ["board", "coordinator"])
def test_takeover_waits_for_a_checked_write(tmp_path: Path, store: str) -> None:
    with _live(tmp_path) as old:
        assert old.board
        challenger = _runner(tmp_path)
        connect, check = sqlite3.connect, coordinator.require_runner
        blocked = False

        def immediate(*args: Any, **kwargs: Any) -> sqlite3.Connection:
            kwargs["timeout"] = 0
            return connect(*args, **kwargs)

        def checked(*args: Any) -> None:
            nonlocal blocked
            check(*args)
            # Pause here and let a second connection try once, without a wall-clock race.
            with pytest.raises(SnapshotLockTimeoutError):
                challenger._budget.take_over()
            blocked = True

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(sqlite3, "connect", immediate)
            patch.setattr(board if store == "board" else coordinator, "require_runner", checked)
            if store == "board":
                assert _note(old) == 1
            else:
                old.board._ensure_placement("node")
        assert blocked
        assert _runner(tmp_path)._budget.take_over() == 2


@pytest.mark.parametrize("name", [None, "other.db"], ids=["none", "other"])
def test_successor_fences_the_previous_board(tmp_path: Path, name: str | None) -> None:
    with _live(tmp_path) as old, _live(tmp_path, name) as new:
        with pytest.raises(RunnerReplacedError):
            _note(old)
        assert not old.budget.reserve(0.1) and new.budget.reserve(0.1)


@pytest.mark.parametrize("kind", ["other_run", "unrelated", "bare_store", "other_ledger"])
def test_takeover_never_writes_a_foreign_board(tmp_path: Path, kind: str) -> None:
    path = tmp_path / "a.db"
    with _live(tmp_path) as old:
        assert _note(old) == 1
    path.rename(tmp_path / "moved.db")
    if kind == "unrelated":
        with closing(sqlite3.connect(path)) as db:
            db.execute("CREATE TABLE unrelated(x)")
    elif kind == "bare_store":
        with coordinator.CoordinatorStateStore(path, run_id="gw-run"):
            pass
    else:
        run = "other" if kind == "other_run" else "gw-run"
        with _live(tmp_path, run_id=run, ledger_root=tmp_path / "foreign") as other:
            assert _note(other) == 1
    before = _dump(path)
    with pytest.raises(TakeoverError):
        _runner(tmp_path, "z.db")._budget.take_over()
    assert _dump(path) == before


def test_changed_board_link_keeps_one_board(tmp_path: Path) -> None:
    link = tmp_path / "link.db"
    first = tmp_path / "first.db"
    second = tmp_path / "second.db"
    link.symlink_to(first)
    runner = _runner(tmp_path, link.name)
    link.unlink()
    link.symlink_to(second)
    runner._board_start()
    try:
        assert _note(runner) == 1 and first.exists() and not second.exists()
        _runner(tmp_path, None)._budget.take_over()
        with pytest.raises(RunnerReplacedError):
            _note(runner)
    finally:
        runner._board_stop()


@pytest.mark.parametrize("failure", ["port", "key", "cap"])
def test_failed_start_spares_the_live_runner(tmp_path: Path, failure: str) -> None:
    with _live(tmp_path) as old:
        if failure == "port":
            candidate = _runner(tmp_path, max_budget_usd=0.2)
            with socket.socket() as busy:
                busy.bind(("127.0.0.1", 0))
                busy.listen()
                with pytest.raises(OSError):
                    candidate.serve_status(port=busy.getsockname()[1])
        elif failure == "key":
            with pytest.raises(BoardValidationError, match="pubkey"):
                _runner(tmp_path, seed=1, max_budget_usd=0.2)
        else:
            # A valid lower cap that never gets as far as run() must not apply either.
            _runner(tmp_path, max_budget_usd=0.2)
            with pytest.raises(ValueError, match="max_budget_usd"):
                _runner(tmp_path, max_budget_usd=-1)
        assert old.budget.cap_usd == 1 and old.budget.reserve(0.5)
        assert _note(old) == 1


def test_old_runner_keeps_off_shared_status(tmp_path: Path) -> None:
    path = tmp_path / "status.json"
    with _live(tmp_path, None, status_path=path) as old:
        candidate = _runner(tmp_path, None)
        merge = old._merge_best
        blocked = False

        def during_write(target: Path, status: dict[str, object]) -> None:
            nonlocal blocked
            with pytest.raises(SnapshotLockTimeoutError):
                candidate._budget.take_over()
            blocked = True
            merge(target, status)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(fleet_budget, "STARTUP_LOCK_TIMEOUT_S", 0)
            patch.setattr(old, "_merge_best", during_write)
            old.write_status()
        assert blocked and path.exists()
        with _live(tmp_path, None, status_path=path) as successor:
            successor.write_status()
            published = path.read_bytes()
            own = tmp_path / "status.json.runs" / f"{old.generation}.json"
            own.unlink()
            old.write_status()
            assert own.exists() and own.read_bytes() != published
            assert path.read_bytes() == published


def _record(meter: FleetBudget, body: str) -> None:
    # Supply a valid digest so malformed fields reach the decoder.
    with closing(sqlite3.connect(meter._path)) as db:
        db.execute("UPDATE budget SET body=?,digest=?", (body, meter._digest(body)))
        db.commit()


def test_old_record_upgrades(tmp_path: Path) -> None:
    meter = _runner(tmp_path, None)._budget
    _record(meter, "1 1/2 1/4 1 0")
    assert meter.take_over() == 1
    assert meter.spent_usd == 0.5 and meter.held_usd == 0.25 and meter.held_calls == 1
    assert _runner(tmp_path, None)._budget.take_over() == 2
    assert not meter.reserve(0.1)


@pytest.mark.parametrize(
    "suffix",
    ["-1 -", "1" * 19 + " -", "1 " + b"relative".hex(), "1 2f610062", "1", "1 - extra", "0 2f61"],
    ids=["sign", "long", "relative", "nul", "fields", "extra", "zero_with_board"],
)
def test_malformed_record_is_refused(tmp_path: Path, suffix: str) -> None:
    meter = _runner(tmp_path)._budget
    _record(meter, "1 0 0 0 0 " + suffix)
    before = _dump(meter._path)
    with pytest.raises(FleetBudgetError, match="malformed budget record"):
        _runner(tmp_path)
    assert not (tmp_path / "a.db").exists() and _dump(meter._path) == before


@pytest.mark.parametrize(
    ("case", "value"),
    [("budget_max", _MAX), ("board_max", _MAX), ("real", 1.5), ("text", "x"), ("negative", -1)],
)
def test_epoch_limits_change_no_file(tmp_path: Path, case: str, value: int | float | str) -> None:
    previous, target = tmp_path / "a.db", tmp_path / "z.db"
    if case == "budget_max":
        meter = _runner(tmp_path, None)._budget
        _record(meter, f"1 0 0 0 0 {_MAX - 1} -")
        assert meter.take_over() == _MAX
    else:
        with _live(tmp_path) as old:
            meter = old._budget
        with closing(sqlite3.connect(previous)) as db:
            db.execute("UPDATE runner_epochs SET epoch=?", (value,))
            db.commit()
    before = _dump(meter._path)
    prior = _dump(previous) if previous.exists() else None
    with pytest.raises(TakeoverError, match="epoch"):
        _runner(tmp_path, target.name)._budget.take_over()
    assert _dump(meter._path) == before
    if prior is None:
        assert not target.exists()
    else:
        assert _dump(previous) == prior
        assert not target.exists() or _dump(target) == ["BEGIN TRANSACTION;", "COMMIT;"]


@pytest.mark.parametrize("kind", ["hard_link", "ledger", "budget"])
def test_one_file_under_two_names_is_refused(tmp_path: Path, kind: str) -> None:
    with _live(tmp_path) as old:
        meter = old._budget
    source = {
        "hard_link": tmp_path / "a.db",
        "ledger": tmp_path / "ledger" / DB_NAME,
        "budget": meter._path,
    }[kind]
    alias = tmp_path / "alias.db"
    alias.hardlink_to(source)
    before = _dump(source)
    with pytest.raises(TakeoverError, match="different files"):
        _runner(tmp_path, alias.name)._budget.take_over()
    assert _dump(source) == before and meter.reserve(0.1)


def _race(root: Path, name: str, barrier: Any, report: Any) -> None:
    runner = _runner(root, name)
    barrier.wait()
    epoch = runner._budget.take_over()
    barrier.wait()  # A slower store open must not reacquire a lost epoch.
    try:
        runner._board_start()
        post = _note(runner)
    except RunnerReplacedError:
        post = 0
    finally:
        runner._board_stop()
    report.send((epoch, post, runner.budget.reserve(0.1)))


def test_two_starts_one_runner(tmp_path: Path) -> None:
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(2, timeout=15)
    pairs = [ctx.Pipe(duplex=False) for _ in range(2)]
    children = [
        ctx.Process(target=_race, args=(tmp_path, name, barrier, pipe))
        for name, (_, pipe) in zip(("a.db", "z.db"), pairs, strict=True)
    ]
    try:
        for child in children:
            child.start()
        for child in children:
            child.join(25)
            assert child.exitcode == 0
        assert sorted(read.recv() for read, _ in pairs) == [(1, 0, False), (2, 1, True)]
    finally:
        for child in children:
            if child.is_alive():
                child.kill()
                child.join()
        for read, write in pairs:
            read.close()
            write.close()


def test_missing_previous_board_fails_closed(tmp_path: Path) -> None:
    with _live(tmp_path):
        pass
    path = tmp_path / "a.db"
    moved = path.rename(tmp_path / "moved.db")
    with pytest.raises(TakeoverError):
        _runner(tmp_path, None)._budget.take_over()
    assert not path.exists()
    moved.rename(path)
    assert _runner(tmp_path, None)._budget.take_over() == 2


@pytest.mark.parametrize("error", [RuntimeError, LedgerDatabaseError])
@pytest.mark.parametrize("broken_log", [False, True])
def test_status_ticker_retries_after_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    error: type[Exception],
    broken_log: bool,
) -> None:
    with _live(tmp_path) as old, ThreadPoolExecutor(max_workers=1) as worker:
        successor = _runner(tmp_path)
        failed = Mock(side_effect=error("private diagnostic"))
        monkeypatch.setattr(
            old.pool, "schedule_health", failed if error is RuntimeError else Mock()
        )
        monkeypatch.setattr(old, "write_status", failed if error is LedgerDatabaseError else Mock())
        logger = logging.getLogger(FleetRunner.__module__)
        warning = Mock(wraps=logger.warning)
        if broken_log:
            warning.side_effect = OSError("handler unavailable")
        monkeypatch.setattr(logger, "warning", warning)

        ticks = iter(range(4))

        def wait(seconds: float) -> bool:
            tick = next(ticks)
            if tick == 2:
                assert failed.call_count == 2
                assert not old._replaced
                successor._budget.take_over()
            return tick == 3

        worker.submit(old._status_ticker, Mock(wait=wait)).result(timeout=10)
        assert old._replaced and old._stop.is_set()
        assert warning.call_count == 1
        if not broken_log:
            assert caplog.text.count(error.__name__) == 1
            assert "private diagnostic" not in caplog.text
