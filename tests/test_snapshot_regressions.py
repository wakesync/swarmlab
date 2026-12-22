import fcntl
import sqlite3
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from swarmlab.cluster import fleet_runner as fleet
from swarmlab.contracts import LedgerStore, ProblemSpec
from swarmlab.harness import file_lock, live_agent
from swarmlab.telemetry import store
from test_live_agent_and_rlvr import WORKER_TOKEN, FakeWorker, PatchGuardGate, ScriptedChat
from test_live_agent_and_rlvr import problem as problem
from test_live_agent_and_rlvr import repo as repo
from test_live_agent_and_rlvr import workers as workers
from test_map_elites_fleet import _default_path, _make_config, _make_outcome


def assert_owned(path: Path) -> None:
    with path.with_name(f".{path.name}.lock").open("a") as fd, pytest.raises(BlockingIOError):
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_snapshot_boundaries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert Path(fleet.__file__).resolve().is_relative_to(Path(__file__).resolve().parents[1])
    cfg = _make_config(tmp_path)
    runner = fleet.FleetRunner(cfg)
    problem = cfg.tasks[0].problem
    original = fleet._save_archive
    calls: list[str] = []

    def save(*args: Any, **kwargs: Any) -> None:
        assert_owned(_default_path(cfg))
        calls.append("save")
        original(*args, **kwargs)

    monkeypatch.setattr(fleet, "_save_archive", save)
    runner._account(problem, _make_outcome(cfg))
    listing = LedgerStore.list_receipts

    def check(*args: Any, **kwargs: Any) -> Any:
        assert_owned(_default_path(cfg))
        assert_owned(cfg.ledger_root / "relay" / f"{problem.problem_id}.json")
        calls.append("read")
        return listing(*args, **kwargs)

    monkeypatch.setattr(LedgerStore, "list_receipts", check)
    runner._init_niche_archive()
    assert {"save", "read"} <= set(calls)


def test_missing_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _make_config(tmp_path)
    runner = fleet.FleetRunner(cfg)
    problem = cfg.tasks[0].problem
    runner._account(problem, _make_outcome(cfg))
    _, reservation = runner._prepare_episode_frontier_hint(problem, 0)
    assert reservation
    events: list[str] = []

    def emit(kind: str, *_: object) -> None:
        events.append(kind)

    monkeypatch.setattr(runner, "_emit", emit)
    _default_path(cfg).unlink()
    runner._commit_niche_reservation(reservation)
    runner._account(problem, _make_outcome(cfg, "second.rs"))
    assert events.count("niche.error") == 2
    assert not _default_path(cfg).exists()


def test_deadline_and_cancel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "snapshot"
    with (
        file_lock.snapshot_lock(path),
        pytest.raises(TimeoutError, match="snapshot"),
        file_lock.snapshot_lock(path, timeout=0.001),
    ):
        pytest.fail()
    cfg = _make_config(tmp_path)
    outcome = _make_outcome(cfg, save_to_ledger=False)
    assert outcome.attempt and outcome.receipt
    acquired = False
    flock = fcntl.flock

    def acquire(fd: int, flags: int) -> None:
        nonlocal acquired
        flock(fd, flags)
        acquired = True

    monkeypatch.setattr(fcntl, "flock", acquire)
    with pytest.raises(live_agent.ReplayDeferred):
        live_agent.record_live_attempt(
            cfg.ledger_root,
            cfg.tasks[0].problem,
            outcome.attempt,
            outcome.receipt,
            [],
            "test",
            {},
            cancelled=lambda: acquired,
        )
    assert not LedgerStore(cfg.ledger_root).list_receipts()


def test_publication_timeout_is_infrastructure(
    tmp_path: Path,
    problem: ProblemSpec,
    workers: list[FakeWorker],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def timeout(*args: object, **kwargs: object) -> None:
        raise TimeoutError("snapshot lock")

    monkeypatch.setattr(live_agent, "record_live_attempt", timeout)
    ledger = tmp_path / "ledger"
    agent = live_agent.LiveMicroVMAgent(
        problem=problem,
        llm=ScriptedChat(5),
        gate=PatchGuardGate(),
        worker=live_agent.RemoteWorkerClient(workers[0].url, token=WORKER_TOKEN),
        witness=live_agent.RemoteWorkerClient(workers[1].url, token=WORKER_TOKEN),
        ledger_root=ledger,
    )
    outcome = agent.run()
    assert outcome.status == "worker_error" and outcome.verdict is None
    assert outcome.error and "infrastructure" in outcome.error
    assert not LedgerStore(ledger).list_receipts()


def test_retention(tmp_path: Path) -> None:
    cfg = replace(_make_config(tmp_path), status_path=tmp_path / "status.json")
    active = fleet.FleetRunner(cfg)
    active.write_status()
    for _ in range(36):
        runner = fleet.FleetRunner(cfg)
        runner._phase = "stopped"
        runner.write_status()
    files = list((tmp_path / "status.json.runs").glob("*.json"))
    assert len(files) <= 33
    assert active.generation in {p.stem for p in files}


def test_wal_deadline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = [0.0]
    waits: list[int] = []

    class Connection:
        def execute(self, sql: str) -> Any:
            if "busy_timeout" in sql:
                waits.append(int(sql.split("=")[1]))
                return self
            clock[0] += 19
            err = sqlite3.OperationalError("busy")
            err.sqlite_errorcode = sqlite3.SQLITE_BUSY
            raise err

        def close(self) -> None:
            pass

    def connect(*args: object, **kwargs: object) -> Connection:
        return Connection()

    monkeypatch.setattr(store.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(sqlite3, "connect", connect)
    with pytest.raises(sqlite3.OperationalError):
        store.TelemetryStore(tmp_path / "db")
    assert waits == [30000, 11000]
