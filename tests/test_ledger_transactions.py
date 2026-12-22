"""One publish is one SQLite transaction: crash, cancel, contention and import cases."""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import signal
import sqlite3
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from swarmlab.cluster import fleet_runner as fleet
from swarmlab.cluster import portfolio_cli
from swarmlab.cluster.portfolio_daemon import PortfolioSupervisor
from swarmlab.cluster.registry import WorkerRecord, WorkerRegistry
from swarmlab.contracts import (
    LedgerIntegrityError,
    LedgerStore,
    MetricDirection,
    ProblemSpec,
    ledger_db,
)
from swarmlab.contracts.ledger_db import (
    DB_NAME,
    LedgerUnavailableError,
    SnapshotLockTimeoutError,
    transaction,
)
from swarmlab.contracts.ledger_import import ensure_ledger, export_ledger, file_view
from swarmlab.core.portfolio import HillSpec, PoolHeadroom
from swarmlab.core.relay import Policy
from swarmlab.harness import live_agent as live
from test_live_agent_and_rlvr import WORKER_TOKEN, FakeWorker, ScriptedChat, _signal_cli
from test_live_agent_and_rlvr import problem as problem
from test_live_agent_and_rlvr import repo as repo
from test_live_agent_and_rlvr import workers as workers
from test_map_elites_fleet import _make_config, _make_outcome, _stored_archive

FORK = mp.get_context("fork")
REAL_RUNNER = fleet.FleetRunner


class Hooked:
    """A connection that calls ``hook`` before and after every statement."""

    def __init__(self, db: sqlite3.Connection, hook: Callable[[str, str], None]) -> None:
        self._db, self._hook = db, hook

    def __getattr__(self, name: str) -> Any:
        return getattr(self._db, name)

    def execute(self, sql: str, *args: Any) -> Any:
        self._hook("before", sql)
        result = self._db.execute(sql, *args)
        self._hook("after", sql)
        return result


def hook_statements(patch: pytest.MonkeyPatch, hook: Callable[[str, str], None]) -> None:
    real = ledger_db.connect

    def connect(path: Path, **kwargs: Any) -> Any:
        return Hooked(real(path, **kwargs), hook)

    patch.setattr(ledger_db, "connect", connect)


@contextmanager
def writer_holds(root: Path) -> Generator[None]:
    """A sibling connection holds the write lock."""
    db = sqlite3.connect(root / DB_NAME, isolation_level=None, check_same_thread=False)
    db.execute("BEGIN EXCLUSIVE")
    try:
        yield
    finally:
        db.close()


def batches(cfg: fleet.FleetConfig) -> list[list[str]]:
    return live.guarded_frontier(
        cfg.ledger_root, cfg.tasks[0].problem, cfg.evidence_floor, Policy()
    )[2]


def tree(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file() and not p.name.startswith(DB_NAME)
    }


def republish(cfg: fleet.FleetConfig, outcome: live.LiveRunOutcome, **kwargs: Any) -> Any:
    assert outcome.attempt is not None and outcome.receipt is not None
    return live.record_live_attempt(
        cfg.ledger_root,
        cfg.tasks[0].problem,
        outcome.attempt,
        outcome.receipt,
        [],
        "prompt",
        {},
        evidence_floor=cfg.evidence_floor,
        **kwargs,
    )


def _killed_publisher(root: Path, at: int, when: str) -> None:
    cfg = _make_config(root)
    runner = fleet.FleetRunner(cfg)
    seen = 0

    def kill(edge: str, _sql: str) -> None:
        nonlocal seen
        if edge == when:
            seen += 1
            if seen == at:
                os.kill(os.getpid(), signal.SIGKILL)

    with pytest.MonkeyPatch.context() as patch:
        hook_statements(patch, kill)
        _make_outcome(runner, "a.rs", 7.0, scores=[7.0, 7.5, 6.5])


@pytest.mark.parametrize("when", ["before", "after"])
def test_sigkill_at_every_statement_is_all_or_nothing(tmp_path: Path, when: str) -> None:
    outcomes: list[int] = []
    for at in range(1, 200):
        cfg = _make_config(tmp_path / str(at))
        proc = FORK.Process(target=_killed_publisher, args=(cfg.ledger_root, at, when))
        proc.start()
        proc.join(30)
        found = batches(cfg)
        store = LedgerStore(cfg.ledger_root)
        entries = _stored_archive(cfg).entries
        if found:
            assert [len(b) for b in found] == [3] and list(entries) == ["a.rs"]
            assert (len(store.list_attempts()), len(store.list_receipts())) == (1, 3)
        else:
            assert not entries and not store.list_attempts() and not store.list_receipts()
        outcomes.append(len(found))
        if proc.exitcode == 0:
            break
        assert proc.exitcode == -signal.SIGKILL
    # The sweep covered both sides of COMMIT and ended with an unharmed run.
    assert outcomes == sorted(outcomes) and outcomes.count(0) > 10 and outcomes[-1] == 1


def test_cancel_before_commit_leaves_nothing_and_after_commit_stands(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    runner = fleet.FleetRunner(cfg)
    cancelled = threading.Event()

    def check() -> None:
        if cancelled.is_set():
            raise live.ReplayDeferred

    def cancel_on(sql_prefix: str, edge: str) -> Callable[[str, str], None]:
        def hook(when: str, sql: str) -> None:
            if when == edge and sql.startswith(sql_prefix):
                cancelled.set()

        return hook

    template = _make_outcome(_make_config(tmp_path / "other"), "a.rs", 7.0)
    with pytest.MonkeyPatch.context() as patch:
        hook_statements(patch, cancel_on("INSERT INTO batches", "after"))
        with pytest.raises(live.ReplayDeferred):
            republish(cfg, template, check=check)
    assert not batches(cfg) and not LedgerStore(cfg.ledger_root).list_attempts()
    cancelled.clear()
    with pytest.MonkeyPatch.context() as patch:
        hook_statements(patch, cancel_on("COMMIT", "after"))
        assert republish(cfg, template, check=check).promoted
    assert cancelled.is_set() and len(batches(cfg)) == 1
    assert runner.summary.promoted == 0


def test_cancel_while_waiting_for_a_sibling(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    fleet.FleetRunner(cfg)
    template = _make_outcome(_make_config(tmp_path / "other"))
    start = time.monotonic()

    def check() -> None:
        if time.monotonic() - start > 0.3:
            raise live.ReplayDeferred

    with writer_holds(cfg.ledger_root), pytest.raises(live.ReplayDeferred):
        republish(cfg, template, check=check)
    assert time.monotonic() - start < 3 and not batches(cfg)


@pytest.mark.parametrize("cancel", [True, False])
def test_busy_commit_is_retried_and_still_cancellable(tmp_path: Path, cancel: bool) -> None:
    """A sibling reader blocks COMMIT itself, after every row was written."""
    cfg = _make_config(tmp_path)
    ensure_ledger(cfg.ledger_root)
    template = _make_outcome(_make_config(tmp_path / "other"))
    reader = sqlite3.connect(cfg.ledger_root / DB_NAME, isolation_level=None)
    commits = 0

    def hook(when: str, sql: str) -> None:
        nonlocal commits
        if when == "before" and sql == "COMMIT":
            commits += 1
            if commits == 1:
                reader.execute("BEGIN")
                reader.execute("SELECT * FROM meta").fetchall()
            elif commits == 4 and not cancel:
                reader.execute("ROLLBACK")

    def check() -> None:
        if cancel and commits >= 3:
            raise live.ReplayDeferred

    with pytest.MonkeyPatch.context() as patch:
        hook_statements(patch, hook)
        if cancel:
            with pytest.raises(live.ReplayDeferred):
                republish(cfg, template, check=check)
        else:
            assert republish(cfg, template, check=check).promoted
    reader.close()
    assert commits >= 3 and len(batches(cfg)) == int(not cancel)


def test_publication_id_is_idempotent_and_repeats_stay_distinct(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    template = _make_outcome(_make_config(tmp_path / "other"), "a.rs", 7.0)
    first = republish(cfg, template, publication_id="p1")
    again = republish(cfg, template, publication_id="p1")
    assert (first.promoted, again.promoted) == (True, True) and len(batches(cfg)) == 1
    repeat = republish(cfg, template)
    assert not repeat.promoted and len(batches(cfg)) == 2
    changed = _make_outcome(_make_config(tmp_path / "other"), "b.rs", 8.0)
    with pytest.raises(LedgerIntegrityError, match="different content"):
        republish(cfg, changed, publication_id="p1")


def test_commit_that_lands_but_reports_an_error_is_not_duplicated(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    template = _make_outcome(_make_config(tmp_path / "other"))
    ensure_ledger(cfg.ledger_root)
    failed: list[str] = []

    def hook(when: str, sql: str) -> None:
        if when == "after" and sql == "COMMIT" and not failed:
            failed.append(sql)
            raise sqlite3.OperationalError("disk I/O error")

    with pytest.MonkeyPatch.context() as patch:
        hook_statements(patch, hook)
        assert republish(cfg, template).promoted
    assert failed and len(batches(cfg)) == 1


@pytest.mark.parametrize("recovers", [True, False])
def test_disk_full_keeps_evidence_then_reports_typed_error(tmp_path: Path, recovers: bool) -> None:
    cfg = _make_config(tmp_path)
    template = _make_outcome(_make_config(tmp_path / "other"), patch_diff=_big_patch())
    ensure_ledger(cfg.ledger_root)
    real, opened = ledger_db.connect, 0

    def full(path: Path, **kwargs: Any) -> sqlite3.Connection:
        nonlocal opened
        opened += 1
        db = real(path, **kwargs)
        if not recovers or opened < 8:
            db.execute("PRAGMA max_page_count=1")  # Clamped to the current size: real SQLITE_FULL.
        return db

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ledger_db, "connect", full)
        if recovers:
            assert republish(cfg, template, timeout=30).promoted
        else:
            with pytest.raises(LedgerUnavailableError) as caught:
                republish(cfg, template, timeout=0.6)
            assert caught.value.reason == "ledger_unavailable"
    assert len(batches(cfg)) == int(recovers)


def _big_patch() -> str:
    body = "".join(f"+{i}\n" for i in range(20000))
    return f"--- a/a.rs\n+++ b/a.rs\n@@ -1 +1,20000 @@\n-1\n{body}"


def test_artifact_failure_never_loses_evidence(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    template = _make_outcome(_make_config(tmp_path / "other"))

    def broken(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("disk full")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(live, "build_trajectory", broken)
        recorded = republish(cfg, template)
    assert recorded.promoted and recorded.trajectory is None and len(batches(cfg)) == 1


def test_promotion_uses_current_policy_not_the_stored_decision(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    _make_outcome(cfg, "a.rs", 7.0)
    problem = cfg.tasks[0].problem
    with transaction(cfg.ledger_root) as db:
        assert json.loads(db.execute("SELECT decision FROM batches").fetchone()[0])["promoted"]
    strict = live.guarded_frontier(cfg.ledger_root, problem, cfg.evidence_floor, Policy(quorum=3))
    assert strict[0] is None
    with transaction(cfg.ledger_root, write=True) as db:
        db.execute("UPDATE batches SET decision='{\"promoted\": false}'")
    seed = live.guarded_frontier(cfg.ledger_root, problem, cfg.evidence_floor, Policy())[0]
    assert seed is not None and seed.metric == 7.0


@pytest.mark.parametrize("kind", ["attempts", "receipts"])
def test_edited_row_is_rejected(tmp_path: Path, kind: str) -> None:
    cfg = _make_config(tmp_path)
    _make_outcome(cfg)
    old, new = ("optimize", "optimise") if kind == "attempts" else ("4.0", "9.0")
    with transaction(cfg.ledger_root, write=True) as db:
        body = db.execute("SELECT body FROM records WHERE kind=?", (kind,)).fetchone()[0]
        edited = bytes(body).replace(old.encode(), new.encode())
        assert edited != body
        db.execute("UPDATE records SET body=? WHERE kind=?", (edited, kind))
    with pytest.raises(LedgerIntegrityError, match="content hash"):
        batches(cfg)


def _publisher(root: Path, index: int, start: Any, queue: Any) -> None:
    cfg = _make_config(root, niche_max_niches=64)
    start.wait(60)
    runner = fleet.FleetRunner(cfg)
    score = 2.0 + index
    outcome = _make_outcome(
        runner, f"f{index}.rs", score, scores=[score, score + 0.25, score - 0.25]
    )
    assert outcome.attempt is not None
    queue.put(outcome.attempt.attempt_id)


def test_concurrent_starters_and_publishers_lose_split_or_duplicate_nothing(
    tmp_path: Path,
) -> None:
    count = 16
    start, queue = FORK.Barrier(count), FORK.Queue()
    procs = [
        FORK.Process(target=_publisher, args=(tmp_path, i, start, queue)) for i in range(count)
    ]
    for proc in procs:
        proc.start()
    published = {queue.get(timeout=120) for _ in procs}
    for proc in procs:
        proc.join(30)
        assert proc.exitcode == 0
    cfg = _make_config(tmp_path, niche_max_niches=64)
    found = batches(cfg)
    assert len(published) == count and [len(b) for b in found] == [3] * count
    assert len({rid for b in found for rid in b}) == 3 * count
    assert {a.attempt_id for a in LedgerStore(tmp_path).list_attempts()} == published
    assert len(_stored_archive(cfg).entries) == count


def _old_ledger(tmp_path: Path) -> tuple[fleet.FleetConfig, Path]:
    """A ledger in the one-file-per-record layout, with a repeated receipt and a niche file."""
    cfg = _make_config(tmp_path / "source")
    runner = fleet.FleetRunner(cfg)
    _make_outcome(runner, "a.rs", 4.0, replicates=3, deterministic_receipt_ids=True)
    _make_outcome(runner, "b.rs", 6.0, replicates=2)
    old = tmp_path / "old"
    export_ledger(cfg.ledger_root, old)
    return cfg, old


def test_import_is_identical_idempotent_and_read_only(tmp_path: Path) -> None:
    source, old = _old_ledger(tmp_path)
    cfg = replace(source, ledger_root=old)
    before = tree(old)
    for _ in range(2):
        runner = fleet.FleetRunner(cfg)
        assert batches(cfg) == batches(source)
        assert _stored_archive(cfg) == _stored_archive(source)
        assert runner.summary.best == {cfg.tasks[0].problem.problem_id: 6.0}
        assert tree(old) == before
    with file_view(old) as view:
        assert tree(view) == before


def _killed_importer(root: Path, at: int) -> None:
    seen = 0

    def kill(edge: str, _sql: str) -> None:
        nonlocal seen
        seen += edge == "before"
        if seen == at:
            os.kill(os.getpid(), signal.SIGKILL)

    with pytest.MonkeyPatch.context() as patch:
        hook_statements(patch, kill)
        ensure_ledger(root)


def test_import_killed_at_every_statement_keeps_files_as_authority(tmp_path: Path) -> None:
    source, old = _old_ledger(tmp_path)
    cfg = replace(source, ledger_root=old)
    before, expected = tree(old), batches(source)
    exits: list[int | None] = []
    for at in range(1, 200):
        (old / DB_NAME).unlink(missing_ok=True)
        proc = FORK.Process(target=_killed_importer, args=(old, at))
        proc.start()
        proc.join(30)
        assert len(LedgerStore(old).list_attempts()) == 2
        assert batches(cfg) == expected and tree(old) == before
        exits.append(proc.exitcode)
        if proc.exitcode == 0:
            break
    assert len(exits) > 10 and exits[-1] == 0
    assert set(exits[:-1]) == {-signal.SIGKILL}


def test_older_runner_writing_after_import_is_refused(tmp_path: Path) -> None:
    source, old = _old_ledger(tmp_path)
    cfg = replace(source, ledger_root=old)
    fleet.FleetRunner(cfg)
    relay = next((old / "relay").glob("*.json"))
    text = relay.read_text()
    relay.write_text(json.dumps([*json.loads(text), json.loads(text)[0]]))
    with pytest.raises(LedgerIntegrityError, match="older runners"):
        fleet.FleetRunner(cfg)
    relay.write_text(text)
    (old / "attempts" / "late.json").write_text("{}")
    with pytest.raises(LedgerIntegrityError, match="older runners"):
        fleet.FleetRunner(cfg)


@pytest.mark.parametrize("minimize", [True, False])
def test_shared_best_never_regresses(tmp_path: Path, minimize: bool) -> None:
    base = replace(_make_config(tmp_path / "ledger"), status_path=tmp_path / "status.json")
    task = base.tasks[0]
    direction = MetricDirection.MINIMIZE if minimize else MetricDirection.MAXIMIZE
    verifier = task.problem.verifier.model_copy(update={"direction": direction})
    problem = task.problem.model_copy(update={"verifier": verifier})
    cfg = replace(base, tasks=(replace(task, problem=problem),), niche_archive=False)
    assert cfg.status_path is not None
    stale = fleet.FleetRunner(cfg)
    worse, better = (9.0, 3.0) if minimize else (3.0, 9.0)
    _make_outcome(cfg, "a.rs", worse)
    stale._refresh_frontier(problem)
    _make_outcome(cfg, "b.rs", better)
    # Portfolio episodes get fresh run ids, so siblings do not share one.
    fresh = fleet.FleetRunner(replace(cfg, run_id="fleet-sibling"))
    fresh.write_status()
    stale.write_status()
    shown = json.loads(cfg.status_path.read_text())["summary"]["best"]
    assert shown == {problem.problem_id: better}


def test_busy_ledger_is_neutral_everywhere(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = replace(_make_config(tmp_path / "ledger"), status_path=tmp_path / "status.json")
    problem = cfg.tasks[0].problem
    runner = fleet.FleetRunner(cfg)
    outcome = _make_outcome(runner, "a.rs", 9.5)
    outcome.promoted, outcome.marginal_delta = True, 8.5
    monkeypatch.setattr(fleet, "_STATUS_LOCK_TIMEOUT_S", 0.05)
    monkeypatch.setattr(fleet, "transaction", partial(transaction, timeout=0.05))
    monkeypatch.setattr(fleet.FleetRunner._refresh_frontier, "__kwdefaults__", {"timeout": 0.05})
    with writer_holds(cfg.ledger_root):
        runner.write_status()
        runner._account(problem, outcome)
        with pytest.raises(SnapshotLockTimeoutError):
            ensure_ledger(cfg.ledger_root, timeout=0.05)
    assert runner.summary.promoted == 1 and runner.summary.best[problem.problem_id] == 9.5
    busy = live.LiveRunOutcome("worker_error", 1, 0.0, 1, 1, leg_id="busy")
    busy.infrastructure_error = "snapshot_lock_timeout"
    stalls = runner._relay[problem.problem_id].stalls
    for _ in range(cfg.max_consecutive_errors + 1):
        runner._account(problem, busy)
    assert runner._consecutive_errors == 0 and not runner._stop.is_set()
    assert runner._relay[problem.problem_id].stalls == stalls


def _fleet(tmp_path: Path, problem: ProblemSpec, workers: list[FakeWorker]) -> fleet.FleetRunner:
    return REAL_RUNNER(
        fleet.FleetConfig(
            tasks=(fleet.FleetTask(problem, live.RepoSource.from_problem(problem)),),
            worker_urls=tuple(w.url for w in workers),
            llm_factory=lambda i: ScriptedChat(i + 5),
            ledger_root=tmp_path / "ledger",
            concurrency=1,
            episodes=1,
            worker_token=WORKER_TOKEN,
            witness_host=workers[1].node,
            min_witness_replicates=3,
            status_path=tmp_path / "status.json",
        )
    )


def _run_main(
    make: Callable[[], fleet.FleetRunner],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> tuple[dict[str, Any], str | None]:
    def no_config(_args: Any) -> None:
        return None

    def made(_config: Any) -> fleet.FleetRunner:
        return make()

    monkeypatch.setattr(fleet, "config_from_args", no_config)
    monkeypatch.setattr(fleet, "FleetRunner", made)
    capsys.readouterr()
    assert fleet.main(_signal_cli()) == 0
    raw = capsys.readouterr().out.encode()
    assert not portfolio_cli.parse_episode_improved(0, raw) or json.loads(raw)["promoted"]
    return json.loads(raw), portfolio_cli.parse_episode_infra_error(0, raw)


def _hold_for(root: Path, seconds: float) -> threading.Thread:
    ready = threading.Event()

    def run() -> None:
        with writer_holds(root):
            ready.set()
            time.sleep(seconds)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    assert ready.wait(5)
    return thread


@pytest.mark.parametrize("when", ["startup", "seed", "escalation", "publication"])
def test_lock_timeout_at_each_stage_is_typed_backpressure(
    tmp_path: Path,
    problem: ProblemSpec,
    workers: list[FakeWorker],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    when: str,
) -> None:
    root = tmp_path / "ledger"
    make = partial(_fleet, tmp_path, problem, workers)
    if when == "seed":
        make().run()  # The next episode re-reads the ledger to verify its seed.
    before = len(LedgerStore(root).list_receipts())

    def busy(*_args: Any, **_kwargs: Any) -> Any:
        raise SnapshotLockTimeoutError("busy")

    if when == "startup":
        make = busy
    elif when == "publication":
        monkeypatch.setattr(live, "record_live_attempt", busy)
    else:
        runner = make()
        make = lambda: runner  # noqa: E731
        monkeypatch.setattr(live, "guarded_frontier", busy)
    summary, reason = _run_main(make, monkeypatch, capsys)
    assert isinstance(reason, portfolio_cli._Backpressure)
    assert summary["infra_error_reason"] == "snapshot_lock_timeout"
    assert len(LedgerStore(root).list_receipts()) == before


def test_finished_verification_survives_a_stalled_writer(
    tmp_path: Path, problem: ProblemSpec, workers: list[FakeWorker]
) -> None:
    runner = _fleet(tmp_path, problem, workers)
    holders: list[threading.Thread] = []

    def stall(_body: Any, _envelope: Any) -> None:
        if not holders:
            holders.append(_hold_for(tmp_path / "ledger", 3.0))

    workers[1].on_verify = stall
    summary = runner.run()
    holders[0].join()
    assert summary.promoted == 1 and summary.infrastructure_error is None
    with transaction(tmp_path / "ledger") as db:
        rows = db.execute("SELECT receipt_ids FROM batches").fetchall()
    assert [len(json.loads(row[0])) for row in rows] == [3]


def test_supervisor_shows_backpressure_without_stalls_or_strikes() -> None:
    registry = WorkerRegistry()
    registry.register(WorkerRecord("w1", "http://127.0.0.1:9", "cpu", frozenset(), 1))
    supervisor = PortfolioSupervisor(
        registry,
        portfolio_cli.DryRunDispatchRunner(),
        headroom_probe=lambda: PoolHeadroom(1, 1),
    )
    supervisor.reconcile_hills([HillSpec("h", "toy", "cpu", infra_error_pause_threshold=5)])
    record = partial(
        supervisor.record_episode_outcome, "h", improved=False, errored=True, release_slot=False
    )
    for _ in range(10):
        record(backpressure=True, stderr_tail="snapshot_lock_timeout")
    hill = supervisor.list_hills()[0]
    assert (hill.backpressure_count, hill.backpressure_streak) == (10, 10)
    assert hill.backpressure_reason == "snapshot_lock_timeout"
    assert (hill.consecutive_stalls, hill.consecutive_infra_errors) == (0, 0)
    assert not hill.is_paused
    record(stderr_tail="boom")
    hill = supervisor.list_hills()[0]
    assert (hill.backpressure_streak, hill.consecutive_infra_errors) == (0, 1)


def test_typed_summary_maps_to_backpressure() -> None:
    summary = fleet.FleetSummary()
    summary.note_infrastructure("snapshot_lock_timeout")
    raw = json.dumps(summary.to_dict()).encode() + b"\n"
    assert isinstance(portfolio_cli.parse_episode_infra_error(0, raw), portfolio_cli._Backpressure)
    summary.note_infrastructure("ledger_unavailable")
    raw = json.dumps(summary.to_dict()).encode() + b"\n"
    reason = portfolio_cli.parse_episode_infra_error(0, raw)
    assert reason == "ledger_unavailable" and not isinstance(reason, portfolio_cli._Backpressure)
