import contextlib
import fcntl
import io
import json
import multiprocessing as mp
import os
import signal
import sqlite3
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from swarmlab.cluster import fleet_runner as fleet
from swarmlab.cluster import portfolio_cli
from swarmlab.cluster.portfolio_daemon import PortfolioSupervisor
from swarmlab.cluster.registry import WorkerRecord, WorkerRegistry
from swarmlab.contracts import (
    EvidenceLevel,
    LedgerStore,
    ProblemSpec,
    VerificationReceipt,
    compute_receipt_id,
)
from swarmlab.core import relay
from swarmlab.core.portfolio import HillSpec, PoolHeadroom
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


def _three_distinct_receipts(base: VerificationReceipt) -> list[VerificationReceipt]:
    out: list[VerificationReceipt] = []
    base_val = base.metric_value if base.metric_value is not None else 5.0
    for idx, delta in enumerate((-0.1, 0.0, 0.1)):
        draft = base.model_copy(
            update={"metric_value": round(base_val + delta, 4), "duration_seconds": 1.0 + idx}
        )
        out.append(draft.model_copy(update={"receipt_id": compute_receipt_id(draft)}))
    return out


def _kill_child_at_step(root: Path, step: str) -> None:
    cfg = _make_config(root)
    problem_spec = cfg.tasks[0].problem
    outcome = _make_outcome(cfg, "kill_step.rs", 7.0, replicates=3, save_to_ledger=False)
    assert outcome.attempt and outcome.receipt
    receipts = _three_distinct_receipts(outcome.receipt)

    def kill_me() -> None:
        os.kill(os.getpid(), signal.SIGKILL)

    patcher = pytest.MonkeyPatch()
    if step == "after_stage":
        real_stage = live_agent._stage_pending_batch

        def hook_stage(*a: Any, **k: Any) -> Any:
            res = real_stage(*a, **k)
            kill_me()
            return res

        patcher.setattr(live_agent, "_stage_pending_batch", hook_stage)
    elif step == "after_save_attempt":
        real_attempt = live_agent._save_attempt_idempotent

        def hook_attempt(*a: Any, **k: Any) -> Any:
            res = real_attempt(*a, **k)
            kill_me()
            return res

        patcher.setattr(live_agent, "_save_attempt_idempotent", hook_attempt)
    elif step == "after_first_receipt":
        real_receipt1 = live_agent._save_receipt_idempotent
        count1 = 0

        def hook_receipt1(*a: Any, **k: Any) -> Any:
            nonlocal count1
            res = real_receipt1(*a, **k)
            count1 += 1
            if count1 == 1:
                kill_me()
            return res

        patcher.setattr(live_agent, "_save_receipt_idempotent", hook_receipt1)
    elif step == "after_all_receipts":
        real_receipt3 = live_agent._save_receipt_idempotent
        count3 = 0

        def hook_receipt3(*a: Any, **k: Any) -> Any:
            nonlocal count3
            res = real_receipt3(*a, **k)
            count3 += 1
            if count3 == 3:
                kill_me()
            return res

        patcher.setattr(live_agent, "_save_receipt_idempotent", hook_receipt3)
    elif step == "after_publish_batch":
        real_pub = live_agent.publish_batch

        def hook_pub(*a: Any, **k: Any) -> Any:
            res = real_pub(*a, **k)
            kill_me()
            return res

        patcher.setattr(live_agent, "publish_batch", hook_pub)
    elif step == "after_finalize_before_unlink":
        real_fin = live_agent._finalize_batch_artifacts

        def hook_fin(*a: Any, **k: Any) -> Any:
            res = real_fin(*a, **k)
            kill_me()
            return res

        patcher.setattr(live_agent, "_finalize_batch_artifacts", hook_fin)
    else:
        raise ValueError(step)

    live_agent.record_live_attempt(
        cfg.ledger_root,
        problem_spec,
        outcome.attempt,
        receipts[0],
        [],
        "kill-step prompt",
        {"step": step},
        additional=receipts[1:],
        evidence_floor=cfg.evidence_floor,
        policy=relay.Policy(0.0, 0.0, 3),
    )


def test_snapshot_boundaries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert Path(fleet.__file__).resolve().is_relative_to(Path(__file__).resolve().parents[1])
    cfg = _make_config(tmp_path)
    runner = fleet.FleetRunner(cfg)
    problem_spec = cfg.tasks[0].problem
    original = fleet._save_archive
    calls: list[str] = []

    def save(*args: Any, **kwargs: Any) -> None:
        assert_owned(_default_path(cfg))
        calls.append("save")
        original(*args, **kwargs)

    monkeypatch.setattr(fleet, "_save_archive", save)
    runner._account(problem_spec, _make_outcome(cfg, "a.rs", 5.0))
    runner._account(problem_spec, _make_outcome(cfg, "b.rs", 6.0))
    runner._account(problem_spec, _make_outcome(cfg, "c.rs", 7.0))
    assert runner._archive and len(runner._archive.entries) == 3

    load_raw = live_agent._load_relay_batches_raw

    def check(*args: Any, **kwargs: Any) -> Any:
        assert_owned(_default_path(cfg))
        assert_owned(cfg.ledger_root / "relay" / f"{problem_spec.problem_id}.json")
        calls.append("read")
        return load_raw(*args, **kwargs)

    monkeypatch.setattr(live_agent, "_load_relay_batches_raw", check)
    runner._init_niche_archive()
    assert "save" in calls
    # Blocker 4: startup reconciles all 3 niche entries under a single relay lock acquisition.
    assert calls.count("read") == 1


def test_missing_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _make_config(tmp_path)
    runner = fleet.FleetRunner(cfg)
    problem_spec = cfg.tasks[0].problem
    runner._account(problem_spec, _make_outcome(cfg))
    _, reservation = runner._prepare_episode_frontier_hint(problem_spec, 0)
    assert reservation
    events: list[str] = []

    def emit(kind: str, *_: object) -> None:
        events.append(kind)

    monkeypatch.setattr(runner, "_emit", emit)
    _default_path(cfg).unlink()
    runner._commit_niche_reservation(reservation)
    runner._account(problem_spec, _make_outcome(cfg, "second.rs"))
    assert events.count("niche.error") == 2
    assert not _default_path(cfg).exists()


def test_deadline_and_cancel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "snapshot"
    with (
        file_lock.snapshot_lock(path),
        pytest.raises(file_lock.SnapshotLockTimeoutError, match="snapshot"),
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
    pending_dir = cfg.ledger_root / live_agent.PENDING_BATCHES_DIR / cfg.tasks[0].problem.problem_id
    assert not pending_dir.exists() or not list(pending_dir.glob("*.json"))


def test_publication_timeout_preserves_pending_batch_for_recovery(
    tmp_path: Path,
    problem: ProblemSpec,
    workers: list[FakeWorker],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blocker 1: an uncancelled publication lock timeout never loses finished verification."""
    ledger = tmp_path / "ledger"
    relay_path = ledger / "relay" / f"{problem.problem_id}.json"
    real_record = live_agent.record_live_attempt
    hold_started = threading.Event()
    release_hold = threading.Event()
    seen_timeouts: list[float] = []

    def hold_relay() -> None:
        with file_lock.snapshot_lock(relay_path):
            hold_started.set()
            release_hold.wait(10.0)

    holder = threading.Thread(target=hold_relay, daemon=True)

    def contended_record(*args: Any, **kwargs: Any) -> Any:
        seen_timeouts.append(kwargs.get("timeout", file_lock.PUBLICATION_LOCK_TIMEOUT_S))
        holder.start()
        assert hold_started.wait(5.0)
        return real_record(*args, **{**kwargs, "timeout": 0.05})

    monkeypatch.setattr(live_agent, "record_live_attempt", contended_record)
    agent = live_agent.LiveMicroVMAgent(
        problem=problem,
        llm=ScriptedChat(5),
        gate=PatchGuardGate(),
        worker=live_agent.RemoteWorkerClient(workers[0].url, token=WORKER_TOKEN),
        witness=live_agent.RemoteWorkerClient(workers[1].url, token=WORKER_TOKEN),
        ledger_root=ledger,
        policy=relay.Policy(0.0, 0.0, 3),
    )
    try:
        outcome = agent.run()
    finally:
        release_hold.set()
        if holder.is_alive():
            holder.join(5.0)

    assert seen_timeouts == [file_lock.PUBLICATION_LOCK_TIMEOUT_S]
    assert file_lock.PUBLICATION_LOCK_TIMEOUT_S >= 60.0
    assert outcome.status == "worker_error" and outcome.verdict is None
    assert outcome.infrastructure_error == file_lock.SNAPSHOT_LOCK_TIMEOUT_REASON
    assert outcome.error and "infrastructure" in outcome.error
    # Receipts were NOT written early into receipts/; pending batch sits outside receipts/.
    assert not LedgerStore(ledger).list_receipts()
    pending_dir = ledger / live_agent.PENDING_BATCHES_DIR / problem.problem_id
    pending_files = list(pending_dir.glob("*.json"))
    assert len(pending_files) == 1

    # Any later lock holder recovers the full 3-replicate batch idempotently.
    seed, _, batches, _ = live_agent.guarded_frontier(
        ledger, problem, EvidenceLevel.LIMITED, relay.Policy(0.0, 0.0, 3)
    )
    assert seed is not None and seed.metric == 5.0 and seed.witness_replicates == 3
    assert len(batches) == 1 and len(batches[0]) == 3
    assert len(LedgerStore(ledger).list_attempts()) == 1
    assert len(LedgerStore(ledger).list_trajectories()) == 1
    assert len(list((ledger / live_agent.TRANSCRIPTS_DIR).glob("*.json"))) == 1
    assert not list(pending_dir.glob("*.json"))


def test_forced_cancellation_discards_pending_batch_against_sibling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blocker 1: forced cancellation discards owned pending batch; siblings never publish it."""
    cfg = _make_config(tmp_path)
    problem_spec = cfg.tasks[0].problem
    outcome = _make_outcome(cfg, "cancelled.rs", 8.0, replicates=3, save_to_ledger=False)
    assert outcome.attempt and outcome.receipt
    receipts = _three_distinct_receipts(outcome.receipt)
    relay_path = cfg.ledger_root / "relay" / f"{problem_spec.problem_id}.json"

    waiting_on_relay = threading.Event()
    cancel_now = threading.Event()
    real_lock = live_agent.snapshot_lock

    @contextlib.contextmanager
    def observing_lock(path: Path, **kw: Any) -> Any:
        if path == relay_path:
            waiting_on_relay.set()
        with real_lock(path, **kw):
            yield

    monkeypatch.setattr(live_agent, "snapshot_lock", observing_lock)
    writer_exc: list[BaseException] = []

    attempt = outcome.attempt
    assert attempt is not None

    def writer() -> None:
        try:
            live_agent.record_live_attempt(
                cfg.ledger_root,
                problem_spec,
                attempt,
                receipts[0],
                [],
                "cancel prompt",
                {},
                additional=receipts[1:],
                evidence_floor=cfg.evidence_floor,
                policy=relay.Policy(0.0, 0.0, 3),
                cancelled=cancel_now.is_set,
            )
        except BaseException as exc:
            writer_exc.append(exc)

    with real_lock(relay_path):
        thread = threading.Thread(target=writer, daemon=True)
        thread.start()
        assert waiting_on_relay.wait(5.0)
        pending_dir = cfg.ledger_root / live_agent.PENDING_BATCHES_DIR / problem_spec.problem_id
        pending_files = list(pending_dir.glob("*.json"))
        assert len(pending_files) == 1
        # Simulate open-before-unlink race: sibling holds an fd to the pending inode before cancel.
        raced_fd = os.open(pending_files[0], os.O_RDWR | os.O_NOFOLLOW)
        try:
            # While writer is alive holding LOCK_EX, sibling recovery skips the owned batch.
            live_agent._recover_pending_batches_locked(cfg.ledger_root, problem_spec, [], {}, {})
            assert not LedgerStore(cfg.ledger_root).list_receipts()
            # Trigger forced cancellation while relay lock is still held.
            cancel_now.set()
            thread.join(5.0)
            assert not thread.is_alive()
            assert len(writer_exc) == 1 and isinstance(writer_exc[0], live_agent.ReplayDeferred)
            # Pending file was unlinked under LOCK_EX; raced fd now observes st_nlink == 0.
            fcntl.flock(raced_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert os.fstat(raced_fd).st_nlink == 0
        finally:
            os.close(raced_fd)

    # Subsequent sibling lock holder sees nothing to recover.
    seed, _, batches, _ = live_agent.guarded_frontier(
        cfg.ledger_root, problem_spec, cfg.evidence_floor, relay.Policy(0.0, 0.0, 3)
    )
    assert seed is None
    assert batches == []
    assert not LedgerStore(cfg.ledger_root).list_receipts()
    assert not LedgerStore(cfg.ledger_root).list_attempts()


def test_corrupt_pending_batch_quarantined(tmp_path: Path) -> None:
    """Recovery validates pending content hashes and quarantines corrupt entries without blocking."""
    cfg = _make_config(tmp_path)
    problem_spec = cfg.tasks[0].problem
    good = _make_outcome(cfg, "good.rs", 9.0, replicates=3, save_to_ledger=False)
    bad = _make_outcome(cfg, "bad.rs", 10.0, replicates=3, save_to_ledger=False)
    assert good.attempt and good.receipt and bad.attempt and bad.receipt
    good_receipts = _three_distinct_receipts(good.receipt)
    bad_receipts = _three_distinct_receipts(bad.receipt)

    good_batch = live_agent._make_pending_batch(
        problem=problem_spec,
        attempt=good.attempt,
        samples=good_receipts,
        steps=[],
        prompt_text="good",
        transcript={},
        evidence_floor=cfg.evidence_floor,
        policy=relay.Policy(0.0, 0.0, 3),
        effective_baseline=None,
    )
    good_path, good_fd = live_agent._stage_pending_batch(cfg.ledger_root, problem_spec, good_batch)
    os.close(good_fd)

    # Write a tampered pending batch whose metric was edited after hashing.
    bad_batch = live_agent._make_pending_batch(
        problem=problem_spec,
        attempt=bad.attempt,
        samples=bad_receipts,
        steps=[],
        prompt_text="bad",
        transcript={},
        evidence_floor=cfg.evidence_floor,
        policy=relay.Policy(0.0, 0.0, 3),
        effective_baseline=None,
    )
    bad_payload = json.loads(live_agent._encode_pending_batch(bad_batch))
    bad_payload["receipts"][0]["metric_value"] = 999.0
    bad_path = good_path.with_name(f"{bad_batch.batch_id}.json")
    bad_path.write_text(json.dumps(bad_payload), encoding="utf-8")

    seed, _, batches, _ = live_agent.guarded_frontier(
        cfg.ledger_root, problem_spec, cfg.evidence_floor, relay.Policy(0.0, 0.0, 3)
    )
    assert seed is not None and seed.attempt_id == good.attempt.attempt_id
    assert len(batches) == 1 and len(batches[0]) == 3
    assert bad_path.with_name(f".corrupt-{bad_path.name}").exists()
    assert not good_path.exists()
    assert not bad_path.exists()


@pytest.mark.parametrize(
    "step",
    [
        "after_stage",
        "after_save_attempt",
        "after_first_receipt",
        "after_all_receipts",
        "after_publish_batch",
        "after_finalize_before_unlink",
    ],
)
def test_sigkill_at_every_publish_step_recovers_intact(tmp_path: Path, step: str) -> None:
    """SIGKILL at every step recovers cleanly without losing, duplicating, or splitting a batch."""
    cfg = _make_config(tmp_path)
    problem_spec = cfg.tasks[0].problem
    ctx = mp.get_context("fork")
    proc = ctx.Process(target=_kill_child_at_step, args=(tmp_path, step))
    proc.start()
    proc.join(15)
    assert proc.exitcode == -signal.SIGKILL

    # First sibling recovery restores the complete 3-replicate batch atomically.
    seed, _, batches, _ = live_agent.guarded_frontier(
        cfg.ledger_root, problem_spec, cfg.evidence_floor, relay.Policy(0.0, 0.0, 3)
    )
    assert seed is not None and seed.witness_replicates == 3
    assert len(batches) == 1 and len(batches[0]) == 3
    assert len(LedgerStore(cfg.ledger_root).list_receipts(problem_spec.problem_id)) == 3
    assert len(LedgerStore(cfg.ledger_root).list_attempts(problem_spec.problem_id)) == 1
    assert len(LedgerStore(cfg.ledger_root).list_trajectories(problem_spec.problem_id)) == 1
    assert len(list((cfg.ledger_root / live_agent.TRANSCRIPTS_DIR).glob("*.json"))) == 1
    pending_dir = cfg.ledger_root / live_agent.PENDING_BATCHES_DIR / problem_spec.problem_id
    assert not list(pending_dir.glob("*.json"))

    # Second recovery pass is a strict no-op (idempotent).
    seed2, _, batches2, _ = live_agent.guarded_frontier(
        cfg.ledger_root, problem_spec, cfg.evidence_floor, relay.Policy(0.0, 0.0, 3)
    )
    assert seed2 == seed and batches2 == batches


def test_post_witness_frontier_reads_use_long_cancellable_wait(
    tmp_path: Path,
    problem: ProblemSpec,
    workers: list[FakeWorker],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blocker 2: both post-screen and post-first-replicate frontier reads use long cancellable wait."""
    ledger = tmp_path / "ledger"
    calls: list[tuple[float, bool]] = []
    real_frontier = live_agent.guarded_frontier

    def spy_frontier(*args: Any, **kwargs: Any) -> Any:
        calls.append(
            (
                kwargs.get("timeout", file_lock.DEFAULT_LOCK_TIMEOUT_S),
                kwargs.get("cancelled") is not None,
            )
        )
        return real_frontier(*args, **kwargs)

    monkeypatch.setattr(live_agent, "guarded_frontier", spy_frontier)
    cancelled = threading.Event()
    agent = live_agent.LiveMicroVMAgent(
        problem=problem,
        llm=ScriptedChat(5),
        gate=PatchGuardGate(),
        worker=live_agent.RemoteWorkerClient(workers[0].url, token=WORKER_TOKEN),
        witness=live_agent.RemoteWorkerClient(workers[1].url, token=WORKER_TOKEN),
        ledger_root=ledger,
        policy=relay.Policy(0.0, 0.0, 3),
        witness_screen=live_agent.WitnessScreenPolicy(command=problem.verifier.command),
        replay_cancelled=cancelled.is_set,
    )
    outcome = agent.run()
    assert outcome.promoted and outcome.replicates == 3
    assert calls == [
        (file_lock.PUBLICATION_LOCK_TIMEOUT_S, True),
        (file_lock.PUBLICATION_LOCK_TIMEOUT_S, True),
    ]

    # Cancellation during a contended post-first-replicate read unwinds promptly without waiting 300s.
    relay_path = ledger / "relay" / f"{problem.problem_id}.json"
    cancel_flag = threading.Event()
    entered_read = threading.Event()

    def spy_cancel_frontier(*args: Any, **kwargs: Any) -> Any:
        entered_read.set()
        return real_frontier(*args, **kwargs)

    monkeypatch.setattr(live_agent, "guarded_frontier", spy_cancel_frontier)
    agent2 = live_agent.LiveMicroVMAgent(
        problem=problem,
        llm=ScriptedChat(6),
        gate=PatchGuardGate(),
        worker=live_agent.RemoteWorkerClient(workers[0].url, token=WORKER_TOKEN),
        witness=live_agent.RemoteWorkerClient(workers[1].url, token=WORKER_TOKEN),
        ledger_root=ledger,
        policy=relay.Policy(0.0, 0.0, 3),
        replay_cancelled=cancel_flag.is_set,
    )
    result_box: list[live_agent.LiveRunOutcome] = []
    with file_lock.snapshot_lock(relay_path):
        t = threading.Thread(target=lambda: result_box.append(agent2.run()), daemon=True)
        t.start()
        assert entered_read.wait(5.0)
        cancel_flag.set()
        t.join(5.0)
        assert not t.is_alive()
    assert len(result_box) == 1 and result_box[0].error == "witness replay cancelled"


def test_post_publish_refresh_timeout_finishes_accounting_and_niche(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blocker 3: post-publish _refresh_frontier timeout is non-fatal and finishes accounting."""
    cfg = _make_config(tmp_path)
    runner = fleet.FleetRunner(cfg)
    problem_spec = cfg.tasks[0].problem
    outcome = _make_outcome(cfg, "promoted.rs", 9.5, replicates=3, save_to_ledger=True)
    outcome.promoted = True
    outcome.marginal_delta = 8.5

    def refresh_timeout(*args: Any, **kwargs: Any) -> Any:
        raise file_lock.SnapshotLockTimeoutError("relay busy")

    monkeypatch.setattr(runner, "_refresh_frontier", refresh_timeout)
    runner._account(problem_spec, outcome)

    assert runner.summary.promoted == 1
    assert runner.summary.best[problem_spec.problem_id] == 9.5
    assert len(runner.summary.legs) == 1 and runner.summary.legs[0].improved is True
    assert runner._archive is not None
    assert "promoted.rs" in runner._archive.entries


def test_startup_timeout_reports_typed_backpressure_and_portfolio_stays_healthy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blocker 4 & item 6: startup lock timeout exits 0 with typed backpressure, never pausing hills."""

    class Args:
        status_port = None

    class FakeParser:
        def parse_args(self, _argv: list[str]) -> Args:
            return Args()

    def fake_config(_args: Any) -> None:
        return None

    def fake_parser() -> FakeParser:
        return FakeParser()

    def busy(_config: Any) -> Any:
        raise file_lock.SnapshotLockTimeoutError("Timed out waiting for snapshot lock")

    monkeypatch.setattr(fleet, "config_from_args", fake_config)
    monkeypatch.setattr(fleet, "build_parser", fake_parser)
    monkeypatch.setattr(fleet, "FleetRunner", busy)
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = fleet.main([])
    assert code == 0
    raw_out = stdout.getvalue().encode("utf-8")
    assert portfolio_cli.parse_episode_improved(code, raw_out) is False
    infra = portfolio_cli.parse_episode_infra_error(code, raw_out)
    assert isinstance(infra, portfolio_cli._Backpressure)
    assert str(infra) == file_lock.SNAPSHOT_LOCK_TIMEOUT_REASON

    # 10 consecutive lock-contention backpressure results never open the circuit or add stalls.
    reg = WorkerRegistry()
    reg.register(WorkerRecord("w1", "http://127.0.0.1:9", "cpu", frozenset(), 1))
    sup = PortfolioSupervisor(
        reg,
        portfolio_cli.DryRunDispatchRunner(),
        headroom_probe=lambda: PoolHeadroom(1, 1),
    )
    sup.reconcile_hills([HillSpec("h1", "toy", "cpu", infra_error_pause_threshold=5)])
    for _ in range(10):
        sup.record_episode_outcome(
            "h1",
            improved=False,
            errored=True,
            backpressure=True,
            stderr_tail=str(infra),
            release_slot=False,
        )
    hill = sup.list_hills()[0]
    assert hill.backpressure_count == 10
    assert hill.consecutive_infra_errors == 0
    assert hill.consecutive_stalls == 0
    assert not hill.circuit_open
    assert not hill.is_paused


def test_niche_insert_timeout_recovers_from_ledger(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Item 7: a niche insert skipped on archive lock timeout recovers from the ledger."""
    cfg = _make_config(tmp_path)
    runner = fleet.FleetRunner(cfg)
    problem_spec = cfg.tasks[0].problem
    outcome = _make_outcome(cfg, "recovered_niche.rs", 8.5, replicates=3, save_to_ledger=True)
    archive_path = _default_path(cfg)
    real_lock = fleet.snapshot_lock

    @contextlib.contextmanager
    def fail_archive_lock(path: Path, **kw: Any) -> Any:
        if path == archive_path:
            raise file_lock.SnapshotLockTimeoutError("archive busy")
        with real_lock(path, **kw):
            yield

    events: list[str] = []

    def record_event(kind: str, *_: object) -> None:
        events.append(kind)

    monkeypatch.setattr(runner, "_emit", record_event)
    monkeypatch.setattr(fleet, "snapshot_lock", fail_archive_lock)
    assert runner._insert_niche(problem_spec, outcome) is None
    assert "niche.error" in events
    assert runner._archive is not None and "recovered_niche.rs" not in runner._archive.entries

    # Restore lock; a subsequent runner startup recovers the skipped niche entry from the ledger.
    monkeypatch.setattr(fleet, "snapshot_lock", real_lock)
    restarted = fleet.FleetRunner(cfg)
    assert restarted._archive is not None
    assert "recovered_niche.rs" in restarted._archive.entries
    assert outcome.attempt is not None
    assert restarted._archive.entries["recovered_niche.rs"].attempt_id == outcome.attempt.attempt_id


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
