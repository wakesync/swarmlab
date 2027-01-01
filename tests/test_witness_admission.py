"""Coordinator leases, real independent clients, and fleet/portfolio wiring."""

from __future__ import annotations

import json
import multiprocessing
import signal
import threading
import time
import uuid
from collections.abc import Generator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock

import pytest

from swarmlab.cluster import fleet_runner
from swarmlab.cluster.fleet_runner import (
    FleetConfig,
    FleetRunner,
    FleetTask,
    NodePool,
    build_parser,
)
from swarmlab.cluster.live_gate import PatchGuardGate
from swarmlab.cluster.portfolio_cli import (
    HillConfig,
    PortfolioDaemonApp,
    PortfolioManifest,
    SubprocessDispatchRunner,
    WorkerBootstrap,
    load_manifest,
    parse_episode_infra_error,
)
from swarmlab.cluster.registry import WorkerRegistry
from swarmlab.cluster.witness_admission import (
    AdmissionTiming,
    AdmittedWitnessClient,
    WitnessAdmissionGate,
    WitnessAdmissionTimeoutError,
)
from swarmlab.contracts import LedgerStore, ProblemSpec
from swarmlab.harness.live_agent import (
    GateDecision,
    RemoteWorkerClient,
    RepoSource,
    WitnessScreenPolicy,
    sha256_utf8,
)
from swarmlab.telemetry.store import TelemetryStore
from test_live_agent_and_rlvr import FakeWorker
from test_portfolio_cli import _noop_poller, assert_pauses
from test_run1_staging import _fleet_args
from test_two_stage_witness import (
    ScriptedChatClient,
    StubWorker,
    _make_problem,
    _sample_patch,
    _tool_turn,
)


class Worker(FakeWorker):
    active = peak = busy = 0

    def route(self, method: str, path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if path == "/v1/health":
            status, data = super().route(method, path, body)
            data["active_verifies"] = self.active
            return status, data
        assert path == "/v1/verify"
        cmd = str(body["verify_cmd"])
        with self.lock:
            if self.busy:
                self.busy -= 1
                return 429, {"error": "busy"}
            self.active += 1
            self.peak = max(self.active, self.peak)
            self.verifies.append(cmd)
        try:
            self.release.wait(5)
            time.sleep(0.008)
        finally:
            with self.lock:
                self.active -= 1
        return 200, {
            "node": self.node,
            "daemon_id": self.daemon_id,
            "environment_digest": self.environment_digest,
            "base_sha": body["base_sha"],
            "patch_sha256": sha256_utf8(body["patch"]),
            "verify_cmd_sha256": sha256_utf8(cmd),
            "runner_receipt": {
                "run_id": uuid.uuid4().hex,
                "node": self.node,
                "exit_code": 0,
                "stdout": "",
                "stderr": "",
                "vm_wall_ms": 8,
                "total_ms": 10,
                "timed_out": False,
                "network_mode": "none",
                "rootfs_read_only": True,
                "guest_uid": 1000,
                "network_interfaces": 0,
                "firecracker_rc": 0,
            },
        }

    release: threading.Event


@pytest.fixture
def worker(tmp_path: Path) -> Generator[Worker]:
    server = Worker("verify", tmp_path, verify_slots=4)
    server.release = threading.Event()
    server.start()
    try:
        yield server
    finally:
        server.release.set()
        server.stop()


def _call(root: Path, url: str, limit: int, hill: str, timeout: float = 10) -> AdmissionTiming:
    timings: list[AdmissionTiming] = []
    client = AdmittedWitnessClient(
        RemoteWorkerClient(url),
        gate=WitnessAdmissionGate(root, limit=limit, poll_interval_s=0.005),
        host="VERIFY",
        group=hill,
        timeout_s=timeout,
        on_timing=timings.append,
    )
    client.verify(None, "a" * 40, "diff", hill, timeout_s=15, vcpus=1)
    return timings[0]


def _until(predicate: Any) -> None:
    deadline = time.monotonic() + 8
    while not predicate():
        assert time.monotonic() < deadline
        time.sleep(0.005)


@pytest.mark.slow
def test_eight_children_per_limit(worker: Worker, tmp_path: Path) -> None:
    # Reuse eight independent interpreters to amortize CI startup cost. Hold
    # the first wave until K arrive so the test cannot pass by serial execution.
    ctx = multiprocessing.get_context("forkserver")
    with ctx.Pool(8) as pool:
        for limit in (1, 2, 4):
            worker.release.clear()
            worker.peak = 0
            batch = pool.starmap_async(
                _call,
                [(tmp_path / str(limit), worker.url, limit, str(i % 4)) for i in range(8)],
                chunksize=1,
            )
            _until(lambda k=limit: worker.peak >= k)
            worker.release.set()
            timings = batch.get(timeout=12)
            assert worker.peak == limit
            assert all(t.outcome == "ok" and not t.retries_429 for t in timings)
            assert all(t.verify_wall_ms >= 7 for t in timings)
    assert len(worker.verifies) == 24


@pytest.mark.slow
@pytest.mark.parametrize("sig", [signal.SIGKILL, signal.SIGTERM])
def test_dead_holder_and_orphan(worker: Worker, tmp_path: Path, sig: signal.Signals) -> None:
    victim = multiprocessing.get_context("forkserver").Process(
        target=_call, args=(tmp_path, worker.url, 1, "a")
    )
    victim.start()
    try:
        _until(lambda: worker.active == 1)
        if sig == signal.SIGKILL:
            victim.kill()
        else:
            victim.terminate()
        victim.join(3)
        assert victim.exitcode == -sig
        with WitnessAdmissionGate(tmp_path).acquire("verify", group="probe", timeout_s=1):
            assert worker.active == 1
        with pytest.raises(WitnessAdmissionTimeoutError):
            _call(tmp_path, worker.url, 1, "b", 0.08)
        assert worker.verifies == ["a"]
        worker.release.set()
        assert _call(tmp_path, worker.url, 1, "b").outcome == "ok"
        assert worker.peak == 1
    finally:
        if victim.is_alive():
            victim.kill()
        victim.join(3)


def test_hill_rotation_and_fifo(tmp_path: Path) -> None:
    gate = WitnessAdmissionGate(tmp_path, poll_interval_s=0.005)
    order: list[str] = []

    def run(label: str) -> None:
        with gate.acquire("verify", group=label[0], timeout_s=3):
            order.append(label)

    with ThreadPoolExecutor(6) as pool:
        with gate.acquire("verify", group="blocker"):
            jobs: list[Future[None]] = []
            for label in ("a1", "a2", "a3", "a4", "b1", "c1"):
                jobs.append(pool.submit(run, label))
                _until(lambda: len(list(gate.host_dir("verify").glob("wait-*"))) == len(jobs))
        for job in jobs:
            job.result()
    assert order == ["a1", "b1", "c1", "a2", "a3", "a4"]


def test_busy_retry_and_deadline(worker: Worker, tmp_path: Path) -> None:
    worker.release.set()
    worker.busy = 1
    timing = _call(tmp_path, worker.url, 1, "a")
    assert timing.retries_429 == 1 and timing.queue_wait_ms >= 45
    assert timing.verify_wall_ms >= 7
    worker.busy = 100
    with pytest.raises(WitnessAdmissionTimeoutError):
        _call(tmp_path, worker.url, 1, "a", 0.09)
    with WitnessAdmissionGate(tmp_path).acquire("verify", group="b", timeout_s=1):
        assert worker.verifies == ["a"]


class HostileGate(PatchGuardGate):
    def inspect(self, problem: ProblemSpec, patch_diff: str) -> GateDecision:
        # The isolated scan interpreter can import production gates, not test classes.
        return PatchGuardGate().inspect(problem, patch_diff)

    @property
    def hostile_commands(self) -> tuple[str, ...]:
        return ("hostile --swarmlab-hostile-v1",)


@pytest.mark.parametrize(
    "mode",
    [
        "off",
        "normal",
        "screen-timeout",
        "verify-timeout",
        "signal",
        "restart",
        "bad-result",
        "probe",
        "late",
        "bad-dir",
    ],
)
def test_fleet(
    tmp_path: Path, mode: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    problem = _make_problem()
    work = StubWorker("work", "d1", problem.base_sha, _sample_patch())
    witness = StubWorker("verify", "d2", problem.base_sha)

    def replay(cmd: str, _: str) -> tuple[int, str, bool, bool]:
        if cmd == "hostile --swarmlab-hostile-v1":
            return 42, "SWARMLAB-HOSTILE-V1 REJECT\n", False, True
        return 0, '{"score":0.5}', False, True

    witness.verify_handler = replay
    clients = {"work": work, "verify": witness}
    pool = NodePool(
        list(clients),
        witness_host="verify",
        client_factory=lambda url: cast(RemoteWorkerClient, clients[url]),
    )
    turns = [
        _tool_turn("write_file", {"path": "app.py", "content": "VALUE = 2"}),
        _tool_turn("finish", {"summary": "done"}, "second"),
    ]
    root = tmp_path / "admission"
    telemetry = tmp_path / "telemetry.sqlite"
    cfg = FleetConfig(
        tasks=(FleetTask(problem, RepoSource(repo_path="/repo"), HostileGate()),),
        worker_urls=tuple(clients),
        llm_factory=lambda _: ScriptedChatClient(turns),
        ledger_root=tmp_path / "ledger",
        concurrency=1,
        require_worker_token=False,
        witness_host="verify",
        min_witness_replicates=3,
        witness_screen=None if mode == "verify-timeout" else WitnessScreenPolicy(("screen",)),
        witness_admission_dir=None if mode == "off" else root,
        # Dedicated timeout/wait modes exercise the 0.1s deadline; signal tests
        # graceful stop draining and needs headroom against CI scheduling jitter.
        witness_admission_timeout_s=5.0 if mode == "signal" else 0.1,
        telemetry_db=telemetry,
    )
    if mode == "late":
        from swarmlab.cluster.fleet_board import FleetBoardConfig
        from test_fleet_dvr_board import RUN_KEY

        # Third replicate waits 150ms, beyond both ordinary wait and old board cap.
        board = FleetBoardConfig(db_path=tmp_path / "board.db", keypair=RUN_KEY, lease_ttl_s=0.2)
        cfg = replace(cfg, board=board)
    if mode == "bad-dir":
        root.touch()
        with pytest.raises(OSError):
            FleetRunner(cfg, pool=pool)
        return
    runner = FleetRunner(cfg, pool=pool)
    if mode == "bad-result":

        def bad_result(cmd: str, _: str):
            witness.daemon_id = "replacement"
            return 0, '{"score":0.5}', False, True

        witness.verify_handler = bad_result
        start = time.monotonic()
        runner.run()
        target = next(n for n in pool.nodes if n.url == "verify")
        assert start + 30 <= target.witness_retry_at <= time.monotonic() + 30
        assert target.inflight == 0 and len(witness.verify_cmds) == 1
        assert not LedgerStore(cfg.ledger_root).list_receipts()
        return
    probes: list[bool] = []
    signal_stop_trace: list[str] = []
    if mode in ("signal", "restart", "probe", "late"):
        original = witness.health

        def health():
            if mode == "late" and len(witness.verify_cmds) == 5:
                probes.append(True)
                if len(probes) in (2, 3):
                    return replace(original(), active_verifies=1)
            elif len(witness.verify_cmds) == 3 and mode != "late":
                probes.append(True)
                if mode == "restart" and len(probes) == 2:
                    witness.daemon_id = "replacement"
                if mode == "probe" and len(probes) == 2:
                    raise OSError("transient")
            return original()

        witness.health = health  # type: ignore[method-assign]
        if mode == "signal":

            def handler(cmd: str, _: str) -> tuple[int, str, bool, bool]:
                call_index = len(witness.verify_cmds)
                if call_index == 2:
                    signal_stop_trace.append("stop_enter")
                    runner.stop("signal")
                    signal_stop_trace.append("stop_returned")
                result = replay(cmd, _)
                if call_index >= 2:
                    signal_stop_trace.append(f"replay_cmd_{call_index}")
                return result

            witness.verify_handler = handler
        if mode == "restart":
            summary = runner.run()
            assert len(witness.verify_cmds) == 3
            assert not LedgerStore(cfg.ledger_root).list_receipts()
            wire = json.dumps(summary.to_dict()).encode()
            assert parse_episode_infra_error(0, wire) == "witness_admission_error"
            return
    if mode.endswith("timeout"):
        monkeypatch.setattr(fleet_runner, "config_from_args", Mock(return_value=cfg))
        monkeypatch.setattr(fleet_runner, "FleetRunner", Mock(return_value=runner))
        with WitnessAdmissionGate(root).acquire("verify", group="other"):
            code = fleet_runner.main(_fleet_args(tmp_path))
        summary = runner.summary
        out, err = capsys.readouterr()
        assert summary.errors == summary.witness_admission_timeouts == 1
        assert not summary.submitted and not summary.rejected and not witness.verify_cmds
        assert not LedgerStore(cfg.ledger_root).list_receipts()
        assert not runner._relay[problem.problem_id].stalls
        # The model turns are paid, so a full queue must not restart the hill forever.
        reason = "Witness queue timeout after paid work"
        assert (code, summary.stop_reason, err) == (1, reason, f"error: {reason}\n")
        assert summary.to_dict()["witness_admission"] == json.loads(out)["witness_admission"]
        assert_pauses(out, err, code)
        summary.paid_work = False
        _assert_no_stall(json.dumps(summary.to_dict()))
        return
    summary = runner.run()
    diag = (
        f"mode={mode} summary={summary.to_dict()} "
        f"errors={summary.errors} "
        f"admission_timeouts={summary.witness_admission_timeouts} "
        f"stale_patches_saved={summary.stale_patches_saved} "
        f"infrastructure_error={summary.infrastructure_error!r} "
        f"last_timeout={summary.last_timeout!r} "
        f"slot_failures={summary.slot_failures!r} "
        f"verify_cmds={witness.verify_cmds!r} "
        f"signal_stop_trace={signal_stop_trace!r}"
    )
    if mode == "signal":
        assert signal_stop_trace == [
            "stop_enter",
            "stop_returned",
            "replay_cmd_2",
            "replay_cmd_3",
            "replay_cmd_4",
            "replay_cmd_5",
            "replay_cmd_6",
            "replay_cmd_7",
        ], diag
        assert summary.errors == 0, diag
        assert summary.witness_admission_timeouts == 0, diag
        assert summary.infrastructure_error is None, diag
        assert not summary.slot_failures, diag
        assert summary.stop_reason == "signal", diag
    if mode in ("probe", "late"):
        assert len(probes) >= 3, diag
    assert summary.passed == summary.promoted == 1, diag
    assert len(witness.verify_cmds) == 7, diag
    if mode == "off":
        assert not root.exists() and "witness_admission" not in summary.to_dict(), diag
        return
    with TelemetryStore(telemetry) as store:
        events = [
            e.payload
            for e in store.iter_events(cfg.run_id)
            if e.payload.get("event") == "witness.admission"
        ]
    assert [e["stage"] for e in events] == ["screen", *(["verify", "hostile"] * 3)], (
        f"{diag} events={events!r}"
    )
    assert summary.witness_admission_runs == 7, f"{diag} events={events!r}"


def _assert_no_stall(summary: str) -> None:
    registry = WorkerRegistry()
    hill = HillConfig("hill", "problem", max_slots=1)
    manifest = PortfolioManifest(
        hills=(hill,), workers=(WorkerBootstrap("work", "http://127.0.0.1:8000"),)
    )
    apps: list[PortfolioDaemonApp] = []
    dispatcher = SubprocessDispatchRunner(
        {hill.hill_id: hill},
        lambda h, imp, w, e, d: apps[0]._on_subprocess_complete(h, imp, w, e, d),
        on_error=lambda h, w, e, d, t: apps[0]._on_subprocess_error(h, w, e, d, t),
        command_builder=lambda _h, _w, _url: ["/bin/echo", summary],
        epoch_resolver=registry.epoch,
    )
    app = PortfolioDaemonApp(
        manifest, registry=registry, health_poller=_noop_poller(registry), dispatcher=dispatcher
    )
    apps.append(app)
    try:
        app.run_tick()
        assert dispatcher.wait_all(timeout_s=3)
        result = app.supervisor.get_hill("hill")
        assert result.infra_error_count == result.consecutive_infra_errors == 0
        assert result.backpressure_count == 1
        assert result.consecutive_stalls == result.active_slots == 0
    finally:
        app.close()


def test_policy(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="admission"):
        SubprocessDispatchRunner(
            {},
            lambda h, i, w, e, d: None,
            command_template=("echo",),
            witness_admission_dir=str(tmp_path),
        )


def test_startup(tmp_path: Path) -> None:
    bad = tmp_path / "file"
    bad.touch()
    with pytest.raises(ValueError, match="admission"):
        PortfolioDaemonApp(
            PortfolioManifest(hills=(HillConfig("h", "p"),), witness_admission_dir=str(bad))
        )


def test_limit(tmp_path: Path) -> None:
    with (
        WitnessAdmissionGate(tmp_path).acquire("verify", group="a"),
        pytest.raises(ValueError, match=rf"limit.*{tmp_path}.*1.*2"),
        WitnessAdmissionGate(tmp_path, limit=2).acquire("verify", group="b"),
    ):
        pytest.fail("mixed limits")


def test_frozen(tmp_path: Path) -> None:
    import fcntl
    import os

    gate = WitnessAdmissionGate(tmp_path)
    root = gate.host_dir("verify")
    root.mkdir()
    ticket = root / "wait-000.a"
    with ticket.open("xb") as frozen:
        fcntl.flock(frozen, fcntl.LOCK_EX)
        os.utime(ticket, (1, 1))
        with gate.acquire("verify", group="b", timeout_s=0.1):
            assert ticket.exists()


def test_probe_bounds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import swarmlab.cluster.witness_admission as admission

    monkeypatch.setattr(admission, "PROBE_GRACE_S", 0.03, raising=False)
    worker = StubWorker("verify", "d2", _make_problem().base_sha)
    events: list[AdmissionTiming] = []
    client = AdmittedWitnessClient(
        cast(RemoteWorkerClient, worker),
        gate=WitnessAdmissionGate(tmp_path),
        host="verify",
        group="a",
        timeout_s=0.5,
        on_timing=events.append,
    )

    def dead():
        raise OSError("offline")

    monkeypatch.setattr(worker, "health", dead)
    with pytest.raises(admission.WitnessAdmissionError):
        client.verify(None, None, "", "verify", timeout_s=1)
    assert events[-1].queue_wait_ms < 300
    assert events[-1].outcome == "error"

    # A pending first probe is not a failed probe when the call budget expires.
    monkeypatch.setattr(admission, "PROBE_GRACE_S", 60)
    monkeypatch.setattr(worker, "health", lambda: time.sleep(0.06))
    client.episode_deadline = time.monotonic() + 0.02
    with pytest.raises(WitnessAdmissionTimeoutError):
        client.verify(None, None, "", "verify", timeout_s=1)
    assert events[-1].outcome == "timeout"


def test_budget(tmp_path: Path) -> None:
    gate = WitnessAdmissionGate(tmp_path)
    assert gate.default_timeout_s == 7200
    client = AdmittedWitnessClient(
        cast(RemoteWorkerClient, object()),
        gate=gate,
        host="verify",
        group="a",
        timeout_s=7200,
        on_timing=lambda _: None,
    )
    assert client.wait_budget() == 7200
    client.completed_primary = True
    assert 7200 < client.wait_budget() <= 28800
    client.episode_deadline = time.monotonic() + 1
    assert 0 < client.wait_budget() <= 1
    client.episode_deadline = time.monotonic()
    assert client.wait_budget() == 0


def test_manifest_propagates_one_policy(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    hills = [
        {
            "hill_id": name,
            "problem_id": "p",
            "problem_path": "p.json",
            "ledger_dir": name,
            "model": "test:free",
            "max_budget_usd": 1,
            "extra_args": ["--witness-host", "verify"],
        }
        for name in ("alpha", "beta")
    ]
    path.write_text(json.dumps({"witness_admission_dir": str(tmp_path), "hills": hills}))
    app = PortfolioDaemonApp(load_manifest(path))
    assert isinstance(app.dispatcher, SubprocessDispatchRunner)
    for name in ("alpha", "beta"):
        argv = app.dispatcher._build_argv(name, "w", "http://127.0.0.1:8000")
        args = build_parser().parse_args(argv[3:])
        assert args.witness_admission_dir == tmp_path
        assert args.witness_admission_limit == 1
        assert args.witness_admission_group == name
