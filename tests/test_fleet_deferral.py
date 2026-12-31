"""A deferred episode keeps its number, problem and model until it starts.

Tests named ``test_control_*`` pin behavior that must not change; they also pass on the
code before the fix. Of the parametrized fault tests, some cases were already clean there.
Faults are injected and ordered with barriers and events, so no result depends on how long
something takes. A fault is raised before or after the real call: "after" stands for work
that was done although the caller only saw an error.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from asyncio import CancelledError
from collections import Counter
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pytest

from swarmlab.cluster import fleet_runner
from swarmlab.cluster.fleet_board import FleetBoard
from swarmlab.cluster.fleet_runner import (
    FleetConfig,
    FleetRunner,
    FleetTask,
    NodePool,
)
from swarmlab.cluster.gateway_lease import (
    ATTEMPT_ID_HEADER,
    TURN_KEY_HEADER,
    GatewayLeaseError,
    GatewayRoute,
    GatewaySlotBusyError,
    GatewaySlotLease,
    GatewaySlotPool,
    openai_gateway_client_factory,
)
from swarmlab.cluster.witness_admission import WitnessAdmissionGate
from swarmlab.contracts import EvidenceLevel, ModelInfo, ProblemSpec
from swarmlab.harness.live_agent import (
    ChatClient,
    LiveMicroVMAgent,
    RepoSource,
    WorkerError,
    WorkerHealth,
)
from swarmlab.telemetry.store import TelemetryStore
from test_fleet_dvr_board import _board_config
from test_gateway_lease import (
    MODEL,
    FakeAuthority,
    FakeWorkerClient,
    StubChat,
    Upstream,
    fleet_config,
    real_gateway,
)
from test_live_agent_and_rlvr import WORKER_TOKEN, FakeWorker, ScriptedChat
from test_live_agent_and_rlvr import problem as problem
from test_live_agent_and_rlvr import repo as repo
from test_live_agent_and_rlvr import workers as workers
from test_map_elites_fleet import _make_config, _make_healthy_pool, _make_outcome
from test_witness_lane import Line, spawn

WAIT_S = 20.0
WEIGHTS = {"p-a": 3, "p-b": 2, "p-c": 1}
PLAN = [problem for problem, weight in WEIGHTS.items() for _ in range(weight)]
MODELS = ("m0:free", "m1:free", "m2:free")

Admission = Callable[[int, str, int], str | None]


class RoomyWorker(FakeWorkerClient):
    """Enough capacity that only injected faults defer an episode."""

    def health(self) -> WorkerHealth:
        return replace(super().health(), max_sessions=64, verify_slots=64, jailed_verify=True)


@dataclass
class Trace:
    """Runs a fleet and records every claim, start and finish by episode number.

    ``admission(index, slot, attempt)`` returns None to admit, ``"defer"`` for a timed out
    worker pair, ``"busy"`` for gateway contention or ``"lost"`` for a failed lease.
    ``attempt`` counts the claims of that slot from zero.
    """

    tmp_path: Path
    admission: Admission = lambda index, slot, attempt: None
    nodes: tuple[str, ...] = ("n1", "n2")
    route: GatewayRoute | None = None
    claims: list[tuple[int, str]] = field(default_factory=list[tuple[int, str]])
    finished: list[tuple[str, str]] = field(default_factory=list[tuple[str, str]])
    leases: list[GatewaySlotLease] = field(default_factory=list[GatewaySlotLease])
    models: dict[str, str] = field(default_factory=dict[str, str])
    turn_keys: list[str] = field(default_factory=list[str])

    def runner(self, **config: Any) -> FleetRunner:
        def factory(index: int, token: str, headers: Mapping[str, str]) -> ChatClient:
            model = MODELS[index % len(MODELS)]
            self.models[headers[ATTEMPT_ID_HEADER]] = model
            info = ModelInfo(family="test", model_name=model, inference_mode="api")
            return StubChat(headers=headers, token=token, model_info=info)

        config = {"idle_backoff_s": 0.0, "acquire_timeout_s": WAIT_S, **config}
        base = fleet_config(
            self.tmp_path, self.route or GatewayRoute(FakeAuthority(), factory), **config
        )
        toy = base.tasks[0]
        tasks = tuple(
            replace(toy, problem=toy.problem.model_copy(update={"problem_id": p}), weight=w)
            for p, w in WEIGHTS.items()
        )
        nodes = {f"http://10.0.0.{i}:1": name for i, name in enumerate(self.nodes, 1)}
        pool = NodePool(
            list(nodes),
            client_factory=lambda url: RoomyWorker(url, nodes[url]),
            witness_hosts=base.witness_hosts,
        )
        runner = FleetRunner(replace(base, tasks=tasks), pool=pool)
        self._instrument(runner)
        return runner

    def _instrument(self, runner: FleetRunner) -> None:
        local = threading.local()
        attempts: Counter[str] = Counter()
        slots = runner.gateway_slots
        assert slots is not None
        run_episode, account = runner.run_episode, runner._account
        acquire, acquire_research = slots.acquire, runner.pool.acquire_research

        def traced_episode(index: int, slot: str) -> Any:
            self.claims.append((index, slot))
            attempt = attempts[slot]
            attempts[slot] += 1
            local.fault = lambda: self.admission(index, slot, attempt)
            return run_episode(index, slot)

        def traced_acquire(worker_slot: str, episode_id: str) -> GatewaySlotLease:
            local.verdict = local.fault()
            if local.verdict == "busy":
                raise GatewaySlotBusyError("injected")
            if local.verdict == "lost":
                raise GatewayLeaseError("injected")
            lease = acquire(worker_slot, episode_id)
            self.leases.append(lease)
            return lease

        def traced_pair(**kwargs: Any) -> Any:
            return None if local.verdict == "defer" else acquire_research(**kwargs)

        def traced_account(problem: Any, outcome: Any, **kwargs: Any) -> None:
            self.finished.append((outcome.leg_id, problem.problem_id))
            account(problem, outcome, **kwargs)

        runner.run_episode = traced_episode
        runner._account = traced_account
        slots.acquire = traced_acquire
        runner.pool.acquire_research = traced_pair

    def check_no_leaks(self, runner: FleetRunner) -> None:
        slots = runner.gateway_slots
        assert slots is not None
        assert slots.active_leases() == () and slots._active == {}
        assert not any(n.inflight or n.bookings for n in runner.pool.nodes)
        assert runner._active == {}
        assert all(c.active == 0 for c in fake_clients(runner))
        assert len(runner.summary.legs) == len(self.finished) == started(runner)
        assert runner.summary.episodes_started == runner.summary.episodes_finished
        # Every lease ever issued, abandoned or used, is refused from now on.
        for lease in self.leases:
            with pytest.raises(GatewayLeaseError, match="no longer active"), slots.attempt(lease):
                pass

    def check_plan(self, runner: FleetRunner, indexes: range | list[int]) -> None:
        """Exactly ``indexes`` started, once each, each with its own problem and model."""
        ids = {episode_id(runner, i): i for i in indexes}
        assert sorted(leg for leg, _ in self.finished) == sorted(ids)
        assert sorted(leg.leg_id for leg in runner.summary.legs) == sorted(ids)
        assert {leg: p for leg, p in self.finished} == {
            leg: PLAN[i % len(PLAN)] for leg, i in ids.items()
        }
        if self.route is None:
            assert self.models == {leg: MODELS[i % len(MODELS)] for leg, i in ids.items()}


def episode_id(runner: FleetRunner, index: int) -> str:
    return f"gw-run-{runner.generation}-{index:06d}"


def fake_clients(runner: FleetRunner) -> list[FakeWorkerClient]:
    clients = [n.client for n in runner.pool.nodes]
    return [c for c in clients if isinstance(c, FakeWorkerClient)]


def started(runner: FleetRunner) -> int:
    """Worker sessions really created: one for each started episode."""
    return sum(c.created for c in fake_clients(runner))


def test_control_without_deferral_order_and_ids_follow_the_plan(tmp_path: Path) -> None:
    trace = Trace(tmp_path)
    runner = trace.runner(concurrency=1, episodes=10)
    summary = runner.run()
    assert [index for index, _ in trace.claims] == list(range(10))
    assert [leg for leg, _ in trace.finished] == [episode_id(runner, i) for i in range(10)]
    assert summary.deferred == 0 and summary.stop_reason == "episodes complete"
    assert "slot_failures" not in summary.to_dict()
    trace.check_plan(runner, range(10))
    trace.check_no_leaks(runner)


@pytest.mark.parametrize("verdict", ["defer", "busy", "lost"])
def test_concurrent_repeated_deferrals_keep_the_plan(tmp_path: Path, verdict: str) -> None:
    """Four slots are deferred together, twice, before anything may start."""
    together = threading.Barrier(4, timeout=WAIT_S)

    def admission(index: int, slot: str, attempt: int) -> str | None:
        if attempt < 2:
            together.wait()
            return verdict
        return None

    trace = Trace(tmp_path, admission)
    runner = trace.runner(concurrency=4, episodes=10, max_consecutive_errors=100)
    summary = runner.run()
    assert summary.deferred == 8 and summary.episodes_finished == 10
    assert summary.stop_reason == "episodes complete" and summary.errors == 0
    assert Counter(p for _, p in trace.finished) == {"p-a": 6, "p-b": 3, "p-c": 1}
    assert Counter(trace.models.values()) == {"m0:free": 4, "m1:free": 3, "m2:free": 3}
    trace.check_plan(runner, range(10))
    trace.check_no_leaks(runner)


def test_another_slot_takes_over_and_the_first_lease_stays_dead(tmp_path: Path) -> None:
    together = threading.Barrier(2, timeout=WAIT_S)
    moved_on, taken_over = threading.Event(), threading.Event()
    first: list[str] = []

    def admission(index: int, slot: str, attempt: int) -> str | None:
        if attempt == 0:
            together.wait()
            if index == 0:
                first.append(slot)
                return "defer"
            assert moved_on.wait(WAIT_S)
        elif slot in first and attempt == 1:
            # The deferred slot holds new work now, so only the other slot can take 0.
            moved_on.set()
            taken_over.wait(5)
        elif index == 0:
            taken_over.set()
        return None

    trace = Trace(tmp_path, admission)
    runner = trace.runner(concurrency=2, episodes=4)
    runner.run()
    tries = [slot for index, slot in trace.claims if index == 0]
    assert len(tries) == 2 and tries[0] == first[0] != tries[1]
    abandoned, used = [lease for lease in trace.leases if lease.episode_id == episode_id(runner, 0)]
    assert abandoned is not used and abandoned.slot_id != used.slot_id
    trace.check_plan(runner, range(4))
    trace.check_no_leaks(runner)


@pytest.mark.slow
def test_deferrals_through_real_gateway_never_replay(tmp_path: Path) -> None:
    together = threading.Barrier(4, timeout=WAIT_S)

    def admission(index: int, slot: str, attempt: int) -> str | None:
        if attempt == 0:
            together.wait()
            return "defer"
        return None

    upstream = Upstream()
    with upstream.serve() as url, real_gateway(url, token_budget=12_000) as gateway:
        make = openai_gateway_client_factory(
            lambda: gateway.url + "/v1", [MODEL], max_tokens=64, timeout_s=10.0
        )
        trace = Trace(tmp_path, admission)

        def factory(index: int, token: str, headers: Mapping[str, str]) -> ChatClient:
            trace.turn_keys.append(headers[TURN_KEY_HEADER])
            return make(index, token, headers)

        trace.route = GatewayRoute(gateway, factory)
        runner = trace.runner(concurrency=4, episodes=10)
        summary = runner.run()
        events = gateway.telemetry_events()
    assert summary.deferred == 4 and summary.verdicts == {"no_patch": 10}
    trace.check_plan(runner, range(10))
    # Two turns for each episode, every one forwarded upstream and none served from cache.
    assert upstream.calls == 20 and len(set(trace.turn_keys)) == 20
    assert Counter(e.attempt_id for e in events) == {episode_id(runner, i): 2 for i in range(10)}
    assert all(e.status_code == 200 for e in events)
    trace.check_no_leaks(runner)


def test_permanently_failing_assignment_blocks_nothing_and_stops(tmp_path: Path) -> None:
    trace = Trace(tmp_path, lambda index, slot, attempt: "defer" if index == 0 else None)
    runner = trace.runner(concurrency=1, episodes=6, max_consecutive_errors=3)
    summary = runner.run()
    # 0 is retried between the others, then alone until the error limit.
    assert [i for i, _ in trace.claims] == [0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 0, 0]
    assert summary.stop_reason == "no independent witness daemon" and summary.deferred == 8
    trace.check_plan(runner, range(1, 6))
    trace.check_no_leaks(runner)


def test_returned_numbers_are_retried_oldest_first(tmp_path: Path) -> None:
    trace = Trace(tmp_path, lambda index, slot, attempt: "defer" if attempt < 2 else None)
    runner = trace.runner(concurrency=1, episodes=5)
    runner.run()
    assert [i for i, _ in trace.claims] == [0, 1, 2, 0, 1, 3, 4]
    trace.check_plan(runner, range(5))
    trace.check_no_leaks(runner)


@pytest.mark.parametrize("verdict", ["defer", "lost"])
def test_control_failing_admission_stops_at_the_error_limit(tmp_path: Path, verdict: str) -> None:
    trace = Trace(tmp_path, lambda index, slot, attempt: verdict)
    runner = trace.runner(concurrency=1, episodes=10, max_consecutive_errors=4)
    summary = runner.run()
    assert summary.deferred == len(trace.claims) == 4 and trace.finished == []
    assert summary.episodes_started == 0
    assert summary.stop_reason != "episodes complete" and runner._stop.is_set()
    trace.check_no_leaks(runner)


@pytest.mark.parametrize("verdict", ["defer", "busy"])
@pytest.mark.parametrize("force", [False, True])
def test_control_stop_during_concurrent_deferral(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, force: bool, verdict: str
) -> None:
    """Stop while one slot backs off, one is being deferred and one episode is admitted."""
    together = threading.Barrier(3, timeout=WAIT_S)
    backing_off, admitted = threading.Event(), threading.Event()

    def admission(index: int, slot: str, attempt: int) -> str | None:
        together.wait()
        if index == 1:
            assert backing_off.wait(WAIT_S) and admitted.wait(WAIT_S)
            runner.stop("signal", cancel_replays=force)
        return None if index == 2 else verdict

    trace = Trace(tmp_path, admission)
    runner = trace.runner(concurrency=3, episodes=10, idle_backoff_s=3600.0)
    wait = runner._stop.wait

    def back_off(timeout: float | None = None) -> bool:
        backing_off.set()
        return wait(timeout)

    board_open = runner._board_open

    def hold_until_stop(*args: Any) -> Any:
        admitted.set()
        assert wait(WAIT_S)
        return board_open(*args)

    monkeypatch.setattr(runner._stop, "wait", back_off)
    monkeypatch.setattr(runner, "_board_open", hold_until_stop)
    summary = runner.run()
    assert summary.stop_reason == "signal"
    # The wait that the stop itself ended is cancelled. Only a busy slot still counts.
    assert summary.deferred in ((2,) if verdict == "busy" else (1, 2))
    assert sorted(i for i, _ in trace.claims) == [0, 1, 2]
    trace.check_plan(runner, [2])
    trace.check_no_leaks(runner)


@pytest.mark.parametrize("where", ["jail", "lease", "pair"])
def test_exception_before_start_gives_the_episode_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    """The slot dies and run() raises, but its assignment still runs on the other slot."""
    together = threading.Barrier(2, timeout=WAIT_S)
    crash_done = threading.Event()
    trace = Trace(tmp_path)
    extra: dict[str, Any] = {}
    if where == "jail":
        extra = {
            "evidence_floor": EvidenceLevel.VERIFIED_ORACLE,
            "allow_unpinned_witness_pubkeys": True,
        }
    runner = trace.runner(concurrency=2, episodes=6, **extra)
    owner, name = {
        "jail": (runner.pool, "has_jailed_witness"),
        "lease": (runner.gateway_slots, "acquire"),
        "pair": (runner.pool, "acquire_research"),
    }[where]
    original = getattr(owner, name)
    seen: set[int] = set()
    crashed: list[int] = []
    held: list[int] = []

    def crash_once(*args: Any, **kwargs: Any) -> Any:
        me = threading.get_ident()
        if me not in seen:
            seen.add(me)
            if together.wait() == 0:
                crashed.append(me)
                raise KeyboardInterrupt("injected")
            assert crash_done.wait(WAIT_S)
            # Released by the crashed slot itself, not only by the final pool stop.
            slots = runner.gateway_slots
            assert slots is not None
            held.append(len(slots.active_leases()))
        return original(*args, **kwargs)

    loop = runner._worker_loop

    def worker_loop(slot_index: int) -> None:
        try:
            loop(slot_index)
        finally:
            crash_done.set()

    monkeypatch.setattr(owner, name, crash_once)
    monkeypatch.setattr(runner, "_worker_loop", worker_loop)
    with pytest.raises(KeyboardInterrupt, match="injected"):
        runner.run()
    # At "pair" the surviving slot holds its own lease; earlier it holds none.
    assert len(crashed) == 1 and held == [1 if where == "pair" else 0]
    trace.check_plan(runner, range(6))
    trace.check_no_leaks(runner)


@pytest.mark.parametrize(
    "error", [RuntimeError("board"), pytest.param(KeyboardInterrupt("board"), id="interrupt")]
)
def test_board_failure_stops_without_reopening_or_leaking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: BaseException
) -> None:
    """RuntimeError is a control. An interrupt used to leak the lease and both nodes."""
    trace = Trace(tmp_path)
    runner = trace.runner(concurrency=1, episodes=6)
    opened: list[str] = []

    def board_open(*args: Any) -> Any:
        opened.append(getattr(args[0], "rollout_id", args[0]))
        raise error

    monkeypatch.setattr(runner, "_board_open", board_open)
    if isinstance(error, Exception):
        runner.run()
    else:
        with pytest.raises(KeyboardInterrupt, match="board"):
            runner.run()
    # A retry would lease the same board ID twice, so a board failure must end the run.
    assert opened == [episode_id(runner, 0)] and runner._stop.is_set()
    assert runner.summary.stop_reason == f"board unavailable: {type(error).__name__}"
    assert runner.summary.episodes_started == 0
    trace.check_no_leaks(runner)


def test_board_failure_stops_before_its_number_is_claimable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Between the two, another slot could start an episode on the failed board."""
    runner = Trace(tmp_path).runner(concurrency=1, episodes=1)
    at_stop: list[int] = []
    stop = runner.stop

    def traced_stop(reason: str = "stopped", *, cancel_replays: bool = False) -> None:
        at_stop.append(runner.summary.episodes_started)
        stop(reason, cancel_replays=cancel_replays)

    def board_open(*args: Any) -> Any:
        raise RuntimeError("board")

    monkeypatch.setattr(runner, "stop", traced_stop)
    monkeypatch.setattr(runner, "_board_open", board_open)
    assert runner.run().episodes_started == 0
    assert at_stop == [1]


def test_control_missing_jailed_witness_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace = Trace(tmp_path)
    runner = trace.runner(
        concurrency=1,
        episodes=6,
        evidence_floor=EvidenceLevel.VERIFIED_ORACLE,
        allow_unpinned_witness_pubkeys=True,
    )

    def none_jailed(*args: Any, **kwargs: Any) -> bool:
        return False

    monkeypatch.setattr(runner.pool, "has_jailed_witness", none_jailed)
    summary = runner.run()
    assert summary.stop_reason == fleet_runner._JAIL_ERROR
    assert len(trace.claims) == 1 and summary.episodes_started == 0
    trace.check_no_leaks(runner)


def test_daemon_retries_the_same_assignment_between_new_ones(tmp_path: Path) -> None:
    def admission(index: int, slot: str, attempt: int) -> str | None:
        if attempt == 9:
            runner.stop("signal")
        return "defer" if index == 0 and attempt < 6 else None

    trace = Trace(tmp_path, admission)
    runner = trace.runner(concurrency=1, episodes=None, daemon=True)
    runner.run()
    assert [i for i, _ in trace.claims] == [0, 1, 0, 2, 0, 3, 0, 4, 5, 6]
    # The last claim met the stop at the closed gateway pool and never started.
    trace.check_plan(runner, range(6))
    trace.check_no_leaks(runner)


@pytest.mark.parametrize("slots", [1, 2, 4])
def test_daemon_leaves_at_most_twice_concurrency_unstarted(tmp_path: Path, slots: int) -> None:
    """Every slot claims before any slot returns, round after round, and nothing starts."""
    together = threading.Barrier(slots, timeout=WAIT_S)

    def admission(index: int, slot: str, attempt: int) -> str | None:
        if together.wait() == 0 and attempt == 19:
            runner.stop("signal")
        together.wait()
        return "busy"

    trace = Trace(tmp_path, admission)
    runner = trace.runner(concurrency=slots, episodes=None, daemon=True, max_consecutive_errors=1)
    summary = runner.run()
    assert summary.deferred == len(trace.claims) == 20 * slots
    assert summary.stop_reason == "signal"
    # Nothing started, so every number ever issued is waiting. Each one keeps being retried.
    tries = Counter(i for i, _ in trace.claims)
    assert set(tries) == set(range(2 * slots)) and min(tries.values()) >= 5
    assert sorted(runner._returned) == list(range(2 * slots))
    trace.check_no_leaks(runner)


# ---------------------------------------------------------------------------
# Interrupts between the claim and finalization, with a real board database
# ---------------------------------------------------------------------------


def board_runner(trace: Trace, **config: Any) -> FleetRunner:
    board = _board_config(trace.tmp_path, board_scope="isolated")
    return trace.runner(**{"concurrency": 1, "episodes": 3, "board": board, **config})


def board_rows(tmp_path: Path) -> tuple[list[str], list[int]]:
    """Persisted lease states, and the revoked flag of each slot token."""
    with sqlite3.connect(tmp_path / "board.sqlite3") as db:
        states = [row[0] for row in db.execute("SELECT state FROM slot_leases ORDER BY lease_id")]
        return states, [row[0] for row in db.execute("SELECT revoked FROM slots")]


def check_released(runner: FleetRunner) -> None:
    slots = runner.gateway_slots
    assert slots is not None and slots._active == {}
    assert [(n.inflight, n.bookings) for n in runner.pool.nodes] == [(0, []), (0, [])]
    assert runner._active == {}


def raise_after(call: Callable[..., Any], error: BaseException, when: int = 1) -> Any:
    """Do the work of ``call``, then raise on its ``when``-th use."""
    uses: list[int] = []

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        result = call(*args, **kwargs)
        uses.append(1)
        if len(uses) == when:
            raise error
        return result

    return wrapped


@pytest.mark.parametrize("error", [RuntimeError("x"), CancelledError("x")], ids=["error", "cancel"])
@pytest.mark.parametrize("point", ["read", "render", "digest"])
def test_failure_after_board_open_closes_the_lease(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, point: str, error: BaseException
) -> None:
    trace = Trace(tmp_path)
    runner = board_runner(trace)
    if point == "read":
        monkeypatch.setattr(FleetBoard, "read_notes", raise_after(FleetBoard.read_notes, error))
    elif point == "render":
        monkeypatch.setattr(FleetBoard, "render_notes", raise_after(FleetBoard.render_notes, error))
    else:

        class Post:
            @property
            def seq(self) -> int:
                raise error

        def render(*args: Any, **kwargs: Any) -> tuple[str, list[Post]]:
            return "", [Post()]

        monkeypatch.setattr(FleetBoard, "render_notes", render)
    if isinstance(error, Exception):
        runner.run()
    else:
        with pytest.raises(CancelledError):
            runner.run()
    assert board_rows(tmp_path) == (["failed"], [1])
    assert runner.summary.stop_reason == f"board unavailable: {type(error).__name__}"
    assert len(trace.claims) == 1
    assert runner.summary.episodes_started == started(runner) == 0
    check_released(runner)


@pytest.mark.parametrize("point", ["llm", "agent", "release"])
def test_interrupt_after_acceptance_closes_the_lease_without_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, point: str
) -> None:
    trace = Trace(tmp_path)
    runner = board_runner(trace)
    error = CancelledError("x")
    if point == "llm":
        monkeypatch.setattr(runner, "_episode_llm", raise_after(runner._episode_llm, error))
    elif point == "agent":
        monkeypatch.setattr(LiveMicroVMAgent, "run", raise_after(LiveMicroVMAgent.run, error))
    else:
        release = raise_after(runner._release_gateway_lease, error)
        monkeypatch.setattr(runner, "_release_gateway_lease", release)
    with pytest.raises(CancelledError):
        runner.run()
    assert board_rows(tmp_path) == (["failed"], [1])
    # Accepted, so the number is spent: started, never finished and never offered again.
    assert [i for i, _ in trace.claims] == [0]
    assert runner.summary.episodes_started == 1 and runner.summary.episodes_finished == 0
    assert list(runner._returned) == []
    reason = "gateway release failed" if point == "release" else "worker slot-00: CancelledError"
    assert runner.summary.stop_reason == reason
    check_released(runner)


def test_failed_board_close_keeps_the_first_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    runner = board_runner(Trace(tmp_path))
    close = raise_after(FleetBoard.close_episode, RuntimeError("close"))
    monkeypatch.setattr(FleetBoard, "close_episode", close)
    monkeypatch.setattr(runner, "_episode_llm", raise_after(runner._episode_llm, CancelledError()))
    with pytest.raises(CancelledError):
        runner.run()
    assert board_rows(tmp_path) == (["failed"], [1])
    lease = episode_id(runner, 0)
    assert f"Board lease {lease} was not closed: RuntimeError('close')" in caplog.messages


def test_control_finished_episodes_release_their_board_leases(tmp_path: Path) -> None:
    trace = Trace(tmp_path)
    runner = board_runner(trace)
    assert runner.run().stop_reason == "episodes complete"
    assert board_rows(tmp_path) == (["released"] * 3, [1] * 3)
    assert runner._board_stats["reads"] == 3
    trace.check_plan(runner, range(3))
    trace.check_no_leaks(runner)


def test_control_finalization_closes_the_board_episode_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Once finalization owns the board episode, its failure must not close it again."""
    runner = board_runner(Trace(tmp_path))
    closes: list[bool] = []
    close = FleetBoard.close_episode

    def failing_close(self: FleetBoard, episode: Any, *, failed: bool = False) -> None:
        closes.append(failed)
        close(self, episode, failed=failed)
        raise RuntimeError("close")

    monkeypatch.setattr(FleetBoard, "close_episode", failing_close)
    with pytest.raises(RuntimeError, match="close"):
        runner.run()
    assert closes == [False] and board_rows(tmp_path) == (["released"], [1])
    assert runner.summary.stop_reason == "board finalization failed"


@pytest.mark.parametrize("bad", ["worker", "witness"])
def test_control_accepted_failure_marks_only_the_bad_node(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: str
) -> None:
    runner = Trace(tmp_path).runner(concurrency=1, episodes=1)
    released: list[tuple[bool, bool]] = []
    original, run = runner.pool.release, LiveMicroVMAgent.run

    def release_node(node: Any, *, failed: bool = False, witness: bool = False) -> None:
        released.append((witness, failed))
        original(node, failed=failed, witness=witness)

    def agent_run(self: LiveMicroVMAgent, *args: Any) -> Any:
        if bad == "worker":
            raise RuntimeError("agent")
        reservation = self.witness_reservation
        assert reservation is not None
        reservation.failed = True
        return run(self, *args)

    monkeypatch.setattr(runner.pool, "release", release_node)
    monkeypatch.setattr(LiveMicroVMAgent, "run", agent_run)
    runner.run()
    assert released == [(True, bad == "witness"), (False, bad == "worker")]
    check_released(runner)


@pytest.mark.parametrize("release", ["gateway", "witness", "worker"])
@pytest.mark.parametrize("path", ["board", "accepted"])
def test_an_interrupted_release_does_not_skip_the_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str, release: str
) -> None:
    trace = Trace(tmp_path)
    runner = board_runner(trace)
    error = CancelledError("x")
    if path == "board":
        failing = raise_after(FleetBoard.read_notes, RuntimeError("board"))
        monkeypatch.setattr(FleetBoard, "read_notes", failing)
    if release == "gateway":
        authority = runner._config.gateway
        assert authority is not None
        # The second reset is the one inside the release.
        reset = raise_after(authority.authority.reset_slot_budget, error, when=2)
        monkeypatch.setattr(authority.authority, "reset_slot_budget", reset)
    else:
        original, done = runner.pool.release, raise_after(lambda: None, error)

        def release_node(node: Any, *, failed: bool = False, witness: bool = False) -> None:
            original(node, failed=failed, witness=witness)
            if witness == (release == "witness"):
                done()

        monkeypatch.setattr(runner.pool, "release", release_node)
    with pytest.raises(CancelledError):
        runner.run()
    check_released(runner)
    assert board_rows(tmp_path) == (["failed"], [1])
    assert runner.summary.episodes_started == (0 if path == "board" else 1)
    assert list(runner._returned) == ([0] if path == "board" else [])
    expected = "board unavailable: RuntimeError" if path == "board" else f"{release} release failed"
    assert runner.summary.stop_reason == expected


@pytest.mark.parametrize("point", ["reset", "has_healthy_work", "lane_busy"])
def test_interrupt_during_deferral_returns_the_number_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, point: str
) -> None:
    trace = Trace(tmp_path, lambda index, slot, attempt: "defer")
    runner = trace.runner(concurrency=1, episodes=3)
    error = CancelledError("x")
    if point == "reset":
        route = runner._config.gateway
        assert route is not None
        reset = raise_after(route.authority.reset_slot_budget, error, when=2)
        monkeypatch.setattr(route.authority, "reset_slot_budget", reset)
    else:
        monkeypatch.setattr(runner.pool, point, raise_after(getattr(runner.pool, point), error))
    with pytest.raises(CancelledError):
        runner.run()
    assert runner.summary.episodes_started == 0 and list(runner._returned) == [0]
    reason = "gateway release failed" if point == "reset" else "worker slot-00: CancelledError"
    assert runner.summary.stop_reason == reason
    check_released(runner)


def test_late_slot_failure_is_never_reported_as_complete(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The healthy slot ends first, so nobody is left to take the returned number."""
    together = threading.Barrier(2, timeout=WAIT_S)
    healthy_done = threading.Event()

    def admission(index: int, slot: str, attempt: int) -> str | None:
        if attempt == 0:
            together.wait()
        if slot == "slot-00":
            assert healthy_done.wait(WAIT_S)
            raise KeyboardInterrupt("late")
        return None

    trace = Trace(tmp_path, admission)
    events = tmp_path / "events.db"
    runner = trace.runner(concurrency=2, episodes=2, telemetry_db=events)
    loop = runner._worker_loop

    def worker_loop(slot_index: int) -> None:
        loop(slot_index)
        healthy_done.set()

    runner._worker_loop = worker_loop
    with pytest.raises(KeyboardInterrupt, match="late"):
        runner.run()
    summary = runner.summary.to_dict()
    assert summary["stop_reason"] == "worker slot-00: KeyboardInterrupt"
    assert summary["slot_failures"] == ["slot-00: KeyboardInterrupt"]
    assert summary["episodes_started"] == summary["episodes_finished"] == 1
    assert len(runner._returned) == 1
    assert "Worker slot-00 ended with KeyboardInterrupt" in caplog.messages
    with TelemetryStore(events) as store:
        rows = [e.payload for e in store.iter_events("gw-run") if e.kind.value == "run.lifecycle"]
    assert [row["phase"] for row in rows] == ["started", "warning", "finished"]
    assert rows[1]["failed_slot"] == "slot-00" and rows[1]["error_type"] == "KeyboardInterrupt"
    trace.check_no_leaks(runner)


def test_waiting_numbers_are_never_reported_as_complete(tmp_path: Path) -> None:
    trace = Trace(tmp_path)
    runner = trace.runner(concurrency=1, episodes=2)
    runner._worker_loop = lambda slot_index: None
    assert runner.run().stop_reason == "episodes incomplete"


def test_control_daemon_without_a_stop_reason_is_stopped(tmp_path: Path) -> None:
    runner = Trace(tmp_path).runner(concurrency=1, episodes=None, daemon=True)
    runner._worker_loop = lambda slot_index: None
    assert runner.run().stop_reason == "stopped"


def test_daemon_goes_on_after_a_dead_slot_and_shows_it(tmp_path: Path) -> None:
    together = threading.Barrier(2, timeout=WAIT_S)
    shown: list[object] = []

    def admission(index: int, slot: str, attempt: int) -> str | None:
        if attempt == 0:
            together.wait()
            if index == 0:
                raise KeyboardInterrupt("dead")
            # Visible while the daemon still runs, not only after it.
            deadline = time.monotonic() + 5
            while not shown and time.monotonic() < deadline:
                status: Any = runner.status()
                shown.extend(status["summary"].get("slot_failures", []))
                time.sleep(0.01)
        elif attempt == 3:
            runner.stop("signal")
        return None

    trace = Trace(tmp_path, admission)
    runner = trace.runner(concurrency=2, episodes=None, daemon=True)
    with pytest.raises(KeyboardInterrupt, match="dead"):
        runner.run()
    first = next(slot for index, slot in trace.claims if index == 0)
    assert shown == [f"{first}: KeyboardInterrupt"]
    assert runner.summary.stop_reason == "signal"
    # The other slot took number 0 over and went on with new ones.
    trace.check_plan(runner, range(3))
    trace.check_no_leaks(runner)


# ---------------------------------------------------------------------------
# Every owned thing: a fault before and after each acquire, transfer and release
# ---------------------------------------------------------------------------


STRICT: dict[str, Any] = {
    "evidence_floor": EvidenceLevel.VERIFIED_ORACLE,
    "allow_unpinned_witness_pubkeys": True,
}


def occupy(runner: FleetRunner) -> None:
    """Another owner holds a worker and a witness reservation on every node.

    A second release of the same thing would silently take one of these.
    """
    runner.pool.refresh(force=True)
    for node in runner.pool.nodes:
        node.inflight += 2
        node.bookings.append(node.identity)


def leaked(runner: FleetRunner) -> tuple[int, int]:
    """Worker and witness reservations left over. Negative if the other owner lost one."""
    nodes = runner.pool.nodes
    witness = sum(len(n.bookings) - 1 for n in nodes)
    return sum(n.inflight - 2 for n in nodes) - witness, witness


def wait_until(ready: Callable[[], bool]) -> None:
    deadline = time.monotonic() + WAIT_S
    while not ready():
        assert time.monotonic() < deadline
        time.sleep(0.005)


def inject(
    owner: Any,
    name: str,
    side: str,
    *,
    only: Callable[..., bool] | None = None,
    ready: Callable[[], bool] = lambda: True,
) -> None:
    """Raise once, before or after the real call, as soon as ``ready``."""
    call, fired = getattr(owner, name), threading.Event()

    def faulty(*args: Any, **kwargs: Any) -> Any:
        hit = not fired.is_set() and (only is None or only(*args, **kwargs))
        if hit:
            fired.set()
            if side == "before":
                wait_until(ready)
                raise CancelledError(name)
        result = call(*args, **kwargs)
        if hit:
            wait_until(ready)
            raise CancelledError(name)
        return result

    setattr(owner, name, faulty)


def watch_owners(runner: FleetRunner) -> list[Any]:
    """Every owner record the runner builds."""
    owners: list[Any] = []
    admit = runner._admit

    def traced_admit(own: Any, slot: str) -> bool:
        owners.append(own)
        return admit(own, slot)

    runner._admit = traced_admit
    return owners


def check_empty(owners: list[Any]) -> None:
    held = [(o.lease, o.node, o.witness, o.board_episode, o.queued) for o in owners]
    assert held == [(None, None, None, None, False)] * len(owners) and owners


def is_witness(*args: Any, **kwargs: Any) -> bool:
    return bool(kwargs.get("witness"))


def is_worker(*args: Any, **kwargs: Any) -> bool:
    return not kwargs.get("witness")


def inject_point(runner: FleetRunner, point: str, side: str) -> None:
    slots, board = runner.gateway_slots, FleetBoard
    assert slots is not None
    owner, name, only = {
        "jail": (runner.pool, "has_jailed_witness", None),
        "lease": (slots, "acquire", None),
        "pair": (runner.pool, "acquire_research", None),
        "open": (board, "open_episode", None),
        "read": (board, "read_notes", None),
        "render": (board, "render_notes", None),
        "accept": (runner, "_run_admitted", None),
        "gateway": (slots, "release", None),
        "witness": (runner.pool, "release", is_witness),
        "worker": (runner.pool, "release", is_worker),
        "close": (board, "close_episode", None),
        "finalize": (runner, "_board_after", None),
        "account": (runner, "_account", None),
    }[point]
    inject(owner, name, side, only=only)


@pytest.fixture
def board_faults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Restore what ``inject`` replaces on the class."""
    for name in ("open_episode", "read_notes", "render_notes", "close_episode"):
        monkeypatch.setattr(FleetBoard, name, getattr(FleetBoard, name))


ADMISSION_FAULTS = [
    (point, side, (0, 0), board)
    for point, board in [
        ("jail", []),
        ("lease", []),
        ("pair", []),
        ("open", []),
        ("read", ["failed"]),
        ("render", ["failed"]),
    ]
    for side in ("before", "after")
]
# Known gap: the call did the work but its result never reached the runner.
ADMISSION_FAULTS[5] = ("pair", "after", (1, 1), [])
ADMISSION_FAULTS[7] = ("open", "after", (0, 0), ["active"])


@pytest.mark.usefixtures("board_faults")
@pytest.mark.parametrize(("point", "side", "left", "board"), ADMISSION_FAULTS)
def test_fault_at_every_acquire_returns_the_number(
    tmp_path: Path, point: str, side: str, left: tuple[int, int], board: list[str]
) -> None:
    trace = Trace(tmp_path)
    runner = board_runner(trace, **STRICT)
    occupy(runner)
    inject_point(runner, point, side)
    with pytest.raises(CancelledError):
        runner.run()
    assert runner.summary.episodes_started == started(runner) == 0
    assert list(runner._returned) == [0] and len(trace.claims) == 1
    assert leaked(runner) == left and board_rows(tmp_path)[0] == board
    assert runner._active == {} and runner.summary.stop_reason != "episodes complete"
    slots = runner.gateway_slots
    assert slots is not None and slots._active == {}


@pytest.mark.usefixtures("board_faults")
@pytest.mark.parametrize("side", ["before", "after"])
@pytest.mark.parametrize("point", ["gateway", "witness", "worker", "close"])
@pytest.mark.parametrize("path", ["board", "accepted"])
def test_fault_at_every_release_keeps_the_others(
    tmp_path: Path, path: str, point: str, side: str
) -> None:
    """A release that did not happen stays reserved. It is never tried a second time."""
    trace = Trace(tmp_path)
    runner = board_runner(trace)
    occupy(runner)
    if path == "board":
        inject_point(runner, "read", "before")
    elif point == "close":
        inject_point(runner, "accept", "before")
    inject_point(runner, point, side)
    with pytest.raises(CancelledError):
        runner.run()
    kept = side == "before"
    assert leaked(runner) == (int(kept and point == "worker"), int(kept and point == "witness"))
    refused = kept and point == "close"
    assert board_rows(tmp_path) == (["active" if refused else "failed"], [0 if refused else 1])
    assert list(runner._returned) == ([0] if path == "board" else [])
    assert len(trace.claims) == 1
    # A lost lease, worker or witness may be what another slot waits for. A board lease is not.
    assert runner._stop.is_set() == (path == "board" or point != "close")


@pytest.mark.usefixtures("board_faults")
@pytest.mark.parametrize("point", ["gateway", "witness", "worker", "close"])
def test_owner_is_cleared_before_a_release_that_fails(tmp_path: Path, point: str) -> None:
    """This is what makes a second release impossible."""
    runner = board_runner(Trace(tmp_path))
    owners = watch_owners(runner)
    inject_point(runner, "read", "before")
    inject_point(runner, point, "before")
    with pytest.raises(CancelledError):
        runner.run()
    check_empty(owners)


@pytest.mark.usefixtures("board_faults")
@pytest.mark.parametrize(
    ("point", "side", "finished", "board"),
    [
        ("accept", "before", 0, "failed"),
        ("accept", "after", 1, "released"),
        ("finalize", "before", 1, "failed"),
        ("finalize", "after", 1, "released"),
        ("close", "before", 1, "active"),
        ("close", "after", 1, "released"),
        ("account", "before", 0, "released"),
        ("account", "after", 1, "released"),
    ],
)
def test_fault_at_acceptance_and_finalization_spends_the_number(
    tmp_path: Path, point: str, side: str, finished: int, board: str
) -> None:
    trace = Trace(tmp_path)
    runner = board_runner(trace)
    occupy(runner)
    inject_point(runner, point, side)
    with pytest.raises(CancelledError):
        runner.run()
    assert runner.summary.episodes_started == 1 and runner.summary.episodes_finished == finished
    assert list(runner._returned) == [] and len(trace.claims) == 1
    assert leaked(runner) == (0, 0) and board_rows(tmp_path)[0] == [board]


@pytest.mark.parametrize("fault", ["record", "accept"])
def test_failed_handoff_never_leaves_a_retryable_board_lease(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    """Another slot is alive and would take a returned number whose lease was issued."""
    together = threading.Barrier(2, timeout=WAIT_S)
    crashed = threading.Event()
    failing: list[str] = []

    def admission(index: int, slot: str, attempt: int) -> str | None:
        if attempt == 0:
            together.wait()
            if index == 1:
                assert crashed.wait(WAIT_S)
        return None

    trace = Trace(tmp_path, admission)
    runner = board_runner(trace, concurrency=2, episodes=2)
    if fault == "record":
        record = fleet_runner._Admission

        def build(**kwargs: Any) -> Any:
            if not failing and kwargs["rollout_id"].endswith("0"):
                failing.append("x")
                # Never reaches its own admission, so stand in at the barrier.
                threading.Thread(target=together.wait).start()
                raise MemoryError("record")
            return record(**kwargs)

        monkeypatch.setattr(fleet_runner, "_Admission", build)
    else:
        admit = runner._admit

        def lost(*args: Any) -> Any:
            result = admit(*args)
            if (0, args[-1]) in trace.claims:
                raise MemoryError("accept")
            return result

        monkeypatch.setattr(runner, "_admit", lost)
    slot_failed = runner._slot_failed

    def reported(slot_index: int, exc: BaseException) -> None:
        slot_failed(slot_index, exc)
        crashed.set()

    monkeypatch.setattr(runner, "_slot_failed", reported)
    with pytest.raises(MemoryError):
        runner.run()
    states, revoked = board_rows(tmp_path)
    tries = [i for i, _ in trace.claims]
    if fault == "record":
        # Nothing was issued yet, so the other slot may take the number over.
        assert sorted(tries) == [0, 0, 1] and states == ["released"] * 2 and all(revoked)
        assert runner.summary.episodes_finished == 2
    else:
        assert sorted(tries) == [0, 1] and states == ["failed"] and all(revoked)
        assert list(runner._returned).count(0) == 1
        assert runner.summary.stop_reason == "board unavailable: admission failed"
    check_released(runner)


@pytest.mark.parametrize("site", ["rejected", "cancelled", "retry"])
@pytest.mark.parametrize("side", ["before", "after"])
def test_early_witness_release_happens_at_most_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, site: str, side: str
) -> None:
    config = dict(STRICT)
    if site == "retry":
        config |= {"witness_hosts": ("n2", "n3"), "witness_concurrency": 8}
    trace = Trace(tmp_path, nodes=("n1", "n2", "n3") if site == "retry" else ("n1", "n2"))
    runner = board_runner(trace, **config)
    occupy(runner)
    rpc = fleet_runner.witness_rpc

    def health(interrupted: Callable[[], bool], call: Callable[[], Any]) -> Any:
        if site == "cancelled":
            runner.stop("signal")
        return replace(rpc(lambda: False, call), jailed_verify=site != "rejected")

    def agent_run(self: LiveMicroVMAgent, *args: Any) -> Any:
        witness: Any = self._witness
        witness()
        assert site == "retry" and self.witness_reservation.retry is not None
        return self.witness_reservation.retry(time.monotonic() + WAIT_S)

    monkeypatch.setattr(fleet_runner, "witness_rpc", health)
    monkeypatch.setattr(LiveMicroVMAgent, "run", agent_run)
    inject_point(runner, "witness", side)
    with pytest.raises(CancelledError):
        runner.run()
    # The other owner keeps its reservations. A refused release stays reserved.
    assert leaked(runner) == (0, 1 if side == "before" else 0)
    assert board_rows(tmp_path) == (["failed"], [1])


# ---------------------------------------------------------------------------
# Asynchronous replay: pending count, permits and the late witness
# ---------------------------------------------------------------------------


@pytest.fixture
def async_runner(tmp_path: Path, problem: ProblemSpec, workers: list[FakeWorker]) -> FleetRunner:
    return FleetRunner(
        FleetConfig(
            tasks=(FleetTask(problem, RepoSource.from_problem(problem)),),
            worker_urls=tuple(w.url for w in workers),
            llm_factory=lambda i: ScriptedChat(i + 3),
            ledger_root=tmp_path / "ledger",
            concurrency=1,
            episodes=1,
            worker_token=WORKER_TOKEN,
            witness_host=workers[1].node,
            async_witness=True,
            witness_concurrency=4,
            witness_queue_max=4,
        )
    )


def check_settled(runner: FleetRunner, *, permits: int = 4) -> None:
    assert (runner._pending, runner._waiting) == (0, 0)
    assert runner._active_replays == set() and runner._active == {}
    assert runner._capacity._value == permits


@pytest.mark.slow
@pytest.mark.parametrize("side", ["before", "after"])
@pytest.mark.parametrize(
    "point", ["lane", "permit", "submit", "witness", "account", "permit_release"]
)
def test_async_fault_settles_the_replay_once(
    async_runner: FleetRunner, monkeypatch: pytest.MonkeyPatch, point: str, side: str
) -> None:
    runner = async_runner

    def is_replay(pool: Any, *args: Any, **kwargs: Any) -> bool:
        return pool is runner._replays

    if point == "submit":
        monkeypatch.setattr(ThreadPoolExecutor, "submit", ThreadPoolExecutor.submit)
        inject(ThreadPoolExecutor, "submit", side, only=is_replay)
    else:
        owner, name, only = {
            "lane": (runner.pool, "wait_for_lane", None),
            "permit": (runner._capacity, "acquire", None),
            "witness": (runner.pool, "release", is_witness),
            "account": (runner, "_account", None),
            "permit_release": (runner._capacity, "release", None),
        }[point]
        inject(owner, name, side, only=only)
    with pytest.raises(CancelledError):
        runner.run()
    # Known gaps: a permit or lane taken by a call that raised, or a refused release.
    lost_permit = (point, side) in {("permit", "after"), ("permit_release", "before")}
    lost_lane = (point, side) in {("lane", "after"), ("witness", "before")}
    check_settled(runner, permits=3 if lost_permit else 4)
    assert sum(n.inflight for n in runner.pool.nodes) == int(lost_lane)
    summary = runner.summary
    assert summary.episodes_started == 1 and list(runner._returned) == []
    assert summary.episodes_finished == (0 if (point, side) == ("account", "before") else 1)
    # The outcome is the real one: published before the fault, or not at all.
    assert summary.passed == int(point not in ("lane", "permit") and summary.episodes_finished)


@pytest.mark.slow
def test_two_faults_in_the_replay_setup_still_settle_it(
    async_runner: FleetRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The queue barrier fails, and so does the accounting that normally settles it."""
    runner = async_runner
    owners = watch_owners(runner)

    class Refusing(set[threading.Event]):
        def add(self, element: threading.Event) -> None:
            raise MemoryError("barrier")

    monkeypatch.setattr(runner, "_active_replays", Refusing())
    inject(runner, "_account", "before")
    with pytest.raises(MemoryError, match="barrier"):
        runner.run()
    assert runner.summary.episodes_finished == 0
    check_settled(runner)
    check_empty(owners)


@pytest.mark.slow
def test_control_finished_replay_is_not_pending_in_its_own_status(
    async_runner: FleetRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = async_runner
    seen: list[tuple[int, int]] = []
    write = runner.write_status

    def traced_write() -> None:
        seen.append((runner.summary.episodes_finished, runner._pending))
        write()

    monkeypatch.setattr(runner, "write_status", traced_write)
    assert runner.run().passed == 1
    assert [pending for finished, pending in seen if finished] == [0, 0]


@pytest.mark.parametrize("side", ["before", "after"])
@pytest.mark.parametrize("point", ["create_session", "exec", "delete_session"])
def test_worker_session_faults_settle_the_episode(tmp_path: Path, point: str, side: str) -> None:
    """The agent owns the session. The runner's own reservations are settled anyway."""
    runner = board_runner(Trace(tmp_path))
    for client in fake_clients(runner):
        inject(client, point, side)
    chat = ScriptedChat(3)
    runner._episode_llm = lambda index, lease: chat
    with pytest.raises(CancelledError):
        runner.run()
    # Known gap: a session whose creation raised or whose deletion was refused stays on
    # the worker until the daemon's idle reaper ends it.
    left = (point, side) in {("create_session", "after"), ("delete_session", "before")}
    assert sum(c.active for c in fake_clients(runner)) == int(left)
    assert board_rows(tmp_path) == (["failed"], [1]) and list(runner._returned) == []
    check_released(runner)


@pytest.mark.parametrize("side", ["before", "after"])
@pytest.mark.parametrize("point", ["reserve", "release"])
def test_niche_seed_faults_settle_the_episode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, point: str, side: str
) -> None:
    runner = board_runner(Trace(tmp_path))
    seed = fleet_runner._NicheReservation("seed", "a.py", 0, "p-a")

    def prepare(*args: Any, **kwargs: Any) -> Any:
        runner._niche_inflight["seed"] = runner._niche_inflight.get("seed", 0) + 1
        return None, seed

    # Another episode holds the same seed.
    runner._niche_inflight["seed"] = 1
    monkeypatch.setattr(runner, "_prepare_episode_frontier_hint", prepare)
    name = "_prepare_episode_frontier_hint" if point == "reserve" else "_release_niche_reservation"
    inject(runner, name, side)
    with pytest.raises(CancelledError):
        runner.run()
    # Known gap: the same as for the other calls that raised around their work.
    left = (point, side) in {("reserve", "after"), ("release", "before")}
    assert runner._niche_inflight == {"seed": 2 if left else 1}
    assert board_rows(tmp_path) == (["failed"], [1])
    check_released(runner)


@pytest.mark.slow
def test_control_slot_leaves_the_witness_of_a_running_replay(
    async_runner: FleetRunner, workers: list[FakeWorker], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The slot returns while the replay already holds the witness it reserved."""
    runner = async_runner
    slot_done, verifying = threading.Event(), threading.Event()
    held: list[tuple[bool, int, int]] = []
    run_episode = runner.run_episode

    def traced_episode(index: int, slot: str) -> Any:
        try:
            return run_episode(index, slot)
        finally:
            slot_done.set()

    submit = ThreadPoolExecutor.submit

    def submit_and_wait(pool: Any, *args: Any, **kwargs: Any) -> Any:
        future = submit(pool, *args, **kwargs)
        if pool is runner._replays:
            assert verifying.wait(WAIT_S)
        return future

    def verify(body: dict[str, Any], envelope: dict[str, Any]) -> None:
        verifying.set()
        returned = slot_done.wait(WAIT_S)
        lane = runner.pool.nodes[1]
        held.append((returned, lane.inflight, len(lane.bookings)))

    runner.run_episode = traced_episode
    monkeypatch.setattr(ThreadPoolExecutor, "submit", submit_and_wait)
    workers[1].on_verify = verify
    assert runner.run().passed == 1
    assert held and set(held) == {(True, 1, 1)}
    check_settled(runner)
    assert not any(n.inflight or n.bookings for n in runner.pool.nodes)


# ---------------------------------------------------------------------------
# A stop during every wait before acceptance, and during the replay queue
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("force", [False, True])
@pytest.mark.parametrize("wait", ["jail", "pair", "stagger"])
def test_stop_ends_an_admission_wait_without_a_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wait: str, force: bool
) -> None:
    """Capacity never comes back. Only a failing test restores it, to be able to end."""
    trace = Trace(tmp_path)
    waiting, restored = threading.Event(), threading.Event()
    extra: dict[str, Any] = STRICT if wait == "jail" else {}
    if wait == "stagger":
        extra = {"concurrency": 2, "launch_stagger_s": 3600.0}
    runner = board_runner(trace, acquire_timeout_s=3600.0, idle_backoff_s=3600.0, **extra)
    pool = runner.pool
    if wait == "jail":
        for client in fake_clients(runner):
            healthy = client.health

            def offline(healthy: Callable[[], WorkerHealth] = healthy) -> WorkerHealth:
                if restored.is_set():
                    return healthy()
                if runner.summary.episodes_started:
                    waiting.set()
                raise WorkerError("offline")

            monkeypatch.setattr(client, "health", offline)
    elif wait == "pair":
        ready = pool._work_ready

        def work_ready(node: Any) -> bool:
            waiting.set()
            return restored.is_set() and ready(node)

        monkeypatch.setattr(pool, "_work_ready", work_ready)
    else:
        launch = runner._launch_done.wait

        def launch_wait(timeout: float | None = None) -> bool:
            waiting.set()
            return launch(timeout)

        monkeypatch.setattr(runner._launch_done, "wait", launch_wait)

        def none_ready(node: Any) -> bool:
            return restored.is_set()

        monkeypatch.setattr(pool, "_work_ready", none_ready)
    with ThreadPoolExecutor(1) as executor:
        run = executor.submit(runner.run)
        try:
            assert waiting.wait(WAIT_S)
            runner.stop("signal", cancel_replays=force)
            summary = run.result(timeout=WAIT_S)
        finally:
            restored.set()
            pool.wake_waiters()
    assert summary.stop_reason == "signal" and started(runner) == 0
    assert summary.episodes_started == summary.deferred == runner._consecutive_errors == 0
    assert board_rows(tmp_path) == ([], [])
    check_released(runner)


@pytest.mark.parametrize("stage", ["lease", "pair"])
def test_stop_right_after_a_reservation_starts_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    trace = Trace(tmp_path)
    runner = board_runner(trace, max_consecutive_errors=1)
    slots = runner.gateway_slots
    assert slots is not None
    owner, name = (slots, "acquire") if stage == "lease" else (runner.pool, "acquire_research")
    reserve = getattr(owner, name)

    def reserve_then_stop(*args: Any, **kwargs: Any) -> Any:
        result = reserve(*args, **kwargs)
        assert result is not None
        runner.stop("signal")
        return result

    monkeypatch.setattr(owner, name, reserve_then_stop)
    summary = runner.run()
    assert summary.stop_reason == "signal" and summary.deferred == runner._consecutive_errors == 0
    assert started(runner) == 0 and board_rows(tmp_path) == ([], [])
    assert list(runner._returned) == [0]
    check_released(runner)


def test_stop_before_the_lease_is_not_an_error(tmp_path: Path) -> None:
    """The closed gateway pool refuses the lease because of the stop, not by itself."""

    def admission(index: int, slot: str, attempt: int) -> str | None:
        runner.stop("signal")
        return None

    runner = Trace(tmp_path, admission).runner(concurrency=1, episodes=2)
    summary = runner.run()
    assert summary.stop_reason == "signal" and summary.episodes_started == 0
    check_released(runner)
    assert summary.deferred == runner._consecutive_errors == 0


@pytest.mark.slow
@pytest.mark.parametrize("wait", ["permit", "lane"])
def test_control_forced_stop_ends_a_replay_wait(async_runner: FleetRunner, wait: str) -> None:
    runner = async_runner
    waiting = threading.Event()
    if wait == "permit":
        for _ in range(4):
            assert runner._capacity.acquire(blocking=False)
        acquire = runner._capacity.acquire

        def acquire_permit(*args: Any, **kwargs: Any) -> bool:
            waiting.set()
            return acquire(*args, **kwargs)

        runner._capacity.acquire = acquire_permit
    else:
        lane = runner.pool.nodes[1]

        def never_ready(n: Any) -> bool:
            if n is lane and runner._pending:
                waiting.set()
            return False

        runner.pool._witness_node_ready = never_ready
    with ThreadPoolExecutor(1) as executor:
        run = executor.submit(runner.run)
        try:
            assert waiting.wait(WAIT_S)
        finally:
            runner.stop("signal", cancel_replays=True)
        summary = run.result(timeout=WAIT_S)
    assert summary.stop_reason == "signal" and summary.verdicts == {"worker_error": 1}
    check_settled(runner, permits=0 if wait == "permit" else 4)
    assert not any(n.inflight for n in runner.pool.nodes)


# ---------------------------------------------------------------------------
# Which error is reported if several things fail (docs/ARCHITECTURE.md)
# ---------------------------------------------------------------------------


def test_every_release_error_stays_visible(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runner = board_runner(Trace(tmp_path))
    release = runner.pool.release

    def failing(node: Any, *, failed: bool = False, witness: bool = False) -> None:
        release(node, failed=failed, witness=witness)
        raise CancelledError("witness") if witness else SystemExit("worker")

    monkeypatch.setattr(runner.pool, "release", failing)
    with pytest.raises(SystemExit, match="worker") as caught:
        runner.run()
    assert isinstance(caught.value.__context__, CancelledError)
    assert runner.summary.slot_failures == ["slot-00: SystemExit"]
    assert board_rows(tmp_path) == (["failed"], [1])
    check_released(runner)


def test_several_dead_slots_raise_the_lowest_and_name_the_first(tmp_path: Path) -> None:
    together, first = threading.Barrier(2, timeout=WAIT_S), threading.Event()

    def admission(index: int, slot: str, attempt: int) -> str | None:
        together.wait()
        if slot == "slot-01":
            raise KeyboardInterrupt("slot-01")
        assert first.wait(WAIT_S)
        raise SystemExit("slot-00")

    runner = Trace(tmp_path, admission).runner(concurrency=2, episodes=2)
    slot_failed = runner._slot_failed

    def reported(slot_index: int, exc: BaseException) -> None:
        slot_failed(slot_index, exc)
        first.set()

    runner._slot_failed = reported
    with pytest.raises(SystemExit, match="slot-00"):
        runner.run()
    assert runner.summary.stop_reason == "worker slot-01: KeyboardInterrupt"
    assert runner.summary.slot_failures == ["slot-01: KeyboardInterrupt", "slot-00: SystemExit"]


# ---------------------------------------------------------------------------
# A failed step must wake whoever waits for it: two slots, one of them waiting,
# and nobody stops the run from outside
# ---------------------------------------------------------------------------


def run_unaided(runner: FleetRunner) -> None:
    """``run()`` must return or raise by itself. The rescue only ends a failing test."""
    with ThreadPoolExecutor(1) as executor:
        run = executor.submit(runner.run)
        try:
            run.result(timeout=WAIT_S)
        finally:
            runner.stop("rescue", cancel_replays=True)


def two_slots(runner: FleetRunner, **config: Any) -> FleetRunner:
    base: dict[str, Any] = {"concurrency": 2, "episodes": 2, "witness_drain_s": 0.2}
    return FleetRunner(replace(runner._config, **{**base, **config}))


@pytest.mark.slow
@pytest.mark.parametrize("fault", ["acquire", "setup", "callback"])
def test_failed_replay_permit_ends_the_other_slot(
    async_runner: FleetRunner, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    runner = two_slots(async_runner, witness_queue_max=1)
    if fault == "acquire":
        # Both slots are in the queue, one of them with the only permit in its hands.
        inject(runner._capacity, "acquire", "after", ready=lambda: runner._waiting == 2)
    else:
        inject(runner._capacity, "release", "before", ready=lambda: runner._waiting == 1)
    if fault == "setup":

        class Refusing(set[threading.Event]):
            def add(self, element: threading.Event) -> None:
                raise MemoryError("barrier")

        monkeypatch.setattr(runner, "_active_replays", Refusing())
    with pytest.raises(CancelledError) as caught:
        run_unaided(runner)
    assert runner.summary.stop_reason == "replay permit failed"
    assert isinstance(caught.value.__context__, MemoryError) == (fault == "setup")
    assert runner.summary.episodes_started == runner.summary.episodes_finished == 2
    assert len(runner.summary.slot_failures) == (0 if fault == "callback" else 1)
    check_settled(runner, permits=0)
    assert not any(n.inflight for n in runner.pool.nodes)


@pytest.mark.slow
@pytest.mark.parametrize("fault", ["lane", "witness"])
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_lost_witness_lane_ends_the_other_slot(
    async_runner: FleetRunner, asynchronous: bool, fault: str
) -> None:
    runner = two_slots(async_runner, async_witness=asynchronous, witness_concurrency=1)
    lanes: list[int] = []
    wait_for_lane = runner.pool.wait_for_lane

    def traced_lane(*args: Any, **kwargs: Any) -> Any:
        lanes.append(1)
        return wait_for_lane(*args, **kwargs)

    def other_waits() -> bool:
        return runner._pending == 2 if asynchronous else len(lanes) == 2

    runner.pool.wait_for_lane = traced_lane
    if fault == "lane":
        inject(runner.pool, "wait_for_lane", "after", ready=other_waits)
    else:
        inject(runner.pool, "release", "before", only=is_witness, ready=other_waits)
    with pytest.raises(CancelledError):
        run_unaided(runner)
    reason = "witness reservation failed" if fault == "lane" else "witness release failed"
    assert runner.summary.stop_reason == reason
    check_settled(runner, permits=4 if asynchronous else 1)
    # Only what was lost is left. The waiting slot gave everything back.
    assert sum(n.inflight for n in runner.pool.nodes) == 1


@pytest.mark.parametrize("site", ["rejected", "retry"])
def test_unclear_alternate_witness_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, site: str
) -> None:
    config = {**STRICT, "witness_hosts": ("n2", "n3"), "witness_concurrency": 8}
    runner = board_runner(Trace(tmp_path, nodes=("n1", "n2", "n3")), **config)
    rpc = fleet_runner.witness_rpc

    def health(interrupted: Callable[[], bool], call: Callable[[], Any]) -> Any:
        return replace(rpc(lambda: False, call), jailed_verify=site != "rejected")

    def agent_run(self: LiveMicroVMAgent, *args: Any) -> Any:
        witness: Any = self._witness
        witness()
        assert site == "retry" and self.witness_reservation.retry is not None
        return self.witness_reservation.retry(time.monotonic() + WAIT_S)

    def alternate(*args: Any, **kwargs: Any) -> bool:
        return bool(kwargs.get("excluded"))

    monkeypatch.setattr(fleet_runner, "witness_rpc", health)
    monkeypatch.setattr(LiveMicroVMAgent, "run", agent_run)
    inject(runner.pool, "acquire_witness", "after", only=alternate)
    with pytest.raises(CancelledError):
        runner.run()
    assert runner.summary.stop_reason == "witness reservation failed"
    assert sum(n.inflight for n in runner.pool.nodes) == 1
    assert board_rows(tmp_path) == (["failed"], [1])


@pytest.mark.parametrize("site", ["rejected", "retry"])
def test_strict_failover_keeps_its_place_in_the_lane_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, site: str
) -> None:
    config = {**STRICT, "witness_hosts": ("n2", "n3"), "episodes": 1}
    runner = board_runner(Trace(tmp_path, nodes=("n1", "n2", "n3")), **config)
    rpc, acquire, places = fleet_runner.witness_rpc, runner.pool.acquire_witness, list[int]()
    late: list[int] = []

    def health(interrupted: Callable[[], bool], call: Callable[[], Any]) -> Any:
        fresh = rpc(interrupted, call)
        return replace(fresh, jailed_verify=site != "rejected" or len(places) > 1)

    def agent_run(self: LiveMicroVMAgent, *args: Any) -> Any:
        witness: Any = self._witness
        witness()
        if site == "retry":
            assert self.witness_reservation.retry is not None
            self.witness_reservation.retry(time.monotonic() + WAIT_S)
        raise WorkerError("done")

    def traced(*args: Any, **kwargs: Any) -> Any:
        places.append(kwargs["place"])
        late.append(runner.pool.arrive())  # Somebody else arrives after every call.
        return acquire(*args, **kwargs)

    monkeypatch.setattr(fleet_runner, "witness_rpc", health)
    monkeypatch.setattr(LiveMicroVMAgent, "run", agent_run)
    monkeypatch.setattr(runner.pool, "acquire_witness", traced)
    runner.run()
    assert len(places) == 2 and places[0] == places[1] < min(late)
    assert not runner.pool._line and not any(n.inflight for n in runner.pool.nodes)


def lane_waits(runner: FleetRunner) -> tuple[Line, dict[str, int], list[int]]:
    """Trace the real lane waits: who arrives, by place, and who is served."""
    line = Line(runner.pool, poll=True)
    arrived: dict[str, int] = {}
    served: list[int] = []
    wait_for_lane = runner.pool.wait_for_lane

    def traced(*args: Any, **kwargs: Any) -> Any:
        arrived[threading.current_thread().name] = kwargs["place"]
        lane = wait_for_lane(*args, **kwargs)
        served.append(kwargs["place"])
        return lane

    runner.pool.wait_for_lane = traced
    return line, arrived, served


@pytest.mark.slow
def test_async_replays_get_the_lane_in_arrival_order(async_runner: FleetRunner) -> None:
    runner = two_slots(async_runner, concurrency=3, episodes=3, witness_drain_s=3600.0)
    pool = runner.pool
    pool.refresh()
    work, witness = pool.nodes
    held = pool.acquire_witness(work, timeout_s=WAIT_S)
    assert held and held is witness and pool.lane_busy()
    line, arrived, served = lane_waits(runner)
    replays = [f"fleet-witness_{i}" for i in range(3)]
    with ThreadPoolExecutor(1) as executor:
        run = executor.submit(run_unaided, runner)
        try:
            for name in replays:
                line.park(name)
            line.release(held, first=max(replays, key=arrived.__getitem__))
            run.result(timeout=WAIT_S)
        finally:
            line.first = None
            runner.stop("rescue", cancel_replays=True)
    assert len(arrived) == 3 and served == sorted(arrived.values())
    assert runner.summary.episodes_finished == 3 and not pool._line
    check_settled(runner)


@pytest.mark.slow
def test_async_replay_behind_an_earlier_waiter_is_deferred_at_its_deadline(
    async_runner: FleetRunner,
) -> None:
    runner = two_slots(async_runner, concurrency=1, episodes=1, witness_drain_s=0.2)
    pool = runner.pool
    pool.refresh()
    work, witness = pool.nodes
    held = pool.acquire_witness(work, timeout_s=WAIT_S)
    assert held and held is witness
    line, arrived, served = lane_waits(runner)
    old = spawn("old", lambda: pool.acquire_witness(work, timeout_s=3600.0))
    line.park("old")
    with pool._lock:
        line.asleep = "old"  # The lane is free, but not for the replay.
        pool.release(held, witness=True)
    outcomes: list[Any] = []
    account = runner._account

    def traced_account(problem: Any, outcome: Any, **kwargs: Any) -> None:
        outcomes.append(outcome)
        account(problem, outcome, **kwargs)

    runner._account = traced_account
    try:
        run_unaided(runner)
        assert len(arrived) == 1 and not served and not old.done()
    finally:
        with pool._lock:
            line.asleep = None
            pool._cond.notify_all()
    assert old.result(WAIT_S) is witness
    (outcome,) = outcomes
    assert outcome.error == "witness replay deferred: deadline expired"
    assert outcome.receipt is None and runner.summary.passed == 0
    check_settled(runner)


@pytest.mark.slow
def test_control_unavailable_lane_does_not_stop_the_run(async_runner: FleetRunner) -> None:
    """An ordinary lane error holds nothing, so the next episode still runs."""
    runner = two_slots(async_runner, async_witness=False, concurrency=1)
    lane, calls = runner.pool.wait_for_lane, list[int]()

    def first_unavailable(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        if len(calls) == 1:
            raise WorkerError("independent witness lane unavailable")
        return lane(*args, **kwargs)

    runner.pool.wait_for_lane = first_unavailable
    summary = runner.run()
    assert summary.stop_reason == "episodes complete"
    assert summary.episodes_finished == 2 and summary.passed == 1
    assert not any(n.inflight for n in runner.pool.nodes)


@pytest.mark.slow
def test_control_failed_replay_submit_lets_the_other_slot_finish(
    async_runner: FleetRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = two_slots(async_runner, witness_queue_max=1)
    monkeypatch.setattr(ThreadPoolExecutor, "submit", ThreadPoolExecutor.submit)

    def is_replay(pool: Any, *args: Any, **kwargs: Any) -> bool:
        return pool is runner._replays

    inject(
        ThreadPoolExecutor, "submit", "before", only=is_replay, ready=lambda: runner._waiting == 1
    )
    with pytest.raises(CancelledError):
        run_unaided(runner)
    assert runner.summary.passed == 2
    check_settled(runner, permits=1)


@pytest.mark.slow
def test_drain_ends_the_waiting_slots_without_a_timer(
    async_runner: FleetRunner, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A normal stop, and the timer that bounds the drain cannot start its thread."""
    runner = two_slots(async_runner, witness_queue_max=1, witness_drain_s=3600.0)
    assert runner._capacity.acquire(blocking=False)

    def no_thread(self: threading.Timer) -> None:
        if self.function == runner._cancel_waiters:
            raise RuntimeError("can't start new thread")
        threading.Thread.start(self)

    monkeypatch.setattr(threading.Timer, "start", no_thread)

    def stop_once_waiting() -> None:
        wait_until(lambda: runner._waiting == 2)
        runner.stop("signal")

    stopper = threading.Thread(target=stop_once_waiting)
    stopper.start()
    run_unaided(runner)
    stopper.join()
    assert runner.summary.stop_reason == "signal"
    assert "Drain timer failed" in caplog.text
    check_settled(runner, permits=0)


def break_drain_timer(
    runner: FleetRunner, monkeypatch: pytest.MonkeyPatch, fault: str
) -> BaseException:
    """Only the drain timer of ``runner`` fails, in one of its three setup steps."""
    error: BaseException = CancelledError("timer") if fault == "interrupt" else MemoryError("timer")

    class Broken(threading.Timer):
        def __init__(self, interval: float, function: Callable[..., Any]) -> None:
            if fault == "construct":
                raise error
            super().__init__(interval, function)

        def start(self) -> None:
            assert fault in ("start", "interrupt") and self.daemon
            raise error

    if fault == "daemon":

        def refuse(self: threading.Timer, value: bool) -> None:
            raise error

        monkeypatch.setattr(Broken, "daemon", property(None, refuse), raising=False)
    timer = threading.Timer

    def create(interval: float, function: Callable[..., Any]) -> threading.Timer:
        mine = function == runner._cancel_waiters
        return Broken(interval, function) if mine else timer(interval, function)

    monkeypatch.setattr(threading, "Timer", create)
    return error


def lose_permit(runner: FleetRunner, slots: int) -> None:
    """Every slot waits, then the first one takes the only permit and loses it."""
    inject(runner._capacity, "acquire", "after", ready=lambda: runner._waiting == slots)


@pytest.mark.slow
@pytest.mark.parametrize("slots", [2, 3])
@pytest.mark.parametrize("fault", ["construct", "daemon", "interrupt"])
def test_failed_drain_timer_setup_still_ends_every_waiting_slot(
    async_runner: FleetRunner,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    fault: str,
    slots: int,
) -> None:
    runner = two_slots(async_runner, concurrency=slots, episodes=slots, witness_queue_max=1)
    error = break_drain_timer(runner, monkeypatch, fault)
    lose_permit(runner, slots)
    with pytest.raises(CancelledError) as caught:
        run_unaided(runner)
    if fault == "interrupt":
        # The interrupt goes on and keeps what it interrupted.
        assert caught.value is error and str(error.__context__) == "acquire"
        assert "Drain timer failed" not in caplog.text
    else:
        assert str(caught.value) == "acquire" and f"cancelling now: {error!r}" in caplog.text
    assert runner.summary.stop_reason == "replay permit failed"
    assert runner._drain_timer is None and runner._phase == "stopped"
    check_settled(runner, permits=0)
    assert not any(n.inflight for n in runner.pool.nodes)


@pytest.mark.slow
@pytest.mark.parametrize("fault", ["start", "none"])
def test_drain_ends_three_waiting_slots(
    async_runner: FleetRunner, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    runner = two_slots(async_runner, concurrency=3, episodes=3, witness_queue_max=1)
    if fault == "start":
        break_drain_timer(runner, monkeypatch, fault)
    lose_permit(runner, 3)
    with pytest.raises(CancelledError, match="acquire"):
        run_unaided(runner)
    assert runner.summary.stop_reason == "replay permit failed"
    assert (runner._drain_timer is None) == (fault == "start")
    check_settled(runner, permits=0)


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
@pytest.mark.parametrize("slots", [2, 3])
@pytest.mark.parametrize("fault", ["wake", "cancel", "phase"])
def test_fault_inside_a_stop_does_not_strand_the_waiting_slots(
    async_runner: FleetRunner, monkeypatch: pytest.MonkeyPatch, fault: str, slots: int
) -> None:
    """The stop, or the cancel that ends its drain, is itself interrupted halfway."""
    runner = two_slots(async_runner, concurrency=slots, episodes=slots, witness_queue_max=1)
    assert runner._capacity.acquire(blocking=False)
    if fault == "wake":
        inject(runner.pool, "wake_waiters", "before", ready=lambda: runner._waiting == slots)
    else:
        monkeypatch.setattr(fleet_runner.lifecycle, "drain", fleet_runner.lifecycle.drain)

        def this_step(*args: Any, force: bool = False, **kwargs: Any) -> bool:
            return force == (fault == "cancel")

        inject(fleet_runner.lifecycle, "drain", "before", only=this_step)
    raised: list[str] = []

    def stop_once_waiting() -> None:
        wait_until(lambda: runner._waiting == slots)
        try:
            runner.stop("signal")
        except CancelledError as exc:
            raised.append(str(exc))

    stopper = threading.Thread(target=stop_once_waiting)
    stopper.start()
    run_unaided(runner)
    stopper.join()
    assert raised == {"wake": ["wake_waiters"], "cancel": [], "phase": ["drain"]}[fault]
    assert runner.summary.stop_reason == "signal" and runner._cancel_replay.is_set()
    check_settled(runner, permits=0)


@pytest.mark.parametrize("force", [False, True])
def test_interrupted_drain_setup_still_sets_every_flag(tmp_path: Path, force: bool) -> None:
    runner = Trace(tmp_path).runner(concurrency=3, episodes=3)
    inject(runner, "_begin_drain", "before")
    inject(runner.pool, "wake_waiters", "after")
    with pytest.raises(CancelledError, match="wake_waiters") as caught:
        runner.stop("signal", cancel_replays=force)
    assert str(caught.value.__context__) == "_begin_drain"
    assert runner._stop.is_set() and runner._launch_done.is_set()
    assert runner._cancel_replay.is_set() == force and runner.summary.stop_reason == "signal"


@pytest.mark.parametrize("point", ["worker", "witness"])
def test_lost_pair_reservation_ends_the_waiting_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, point: str
) -> None:
    runner = board_runner(Trace(tmp_path), concurrency=2, episodes=2, acquire_timeout_s=2 * WAIT_S)
    waits = one_pair(runner, monkeypatch)
    only = is_witness if point == "witness" else is_worker
    inject(runner.pool, "release", "before", only=only, ready=waits.is_set)
    with pytest.raises(CancelledError):
        run_unaided(runner)
    assert runner.summary.stop_reason == f"{point} release failed"
    assert started(runner) == 1 and len(runner._returned) == 1
    assert runner.summary.deferred == 0 and board_rows(tmp_path) == (["failed"], [1])


def one_pair(runner: FleetRunner, monkeypatch: pytest.MonkeyPatch) -> threading.Event:
    """Only one pair fits. The event is set once another slot waits for it."""
    waits = threading.Event()
    ready = runner.pool._work_ready

    def work_ready(node: Any) -> bool:
        if any(n.inflight for n in runner.pool.nodes):
            waits.set()
            return False
        return ready(node)

    monkeypatch.setattr(runner.pool, "_work_ready", work_ready)
    return waits


def test_control_pair_lost_by_its_acquire_ends_at_the_error_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not at once: the other slot may be able to go on, so it retries a bounded time."""
    runner = Trace(tmp_path).runner(
        concurrency=2, episodes=2, acquire_timeout_s=0.1, max_consecutive_errors=3
    )
    waits = one_pair(runner, monkeypatch)
    inject(runner.pool, "acquire_research", "after", ready=waits.is_set)
    with pytest.raises(CancelledError):
        run_unaided(runner)
    assert runner.summary.stop_reason == "no independent witness daemon"
    assert started(runner) == 0 and runner.summary.deferred == 3


@pytest.mark.parametrize("fault", ["release", "acquire"])
def test_lost_gateway_lease_does_not_leave_the_other_slot_busy(tmp_path: Path, fault: str) -> None:
    """The gateway pool has room for one lease, and busy has no timeout and no error limit."""

    def factory(index: int, token: str, headers: Mapping[str, str]) -> ChatClient:
        return StubChat(headers=headers, token=token)

    trace = Trace(tmp_path, route=GatewayRoute(FakeAuthority(), factory, max_slots=1))
    runner = trace.runner(concurrency=2, episodes=2, idle_backoff_s=0.01)
    slots = runner.gateway_slots
    assert slots is not None
    side = "before" if fault == "release" else "after"
    inject(slots, fault, side, ready=lambda: runner.summary.deferred > 0)
    with pytest.raises(CancelledError):
        run_unaided(runner)
    if fault == "release":
        assert runner.summary.stop_reason == "gateway release failed" and started(runner) == 1
    else:
        # The lease that was granted is found and released, so the other slot does both.
        assert runner.summary.stop_reason.startswith("worker slot-0")
        trace.check_plan(runner, range(2))
    check_released(runner)


def file_permit_waits(gate: Path) -> bool:
    return any(gate.glob("*/wait-*"))


def fail_with_the_file_permit(runner: FleetRunner, gate: Path) -> None:
    """The first verify fails with the only permit in its hands, once the other slot waits."""
    client = runner.pool.nodes[1].client
    inject(client, "verify", "before", ready=lambda: file_permit_waits(gate))


def check_file_permit_free(runner: FleetRunner, gate: Path) -> None:
    """No ticket and no held slot. A cancelled wire call may still be on its way out."""
    host, admission = runner.pool.witness_host, WitnessAdmissionGate(gate, limit=1)
    assert host is not None and admission.host_dir(host).is_dir()
    wait_until(lambda: not file_permit_waits(gate))
    with admission.acquire(host, group="after", timeout_s=WAIT_S) as permit:
        assert permit.slot == 0


@pytest.mark.slow
def test_control_failed_verify_frees_the_file_permit_for_the_other_slot(
    async_runner: FleetRunner, tmp_path: Path
) -> None:
    """The failure starts the drain, and the other slot needs time for a whole replay.

    So the drain must not end first. ``run_unaided`` still bounds a permit that is never freed.
    """
    gate = tmp_path / "admission"
    runner = two_slots(
        async_runner,
        witness_admission_dir=gate,
        witness_admission_limit=1,
        witness_drain_s=3600.0,
    )
    fail_with_the_file_permit(runner, gate)
    with pytest.raises(CancelledError):
        run_unaided(runner)
    assert runner.summary.passed == 1 and runner.summary.episodes_finished == 2
    assert not file_permit_waits(gate)
    check_file_permit_free(runner, gate)
    check_settled(runner)


@pytest.mark.slow
def test_control_expired_drain_cancels_the_slot_that_wants_the_file_permit(
    async_runner: FleetRunner, tmp_path: Path
) -> None:
    """The other side: its replay cannot end before the drain, whichever step it has reached."""
    gate = tmp_path / "admission"
    runner = two_slots(
        async_runner,
        witness_admission_dir=gate,
        witness_admission_limit=1,
        witness_drain_s=0.001,
    )
    client = runner.pool.nodes[1].client
    verify = client.verify

    def verify_after_the_drain(*args: Any, **kwargs: Any) -> Any:
        assert runner._cancel_replay.wait(WAIT_S)
        return verify(*args, **kwargs)

    client.verify = verify_after_the_drain
    fail_with_the_file_permit(runner, gate)
    with pytest.raises(CancelledError):
        run_unaided(runner)
    assert runner._cancel_replay.is_set()
    assert runner.summary.passed == 0 and runner.summary.episodes_finished == 2
    assert runner.summary.verdicts["worker_error"] == 1
    check_file_permit_free(runner, gate)
    check_settled(runner)


def test_interrupted_gateway_acquire_releases_only_its_own_lease(tmp_path: Path) -> None:
    runner = Trace(tmp_path).runner(concurrency=1, episodes=1)
    slots = runner.gateway_slots
    assert slots is not None
    # Sorted before and after the lease of slot-00, so the order cannot hide a mix-up.
    acquire = GatewaySlotPool.acquire
    others = [acquire(slots, name, name) for name in ("a-other", "z-other")]
    inject(slots, "acquire", "after")
    with pytest.raises(CancelledError):
        runner.run_episode(0, "slot-00")
    assert slots.active_leases() == tuple(others)


@pytest.mark.parametrize("side", ["before", "after"])
@pytest.mark.parametrize("slots", [2, 3])
def test_interrupted_gateway_acquire_ignores_the_same_episode_on_another_slot(
    tmp_path: Path, slots: int, side: str
) -> None:
    """The pool keeps slots apart, not episode IDs."""
    runner = Trace(tmp_path).runner(concurrency=slots, episodes=slots)
    pool = runner.gateway_slots
    assert pool is not None
    # Sorted after slot-00, so a scan that goes on past its match would take one of these.
    others = [
        GatewaySlotPool.acquire(pool, f"slot-{i:02d}", episode_id(runner, 0))
        for i in range(1, slots)
    ]
    inject(pool, "acquire", side)
    with pytest.raises(CancelledError):
        runner.run_episode(0, "slot-00")
    assert pool.active_leases() == tuple(others)
    check_only_gateway_leases_left(runner)


def test_interrupted_gateway_acquire_keeps_a_lease_that_was_there_before(tmp_path: Path) -> None:
    runner = Trace(tmp_path).runner(concurrency=2, episodes=2)
    pool = runner.gateway_slots
    assert pool is not None
    held = GatewaySlotPool.acquire(pool, "slot-00", episode_id(runner, 0))
    inject(pool, "acquire", "before")
    with pytest.raises(CancelledError):
        runner.run_episode(0, "slot-00")
    assert pool.is_active(held)
    check_only_gateway_leases_left(runner)


@pytest.mark.parametrize(("slot", "index"), [("slot-01", 0), ("slot-00", 1)])
def test_interrupted_gateway_acquire_ignores_a_lease_made_meanwhile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, slot: str, index: int
) -> None:
    """Same episode on another slot, or another episode on the same slot."""
    runner = Trace(tmp_path).runner(concurrency=2, episodes=2)
    pool = runner.gateway_slots
    assert pool is not None
    made: list[GatewaySlotLease] = []

    def interrupted(*args: Any, **kwargs: Any) -> Any:
        made.append(GatewaySlotPool.acquire(pool, slot, episode_id(runner, index)))
        raise CancelledError("acquire")

    monkeypatch.setattr(pool, "acquire", interrupted)
    with pytest.raises(CancelledError):
        runner.run_episode(0, "slot-00")
    assert pool.active_leases() == tuple(made) and len(made) == 1
    check_only_gateway_leases_left(runner)


def check_only_gateway_leases_left(runner: FleetRunner) -> None:
    assert list(runner._returned) == [0] and runner._active == {}
    assert not any(n.inflight or n.bookings for n in runner.pool.nodes)


def test_control_stop_without_replays_starts_no_drain_timer(tmp_path: Path) -> None:
    runner = Trace(tmp_path).runner(concurrency=1, episodes=1)
    runner.stop("signal")
    assert runner._drain_timer is None and not runner._cancel_replay.is_set()


def test_control_telemetry_close_ends_a_live_writer(tmp_path: Path) -> None:
    writer = fleet_runner._TelemetryWriter(tmp_path / "events.db", "run")
    writer.emit("run.lifecycle", {"phase": "started"})
    writer.close()
    assert not writer._thread.is_alive()
    with TelemetryStore(tmp_path / "events.db") as store:
        assert [e.payload["phase"] for e in store.iter_events("run")] == ["started"]


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_telemetry_close_does_not_wait_for_a_dead_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def die(*args: Any, **kwargs: Any) -> None:
        raise SystemExit

    monkeypatch.setattr(TelemetryStore, "append", die)
    writer = fleet_runner._TelemetryWriter(tmp_path / "events.db", "run")
    writer.emit("run.lifecycle", {"phase": "started"})
    writer._thread.join(WAIT_S)
    assert not writer._thread.is_alive()
    writer._queue.maxsize = 1
    writer.emit("run.lifecycle", {"phase": "finished"})
    assert writer._queue.full()
    closing = threading.Thread(target=writer.close, daemon=True)
    closing.start()
    closing.join(WAIT_S)
    assert not closing.is_alive()


# ---------------------------------------------------------------------------
# Niche seeds and the board close log
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("error", [RuntimeError("x"), CancelledError("x")], ids=["error", "cancel"])
@pytest.mark.parametrize("point", ["host_telemetry_for", "_format_frontier_niches_summary"])
def test_error_while_the_hint_is_built_frees_the_niche_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, point: str, error: BaseException
) -> None:
    config = _make_config(tmp_path, handoff="code+notes")
    runner = FleetRunner(config, pool=_make_healthy_pool())
    problem = config.tasks[0].problem
    runner._account(problem, _make_outcome(runner, "a.rs", 4.0))
    seen: list[dict[str, int]] = []
    owner = runner if point == "host_telemetry_for" else fleet_runner
    call = getattr(owner, point)

    def failing(*args: Any, **kwargs: Any) -> Any:
        if point == "host_telemetry_for" and not runner._niche_inflight:
            return call(*args, **kwargs)
        seen.append(dict(runner._niche_inflight))
        raise error

    monkeypatch.setattr(owner, point, failing)
    with pytest.raises(type(error)):
        runner._prepare_episode_frontier_hint(problem)
    # Reserved already in the first case, and not yet in the second.
    assert [len(s) for s in seen] == [1 if point == "host_telemetry_for" else 0]
    assert runner._niche_inflight == {} and runner._niche_wave_selected == set()
    monkeypatch.setattr(owner, point, call)
    hint, reservation = runner._prepare_episode_frontier_hint(problem)
    assert hint is not None and hint.seed_patch and reservation is not None
    assert runner._niche_inflight == {reservation.attempt_id: 1}
    assert runner._niche_wave_selected == {reservation.attempt_id}


@pytest.mark.parametrize(
    "error", [OSError("refused"), CancelledError("x")], ids=["error", "cancel"]
)
@pytest.mark.parametrize("site", ["finalize", "abandon"])
def test_refused_board_close_is_logged_with_its_lease(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    site: str,
    error: BaseException,
) -> None:
    runner = board_runner(Trace(tmp_path))
    first = RuntimeError("first")

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise error

    monkeypatch.setattr(FleetBoard, "close_episode", refuse)
    if site == "abandon":
        monkeypatch.setattr(FleetBoard, "read_notes", raise_after(FleetBoard.read_notes, first))
    if site == "abandon" and isinstance(error, Exception):
        runner.run()  # The board error stopped the run and is not raised, as before.
    else:
        with pytest.raises(type(error)) as caught:
            runner.run()
        assert caught.value is error
    lease = episode_id(runner, 0)
    assert caplog.messages.count(f"Board lease {lease} was not closed: {error!r}") == 1
    assert board_rows(tmp_path) == (["active"], [0])
    check_released(runner)


# ---------------------------------------------------------------------------
# Scout phase: one episode at a time until the first promotion or enough completions
# ---------------------------------------------------------------------------


def scout_waiters(runner: FleetRunner) -> int:
    waiters: Any = vars(runner._scout_done)["_waiters"]
    return len(waiters)


def watch_scouts(runner: FleetRunner) -> list[tuple[int, list[int]]]:
    """Each number claimed in the scout phase while others were still open, with those."""
    overlaps: list[tuple[int, list[int]]] = []
    still_open: set[int] = set()
    claim, give_back, complete = (
        runner._claim_episode,
        runner._give_back,
        runner._complete_scout,
    )

    def traced_claim(slot: str) -> int | None:
        # The wait inside releases this lock completely, so nothing happens in between.
        with runner._lock:
            index = claim(slot)
            if index is not None and runner._scouting:
                if still_open:
                    overlaps.append((index, sorted(still_open)))
                still_open.add(index)
            return index

    def traced_give_back(index: int, slot: str) -> None:
        with runner._lock:
            still_open.discard(index)
            give_back(index, slot)

    def traced_complete() -> None:
        with runner._lock:
            still_open.clear()
            complete()

    runner._claim_episode = traced_claim
    runner._give_back = traced_give_back
    runner._complete_scout = traced_complete
    return overlaps


@pytest.mark.parametrize("slots", [2, 3])
@pytest.mark.parametrize("verdict", ["none", "defer", "busy", "lost"])
def test_deferred_scout_is_taken_over_and_stays_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, verdict: str, slots: int
) -> None:
    """Fails if the wait is merged as text: ``_defer`` no longer gives the number back.

    Waking the others there is too early. They would either claim next to a slot that still
    holds its reservations, or go back to sleep and miss the return of the number.
    """
    together = threading.Barrier(slots, timeout=WAIT_S)
    taken, claimed_early = threading.Event(), threading.Event()
    tries: list[str] = []

    def admission(index: int, slot: str, attempt: int) -> str | None:
        if not runner._scouting:
            # Exactly one number is left for each slot, and all of them run at once.
            together.wait()
            return None
        if tries:
            claimed_early.set()
        if index == 0:
            tries.append(slot)
            if len(tries) == 1:
                wait_until(lambda: scout_waiters(runner) == slots - 1)
                return None if verdict == "none" else verdict
            taken.set()
        return None

    trace = Trace(tmp_path, admission)
    events = tmp_path / "events.db"
    runner = trace.runner(
        concurrency=slots, episodes=2 + slots, scout_episodes=2, telemetry_db=events
    )
    overlaps = watch_scouts(runner)
    defer = runner._defer

    def traced_defer(reason: str, *, backpressure: bool = False) -> None:
        defer(reason, backpressure=backpressure)
        # The number is not back yet, so nobody else may start.
        assert not claimed_early.wait(0.3)

    def back_off(timeout: float | None = None) -> bool:
        assert taken.wait(WAIT_S), "no waiting slot took the deferred scout"
        return False

    monkeypatch.setattr(runner, "_defer", traced_defer)
    monkeypatch.setattr(runner._stop, "wait", back_off)
    summary = runner.run()
    assert overlaps == [] and summary.stop_reason == "episodes complete"
    if verdict == "none":
        assert len(tries) == 1 and summary.deferred == 0
    else:
        assert len(tries) == 2 and tries[0] != tries[1] and summary.deferred == 1
    with TelemetryStore(events) as store:
        done = [e.payload for e in store.iter_events("gw-run") if "episodes" in e.payload]
    # The deferral is not a completion.
    assert [(e["reason"], e["episodes"]) for e in done] == [("scout_budget_reached", 2)]
    trace.check_plan(runner, range(2 + slots))
    trace.check_no_leaks(runner)


@pytest.mark.slow
@pytest.mark.parametrize("slots", [2, 3])
def test_scout_waiting_for_its_witness_holds_the_fan_out(
    async_runner: FleetRunner, workers: list[FakeWorker], slots: int
) -> None:
    runner = two_slots(async_runner, concurrency=slots, episodes=1 + slots, scout_episodes=3)
    overlaps = watch_scouts(runner)
    started_during_scout: list[int] = []

    def verify(body: dict[str, Any], envelope: dict[str, Any]) -> None:
        if runner._scouting:
            # Also the slot that queued this replay is back and waits.
            wait_until(lambda: scout_waiters(runner) == slots)
            started_during_scout.append(runner.summary.episodes_started)

    workers[1].on_verify = verify
    run_unaided(runner)
    assert overlaps == [] and set(started_during_scout) == {1}
    # The first promotion ends the phase before the three completions.
    assert runner._scout_completed == 1 and runner.summary.promoted
    assert runner.summary.episodes_finished == 1 + slots
    check_settled(runner)


@pytest.mark.parametrize("slots", [2, 3])
@pytest.mark.parametrize("fault", [False, True], ids=["clean", "interrupted"])
@pytest.mark.parametrize("force", [False, True])
def test_stop_wakes_the_slots_that_wait_for_a_scout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, force: bool, fault: bool, slots: int
) -> None:
    """They end while the scout still runs, even if the stop itself fails right after."""
    trace = Trace(tmp_path)
    runner = trace.runner(concurrency=slots, episodes=5, scout_episodes=2)
    running, release = threading.Event(), threading.Event()
    ended: list[int] = []
    episode_llm, loop = runner._episode_llm, runner._worker_loop

    def held_llm(*args: Any) -> Any:
        running.set()
        assert release.wait(WAIT_S)
        return episode_llm(*args)

    def worker_loop(slot_index: int) -> None:
        loop(slot_index)
        ended.append(slot_index)

    monkeypatch.setattr(runner, "_episode_llm", held_llm)
    monkeypatch.setattr(runner, "_worker_loop", worker_loop)
    with ThreadPoolExecutor(1) as executor:
        run = executor.submit(runner.run)
        try:
            assert running.wait(WAIT_S)
            wait_until(lambda: scout_waiters(runner) == slots - 1)
            if fault:
                monkeypatch.setattr(fleet_runner.lifecycle, "drain", fleet_runner.lifecycle.drain)
                inject(fleet_runner.lifecycle, "drain", "before")
                with pytest.raises(CancelledError):
                    runner.stop("signal", cancel_replays=force)
            else:
                runner.stop("signal", cancel_replays=force)
            wait_until(lambda: len(ended) == slots - 1)
        finally:
            release.set()
        summary = run.result(timeout=WAIT_S)
    assert summary.stop_reason == "signal" and summary.episodes_started == 1
    assert len(trace.claims) == 1
    trace.check_no_leaks(runner)


@pytest.mark.parametrize("slots", [2, 3])
@pytest.mark.parametrize("daemon", [False, True], ids=["bounded", "daemon"])
@pytest.mark.parametrize("point", ["pair", "accept", "worker"])
def test_failed_scout_slot_stops_the_waiting_slots(
    tmp_path: Path, point: str, daemon: bool, slots: int
) -> None:
    runner = Trace(tmp_path).runner(
        concurrency=slots, episodes=None if daemon else 5, daemon=daemon, scout_episodes=2
    )
    call, name, only = {
        "pair": (runner.pool, "acquire_research", None),
        "accept": (runner, "_run_admitted", None),
        "worker": (runner.pool, "release", is_worker),
    }[point]
    inject(call, name, "before", only=only, ready=lambda: scout_waiters(runner) == slots - 1)
    with pytest.raises(CancelledError):
        run_unaided(runner)
    # A failed release has stopped the run already, and the first reason stays.
    reason = "worker release failed" if point == "worker" else "scout worker failed"
    assert runner.summary.stop_reason == reason
    assert len(runner.summary.slot_failures) == 1 and scout_waiters(runner) == 0
    slots_pool = runner.gateway_slots
    assert slots_pool is not None and slots_pool._active == {} and runner._active == {}


@pytest.mark.parametrize("slots", [2, 3])
def test_error_at_the_end_of_the_scout_phase_still_starts_the_fan_out(
    tmp_path: Path, slots: int
) -> None:
    def admission(index: int, slot: str, attempt: int) -> str | None:
        if index == 0:
            wait_until(lambda: scout_waiters(runner) == slots - 1)
        return None

    trace = Trace(tmp_path, admission)
    runner = trace.runner(concurrency=slots, episodes=4, scout_episodes=1)

    def phase_end(kind: str, payload: dict[str, object], **identity: Any) -> bool:
        return payload.get("phase") == "scout_completed"

    inject(runner, "_emit", "before", only=phase_end)
    with pytest.raises(CancelledError):
        run_unaided(runner)
    assert len(runner.summary.slot_failures) == 1
    trace.check_plan(runner, range(4))
    trace.check_no_leaks(runner)


@pytest.mark.parametrize(
    ("slots", "late_return"), [(2, False), (3, False), (2, True)], ids=["2", "3", "late-return"]
)
def test_daemon_goes_on_with_one_slot_less_after_the_scouts(
    tmp_path: Path, slots: int, late_return: bool
) -> None:
    died: list[str] = []

    def admission(index: int, slot: str, attempt: int) -> str | None:
        if index == 1 and not died:
            died.append(slot)
            if late_return:
                assert runner._stop.wait(WAIT_S)
            raise KeyboardInterrupt("dead")
        if index >= 5 and died:
            runner.stop("signal")
        return None

    trace = Trace(tmp_path, admission)
    runner = trace.runner(concurrency=slots, episodes=None, daemon=True, scout_episodes=1)
    with pytest.raises(KeyboardInterrupt, match="dead"):
        run_unaided(runner)
    assert runner.summary.stop_reason == "signal"
    assert runner.summary.slot_failures == [f"{died[0]}: KeyboardInterrupt"]
    # A returned number is retried only until it starts or the run stops.
    finished = sum(leg == episode_id(runner, 1) for leg, _ in trace.finished)
    assert finished + runner._returned.count(1) == 1
    trace.check_no_leaks(runner)
