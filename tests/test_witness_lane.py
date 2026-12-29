import random
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import replace
from functools import partial
from typing import Any, cast
from unittest.mock import Mock, patch

import pytest

from swarmlab.cluster.fleet_runner import NodePool, NodeState
from swarmlab.harness.live_agent import RemoteWorkerClient, WorkerError, WorkerHealth


def test_failed_probe_recovers_after_failed_release() -> None:
    probe = Mock(spec=RemoteWorkerClient)
    ok = client("worker").health()
    probe.health.side_effect = [ok, WorkerError("offline"), ok]
    pool = NodePool(["worker"], client_factory=lambda _: probe)
    pool.refresh()
    node = pool.acquire(timeout_s=0)
    assert node is not None
    pool.refresh(force=True)
    assert not node.healthy and pool.acquire(timeout_s=0) is None
    pool.release(node, failed=True)
    assert node.last_checked == 0
    pool.refresh()
    assert pool.acquire(timeout_s=0) is node and probe.health.call_count == 3


def client(name: str) -> RemoteWorkerClient:
    mock = Mock(spec=RemoteWorkerClient)
    host = name.split(":")[0]
    mock.health.return_value = WorkerHealth(True, host, name, 4, 512, 512, 0, 4, ())
    return mock


def test_dedicated_lane_is_host_wide_and_atomic() -> None:
    pool = NodePool(["a:1", "a:2", "b", "c"], witness_host="a", client_factory=client)
    pool.refresh()
    single = pool.acquire(timeout_s=0)
    assert single and single.node_name != "a"
    pool.release(single)
    pair = pool.acquire_pair(timeout_s=0)
    assert pair is not None
    work, witness = pair
    assert witness and witness.node_name == "a" and work.node_name != "a"
    assert pool.acquire_pair(timeout_s=0, allow_same_node_witness=True) is None
    assert pool.acquire_witness(work, timeout_s=0) is None
    assert sum(n.inflight for n in pool.nodes) == 2
    pool.release(witness)
    assert pool.pick_witness(work) is witness


@pytest.mark.parametrize("drift", ["restart", "hostname"])
def test_booking_identity_drain(drift: str) -> None:
    probes = {name: Mock(spec=RemoteWorkerClient) for name in ("a:1", "a:2", "work")}
    for name, probe in probes.items():
        probe.health.return_value = replace(client(name).health(), verify_slots=2)
    pool = NodePool(
        list(probes), witness_hosts=("a", "b"), client_factory=lambda name: probes[name]
    )
    pool.witness_concurrency = 2
    pool.refresh()
    work = pool.acquire(timeout_s=0)
    assert work
    first = pool.acquire_witness(work, timeout_s=0)
    assert first and first.url == "a:1" and first.health
    host = "a" if drift == "restart" else "b"
    probes[first.url].health.return_value = replace(first.health, node=host, daemon_id="new")
    pool.refresh(force=True)
    assert first.reserved_host == "a" and first.reserved_daemon == "a:1"
    second = pool.acquire_witness(work, timeout_s=0)
    assert second and second.url == "a:2"
    assert pool.witness_status()["a"]["inflight"] == 2
    assert pool.acquire_witness(work, timeout_s=0) is None
    pool.release(first, witness=True)
    assert pool.acquire_witness(work, timeout_s=0) is first
    assert first.reserved_host == host and first.reserved_daemon == "new"
    assert first.witness_retry_at == 0 and first.failures == 0
    pool.release(first, witness=True)
    pool.release(second, witness=True)
    pool.release(work)


def test_missing_lane_never_falls_back() -> None:
    pool = NodePool(["b", "c"], witness_host="a", client_factory=client)
    pool.refresh()
    assert pool.acquire_pair(timeout_s=0, allow_same_node_witness=True) is None
    assert not any(n.inflight for n in pool.nodes)


def test_stalled_probe_does_not_block_cold_pair_selection() -> None:
    entered, resume = threading.Event(), threading.Event()
    slow = Mock(spec=RemoteWorkerClient)

    def stall() -> WorkerHealth:
        entered.set()
        resume.wait(5)
        return client("slow").health()

    slow.health.side_effect = stall
    pool = NodePool(["slow", "b", "c"], client_factory=lambda n: slow if n == "slow" else client(n))
    thread = threading.Thread(target=pool.refresh)
    thread.start()
    try:
        assert entered.wait(2)
        pair = pool.acquire_pair(timeout_s=1)
        assert pair and pair[1] and thread.is_alive()
        pool.release(pair[0])
        pool.release(pair[1])
        slow.health.assert_called_once()
    finally:
        resume.set()
        thread.join(2)


def test_lane_with_active_verify_from_another_scheduler_is_busy() -> None:
    def fleet(verifies: int) -> NodePool:
        def factory(name: str) -> RemoteWorkerClient:
            if name != "a":
                return client(name)
            mock = Mock(spec=RemoteWorkerClient)
            mock.health.return_value = WorkerHealth(
                True, "a", "a", 4, 512, 512, 0, 4, (), active_verifies=verifies
            )
            return mock

        pool = NodePool(["a", "b"], witness_host="a", client_factory=factory)
        pool.refresh()
        return pool

    busy = fleet(1)
    work = busy.acquire(timeout_s=0)
    assert work is not None and work.node_name == "b"
    assert busy.lane_busy() and busy.acquire_witness(work, timeout_s=0) is None
    assert busy.acquire_pair(timeout_s=0) is None
    assert [n.inflight for n in busy.nodes] == [0, 1]
    idle = fleet(0)
    assert not idle.lane_busy()
    pair = idle.acquire_pair(timeout_s=0)
    assert pair and pair[1] and pair[1].node_name == "a"


def test_health_parses_optional_active_verifies() -> None:
    worker = RemoteWorkerClient("http://127.0.0.1:1")
    base: dict[str, object] = {
        "ok": True,
        "node": "a",
        "daemon_id": "d",
        "vcpus": 1,
        "ram_free_mib": 1,
        "ramdisk_free_mib": 1,
        "active_sessions": 0,
        "max_sessions": 1,
        "snapshots_cached": [],
    }
    with patch.object(RemoteWorkerClient, "_request", return_value=base):
        assert worker.health().active_verifies == 0
    with patch.object(RemoteWorkerClient, "_request", return_value={**base, "active_verifies": 2}):
        assert worker.health().active_verifies == 2


@pytest.mark.parametrize("timeout", [None, 0.02])
def test_refresh_bounds_wait_without_forgetting_probe(timeout: float | None) -> None:
    release = threading.Event()
    probe = Mock(spec=RemoteWorkerClient)

    def stalled() -> WorkerHealth:
        release.wait(3)
        raise RuntimeError("bad response")

    probe.health.side_effect = stalled
    pool = NodePool(["a"], timeout_s=0.1, client_factory=lambda _: probe)
    try:
        start = time.monotonic()
        pool.refresh(timeout_s=timeout)
        assert time.monotonic() - start < 1
        done = pool._checking["a"]
        assert pool.schedule_health(force=True) == [done]
    finally:
        release.set()
    assert done.wait(1) and not pool._checking
    assert not pool.nodes[0].healthy and pool.nodes[0].last_error == "bad response"


def test_probe_start_failure_allows_retry() -> None:
    pool = NodePool(["a"], client_factory=client)
    with (
        patch.object(threading.Thread, "start", side_effect=RuntimeError("thread limit")),
        pytest.raises(RuntimeError, match="thread limit"),
    ):
        pool.refresh()
    assert not pool._checking
    pool.refresh()
    assert pool.has_healthy_work()


@pytest.mark.parametrize("state", ["offline", "quarantined", "busy", "unjailed"])
def test_multi_host_strict_failover(state: str) -> None:
    def factory(name: str) -> RemoteWorkerClient:
        mock = Mock(spec=RemoteWorkerClient)
        mock.health.return_value = WorkerHealth(
            True,
            name,
            name,
            4,
            512,
            512,
            0,
            4,
            (),
            jailed_verify=name == "b" or (name == "a" and state != "unjailed"),
            active_verifies=int(name == "a" and state == "busy"),
            available_verify_slots=0 if name == "a" and state == "quarantined" else 1,
        )
        if name == "a" and state == "offline":
            mock.health.side_effect = WorkerError("offline")
        return mock

    pool = NodePool(["a", "b", "work"], witness_hosts=(" A", "B", "a"), client_factory=factory)
    pool.refresh()
    work = pool.acquire(timeout_s=0)
    assert work and work.node_name == "work"
    assert pool.has_jailed_witness(1)
    assert not pool.lane_busy(require_jailed=True)
    witness = pool.wait_for_lane(work, 1, lambda: False, deadline_s=2, require_jailed=True)
    assert witness.node_name == "b"
    assert pool.lane_busy(require_jailed=True)
    assert pool.acquire_witness(work, timeout_s=0, require_jailed=True) is None
    pool.release(witness, witness=True)
    assert pool.acquire_witness(work, timeout_s=1, require_jailed=True) is witness


def test_multi_host_no_jailed_lane() -> None:
    pool = NodePool(["a", "b", "work"], witness_host="a,b", client_factory=client)
    pool.refresh()
    work = pool.acquire(timeout_s=0)
    assert work and not pool.has_jailed_witness(1)
    assert pool.acquire_witness(work, timeout_s=0, require_jailed=True) is None


def test_failed_witness_penalty_survives_successful_health_refresh() -> None:
    pool = NodePool(["a", "b", "work"], witness_host="a,b", client_factory=client)
    pool.refresh()
    work = pool.acquire(timeout_s=0)
    assert work is not None
    first = pool.acquire_witness(work, timeout_s=0)
    assert first and first.node_name == "a"
    pool.release(first, failed=True, witness=True)
    pool.refresh(force=True)
    for _ in range(3):
        peer = pool.acquire_witness(work, timeout_s=0)
        assert peer and peer.node_name == "b"
        pool.release(peer, witness=True)


# ---------------------------------------------------------------------------
# Arrival order of the dedicated lane
# ---------------------------------------------------------------------------

WAIT_S = 20.0


def spawn[T](name: str, call: Callable[[], T]) -> Future[T]:
    """Run ``call`` on a daemon thread called ``name``, so a failed test cannot hang."""
    future: Future[T] = Future()

    def run() -> None:
        try:
            future.set_result(call())
        except BaseException as exc:
            future.set_exception(exc)

    threading.Thread(target=run, name=name, daemon=True).start()
    return future


class Line:
    """Decides which waiter looks at the lane first after a wakeup.

    Without ``poll`` nobody wakes up by a timeout, so a lost wakeup fails the test.
    """

    def __init__(self, pool: NodePool, *, poll: bool = False) -> None:
        self.pool, self.poll = pool, poll
        self.first: str | None = None
        self.asleep: str | None = None
        self.parked: defaultdict[str, threading.Event] = defaultdict(threading.Event)
        self._real = pool._cond.wait
        pool._cond.wait = self._wait

    def _wait(self, timeout: float | None = None) -> bool:
        me = threading.current_thread().name
        limit = timeout if self.poll else None
        self.parked[me].set()
        woken = self._real(limit)
        while self.first not in (None, me) or self.asleep == me:
            woken = self._real(limit)
        if self.first == me:
            # Still under the lock: the others look only after this waiter parks or leaves.
            self.first = None
            self.pool._cond.notify_all()
        return woken

    def park(self, name: str) -> None:
        assert self.parked[name].wait(WAIT_S), f"{name} does not wait"

    def release(self, node: NodeState, first: str | None = None) -> None:
        with self.pool._lock:
            self.first = first
            if first is not None:
                self.parked[first].clear()
            self.pool.release(node, witness=True)


def lane_pool(*urls: str, hosts: tuple[str, ...] = ("a",)) -> tuple[NodePool, NodeState]:
    """A pool whose health never expires, so no probe wakes a waiter by accident."""
    pool = NodePool([*(urls or hosts), "work"], witness_hosts=hosts, client_factory=client)
    pool._ttl = 1e9
    pool.refresh()
    return pool, next(n for n in pool.nodes if n.url == "work")


def take(pool: NodePool, work: NodeState) -> NodeState:
    lane = pool.acquire_witness(work, timeout_s=0)
    assert lane is not None
    return lane


def test_newcomer_at_the_release_does_not_pass() -> None:
    pool, work = lane_pool()
    line = Line(pool)
    lane = take(pool, work)
    old = spawn("old", lambda: pool.wait_for_lane(work, WAIT_S, lambda: False))
    line.park("old")
    with pool._lock:  # The newcomer looks before the old waiter can wake up.
        pool.release(lane, witness=True)
        assert pool.acquire_witness(work, timeout_s=0) is None
    assert old.result(WAIT_S) is lane


def test_arrival_order_under_contention() -> None:
    pool, work = lane_pool()
    line = Line(pool)
    lane = take(pool, work)
    names = [f"w{i}" for i in range(6)]
    queue: list[tuple[str, Future[NodeState]]] = []

    def arrive(name: str) -> None:
        line.parked[name].clear()
        queue.append((name, spawn(name, lambda: pool.wait_for_lane(work, WAIT_S, lambda: False))))
        line.park(name)

    for name in names:
        arrive(name)
    for turn in range(300):
        # Another waiter looks first each time: the last, the middle, the next one.
        line.release(lane, first=queue[-1 - turn % len(queue)][0])
        name, granted = queue.pop(0)
        assert granted.result(WAIT_S) is lane, turn
        assert not any(waiter.done() for _, waiter in queue)
        arrive(name)
    for _ in names:
        line.release(lane)
        assert queue.pop(0)[1].result(WAIT_S) is lane
    line.release(lane)
    assert not pool.lane_busy()


def queue_up(line: Line, name: str, call: Callable[[], NodeState]) -> Future[NodeState]:
    waiter = spawn(name, call)
    line.park(name)
    return waiter


def test_place_survives_acquisition_windows() -> None:
    pool, work = lane_pool()
    line = Line(pool, poll=True)
    lane = take(pool, work)
    windows, enough = 0, threading.Event()
    acquire = pool.acquire_witness

    def counted(*args: Any, **kwargs: Any) -> NodeState | None:
        nonlocal windows
        if threading.current_thread().name == "old":
            windows += 1
            if windows > 4:
                enough.set()
        return acquire(*args, **kwargs)

    with patch.object(pool, "acquire_witness", counted):
        old = queue_up(line, "old", lambda: pool.wait_for_lane(work, 0.05, lambda: False))
        new = queue_up(line, "new", lambda: pool.wait_for_lane(work, WAIT_S, lambda: False))
        assert enough.wait(WAIT_S)
        line.release(lane, first="new")
        assert old.result(WAIT_S) is lane and not new.done()
        pool.release(lane, witness=True)
        assert new.result(WAIT_S) is lane


def test_a_place_alone_holds_nobody_back_and_wins_on_return() -> None:
    pool, work = lane_pool()
    line = Line(pool)
    lane = take(pool, work)
    place = pool.arrive()  # As an episode does that now salvages, or that has ended.
    second = queue_up(line, "second", lambda: pool.wait_for_lane(work, WAIT_S, lambda: False))
    third = queue_up(line, "third", lambda: pool.wait_for_lane(work, WAIT_S, lambda: False))
    line.release(lane, first="third")
    assert second.result(WAIT_S) is lane
    back = queue_up(
        line, "back", lambda: pool.wait_for_lane(work, WAIT_S, lambda: False, place=place)
    )
    line.release(lane, first="third")
    assert back.result(WAIT_S) is lane and not third.done()
    line.release(lane)
    assert third.result(WAIT_S) is lane and not pool._line


@pytest.mark.parametrize("why", ["same_host", "same_daemon", "excluded", "unjailed"])
def test_waiter_that_cannot_use_the_free_host_blocks_nobody(why: str) -> None:
    pool, work = lane_pool("a", "b", hosts=("a", "b"))
    other = work
    if why in ("same_host", "same_daemon"):
        assert work.health
        name, daemon = ("a.", "x") if why == "same_host" else ("elsewhere", "a")
        other = NodeState("other", client("other"), healthy=True)
        other.health = replace(work.health, node=name, daemon_id=daemon)
    a, b = (next(n for n in pool.nodes if n.url == url) for url in "ab")
    assert b.health
    b.health = replace(b.health, jailed_verify=True)
    line = Line(pool)
    assert {take(pool, work).url, take(pool, work).url} == {"a", "b"}
    first = queue_up(
        line,
        "first",
        lambda: cast(
            NodeState,
            pool.acquire_witness(
                other,
                timeout_s=WAIT_S,
                require_jailed=why == "unjailed",
                excluded=frozenset({"a"} if why == "excluded" else ()),
            ),
        ),
    )
    second = queue_up(line, "second", lambda: pool.wait_for_lane(work, WAIT_S, lambda: False))
    line.release(a, first="first")
    assert second.result(WAIT_S) is a and not first.done()
    line.release(b)
    assert first.result(WAIT_S) is b


def test_two_hosts_serve_two_waiters_at_once() -> None:
    pool, work = lane_pool("a", "b", hosts=("a", "b"))
    line = Line(pool)
    lanes = take(pool, work), take(pool, work)
    waiters = [
        queue_up(line, n, lambda: pool.wait_for_lane(work, WAIT_S, lambda: False))
        for n in ("one", "two", "three")
    ]
    with pool._lock:
        line.first = "three"
        for lane in lanes:
            pool.release(lane, witness=True)
    assert {waiters[0].result(WAIT_S).url, waiters[1].result(WAIT_S).url} == {"a", "b"}
    assert not waiters[2].done()
    line.release(lanes[1])
    assert waiters[2].result(WAIT_S) is lanes[1]


@pytest.mark.parametrize("end", ["cancel", "deadline", "error", "interrupt", "window"])
def test_a_waiter_that_leaves_wakes_the_next_one(end: str) -> None:
    pool, work = lane_pool()
    line = Line(pool)
    lane = take(pool, work)
    gone, broken = threading.Event(), threading.Event()
    candidates, now = pool._witness_candidates_locked, time.monotonic
    late = 0.0

    def choose(*args: Any, **kwargs: Any) -> list[NodeState]:
        if broken.is_set() and threading.current_thread().name == "first":
            raise KeyboardInterrupt if end == "interrupt" else RuntimeError("choose")
        return candidates(*args, **kwargs)

    def first_wait() -> NodeState:
        if end == "window":
            assert pool.acquire_witness(work, timeout_s=WAIT_S) is None
            raise WorkerError("window")
        return pool.wait_for_lane(
            work, WAIT_S, gone.is_set, deadline_s=WAIT_S if end == "deadline" else None
        )

    clock = Mock(wraps=time)
    clock.monotonic.side_effect = lambda: (
        now() + (late if threading.current_thread().name == "first" else 0.0)
    )
    with (
        patch("swarmlab.cluster.fleet_runner.time", clock),
        patch.object(pool, "_witness_candidates_locked", choose),
    ):
        first = queue_up(line, "first", first_wait)
        second = queue_up(line, "second", lambda: pool.wait_for_lane(work, WAIT_S, lambda: False))
        # The second waiter looks first and steps back. Only the first one can wake it now.
        with pool._lock:
            line.parked["second"].clear()
            line.release(lane, first="second")
            late = WAIT_S + 1 if end in ("deadline", "window") else 0.0
            if end == "cancel":
                line.first = None
                gone.set()
            elif end in ("error", "interrupt"):
                broken.set()
            if end in ("deadline", "window"):
                # Nothing is free when its time is up.
                lane.inflight += 1
                lane.bookings.append(lane.identity)
        with pytest.raises((WorkerError, RuntimeError, KeyboardInterrupt)):
            first.result(WAIT_S)
        if end in ("deadline", "window"):
            assert len(pool._line) == 1 and not second.done()
            pool.release(lane, witness=True)
        assert second.result(WAIT_S) is lane
    assert not pool._line


@pytest.mark.parametrize("end", ["window", "deadline"])
def test_lane_freed_before_a_late_waiter_leaves_goes_to_the_next_one(end: str) -> None:
    """The next waiter steps back for one whose time is already up. No release follows."""
    pool, work = lane_pool()
    line = Line(pool, poll=True)
    lane = take(pool, work)
    leaving, resume = threading.Event(), threading.Event()
    leave = pool._leave

    def slow_leave(place: int | None) -> None:
        if threading.current_thread().name == "first":
            leaving.set()
            assert resume.wait(WAIT_S)
        leave(place)

    def first_wait() -> NodeState | None:
        if end == "window":
            return pool.acquire_witness(work, timeout_s=0.05)
        return pool.wait_for_lane(work, WAIT_S, lambda: False, deadline_s=0.05)

    with patch.object(pool, "_leave", slow_leave):
        first = spawn("first", first_wait)
        assert leaving.wait(WAIT_S)
        line.poll = False
        pool.release(lane, witness=True)
        second = queue_up(line, "second", lambda: pool.wait_for_lane(work, WAIT_S, lambda: False))
        assert not second.done()
        resume.set()
        assert second.result(WAIT_S) is lane
        if end == "window":
            assert first.result(WAIT_S) is None
        else:
            with pytest.raises(WorkerError, match="deadline"):
                first.result(WAIT_S)


def only(pool: NodePool, work: NodeState, hosts: str) -> Callable[[], NodeState]:
    """A wait that can use only ``hosts``."""
    excluded = frozenset(n.url for n in pool.nodes if n.url not in hosts)

    def wait() -> NodeState:
        lane = pool.acquire_witness(work, timeout_s=WAIT_S, excluded=excluded)
        assert lane is not None
        return lane

    return wait


def test_waiters_for_different_free_hosts_do_not_block_each_other() -> None:
    pool, work = lane_pool(hosts=("a", "b"))
    line = Line(pool)
    lanes = {n.url: n for n in (take(pool, work), take(pool, work))}
    old = queue_up(line, "old", only(pool, work, "a"))
    with pool._lock:
        for lane in lanes.values():
            pool.release(lane, witness=True)
        new = pool.acquire_witness(work, timeout_s=0, excluded=frozenset({"a"}))
        assert new is lanes["b"]
    assert old.result(WAIT_S) is lanes["a"]


@pytest.mark.parametrize(
    ("needs", "served"),
    [
        (("ab", "ab", "ab"), "01"),
        (("ab", "a", "ab"), "01"),
        (("ab", "b", "ab"), "01"),
        (("ab", "ab", "a"), "01"),
        (("a", "a", "ab"), "02"),
    ],
)
@pytest.mark.parametrize("look", ["0", "1", "2"])
def test_three_waiters_on_two_free_hosts(needs: tuple[str, ...], served: str, look: str) -> None:
    """The same two are served, whoever looks first."""
    pool, work = lane_pool(hosts=("a", "b"))
    line = Line(pool)
    lanes = take(pool, work), take(pool, work)
    waiters = [queue_up(line, str(i), only(pool, work, need)) for i, need in enumerate(needs)]
    with pool._lock:
        line.first = look
        for lane in lanes:
            pool.release(lane, witness=True)
    got = {i: waiters[int(i)].result(WAIT_S) for i in served}
    assert {n.url for n in got.values()} == {"a", "b"}
    assert all(n.url in needs[int(i)] for i, n in got.items())
    (last,) = (w for i, w in enumerate(waiters) if str(i) not in served)
    assert not last.done()
    for lane in got.values():
        line.release(lane)
    assert last.result(WAIT_S)


def test_two_slots_on_one_host_serve_the_first_two() -> None:
    pool, work = lane_pool()
    pool.witness_concurrency = 2
    lane = pool.nodes[0]
    assert lane.health
    lane.health = replace(lane.health, verify_slots=2)
    line = Line(pool)
    assert take(pool, work) is take(pool, work) is lane
    waiters = [queue_up(line, n, only(pool, work, "a")) for n in ("one", "two", "three", "four")]
    with pool._lock:
        line.first = "three"
        pool.release(lane, witness=True)
        pool.release(lane, witness=True)
    assert waiters[0].result(WAIT_S) is waiters[1].result(WAIT_S) is lane
    assert lane.witness_inflight == 2 and not waiters[2].done() and not waiters[3].done()
    line.release(lane, first="four")
    assert waiters[2].result(WAIT_S) is lane and not waiters[3].done()
    line.release(lane)
    assert waiters[3].result(WAIT_S) is lane


@pytest.mark.parametrize("first", ["old", "next"])
def test_second_daemon_on_the_host_does_not_let_a_newcomer_pass(first: str) -> None:
    """A full one-slot daemon closes its host, so the order of the grants matters."""
    pool, work = lane_pool("a:1", "a:2")
    pool.witness_concurrency = 2
    roomy, small = pool.nodes[:2]
    assert roomy.health
    roomy.health = replace(roomy.health, verify_slots=2)
    line = Line(pool)
    assert {take(pool, work).url, take(pool, work).url} == {"a:1", "a:2"}
    old = queue_up(line, "old", lambda: pool.wait_for_lane(work, WAIT_S, lambda: False))
    after = queue_up(line, "next", lambda: pool.wait_for_lane(work, WAIT_S, lambda: False))
    with pool._lock:
        pool.release(roomy, witness=True)
        assert pool.acquire_witness(work, timeout_s=0) is None  # The other one is still full.
        line.first = first
        pool.release(small, witness=True)
        assert pool.acquire_witness(work, timeout_s=0) is None
    assert old.result(WAIT_S) is roomy
    # No release and no poll in between: the first one wakes the next one when it leaves.
    assert after.result(WAIT_S) is small


def crowded_pool(rng: random.Random, hosts: str, cap: int) -> tuple[NodePool, NodeState]:
    """Up to three URLs per host, some of them aliases, with random slots and jails."""
    urls = [f"{host}:{i}" for host in hosts for i in range(rng.randint(1, 3))]
    pool, work = lane_pool(*urls, hosts=tuple(hosts))
    pool.witness_concurrency = cap
    for node in pool.nodes[:-1]:
        assert node.health
        node.health = replace(
            node.health,
            daemon_id=node.url if rng.random() < 0.7 else f"{node.url[0]}:0",
            verify_slots=rng.randint(1, 2),
            jailed_verify=rng.random() < 0.5,
        )
    pool._mark_aliases_locked()
    return pool, work


@pytest.mark.parametrize("cap", [1, 2])
@pytest.mark.parametrize("hosts", ["a", "ab", "abc"])
def test_real_grants_follow_the_order_and_leave_no_usable_slot(hosts: str, cap: int) -> None:
    """Six waiters with random needs look in random order until nobody gets anything."""
    rng = random.Random(f"{hosts}{cap}")
    grants = 0
    for _ in range(60):
        pool, work = crowded_pool(rng, hosts, cap)
        held: list[NodeState] = []
        while lane := pool.acquire_witness(work, timeout_s=0):
            held.append(lane)
        looks = {
            pool.arrive(): partial(
                pool.acquire_witness,
                work,
                timeout_s=0,
                require_jailed=rng.random() < 0.3,
                excluded=frozenset(n.url for n in pool.nodes if rng.random() < 0.4),
                keep_place=True,
            )
            for _ in range(6)
        }
        assert not any([look(place=place) for place, look in looks.items()])  # All in line.
        for lane in held:
            if rng.random() < 0.8:
                pool.release(lane, witness=True)

        def usable(pool: NodePool = pool) -> dict[int, set[str]]:
            """The free hosts of everybody who still waits, by the capacity rules alone."""
            found = {i: {n.identity[0] for n in line[1]()} for i, line in pool._line.items()}
            return {i: found[i] for i in sorted(found) if found[i]}

        while could := usable():
            assert pool._turn(min(could)) is not None  # So nobody waits for nothing.
            for place in rng.sample(sorted(pool._line), len(pool._line)):
                could = usable()
                lane = looks[place](place=place)
                if lane is None:
                    # Only earlier ones that take their own slot first can be the reason.
                    ahead = set[str]().union(*(h for i, h in could.items() if i < place))
                    assert could.get(place, set[str]()) <= ahead
                else:
                    host = lane.identity[0]
                    assert not [i for i, h in could.items() if i < place and host in h]
                    pool._leave(place)
                    grants += 1
    assert grants > 30  # Not vacuous: at most one per round with a single slot.


def test_strict_waiter_without_a_jailed_host_is_not_held_back() -> None:
    """An older ordinary waiter keeps the free lane. For this one it is still unavailable."""
    pool, work = lane_pool()
    lane = take(pool, work)
    line = Line(pool)
    old = queue_up(line, "old", lambda: pool.wait_for_lane(work, WAIT_S, lambda: False))
    with pool._lock:
        line.asleep = "old"
        pool.release(lane, witness=True)
    windows = Mock(side_effect=pool.acquire_witness)
    with (
        patch.object(pool, "acquire_witness", windows),
        patch.object(pool, "has_jailed_witness", return_value=False) as probe,
        pytest.raises(WorkerError, match="unavailable"),
    ):
        # The limit only ends a failing test.
        line.poll = True
        pool.wait_for_lane(
            work, 0.05, lambda: windows.call_count > 4, deadline_s=WAIT_S, require_jailed=True
        )
    assert windows.call_count == probe.call_count == 1 and not old.done()
    with pool._lock:
        line.asleep = None
        pool._cond.notify_all()
    assert old.result(WAIT_S) is lane


def test_error_in_the_check_of_an_earlier_waiter_does_not_end_a_later_one() -> None:
    pool, work = lane_pool()
    broken = Mock(side_effect=RuntimeError("choose"))
    pool._line[pool.arrive()] = (lambda: False, broken)
    assert pool.acquire_witness(work, timeout_s=0) is pool.nodes[0]
    broken.assert_called_once()


def test_stopped_waiter_that_still_sleeps_holds_nobody_back() -> None:
    pool, work = lane_pool()
    line = Line(pool)
    lane = take(pool, work)
    stop = threading.Event()
    first = queue_up(line, "first", lambda: pool.wait_for_lane(work, WAIT_S, stop.is_set))
    second = queue_up(line, "second", lambda: pool.wait_for_lane(work, WAIT_S, lambda: False))
    with pool._lock:
        line.asleep = "first"
        stop.set()
        pool.release(lane, witness=True)
    assert second.result(WAIT_S) is lane and not first.done()
    with pool._lock:
        line.asleep = None
        pool._cond.notify_all()
    with pytest.raises(WorkerError, match="unavailable"):
        first.result(WAIT_S)
    assert not pool._line


def test_slow_probe_holds_nobody_back() -> None:
    """A strict waiter without a visible jailed lane probes outside the line."""
    pool, work = lane_pool()
    lane = pool.nodes[0]
    probing, resume = threading.Event(), threading.Event()

    def probe(*_: Any, **__: Any) -> bool:
        probing.set()
        return not resume.wait(WAIT_S)

    with patch.object(pool, "has_jailed_witness", probe):
        strict = spawn(
            "strict", lambda: pool.wait_for_lane(work, 0.05, lambda: False, require_jailed=True)
        )
        assert probing.wait(WAIT_S) and not pool._line
        assert lane.health
        lane.health = replace(lane.health, jailed_verify=True)  # It could use the lane now.
        assert pool.wait_for_lane(work, WAIT_S, lambda: False) is lane
        resume.set()
        with pytest.raises(WorkerError, match="unavailable"):
            strict.result(WAIT_S)
    assert not pool._line


def test_free_lane_kept_for_an_earlier_waiter_is_not_unavailable() -> None:
    pool, work = lane_pool()
    lane = take(pool, work)
    line = Line(pool)
    old = queue_up(line, "old", lambda: pool.wait_for_lane(work, WAIT_S, lambda: False))
    looks, looked = 0, threading.Event()
    held_back = pool._held_back

    def look(place: int) -> bool:
        nonlocal looks
        result = held_back(place)
        if result and threading.current_thread().name == "new":
            looks += 1
            if looks > 8:  # Several windows, and the check after each of them.
                looked.set()
        return result

    with patch.object(pool, "_held_back", look):
        with pool._lock:
            line.asleep = "old"  # It is slow to wake up.
            pool.release(lane, witness=True)
        line.poll = True
        new = spawn("new", lambda: pool.wait_for_lane(work, 0.05, lambda: False))
        assert looked.wait(WAIT_S) and not new.done()
        with pool._lock:
            line.asleep = None
            pool._cond.notify_all()
        assert old.result(WAIT_S) is lane
        pool.release(lane, witness=True)
        assert new.result(WAIT_S) is lane


def test_external_admission_and_pairs_do_not_queue() -> None:
    pool, work = lane_pool()
    pool.external_witness_admission = True
    lanes = [pool.wait_for_lane(work, 1, lambda: False) for _ in range(3)]
    assert len(lanes) == 3 and not pool._line
    pair_pool = NodePool(["b", "c"], client_factory=client)
    pair_pool.refresh()
    pair = pair_pool.acquire_pair(timeout_s=0)
    assert pair and pair[1] and not pair_pool._line
    pair_pool.release(pair[1], witness=True)
    assert pair_pool.acquire_witness(pair[0], timeout_s=0) is pair[1]
    assert next(pair_pool._arrivals) == 0
