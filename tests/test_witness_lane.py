import threading
import time
from dataclasses import replace
from unittest.mock import Mock, patch

import pytest

from swarmlab.cluster.fleet_runner import NodePool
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
