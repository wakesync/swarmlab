import threading
from unittest.mock import Mock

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
