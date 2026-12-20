from pathlib import Path
from threading import Event

import pytest

from swarmlab.cluster.portfolio_daemon import (
    MAX_STATE_BYTES,
    PortfolioSupervisor,
    RouterHeadroomProbe,
    WorkerHealthPoller,
    parse_router_headroom,
)
from swarmlab.cluster.registry import WorkerRecord, WorkerRegistry
from swarmlab.core.portfolio import HillSpec, PoolHeadroom

ROOM = PoolHeadroom(10, 10)


def registry(size: int = 1) -> WorkerRegistry:
    workers = WorkerRegistry()
    workers.register(WorkerRecord("w", "http://worker", "cpu", max_slots=size), now=1)
    return workers


def test_router() -> None:
    data = {
        "pool_limits": {"a": 4, "b": 2, "oss-x": 8, "oss-y": 5},
        "pool_inflight": {"a": 1, "b": 4, "oss-x": 1, "oss-y": 1},
        "oss_backends": {
            "x": {"limit": 8, "inflight": 1, "cooldown_s": 0.1},
            "y": {"limit": 5, "inflight": 1, "cooldown_s": 0},
        },
    }
    assert parse_router_headroom(data, safety_margin=1) == PoolHeadroom(2, 4)
    assert parse_router_headroom({}) == PoolHeadroom(0, 0)
    assert parse_router_headroom(
        {"oss_limits": {"x": 3}, "oss_inflight": {"x": 2}}
    ) == PoolHeadroom(0, 1)


@pytest.mark.parametrize("bad", [True, -1, float("nan"), "1", None])
def test_malformed(bad: object) -> None:
    payload = {"pool_limits": {"a": bad}}
    with pytest.raises(ValueError):
        parse_router_headroom(payload)
    probe = RouterHeadroomProbe(
        "https://router/status", fallback_headroom=ROOM, fetcher=lambda url, timeout: payload
    )
    assert probe() == ROOM and probe.last_error


def test_network_failure() -> None:
    def fail(url: str, timeout: float) -> dict[str, object]:
        raise TimeoutError(url)

    probe = RouterHeadroomProbe("http://router/status", fetcher=fail)
    assert probe() == PoolHeadroom(0, 0) and probe.last_error
    with pytest.raises(ValueError):
        RouterHeadroomProbe("file:///status")


def test_health() -> None:
    workers = registry()
    for name in ("slow", "down"):
        workers.register(WorkerRecord(name, "http://" + name, "cpu"), now=1)
    gate = Event()

    def probe(worker: WorkerRecord) -> dict[str, object]:
        if worker.worker_id == "down":
            raise OSError
        if worker.worker_id == "slow":
            gate.wait(3)
        return {"active_slots": 9, "max_slots": 3, "draining": True, "witness_only": True}

    poller = WorkerHealthPoller(workers, probe, timeout_s=0.2)
    try:
        assert poller.poll(now=80) == 1
    finally:
        gate.set()
        poller.close()
    assert [w.worker_id for w in workers.capabilities(now=80) if w.healthy] == ["w"]
    w = workers.get("w")
    assert w and w.active_slots == w.max_slots == 3 and w.draining and w.witness_only


def test_reservation_rollback_and_rapid_ticks() -> None:
    calls: list[tuple[str, str, str]] = []

    def dispatch(h: str, w: str, url: str) -> None:
        calls.append((h, w, url))
        if len(calls) == 1:
            raise RuntimeError("retry")

    supervisor = PortfolioSupervisor(registry(), dispatch)
    supervisor.register_hill(HillSpec("a", "p", "cpu"))
    first = supervisor.tick(2, headroom=ROOM)
    assert first.dispatch_errors and supervisor.get_hill("a").active_slots == 0
    second = supervisor.tick(3, headroom=ROOM)
    assert second.plan.assignments["a"]["w"] == 1
    assert second.dispatched == (("a", "w", "http://worker"),)
    assert supervisor.tick(4, headroom=ROOM).plan.total_allocated == 0
    assert len(calls) == 2


def noop(hill: str, worker: str, url: str) -> None:
    pass


def test_stall_reallocation() -> None:
    supervisor = PortfolioSupervisor(registry(), noop)
    supervisor.register_hill(HillSpec("a", "p", "cpu", stall_pause_threshold=2))
    for _ in range(2):
        assert supervisor.tick(2, headroom=ROOM).dispatched
        supervisor.record_episode_outcome("a", improved=False, worker_id="w")
    supervisor.register_hill(HillSpec("b", "p", "cpu"))
    result = supervisor.tick(3, headroom=ROOM)
    assert result.plan.paused_hills == ("a",) and result.dispatched[0][0] == "b"
    supervisor.resume_hill("a")
    assert supervisor.get_hill("a").consecutive_stalls == 0
    supervisor.record_episode_outcome("a", improved=False)
    supervisor.record_episode_outcome("a", improved=True)
    hill = supervisor.get_hill("a")
    assert hill.consecutive_stalls == hill.active_slots == 0 and hill.recent_improvements == 1


def test_tiers() -> None:
    busy = {"a": 2}
    probe = RouterHeadroomProbe(
        "http://router/status",
        fetcher=lambda url, timeout: {
            "pool_limits": {"a": 2},
            "pool_inflight": busy,
            "oss_limits": {"x": 1},
        },
    )
    supervisor = PortfolioSupervisor(registry(2), noop, headroom_probe=probe)
    supervisor.register_hill(HillSpec("a", "p", "cpu", inference_tier="frontier"))
    supervisor.register_hill(HillSpec("b", "p", "cpu", inference_tier="oss", max_slots=1))
    assert supervisor.tick(2).dispatched == (("b", "w", "http://worker"),)
    busy["a"] = 1
    assert supervisor.tick(3).dispatched == (("a", "w", "http://worker"),)


def test_state(tmp_path: Path) -> None:
    supervisor = PortfolioSupervisor(registry(), noop)
    supervisor.register_hill(HillSpec("a", "p", "cpu", required_tags=frozenset({"gpu"})))
    supervisor.record_episode_outcome("a", improved=False)
    supervisor.pause_hill("a")
    supervisor.register_hill(HillSpec("b", "p", "cpu"))
    supervisor.tick(2, headroom=ROOM)
    path = supervisor.save_state(tmp_path / "state")
    restored = PortfolioSupervisor(registry(), noop)
    assert restored.load_state(path) == 2
    assert restored.list_hills() == supervisor.list_hills()
    assert not restored.tick(3, headroom=ROOM).dispatched
    restored.record_episode_outcome("b", improved=True)
    assert restored.remove_hill("b")
    link = tmp_path / "link"
    link.symlink_to(path)
    for operation in (restored.save_state, restored.load_state):
        with pytest.raises(ValueError):
            operation(link)
    for content in (b"{", b"{}", b" " * (MAX_STATE_BYTES + 1)):
        path.write_bytes(content)
        with pytest.raises(ValueError):
            restored.load_state(path)
    assert restored.get_hill("a").paused
