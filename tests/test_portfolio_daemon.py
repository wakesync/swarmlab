import http.server
import json
import os
import socket
import threading
import time
from pathlib import Path
from threading import Event
from typing import Any

import pytest

from swarmlab.cluster import portfolio_daemon as daemon_mod
from swarmlab.cluster.portfolio_daemon import (
    MAX_STATE_BYTES,
    DispatchedSlot,
    PortfolioSupervisor,
    RouterHeadroomProbe,
    RouterHeadroomSnapshot,
    WorkerHealthPoller,
    _fetch,
    adjust_headroom_for_active_rollouts,
    parse_router_headroom,
    parse_router_snapshot,
)
from swarmlab.cluster.registry import WorkerRecord, WorkerRegistry
from swarmlab.core.portfolio import HillSpec, PoolHeadroom

ROOM = PoolHeadroom(10, 10)


def registry(
    size: int = 1, *, worker_id: str = "w", daemon_id: str | None = None
) -> WorkerRegistry:
    workers = WorkerRegistry()
    meta = {"daemon_id": daemon_id} if daemon_id else {}
    workers.register(
        WorkerRecord(worker_id, f"http://{worker_id}", "cpu", max_slots=size, metadata=meta),
        now=1,
    )
    return workers


def noop(hill: str, worker: str, url: str) -> None:
    pass


def _real_router_status_payload(
    *,
    anthropic_inflight: int = 2,
    openai_inflight: int = 0,
    qwen_inflight: int = 3,
    glm_cooldown_s: float = 14.25,
) -> dict[str, object]:
    """Verbatim shape emitted by swarm_router_v2.py Ledger.status()."""
    return {
        "requests": 142,
        "reserved_usd": 0.42,
        "settled_usd": 12.85,
        "equiv_cost_usd": 18.4,
        "pool_savings_usd": 5.55,
        "remaining_usd": 86.73,
        "prompt_tokens": 1200000,
        "completion_tokens": 180000,
        "cache_read_tokens": 900000,
        "cache_write_tokens": 50000,
        "cache_hit_ratio": 0.75,
        "cooldowns_s": [0, 0],
        "pool_url": "https://pool.shad0w.xyz",
        "pool_limits": {
            "anthropic": 6,
            "openai": 4,
            "oss-qwen3": 12,
            "oss-glm": 8,
        },
        "pool_inflight": {
            "anthropic": anthropic_inflight,
            "openai": openai_inflight,
            "oss-qwen3": qwen_inflight,
            "oss-glm": 0,
        },
        "cap_usd": 100.0,
        "direct_enabled": False,
        "backends": {
            "anthropic": {"requests": 50, "remaining_usd": 94.8, "cooldowns_s": [0]},
            "pool-anthropic": {"requests": 40, "remaining_usd": 95.9, "cooldowns_s": []},
            "oss-qwen3": {"requests": 52, "remaining_usd": 96.03, "cooldowns_s": []},
        },
        "oss_backends": {
            "qwen3": {
                "requests": 52,
                "reserved_usd": 0.12,
                "settled_usd": 3.85,
                "equiv_cost_usd": 4.4,
                "pool_savings_usd": 0.55,
                "remaining_usd": 96.03,
                "prompt_tokens": 300000,
                "completion_tokens": 40000,
                "cache_read_tokens": 200000,
                "cache_write_tokens": 20000,
                "cache_hit_ratio": 0.6667,
                "cooldowns_s": [],
                "upstream_model": "Qwen/Qwen3-Coder-480B",
                "inflight": qwen_inflight,
                "limit": 12,
                "cooldown_s": 0.0,
            },
            "glm": {
                "requests": 0,
                "reserved_usd": 0.0,
                "settled_usd": 0.0,
                "equiv_cost_usd": 0.0,
                "pool_savings_usd": 0.0,
                "remaining_usd": 100.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cache_read_tokens": 0,
                "cache_write_tokens": 0,
                "cache_hit_ratio": None,
                "cooldowns_s": [],
                "upstream_model": "zai-org/GLM-4.5",
                "inflight": 0,
                "limit": 8,
                "cooldown_s": glm_cooldown_s,
            },
        },
        "tiers": {
            "frontier": ["anthropic", "openai"],
            "oss": ["oss-qwen3", "oss-glm"],
        },
    }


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


def test_real_router_status_fixture_and_tracked_rollout_headroom() -> None:
    """Opus B2: real swarm_router_v2 /status fixture + supervisor-tracked rollout subtraction."""
    payload = _real_router_status_payload(
        anthropic_inflight=2, openai_inflight=0, qwen_inflight=3, glm_cooldown_s=14.25
    )
    snap = parse_router_snapshot(payload, safety_margin=1)
    # Frontier: (6 + 4) - margin(1) = 9 limit; inflight = 2 -> raw free = 7.
    # OSS: qwen3 limit=12, inflight=3 -> free=9; glm in cooldown -> excluded.
    assert snap == RouterHeadroomSnapshot(
        frontier_limit=9, frontier_inflight=2, oss_limit=12, oss_inflight=3
    )
    assert parse_router_headroom(payload, safety_margin=1) == PoolHeadroom(7, 9)

    # Default conservative bound subtracts both router inflight and tracked rollouts
    # so unrelated clients sharing the router can never cause over-admission.
    assert adjust_headroom_for_active_rollouts(
        snap, frontier_active=6, oss_active=8
    ) == PoolHeadroom(1, 1)
    assert adjust_headroom_for_active_rollouts(
        snap, frontier_active=2, oss_active=3
    ) == PoolHeadroom(5, 6)
    # Opt-in exclusive-router mode avoids double-counting when this supervisor is the sole client.
    assert adjust_headroom_for_active_rollouts(
        snap, frontier_active=6, oss_active=8, assume_exclusive_router=True
    ) == PoolHeadroom(3, 4)
    assert adjust_headroom_for_active_rollouts(
        snap, frontier_active=2, oss_active=3, assume_exclusive_router=True
    ) == PoolHeadroom(7, 9)

    # Astra R2 regression: shared router with unrelated client inflight must not over-admit.
    shared_frontier = RouterHeadroomSnapshot(
        frontier_limit=4, frontier_inflight=2, oss_limit=0, oss_inflight=0
    )
    assert adjust_headroom_for_active_rollouts(shared_frontier, frontier_active=2) == PoolHeadroom(
        0, 0
    )
    assert adjust_headroom_for_active_rollouts(shared_frontier, any_active=2) == PoolHeadroom(0, 0)
    shared_both = RouterHeadroomSnapshot(
        frontier_limit=4, frontier_inflight=2, oss_limit=4, oss_inflight=2
    )
    assert adjust_headroom_for_active_rollouts(shared_both, any_active=3) == PoolHeadroom(1, 0)
    assert adjust_headroom_for_active_rollouts(shared_both, any_active=4) == PoolHeadroom(0, 0)

    # When router inflight is 0 (all rollouts in tool exec), conservative bound is exact.
    idle_snap = RouterHeadroomSnapshot(
        frontier_limit=4, frontier_inflight=0, oss_limit=4, oss_inflight=0
    )
    assert adjust_headroom_for_active_rollouts(idle_snap, frontier_active=2) == PoolHeadroom(2, 4)
    # "any" tracked rollouts consume OSS first, then spill to frontier.
    assert adjust_headroom_for_active_rollouts(idle_snap, any_active=3) == PoolHeadroom(4, 1)
    assert adjust_headroom_for_active_rollouts(idle_snap, any_active=6) == PoolHeadroom(2, 0)
    # OSS cooldown (oss_limit=0) with in-flight OSS rollouts must NOT eat frontier headroom.
    oss_down = RouterHeadroomSnapshot(
        frontier_limit=4, frontier_inflight=0, oss_limit=0, oss_inflight=0
    )
    assert adjust_headroom_for_active_rollouts(oss_down, oss_active=4) == PoolHeadroom(4, 0)

    # End-to-end PortfolioSupervisor.tick() never over-admits when router inflight drops to 0.
    state: dict[str, int] = {"anthropic": 0, "openai": 0, "qwen": 0}
    probe = RouterHeadroomProbe(
        "http://127.0.0.1:18999/status",
        safety_margin=7,  # Effective frontier limit = (6 + 4) - 7 = 3
        fetcher=lambda _u, _t: _real_router_status_payload(
            anthropic_inflight=state["anthropic"],
            openai_inflight=state["openai"],
            qwen_inflight=state["qwen"],
            glm_cooldown_s=10.0,
        ),
    )
    supervisor = PortfolioSupervisor(registry(size=20), noop, headroom_probe=probe)
    supervisor.register_hill(HillSpec("f", "p1", "cpu", max_slots=8, inference_tier="frontier"))

    first = supervisor.tick(2)
    assert len(first.dispatched) == 3
    assert supervisor.get_hill("f").active_slots == 3

    # Router still reports 0 inflight (all 3 rollouts are executing tools/witnesses):
    # supervisor must compute 0 remaining frontier headroom and dispatch 0!
    second = supervisor.tick(3)
    assert second.headroom.frontier_slots == 0
    assert second.dispatched == ()
    assert supervisor.get_hill("f").active_slots == 3

    # One rollout completes while 1 inflight request is active on the router (could be
    # an unrelated client): conservative limit(3) - inflight(1) - tracked(2) == 0.
    supervisor.record_episode_outcome("f", improved=True, worker_id="w")
    state["anthropic"] = 1
    third = supervisor.tick(4)
    assert third.headroom.frontier_slots == 0
    assert third.dispatched == ()
    assert supervisor.get_hill("f").active_slots == 2

    # Once the router HTTP call settles (inflight=0), limit(3) - 0 - 2 == 1 slot admits cleanly.
    state["anthropic"] = 0
    fourth = supervisor.tick(5)
    assert fourth.headroom.frontier_slots == 1
    assert len(fourth.dispatched) == 1
    assert supervisor.get_hill("f").active_slots == 3


@pytest.mark.parametrize("bad", [True, -1, float("nan"), "1", None])
def test_malformed(bad: object) -> None:
    payload = {"pool_limits": {"a": bad}}
    with pytest.raises(ValueError):
        parse_router_headroom(payload)
    probe = RouterHeadroomProbe(
        "https://router/status", fallback_headroom=ROOM, fetcher=lambda url, timeout: payload
    )
    assert probe() == ROOM and probe.last_error


def test_network_failure_and_timeout_validation() -> None:
    def fail(url: str, timeout: float) -> dict[str, object]:
        raise TimeoutError(url)

    probe = RouterHeadroomProbe("http://router/status", fetcher=fail)
    assert probe() == PoolHeadroom(0, 0) and probe.last_error
    with pytest.raises(ValueError):
        RouterHeadroomProbe("file:///status")
    for bad_timeout in (0, 0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            RouterHeadroomProbe("http://router/status", timeout_s=bad_timeout)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            WorkerHealthPoller(registry(), timeout_s=bad_timeout)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            _fetch("http://127.0.0.1:1/status", timeout=bad_timeout)  # type: ignore[arg-type]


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


def test_live_worker_daemon_health_headers_keys_and_proxy_immunity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Neon B1 + B2 + Opus NB #2: live worker_daemon /v1/health keys, token header, no env proxy."""
    seen_headers: list[dict[str, str]] = []
    live_health_payload = {
        "ok": True,
        "node": "worker-node-1",
        "daemon_id": "deadbeef0123456789abcdef01234567",
        "vcpus": 16,
        "ram_free_mib": 24000,
        "ramdisk_free_mib": 8000,
        "active_sessions": 2,
        "active_verifies": 1,
        "available_verify_slots": 0,
        "free_verify_slots": 0,
        "host_cpus": [0, 1],
        "exclusive_verify": True,
        "jailed_verify": True,
        "max_sessions": 6,
        "snapshots_cached": 3,
    }

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path != "/v1/health":
                self.send_response(404)
                self.end_headers()
                return
            seen_headers.append({k.lower(): v for k, v in self.headers.items()})
            body = json.dumps(live_health_payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    # Hostile ambient proxy env vars must NEVER intercept loopback/mesh probes.
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.setenv(var, "http://127.0.0.1:1")

    workers = WorkerRegistry()
    workers.register(
        WorkerRecord("live-w", f"http://127.0.0.1:{port}", "cpu", max_slots=1),
        now=10.0,
    )
    # Mark draining beforehand; live /v1/health omits "draining" and must preserve it.
    assert workers.mark_draining("live-w", reason="rolling-upgrade")

    poller = WorkerHealthPoller(workers, worker_token="tok-worker-xyz", timeout_s=2.0)
    try:
        assert poller.poll(now=20.0) == 1
    finally:
        poller.close()
        server.shutdown()
        server.server_close()

    assert len(seen_headers) == 1
    assert seen_headers[0].get("x-swarmlab-worker-token") == "tok-worker-xyz"
    assert "authorization" not in seen_headers[0]

    rec = workers.get("live-w")
    assert rec is not None
    assert rec.active_slots == 2
    assert rec.max_slots == 6
    assert rec.witness_only is True
    assert rec.draining is True
    assert rec.metadata["drain_reason"] == "rolling-upgrade"
    assert rec.metadata["daemon_id"] == "deadbeef0123456789abcdef01234567"
    assert rec.last_heartbeat_s == 20.0


def test_poller_concurrent_deregister_and_drain_race() -> None:
    """Neon B4 + Opus NB #3: concurrent deregister never resurrects; heartbeat/drain not clobbered."""
    workers = WorkerRegistry()
    workers.register(WorkerRecord("w-gone", "http://w-gone", "cpu", max_slots=4), now=10.0)
    workers.register(WorkerRecord("w-live", "http://w-live", "cpu", max_slots=4), now=10.0)
    entered = Event()
    release = Event()
    entered_count = 0
    count_lock = threading.Lock()

    def probe(w: WorkerRecord) -> dict[str, object]:
        nonlocal entered_count
        with count_lock:
            entered_count += 1
            if entered_count == 2:
                entered.set()
        release.wait(2.0)
        return {
            "ok": True,
            "active_sessions": 3,
            "max_sessions": 4,
            "exclusive_verify": True,
            "daemon_id": f"daemon-{w.worker_id}",
        }

    poller = WorkerHealthPoller(workers, probe, timeout_s=2.0, max_workers=4)
    result_holder: list[int] = []
    poll_thread = threading.Thread(target=lambda: result_holder.append(poller.poll(now=25.0)))
    try:
        poll_thread.start()
        assert entered.wait(2.0)
        # While probes are in flight:
        # 1) w-gone is deregistered -> must NEVER be resurrected!
        assert workers.deregister("w-gone") is True
        # 2) w-live gets concurrently marked draining AND heartbeated (last_heartbeat_s changes):
        #    poll must STILL apply its update without clobbering draining!
        assert workers.mark_draining("w-live", reason="operator-drain") is True
        assert workers.heartbeat("w-live", active_slots=1, now=20.0) is True
        release.set()
        poll_thread.join(timeout=3.0)
    finally:
        release.set()
        poller.close()

    assert result_holder == [1]
    assert workers.get("w-gone") is None
    live = workers.get("w-live")
    assert live is not None
    assert live.draining is True
    assert live.metadata["drain_reason"] == "operator-drain"
    assert live.active_slots == 3
    assert live.witness_only is True
    assert live.metadata["daemon_id"] == "daemon-w-live"
    assert live.last_heartbeat_s == 25.0


def test_poller_hung_worker_does_not_starve_healthy_workers() -> None:
    """Neon B5: hung worker occupies at most 1 thread and is skipped across repeated poll() calls."""
    workers = WorkerRegistry()
    workers.register(WorkerRecord("a-hung", "http://a-hung", "cpu"), now=1.0)
    workers.register(WorkerRecord("b-ok", "http://b-ok", "cpu"), now=1.0)
    workers.register(WorkerRecord("c-ok", "http://c-ok", "cpu"), now=1.0)

    release_hung = Event()
    call_counts: dict[str, int] = {"a-hung": 0, "b-ok": 0, "c-ok": 0}
    lock = threading.Lock()

    def probe(w: WorkerRecord) -> dict[str, object]:
        with lock:
            call_counts[w.worker_id] += 1
        if w.worker_id == "a-hung":
            release_hung.wait(5.0)
        return {"ok": True, "active_sessions": 0, "max_sessions": 2}

    poller = WorkerHealthPoller(workers, probe, timeout_s=0.1, max_workers=2)
    try:
        for step in range(1, 5):
            updated = poller.poll(now=10.0 + step)
            assert updated == 2
    finally:
        release_hung.set()
        poller.close()

    # Hung worker was submitted ONCE and skipped while in-flight; healthy workers updated every tick.
    assert call_counts["a-hung"] == 1
    assert call_counts["b-ok"] == 4
    assert call_counts["c-ok"] == 4


def test_poller_hung_worker_does_not_starve_healthy_worker_when_max_workers_one() -> None:
    """Astra R2 regression: even with max_workers=1, a hung probe never starves healthy workers."""
    workers = WorkerRegistry()
    workers.register(WorkerRecord("a-hung", "http://a-hung", "cpu"), now=1.0)
    workers.register(WorkerRecord("b-ok", "http://b-ok", "cpu"), now=1.0)

    hung_started = Event()
    release_hung = Event()
    hung_finished = Event()
    call_counts: dict[str, int] = {"a-hung": 0, "b-ok": 0}
    lock = threading.Lock()

    def probe(w: WorkerRecord) -> dict[str, object]:
        with lock:
            call_counts[w.worker_id] += 1
        if w.worker_id == "a-hung":
            hung_started.set()
            release_hung.wait(5.0)
            hung_finished.set()
        return {"ok": True, "active_sessions": 0, "max_sessions": 2}

    poller = WorkerHealthPoller(workers, probe, timeout_s=0.15, max_workers=1)
    try:
        # Poll 1 pins a-hung and times out; slot is released for future polls while a-hung stays in-flight.
        first_updated = poller.poll(now=10.0)
        assert hung_started.is_set()
        assert first_updated == 0

        # Subsequent polls immediately probe b-ok without being blocked by a-hung!
        for step in range(1, 4):
            updated = poller.poll(now=10.0 + step)
            assert updated == 1
            healthy = workers.get("b-ok")
            assert healthy is not None
            assert healthy.last_heartbeat_s == 10.0 + step

        assert call_counts["a-hung"] == 1
        assert call_counts["b-ok"] == 3

        # Once a-hung unwinds, it cleans up cleanly (no semaphore overflow) and resumes probing.
        release_hung.set()
        assert hung_finished.wait(2.0)
        # Allow finally block to clear in-flight entry, then verify a-hung is probed again.
        deadline = time.monotonic() + 1.0
        recovered = False
        while time.monotonic() < deadline:
            poller.poll(now=20.0)
            rec = workers.get("a-hung")
            if rec is not None and rec.last_heartbeat_s == 20.0:
                recovered = True
                break
            time.sleep(0.01)
        assert recovered
        assert call_counts["a-hung"] >= 2
    finally:
        release_hung.set()
        poller.close()


def test_fetch_enforces_wall_clock_read_deadline() -> None:
    """Neon B5: slow-trickle server cannot defeat _fetch wall-clock deadline."""
    stop = Event()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(2)
    port = srv.getsockname()[1]

    def trickle_server() -> None:
        try:
            conn, _ = srv.accept()
            with conn:
                conn.recv(4096)
                conn.sendall(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    b"Content-Length: 500\r\n\r\n"
                )
                for _ in range(100):
                    if stop.is_set():
                        break
                    try:
                        conn.sendall(b" ")
                    except OSError:
                        break
                    time.sleep(0.03)
        except OSError:
            pass

    t = threading.Thread(target=trickle_server, daemon=True)
    t.start()
    start = time.monotonic()
    try:
        with pytest.raises(TimeoutError):
            _fetch(f"http://127.0.0.1:{port}/status", timeout=0.15)
    finally:
        stop.set()
        srv.close()
        t.join(timeout=1.0)
    elapsed = time.monotonic() - start
    assert elapsed < 0.8


def test_reclaim_slots_on_deregister_ttl_restart_and_release_worker() -> None:
    """Opus B1: dead, deregistered, TTL-expired, or restarted workers never permanently starve hills."""
    # 1) Deregistration reclaims stuck slots and schedules on replacement worker.
    workers = WorkerRegistry()
    workers.register(
        WorkerRecord("w1", "http://w1", "cpu", max_slots=2, metadata={"daemon_id": "d1"}),
        now=10.0,
    )
    dispatched: list[tuple[str, str, str]] = []
    supervisor = PortfolioSupervisor(workers, lambda h, w, u: dispatched.append((h, w, u)))
    supervisor.register_hill(HillSpec("a", "p", "cpu", max_slots=2))

    first = supervisor.tick(11.0, headroom=ROOM)
    assert len(first.dispatched) == 2
    assert supervisor.get_hill("a").active_slots == 2

    assert workers.deregister("w1") is True
    workers.register(WorkerRecord("w2", "http://w2", "cpu", max_slots=2), now=12.0)
    second = supervisor.tick(13.0, headroom=ROOM)
    assert second.dispatched == (("a", "w2", "http://w2"), ("a", "w2", "http://w2"))
    assert supervisor.get_hill("a").active_slots == 2

    # 2) TTL expiry reclaims slots on w2 when w2 goes stale and w3 is healthy.
    workers.register(WorkerRecord("w3", "http://w3", "cpu", max_slots=2), now=200.0)
    third = supervisor.tick(200.0, headroom=ROOM)
    assert third.dispatched == (("a", "w3", "http://w3"), ("a", "w3", "http://w3"))
    assert supervisor.get_hill("a").active_slots == 2

    # 3) Worker restart (daemon_id change via heartbeat) reclaims slots immediately.
    assert workers.heartbeat("w3", active_slots=0, daemon_id="d-new", now=201.0) is True
    # First daemon_id discovery adopts "d-new" without false reclaim; next change reclaims!
    assert supervisor.tick(202.0, headroom=ROOM).dispatched == ()
    assert supervisor.get_hill("a").active_slots == 2

    assert workers.heartbeat("w3", active_slots=0, daemon_id="d-restarted", now=203.0) is True
    restarted = supervisor.tick(204.0, headroom=ROOM)
    assert restarted.dispatched == (("a", "w3", "http://w3"), ("a", "w3", "http://w3"))
    assert supervisor.get_hill("a").active_slots == 2

    # 4) Deregister + immediate re-register with same worker_id (no daemon_id) bumps epoch -> reclaims!
    assert workers.deregister("w3") is True
    workers.register(WorkerRecord("w3", "http://w3", "cpu", max_slots=2), now=205.0)
    rereg = supervisor.tick(206.0, headroom=ROOM)
    assert rereg.dispatched == (("a", "w3", "http://w3"), ("a", "w3", "http://w3"))
    assert supervisor.get_hill("a").active_slots == 2

    # 5) Explicit release_worker(worker_id) releases across all hills and returns count.
    assert supervisor.release_worker("w3") == 2
    assert supervisor.get_hill("a").active_slots == 0
    assert supervisor.release_worker("w3") == 0


def test_stale_epoch_completion_does_not_release_replacement_slot() -> None:
    """Astra R2 regression: late completion from reclaimed epoch never decrements new epoch slot."""
    workers = WorkerRegistry()
    workers.register(
        WorkerRecord("w1", "http://w1", "cpu", max_slots=1, metadata={"daemon_id": "d1"}),
        now=10.0,
    )
    assert workers.epoch("w1") == 1

    supervisor = PortfolioSupervisor(workers, noop)
    supervisor.register_hill(HillSpec("a", "p", "cpu", max_slots=1))

    # 1) Dispatch on w1 (epoch 1).
    first = supervisor.tick(11.0, headroom=ROOM)
    assert first.dispatched == (("a", "w1", "http://w1"),)
    assert first.dispatched_slots == (
        DispatchedSlot("a", "w1", "http://w1", worker_epoch=1, dispatch_id="d-1-1"),
    )
    assert supervisor.get_hill("a").active_slots == 1

    # 2) w1 restarts -> epoch bumps to 2.
    assert workers.heartbeat("w1", active_slots=0, daemon_id="d2", now=12.0) is True
    assert workers.epoch("w1") == 2

    # 3) tick() reclaims epoch 1 and dispatches replacement slot on w1 (epoch 2).
    second = supervisor.tick(13.0, headroom=ROOM)
    assert second.dispatched == (("a", "w1", "http://w1"),)
    assert second.dispatched_slots == (
        DispatchedSlot("a", "w1", "http://w1", worker_epoch=2, dispatch_id="d-2-2"),
    )
    assert supervisor.get_hill("a").active_slots == 1

    # 4) Delayed completion from epoch 1 arrives -> epoch-2 slot AND hill stats stay intact!
    assert (
        supervisor.record_episode_outcome("a", improved=False, worker_id="w1", worker_epoch=1)
        is False
    )
    assert supervisor.get_hill("a").active_slots == 1
    assert supervisor.get_hill("a").consecutive_stalls == 0
    # Next tick must NOT over-dispatch because epoch-2 slot is still active.
    assert supervisor.tick(14.0, headroom=ROOM).dispatched == ()

    # 5) Invalid worker_epoch values fail closed.
    for bad_epoch in (0, -1, True):
        with pytest.raises(ValueError):
            supervisor.record_episode_outcome(
                "a",
                improved=True,
                worker_id="w1",
                worker_epoch=bad_epoch,  # type: ignore[arg-type]
            )
    assert supervisor.get_hill("a").active_slots == 1

    # 6) Completion from epoch 2 releases the slot cleanly and is idempotent on replay.
    assert (
        supervisor.record_episode_outcome(
            "a",
            improved=True,
            worker_id="w1",
            worker_epoch=2,
            dispatch_id="d-2-2",
        )
        is True
    )
    assert supervisor.get_hill("a").active_slots == 0
    assert supervisor.get_hill("a").recent_improvements == 1
    assert (
        supervisor.record_episode_outcome(
            "a",
            improved=False,
            worker_id="w1",
            worker_epoch=2,
            dispatch_id="d-2-2",
        )
        is False
    )
    assert supervisor.get_hill("a").consecutive_stalls == 0
    assert supervisor.get_hill("a").recent_improvements == 1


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
    assert supervisor.get_hill("a").consecutive_infra_errors == 1
    assert supervisor.get_hill("a").consecutive_stalls == 0
    second = supervisor.tick(3, headroom=ROOM)
    assert second.plan.assignments["a"]["w"] == 1
    assert second.dispatched == (("a", "w", "http://w"),)
    assert supervisor.tick(4, headroom=ROOM).plan.total_allocated == 0
    assert len(calls) == 2


def test_base_exception_mid_batch_rolls_back_remaining_slots() -> None:
    """Polish (Neon NB #2): BaseException mid-batch rolls back failed and undispatched slots."""

    class _Abort(BaseException):
        pass

    dispatched: list[tuple[str, str, str]] = []

    def dispatch(h: str, w: str, url: str) -> None:
        if len(dispatched) == 1:
            raise _Abort("interrupted")
        dispatched.append((h, w, url))

    supervisor = PortfolioSupervisor(registry(size=4), dispatch)
    supervisor.register_hill(HillSpec("a", "p", "cpu", max_slots=3))
    with pytest.raises(_Abort):
        supervisor.tick(2, headroom=ROOM)

    # First slot was dispatched and stays reserved; slots 2 and 3 were rolled back cleanly.
    assert len(dispatched) == 1
    assert supervisor.get_hill("a").active_slots == 1
    assert supervisor.release_worker("w") == 1
    assert supervisor.get_hill("a").active_slots == 0


@pytest.mark.parametrize("bad", [-1, True, False, 1.5, "5"])
def test_invalid_infra_threshold(bad: Any) -> None:
    with pytest.raises(ValueError):
        HillSpec("a", "p", "cpu", infra_error_pause_threshold=bad)


@pytest.mark.parametrize("bad", ["boom", (123, "a", "b", "c", "d", "e")])
def test_invalid_stderr_history(bad: Any) -> None:
    with pytest.raises(ValueError):
        HillSpec("a", "p", "cpu", recent_stderr_tails=bad)


def test_trip_survives_late_completion_and_validates_before_release() -> None:
    sup = PortfolioSupervisor(registry(3), noop)
    sup.register_hill(HillSpec("a", "p", "cpu", max_slots=3, infra_error_pause_threshold=2))
    first, second, late = sup.tick(2, headroom=ROOM).dispatched_slots
    before = sup.get_hill("a")
    with pytest.raises(ValueError, match="stderr_tail must be a str"):
        sup.record_episode_outcome(
            "a",
            improved=False,
            errored=True,
            dispatch_id=first.dispatch_id,
            stderr_tail=b"boom",  # type: ignore[arg-type]
        )
    assert sup.get_hill("a") == before
    assert sup.record_episode_outcome(
        "a", improved=False, errored=True, dispatch_id=first.dispatch_id, stderr_tail="\x00\x1b"
    )
    assert sup.get_hill("a").recent_stderr_tails == ("infra error",)
    assert not sup.get_hill("a").circuit_open
    assert sup.record_episode_outcome(
        "a", improved=False, errored=True, dispatch_id=second.dispatch_id
    )
    assert sup.get_hill("a").circuit_open
    assert sup.record_episode_outcome("a", improved=True, dispatch_id=late.dispatch_id)
    assert sup.get_hill("a").pause_reason == "infra_circuit_open"
    assert sup.get_hill("a").active_slots == 0


def test_pause_precedence() -> None:
    sup = PortfolioSupervisor(registry(), noop)
    sup.register_hill(
        HillSpec("a", "p", "cpu", stall_pause_threshold=1, infra_error_pause_threshold=1)
    )
    assert sup.get_hill("a").pause_reason is None
    sup.record_episode_outcome("a", improved=False)
    assert sup.get_hill("a").pause_reason == "stall_limit"
    sup.record_episode_outcome("a", improved=False, errored=True)
    assert sup.get_hill("a").pause_reason == "infra_circuit_open"
    sup.pause_hill("a")
    assert sup.get_hill("a").pause_reason == "manual"


@pytest.mark.parametrize("action", ["trip", "remove", "restart"])
def test_mid_batch_invalidation(action: str) -> None:
    workers = registry(3, daemon_id="old")
    calls: list[int] = []

    def dispatch(h: str, w: str, url: str) -> None:
        calls.append(sup.get_hill(h).active_slots)
        if action == "remove":
            sup.clear_reservations()
            sup.remove_hill(h)
        elif action == "restart":
            workers.heartbeat(w, active_slots=0, daemon_id="new", now=3)
        raise RuntimeError("launch failed")

    sup = PortfolioSupervisor(workers, dispatch)
    threshold = 1 if action == "trip" else 5
    sup.register_hill(HillSpec("a", "p", "cpu", max_slots=3, infra_error_pause_threshold=threshold))
    result = sup.tick(2, headroom=ROOM)
    assert calls == [3]
    assert len(result.dispatch_errors) == 1
    if action != "remove":
        hill = sup.get_hill("a")
        assert hill.active_slots == 0 and hill.infra_error_count == 1
        assert hill.circuit_open == (action == "trip")
    assert sup.clear_reservations() == 0


def test_infra_recovery_and_legacy_state(tmp_path: Path) -> None:
    sup = PortfolioSupervisor(registry(), noop)
    sup.register_hill(HillSpec("a", "p", "cpu", stall_pause_threshold=2))
    sup.record_episode_outcome("a", improved=False)
    for i in range(6):
        sup.record_episode_outcome("a", improved=False, errored=True, stderr_tail=str(i))
    hill = sup.get_hill("a")
    assert hill.circuit_open and hill.consecutive_stalls == 1
    assert hill.recent_stderr_tails == ("1", "2", "3", "4", "5")
    path = sup.save_state(tmp_path / "portfolio-state.json")
    restored = PortfolioSupervisor(registry(), noop)
    restored.load_state(path)
    assert restored.get_hill("a") == hill
    restored.resume_hill("a")
    resumed = restored.get_hill("a")
    assert not resumed.is_paused and not resumed.circuit_open
    assert resumed.consecutive_stalls == resumed.consecutive_infra_errors == 0
    assert resumed.infra_error_count == 6
    state = json.loads(path.read_text())
    row = state["hills"][0]
    for key in list(row):
        if "infra" in key or key == "recent_stderr_tails":
            del row[key]
    path.write_text(json.dumps(state))
    restored.load_state(path, replace=True)
    assert restored.get_hill("a").infra_error_count == 0
    restored.record_episode_outcome("a", improved=False, errored=True)
    restored.record_episode_outcome("a", improved=False)
    assert restored.get_hill("a").consecutive_infra_errors == 0
    assert restored.get_hill("a").pause_reason == "stall_limit"
    assert not HillSpec(
        "b", "p", "cpu", infra_error_pause_threshold=0, consecutive_infra_errors=9
    ).is_paused


def test_errors_are_stalls_only_without_an_error_pause(tmp_path: Path) -> None:
    def error(sup: PortfolioSupervisor, **kwargs: Any) -> None:
        tail = "error: too many consecutive errors"
        sup.record_episode_outcome("a", improved=False, errored=True, stderr_tail=tail, **kwargs)

    sup = PortfolioSupervisor(registry(), noop)
    sup.register_hill(
        HillSpec("a", "p", "cpu", stall_pause_threshold=3, infra_error_pause_threshold=0)
    )
    for _ in range(9):
        error(sup, backpressure=True)
    assert sup.get_hill("a").consecutive_stalls == 0
    for _ in range(2):
        error(sup)
    sup.record_episode_outcome("a", improved=True)
    assert sup.get_hill("a").consecutive_stalls == 0
    for _ in range(3):
        assert not sup.get_hill("a").is_paused
        error(sup)
    hill = sup.get_hill("a")
    assert hill.pause_reason == "stall_limit" and not hill.circuit_open
    assert (hill.consecutive_infra_errors, hill.infra_error_count) == (3, 5)
    assert hill.recent_stderr_tails == ("error: too many consecutive errors",) * 5
    restored = PortfolioSupervisor(registry(), noop)
    restored.load_state(sup.save_state(tmp_path / "portfolio-state.json"))
    assert restored.get_hill("a") == hill
    assert not restored.tick(2, headroom=ROOM).dispatched
    restored.resume_hill("a")
    assert restored.tick(3, headroom=ROOM).dispatched

    sup.register_hill(
        HillSpec("b", "p", "cpu", stall_pause_threshold=1, infra_error_pause_threshold=2)
    )
    sup.record_episode_outcome("b", improved=False, errored=True)
    hill = sup.get_hill("b")
    assert hill.consecutive_stalls == 0 and not hill.is_paused


def test_failed_launches_pause_without_an_error_pause() -> None:
    calls: list[str] = []

    def refuse(hill: str, worker: str, url: str) -> None:
        calls.append(hill)
        raise RuntimeError("launch failed")

    sup = PortfolioSupervisor(registry(), refuse)
    sup.register_hill(
        HillSpec("a", "p", "cpu", stall_pause_threshold=3, infra_error_pause_threshold=0)
    )
    for now in range(2, 12):
        sup.tick(now, headroom=ROOM)
    assert len(calls) == 3 and sup.get_hill("a").pause_reason == "stall_limit"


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
    assert supervisor.tick(2).dispatched == (("b", "w", "http://w"),)
    busy["a"] = 1
    assert supervisor.tick(3).dispatched == (("a", "w", "http://w"),)


def test_state_and_hardened_io(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Neon B3 + NB #1: atomic state, symlink/dir/FIFO rejection, FD safety, replace guard."""
    supervisor = PortfolioSupervisor(registry(daemon_id="d1"), noop)
    supervisor.register_hill(HillSpec("a", "p", "cpu", required_tags=frozenset({"gpu"})))
    supervisor.record_episode_outcome("a", improved=False)
    supervisor.pause_hill("a")
    supervisor.register_hill(HillSpec("b", "p", "cpu"))
    supervisor.tick(2, headroom=ROOM)
    path = supervisor.save_state(tmp_path / "state.json")

    restored = PortfolioSupervisor(registry(daemon_id="d1"), noop)
    assert restored.load_state(path) == 2
    assert restored.list_hills() == supervisor.list_hills()
    assert not restored.tick(3, headroom=ROOM).dispatched
    restored.record_episode_outcome("b", improved=True)
    assert restored.remove_hill("b")

    # Populated idle portfolio refuses load_state unless replace=True.
    with pytest.raises(ValueError, match="replace=True"):
        restored.load_state(path)
    assert restored.get_hill("a").paused

    # Directory rejected by both save_state and load_state.
    subdir = tmp_path / "adir"
    subdir.mkdir()
    with pytest.raises(ValueError):
        restored.save_state(subdir)
    with pytest.raises(ValueError):
        restored.load_state(subdir)

    # Symlink rejected by both save_state and load_state.
    link = tmp_path / "link"
    link.symlink_to(path)
    for operation in (restored.save_state, restored.load_state):
        with pytest.raises(ValueError):
            operation(link)

    # FIFO rejected immediately without blocking (O_NONBLOCK + S_ISREG).
    fifo_path = tmp_path / "state.fifo"
    os.mkfifo(fifo_path)
    t0 = time.monotonic()
    with pytest.raises(ValueError, match="regular file"):
        restored.load_state(fifo_path)
    assert time.monotonic() - t0 < 1.0

    # Corrupt/oversized state files raise ValueError and preserve prior state.
    for content in (b"{", b"{}", b" " * (MAX_STATE_BYTES + 1)):
        bad_path = tmp_path / "bad.json"
        bad_path.write_bytes(content)
        with pytest.raises(ValueError):
            restored.load_state(bad_path)
    assert restored.get_hill("a").paused

    # Explicit replace=True works on idle populated portfolio, and refuses once active slots exist.
    assert restored.load_state(path, replace=True) == 2
    with pytest.raises(ValueError, match="active portfolio"):
        restored.load_state(path, replace=True)

    # FD ownership safety: read failure after os.fdopen must not double-close fd.
    fresh = PortfolioSupervisor(registry(), noop)
    real_fdopen = os.fdopen
    real_close = os.close
    opened_fds: list[int] = []
    closed_via_os_close: list[int] = []

    class _FailingReader:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def __enter__(self) -> "_FailingReader":
            return self

        def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
            self._inner.close()

        def read(self, _size: int = -1) -> bytes:
            raise OSError("simulated read error")

    def fake_fdopen(fd: int, mode: str = "r") -> Any:
        opened_fds.append(fd)
        return _FailingReader(real_fdopen(fd, mode))

    def spy_close(fd: int) -> None:
        closed_via_os_close.append(fd)
        real_close(fd)

    monkeypatch.setattr(daemon_mod.os, "fdopen", fake_fdopen)
    monkeypatch.setattr(daemon_mod.os, "close", spy_close)
    with pytest.raises(OSError, match="simulated read error"):
        fresh.load_state(path)
    assert len(opened_fds) == 1
    assert opened_fds[0] not in closed_via_os_close


def test_save_load_state_preserves_worker_epoch_for_tagged_completion(tmp_path: Path) -> None:
    """Astra R3 regression: worker_epoch survives save_state/load_state round-trip."""
    workers = WorkerRegistry()
    workers.register(
        WorkerRecord("w1", "http://w1", "cpu", max_slots=1, metadata={"daemon_id": "d1"}),
        now=10.0,
    )
    epoch = workers.epoch("w1")
    assert epoch == 1

    sup = PortfolioSupervisor(workers, noop)
    sup.register_hill(HillSpec("a", "p", "cpu", max_slots=1))
    res = sup.tick(11.0, headroom=ROOM)
    assert res.dispatched_slots == (
        DispatchedSlot("a", "w1", "http://w1", worker_epoch=1, dispatch_id="d-1-1"),
    )

    state_path = tmp_path / "sup_state.json"
    sup.save_state(state_path)

    restored = PortfolioSupervisor(workers, noop)
    assert restored.load_state(state_path) == 1
    assert restored.get_hill("a").active_slots == 1

    # Mismatched epoch must NOT release the restored reservation or mutate hill stats.
    assert (
        restored.record_episode_outcome("a", improved=False, worker_id="w1", worker_epoch=99)
        is False
    )
    assert restored.get_hill("a").active_slots == 1
    assert restored.get_hill("a").consecutive_stalls == 0

    # Matching persisted epoch cleanly releases the restored reservation.
    assert (
        restored.record_episode_outcome(
            "a", improved=True, worker_id="w1", worker_epoch=1, dispatch_id="d-1-1"
        )
        is True
    )
    assert restored.get_hill("a").active_slots == 0
    next_tick = restored.tick(12.0, headroom=ROOM)
    assert len(next_tick.dispatched_slots) == 1
    assert next_tick.dispatched_slots[0].hill_id == "a"
    assert next_tick.dispatched_slots[0].worker_id == "w1"
    assert next_tick.dispatched_slots[0].worker_epoch == 1
    assert next_tick.dispatched_slots[0].dispatch_id == "d-2-2"


def test_release_slot_clear_reservations_and_reconcile_hills() -> None:
    workers = registry(size=3, worker_id="w1", daemon_id="d1")
    sup = PortfolioSupervisor(workers, noop)
    sup.register_hill(HillSpec("h1", "p1", "cpu", max_slots=2, priority=2))
    sup.register_hill(HillSpec("h2", "p2", "cpu", max_slots=1, priority=1))

    res = sup.tick(10.0, headroom=ROOM)
    assert len(res.dispatched_slots) == 3
    ids = [s.dispatch_id for s in res.dispatched_slots]
    assert len(set(ids)) == 3 and all(d is not None for d in ids)

    # release_slot drops a reservation without mutating stall/improvement counters.
    s0 = res.dispatched_slots[0]
    assert (
        sup.release_slot(
            s0.hill_id,
            worker_id=s0.worker_id,
            worker_epoch=s0.worker_epoch,
            dispatch_id=s0.dispatch_id,
        )
        is True
    )
    # Replaying release_slot on the same dispatch_id is a no-op returning False.
    assert (
        sup.release_slot(
            s0.hill_id,
            worker_id=s0.worker_id,
            worker_epoch=s0.worker_epoch,
            dispatch_id=s0.dispatch_id,
        )
        is False
    )
    assert sup.get_hill(s0.hill_id).consecutive_stalls == 0
    assert sup.get_hill(s0.hill_id).recent_improvements == 0

    # Record one stall on h1 before clearing remaining reservations.
    h1_slot = next(s for s in res.dispatched_slots[1:] if s.hill_id == "h1")
    assert (
        sup.record_episode_outcome(
            "h1",
            improved=False,
            worker_id=h1_slot.worker_id,
            worker_epoch=h1_slot.worker_epoch,
            dispatch_id=h1_slot.dispatch_id,
        )
        is True
    )
    assert sup.get_hill("h1").consecutive_stalls == 1

    # reconcile_hills refuses while reservations remain active.
    with pytest.raises(ValueError, match="reservations are active"):
        sup.reconcile_hills([HillSpec("h1", "p1", "cpu", max_slots=4, priority=9)])

    # clear_reservations resets active_slots=0 while preserving stalls/improvements.
    assert sup.clear_reservations() == 1
    assert sup.get_hill("h1").active_slots == 0
    assert sup.get_hill("h2").active_slots == 0
    assert sup.get_hill("h1").consecutive_stalls == 1

    # reconcile_hills updates h1 policy, preserves stalls, drops h2, adds h3.
    sup.reconcile_hills(
        [
            HillSpec("h1", "p1", "cpu", max_slots=6, priority=9, inference_tier="frontier"),
            HillSpec("h3", "p3", "cpu", max_slots=2, priority=3),
        ]
    )
    assert [h.hill_id for h in sup.list_hills()] == ["h1", "h3"]
    h1 = sup.get_hill("h1")
    assert h1.max_slots == 6 and h1.priority == 9 and h1.inference_tier == "frontier"
    assert h1.consecutive_stalls == 1 and h1.active_slots == 0
    assert sup.get_hill("h3").max_slots == 2


def competing(size: int = 1) -> PortfolioSupervisor:
    sup = PortfolioSupervisor(registry(size), noop)
    for k, score in [("a", 51), ("b", 49)]:
        sup.register_hill(HillSpec(k, k, "cpu", priority=score))
    return sup


def take_one(sup: PortfolioSupervisor) -> str:
    (slot,) = sup.tick(2, headroom=ROOM).dispatched_slots
    assert sup.release_slot(slot.hill_id, dispatch_id=slot.dispatch_id)
    return slot.hill_id


def test_identical_ticks_and_restart(tmp_path: Path) -> None:
    sup = competing()
    uninterrupted = "".join(take_one(sup) for _ in range(400))
    # With a's balance c, a wins iff c >= -.01, leaving c in [-.5,.5).
    assert uninterrupted.count("a") == 204
    assert max(map(len, uninterrupted.split("a"))) == 1
    assert max(map(len, uninterrupted.split("b"))) == 2
    sup = competing()
    prefix = "".join(take_one(sup) for _ in range(201))
    restored = PortfolioSupervisor(registry(), noop)
    assert restored.load_state(sup.save_state(tmp_path / "state")) == 2
    assert prefix + "".join(take_one(restored) for _ in range(199)) == uninterrupted


def test_fifo_one_free_of_eight() -> None:
    sup = competing(8)
    queue = list(sup.tick(2, headroom=ROOM).dispatched_slots)
    assert [x.hill_id for x in queue].count("a") == 4
    # Alternate the initial held slots as in the FIFO reproduction.
    queue = [queue[i] for i in (0, 4, 1, 5, 2, 6, 3, 7)]
    wins = 0
    for _ in range(400):
        old = queue.pop(0)
        assert sup.release_slot(old.hill_id, dispatch_id=old.dispatch_id)
        (slot,) = sup.tick(2, headroom=ROOM).dispatched_slots
        queue.append(slot)
        wins += slot.hill_id == "a"
    # Before a grant A in [0,7] are held by a; a wins iff c >= A+.5-4.08.
    # Post-grant c stays in [-4.07,3.93], including the initial .08 balance.
    assert abs(wins - 204) <= 4


def test_positive_scores_share_identical_ticks() -> None:
    sup = PortfolioSupervisor(registry(), noop)
    for k, score in [("a", 8), ("b", 1), ("c", 1)]:
        sup.register_hill(HillSpec(k, k, "cpu", priority=score))
    trace = "".join(take_one(sup) for _ in range(100))
    assert [trace.count(k) for k in "abc"] == [80, 10, 10]
    assert max(len(run) for k in "abc" for run in trace.split(k)) == 9


@pytest.mark.parametrize("mode", ["fail", "release", "skip"])
def test_no_credit_for_undelivered_dispatch(mode: str, tmp_path: Path) -> None:
    sup = competing(2 if mode == "skip" else 1)

    def interrupt(h: str, w: str, url: str) -> None:
        if mode == "fail":
            raise RuntimeError("not queued")
        if mode == "release":
            assert sup.release_slot(h, worker_id=w)
        if mode == "skip":
            sup.pause_hill("b")

    sup.dispatcher = interrupt
    result = sup.tick(2, headroom=ROOM)
    credit = json.loads(sup.save_state(tmp_path / "state").read_text())["fair_credit"]
    if mode == "skip":
        assert len(result.dispatched) == 1
        assert credit == {}
    else:
        assert bool(result.dispatch_errors) == (mode == "fail")
        assert credit == {}
        sup.dispatcher = noop
        assert take_one(sup) == "a"


def test_credit_state_is_optional_bounded_and_pruned(tmp_path: Path) -> None:
    sup = competing()
    path = sup.save_state(tmp_path / "state")
    with pytest.raises(ValueError, match="reserved"):
        sup.save_state(path, extra={"fair_credit": {}})
    state = json.loads(path.read_text())
    del state["fair_credit"]
    for value in [None, list[int](), True, "wrong", 1.5, 1638400000000001, -1638400000000001]:
        path.write_text(json.dumps(state))
        assert sup.load_state(path, replace=True) == 2
        assert json.loads(sup.save_state(path).read_text())["fair_credit"] == {}
        state["fair_credit"] = {"a": value, "b": 123, "unknown": 456}
        path.write_text(json.dumps(state))
        assert sup.load_state(path, replace=True) == 2
        assert json.loads(sup.save_state(path).read_text())["fair_credit"] == {"b": 123}
        state["fair_credit"] = value
    assert sup.remove_hill("b")
    sup.register_hill(HillSpec("b", "b", "cpu"))
    assert json.loads(sup.save_state(path).read_text())["fair_credit"] == {}
    take_one(sup)
    sup.reconcile_hills([sup.get_hill("a")])
    assert json.loads(sup.save_state(path).read_text())["fair_credit"].keys() == {"a"}


def test_credit_shrinks_when_long_held_slots_end() -> None:
    sup = PortfolioSupervisor(registry(9), noop)
    sup.register_hill(HillSpec("a", "a", "cpu", max_slots=9))
    assert len(sup.tick(2, headroom=PoolHeadroom(8, 0)).dispatched) == 8
    sup.register_hill(HillSpec("b", "b", "cpu", max_slots=9))
    for _ in range(16):
        take_one(sup)
    assert sup.clear_reservations() == 8
    trace = ""
    for _ in range(4):
        (slot,) = sup.tick(2, headroom=PoolHeadroom(1, 0)).dispatched_slots
        trace += slot.hill_id
        assert sup.release_slot(slot.hill_id, dispatch_id=slot.dispatch_id)
    assert trace == "aaab"


def test_failed_peer_does_not_bank_credit(tmp_path: Path) -> None:
    def dispatch(h: str, w: str, url: str) -> None:
        if h == "a":
            raise RuntimeError("not queued")

    sup = PortfolioSupervisor(registry(2), dispatch)
    for k in "ab":
        sup.register_hill(HillSpec(k, k, "cpu", infra_error_pause_threshold=100))
    for _ in range(20):
        assert sup.tick(2, headroom=ROOM).dispatched == (("b", "w", "http://w"),)
        assert sup.release_slot("b")
    assert json.loads(sup.save_state(tmp_path / "state").read_text())["fair_credit"] == {}


def test_split_room_charges_only_final_competitors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sup = PortfolioSupervisor(registry(2), noop)
    sup.register_hill(HillSpec("a", "a", "cpu", inference_tier="frontier"))
    sup.register_hill(HillSpec("b", "b", "cpu", inference_tier="oss"))
    monkeypatch.setattr(daemon_mod, "MAX_TRACKED_SLOTS", 1)
    result = sup.tick(2, headroom=ROOM)
    assert result.headroom == PoolHeadroom(1, 0)
    # Both tiers competed for the one reservation. The discarded two-grant
    # plan would instead have left both balances at zero.
    assert result.plan.credit_grants == ("a",)
    assert json.loads(sup.save_state(tmp_path / "state").read_text())["fair_credit"] == {
        "a": -50_000_000_000,
        "b": 50_000_000_000,
    }


def dispatch_trace(sup: PortfolioSupervisor, count: int, room: PoolHeadroom) -> list[str]:
    trace: list[str] = []
    for _ in range(count):
        tick = sup.tick(2, headroom=room)
        trace.append("".join(slot.hill_id for slot in tick.dispatched_slots))
        for slot in tick.dispatched_slots:
            assert sup.release_slot(slot.hill_id, dispatch_id=slot.dispatch_id)
    return trace


@pytest.mark.parametrize("cap", ["max", "tier", "disjoint"])
def test_scarce_slot_goes_only_to_eligible_peers(cap: str) -> None:
    workers = registry(1 if cap == "disjoint" else 2)
    workers.register(WorkerRecord("g", "http://g", "gpu", max_slots=8), now=1)
    sup = PortfolioSupervisor(workers, noop)
    for k, p in [("x", 5), ("z", 1)]:
        sup.register_hill(HillSpec(k, k, "cpu", priority=p))
    sup.register_hill(
        HillSpec(
            "y",
            "y",
            "gpu" if cap == "disjoint" else "cpu",
            priority=100,
            recent_improvements=16,
            max_slots=1 if cap == "max" else 8,
            inference_tier="any" if cap == "max" else "oss",
        )
    )
    trace = dispatch_trace(sup, 3000, PoolHeadroom(5, 1))
    assert [trace.count(k) for k in ("xy", "yz")] == [2500, 500]
    assert max(map(len, "".join(t.replace("y", "") for t in trace).split("z"))) == (
        5 if cap == "disjoint" else 6
    )
    if cap == "disjoint":
        other = PortfolioSupervisor(registry(), noop)
        for k in "xz":
            other.register_hill(sup.get_hill(k))
        assert [t.replace("y", "") for t in trace] == dispatch_trace(
            other, 3000, PoolHeadroom(5, 1)
        )


def test_bridge_only_shares_slots_it_can_reach() -> None:
    workers = WorkerRegistry()
    for w, t in [("w1", "13"), ("w2", "23")]:
        workers.register(
            WorkerRecord(w, "http://" + w, "cpu", tags=frozenset(t), max_slots=1), now=1
        )
    sup = PortfolioSupervisor(workers, noop)
    for k, p, tag in [("a", 5, "1"), ("b", 1, "1"), ("c", 1, "3"), ("d", 100, "2")]:
        sup.register_hill(HillSpec(k, k, "cpu", frozenset(tag), priority=p))
    trace = dispatch_trace(sup, 4000, ROOM)
    assert [trace.count(k) for k in ("ad", "bd", "cd")] == [2858, 571, 571]
    assert max(map(len, "".join(t[0] for t in trace).split("b"))) == 7


def test_credit_never_blocks_admission_dispatch_or_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sup = PortfolioSupervisor(registry(), noop)
    for index in range(24):
        sup.register_hill(HillSpec(f"{index:02}" + "k" * 80, "p", "cpu"))
    take_one(sup)
    path = sup.save_state(tmp_path / "state")
    state = json.loads(path.read_text())
    balances = state.pop("fair_credit")
    assert len(balances) == 24
    base = len(json.dumps(state))
    extra = {"note": "x" * 20}
    assert sup.admit_extra(extra, previous={}, max_bytes=base + len(json.dumps(extra)))
    with monkeypatch.context() as m:
        m.setattr(daemon_mod, "MAX_STATE_BYTES", base + daemon_mod.STATE_SPARE_BYTES + 1000)
        take_one(sup)
        m.setattr(daemon_mod, "MAX_STATE_BYTES", base + 1000)
        sup.save_state(path, extra=extra)
        saved = json.loads(path.read_text())
        assert "fair_credit" not in saved and saved["note"] == extra["note"]
        assert PortfolioSupervisor(registry(), noop).load_state(path) == 24
    assert len(json.loads(sup.save_state(path).read_text())["fair_credit"]) == 24


def test_last_reservation_rotates_across_disjoint_tiers(monkeypatch: pytest.MonkeyPatch) -> None:
    workers = registry()
    workers.register(WorkerRecord("g", "http://g", "gpu", max_slots=1), now=1)
    sup = PortfolioSupervisor(workers, noop)
    sup.register_hill(HillSpec("a", "a", "cpu", priority=51, inference_tier="frontier"))
    sup.register_hill(HillSpec("b", "b", "gpu", priority=49, inference_tier="oss"))
    monkeypatch.setattr(daemon_mod, "MAX_TRACKED_SLOTS", 1)
    trace = dispatch_trace(sup, 400, ROOM)
    assert [trace.count(k) for k in "ab"] == [204, 196]


def test_registration_during_dispatch_does_not_inherit_credit(tmp_path: Path) -> None:
    sup = competing()

    def dispatch(h: str, w: str, url: str) -> None:
        assert sup.remove_hill("b")
        sup.register_hill(HillSpec("b", "new", "cpu"))

    sup.dispatcher = dispatch
    take_one(sup)
    assert sup.get_hill("b").problem_id == "new"
    assert json.loads(sup.save_state(tmp_path / "state").read_text())["fair_credit"] == {
        "a": -49_000_000_000
    }


def test_interrupt_charges_successful_prefix(tmp_path: Path) -> None:
    def dispatch(h: str, w: str, url: str) -> None:
        if h == "b":
            raise KeyboardInterrupt

    sup = PortfolioSupervisor(registry(2), dispatch)
    for k in "abc":
        sup.register_hill(HillSpec(k, k, "cpu"))
    with pytest.raises(KeyboardInterrupt):
        sup.tick(2, headroom=ROOM)
    assert [s.hill_id for s in sup.list_reservations()] == ["a"]
    credit = json.loads(sup.save_state(tmp_path / "state").read_text())["fair_credit"]
    assert -51_000_000_000 < credit["a"] < -49_000_000_000
    assert 49_000_000_000 < credit["c"] < 51_000_000_000
    assert "b" not in credit


def test_balance_clips_after_service(tmp_path: Path) -> None:
    sup = PortfolioSupervisor(registry(), noop)
    for k in "ab":
        sup.register_hill(HillSpec(k, k, "cpu"))
    path = sup.save_state(tmp_path / "state")
    state = json.loads(path.read_text())
    state["fair_credit"] = dict.fromkeys("ab", 100_000_000_000)
    path.write_text(json.dumps(state))
    sup.load_state(path, replace=True)
    assert take_one(sup) == "a"
    assert json.loads(sup.save_state(path).read_text())["fair_credit"] == {
        "a": 50_000_000_000,
        "b": 100_000_000_000,
    }


def test_partial_success_counts_minimum_before_discretionary_grants(tmp_path: Path) -> None:
    calls = 0

    def dispatch(h: str, w: str, url: str) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("first attempt failed")

    sup = PortfolioSupervisor(registry(2), dispatch)
    sup.register_hill(HillSpec("a", "a", "cpu", min_slots=1, priority=5))
    sup.register_hill(HillSpec("b", "b", "cpu"))
    result = sup.tick(2, headroom=ROOM)
    assert result.plan.credit_grants == ("a",)
    assert len(result.dispatched) == 1
    assert json.loads(sup.save_state(tmp_path / "state").read_text())["fair_credit"] == {}


def test_partial_success_uses_earliest_grant_independent_of_worker_order(tmp_path: Path) -> None:
    calls = 0

    def dispatch(h: str, w: str, url: str) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("first attempt failed")

    sup = PortfolioSupervisor(registry(3), dispatch)
    for k, p in [("a", 3), ("b", 2), ("c", 1)]:
        sup.register_hill(HillSpec(k, k, "cpu", priority=p, max_slots=1 if k == "b" else 3))
    result = sup.tick(2, headroom=ROOM)
    assert result.plan.credit_grants == ("a", "b", "a")
    assert result.plan.credit_until == {"a": 3, "b": 2, "c": 3}
    assert json.loads(sup.save_state(tmp_path / "state").read_text())["fair_credit"] == {
        "b": -33_333_333_334,
        "c": 33_333_333_334,
    }


def test_shift_closes_path_even_with_room_at_sink() -> None:
    workers = WorkerRegistry()
    for w, tags, n, pressure in [("w0", "02", 1, 0), ("w1", "12", 2, 1000)]:
        workers.register(
            WorkerRecord(
                w, "http://" + w, "cpu", tags=frozenset(tags), max_slots=n, pressure_bps=pressure
            ),
            now=1,
        )
    sup = PortfolioSupervisor(workers, noop)
    for k, score in [("x", 5), ("z", 1)]:
        sup.register_hill(HillSpec(k, k, "cpu", frozenset("1"), priority=score, max_slots=1000))
    sup.register_hill(HillSpec("m", "m", "cpu", frozenset("2"), min_slots=1, max_slots=1))
    sup.register_hill(
        HillSpec(
            "y", "y", "cpu", frozenset("0"), priority=100, recent_improvements=16, max_slots=1000
        )
    )
    trace = dispatch_trace(sup, 3000, PoolHeadroom(99, 99))
    assert [trace.count(k) for k in ("mxy", "myz")] == [2500, 500]
    assert (
        max(map(len, "".join(t.replace("m", "").replace("y", "") for t in trace).split("z"))) == 6
    )


def test_failed_minimum_alone_cannot_bank_credit(tmp_path: Path) -> None:
    def dispatch(h: str, w: str, url: str) -> None:
        if h == "a":
            raise RuntimeError("minimum failed")

    sup = PortfolioSupervisor(registry(2), dispatch)
    sup.register_hill(HillSpec("a", "a", "cpu", min_slots=1, priority=2))
    for k in "bc":
        sup.register_hill(HillSpec(k, k, "cpu"))
    result = sup.tick(2, headroom=ROOM)
    assert result.plan.credit_grants == ("b",)
    assert result.plan.slots_by_hill == {"a": 1, "b": 1, "c": 0}
    assert len(result.dispatch_errors) == 1
    assert json.loads(sup.save_state(tmp_path / "state").read_text())["fair_credit"] == {
        "b": -50_000_000_000,
        "c": 50_000_000_000,
    }


def test_reported_split_reserves_oss_slots(monkeypatch: pytest.MonkeyPatch) -> None:
    sup = PortfolioSupervisor(registry(4), noop)
    sup.register_hill(HillSpec("a", "a", "cpu", inference_tier="frontier"))
    sup.register_hill(HillSpec("b", "b", "cpu", inference_tier="oss", priority=2))
    monkeypatch.setattr(daemon_mod, "MAX_TRACKED_SLOTS", 3)
    result = sup.tick(2, headroom=ROOM)
    assert result.plan.slots_by_hill == {"a": 1, "b": 2}
    assert result.headroom == PoolHeadroom(1, 2)
    assert result.plan.capped_by_inference
