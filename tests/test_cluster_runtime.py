"""Loopback HTTP and schema tests for the 6-node cluster runtime."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import cast

import pytest
import yaml
from pydantic import ValidationError

from swarmlab.cluster import (
    BuildLockStatus,
    ClusterCoordinatorServer,
    ClusterRosterConfig,
    ClusterStateSnapshot,
    FrontierUpdate,
    InferenceBackendStats,
    InferenceGatewayConfig,
    InferenceGatewayServer,
    NodeConfig,
    NodeHeartbeatPayload,
    NodeTelemetry,
    RolloutPhase,
    RolloutTelemetry,
    derive_session_key,
    load_cluster_roster,
    load_gateway_config,
)


def _six_node_roster(*, heartbeat_timeout_seconds: float = 30.0) -> ClusterRosterConfig:
    nodes = tuple(
        NodeConfig(
            node_id=f"node-{idx}",
            host=f"192.0.2.{idx}",
            datacenter="dc-1" if idx <= 5 else "dc-2",
            cpu_cores=6,
            cpu_threads=12,
            ecc_ram_gib=251.6,
            tmpfs_gib=160.0,
            max_build_locks=3,
            max_microvms=50,
            role="coordinator" if idx == 1 else "worker",
        )
        for idx in range(1, 7)
    )
    return ClusterRosterConfig(
        cluster_name="baremetal-6node-test",
        coordinator_bind_host="127.0.0.1",
        coordinator_bind_port=0,
        heartbeat_timeout_seconds=heartbeat_timeout_seconds,
        nodes=nodes,
    )


class _MockUpstreamServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self) -> None:
        self.received_requests: list[dict[str, object]] = []
        self.delay_seconds: float = 0.0
        self.force_status: int = 200
        self.echo_auth_in_body: bool = False
        self.completion_tokens: int = 120
        self.prompt_tokens: int = 80
        super().__init__(("127.0.0.1", 0), _MockUpstreamHandler)


class _MockUpstreamHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:
        return

    def _srv(self) -> _MockUpstreamServer:
        return cast(_MockUpstreamServer, self.server)

    def do_POST(self) -> None:
        srv = self._srv()
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length > 0 else b""
        auth_val = self.headers.get("Authorization", "")
        session_key = self.headers.get("X-SwarmLab-Session-Key", "")
        srv.received_requests.append(
            {
                "path": self.path,
                "authorization": auth_val,
                "session_key": session_key,
                "body": body.decode("utf-8", errors="replace"),
            }
        )
        if srv.delay_seconds > 0.0:
            time.sleep(srv.delay_seconds)
        payload: dict[str, object] = {
            "id": "resp-1",
            "choices": [{"message": {"content": "ok"}}],
            "usage": {
                "prompt_tokens": srv.prompt_tokens,
                "completion_tokens": srv.completion_tokens,
                "total_tokens": srv.prompt_tokens + srv.completion_tokens,
            },
        }
        if srv.echo_auth_in_body:
            payload["debug_echo"] = f"upstream saw {auth_val}"
        encoded = json.dumps(payload).encode("utf-8")
        try:
            self.send_response(srv.force_status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(encoded)
        except (BrokenPipeError, ConnectionResetError):
            return


def _http_request(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
    timeout: float = 5.0,
) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=body, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), resp.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read()


def test_cluster_and_gateway_config_loaders(tmp_path: Path) -> None:
    roster = _six_node_roster()
    yaml_path = tmp_path / "cluster.yaml"
    yaml_path.write_text(yaml.safe_dump(roster.model_dump(mode="json")), encoding="utf-8")
    loaded_yaml = load_cluster_roster(yaml_path)
    assert len(loaded_yaml.nodes) == 6
    assert loaded_yaml.nodes[0].node_id == "node-1"
    assert loaded_yaml.nodes[5].datacenter == "dc-2"

    gw_cfg = InferenceGatewayConfig(
        bind_host="127.0.0.1",
        bind_port=18900,
        upstream_base_url="http://127.0.0.1:19999",
        upstream_key_env="SWARMLAB_TEST_UPSTREAM_KEY",
    )
    gw_json = tmp_path / "gateway.json"
    gw_json.write_text(gw_cfg.model_dump_json(), encoding="utf-8")
    loaded_gw = load_gateway_config(gw_json)
    assert loaded_gw.bind_port == 18900
    assert loaded_gw.dummy_token_prefix == "swarmlab-slot-"

    with pytest.raises(ValidationError):
        BuildLockStatus(used=4, max=3)
    with pytest.raises(ValidationError):
        InferenceGatewayConfig(upstream_base_url="ftp://invalid.example")
    with pytest.raises(ValidationError):
        ClusterRosterConfig(
            nodes=(
                NodeConfig(node_id="dup", host="192.0.2.1"),
                NodeConfig(node_id="dup", host="192.0.2.2"),
            )
        )


def test_inference_gateway_token_swap_auth_scrubbing_and_session_affinity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_secret = "upstream-host-only-credential-9a8b7c6d"
    upstream = _MockUpstreamServer()
    upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    upstream_thread.start()
    upstream_port = int(upstream.server_address[1])

    key_file = tmp_path / "upstream.key"
    key_file.write_text(real_secret + "\n", encoding="utf-8")

    cfg = InferenceGatewayConfig(
        bind_host="127.0.0.1",
        bind_port=0,
        upstream_base_url=f"http://127.0.0.1:{upstream_port}",
        upstream_key_file=key_file,
        allowed_slot_ids=("w1", "w2"),
        default_deadline_seconds=10.0,
        default_token_budget=500,
    )

    try:
        with InferenceGatewayServer(cfg) as gw:
            assert real_secret not in repr(gw)

            # (a) Valid guest dummy token swaps to real upstream secret and attaches session key.
            status, body = _http_request(
                f"{gw.url}/v1/chat/completions",
                method="POST",
                headers={
                    "Authorization": "Bearer swarmlab-slot-w1",
                    "Content-Type": "application/json",
                    "X-SwarmLab-Attempt-Id": "attempt-1",
                },
                body=b'{"model":"test","messages":[]}',
            )
            assert status == 200
            assert real_secret.encode() not in body
            assert len(upstream.received_requests) == 1
            seen = upstream.received_requests[0]
            assert seen["authorization"] == f"Bearer {real_secret}"
            expected_sk = derive_session_key("w1")
            assert seen["session_key"] == expected_sk

            # Same worker slot gets identical deterministic session_key on next call.
            status2, _ = _http_request(
                f"{gw.url}/v1/chat/completions",
                method="POST",
                headers={
                    "Authorization": "Bearer swarmlab-slot-w1",
                    "Content-Type": "application/json",
                    "X-SwarmLab-Attempt-Id": "attempt-1",
                },
                body=b'{"model":"test","messages":[]}',
            )
            assert status2 == 200
            assert upstream.received_requests[1]["session_key"] == expected_sk

            # (b) Invalid / missing / disallowed dummy token rejected 401 and never forwarded.
            for bad_auth in (
                "",
                "Basic dXNlcjpwYXNz",
                "Bearer not-a-slot-token",
                "Bearer swarmlab-slot-w999",
                f"Bearer {real_secret}",
            ):
                bad_status, bad_body = _http_request(
                    f"{gw.url}/v1/chat/completions",
                    method="POST",
                    headers={"Authorization": bad_auth, "Content-Type": "application/json"},
                    body=b"{}",
                )
                assert bad_status == 401
                assert real_secret.encode() not in bad_body
            assert len(upstream.received_requests) == 2

            # (c) Real upstream key NEVER appears in guest response or error even if upstream echoes it.
            upstream.echo_auth_in_body = True
            upstream.force_status = 500
            err_status, err_body = _http_request(
                f"{gw.url}/v1/chat/completions",
                method="POST",
                headers={
                    "Authorization": "Bearer swarmlab-slot-w2",
                    "Content-Type": "application/json",
                    "X-SwarmLab-Attempt-Id": "attempt-echo",
                },
                body=b"{}",
            )
            assert err_status == 500
            assert real_secret.encode() not in err_body
            assert b"[REDACTED:UPSTREAM_KEY]" in err_body

            # Telemetry events and aggregate stats contain zero real secret text.
            events = gw.telemetry_events()
            assert len(events) >= 3
            serialized_events = json.dumps([e.to_dict() for e in events])
            assert real_secret not in serialized_events
            stats = gw.stats()
            assert stats.total_prompt_tokens >= 160
            assert stats.total_completion_tokens >= 240
    finally:
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=3.0)

    # Key resolution via env var and fail-closed on missing key.
    monkeypatch.setenv("SWARMLAB_UNIT_UPSTREAM_KEY", "env-loaded-secret")
    env_gw = InferenceGatewayServer(
        InferenceGatewayConfig(
            upstream_base_url="http://127.0.0.1:19999",
            upstream_key_env="SWARMLAB_UNIT_UPSTREAM_KEY",
        )
    )
    assert "env-loaded-secret" not in repr(env_gw)

    with pytest.raises(ValueError, match="required"):
        InferenceGatewayServer(InferenceGatewayConfig(upstream_base_url="http://127.0.0.1:19999"))


def test_inference_gateway_deadline_and_token_budget_enforcement() -> None:
    upstream = _MockUpstreamServer()
    upstream.delay_seconds = 0.0
    upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    upstream_thread.start()
    upstream_port = int(upstream.server_address[1])

    cfg = InferenceGatewayConfig(
        bind_host="127.0.0.1",
        bind_port=0,
        upstream_base_url=f"http://127.0.0.1:{upstream_port}",
        default_deadline_seconds=0.3,
        max_deadline_seconds=2.0,
        default_token_budget=150,
    )

    try:
        with InferenceGatewayServer(cfg, upstream_api_key="host-secret-budget") as gw:
            # First request uses 200 tokens (> 150 budget); second request for same attempt gets 429.
            status1, _ = _http_request(
                f"{gw.url}/v1/chat/completions",
                method="POST",
                headers={
                    "Authorization": "Bearer swarmlab-slot-budget1",
                    "X-SwarmLab-Attempt-Id": "att-budget",
                    "X-SwarmLab-Deadline-Seconds": "2.0",
                },
                body=b"{}",
            )
            assert status1 == 200
            status2, body2 = _http_request(
                f"{gw.url}/v1/chat/completions",
                method="POST",
                headers={
                    "Authorization": "Bearer swarmlab-slot-budget1",
                    "X-SwarmLab-Attempt-Id": "att-budget",
                },
                body=b"{}",
            )
            assert status2 == 429
            assert b"token_budget_exceeded" in body2

            # Hung upstream call is aborted promptly by wall-clock deadline -> 504.
            upstream.delay_seconds = 1.2
            t0 = time.monotonic()
            timeout_status, timeout_body = _http_request(
                f"{gw.url}/v1/chat/completions",
                method="POST",
                headers={
                    "Authorization": "Bearer swarmlab-slot-slow1",
                    "X-SwarmLab-Attempt-Id": "att-slow",
                    "X-SwarmLab-Deadline-Seconds": "0.2",
                },
                body=b"{}",
                timeout=3.0,
            )
            elapsed = time.monotonic() - t0
            assert timeout_status == 504
            assert b"upstream_timeout" in timeout_body
            assert elapsed < 1.0
    finally:
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=3.0)


def test_six_node_coordinator_state_heartbeats_and_sse_stream() -> None:
    roster = _six_node_roster(heartbeat_timeout_seconds=30.0)
    cluster_token = "cluster-shared-secret-token"

    with ClusterCoordinatorServer(roster, auth_token=cluster_token) as coord:
        # Initial /api/state reports all 6 nodes offline until heartbeats arrive.
        st, body = _http_request(f"{coord.url}/api/state")
        assert st == 200
        initial = ClusterStateSnapshot.model_validate_json(body)
        assert initial.node_count == 6
        assert initial.online_nodes == 0
        assert tuple(n.node_id for n in initial.nodes) == tuple(f"node-{i}" for i in range(1, 7))

        # Unauthorized heartbeat rejected 401.
        hb_unauth_status, _ = _http_request(
            f"{coord.url}/api/heartbeat",
            method="POST",
            headers={"Authorization": "Bearer wrong-token", "Content-Type": "application/json"},
            body=b"{}",
        )
        assert hb_unauth_status == 401

        # Unknown node rejected 403.
        unknown_hb = NodeHeartbeatPayload(node=NodeTelemetry(node_id="rogue-node", status="online"))
        hb_unknown_status, _ = _http_request(
            f"{coord.url}/api/heartbeat",
            method="POST",
            headers={
                "Authorization": f"Bearer {cluster_token}",
                "Content-Type": "application/json",
            },
            body=unknown_hb.model_dump_json().encode("utf-8"),
        )
        assert hb_unknown_status == 403

        # Post heartbeats for all 6 nodes covering all rollout phases and telemetry fields.
        phases = (
            RolloutPhase.THINKING,
            RolloutPhase.PATCHING,
            RolloutPhase.COMPILING,
            RolloutPhase.WITNESS_VM,
            RolloutPhase.RECORDED,
            RolloutPhase.THINKING,
        )
        now = datetime.now(UTC)
        for idx, phase in enumerate(phases, start=1):
            payload = NodeHeartbeatPayload(
                node=NodeTelemetry(
                    node_id=f"node-{idx}",
                    status="online",
                    cpu_load_pct=20.0 + idx * 5.0,
                    ecc_ram_used_gib=40.0 + idx * 2.0,
                    ecc_ram_total_gib=251.6,
                    tmpfs_used_pct=15.0 + idx,
                    active_microvms=idx * 2,
                    build_lock=BuildLockStatus(used=min(idx, 3), max=3),
                    persist_sync_last_flush=now - timedelta(seconds=idx * 10),
                ),
                rollouts=(
                    RolloutTelemetry(
                        rollout_id=f"rollout-{idx}",
                        node_id=f"node-{idx}",
                        problem_id="flashprove-cpu-hotpath",
                        attempt_id="a" * 64,
                        worker_slot=f"slot-{idx}",
                        model_name="haiku-5.5",
                        phase=phase,
                        elapsed_seconds=12.5 * idx,
                        tokens_used=1000 * idx,
                        latest_verifier_line="verify_wall_s=1.92",
                        updated_at=now,
                    ),
                ),
                inference_stats=(
                    (
                        InferenceBackendStats(
                            backend_name="pool-tier1",
                            active_requests=6,
                            total_requests=42,
                            total_prompt_tokens=120_000,
                            total_completion_tokens=18_000,
                            tokens_per_second=640.5,
                            prefix_cache_hit_pct=91.2,
                            avg_latency_ms=420.0,
                        ),
                    )
                    if idx == 1
                    else ()
                ),
                frontier_updates=(
                    (
                        FrontierUpdate(
                            problem_id="flashprove-cpu-hotpath",
                            best_metric=1.842,
                            best_attempt_id="b" * 64,
                            contributor_id="swarm-node-1",
                            marginal_delta=0.303,
                            updated_at=now,
                        ),
                    )
                    if idx == 1
                    else ()
                ),
            )
            post_status, post_body = _http_request(
                f"{coord.url}/api/heartbeat",
                method="POST",
                headers={
                    "X-Cluster-Token": cluster_token,
                    "Content-Type": "application/json",
                },
                body=payload.model_dump_json().encode("utf-8"),
            )
            assert post_status == 200
            ack = json.loads(post_body)
            assert ack["ok"] is True
            assert ack["online_nodes"] == idx

        # Verify /api/state reflects all 6 nodes, rollouts, inference stats, and frontier.
        st_after, body_after = _http_request(f"{coord.url}/api/state")
        assert st_after == 200
        snap = ClusterStateSnapshot.model_validate_json(body_after)
        assert snap.node_count == 6
        assert snap.online_nodes == 6
        assert snap.total_active_microvms == sum(i * 2 for i in range(1, 7))
        assert len(snap.active_rollouts) == 6
        assert {r.phase for r in snap.active_rollouts} == set(RolloutPhase)
        assert len(snap.inference_backends) == 1
        assert snap.inference_backends[0].prefix_cache_hit_pct == 91.2
        assert len(snap.frontier) == 1
        assert snap.frontier[0].best_metric == 1.842

        # Verify SSE /api/events emits initial snapshot + live update on new heartbeat.
        sse_events: list[ClusterStateSnapshot] = []
        sse_ready = threading.Event()

        def _consume_sse() -> None:
            req = urllib.request.Request(f"{coord.url}/api/events?max_events=2")
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                assert "text/event-stream" in resp.headers.get("Content-Type", "")
                for raw_line in resp:
                    line = raw_line.decode("utf-8").strip()
                    if line.startswith("data: "):
                        sse_events.append(
                            ClusterStateSnapshot.model_validate_json(line[len("data: ") :])
                        )
                        sse_ready.set()

        reader = threading.Thread(target=_consume_sse, daemon=True)
        reader.start()
        assert sse_ready.wait(timeout=3.0)

        # Trigger second SSE event via fresh heartbeat on node-6.
        update_hb = NodeHeartbeatPayload(
            node=NodeTelemetry(
                node_id="node-6",
                status="online",
                cpu_load_pct=88.0,
                ecc_ram_used_gib=90.0,
                ecc_ram_total_gib=251.6,
                tmpfs_used_pct=44.0,
                active_microvms=20,
                build_lock=BuildLockStatus(used=3, max=3),
            )
        )
        hb_st, _ = _http_request(
            f"{coord.url}/api/heartbeat",
            method="POST",
            headers={
                "Authorization": f"Bearer {cluster_token}",
                "Content-Type": "application/json",
            },
            body=update_hb.model_dump_json().encode("utf-8"),
        )
        assert hb_st == 200
        reader.join(timeout=5.0)
        assert len(sse_events) == 2
        assert sse_events[0].node_count == 6
        node6_updated = next(n for n in sse_events[1].nodes if n.node_id == "node-6")
        assert node6_updated.active_microvms == 20
        assert node6_updated.cpu_load_pct == 88.0

        # Heartbeat staleness marks expired nodes offline in snapshot.
        future = datetime.now(UTC) + timedelta(seconds=60)
        stale_snap = coord.store.snapshot(now=future)
        assert stale_snap.online_nodes == 0
        assert all(n.status == "offline" for n in stale_snap.nodes)
