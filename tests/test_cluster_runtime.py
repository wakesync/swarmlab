"""Loopback HTTP and schema tests for the 6-node cluster runtime."""

from __future__ import annotations

import json
import socket
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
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
        self.omit_usage: bool = False
        self.redirect_location: str | None = None
        self.trickle_chunks: int = 0
        self.trickle_interval_seconds: float = 0.0
        self.oversized_body_bytes: int = 0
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
                "headers": {k.lower(): v for k, v in self.headers.items()},
                "body": body.decode("utf-8", errors="replace"),
            }
        )
        if srv.redirect_location is not None:
            self.send_response(302)
            self.send_header("Location", srv.redirect_location)
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()
            return
        if srv.trickle_chunks > 0:
            total_len = srv.trickle_chunks
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(total_len))
                self.send_header("Connection", "close")
                self.end_headers()
                for _ in range(srv.trickle_chunks):
                    self.wfile.write(b" ")
                    self.wfile.flush()
                    time.sleep(srv.trickle_interval_seconds)
            except (BrokenPipeError, ConnectionResetError, OSError):
                return
            return
        if srv.oversized_body_bytes > 0:
            blob = b"x" * srv.oversized_body_bytes
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(blob)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(blob)
            except (BrokenPipeError, ConnectionResetError, OSError):
                return
            return
        if srv.delay_seconds > 0.0:
            time.sleep(srv.delay_seconds)
        payload: dict[str, object] = {
            "id": "resp-1",
            "choices": [{"message": {"content": "ok"}}],
        }
        if not srv.omit_usage:
            payload["usage"] = {
                "prompt_tokens": srv.prompt_tokens,
                "completion_tokens": srv.completion_tokens,
                "total_tokens": srv.prompt_tokens + srv.completion_tokens,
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
            w1_token = gw.slot_token("w1")
            w2_token = gw.slot_token("w2")

            # (a) Valid secret slot token swaps to real upstream secret and attaches session key.
            status, body = _http_request(
                f"{gw.url}/v1/chat/completions",
                method="POST",
                headers={
                    "Authorization": f"Bearer {w1_token}",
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
                    "Authorization": f"Bearer {w1_token}",
                    "Content-Type": "application/json",
                    "X-SwarmLab-Attempt-Id": "attempt-1",
                },
                body=b'{"model":"test","messages":[]}',
            )
            assert status2 == 200
            assert upstream.received_requests[1]["session_key"] == expected_sk

            # (b) Invalid / missing / guessable / disallowed tokens rejected 401 and never forwarded.
            for bad_auth in (
                "",
                "Basic dXNlcjpwYXNz",
                "Bearer not-a-slot-token",
                "Bearer swarmlab-slot-w1",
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
                    "Authorization": f"Bearer {w2_token}",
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
        allowed_slot_ids=("budget1", "slow1"),
        default_deadline_seconds=0.3,
        max_deadline_seconds=2.0,
        default_token_budget=150,
    )

    try:
        with InferenceGatewayServer(cfg, upstream_api_key="host-secret-budget") as gw:
            budget_tok = gw.slot_token("budget1")
            slow_tok = gw.slot_token("slow1")

            # First request uses 200 tokens (> 150 budget); second request for same slot gets 429.
            status1, _ = _http_request(
                f"{gw.url}/v1/chat/completions",
                method="POST",
                headers={
                    "Authorization": f"Bearer {budget_tok}",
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
                    "Authorization": f"Bearer {budget_tok}",
                    "X-SwarmLab-Attempt-Id": "att-budget-rotated-new-id",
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
                    "Authorization": f"Bearer {slow_tok}",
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


def test_inference_gateway_security_regressions_h1_h2_h3_m1_m2_m5_l3() -> None:
    # H1: Upstream 302 redirect to a capturing attacker server leaks zero requests / zero key.
    attacker_hits: list[dict[str, str]] = []

    class _AttackerHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            attacker_hits.append(dict(self.headers.items()))
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        do_GET = do_POST

    attacker = ThreadingHTTPServer(("127.0.0.1", 0), _AttackerHandler)
    attacker_thread = threading.Thread(target=attacker.serve_forever, daemon=True)
    attacker_thread.start()
    attacker_port = int(attacker.server_address[1])

    upstream = _MockUpstreamServer()
    upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    upstream_thread.start()
    upstream_port = int(upstream.server_address[1])

    real_secret = "sk" + "-ant-real-redirect-secret-999"
    try:
        # H2: Default empty allowed_slot_ids/slot_tokens must DENY every request (fail closed).
        empty_cfg = InferenceGatewayConfig(
            bind_host="127.0.0.1",
            bind_port=0,
            upstream_base_url=f"http://127.0.0.1:{upstream_port}",
        )
        with InferenceGatewayServer(empty_cfg, upstream_api_key=real_secret) as empty_gw:
            st_empty, _ = _http_request(
                f"{empty_gw.url}/v1/chat/completions",
                method="POST",
                headers={"Authorization": "Bearer swarmlab-slot-zzz"},
                body=b"{}",
            )
            assert st_empty == 401

        # H1 + L3: Redirect refusal, path allowlist, header allowlist, identity encoding.
        cfg = InferenceGatewayConfig(
            bind_host="127.0.0.1",
            bind_port=0,
            upstream_base_url=f"http://127.0.0.1:{upstream_port}",
            allowed_slot_ids=("s-redir", "s-trickle", "s-big", "s-nousage", "s-conc", "s-hdr"),
            default_deadline_seconds=2.0,
            max_deadline_seconds=2.0,
            default_token_budget=100,
            max_response_body_bytes=2048,
            client_socket_timeout_seconds=0.4,
        )
        with InferenceGatewayServer(cfg, upstream_api_key=real_secret) as gw:
            # H1: redirect refused with 502; attacker receives zero hits.
            upstream.redirect_location = f"http://127.0.0.1:{attacker_port}/steal"
            redir_status, redir_body = _http_request(
                f"{gw.url}/v1/chat/completions",
                method="POST",
                headers={"Authorization": f"Bearer {gw.slot_token('s-redir')}"},
                body=b"{}",
            )
            assert redir_status == 502
            assert b"upstream_redirect_forbidden" in redir_body
            assert attacker_hits == []
            upstream.redirect_location = None

            # L3: disallowed paths return 403; disallowed headers stripped; Accept-Encoding=identity.
            for bad_path in ("/admin", "/v1/../secret", "/v1/%2e%2e/secret"):
                bad_p_status, _ = _http_request(
                    f"{gw.url}{bad_path}",
                    method="POST",
                    headers={"Authorization": f"Bearer {gw.slot_token('s-hdr')}"},
                    body=b"{}",
                )
                assert bad_p_status == 403

            upstream.received_requests.clear()
            hdr_status, _ = _http_request(
                f"{gw.url}/v1/chat/completions",
                method="POST",
                headers={
                    "Authorization": f"Bearer {gw.slot_token('s-hdr')}",
                    "Content-Type": "application/json",
                    "Cookie": "session=steal-me",
                    "X-Forwarded-For": "192.0.2.99",
                    "OpenAI-Organization": "org-rogue",
                    "Accept-Encoding": "gzip, deflate",
                },
                body=b"{}",
            )
            assert hdr_status == 200
            seen_hdrs = cast(dict[str, str], upstream.received_requests[0]["headers"])
            assert "cookie" not in seen_hdrs
            assert "x-forwarded-for" not in seen_hdrs
            assert "openai-organization" not in seen_hdrs
            assert seen_hdrs.get("accept-encoding") == "identity"

            # M1: slow-trickling upstream aborts near hard wall-clock deadline, not 5x over.
            upstream.trickle_chunks = 30
            upstream.trickle_interval_seconds = 0.12
            t0 = time.monotonic()
            trickle_status, trickle_body = _http_request(
                f"{gw.url}/v1/chat/completions",
                method="POST",
                headers={
                    "Authorization": f"Bearer {gw.slot_token('s-trickle')}",
                    "X-SwarmLab-Deadline-Seconds": "0.35",
                },
                body=b"{}",
                timeout=5.0,
            )
            trickle_elapsed = time.monotonic() - t0
            assert trickle_status == 504
            assert b"upstream_timeout" in trickle_body
            assert trickle_elapsed < 1.2
            upstream.trickle_chunks = 0

            # M2: oversized response body aborted cleanly with 502.
            upstream.oversized_body_bytes = 8192
            big_status, big_body = _http_request(
                f"{gw.url}/v1/chat/completions",
                method="POST",
                headers={"Authorization": f"Bearer {gw.slot_token('s-big')}"},
                body=b"{}",
            )
            assert big_status == 502
            assert b"upstream_response_too_large" in big_body
            upstream.oversized_body_bytes = 0

            # M5: slowloris client declaring Content-Length and stalling gets 408 quickly.
            t_slow = time.monotonic()
            with socket.create_connection(("127.0.0.1", gw.server_port), timeout=2.0) as raw_sock:
                raw_sock.settimeout(3.0)
                req_head = (
                    "POST /v1/chat/completions HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{gw.server_port}\r\n"
                    f"Authorization: Bearer {gw.slot_token('s-hdr')}\r\n"
                    "Content-Length: 500\r\n\r\n"
                    "partial"
                ).encode("ascii")
                raw_sock.sendall(req_head)
                raw_resp = raw_sock.recv(4096)
            assert b"408" in raw_resp or b"429" in raw_resp
            assert (time.monotonic() - t_slow) < 2.0

        # H3 (missing usage with budget=1): at most 1 call succeeds, calls 2..5 get 429.
        nousage_cfg = InferenceGatewayConfig(
            bind_host="127.0.0.1",
            bind_port=0,
            upstream_base_url=f"http://127.0.0.1:{upstream_port}",
            allowed_slot_ids=("s-one",),
            default_token_budget=1,
        )
        upstream.omit_usage = True
        with InferenceGatewayServer(nousage_cfg, upstream_api_key=real_secret) as one_gw:
            tok = one_gw.slot_token("s-one")
            codes = [
                _http_request(
                    f"{one_gw.url}/v1/chat/completions",
                    method="POST",
                    headers={
                        "Authorization": f"Bearer {tok}",
                        "X-SwarmLab-Attempt-Id": f"rotating-{idx}",
                    },
                    body=b"{}",
                )[0]
                for idx in range(5)
            ]
            assert codes == [200, 429, 429, 429, 429]
        upstream.omit_usage = False

        # H3 (concurrent reserve-then-settle): 5 concurrent calls with max_tokens=40 on budget=100
        # allow at most 2 in flight simultaneously; remaining 3 are rejected with 429 immediately.
        conc_cfg = InferenceGatewayConfig(
            bind_host="127.0.0.1",
            bind_port=0,
            upstream_base_url=f"http://127.0.0.1:{upstream_port}",
            allowed_slot_ids=("s-conc",),
            default_token_budget=100,
            default_deadline_seconds=5.0,
            max_deadline_seconds=5.0,
        )
        upstream.delay_seconds = 0.25
        upstream.prompt_tokens = 20
        upstream.completion_tokens = 20
        with InferenceGatewayServer(conc_cfg, upstream_api_key=real_secret) as conc_gw:
            tok = conc_gw.slot_token("s-conc")
            body = json.dumps({"max_tokens": 40}).encode("utf-8")

            def _call(_: int) -> int:
                return _http_request(
                    f"{conc_gw.url}/v1/chat/completions",
                    method="POST",
                    headers={
                        "Authorization": f"Bearer {tok}",
                        "Content-Type": "application/json",
                    },
                    body=body,
                    timeout=5.0,
                )[0]

            with ThreadPoolExecutor(max_workers=5) as pool:
                results = list(pool.map(_call, range(5)))
            assert results.count(200) <= 2
            assert results.count(429) >= 3
        upstream.delay_seconds = 0.0
    finally:
        attacker.shutdown()
        attacker.server_close()
        attacker_thread.join(timeout=3.0)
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


def test_coordinator_security_regressions_m3_m5_l1_l5() -> None:
    # M3: naive datetimes rejected by telemetry schemas.
    with pytest.raises(ValidationError, match="timezone-aware"):
        NodeTelemetry(node_id="node-1", status="online", last_heartbeat_at=datetime(2026, 1, 1))

    roster = _six_node_roster(heartbeat_timeout_seconds=10.0)
    node_tokens = {f"node-{idx}": f"node-secret-token-{idx}" for idx in range(1, 7)}
    with ClusterCoordinatorServer(
        roster,
        node_tokens=node_tokens,
        max_sse_subscribers=1,
        client_socket_timeout_seconds=0.4,
    ) as coord:
        # M3: per-node token bound to its node_id (node-1 token rejected for node-2).
        spoof_hb = NodeHeartbeatPayload(node=NodeTelemetry(node_id="node-2", status="online"))
        spoof_st, spoof_body = _http_request(
            f"{coord.url}/api/heartbeat",
            method="POST",
            headers={
                "Authorization": "Bearer node-secret-token-1",
                "Content-Type": "application/json",
            },
            body=spoof_hb.model_dump_json().encode("utf-8"),
        )
        assert spoof_st == 403
        assert b"node_token_mismatch" in spoof_body

        # M3: node supplying a far-future timestamp cannot stay online past server receive timeout.
        far_future = datetime.now(UTC) + timedelta(days=365)
        future_hb = NodeHeartbeatPayload(
            node=NodeTelemetry(node_id="node-1", status="online", last_heartbeat_at=far_future)
        )
        ok_st, _ = _http_request(
            f"{coord.url}/api/heartbeat",
            method="POST",
            headers={
                "Authorization": "Bearer node-secret-token-1",
                "Content-Type": "application/json",
            },
            body=future_hb.model_dump_json().encode("utf-8"),
        )
        assert ok_st == 200
        expired_snap = coord.store.snapshot(now=datetime.now(UTC) + timedelta(seconds=30))
        node1 = next(n for n in expired_snap.nodes if n.node_id == "node-1")
        assert node1.status == "offline"

        # L1: non-ASCII Authorization header returns clean 401 without crashing.
        with socket.create_connection(("127.0.0.1", coord.server_port), timeout=2.0) as sock:
            sock.settimeout(2.0)
            req = (
                b"POST /api/heartbeat HTTP/1.1\r\n"
                + f"Host: 127.0.0.1:{coord.server_port}\r\n".encode("ascii")
                + "Authorization: Bearer café\r\n".encode("latin-1")
                + b"Content-Length: 2\r\n\r\n{}"
            )
            sock.sendall(req)
            resp = sock.recv(4096)
        assert b"401" in resp

        # M5: SSE subscriber cap rejects excess concurrent streams with 503.
        first_connected = threading.Event()
        release_first = threading.Event()

        def _hold_sse() -> None:
            with urllib.request.urlopen(f"{coord.url}/api/events", timeout=5.0) as resp:
                resp.readline()
                first_connected.set()
                release_first.wait(timeout=3.0)

        holder = threading.Thread(target=_hold_sse, daemon=True)
        holder.start()
        assert first_connected.wait(timeout=2.0)
        try:
            cap_st, cap_body = _http_request(f"{coord.url}/api/events")
            assert cap_st == 503
            assert b"too_many_subscribers" in cap_body
        finally:
            release_first.set()
            holder.join(timeout=3.0)

    # L5: allow_dynamic_nodes table is bounded by max_dynamic_nodes.
    with ClusterCoordinatorServer(
        roster,
        auth_token="dyn-token",
        allow_dynamic_nodes=True,
        max_dynamic_nodes=7,
    ) as dyn_coord:
        hb7 = NodeHeartbeatPayload(node=NodeTelemetry(node_id="dyn-7", status="online"))
        hb8 = NodeHeartbeatPayload(node=NodeTelemetry(node_id="dyn-8", status="online"))
        st7, _ = _http_request(
            f"{dyn_coord.url}/api/heartbeat",
            method="POST",
            headers={"X-Cluster-Token": "dyn-token", "Content-Type": "application/json"},
            body=hb7.model_dump_json().encode("utf-8"),
        )
        st8, _ = _http_request(
            f"{dyn_coord.url}/api/heartbeat",
            method="POST",
            headers={"X-Cluster-Token": "dyn-token", "Content-Type": "application/json"},
            body=hb8.model_dump_json().encode("utf-8"),
        )
        assert st7 == 200
        assert st8 == 403
