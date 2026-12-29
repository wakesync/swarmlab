"""Loopback HTTP and schema tests for the 6-node cluster runtime."""

from __future__ import annotations

import json
import queue
import random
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
    ClusterStateStore,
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
from swarmlab.cluster import coordinator as coordinator_mod
from swarmlab.cluster.coordinator import TelemetryCapacityError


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
        self.header_trickle_lines: int = 0
        self.header_trickle_interval_seconds: float = 0.0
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
        if srv.header_trickle_lines > 0:
            try:
                self.wfile.write(b"HTTP/1.1 200 OK\r\n")
                self.wfile.flush()
                for idx in range(srv.header_trickle_lines):
                    time.sleep(srv.header_trickle_interval_seconds)
                    self.wfile.write(f"X-Slow-{idx}: 1\r\n".encode("ascii"))
                    self.wfile.flush()
                self.wfile.write(b"Content-Length: 2\r\nConnection: close\r\n\r\n{}")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                return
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
        run_id="host-run",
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
                    "x-swarmlab-run-id": "spoof",
                    "X-SwarmLab-Episode-Id": "spoof",
                },
                body=b'{"model":"test","messages":[]}',
            )
            assert status == 200
            assert real_secret.encode() not in body
            assert len(upstream.received_requests) == 1
            seen = upstream.received_requests[0]
            assert seen["authorization"] == f"Bearer {real_secret}"
            headers = cast(dict[str, str], seen["headers"])
            assert headers["x-swarmlab-run-id"] == "host-run"
            assert "x-swarmlab-episode-id" not in headers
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
                    "X-SwarmLab-Run-Id": "untrusted",
                    "X-SwarmLab-Episode-Id": "untrusted",
                    "X-Forwarded-For": "192.0.2.99",
                    "OpenAI-Organization": "org-rogue",
                    "Accept-Encoding": "gzip, deflate",
                },
                body=b"{}",
            )
            assert hdr_status == 200
            seen_hdrs = cast(dict[str, str], upstream.received_requests[0]["headers"])
            assert "cookie" not in seen_hdrs
            assert "x-swarmlab-run-id" not in seen_hdrs
            assert "x-swarmlab-episode-id" not in seen_hdrs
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


def _frontier(key: str, contributor: str) -> FrontierUpdate:
    return FrontierUpdate(
        problem_id=key,
        best_metric=1,
        best_attempt_id="a" * 64,
        contributor_id=contributor,
        marginal_delta=1,
        updated_at=datetime(2026, 1, 1, tzinfo=UTC),
    )


def test_retained_telemetry_budget_is_atomic(monkeypatch: pytest.MonkeyPatch) -> None:
    stat = InferenceBackendStats(backend_name="pool")
    update = _frontier("task", "René")
    limit = len(stat.model_dump_json().encode()) + len(update.model_dump_json().encode())
    monkeypatch.setattr("swarmlab.cluster.coordinator._MAX_RETAINED_TELEMETRY_BYTES", 6 * limit)
    with ClusterCoordinatorServer(_six_node_roster(), auth_token="test") as coord:

        def post(payload: NodeHeartbeatPayload) -> tuple[int, bytes]:
            return _http_request(
                f"{coord.url}/api/heartbeat",
                method="POST",
                headers={"Authorization": "Bearer test"},
                body=payload.model_dump_json().encode(),
            )

        node = NodeTelemetry(node_id="node-1", status="offline")
        exact = NodeHeartbeatPayload(
            node=node, inference_stats=(stat, stat), frontier_updates=(update,)
        )
        assert post(exact)[0] == 200
        rollout = RolloutTelemetry(
            rollout_id="roll",
            node_id=node.node_id,
            problem_id="task",
            worker_slot="slot",
            model_name="model",
            phase=RolloutPhase.THINKING,
            updated_at=update.updated_at,
        )
        # Change both records but grow the combined UTF-8 representation by only one byte.
        changed = stat.model_copy(update={"active_requests": 1})
        stream = coord.store.subscribe()
        assert stream is not None
        before = datetime.now(UTC)
        status, body = post(
            NodeHeartbeatPayload(
                node=NodeTelemetry(node_id=node.node_id, status="online"),
                rollouts=(rollout,),
                inference_stats=(changed,),
                frontier_updates=(_frontier("task", "René2"),),
            )
        )
        assert status == 413
        assert json.loads(body)["error"] == "heartbeat_accepted_records_refused_node_byte_limit"
        snapshot = coord.store.snapshot()
        assert snapshot.nodes[0].status == "online"
        received = snapshot.nodes[0].last_heartbeat_at
        assert received is not None and received >= before
        assert snapshot.active_rollouts == (rollout,)
        frame = stream.get_nowait()
        assert frame and rollout.model_dump_json() in frame
        coord.store.unsubscribe(stream)
        assert snapshot.inference_backends == (stat,)
        assert snapshot.frontier == (update,)
        other = NodeTelemetry(node_id="node-2", status="online")
        assert (
            post(
                NodeHeartbeatPayload(
                    node=other, inference_stats=(InferenceBackendStats(backend_name="peer"),)
                )
            )[0]
            == 200
        )
        assert len(coord.store.snapshot().inference_backends) == 2


def test_telemetry_key_takeover(monkeypatch: pytest.MonkeyPatch) -> None:
    a, b = (NodeTelemetry(node_id=f"node-{i}", status="online") for i in (1, 2))
    first, second = _frontier("task", "A"), _frontier("task", "B")
    limit = len(first.model_dump_json().encode())
    monkeypatch.setattr("swarmlab.cluster.coordinator._MAX_RETAINED_TELEMETRY_BYTES", 6 * limit)
    store = ClusterStateStore(_six_node_roster())
    for node, record in ((a, first), (b, second), (a, first)):
        snap = store.record_heartbeat(NodeHeartbeatPayload(node=node, frontier_updates=(record,)))
        assert snap.frontier == (record,)
        assert store._retained_by_node[node.node_id] == limit
        assert sum(store._retained_by_node.values()) == limit
    # A failed takeover cannot credit the old owner or replace the old record.
    with pytest.raises(TelemetryCapacityError):
        store.record_heartbeat(
            NodeHeartbeatPayload(node=b, frontier_updates=(_frontier("task", "BB"),))
        )
    assert store.snapshot().frontier == (first,)
    assert store._retained_by_node == {a.node_id: limit, b.node_id: 0}


@pytest.mark.parametrize("cap", [4, 8])
def test_telemetry_recount(monkeypatch: pytest.MonkeyPatch, cap: int) -> None:
    rng = random.Random(1249)
    slots = max(6, cap)
    budget = 900
    monkeypatch.setattr(
        "swarmlab.cluster.coordinator._MAX_RETAINED_TELEMETRY_BYTES", budget * slots
    )
    store = ClusterStateStore(_six_node_roster(), allow_dynamic_nodes=True, max_dynamic_nodes=cap)
    # Independent oracle: rebuild the entire proposed store and recount every owner's bytes.
    records: dict[tuple[str, str], tuple[str, InferenceBackendStats | FrontierUpdate]] = {}
    expected: dict[str, int] = {}
    for step in range(500):
        writer = f"node-{rng.randint(1, slots)}"
        stats = tuple(
            InferenceBackendStats(backend_name=str(rng.randrange(12)), total_requests=step)
            for _ in range(rng.randrange(4))
        )
        updates = tuple(
            _frontier(str(rng.randrange(12)), "é" * rng.randint(1, 40))
            for _ in range(rng.randrange(4))
        )
        payload = NodeHeartbeatPayload(
            node=NodeTelemetry(node_id=writer, status="online"),
            inference_stats=stats,
            frontier_updates=updates,
        )
        proposed = records.copy()
        for stat in stats:
            proposed["backend", stat.backend_name] = writer, stat
        for update in updates:
            proposed["frontier", update.problem_id] = writer, update
        totals: dict[str, int] = {}
        for owner, record in proposed.values():
            totals[owner] = totals.get(owner, 0) + len(record.model_dump_json().encode())
        if totals.get(writer, 0) > budget:
            with pytest.raises(TelemetryCapacityError):
                store.record_heartbeat(payload)
        else:
            store.record_heartbeat(payload)
            records, expected = proposed, totals
        assert {k: v for k, v in store._retained_by_node.items() if v} == expected, step
        snapshot = store.snapshot()
        assert {s.backend_name: s for s in snapshot.inference_backends} == {
            k: r for (kind, k), (_, r) in records.items() if kind == "backend"
        }, step
        assert {f.problem_id: f for f in snapshot.frontier} == {
            k: r for (kind, k), (_, r) in records.items() if kind == "frontier"
        }, step


def test_cluster_state_store_rejects_non_int_max_dynamic_nodes() -> None:
    roster = _six_node_roster()
    for bad in (True, False, 0, -1, 1.5, "4"):
        with pytest.raises(ValueError, match="max_dynamic_nodes must be an integer >= 1"):
            ClusterStateStore(roster, max_dynamic_nodes=cast(int, bad))
    store = ClusterStateStore(roster, allow_dynamic_nodes=True, max_dynamic_nodes=1)
    assert store._max_dynamic_nodes == 1


def _drain_sse_snapshots(stream: queue.Queue[str | None]) -> list[ClusterStateSnapshot | None]:
    items: list[ClusterStateSnapshot | None] = []
    while True:
        try:
            frame = stream.get_nowait()
        except queue.Empty:
            break
        if frame is None:
            items.append(None)
            continue
        data_lines = [line[6:] for line in frame.splitlines() if line.startswith("data: ")]
        assert len(data_lines) == 1
        items.append(ClusterStateSnapshot.model_validate_json(data_lines[0]))
    return items


def test_concurrent_heartbeat_sse_suppresses_stale_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Restrict per-node budget so we can also exercise capacity-refusal SSE updates.
    monkeypatch.setattr("swarmlab.cluster.coordinator._MAX_RETAINED_TELEMETRY_BYTES", 60)
    store = ClusterStateStore(_six_node_roster())
    stream = store.subscribe()
    assert stream is not None

    real_format = coordinator_mod._format_sse_event
    pause_gate = threading.Event()
    entered_gate = threading.Event()
    pause_next = False
    hook_lock = threading.Lock()

    def gated_format(event_name: str, data: str) -> str:
        nonlocal pause_next
        should_pause = False
        with hook_lock:
            if pause_next:
                pause_next = False
                should_pause = True
        if should_pause:
            entered_gate.set()
            assert pause_gate.wait(timeout=5.0)
        return real_format(event_name, data)

    monkeypatch.setattr(coordinator_mod, "_format_sse_event", gated_format)

    def run_interleaved(
        first_payload: NodeHeartbeatPayload,
        second_payload: NodeHeartbeatPayload,
        *,
        expect_capacity_error: bool = False,
    ) -> None:
        nonlocal pause_next
        pause_gate.clear()
        entered_gate.clear()
        with hook_lock:
            pause_next = True
        errors: list[BaseException] = []

        def worker() -> None:
            try:
                store.record_heartbeat(first_payload)
            except BaseException as exc:  # pragma: no cover - asserted below
                errors.append(exc)

        t1 = threading.Thread(target=worker)
        t1.start()
        assert entered_gate.wait(timeout=5.0)

        if expect_capacity_error:
            with pytest.raises(TelemetryCapacityError):
                store.record_heartbeat(second_payload)
        else:
            snap2 = store.record_heartbeat(second_payload)
            assert snap2.total_active_microvms == second_payload.node.active_microvms

        pause_gate.set()
        t1.join(timeout=5.0)
        assert not t1.is_alive()
        if expect_capacity_error:
            assert len(errors) == 1 and isinstance(errors[0], TelemetryCapacityError)
        else:
            assert errors == []

    # 1. Normal concurrent heartbeats: HB1 (vms=1) paused during SSE formatting while
    # HB2 (vms=2) completes. Subscriber must never see stale [2, 1].
    run_interleaved(
        NodeHeartbeatPayload(
            node=NodeTelemetry(node_id="node-1", status="online", active_microvms=1)
        ),
        NodeHeartbeatPayload(
            node=NodeTelemetry(node_id="node-1", status="online", active_microvms=2)
        ),
    )
    snaps = _drain_sse_snapshots(stream)
    assert [s.total_active_microvms for s in snaps if s is not None] == [2]
    assert store.snapshot().total_active_microvms == 2

    # 2. Capacity-refusal heartbeats: liveness/rollout SSE updates still obey monotonic
    # generation suppression even when both heartbeats raise TelemetryCapacityError.
    oversized = (_frontier("oversized-task", "x" * 120),)
    run_interleaved(
        NodeHeartbeatPayload(
            node=NodeTelemetry(node_id="node-1", status="online", active_microvms=3),
            frontier_updates=oversized,
        ),
        NodeHeartbeatPayload(
            node=NodeTelemetry(node_id="node-1", status="online", active_microvms=4),
            frontier_updates=oversized,
        ),
        expect_capacity_error=True,
    )
    refusal_snaps = _drain_sse_snapshots(stream)
    assert [s.total_active_microvms for s in refusal_snaps if s is not None] == [4]
    assert store.snapshot().total_active_microvms == 4

    # 3. Close-subscribers races with in-flight publish: stale frame cannot arrive after None.
    pause_gate.clear()
    entered_gate.clear()
    with hook_lock:
        pause_next = True
    close_errors: list[BaseException] = []

    def close_worker() -> None:
        try:
            store.record_heartbeat(
                NodeHeartbeatPayload(
                    node=NodeTelemetry(node_id="node-1", status="online", active_microvms=5)
                )
            )
        except BaseException as exc:  # pragma: no cover - asserted below
            close_errors.append(exc)

    t3 = threading.Thread(target=close_worker)
    t3.start()
    assert entered_gate.wait(timeout=5.0)
    store.close_subscribers()
    pause_gate.set()
    t3.join(timeout=5.0)
    assert not t3.is_alive()
    assert close_errors == []
    assert _drain_sse_snapshots(stream) == [None]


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


def _start_mock_upstream() -> tuple[_MockUpstreamServer, threading.Thread]:
    upstream = _MockUpstreamServer()
    thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    thread.start()
    return upstream, thread


def _stop_mock_upstream(upstream: _MockUpstreamServer, thread: threading.Thread) -> None:
    upstream.shutdown()
    upstream.server_close()
    thread.join(timeout=3.0)


def _post_completion(
    gw: InferenceGatewayServer,
    token: str,
    *,
    body: bytes = b"{}",
    extra_headers: dict[str, str] | None = None,
    timeout: float = 5.0,
) -> tuple[int, bytes]:
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    headers.update(extra_headers or {})
    return _http_request(
        f"{gw.url}/v1/chat/completions",
        method="POST",
        headers=headers,
        body=body,
        timeout=timeout,
    )


def test_gateway_host_only_slot_budget_reset_rearms_deadline_and_tokens() -> None:
    upstream, thread = _start_mock_upstream()
    cfg = InferenceGatewayConfig(
        bind_host="127.0.0.1",
        bind_port=0,
        upstream_base_url=f"http://127.0.0.1:{upstream.server_address[1]}",
        allowed_slot_ids=("fc-1", "fc-2"),
        default_deadline_seconds=0.3,
        max_deadline_seconds=0.3,
        default_token_budget=150,
    )
    try:
        with InferenceGatewayServer(cfg, upstream_api_key="host-secret-reset") as gw:
            tok1 = gw.slot_token("fc-1")
            tok2 = gw.slot_token("fc-2")

            # Wall clock: once the deadline passes the slot fails closed with 504...
            assert _post_completion(gw, tok1)[0] == 200
            gw.reset_slot_budget("fc-1")
            assert _post_completion(gw, tok1, body=b'{"max_tokens":1}')[0] == 200
            time.sleep(0.4)
            st, body = _post_completion(gw, tok1)
            assert st == 504
            assert b"attempt_deadline_exceeded" in body
            # ...until the host re-arms it for a new attempt.
            gw.reset_slot_budget("fc-1")
            assert _post_completion(gw, tok1)[0] == 200

            # Token counters: overshoot locks the slot, reset clears used and reserved.
            assert _post_completion(gw, tok1)[0] == 429
            gw.reset_slot_budget("fc-1")
            assert "fc-1" not in gw._slots
            assert _post_completion(gw, tok1)[0] == 200
            fresh = gw._slots["fc-1"]
            assert fresh.tokens_used == 200
            assert fresh.tokens_reserved == 0

            # reset_all_slot_budgets re-arms every slot.
            assert _post_completion(gw, tok2)[0] == 200
            assert _post_completion(gw, tok2)[0] == 429
            gw.reset_all_slot_budgets()
            assert _post_completion(gw, tok1)[0] == 200
            assert _post_completion(gw, tok2)[0] == 200

            # A stale settlement from a pre-reset attempt cannot charge the fresh budget.
            gw.reset_slot_budget("fc-1")
            stale = gw.reserve_slot_budget(
                slot_id="fc-1", body=b"{}", requested_deadline=None, requested_budget=None
            )
            assert stale[3] is None
            gw.reset_slot_budget("fc-1")
            fresh_res = gw.reserve_slot_budget(
                slot_id="fc-1", body=b"{}", requested_deadline=None, requested_budget=None
            )
            assert fresh_res[4] != stale[4]
            gw.settle_slot_budget(
                slot_id="fc-1", reserved_tokens=stale[1], actual_tokens=9999, epoch=stale[4]
            )
            assert gw._slots["fc-1"].tokens_used == 0
            assert gw._slots["fc-1"].tokens_reserved == fresh_res[1]

            # Host-only: bad ids are rejected and no guest-visible route resets the budget.
            with pytest.raises(ValueError, match="invalid slot_id"):
                gw.reset_slot_budget("../fc-1")
            gw.reset_all_slot_budgets()
            assert _post_completion(gw, tok2)[0] == 200
            assert _post_completion(gw, tok2)[0] == 429
            for probe in ("/v1/reset_slot_budget", "/v1/slots/fc-2/reset", "/admin/reset"):
                _http_request(
                    f"{gw.url}{probe}",
                    method="POST",
                    headers={"Authorization": f"Bearer {tok2}"},
                    body=b"{}",
                )
            assert _post_completion(gw, tok2)[0] == 429
    finally:
        _stop_mock_upstream(upstream, thread)


def test_gateway_max_tokens_single_request_overshoot_then_fail_closed() -> None:
    upstream, thread = _start_mock_upstream()
    cfg = InferenceGatewayConfig(
        bind_host="127.0.0.1",
        bind_port=0,
        upstream_base_url=f"http://127.0.0.1:{upstream.server_address[1]}",
        allowed_slot_ids=("ov-1", "cap-1"),
        default_deadline_seconds=10.0,
        default_token_budget=150,
    )
    try:
        with InferenceGatewayServer(cfg, upstream_api_key="host-secret-overshoot") as gw:
            ov_tok = gw.slot_token("ov-1")
            cap_tok = gw.slot_token("cap-1")

            # Uncapped request: the reserve is clamped to the 150 remaining, but upstream
            # reports 200 real tokens. That single request may overshoot by 50...
            assert _post_completion(gw, ov_tok)[0] == 200
            state = gw._slots["ov-1"]
            assert state.tokens_used == 200
            assert state.tokens_reserved == 0
            assert state.tokens_used - state.token_budget == 50
            forwarded = len(upstream.received_requests)
            # ...and every later request fails closed with 429 without reaching upstream.
            for _ in range(3):
                st, body = _post_completion(gw, ov_tok)
                assert st == 429
                assert b"token_budget_exceeded" in body
            assert len(upstream.received_requests) == forwarded
            assert gw._slots["ov-1"].tokens_used == 200

            # An explicit cap above the remaining budget is refused before forwarding.
            big_cap = json.dumps({"model": "m", "max_tokens": 1000}).encode("utf-8")
            st_big, _ = _post_completion(gw, cap_tok, body=big_cap)
            assert st_big == 429
            assert len(upstream.received_requests) == forwarded
            # A cap that fits is forwarded and settled at the real reported usage.
            small_cap = json.dumps({"model": "m", "max_tokens": 100}).encode("utf-8")
            assert _post_completion(gw, cap_tok, body=small_cap)[0] == 200
            assert gw._slots["cap-1"].tokens_used == 200
            assert _post_completion(gw, cap_tok, body=small_cap)[0] == 429
    finally:
        _stop_mock_upstream(upstream, thread)


def test_gateway_rejects_duplicate_slot_token_values() -> None:
    with pytest.raises(ValidationError, match="unique"):
        InferenceGatewayConfig(
            upstream_base_url="http://127.0.0.1:19999",
            slot_tokens={"a": "shared-secret-value", "b": "shared-secret-value"},
        )

    gw = InferenceGatewayServer(
        InferenceGatewayConfig(
            upstream_base_url="http://127.0.0.1:19999",
            slot_tokens={"a": "secret-a-value"},
        ),
        upstream_api_key="host-secret-dup",
    )
    with pytest.raises(ValueError, match="already registered"):
        gw.issue_slot_token("b", token="secret-a-value")
    # Re-registering the same value for the same slot is idempotent.
    assert gw.issue_slot_token("a", token="secret-a-value") == "secret-a-value"
    assert gw.issue_slot_token("b", token="secret-b-value") == "secret-b-value"
    assert gw.validate_guest_auth("Bearer secret-a-value") == "a"
    assert gw.validate_guest_auth("Bearer secret-b-value") == "b"
    # Rotating a's token retires the old value.
    gw.issue_slot_token("a", token="secret-a-rotated")
    assert gw.validate_guest_auth("Bearer secret-a-value") is None


def test_gateway_upstream_header_wait_bounded_by_slot_wall_clock() -> None:
    upstream, thread = _start_mock_upstream()
    cfg = InferenceGatewayConfig(
        bind_host="127.0.0.1",
        bind_port=0,
        upstream_base_url=f"http://127.0.0.1:{upstream.server_address[1]}",
        allowed_slot_ids=("hdr-1", "cfg-1"),
        default_deadline_seconds=0.5,
        max_deadline_seconds=5.0,
        upstream_timeout_seconds=0.3,
        default_token_budget=10_000,
    )
    try:
        with InferenceGatewayServer(cfg, upstream_api_key="host-secret-headers") as gw:
            # Each header line lands inside the per-recv timeout, but the whole header
            # block takes 1.5 s. The 0.3 s effective deadline must still cut it off.
            upstream.header_trickle_lines = 10
            upstream.header_trickle_interval_seconds = 0.15
            t0 = time.monotonic()
            st, body = _post_completion(gw, gw.slot_token("hdr-1"), timeout=4.0)
            elapsed = time.monotonic() - t0
            assert st == 504
            assert b"upstream_timeout" in body
            assert elapsed < 1.0

            # upstream_timeout_seconds clamps a slot that still has plenty of wall clock.
            upstream.header_trickle_lines = 0
            upstream.delay_seconds = 1.2
            t1 = time.monotonic()
            st2, body2 = _post_completion(
                gw,
                gw.slot_token("cfg-1"),
                extra_headers={"X-SwarmLab-Deadline-Seconds": "5.0"},
                timeout=4.0,
            )
            assert st2 == 504
            assert b"upstream_timeout" in body2
            assert time.monotonic() - t1 < 1.0
    finally:
        _stop_mock_upstream(upstream, thread)


def test_coordinator_shared_token_cannot_impersonate_node_when_node_tokens_set() -> None:
    roster = _six_node_roster()
    node_tokens = {f"node-{idx}": f"per-node-token-{idx}" for idx in range(1, 7)}
    with pytest.raises(ValueError, match="must differ"):
        ClusterCoordinatorServer(roster, auth_token="per-node-token-3", node_tokens=node_tokens)
    with pytest.raises(ValueError, match="unique"):
        ClusterCoordinatorServer(roster, node_tokens={"node-1": "same", "node-2": "same"})

    with ClusterCoordinatorServer(
        roster, auth_token="shared-admin-token", node_tokens=node_tokens
    ) as coord:
        assert coord.node_tokens_enforced
        hb = NodeHeartbeatPayload(node=NodeTelemetry(node_id="node-2", status="online"))
        raw = hb.model_dump_json().encode("utf-8")
        for auth_headers in (
            {"Authorization": "Bearer shared-admin-token"},
            {"X-Cluster-Token": "shared-admin-token"},
        ):
            st, body = _http_request(
                f"{coord.url}/api/heartbeat",
                method="POST",
                headers={**auth_headers, "Content-Type": "application/json"},
                body=raw,
            )
            assert st == 403
            assert b"shared_token_cannot_impersonate_node" in body
        snap = coord.store.snapshot()
        assert next(n for n in snap.nodes if n.node_id == "node-2").status == "offline"

        # The node's own token still works; another node's token is still refused.
        st_ok, _ = _http_request(
            f"{coord.url}/api/heartbeat",
            method="POST",
            headers={
                "Authorization": "Bearer per-node-token-2",
                "Content-Type": "application/json",
            },
            body=raw,
        )
        assert st_ok == 200
        st_bad, body_bad = _http_request(
            f"{coord.url}/api/heartbeat",
            method="POST",
            headers={
                "Authorization": "Bearer per-node-token-5",
                "Content-Type": "application/json",
            },
            body=raw,
        )
        assert st_bad == 403
        assert b"node_token_mismatch" in body_bad

        # Shared token stays a valid operator credential; read-only state is unaffected.
        assert coord.verify_auth_headers(
            authorization="Bearer shared-admin-token", cluster_token=None
        )
        st_state, state_body = _http_request(f"{coord.url}/api/state")
        assert st_state == 200
        parsed = ClusterStateSnapshot.model_validate_json(state_body)
        assert parsed.online_nodes == 1

    # Without node_tokens, the shared token remains the heartbeat credential.
    with ClusterCoordinatorServer(roster, auth_token="shared-only") as shared_coord:
        assert not shared_coord.node_tokens_enforced
        hb1 = NodeHeartbeatPayload(node=NodeTelemetry(node_id="node-1", status="online"))
        st_shared, _ = _http_request(
            f"{shared_coord.url}/api/heartbeat",
            method="POST",
            headers={"X-Cluster-Token": "shared-only", "Content-Type": "application/json"},
            body=hb1.model_dump_json().encode("utf-8"),
        )
        assert st_shared == 200
