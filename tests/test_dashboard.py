"""Tests for the cluster visualization dashboard server, simulator, and static assets."""

from __future__ import annotations

import http.client
import json
import re
import shutil
import socket
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import cast

import pytest

from swarmlab.dashboard import (
    ClusterSimulator,
    DashboardServer,
    DemoSource,
    ProxySource,
    UpstreamError,
    format_sse,
    resolve_static,
)
from swarmlab.dashboard.__main__ import build_parser
from swarmlab.dashboard.server import (
    CLIENT_SOCKET_TIMEOUT_SECONDS,
    KEEPALIVE_SECONDS,
    MAX_SSE_SUBSCRIBERS,
    PING_FRAME,
    STATIC_DIR,
)

JsonObj = dict[str, object]

SNAPSHOT_KEYS = {
    "cluster_name",
    "generated_at",
    "node_count",
    "online_nodes",
    "total_active_microvms",
    "nodes",
    "active_rollouts",
    "inference_backends",
    "frontier",
}
NODE_KEYS = {
    "node_id",
    "status",
    "cpu_load_pct",
    "ecc_ram_used_gib",
    "ecc_ram_total_gib",
    "tmpfs_used_pct",
    "active_microvms",
    "build_lock",
    "persist_sync_last_flush",
    "last_heartbeat_at",
}
ROLLOUT_KEYS = {
    "rollout_id",
    "node_id",
    "problem_id",
    "attempt_id",
    "worker_slot",
    "model_name",
    "phase",
    "elapsed_seconds",
    "tokens_used",
    "latest_verifier_line",
    "updated_at",
}
BACKEND_KEYS = {
    "backend_name",
    "active_requests",
    "total_requests",
    "total_prompt_tokens",
    "total_completion_tokens",
    "tokens_per_second",
    "prefix_cache_hit_pct",
    "avg_latency_ms",
    "error_count",
}
FRONTIER_KEYS = {
    "problem_id",
    "best_metric",
    "best_attempt_id",
    "contributor_id",
    "marginal_delta",
    "updated_at",
}
PHASES = {"thinking", "patching", "compiling", "witness-vm", "recorded"}


def _get(port: int, path: str, *, method: str = "GET") -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request(method, path)
        resp = conn.getresponse()
        body = resp.read()
        headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, headers, body
    finally:
        conn.close()


def _raw_get(port: int, raw_path: str) -> int:
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(f"GET {raw_path} HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n".encode())
        data = b""
        while chunk := sock.recv(4096):
            data += chunk
    status_line = data.split(b"\r\n", 1)[0].decode()
    return int(status_line.split(" ")[1])


def _read_sse_frames(port: int, count: int) -> tuple[int, str, list[str]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("GET", "/api/events")
        resp = conn.getresponse()
        ctype = resp.getheader("Content-Type") or ""
        frames: list[str] = []
        if resp.status != 200:
            resp.read()
            return resp.status, ctype, frames
        buf: list[str] = []
        while len(frames) < count:
            line = resp.fp.readline().decode("utf-8")
            if not line:
                break
            if line == "\n":
                if buf:
                    frames.append("".join(buf))
                    buf = []
                continue
            if line.startswith(":"):
                continue
            buf.append(line)
        return resp.status, ctype, frames
    finally:
        conn.close()


def _frame_payload(frame: str) -> JsonObj:
    lines = frame.split("\n")
    assert lines[0] == "event: state"
    assert lines[1].startswith("data: ")
    return cast(JsonObj, json.loads(lines[1][len("data: ") :]))


def _assert_snapshot_shape(snap: JsonObj) -> None:
    assert set(snap) == SNAPSHOT_KEYS
    nodes = cast(list[JsonObj], snap["nodes"])
    assert len(nodes) == snap["node_count"]
    for node in nodes:
        assert set(node) == NODE_KEYS
        assert node["status"] in {"online", "degraded", "offline"}
        lock = cast(JsonObj, node["build_lock"])
        assert set(lock) == {"used", "max"}
        assert 0 <= cast(int, lock["used"]) <= cast(int, lock["max"])
        assert 0.0 <= cast(float, node["cpu_load_pct"]) <= 100.0
        assert cast(float, node["ecc_ram_used_gib"]) <= cast(float, node["ecc_ram_total_gib"])
    for rollout in cast(list[JsonObj], snap["active_rollouts"]):
        assert set(rollout) == ROLLOUT_KEYS
        assert rollout["phase"] in PHASES
    for backend in cast(list[JsonObj], snap["inference_backends"]):
        assert set(backend) == BACKEND_KEYS
    for entry in cast(list[JsonObj], snap["frontier"]):
        assert set(entry) == FRONTIER_KEYS
        assert 16 <= len(cast(str, entry["best_attempt_id"])) <= 128
        assert cast(float, entry["marginal_delta"]) >= 0.0
    online = sum(1 for n in nodes if n["status"] != "offline")
    assert snap["online_nodes"] == online
    assert snap["total_active_microvms"] == sum(cast(int, n["active_microvms"]) for n in nodes)


@pytest.fixture
def demo_server() -> Iterator[tuple[DashboardServer, DemoSource]]:
    source = DemoSource(ClusterSimulator(seed=3), auto_tick=False)
    server = DashboardServer(source, port=0)
    server.start()
    try:
        yield server, source
    finally:
        server.stop()


# Static serving


def test_static_index_served_with_headers(demo_server: tuple[DashboardServer, DemoSource]) -> None:
    server, _ = demo_server
    status, headers, body = _get(server.server_port, "/")
    assert status == 200
    assert headers["content-type"] == "text/html; charset=utf-8"
    assert headers["x-content-type-options"] == "nosniff"
    assert "default-src 'none'" in headers["content-security-policy"]
    assert b"<title>SwarmLab Cluster</title>" in body


@pytest.mark.parametrize(
    ("path", "ctype"),
    [
        ("/app.js", "text/javascript; charset=utf-8"),
        ("/styles.css", "text/css; charset=utf-8"),
        ("/index.html", "text/html; charset=utf-8"),
    ],
)
def test_static_content_types(
    demo_server: tuple[DashboardServer, DemoSource], path: str, ctype: str
) -> None:
    server, _ = demo_server
    status, headers, body = _get(server.server_port, path)
    assert status == 200
    assert headers["content-type"] == ctype
    assert headers["x-content-type-options"] == "nosniff"
    assert int(headers["content-length"]) == len(body) > 0


def test_head_request_has_no_body(demo_server: tuple[DashboardServer, DemoSource]) -> None:
    server, _ = demo_server
    status, headers, body = _get(server.server_port, "/app.js", method="HEAD")
    assert status == 200
    assert int(headers["content-length"]) > 0
    assert body == b""


@pytest.mark.parametrize(
    "raw_path",
    [
        "/../pyproject.toml",
        "/..%2f..%2fpyproject.toml",
        "/%2e%2e/%2e%2e/server.py",
        "/static/../server.py",
        "/..%5cserver.py",
        "/.hidden",
        "/app.js%00.html",
        "//etc/passwd",
        "/missing.js",
    ],
)
def test_traversal_and_missing_rejected(
    demo_server: tuple[DashboardServer, DemoSource], raw_path: str
) -> None:
    server, _ = demo_server
    assert _raw_get(server.server_port, raw_path) == 404


def test_resolve_static_containment(tmp_path: Path) -> None:
    static = tmp_path / "static"
    static.mkdir()
    (static / "index.html").write_text("ok", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("no", encoding="utf-8")
    (static / "link.txt").symlink_to(tmp_path / "secret.txt")
    assert resolve_static(static, "/") == (static / "index.html").resolve()
    assert resolve_static(static, "/index.html") == (static / "index.html").resolve()
    assert resolve_static(static, "/../secret.txt") is None
    assert resolve_static(static, "/%2e%2e/secret.txt") is None
    assert resolve_static(static, "/link.txt") is None
    assert resolve_static(static, "/a//b") is None


def test_unknown_api_route_404(demo_server: tuple[DashboardServer, DemoSource]) -> None:
    server, _ = demo_server
    status, headers, _ = _get(server.server_port, "/api/nope")
    assert status == 404
    assert headers["content-type"] == "application/json"


# Health and demo state


def test_healthz(demo_server: tuple[DashboardServer, DemoSource]) -> None:
    server, _ = demo_server
    status, headers, body = _get(server.server_port, "/healthz")
    assert status == 200
    assert headers["content-type"] == "application/json"
    assert json.loads(body) == {"status": "ok", "mode": "demo"}


def test_demo_state_shape(demo_server: tuple[DashboardServer, DemoSource]) -> None:
    server, _ = demo_server
    status, headers, body = _get(server.server_port, "/api/state")
    assert status == 200
    assert headers["content-type"] == "application/json"
    snap = cast(JsonObj, json.loads(body))
    _assert_snapshot_shape(snap)
    nodes = cast(list[JsonObj], snap["nodes"])
    assert [n["node_id"] for n in nodes] == [f"swarm-node-{i}" for i in range(1, 7)]


def test_simulator_evolves_and_stays_valid() -> None:
    sim = ClusterSimulator(seed=11)
    first = sim.snapshot()
    phases_seen: set[str] = set()
    advanced = False
    for _ in range(400):
        sim.tick(1.0)
        snap = sim.snapshot()
        _assert_snapshot_shape(snap)
        for rollout in cast(list[JsonObj], snap["active_rollouts"]):
            phases_seen.add(cast(str, rollout["phase"]))
        for entry in cast(list[JsonObj], snap["frontier"]):
            if entry["contributor_id"] != "baseline":
                advanced = True
    assert phases_seen == PHASES
    assert advanced
    assert sim.snapshot()["generated_at"] != first["generated_at"]


def test_simulator_has_no_ips_or_private_hosts() -> None:
    sim = ClusterSimulator(seed=5)
    for _ in range(50):
        sim.tick(1.0)
    text = json.dumps(sim.snapshot())
    assert not re.search(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", text)


# SSE


def test_format_sse_frame() -> None:
    assert format_sse("state", '{"a":1}') == b'event: state\ndata: {"a":1}\n\n'


def test_demo_sse_framing(demo_server: tuple[DashboardServer, DemoSource]) -> None:
    server, source = demo_server
    result: dict[str, object] = {}

    def reader() -> None:
        result["value"] = _read_sse_frames(server.server_port, 2)

    thread = threading.Thread(target=reader)
    thread.start()
    # Keep ticking until the reader has its second frame.
    for _ in range(50):
        thread.join(timeout=0.1)
        if not thread.is_alive():
            break
        source.advance(1.0)
    thread.join(timeout=5)
    status, ctype, frames = cast(tuple[int, str, list[str]], result["value"])
    assert status == 200
    assert ctype.startswith("text/event-stream")
    assert len(frames) == 2
    first = _frame_payload(frames[0])
    second = _frame_payload(frames[1])
    _assert_snapshot_shape(first)
    _assert_snapshot_shape(second)
    assert first["generated_at"] != second["generated_at"]
    for frame in frames:
        assert frame.endswith("\n")
        assert frame.count("\n") == 2


# Proxy mode


class _FakeCoordinator:
    def __init__(self, snapshot: JsonObj) -> None:
        self.snapshot = snapshot
        self.state_status = 200
        self.state_body: bytes | None = None
        coordinator = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/api/state":
                    body = coordinator.state_body or json.dumps(coordinator.snapshot).encode()
                    self.send_response(coordinator.state_status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path == "/api/events":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    data = json.dumps(coordinator.snapshot, separators=(",", ":"))
                    self.wfile.write(b": keepalive\n\n")
                    for _ in range(2):
                        self.wfile.write(f"event: state\ndata: {data}\n\n".encode())
                        self.wfile.flush()
                    return
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def __enter__(self) -> _FakeCoordinator:
        self.thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_proxy_state_and_events() -> None:
    snapshot = ClusterSimulator(seed=1).snapshot()
    with _FakeCoordinator(snapshot) as upstream:
        server = DashboardServer(ProxySource(upstream.url), port=0)
        with server:
            status, headers, body = _get(server.server_port, "/healthz")
            assert status == 200
            assert json.loads(body)["mode"] == "proxy"

            status, headers, body = _get(server.server_port, "/api/state")
            assert status == 200
            assert headers["content-type"] == "application/json"
            assert json.loads(body) == snapshot

            status, ctype, frames = _read_sse_frames(server.server_port, 2)
            assert status == 200
            assert ctype.startswith("text/event-stream")
            assert len(frames) == 2
            assert all(_frame_payload(f) == snapshot for f in frames)


def test_proxy_upstream_errors_return_502() -> None:
    snapshot = ClusterSimulator(seed=1).snapshot()
    with _FakeCoordinator(snapshot) as upstream:
        source = ProxySource(upstream.url, max_state_bytes=64)
        with DashboardServer(source, port=0) as server:
            status, _, body = _get(server.server_port, "/api/state")
            assert status == 502
            assert json.loads(body) == {"error": "upstream_unavailable"}

        upstream.state_status = 500
        with DashboardServer(ProxySource(upstream.url), port=0) as server:
            assert _get(server.server_port, "/api/state")[0] == 502

        upstream.state_status = 200
        upstream.state_body = b"not json"
        with DashboardServer(ProxySource(upstream.url), port=0) as server:
            assert _get(server.server_port, "/api/state")[0] == 502


def test_proxy_unreachable_upstream_returns_502() -> None:
    dead = f"http://127.0.0.1:{_free_port()}"
    source = ProxySource(dead, timeout_seconds=1.0)
    with DashboardServer(source, port=0) as server:
        status, headers, body = _get(server.server_port, "/api/state")
        assert status == 502
        assert headers["content-type"] == "application/json"
        assert json.loads(body) == {"error": "upstream_unavailable"}
        status, _, _ = _read_sse_frames(server.server_port, 1)
        assert status == 502
        # Static UI still loads so the client can show RECONNECTING.
        assert _get(server.server_port, "/")[0] == 200


@pytest.mark.parametrize("url", ["", "ftp://x", "localhost:1", "http://"])
def test_proxy_rejects_bad_urls(url: str) -> None:
    with pytest.raises(ValueError):
        ProxySource(url)


def test_cli_parser_requires_mode() -> None:
    parser = build_parser()
    args = parser.parse_args(["--demo"])
    assert args.demo is True
    assert args.port == 18920
    assert args.host == "127.0.0.1"
    with pytest.raises(SystemExit):
        parser.parse_args([])
    with pytest.raises(SystemExit):
        parser.parse_args(["--demo", "--coordinator-url", "http://x"])


# Static asset hygiene


def _static_text(name: str) -> str:
    return (STATIC_DIR / name).read_text(encoding="utf-8")


def test_static_assets_present() -> None:
    for name in ("index.html", "app.js", "styles.css"):
        assert (STATIC_DIR / name).is_file()


def test_no_innerhtml_or_dynamic_code_sinks() -> None:
    js = _static_text("app.js")
    for sink in (
        "innerHTML",
        "outerHTML",
        "insertAdjacentHTML",
        "document.write",
        "eval(",
        "new Function",
    ):
        assert sink not in js, sink
    assert "textContent" in js
    html = _static_text("index.html")
    assert "<script>" not in html
    assert " on" + "click=" not in html


def test_no_external_urls_in_static_assets() -> None:
    allowed = {"http://www.w3.org/2000/svg"}
    url = re.compile(r"(?:https?:)?//[A-Za-z0-9.-]+\.[A-Za-z]{2,}[^\s\"')]*")
    for name in ("index.html", "app.js", "styles.css"):
        text = _static_text(name)
        found = {m.group(0) for m in url.finditer(text)} - allowed
        assert not found, (name, found)
        assert "@import" not in text
        assert "cdn" not in text.lower()


def test_no_em_dashes_in_dashboard_sources() -> None:
    package = STATIC_DIR.parent
    for path in [*package.glob("*.py"), *STATIC_DIR.iterdir()]:
        assert "\u2014" not in path.read_text(encoding="utf-8"), path.name


def test_app_js_syntax_with_node() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    proc = subprocess.run(
        [node, "--check", str(STATIC_DIR / "app.js")],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr


# Hardening follow-ups from the PR #10 post-merge review

UpstreamHandle = Callable[[BaseHTTPRequestHandler, threading.Event], None]


class _ScriptedUpstream:
    """HTTP server whose GET handler is a test-supplied callable; records every path hit."""

    def __init__(self, handle: UpstreamHandle) -> None:
        self.hits: list[str] = []
        self.done = threading.Event()
        upstream = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                upstream.hits.append(self.path)
                try:
                    handle(self, upstream.done)
                except OSError:
                    return

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def __enter__(self) -> _ScriptedUpstream:
        self.thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.done.set()
        self.httpd.shutdown()
        self.httpd.server_close()


def _sse_headers(handler: BaseHTTPRequestHandler) -> None:
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
    handler.send_header("Connection", "close")
    handler.end_headers()
    handler.wfile.flush()


def _json_ok(handler: BaseHTTPRequestHandler, done: threading.Event) -> None:
    body = b"{}"
    handler.send_response(200)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


@pytest.mark.parametrize("code", [301, 302, 303, 307, 308])
def test_proxy_refuses_upstream_redirects(code: int) -> None:
    with _ScriptedUpstream(_json_ok) as target:

        def redirect(handler: BaseHTTPRequestHandler, done: threading.Event) -> None:
            handler.send_response(code)
            handler.send_header("Location", target.url + handler.path)
            handler.send_header("Content-Length", "0")
            handler.end_headers()

        with _ScriptedUpstream(redirect) as upstream:
            source = ProxySource(upstream.url, timeout_seconds=2.0)
            with pytest.raises(UpstreamError):
                source.state_bytes()
            with pytest.raises(UpstreamError):
                list(source.event_frames(threading.Event()))
            with DashboardServer(source, port=0) as server:
                assert _get(server.server_port, "/api/state")[0] == 502
                assert _read_sse_frames(server.server_port, 1)[0] == 502
            assert upstream.hits == ["/api/state", "/api/events"] * 2
        assert target.hits == []


def test_proxy_ignores_environment_proxies(monkeypatch: pytest.MonkeyPatch) -> None:
    dead = f"http://127.0.0.1:{_free_port()}"
    with _ScriptedUpstream(_json_ok) as upstream:
        for var in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "all_proxy"):
            monkeypatch.setenv(var, dead)
        for var in ("no_proxy", "NO_PROXY"):
            monkeypatch.delenv(var, raising=False)
        assert ProxySource(upstream.url).state_bytes() == b"{}"
        assert upstream.hits == ["/api/state"]


def test_inbound_socket_timeout_closes_stalled_request() -> None:
    source = DemoSource(ClusterSimulator(seed=3), auto_tick=False)
    with DashboardServer(source, port=0, client_socket_timeout_seconds=0.3) as server:
        with socket.create_connection(("127.0.0.1", server.server_port), timeout=5) as sock:
            sock.sendall(b"GET /healthz HTTP/1.1\r\nHost: x\r\n")
            started = time.monotonic()
            assert sock.recv(4096) == b""
            assert time.monotonic() - started < 3.0
        # The server keeps serving after dropping the stalled client.
        assert _get(server.server_port, "/healthz")[0] == 200


def test_client_socket_timeout_default_and_validation() -> None:
    source = DemoSource(ClusterSimulator(seed=3), auto_tick=False)
    with DashboardServer(source, port=0) as server:
        assert server.client_socket_timeout_seconds == CLIENT_SOCKET_TIMEOUT_SECONDS == 15.0
        assert server.max_sse_subscribers == MAX_SSE_SUBSCRIBERS
    with pytest.raises(ValueError):
        DashboardServer(source, port=0, client_socket_timeout_seconds=0).start()
    with pytest.raises(ValueError):
        DashboardServer(source, port=0, max_sse_subscribers=0).start()


def _open_sse(port: int) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request("GET", "/api/events")
    resp = conn.getresponse()
    return conn, resp


def test_sse_subscriber_cap_returns_503_and_releases_slot() -> None:
    source = DemoSource(ClusterSimulator(seed=3), auto_tick=False)
    with DashboardServer(source, port=0, max_sse_subscribers=1) as server:
        port = server.server_port
        conn, resp = _open_sse(port)
        assert resp.status == 200
        assert resp.fp.readline().startswith(b"event: state")

        status, headers, body = _get(port, "/api/events")
        assert status == 503
        assert headers["content-type"] == "application/json"
        assert json.loads(body) == {"error": "too_many_subscribers"}
        # Non-SSE routes are unaffected by the cap.
        assert _get(port, "/api/state")[0] == 200
        resp.close()
        conn.close()

        # The slot frees once the handler notices the closed client on a write.
        reopened = 0
        for _ in range(100):
            source.advance(1.0)
            again, again_resp = _open_sse(port)
            reopened = again_resp.status
            again_resp.close()
            again.close()
            if reopened == 200:
                break
            time.sleep(0.05)
        assert reopened == 200


def test_proxy_sse_cumulative_frame_bytes_bound() -> None:
    # Every line is below the limit; only the cumulative frame size exceeds it.
    def drip(handler: BaseHTTPRequestHandler, done: threading.Event) -> None:
        _sse_headers(handler)
        for _ in range(8):
            handler.wfile.write(b"data: " + b"x" * 13 + b"\n")
        handler.wfile.flush()
        done.wait(10)

    with _ScriptedUpstream(drip) as upstream:
        source = ProxySource(upstream.url, max_sse_frame_bytes=64, stream_idle_timeout_seconds=10)
        started = time.monotonic()
        assert list(source.event_frames(threading.Event())) == []
        assert time.monotonic() - started < 3.0


def test_proxy_sse_partial_line_bytes_bound() -> None:
    def partial(handler: BaseHTTPRequestHandler, done: threading.Event) -> None:
        _sse_headers(handler)
        handler.wfile.write(b"event: state\n" + b"data: " + b"x" * 80)
        handler.wfile.flush()
        done.wait(10)

    with _ScriptedUpstream(partial) as upstream:
        source = ProxySource(upstream.url, max_sse_frame_bytes=64, stream_idle_timeout_seconds=10)
        started = time.monotonic()
        assert list(source.event_frames(threading.Event())) == []
        assert time.monotonic() - started < 3.0


def test_proxy_sse_frame_within_bound_passes() -> None:
    def ok(handler: BaseHTTPRequestHandler, done: threading.Event) -> None:
        _sse_headers(handler)
        handler.wfile.write(b"event: state\ndata: {}\n\n")

    with _ScriptedUpstream(ok) as upstream:
        source = ProxySource(upstream.url, max_sse_frame_bytes=64)
        assert list(source.event_frames(threading.Event())) == [b"event: state\ndata: {}\n\n"]


@pytest.mark.parametrize("chunk", [b"data: x\n", b"x"])
def test_proxy_sse_slow_drip_frame_time_bound(chunk: bytes) -> None:
    # Bytes keep arriving faster than the idle timeout, but the frame never completes.
    def drip(handler: BaseHTTPRequestHandler, done: threading.Event) -> None:
        _sse_headers(handler)
        handler.wfile.write(b"event: state\n")
        handler.wfile.flush()
        while not done.wait(0.05):
            handler.wfile.write(chunk)
            handler.wfile.flush()

    with _ScriptedUpstream(drip) as upstream:
        source = ProxySource(
            upstream.url, max_sse_frame_seconds=0.5, stream_idle_timeout_seconds=10
        )
        started = time.monotonic()
        assert list(source.event_frames(threading.Event())) == []
        elapsed = time.monotonic() - started
        assert 0.4 < elapsed < 3.0


def test_proxy_sse_frame_timer_resets_per_frame() -> None:
    # Several slow frames, each finishing inside the budget, all pass through.
    def frames(handler: BaseHTTPRequestHandler, done: threading.Event) -> None:
        _sse_headers(handler)
        for _ in range(3):
            handler.wfile.write(b"event: state\n")
            handler.wfile.flush()
            time.sleep(0.25)
            handler.wfile.write(b"data: {}\n\n")
            handler.wfile.flush()

    with _ScriptedUpstream(frames) as upstream:
        source = ProxySource(upstream.url, max_sse_frame_seconds=0.6)
        assert list(source.event_frames(threading.Event())) == [b"event: state\ndata: {}\n\n"] * 3


def test_proxy_sse_comment_keepalive_becomes_ping() -> None:
    def comments(handler: BaseHTTPRequestHandler, done: threading.Event) -> None:
        _sse_headers(handler)
        handler.wfile.write(b"event: state\ndata: {}\n\n: keepalive\n\n")

    with _ScriptedUpstream(comments) as upstream:
        eager = ProxySource(upstream.url, keepalive_seconds=0)
        assert list(eager.event_frames(threading.Event())) == [
            b"event: state\ndata: {}\n\n",
            PING_FRAME,
        ]
        throttled = ProxySource(upstream.url, keepalive_seconds=60)
        assert list(throttled.event_frames(threading.Event())) == [b"event: state\ndata: {}\n\n"]
    assert PING_FRAME == b"event: ping\ndata: {}\n\n"


@pytest.mark.parametrize(
    "url",
    [
        "http://user:secret@coordinator:8080",
        "http://user@coordinator:8080",
        "https://:secret@coordinator",
        "http://coordinator:8080/?token=abc",
        "http://coordinator:8080?",
        "http://coordinator:8080/#frag",
        "http://coordinator:8080#",
        "http://coordinator:99999",
        "http://:8080",
    ],
)
def test_proxy_rejects_credentials_query_fragment(url: str) -> None:
    with pytest.raises(ValueError):
        ProxySource(url)


def test_proxy_accepts_plain_base_url() -> None:
    assert ProxySource(" https://coordinator.example:8443/base/ ").base_url == (
        "https://coordinator.example:8443/base"
    )


def test_app_js_frontend_followups() -> None:
    js = _static_text("app.js")
    # No literal NaN rendering and no hardcoded minus prefix on deltas.
    assert "String(num(current.best_metric, NaN))" not in js
    assert '"-" + p.delta' not in js
    # Idle streams stay healthy: the client listens for server pings.
    assert 'addEventListener("ping"' in js
    stale = re.search(r"const STALE_MS = (\d+);", js)
    assert stale is not None
    assert int(stale.group(1)) > 2 * KEEPALIVE_SECONDS * 1000


def _node_eval(script: str) -> str:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    proc = subprocess.run(
        [node, "-e", script],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def test_app_js_metric_and_delta_formatting_with_node() -> None:
    # Pull the pure formatting helpers out of app.js and exercise them in node.
    js = _static_text("app.js")
    names = ("num", "str", "fmtFixed", "fmtMetric", "fmtSigned", "signedChange")
    helpers: list[str] = []
    for name in names:
        match = re.search(rf"\n  function {name}\(.*?\n  }}\n", js, re.S)
        assert match is not None, name
        helpers.append(match.group(0))
    cases = [
        "fmtMetric(null)",
        "fmtMetric('x')",
        "fmtMetric(NaN)",
        "fmtMetric(1.25)",
        "fmtSigned(signedChange(NaN, 0.5, 'minimize'), 3)",
        "fmtSigned(signedChange(NaN, 0.5, 'maximize'), 3)",
        "fmtSigned(signedChange(NaN, 0, 'minimize'), 3)",
        "fmtSigned(signedChange(-0.25, 0.25, ''), 3)",
        "fmtSigned(signedChange(0.25, 0.25, ''), 3)",
        "fmtSigned(signedChange(0, 0, ''), 3)",
        "fmtSigned(signedChange(NaN, 0.5, ''), 3)",
        "fmtSigned(-0.0001, 3)",
    ]
    script = "".join(helpers) + "console.log(JSON.stringify([" + ",".join(cases) + "]));"
    assert json.loads(_node_eval(script)) == [
        "-",
        "-",
        "-",
        "1.25",
        "-0.500",
        "+0.500",
        "0.000",
        "-0.250",
        "+0.250",
        "0.000",
        "-",
        "0.000",
    ]
