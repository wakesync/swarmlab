"""Authenticated loopback replay, preemption in flight, and transport truncation."""

from __future__ import annotations

import http.client
import json
import socket
import threading
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from swarmlab.cluster.config import InferenceGatewayConfig
from swarmlab.cluster.inference_gateway import InferenceGatewayServer

KEY = "a" * 64
OK = b'{"choices":[{"message":{"role":"assistant","content":"42"},"finish_reason":"stop"}],"usage":{"total_tokens":8}}'


class Backend:
    def __init__(self) -> None:
        self.calls = 0
        self.status = 200
        self.body = OK
        self.extra_length = 0
        self.started = threading.Event()
        self.ready = threading.Event()
        self.ready.set()
        self.drop = False

    @contextmanager
    def serve(self) -> Generator[str]:
        backend = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                backend.calls += 1
                backend.started.set()
                backend.ready.wait(4)
                if backend.drop:
                    self.connection.shutdown(socket.SHUT_RDWR)
                    return
                self.send_response(backend.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(backend.body) + backend.extra_length))
                self.end_headers()
                self.wfile.write(backend.body)

            def log_message(self, format: str, *args: object) -> None:
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()
            server.server_close()


def request(
    g: InferenceGatewayServer,
    *,
    key: str = KEY,
    header: str = "X-SwarmLab-Turn-Key",
    slot: str = "one",
    body: bytes = b'{"messages":[]}',
) -> tuple[int, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", g.server_port, timeout=6)
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=body,
            headers={
                "Authorization": "Bearer " + g.slot_token(slot),
                header: key,
                "Content-Type": "application/json",
            },
        )
        r = conn.getresponse()
        return r.status, r.read()
    finally:
        conn.close()


def gateway(url: str) -> InferenceGatewayServer:
    return InferenceGatewayServer(
        InferenceGatewayConfig(upstream_base_url=url, bind_port=0, allowed_slot_ids=("one", "two")),
        upstream_api_key="dummy-proxy-key",
    )


def test_replay_isolation_and_collisions() -> None:
    b = Backend()
    with b.serve() as url, gateway(url) as g:
        assert request(g) == (200, OK)
        stats = g.stats()
        assert request(g, header="Idempotency-Key") == (200, OK)
        assert g.stats().total_requests == stats.total_requests and b.calls == 1
        assert request(g, body=b'{"other":1}')[0] == 409
        assert request(g, key="junk")[0] == 400
        assert request(g, body=b'{"stream":true}')[0] == 400
        assert request(g, slot="two") == (200, OK) and b.calls == 2
        g.issue_slot_token("one")
        assert request(g) == (200, OK) and b.calls == 3


def test_failures_not_cached() -> None:
    b = Backend()
    with b.serve() as url, gateway(url) as g:
        for body, status, extra in (
            (OK, 500, 0),
            (OK, 206, 0),
            (OK.replace(b'"stop"', b'"length"'), 200, 0),
            (b"{", 200, 0),
            (OK, 200, 1),
            (json.dumps({"choices": [{"message": {}, "finish_reason": None}]}).encode(), 200, 0),
        ):
            b.body, b.status, b.extra_length = body, status, extra
            assert request(g)[0] == (500 if status == 500 else 502)
        b.drop = True
        assert request(g)[0] == 502
        b.drop = False
        b.body, b.status, b.extra_length = OK, 200, 0
        assert request(g) == (200, OK) and b.calls == 8
        assert request(g) == (200, OK) and b.calls == 8


@pytest.mark.parametrize("round_key", ["1" * 64, "2" * 64])
def test_preempt_inflight_retry_on_replacement(round_key: str) -> None:
    old, new = Backend(), Backend()
    old.ready.clear()
    with (
        old.serve() as first,
        new.serve() as replacement,
        gateway(first) as g,
        ThreadPoolExecutor(1) as pool,
    ):
        g.add_backend("new", replacement)
        f = pool.submit(request, g, key=round_key)
        assert old.started.wait(3)
        assert request(g, key=round_key)[0] == 425
        assert request(g, key=round_key, body=b'{"changed":1}')[0] == 409
        g.mark_preempting("default")
        old.ready.set()
        assert f.result()[0] == 503
        assert request(g, key=round_key)[0] == 503
        g.mark_ready("new")
        assert request(g, key=round_key) == (200, OK)
        g.drain_backend("new")
        assert request(g, key=round_key) == (200, OK)
        assert old.calls == new.calls == 1
        assert request(g, key="9" * 64)[0] == 503
        for unsafe in (
            "http://169.254.169.254",
            "https://example.org",
            "http://x@127.0.0.1",
            "file:///tmp/x",
            "http://localhost",
        ):
            with pytest.raises(ValueError):
                g.add_backend("bad", unsafe)
