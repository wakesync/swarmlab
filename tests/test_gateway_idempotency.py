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
from swarmlab.cluster.turn_router import Reply, RoutingError, TurnRouter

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


def test_billed_oversized_reply_leaves_bounded_tombstone() -> None:
    backend = Backend()
    with backend.serve() as url, gateway(url) as g:
        g.router.slot_bytes = len(OK) - 1
        g.router.slot_tombstones = 1
        assert request(g)[0] == 502
        assert request(g)[0] == 410
        assert request(g, body=b'{"changed":true}')[0] == 409
        assert backend.calls == 1
        assert request(g, key="b" * 64)[0] == 502
        assert request(g, key="b" * 64)[0] == 410
        assert request(g)[0] == 502  # The oldest fingerprint is outside the window.
        assert backend.calls == 3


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


def test_repeated_attestation_does_not_fence_inflight() -> None:
    b = Backend()
    b.ready.clear()
    with b.serve() as url, gateway(url) as g, ThreadPoolExecutor(1) as pool:
        for transition in (g.mark_ready, g.mark_preempting, g.drain_backend):
            with pytest.raises(ValueError, match="unknown backend"):
                transition("missing")
        lease = g.router.lease()
        flight = pool.submit(request, g)
        assert b.started.wait(3)
        g.mark_ready("default")
        assert g.router.lease() == lease
        b.ready.set()
        assert flight.result() == request(g) == (200, OK)
        assert b.calls == 1


def test_per_slot_replay_window_survives_more_than_65536_keys() -> None:
    router = TurnRouter("http://127.0.0.1", frozenset())
    lease = router.lease()
    ok: Reply = (200, {}, OK, None)
    victim = ("quiet", "token", KEY)
    with router.claim(victim, "a"):
        router.finish(lease, victim, ok)
    for i in range(65537):
        key = ("busy", "token", str(i))
        with router.claim(key, "a") as hit:
            assert hit is None
            router.finish(lease, key, ok)
        failed = ("busy", "token", "fail" + str(i))
        with router.claim(failed, "a"):
            router.finish(lease, failed, (500, {}, b"", "upstream_error"))
        with router.claim(failed, "changed") as hit:
            assert hit is None  # No binding survives an unsuccessful claim.
    with router.claim(victim, "a") as hit:
        assert hit == ok
    with router.claim(("quiet", "token", "fresh"), "a") as hit:
        assert hit is None
    expired = ("busy", "token", str(65536 - router.slot_entries))
    for fingerprint, status in (("changed", 409), ("a", 410)):
        with pytest.raises(RoutingError) as error, router.claim(expired, fingerprint):
            pytest.fail("expected a tracked tombstone")
        assert error.value.status == status
    with router.claim(("busy", "token", "0"), "changed") as hit:
        assert hit is None  # Old tombstones age out of the bounded window.


def test_slot_byte_and_pending_limits_are_isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    router = TurnRouter("http://127.0.0.1", frozenset())
    monkeypatch.setattr(router, "slot_bytes", len(OK))
    monkeypatch.setattr(router, "slot_pending", 1)
    monkeypatch.setattr(router, "TOMBSTONE_SECONDS", 0)
    lease = router.lease()
    ok: Reply = (200, {}, OK, None)
    first, second, victim = ("s", "t", "1"), ("s", "t", "2"), ("other", "t", "1")
    with router.claim(first, "a"):
        with pytest.raises(RoutingError, match="turn_pending"), router.claim(second, "a"):
            pytest.fail("expected per-slot pending limit")
        with router.claim(victim, "a"):
            router.finish(lease, victim, ok)
        router.finish(lease, first, ok)
    with router.claim(second, "a"):
        router.finish(lease, second, ok)
    with router.claim(first, "changed") as hit:
        assert hit is None  # Byte-pressure eviction, then tombstone TTL expiration.
    with router.claim(victim, "a") as hit:
        assert hit == ok


@pytest.mark.parametrize("change", ["reset", "all", "bind", "unbind", "rotate"])
def test_fence_before_reservation(change: str, monkeypatch: pytest.MonkeyPatch) -> None:
    b = Backend()
    entered, resume = threading.Event(), threading.Event()
    with b.serve() as url, gateway(url) as g, ThreadPoolExecutor(1) as pool:
        g.bind_slot_run("one", "old")
        allowed = g.is_path_allowed

        def pause(path: str) -> bool:
            entered.set()
            assert resume.wait(5)
            return allowed(path)

        monkeypatch.setattr(g, "is_path_allowed", pause)
        pending = pool.submit(request, g)
        assert entered.wait(3)
        if change == "reset":
            g.reset_slot_budget("one")
        elif change == "all":
            g.reset_all_slot_budgets()
        elif change == "bind":
            g.bind_slot_run("one", "new")
        elif change == "unbind":
            g.unbind_slot_run("one")
        else:
            g.issue_slot_token("one")
        resume.set()
        assert pending.result()[0] == (401 if change == "rotate" else 409)
        assert not b.calls and not g._slots and not g.router._slots
        g.reset_slot_budget("one")
        g.bind_slot_run("one", "fresh")
        assert request(g) == (200, OK)
        assert b.calls == 1
