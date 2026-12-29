"""Authenticated loopback replay, preemption in flight, and transport truncation."""

from __future__ import annotations

import http.client
import json
import socket
import threading
import time
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from swarmlab.cluster.config import InferenceGatewayConfig
from swarmlab.cluster.gateway_lease import GatewaySlotPool
from swarmlab.cluster.inference_gateway import InferenceGatewayServer, _GatewayThreadingHTTPServer
from swarmlab.cluster.turn_router import Lease, Reply, RoutingError, TurnRouter

KEY = "a" * 64
OK = b'{"choices":[{"message":{"role":"assistant","content":"42"},"finish_reason":"stop"}],"usage":{"total_tokens":8}}'


class Backend:
    def __init__(self) -> None:
        self.calls = 0
        self.runs: list[str | None] = []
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
                backend.runs.append(self.headers.get("X-SwarmLab-Run-Id"))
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
        thread = threading.Thread(target=server.serve_forever, args=(0.02,))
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


@pytest.mark.parametrize(
    "change",
    [
        "reset",
        "all",
        "bind",
        "unbind",
        "rotate",
        "twice",
        "handoff",
        "restore",
        "same_run",
        "same_token",
    ],
)
def test_fence_before_reservation(change: str, monkeypatch: pytest.MonkeyPatch) -> None:
    b = Backend()
    entered, resume = threading.Event(), threading.Event()
    with b.serve() as url, gateway(url) as g, ThreadPoolExecutor(1) as pool:
        old = GatewaySlotPool(g, run_id="old", slot_prefix="")
        new = GatewaySlotPool(g, run_id="new", slot_prefix="")
        lease = old.acquire("one", "first")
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
        elif change == "twice":
            g.reset_slot_budget("one")
            g.reset_slot_budget("one")
        elif change == "handoff":
            assert old.release(lease)
            lease = new.acquire("one", "second")
        elif change == "same_run":
            g.bind_slot_run("one", "old")
        elif change == "same_token":
            g.issue_slot_token("one", token=lease.token)
        else:
            g.issue_slot_token("one")
            if change == "restore":
                g.issue_slot_token("one", token=lease.token)
        resume.set()
        status, body = pending.result()
        if change in ("same_run", "same_token"):
            assert (status, body) == (200, OK)
            assert b.calls == 1 and b.runs == ["old"]
        else:
            if change in ("rotate", "restore"):
                assert status == 401
            else:
                assert status == 409 and json.loads(body) == {"error": "stale_slot_attempt"}
            assert not b.calls and not g._slots and not g.router._slots
        if change == "handoff":
            assert request(g) == (200, OK)
            assert b.runs == ["new"]
            assert new.release(lease)
        else:
            assert old.release(lease)
        g.reset_slot_budget("one")
        g.bind_slot_run("one", "fresh")
        assert request(g) == (200, OK)
        assert b.calls == 1


def test_preemption_after_reservation_before_send(monkeypatch: pytest.MonkeyPatch) -> None:
    b = Backend()
    with b.serve() as url, gateway(url) as g:
        check = g.router.check_lease

        def preempt(lease: Lease) -> None:
            assert g._slots["one"].tokens_reserved > 0
            g.mark_preempting(lease.name)
            check(lease)

        monkeypatch.setattr(g.router, "check_lease", preempt)
        body = b'{"messages":[]}'
        assert request(g, body=body)[0] == 503
        state = g._slots["one"]
        assert not b.calls
        assert (state.tokens_used, state.tokens_reserved) == ((len(body) + 3) // 4, 0)


def test_explicit_cap_at_budget_edge() -> None:
    b = Backend()
    with b.serve() as url, gateway(url) as g:
        body = b'{"max_tokens":7}'
        g.config = g.config.model_copy(update={"default_token_budget": (len(body) + 3) // 4 + 7})
        assert request(g, body=b'{"max_tokens":8}')[0] == 429
        assert not b.calls
        assert request(g, body=body) == (200, OK)
        assert b.calls == 1


@pytest.mark.parametrize("worker", [False, True])
def test_permit_release_on_base_exception(worker: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    # Run the listener and captured worker synchronously so SystemExit propagates to the test.
    g = gateway("http://127.0.0.1")
    with _GatewayThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler, g) as httpd:
        threads: list[threading.Thread] = []

        def start(thread: threading.Thread) -> None:
            if not worker:
                raise SystemExit
            threads.append(thread)

        def abort(_conn: object, _address: object) -> None:
            raise SystemExit

        monkeypatch.setattr(threading.Thread, "start", start)
        monkeypatch.setattr(httpd, "finish_request", abort)
        with socket.create_connection(("127.0.0.1", httpd.server_port), timeout=2):
            if worker:
                httpd._accept_one()
                assert httpd._handlers == 1
                with pytest.raises(SystemExit):
                    threads[0].run()
            else:
                with pytest.raises(SystemExit):
                    httpd._accept_one()
            assert httpd._handlers == 0


def test_running_gateway_limit_stop_and_late_settlement() -> None:
    b = Backend()
    b.ready.clear()
    with b.serve() as url, ThreadPoolExecutor(1) as pool:
        config = InferenceGatewayConfig(
            upstream_base_url=url, bind_port=0, allowed_slot_ids=("one",)
        )
        with pytest.raises(ValueError):
            InferenceGatewayServer(config, upstream_api_key="synthetic", max_connections=0)
        with pytest.raises(ValueError):
            InferenceGatewayServer(config, upstream_api_key="synthetic", max_connections=True)
        with InferenceGatewayServer(config, upstream_api_key="synthetic", max_connections=1) as g:
            flight = pool.submit(request, g)
            assert b.started.wait(3)
            with socket.create_connection(("127.0.0.1", g.server_port), timeout=2) as excess:
                assert excess.recv(1) == b""
            g.stop()
            assert g.stats().active_requests == 1
            b.ready.set()
            assert flight.result() == (200, OK)
            assert g._slots["one"].tokens_used == 8
            assert g._slots["one"].tokens_reserved == 0


def test_running_gateway_failed_spawn_and_permit_reuse(monkeypatch: pytest.MonkeyPatch) -> None:
    b = Backend()
    with b.serve() as url, gateway(url) as g:
        assert g.max_connections == 256
        g.max_connections = 1
        httpd = g._httpd
        assert httpd is not None
        failed = threading.Event()
        start = threading.Thread.start

        def fail_once(thread: threading.Thread) -> None:
            if threading.current_thread() is g._thread and not failed.is_set():
                failed.set()
                raise RuntimeError("synthetic spawn failure")
            start(thread)

        monkeypatch.setattr(threading.Thread, "start", fail_once)
        with socket.create_connection(("127.0.0.1", g.server_port), timeout=2) as conn:
            assert conn.recv(1) == b""
        assert failed.is_set()
        for _ in range(2):
            assert request(g) == (200, OK)
            deadline = time.monotonic() + 2
            while httpd._handlers and time.monotonic() < deadline:
                time.sleep(0.005)
            assert not httpd._handlers
        assert b.calls == 1


def test_running_gateway_reservation_and_retired_epoch() -> None:
    b = Backend()
    b.ready.clear()
    with b.serve() as url, gateway(url) as g, ThreadPoolExecutor(1) as pool:
        g.config = g.config.model_copy(update={"default_token_budget": 8})
        g.bind_slot_run("one", "first")
        flight = pool.submit(request, g)
        assert b.started.wait(3)
        assert request(g)[0] == 425
        assert request(g, key="b" * 64)[0] == 429
        g.reset_slot_budget("one")
        g.bind_slot_run("one", "second")
        fresh = g.reserve_slot_budget(
            slot_id="one", body=b"{}", requested_deadline=None, requested_budget=None
        )
        b.ready.set()
        assert flight.result() == (200, OK)
        assert request(g) == (200, OK)
        assert b.calls == 1 and b.runs == ["first"]
        assert g._slots["one"].tokens_used == 0
        assert g._slots["one"].tokens_reserved == fresh[1] == 8


def test_running_gateway_paid_retry_and_delivery_loss() -> None:
    b = Backend()
    b.drop = True
    with b.serve() as url, gateway(url) as g:
        status, error = request(g)
        assert status == 502
        state = g._slots["one"]
        estimated = 4 + (len(error) + 3) // 4
        assert state.tokens_used == estimated and not state.tokens_reserved
        b.drop = False
        seen, resume = threading.Event(), threading.Event()

        def sink(_: object) -> None:
            seen.set()
            assert resume.wait(5)

        g._telemetry_sink = sink
        conn = http.client.HTTPConnection("127.0.0.1", g.server_port, timeout=3)
        try:
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=b'{"messages":[]}',
                headers={
                    "Authorization": "Bearer " + g.slot_token("one"),
                    "X-SwarmLab-Turn-Key": KEY,
                    "Content-Type": "application/json",
                },
            )
            assert seen.wait(3)
        finally:
            conn.close()
            resume.set()
        assert request(g) == (200, OK)
        assert b.calls == 2
        assert state.tokens_used == estimated + 8 and not state.tokens_reserved


def test_running_gateway_stop_before_handler_grant(monkeypatch: pytest.MonkeyPatch) -> None:
    b = Backend()
    with b.serve() as url, gateway(url) as g:
        httpd = g._httpd
        assert httpd is not None
        accepted, dispatched = threading.Event(), threading.Event()

        def pause(_conn: object, _address: object) -> bool:
            accepted.set()
            assert httpd._stop_requested.wait(3)
            return True

        def unexpected(conn: socket.socket, _address: object) -> None:
            dispatched.set()
            httpd.shutdown_request(conn)

        monkeypatch.setattr(httpd, "verify_request", pause)
        monkeypatch.setattr(httpd, "process_request", unexpected)
        with socket.create_connection(("127.0.0.1", g.server_port), timeout=3) as conn:
            assert accepted.wait(2)
            g.stop()
            assert conn.recv(1) == b""
        assert not dispatched.is_set() and not httpd._handlers
