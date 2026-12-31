"""Rendezvous routing, backend retirement and the host-only gateway control plane."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import socket
import stat
import threading
import time
from collections import Counter
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import quote

import pytest
from hypothesis import given
from hypothesis import strategies as st

from swarmlab.cluster import gateway_control
from swarmlab.cluster.config import InferenceGatewayConfig
from swarmlab.cluster.gateway_control import (
    MAX_CONTROL_BODY_BYTES,
    GatewayControlConfig,
    GatewayControlServer,
)
from swarmlab.cluster.inference_gateway import InferenceGatewayServer, derive_prefix_hash
from swarmlab.cluster.turn_router import Reply, RoutingError, TurnRouter, route
from test_gateway_idempotency import KEY, OK, Backend, request

TOKEN = "synthetic-control-token-0001"
BACKENDS = "/control/v1/backends"
KEYS = [f"slot-{i}" for i in range(500)]
REPLY: Reply = (200, {}, OK, None)


def pool(count: int = 5) -> TurnRouter:
    router = TurnRouter("http://127.0.0.1:1", frozenset())
    for i in range(1, count):
        router.add_backend(f"pod-{i}", f"http://127.0.0.1:{i + 1}")
        router.transition(f"pod-{i}", True)
    return router


def owners(router: TurnRouter) -> dict[str, str]:
    return {key: router.lease(key).name for key in KEYS}


# Routing


def test_unkeyed_lease_keeps_insertion_order() -> None:
    router = pool()
    assert router.lease().name == "default"
    router.transition("default", False)
    assert router.lease().name == "pod-1"


def test_route_is_deterministic_and_spread() -> None:
    before = owners(pool())
    assert before == owners(pool())
    shares = Counter(before.values())
    assert len(shares) == 5 and all(60 <= count <= 140 for count in shares.values())
    names = ["default", "pod-1", "pod-2"]
    for key in KEYS:
        assert route(names, (key, None)) == route(reversed(names), (key, None))
    # Pinned so that a changed encoding, which would cool every cache, is noticed.
    framed = [json.dumps(["swarmlab-backend-route/v1", "slot-0", None, n]).encode() for n in names]
    digests = [hashlib.sha256(row).digest() for row in framed]
    assert route(names, ("slot-0", None)) == names[digests.index(max(digests))]


@pytest.mark.parametrize("operation", ["drain", "retire"])
def test_only_keys_of_the_lost_backend_move(operation: str) -> None:
    before = owners(pool())
    stable: list[float] = []
    for lost in sorted(set(before.values())):
        router = pool()
        if operation == "retire" and lost != "default":
            assert router.retire_backend(lost) is True
        else:
            router.transition(lost, False)
        after = owners(router)
        moved = {key for key in KEYS if before[key] != after[key]}
        assert moved == {key for key in KEYS if before[key] == lost}
        stable.append(1 - len(moved) / len(KEYS))
        if lost not in router.backends:
            router.add_backend(lost, "http://127.0.0.1:9")
        router.transition(lost, True)
        assert owners(router) == before
    # The five shares sum to one, so 80% is the exact mean. One share can exceed 20%.
    assert len(stable) == 5 and min(stable) >= 0.75
    assert abs(sum(stable) / 5 - 0.8) < 1e-12


def test_added_backend_only_takes_keys_for_itself() -> None:
    router = pool()
    before = owners(router)
    router.add_backend("pod-new", "http://127.0.0.1:9")
    assert owners(router) == before  # Not ready yet.
    router.transition("pod-new", True)
    after = owners(router)
    moved = [key for key in KEYS if before[key] != after[key]]
    assert moved and {after[key] for key in moved} == {"pod-new"}
    assert len(moved) <= len(KEYS) * 0.25


@given(st.sets(st.text(min_size=1), min_size=2), st.text(), st.text())
def test_removing_a_losing_name_never_changes_the_route(
    names: set[str], session: str, prefix: str
) -> None:
    winner = route(names, (session, prefix))
    assert winner in names
    for loser in names - {winner}:
        assert route(names - {loser}, (session, prefix)) == winner


def test_routing_keys_are_validated_and_not_conflated() -> None:
    router = pool()
    digest = "ab" * 32
    assert router.lease(prefix_hash=digest.upper()) == router.lease(prefix_hash=digest)
    names = [f"n{i}" for i in range(64)]
    routes = {route(names, key) for key in ((digest, None), (None, digest), (digest, digest))}
    assert len(routes) == 3
    for bad in ("", "a\nb", "x" * 257):
        with pytest.raises(ValueError, match="session_key"):
            router.lease(bad)
    for bad in ("", "ab", "g" * 64, digest + "\n"):
        with pytest.raises(ValueError, match="prefix_hash"):
            router.lease("slot", prefix_hash=bad)


def test_prefix_hash_covers_the_leading_messages_canonically() -> None:
    def digest(*messages: object) -> str | None:
        return derive_prefix_hash(json.dumps({"messages": messages}).encode())

    system, user = {"role": "system", "content": "s"}, {"role": "user", "content": "u"}
    base = digest(system, user)
    assert base is not None and len(base) == 64
    assert base == digest(system, user, {"role": "assistant", "content": "later"})
    assert base == digest({"content": "s", "role": "system"}, user)
    assert base != digest(system, {"role": "user", "content": "other"})
    assert base != digest(system)
    for body in (
        b"",
        b"[]",
        b"{",
        b"\xff",
        b'{"messages":[]}',
        b'{"messages":"x"}',
        b'{"messages":[NaN]}',
        b"[" * 100_000,
    ):
        assert derive_prefix_hash(body) is None


@pytest.mark.parametrize(
    "messages",
    [
        [None],
        [123],
        ["hello"],
        [[]],
        [{}],
        [{"content": "no role"}],
        [{"role": None}],
        [{"role": 123}],
        [{"role": ""}],
        [{"role": "system", "content": "ok"}, "bad"],
        [{"role": "user", "content": "ok"}, {"role": ""}],
    ],
)
def test_malformed_messages_have_no_prefix_hash(messages: list[object]) -> None:
    assert derive_prefix_hash(json.dumps({"messages": messages}).encode()) is None


@given(st.lists(st.sampled_from(["system", "user", "assistant", "tool"]), min_size=1, max_size=6))
def test_appending_messages_keeps_the_prefix_hash(roles: list[str]) -> None:
    messages = [{"role": role, "content": str(i)} for i, role in enumerate(roles)]
    hashes = [
        derive_prefix_hash(json.dumps({"messages": messages[:end]}).encode())
        for end in range(1, len(messages) + 1)
    ]
    assert None not in hashes
    # Only a lone message that is not from the user can still change the hash.
    assert len(set(hashes if roles[0] == "user" else hashes[1:])) <= 1


@pytest.mark.parametrize("suffix", ["?", "#", "?#", "/", "?x=1", "#x"])
def test_origins_with_anything_after_the_port_are_refused(suffix: str) -> None:
    origin = "http://127.0.0.1:2" + suffix
    router = TurnRouter("http://127.0.0.1:1", frozenset({origin}))
    with pytest.raises(ValueError, match="invalid backend origin"):
        router.add_backend("pod", origin)
    assert list(router.backends) == ["default"]


@pytest.mark.parametrize(
    "origin",
    [
        " http://127.0.0.1:8000",
        "http://127.0.0.1:8000 ",
        "http://127.0.0.1 :8000",
        "\thttp://127.0.0.1:8000",
        "http://127.0.0.1:8000\n",
    ],
)
def test_origins_with_whitespace_are_refused(origin: str) -> None:
    router = TurnRouter("http://127.0.0.1:1", frozenset({origin}))
    with pytest.raises(ValueError, match="invalid backend origin"):
        router.add_backend("pod", origin)
    assert list(router.backends) == ["default"]


# Retirement


def test_retire_refuses_default_and_unknown() -> None:
    router = pool(2)
    with pytest.raises(ValueError, match="reserved"):
        router.retire_backend("default")
    with pytest.raises(ValueError, match="unknown backend"):
        router.retire_backend("missing")
    router.transition("default", False)
    router.retire_backend("pod-1")
    for key in (None, "slot"):
        with pytest.raises(RoutingError, match="no_ready_backend") as error:
            router.lease(key)
        assert error.value.status == 503


def test_retired_lease_stays_fenced_when_the_name_returns() -> None:
    router = pool(2)
    router.transition("default", False)
    old = router.lease()
    for cycle in range(4):
        # Retire both ready and drained backends.
        if cycle % 2:
            router.transition("pod-1", False)
        router.retire_backend("pod-1")
        router.add_backend("pod-1", old.origin)
        for _ in range(2):
            with pytest.raises(RoutingError, match="backend_preempted"):
                router.check_lease(old)
            with router.claim(("s", "t", KEY), "body") as hit:
                assert hit is None
                with pytest.raises(RoutingError, match="backend_preempted"):
                    router.finish(old, ("s", "t", KEY), REPLY)
            router.transition("pod-1", True)
        fresh = router.lease()
        assert fresh.generation > old.generation
        old = fresh


def test_snapshot_order_and_no_url_credentials() -> None:
    router = TurnRouter("https://user:hidden@example.org:8443/v1?key=hidden", frozenset())
    router.add_backend("a", "http://127.0.0.1:2")
    snapshot = router.backend_snapshot()
    assert snapshot == [
        {
            "name": "default",
            "origin": "https://example.org:8443",
            "ready": True,
            "generation": 0,
        },
        {"name": "a", "origin": "http://127.0.0.1:2", "ready": False, "generation": 0},
    ]
    snapshot[0]["ready"] = False
    assert router.backend_snapshot()[0]["ready"] is True


# Control plane


class UnixConnection(http.client.HTTPConnection):
    def __init__(self, path: Path) -> None:
        super().__init__("localhost", timeout=5)
        self.path = path

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(5)
        self.sock.connect(str(self.path))


def connect(control: GatewayControlServer) -> http.client.HTTPConnection:
    if control.config.unix_socket is not None:
        return UnixConnection(control.config.unix_socket)
    assert control.config.host is not None and control.port is not None
    return http.client.HTTPConnection(control.config.host, control.port, timeout=5)


def raw_call(
    control: GatewayControlServer,
    method: str,
    path: str,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, bytes, str]:
    conn = connect(control)
    try:
        if headers is None:
            headers = {"Authorization": f"Bearer {TOKEN}"}
        conn.request(method, path, body=body, headers=headers)
        response = conn.getresponse()
        data = response.read()
        return response.status, data, str(response.headers)
    finally:
        conn.close()


def call(
    control: GatewayControlServer, method: str, path: str, payload: object = None
) -> tuple[int, dict[str, object]]:
    body = None if payload is None else json.dumps(payload).encode()
    status, data, _ = raw_call(control, method, path, body)
    return status, json.loads(data)


def control_config(kind: str, tmp_path: Path) -> GatewayControlConfig:
    if kind == "unix":
        return GatewayControlConfig(TOKEN, unix_socket=tmp_path / "control.sock")
    return GatewayControlConfig(TOKEN, host="127.0.0.1")


@contextmanager
def serving(
    url: str, config: GatewayControlConfig, allowed: frozenset[str] = frozenset()
) -> Generator[tuple[InferenceGatewayServer, GatewayControlServer]]:
    gateway = InferenceGatewayServer(
        InferenceGatewayConfig(upstream_base_url=url, bind_port=0, allowed_slot_ids=("one", "two")),
        upstream_api_key="dummy-proxy-key",
        allowlisted_backend_origins=allowed,
        control_config=config,
    )
    with gateway:
        assert gateway.control_server is not None
        yield gateway, gateway.control_server


@pytest.fixture
def control(tmp_path: Path) -> Generator[GatewayControlServer]:
    with GatewayControlServer(pool(1), control_config("tcp", tmp_path)) as server:
        yield server


@pytest.mark.parametrize("system", [[], [{"role": "system", "content": "shared"}]])
def test_growing_conversations_keep_their_backend(
    system: list[dict[str, str]], tmp_path: Path
) -> None:
    first, second = Backend(), Backend()
    with (
        first.serve() as a,
        second.serve() as b,
        serving(a, control_config("tcp", tmp_path)) as (gateway, _),
    ):
        gateway.add_backend("pod", b)
        gateway.mark_ready("pod")
        backends = {"default": first, "pod": second}
        served: Counter[str] = Counter()
        seen: list[tuple[str | None, str | None]] = []
        lease = gateway.router.lease

        def spy(session_key: str | None = None, *, prefix_hash: str | None = None):
            seen.append((session_key, prefix_hash))
            return lease(session_key, prefix_hash=prefix_hash)

        gateway.router.lease = spy
        for i in range(24):
            messages = [*system, {"role": "user", "content": str(i)}]
            opening = json.dumps({"messages": messages}).encode()
            before = {name: backend.calls for name, backend in backends.items()}
            for turn in range(3):
                body = json.dumps({"messages": messages}).encode()
                assert request(gateway, key=f"{3 * i + turn:064x}", body=body)[0] == 200
                messages += [
                    {"role": "assistant", "content": f"answer {turn}"},
                    {"role": "user", "content": f"question {turn}"},
                ]
            assert len(set(seen[-3:])) == 1
            session, prefix = seen[-1]
            assert session is not None and session.startswith("slot-one-")
            assert prefix is not None and prefix == derive_prefix_hash(opening)
            expected = route(backends, (session, prefix))
            assert expected is not None
            assert backends[expected].calls == before[expected] + 3
            served[expected] += 1
        assert set(served) == {"default", "pod"}
        assert first.calls + second.calls == 72


@pytest.mark.parametrize("kind", ["tcp", "unix"])
def test_pool_changes_keep_replayable_turns(kind: str, tmp_path: Path) -> None:
    old, new = Backend(), Backend()
    with (
        old.serve() as a,
        new.serve() as b,
        serving(a, control_config(kind, tmp_path)) as (gateway, control),
    ):
        port = gateway.server_port
        assert request(gateway) == (200, OK)
        pod = {"name": "pod", "origin": b, "ready": False, "generation": 0}
        assert call(control, "POST", BACKENDS, {"name": "pod", "origin": b}) == (
            201,
            {"backend": pod},
        )
        assert call(control, "POST", f"{BACKENDS}/default/drain")[0] == 200
        assert request(gateway, key="b" * 64)[0] == 503
        ready = {**pod, "ready": True, "generation": 1}
        for _ in range(2):  # Repeated promotion is idempotent.
            assert call(control, "POST", f"{BACKENDS}/pod/ready", {}) == (200, {"backend": ready})
        assert request(gateway, key="b" * 64) == (200, OK)
        assert call(control, "GET", BACKENDS) == (
            200,
            {"backends": gateway.router.backend_snapshot()},
        )
        assert call(control, "POST", f"{BACKENDS}/pod/drain") == (
            200,
            {"backend": {**pod, "generation": 2}},
        )
        assert call(control, "POST", f"{BACKENDS}/pod/retire") == (
            200,
            {"backend": {"name": "pod", "retired": True}},
        )
        assert call(control, "POST", f"{BACKENDS}/pod/retire")[0] == 404
        # Both backends are gone, yet completed turns replay without an upstream call.
        assert request(gateway) == request(gateway, key="b" * 64) == (200, OK)
        assert request(gateway, key="c" * 64)[0] == 503
        assert (old.calls, new.calls, gateway.server_port) == (1, 1, port)
        assert TOKEN not in repr(gateway.telemetry_events()) + repr(gateway) + repr(control.config)


@pytest.mark.parametrize("action", ["drain", "retire"])
def test_losing_a_backend_in_flight_publishes_nothing(action: str, tmp_path: Path) -> None:
    old, new = Backend(), Backend()
    new.ready.clear()
    with (
        old.serve() as a,
        new.serve() as b,
        serving(a, control_config("tcp", tmp_path)) as (gateway, control),
        ThreadPoolExecutor(1) as executor,
    ):
        call(control, "POST", BACKENDS, {"name": "pod", "origin": b})
        call(control, "POST", f"{BACKENDS}/pod/ready")
        call(control, "POST", f"{BACKENDS}/default/drain")
        flight = executor.submit(request, gateway)
        assert new.started.wait(3)
        assert call(control, "POST", f"{BACKENDS}/pod/{action}")[0] == 200
        if action == "retire":  # Even a returning name must not adopt the old lease.
            assert call(control, "POST", BACKENDS, {"name": "pod", "origin": b})[0] == 201
            assert call(control, "POST", f"{BACKENDS}/pod/ready")[0] == 200
        new.ready.set()
        status, body = flight.result()
        assert (status, json.loads(body)) == (503, {"error": "backend_preempted"})
        if action == "retire":
            assert call(control, "POST", f"{BACKENDS}/pod/drain")[0] == 200
        call(control, "POST", f"{BACKENDS}/default/ready")
        assert request(gateway) == request(gateway) == (200, OK)
        assert (old.calls, new.calls) == (1, 1)


def test_guest_listener_never_serves_control_paths(tmp_path: Path) -> None:
    backend = Backend()
    with backend.serve() as url, serving(url, control_config("tcp", tmp_path)) as (gateway, _):
        for token in (TOKEN, gateway.slot_token("one")):
            for method in ("GET", "POST", "PUT"):
                for path in (
                    BACKENDS,
                    "/v1/../control/v1/backends",
                    "/%63ontrol/v1/backends",
                    f"{BACKENDS}/default/drain",
                ):
                    conn = http.client.HTTPConnection("127.0.0.1", gateway.server_port, timeout=5)
                    try:
                        conn.request(method, path, headers={"Authorization": f"Bearer {token}"})
                        response = conn.getresponse()
                        assert response.status == 404
                        assert b"127.0.0.1" not in response.read()
                    finally:
                        conn.close()
        assert not backend.calls
        assert gateway.router.backend_snapshot()[0]["ready"] is True


def test_control_is_off_by_default() -> None:
    gateway = InferenceGatewayServer(
        InferenceGatewayConfig(upstream_base_url="http://127.0.0.1:1", bind_port=0),
        upstream_api_key="dummy-proxy-key",
    )
    assert gateway.control_server is None


@pytest.mark.parametrize(
    "host",
    ["0.0.0.0", "::", "10.77.0.1", "192.168.1.2", "localhost", "127.0.0.2", "", "example.org"],
)
def test_non_loopback_hosts_are_refused(host: str) -> None:
    with pytest.raises(ValueError, match="control host"):
        GatewayControlConfig(TOKEN, host=host)


@pytest.mark.parametrize("token", ["", " " * 30, "short", TOKEN + "\n", "é" * 30, "x" * 513])
def test_weak_tokens_are_refused_without_echo(token: str) -> None:
    with pytest.raises(ValueError, match="control_token needs") as error:
        GatewayControlConfig(token, host="127.0.0.1")
    assert not token.strip() or token not in str(error.value)


def test_invalid_listener_settings(tmp_path: Path) -> None:
    path = tmp_path / "c.sock"
    for build in (
        lambda: GatewayControlConfig(TOKEN),
        lambda: GatewayControlConfig(TOKEN, host="::1", unix_socket=path),
        lambda: GatewayControlConfig(TOKEN, unix_socket=path, port=1),
        lambda: GatewayControlConfig(TOKEN, host="::1", port=65536),
        lambda: GatewayControlConfig(TOKEN, host="::1", port=True),
        lambda: GatewayControlConfig(TOKEN, unix_socket=Path("c.sock")),
        lambda: GatewayControlConfig(TOKEN, unix_socket=tmp_path / ".." / "c.sock"),
        lambda: GatewayControlConfig(TOKEN, unix_socket=Path("/" + "x" * 107)),
        lambda: GatewayControlConfig(TOKEN, unix_socket=tmp_path / "vsock.sock_18900"),
        lambda: GatewayControlConfig(TOKEN, host="::1", max_connections=0),
        lambda: GatewayControlConfig(TOKEN, host="::1", request_timeout_seconds=float("nan")),
    ):
        with pytest.raises(ValueError):
            build()


def test_control_token_must_be_separate_from_other_credentials() -> None:
    config = InferenceGatewayConfig(upstream_base_url="http://127.0.0.1:1", bind_port=0)
    control = GatewayControlConfig(TOKEN, host="127.0.0.1")
    with pytest.raises(ValueError, match="upstream key"):
        InferenceGatewayServer(config, upstream_api_key=TOKEN, control_config=control)
    shared = config.model_copy(update={"slot_tokens": {"one": TOKEN}})
    with pytest.raises(ValueError, match="control token") as error:
        InferenceGatewayServer(shared, upstream_api_key="dummy", control_config=control)
    assert TOKEN not in str(error.value)
    gateway = InferenceGatewayServer(config, upstream_api_key="dummy", control_config=control)
    assert TOKEN not in gateway.scrub_secret(f"x {TOKEN}")
    assert TOKEN.encode() not in gateway.scrub_bytes(f"x {TOKEN}".encode())


@pytest.mark.parametrize(
    ("upstream", "token"),
    [
        ("inner/key", "synthetic+inner/key+control-tail"),
        ("upstream+synthetic/inner/control-token+tail", "synthetic/inner/control-token"),
        # The encoded token contains the upstream key.
        ("synthetic%2Fcontrol%2Ftoken", "synthetic/control/token/+"),
    ],
)
def test_nested_secrets_are_scrubbed_whole(upstream: str, token: str) -> None:
    gateway = InferenceGatewayServer(
        InferenceGatewayConfig(upstream_base_url="http://127.0.0.1:1", bind_port=0),
        upstream_api_key=upstream,
        control_config=GatewayControlConfig(token, host="127.0.0.1"),
    )
    for secret, label in ((upstream, "UPSTREAM_KEY"), (token, "CONTROL_TOKEN")):
        for form in (secret, quote(secret, safe="")):
            expected = f"<[REDACTED:{label}]>"
            assert gateway.scrub_secret(f"<{form}>") == expected
            assert gateway.scrub_bytes(f"<{form}>".encode()) == expected.encode()


def test_authentication_precedes_everything(
    control: GatewayControlServer, capfd: pytest.CaptureFixture[str]
) -> None:
    wrong = "wrong-control-token-canary"
    for headers in (
        {},
        {"Authorization": ""},
        {"Authorization": TOKEN},
        {"Authorization": f"Basic {TOKEN}"},
        {"Authorization": f"Bearer {wrong}"},
        {"Authorization": f"Bearer {TOKEN}x"},
        {"Authorization": "Bearer \xff"},
    ):
        for method, path in (
            ("GET", BACKENDS),
            ("POST", f"{BACKENDS}/default/drain"),
            ("DELETE", "/" + wrong),
        ):
            status, body, head = raw_call(control, method, path, b"{}", headers)
            assert (status, json.loads(body)) == (401, {"error": "unauthorized"})
            assert wrong not in head and TOKEN not in head
    with socket.create_connection(("127.0.0.1", control.port or 0), timeout=5) as sock:
        auth = f"Authorization: Bearer {TOKEN}\r\n"
        sock.sendall(f"GET {BACKENDS} HTTP/1.1\r\n{auth}{auth}\r\n".encode())
        assert b" 401 " in sock.recv(4096)
    with socket.create_connection(("127.0.0.1", control.port or 0), timeout=5) as sock:
        sock.sendall(f"GET {wrong} HTTP/9.9\r\n\r\n".encode())
        with sock.makefile("rb") as stream:
            assert wrong.encode() not in stream.read()
    assert call(control, "GET", BACKENDS)[1]["backends"] == [
        {"name": "default", "origin": "http://127.0.0.1:1", "ready": True, "generation": 0}
    ]
    assert capfd.readouterr() == ("", "")


@pytest.mark.parametrize(
    ("body", "status", "label"),
    [
        (b"", 400, "invalid_json"),
        (b"{", 400, "invalid_json"),
        (b"\xff", 400, "invalid_json"),
        (b"[" * 9000, 400, "invalid_json"),
        (b"[]", 400, "expected_json_object"),
        (b'{"name":"a","origin":NaN}', 400, "invalid_json"),
        (b'{"name":"a","origin":-Infinity}', 400, "invalid_json"),
        (b'{"name":"a","name":"b","origin":"http://127.0.0.1"}', 400, "invalid_json"),
        (b'{"name":"a"}', 400, "expected_name_and_origin"),
        (b'{"name":"a","origin":"http://127.0.0.1","ready":true}', 400, "expected_name_and_origin"),
        (b'{"name":1,"origin":"http://127.0.0.1"}', 400, "fields_must_be_strings"),
        (b'{"name":"a","origin":null}', 400, "fields_must_be_strings"),
        (b'{"name":"../a","origin":"http://127.0.0.1"}', 400, "invalid_backend_identifier"),
        (b'{"name":"a","origin":"file:///tmp"}', 400, "invalid_backend_origin"),
        (b'{"name":"a","origin":"http://[canary"}', 400, "invalid_backend_origin"),
        (b'{"name":"a","origin":"http://127.0.0.1:canary"}', 400, "invalid_backend_origin"),
        (b'{"name":"a","origin":"http://127.0.0.1:0"}', 400, "invalid_backend_port"),
        (b'{"name":"a","origin":"http://10.77.0.9:8000"}', 403, "backend_origin_not_allowlisted"),
        (b'{"name":"default","origin":"http://127.0.0.1"}', 409, "duplicate_backend"),
        (b" " * (MAX_CONTROL_BODY_BYTES + 1), 413, "request_body_too_large"),
    ],
)
def test_bad_registrations(
    control: GatewayControlServer, body: bytes, status: int, label: str
) -> None:
    got, data, _ = raw_call(control, "POST", BACKENDS, body)
    assert (got, json.loads(data)) == (status, {"error": label})
    assert call(control, "GET", BACKENDS)[1] == {"backends": pool(1).backend_snapshot()}


def test_routes_methods_and_conflicts(control: GatewayControlServer) -> None:
    for method, path, status in (
        ("POST", f"{BACKENDS}/missing/ready", 404),
        ("POST", f"{BACKENDS}/missing/drain", 404),
        ("POST", f"{BACKENDS}/missing/retire", 404),
        ("POST", f"{BACKENDS}/default/retire", 409),
        ("POST", f"{BACKENDS}/default/delete", 404),
        ("POST", f"{BACKENDS}/%2e%2e/ready", 400),
        ("POST", f"{BACKENDS}/../ready", 400),
        ("POST", f"{BACKENDS}//ready", 400),
        ("POST", f"{BACKENDS}/a/../default/drain", 404),
        ("GET", f"{BACKENDS}/", 404),
        ("GET", f"{BACKENDS}?x=1", 404),
        ("GET", "/v1/chat/completions", 404),
        ("GET", "/healthz", 404),
    ):
        assert call(control, method, path)[0] == status, path
    assert call(control, "POST", f"{BACKENDS}/default/drain", {"force": True})[0] == 400
    assert call(control, "GET", BACKENDS, {})[0] == 400
    for method, path, allow in (
        ("PUT", BACKENDS, "GET, POST"),
        ("DELETE", BACKENDS, "GET, POST"),
        ("GET", f"{BACKENDS}/default/drain", "POST"),
        ("BREW", f"{BACKENDS}/default/retire", "POST"),
    ):
        status, body, head = raw_call(control, method, path)
        assert (status, json.loads(body)) == (405, {"error": "method_not_allowed"})
        assert f"Allow: {allow}" in head
    for headers in ({"Transfer-Encoding": "chunked"}, {"Content-Length": "-1"}):
        headers["Authorization"] = f"Bearer {TOKEN}"
        assert raw_call(control, "POST", BACKENDS, None, headers)[0] == 400


def test_head_replies_have_no_body(control: GatewayControlServer) -> None:
    for auth, status, payload in (
        (f"Bearer {TOKEN}", 405, b'{"error":"method_not_allowed"}'),
        ("Bearer wrong", 401, b'{"error":"unauthorized"}'),
    ):
        with socket.create_connection(("127.0.0.1", control.port or 0), timeout=5) as sock:
            sock.sendall(f"HEAD {BACKENDS} HTTP/1.1\r\nAuthorization: {auth}\r\n\r\n".encode())
            sock.shutdown(socket.SHUT_WR)
            with sock.makefile("rb") as stream:
                head, _, body = stream.read().partition(b"\r\n\r\n")
        assert head.startswith(f"HTTP/1.1 {status} ".encode())
        assert f"Content-Length: {len(payload)}".encode() in head
        assert body == b""


def expecting(path: str, length: int, token: str = TOKEN) -> bytes:
    return (
        f"POST {path} HTTP/1.1\r\nAuthorization: Bearer {token}\r\n"
        f"Content-Length: {length}\r\nExpect: 100-continue\r\n\r\n"
    ).encode()


@pytest.mark.parametrize(
    ("token", "length", "status"),
    [("wrong", 2, 401), (TOKEN, MAX_CONTROL_BODY_BYTES + 1, 413), (TOKEN, 2, 100)],
)
def test_continue_is_sent_only_for_an_acceptable_request(
    control: GatewayControlServer, token: str, length: int, status: int
) -> None:
    with socket.create_connection(("127.0.0.1", control.port or 0), timeout=5) as sock:
        sock.sendall(expecting(f"{BACKENDS}/default/drain", length, token))
        with sock.makefile("rb") as stream:
            assert stream.readline().startswith(f"HTTP/1.1 {status} ".encode())
            if status == 100:
                assert stream.readline() == b"\r\n"
                sock.sendall(b"{}")
                assert stream.readline().startswith(b"HTTP/1.1 200 ")
            else:
                sock.shutdown(socket.SHUT_WR)
                assert b"100 Continue" not in stream.read()


def test_allowlisted_remote_origin(tmp_path: Path) -> None:
    origin = "http://10.77.0.201:8000"
    config = control_config("tcp", tmp_path)
    with serving("http://127.0.0.1:1", config, frozenset({origin})) as (_, control):
        assert call(control, "POST", BACKENDS, {"name": "pod", "origin": origin})[0] == 201


def test_slow_clients_and_connection_limit() -> None:
    config = GatewayControlConfig(
        TOKEN, host="127.0.0.1", request_timeout_seconds=0.6, max_connections=1
    )
    with GatewayControlServer(pool(1), config) as control:
        address = ("127.0.0.1", control.port or 0)
        with socket.create_connection(address, timeout=5) as slow:
            started = time.monotonic()
            slow.sendall(b"GET ")
            time.sleep(0.1)
            with socket.create_connection(address, timeout=5) as excess:
                assert excess.recv(1) == b""
            # Trickled bytes must not extend the deadline of the whole connection.
            with pytest.raises(OSError):
                while time.monotonic() - started < 4:
                    slow.sendall(b"x")
                    time.sleep(0.05)
            assert time.monotonic() - started < 3
        deadline = time.monotonic() + 3
        while True:  # The permit returns once the handler has ended.
            try:
                assert call(control, "GET", BACKENDS)[0] == 200
                break
            except (OSError, http.client.HTTPException):
                assert time.monotonic() < deadline
                time.sleep(0.02)


@pytest.mark.parametrize("kind", ["tcp", "unix"])
def test_stop_and_restart(kind: str, tmp_path: Path) -> None:
    router = pool(1)
    control = GatewayControlServer(router, control_config(kind, tmp_path))
    for _ in range(2):
        control.start()
        control.start()
        assert call(control, "GET", BACKENDS)[0] == 200
        control.stop()
        control.stop()
        assert not list(tmp_path.iterdir())
        with pytest.raises(Exception, match="control_stopped"):
            control.apply("drain", "default", listener_generation=control._listener_generation)
    assert router.backend_snapshot()[0]["ready"] is True


@pytest.mark.parametrize("kind", ["tcp", "unix"])
def test_restart_fences_unfinished_requests_of_the_old_listener(kind: str, tmp_path: Path) -> None:
    router = pool(2)
    control = GatewayControlServer(router, control_config(kind, tmp_path))
    before = router.backend_snapshot()
    register = json.dumps({"name": "late", "origin": "http://127.0.0.1:9"}).encode()
    changes = [
        (f"{BACKENDS}/default/drain", b"{}"),
        (f"{BACKENDS}/pod-1/retire", b"{}"),
        (BACKENDS, register),
    ]
    stalled: list[http.client.HTTPConnection] = []
    try:
        control.start()
        for path, body in changes:
            conn = connect(control)
            stalled.append(conn)
            conn.connect()
            conn.sock.sendall(expecting(path, len(body)))
            # The interim reply proves that the old listener's handler awaits the body.
            interim = b""
            while not interim.endswith(b"\r\n\r\n"):
                chunk = conn.sock.recv(1)
                assert chunk
                interim += chunk
            assert b" 100 " in interim
        control.stop()
        control.start()
        for conn, (_, body) in zip(stalled, changes, strict=True):
            conn.sock.sendall(body)
            with conn.sock.makefile("rb") as stream:
                reply = stream.read()
            assert reply.startswith(b"HTTP/1.1 503 ") and b"control_stopped" in reply
        assert router.backend_snapshot() == before
        # The new listener still works.
        assert call(control, "POST", f"{BACKENDS}/pod-1/drain")[0] == 200
    finally:
        for conn in stalled:
            conn.close()
        control.stop()


@pytest.mark.parametrize("kind", ["tcp", "unix"])
def test_stop_waits_for_a_concurrent_start(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    control = GatewayControlServer(pool(1), control_config(kind, tmp_path))
    build = gateway_control._ControlHTTPServer
    threads = set(threading.enumerate())
    listeners: list[socket.socket] = []
    serving_enabled, resume, stop_called = (threading.Event() for _ in range(3))

    def paused(
        listener: socket.socket, owner: GatewayControlServer, generation: int
    ) -> gateway_control._ControlHTTPServer:
        # start() has enabled serving but not yet published its handles.
        listeners.append(listener)
        serving_enabled.set()
        assert resume.wait(5)
        return build(listener, owner, generation)

    def stop() -> None:
        stop_called.set()
        control.stop()

    with ThreadPoolExecutor(2) as executor:
        try:
            with monkeypatch.context() as patch:
                patch.setattr(gateway_control, "_ControlHTTPServer", paused)
                starting = executor.submit(control.start)
                assert serving_enabled.wait(5)
                generation = control._listener_generation
                stopping = executor.submit(stop)
                assert stop_called.wait(5)
                with pytest.raises(TimeoutError):
                    stopping.result(timeout=0.2)
                assert control._serving and control._listener_generation == generation
                resume.set()
                starting.result(timeout=5)
                stopping.result(timeout=5)
        finally:
            resume.set()
    assert not control._serving
    assert control._httpd is control._unix is control._thread is None
    assert [listener.fileno() for listener in listeners] == [-1]
    assert not [
        thread
        for thread in set(threading.enumerate()) - threads
        if thread.name == "swarmlab-gateway-control"
    ]
    assert not list(tmp_path.iterdir())
    with control:
        assert call(control, "GET", BACKENDS)[0] == 200


@pytest.mark.parametrize("kind", ["tcp", "unix"])
def test_stop_does_not_deadlock_with_a_change_in_flight(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    router = pool(1)
    control = GatewayControlServer(router, control_config(kind, tmp_path))
    transition = router.transition
    applying, resume = threading.Event(), threading.Event()

    def paused(name: str, ready: bool) -> None:
        applying.set()  # The handler holds the router lock here.
        assert resume.wait(5)
        transition(name, ready)

    monkeypatch.setattr(router, "transition", paused)
    control.start()
    with ThreadPoolExecutor(2) as executor:
        try:
            change = executor.submit(call, control, "POST", f"{BACKENDS}/default/drain")
            assert applying.wait(5)
            stopping = executor.submit(control.stop)
            with pytest.raises(TimeoutError):
                stopping.result(timeout=0.2)
            resume.set()
            stopping.result(timeout=5)
            assert change.result(timeout=5)[0] == 200
        finally:
            resume.set()
    assert router.backend_snapshot()[0]["ready"] is False
    assert not list(tmp_path.iterdir())


def test_failed_gateway_start_closes_the_control_socket(tmp_path: Path) -> None:
    with socket.create_server(("127.0.0.1", 0)) as busy:
        gateway = InferenceGatewayServer(
            InferenceGatewayConfig(
                upstream_base_url="http://127.0.0.1:1", bind_port=busy.getsockname()[1]
            ),
            upstream_api_key="dummy",
            control_config=control_config("unix", tmp_path),
        )
        # SO_REUSEADDR does not allow a second listener on Linux.
        with pytest.raises(OSError):
            gateway.start()
    assert not list(tmp_path.iterdir())


def test_unix_socket_mode_and_stale_replacement(tmp_path: Path) -> None:
    config = control_config("unix", tmp_path)
    path = tmp_path / "control.sock"
    with socket.socket(socket.AF_UNIX) as dead:
        dead.bind(str(path))
    with GatewayControlServer(pool(1), config) as control:
        assert stat.S_IMODE(path.lstat().st_mode) == 0o600
        assert call(control, "GET", BACKENDS)[0] == 200
        with pytest.raises(ValueError, match="in use"):
            GatewayControlServer(pool(1), config).start()
        assert call(control, "GET", BACKENDS)[0] == 200
        # A file that replaced the socket is not ours to delete.
        path.unlink()
        path.write_text("keep")
    assert path.read_text() == "keep"


def test_unix_socket_refuses_symlinks_and_shared_directories(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir(mode=0o700)
    target = tmp_path / "target"
    target.write_text("keep")
    (tmp_path / "link").symlink_to(real)
    (real / "control.sock").symlink_to(target)
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o777)
    for path, message in (
        (tmp_path / "link" / "new.sock", "symlinks"),
        (real / "control.sock", "occupied"),
        (target, "occupied"),
        (shared / "control.sock", "private"),
    ):
        config = GatewayControlConfig(TOKEN, unix_socket=path)
        with pytest.raises(ValueError, match=message):
            GatewayControlServer(pool(1), config).start()
    assert target.read_text() == "keep" and (real / "control.sock").is_symlink()
    assert not list(shared.iterdir())


def test_unix_socket_checks_every_ancestor(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    private = shared / "middle" / "private"
    private.mkdir(parents=True)
    private.chmod(0o700)
    (shared / "middle").chmod(0o755)
    config = GatewayControlConfig(TOKEN, unix_socket=private / "c.sock")
    for mode in (0o777, 0o775, 0o757):
        shared.chmod(mode)
        with pytest.raises(ValueError, match="ancestor"):
            GatewayControlServer(pool(1), config).start()
    assert not list(private.iterdir())
    shared.chmod(0o1777)
    with GatewayControlServer(pool(1), config) as control:
        assert call(control, "GET", BACKENDS)[0] == 200


def test_unix_socket_refuses_an_ancestor_of_another_user(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    foreign = tmp_path / "foreign"
    private = foreign / "private"
    private.mkdir(parents=True)
    private.chmod(0o700)
    foreign.chmod(0o755)
    inode = foreign.stat().st_ino
    fstat = os.fstat

    def other_owner(fd: int) -> os.stat_result:
        info = fstat(fd)
        if info.st_ino != inode:
            return info
        return os.stat_result((*info[:4], os.geteuid() + 1, *info[5:10]))

    config = GatewayControlConfig(TOKEN, unix_socket=private / "c.sock")
    with monkeypatch.context() as patch:
        patch.setattr(gateway_control.os, "fstat", other_owner)
        with pytest.raises(ValueError, match="ancestor owned by another user"):
            GatewayControlServer(pool(1), config).start()
    assert not list(private.iterdir())
    with GatewayControlServer(pool(1), config) as control:
        assert call(control, "GET", BACKENDS)[0] == 200


def test_failed_socket_allocation_closes_the_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[int] = []
    open_dir = gateway_control._open_private_dir

    def record(path: Path) -> int:
        opened.append(open_dir(path))
        return opened[-1]

    def refuse(*_: object) -> socket.socket:
        raise OSError("no sockets left")

    control = GatewayControlServer(pool(1), control_config("unix", tmp_path))
    with monkeypatch.context() as patch:
        patch.setattr(gateway_control, "_open_private_dir", record)
        patch.setattr(gateway_control.socket, "socket", refuse)
        with pytest.raises(OSError, match="no sockets left"):
            control.start()
    assert len(opened) == 1
    with pytest.raises(OSError):
        os.fstat(opened[0])
    with control:  # The failure leaves nothing behind that blocks a later start.
        assert call(control, "GET", BACKENDS)[0] == 200


def test_concurrent_changes_never_reuse_a_generation() -> None:
    router = pool(1)
    router.transition("default", False)
    leased: list[int] = []
    stop = threading.Event()

    def churn() -> None:
        while not stop.is_set():
            router.add_backend("pod", "http://127.0.0.1:2")
            router.transition("pod", True)
            leased.append(router.lease("slot").generation)
            router.retire_backend("pod")

    with ThreadPoolExecutor(2) as executor:
        worker = executor.submit(churn)
        for _ in range(500):
            assert len(router.backend_snapshot()) in (1, 2)
        while len(leased) < 100 and not worker.done():
            time.sleep(0.001)
        stop.set()
        worker.result()
    assert leased == sorted(set(leased))
