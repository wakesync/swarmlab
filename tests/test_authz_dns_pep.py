import base64
import json
import socket
import struct
import threading
from pathlib import Path
from typing import Any

import pytest

from swarmlab.cluster import ed25519
from swarmlab.sandbox.authz_pep import STEWARD, SandboxIdentityRegistry, SwarmlabAuthzEngine
from swarmlab.sandbox.envoy_config import generate
from swarmlab.sandbox.network_pep import DEFAULT_BUNDLE, NetworkPepManager
from swarmlab.sandbox.synthetic_dns import SyntheticDnsStub, synthetic

KEY = ed25519.keypair_from_seed(bytes(32))
IP = "127.0.0.1"
PUBLIC = "93.184.216.34"
HOST = "example.org"
SPEC = json.loads((DEFAULT_BUNDLE / "tests/cases.json").read_text())


def encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def token(**changes: Any) -> str:
    claims: dict[str, Any] = dict(
        sub="sb",
        aud="node",
        profile="ci-code-agent",
        grant_id="grant",
        allowed_domains=[HOST],
        exact_only=True,
        exp=200,
    )
    claims.update(changes)
    msg = encode(b'{"alg":"EdDSA","kid":"key"}') + "." + encode(json.dumps(claims).encode())
    return msg + "." + encode(KEY.sign(msg.encode()))


def registry() -> SandboxIdentityRegistry:
    return SandboxIdentityRegistry(
        "node", {"key": KEY.public_key}, ed25519.verify, clock=lambda: 100
    )


@pytest.fixture
def engine() -> SwarmlabAuthzEngine:
    r = registry()
    r.bind(IP, "sb", 1, token())
    return SwarmlabAuthzEngine(r, lambda name: [PUBLIC])


@pytest.mark.parametrize("case", SPEC["cases"], ids=[c["name"] for c in SPEC["cases"]])
def test_policy(engine: SwarmlabAuthzEngine, case: dict[str, Any]) -> None:
    assert engine.evaluate(case, SPEC["entities"]) == case["expect"]


@pytest.mark.parametrize(
    "address",
    [
        "10.1.1.1",
        "100.64.1.1",
        "127.0.0.1",
        "169.254.169.254",
        "172.16.0.1",
        "192.168.0.1",
        "198.18.0.1",
        "::1",
        "fc00::1",
        "fd7a:115c:a1e0::1",
        "fe80::1",
        "64:ff9b::1",
        "::ffff:127.0.0.1",
        "::ffff:10.0.0.1",
        "::ffff:169.254.169.254",
        "::ffff:7f00:1",
    ],
)
def test_rebinding(engine: SwarmlabAuthzEngine, address: str) -> None:
    engine.resolver = lambda name: [PUBLIC, address]
    assert engine.authorize(IP, 19100, HOST) == (403, {})


def test_outage(engine: SwarmlabAuthzEngine) -> None:
    assert engine.authorize(IP, 19103, STEWARD)[0] == 200
    engine.steward_up = False
    assert engine.authorize(IP, 19103, STEWARD)[0] == 503
    assert engine.authorize(IP, 19100, HOST)[1]["x-swarmlab-pinned-dst"] == PUBLIC + ":443"
    assert engine.authorize(IP, 19102, HOST + ":443", "CONNECT")[0] == 200
    assert engine.authorize(IP, 19100, HOST, generation=2)[0] == 403
    engine.registry.revoke(IP, 1)
    assert engine.authorize(IP, 19100, HOST)[0] == 403


@pytest.mark.parametrize(
    ("listener", "host", "method"),
    [
        (19100, "", "GET"),
        (19101, "", "GET"),
        (19100, "1.1.1.1", "GET"),
        (19101, "1.1.1.1", "GET"),
        (19101, HOST, "CONNECT"),
        (19102, HOST + ":22", "CONNECT"),
        (19102, HOST + ":8443", "CONNECT"),
    ],
)
def test_protocol(engine: SwarmlabAuthzEngine, listener: int, host: str, method: str) -> None:
    assert engine.authorize(IP, listener, host, method)[0] == 403


def test_lease() -> None:
    r = registry()
    wild = ["*.example.org"]
    for bad in [
        token() + "A",
        token(exp=100),
        token(sub="x"),
        token(aud="x"),
        token(allowed_domains=wild),
        token(profile="ops-autonomous-approved", allowed_domains=wild, exact_only=False),
    ]:
        with pytest.raises(ValueError):
            r.bind(IP, "sb", 1, bad)
    r.bind(IP, "sb", 1, token(profile="web-scrape-bulk", allowed_domains=wild, exact_only=False))
    assert (
        SwarmlabAuthzEngine(r, lambda n: [PUBLIC]).authorize(IP, 19101, "a.example.org")[0] == 200
    )
    r.keys.clear()
    with pytest.raises(ValueError):
        r.bind(IP, "sb", 2, token())


def query(name: str = HOST, kind: int = 1) -> bytes:
    return (
        struct.pack("!6H", 7, 256, 1, 0, 0, 0)
        + b"".join(bytes([len(s)]) + s.encode() for s in name.split("."))
        + struct.pack("!BHH", 0, kind, 1)
    )


@pytest.mark.parametrize("tcp", [False, True])
def test_dns(engine: SwarmlabAuthzEngine, tcp: bool) -> None:
    stub = SyntheticDnsStub(engine, limit=7, window=60)
    assert stub.reply(b"bad", IP)[3] & 15 == 1
    assert stub.reply(query()[:5] + b"\x02" + query()[6:], IP)[3] & 15 == 1
    assert stub.reply(query(), "127.0.0.2")[3] & 15 == 5
    udp, stream = stub.servers(IP, 0)
    with udp, stream, socket.socket(type=socket.SOCK_STREAM if tcp else socket.SOCK_DGRAM) as sock:
        server = stream if tcp else udp
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            sock.settimeout(3)
            sock.connect(server.server_address)

            def ask(data: bytes) -> bytes:
                sock.sendall((len(data).to_bytes(2, "big") if tcp else b"") + data)
                if tcp:
                    return sock.recv(
                        int.from_bytes(sock.recv(2, socket.MSG_WAITALL), "big"), socket.MSG_WAITALL
                    )
                return sock.recv(512)

            assert (
                ask(query())[-4:] == synthetic("sb", HOST).packed != socket.inet_aton("198.18.0.1")
            )
            assert ask(query(STEWARD))[-4:] == socket.inet_aton("198.18.0.1")
            assert ask(query(kind=28))[3:8] == b"\x80\0\1\0\0"
            assert ask(query("other.org"))[3] & 15 == 3
            for kind in [16, 10, 255, 1]:
                assert ask(query(kind=kind))[3] & 15 == 5
        finally:
            server.shutdown()
            t.join()


def test_uds(engine: SwarmlabAuthzEngine, tmp_path: Path) -> None:
    path = str(tmp_path / "authz")
    with engine.server(path) as server, socket.socket(socket.AF_UNIX) as s:
        t = threading.Thread(target=server.handle_request, daemon=True)
        t.start()
        s.settimeout(3)
        s.connect(path)
        s.sendall(
            b"GET / HTTP/1.0\r\nx-pep-ip: 127.0.0.1\r\nx-pep-name: example.org\r\nx-pep-listener: 19100\r\nx-swarmlab-sandbox-id: fake\r\nx-swarmlab-grant-id: fake\r\n\r\n"
        )
        out = s.recv(4096)
        t.join()
        assert (
            b"fake" not in out
            and b"x-swarmlab-sandbox-id: sb" in out
            and b"x-swarmlab-grant-id: grant" in out
        )


def test_config() -> None:
    text = generate(True)
    assert text == generate(True) and "tls_inspector" in text and "19102" not in generate()
    resources = json.loads(text)["static_resources"]
    assert "socket_address" not in json.dumps(resources["clusters"])
    assert "swarmlab-authz.sock" in text and "steward-bridge.sock" in text
    ports = {
        e["address"]["socket_address"]["port_value"]: e
        for e in resources["listeners"]
        if "socket_address" in e["address"]
    }
    assert set(ports) == set(range(19100, 19104))
    assert [p for p, e in ports.items() if "internal-ca" in json.dumps(e)] == [19103]


def test_lifecycle(tmp_path: Path) -> None:
    manager = NetworkPepManager(
        tmp_path / "journal", runner=lambda argv, stdin: None, clock=lambda: 100, capacity=1
    )
    i, g = manager.setup("sb", "grant", 200)
    reg = SandboxIdentityRegistry(
        "node", {"key": KEY.public_key}, ed25519.verify, manager, lambda: 100
    )
    ip = "10.200.0.2"
    reg.bind(ip, "sb", g, token(), index=i)
    assert reg.lookup(ip, g)
    manager.transition(i, g, "stop")
    assert not reg.lookup(ip, g)
