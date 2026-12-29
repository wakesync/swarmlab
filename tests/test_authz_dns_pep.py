import base64
import io
import json
import os
import shutil
import socket
import socketserver
import ssl
import struct
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, suppress
from http.client import HTTPResponse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest

from swarmlab.cluster import ed25519
from swarmlab.sandbox import synthetic_dns
from swarmlab.sandbox.authz_pep import (
    MAX_ADDRESSES,
    STEWARD,
    SandboxIdentityRegistry,
    SwarmlabAuthzEngine,
)
from swarmlab.sandbox.envoy_config import generate
from swarmlab.sandbox.network_pep import DEFAULT_BUNDLE, NetworkPepManager
from swarmlab.sandbox.synthetic_dns import SyntheticDnsStub, question, synthetic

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
def test_policy_unit(engine: SwarmlabAuthzEngine, case: dict[str, Any]) -> None:
    # Keep exact Cedar inputs even where the PEP rejects before evaluation.
    assert engine.evaluate(case, SPEC["entities"]) == case["expect"]


def http_case(case: dict[str, Any]) -> bool:
    # GitHub and Steward capability actions have no network PEP endpoint.
    # DNS uses the wire stub below, not an HTTP action. The listener fixes
    # route and name_source, so direct and empty/literal/unknown sources are unit-only.
    ctx = case["context"]
    return (
        case["action"] == "egress.connect"
        and ctx["route"] != "direct"
        and ctx["name_source"] not in ("", "ip_literal", "unknown")
    )


def corpus_engine(case: dict[str, Any]) -> SwarmlabAuthzEngine:
    principal = case["principal"]
    entities = SPEC["entities"]
    r = registry()
    if principal != "unknown":  # An unknown principal has no live binding.
        attrs = next(e["attrs"] for e in entities if e["uid"]["id"] == principal)
        groups = [g["__entity"] for g in attrs["egress_groups"]]
        domains = [e["uid"]["id"] for e in entities if any(g in e["parents"] for g in groups)]
        lease = token(
            sub=principal,
            grant_id=attrs["grant_id"],
            profile=attrs["policy_profile"],
            scoped_repo=attrs.get("scoped_repo"),
            allowed_domains=domains,
        )
        r.bind(IP, principal, 1, lease)
    # Missing dst_ip is represented by an empty resolution, never a real lookup.
    dst = case["context"].get("dst_ip")
    return SwarmlabAuthzEngine(r, lambda name: [dst] if dst else [])


@pytest.mark.parametrize(
    "case", [c for c in SPEC["cases"] if http_case(c)], ids=lambda c: c["name"]
)
def test_policy_uds(case: dict[str, Any], tmp_path: Path) -> None:
    engine = corpus_engine(case)
    ctx = case["context"]
    listener = {"tls_sni": 19100, "http_host": 19101, "connect_authority": 19102}[
        ctx["name_source"]
    ]
    if ctx["route"] == "steward":
        listener = 19103  # UDS bridge uses its own policy-only destination sentinel.
    method = "CONNECT" if listener == 19102 else "GET"
    authority = case["resource"][1]
    if listener in (19101, 19102):
        authority += f":{ctx['dst_port']}"
    path = str(tmp_path / "authz")
    with engine.server(path) as server, socket.socket(socket.AF_UNIX) as s:
        worker = threading.Thread(target=server.handle_request, daemon=True)
        worker.start()
        s.settimeout(3)
        s.connect(path)
        s.sendall(
            f"GET / HTTP/1.1\r\nHost: authz\r\nx-pep-ip: {IP}\r\nx-pep-listener: {listener}\r\n"
            f"x-pep-method: {method}\r\nx-pep-name: {authority}\r\nConnection: close\r\n\r\n".encode()
        )
        with HTTPResponse(s) as response:
            response.begin()
            worker.join()
            allowed = case["expect"] == "Allow"
            assert response.status == (200 if allowed else 403)
            expected = {}
            if allowed:
                binding = engine.registry.lookup(IP)
                assert binding is not None
                expected = {
                    "x-swarmlab-sandbox-id": case["principal"],
                    "x-swarmlab-grant-id": binding.grant_id,
                    "x-swarmlab-generation": "1",
                }
                if listener != 19103:
                    dst = ctx["dst_ip"]
                    host = f"[{dst}]" if ":" in dst else dst
                    expected["x-swarmlab-pinned-dst"] = f"{host}:{ctx['dst_port']}"
            assert {
                k.lower(): v
                for k, v in response.getheaders()
                if k.lower().startswith("x-swarmlab-")
            } == expected


@pytest.mark.parametrize(
    "case", [c for c in SPEC["cases"] if c["action"] == "dns.resolve"], ids=lambda c: c["name"]
)
def test_policy_dns(case: dict[str, Any]) -> None:
    kind = {"A": 1, "AAAA": 28, "TXT": 16}[case["context"]["qtype"]]
    reply = SyntheticDnsStub(corpus_engine(case)).reply(query(case["resource"][1], kind), IP)
    assert reply[3] & 15 in ((0,) if case["expect"] == "Allow" else (3, 5))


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
        "fe80::1%eth0",
        "2606:4700:4700::1111%1",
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
    for denied in (HOST, "notexample.org"):
        assert SwarmlabAuthzEngine(r, lambda n: [PUBLIC]).authorize(IP, 19101, denied)[0] == 403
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


@pytest.fixture
def ports() -> dict[int, int]:
    with ExitStack() as stack:
        reserved = {p: stack.enter_context(socket.socket()) for p in range(19100, 19104)}
        for sock in reserved.values():
            sock.bind((IP, 0))
        return {p: sock.getsockname()[1] for p, sock in reserved.items()}


@pytest.fixture
def live(
    engine: SwarmlabAuthzEngine, monkeypatch: pytest.MonkeyPatch, ports: dict[int, int]
) -> Iterator[ssl.SSLContext]:
    if not shutil.which("openssl"):
        pytest.skip("Live Envoy TLS fixtures require openssl on PATH")
    image = "envoyproxy/envoy:v1.36-latest"
    docker = (
        shutil.which("docker")
        and subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode
        == 0
    )
    if not docker and not shutil.which("envoy"):
        pytest.skip("No local Envoy or cached " + image)
    with tempfile.TemporaryDirectory(dir="/tmp") as root, ExitStack() as stack:
        name = "pep-" + uuid.uuid4().hex
        cmd = (
            [
                "docker",
                "run",
                "--pull=never",
                "--rm",
                "--name",
                name,
                "--network",
                "host",
                "-u",
                str(os.getuid()),
                "-v",
                f"{root}:{root}",
                "--entrypoint",
                "envoy",
                image,
            ]
            if docker
            else ["envoy"]
        )
        cert = root + "/internal-ca-chain.pem"
        key = root + "/steward.key"
        subprocess.run(
            [
                "openssl",
                "req",
                "-x509",
                "-newkey",
                "rsa:2048",
                "-nodes",
                "-days",
                "1",
                "-subj",
                "/CN=steward.internal",
                "-addext",
                "subjectAltName=DNS:example.org,DNS:steward.internal",
                "-keyout",
                key,
                "-out",
                cert,
            ],
            check=True,
            capture_output=True,
        )
        config = Path(root) / "envoy.json"
        config.write_text(generate(True, runtime_dir=root, bind_address=IP, ports=ports))
        cmd += ["-c", str(config), "--disable-hot-restart", "--concurrency", "1", "-l", "warning"]
        subprocess.run([*cmd, "--mode", "validate"], check=True, timeout=20)

        class Echo(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                pass

            def do_GET(self) -> None:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(str(self.headers).lower().encode())

        plain = ThreadingHTTPServer((IP, 0), Echo)
        tls = ThreadingHTTPServer((IP, 0), Echo)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(cert, key)
        tls.socket = ctx.wrap_socket(tls.socket, server_side=True)
        # Translate only successful Cedar pins, never dial a public address.
        authorize = engine.authorize

        def local(*args: Any) -> tuple[int, dict[str, str]]:
            status, headers = authorize(*args)
            pin = "x-swarmlab-pinned-dst"
            if pin in headers:
                server = {PUBLIC + ":80": plain, PUBLIC + ":443": tls}[headers[pin]]
                headers[pin] = f"{IP}:{server.server_port}"
            return status, headers

        monkeypatch.setattr(engine, "authorize", local)
        for srv in (
            plain,
            tls,
            socketserver.ThreadingUnixStreamServer(root + "/steward-bridge.sock", Echo),
            engine.server(root + "/swarmlab-authz.sock"),
        ):
            stack.callback(srv.server_close)
            threading.Thread(target=srv.serve_forever, args=(0.02,), daemon=True).start()
            stack.callback(srv.shutdown)
        proc = subprocess.Popen(cmd)
        try:
            for _ in range(200):
                assert proc.poll() is None
                try:
                    with socket.create_connection((IP, ports[19101]), timeout=1):
                        break
                except OSError:
                    time.sleep(0.05)
            else:
                pytest.fail("Envoy not ready")
            assert (Path(root) / "tls-tunnel.sock").stat().st_mode & 0o777 == 0o600
            yield ssl.create_default_context(cafile=cert)
        finally:
            if docker:
                subprocess.run(["docker", "stop", "-t", "2", name], capture_output=True)
            elif proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=10)


def request(s: socket.socket, host: str = HOST, method: str = "GET") -> bytes:
    path = host if method == "CONNECT" else "/"
    s.sendall(
        f"{method} {path} HTTP/1.1\r\nHost: {host}\r\nx-swarmlab-fake: fake\r\nx-pep-ip: fake\r\nx-tunnel-source: fake\r\nx-tunnel-sni: example.org\r\nx-swarmlab-pinned-dst: fake\r\nx-envoy-original-dst-host: fake\r\nx-envoy-test: fake\r\nx-forwarded-for: 192.0.2.1\r\nx-request-id: fake\r\nConnection: close\r\n\r\n".encode()
    )
    data = b""
    while block := s.recv(4096):
        data += block
        if method == "CONNECT" and b"\r\n\r\n" in data:
            break
    return data


@pytest.mark.slow
def test_live_19101(
    live: ssl.SSLContext, engine: SwarmlabAuthzEngine, ports: dict[int, int]
) -> None:
    engine.registry.bind(IP, "sb", 2, token(profile="web-scrape-bulk"))
    with socket.create_connection((IP, ports[19101]), 3) as s:
        data = request(s)
        assert data.startswith(b"HTTP/1.1 200"), data
        assert (
            b"x-swarmlab-" not in data
            and b"x-pep-" not in data
            and b"x-tunnel-" not in data
            and b"x-envoy-original-dst-host" not in data
        )
        _, _, echo = data.partition(b"\r\n\r\n")
        assert b"host: example.org" in echo
        for prefix in (b"x-forwarded-", b"x-request-id", b"x-envoy-"):
            assert prefix not in echo, echo
    with socket.create_connection((IP, ports[19101]), 3) as s:
        assert b"403" in request(s, "other.org")[:15]


@pytest.mark.slow
def test_live_19103(
    live: ssl.SSLContext, engine: SwarmlabAuthzEngine, ports: dict[int, int]
) -> None:
    def call(host: str) -> bytes:
        with live.wrap_socket(
            socket.create_connection((IP, ports[19103]), 3), server_hostname=STEWARD
        ) as s:
            return request(s, host)

    data = call(STEWARD)
    assert data.startswith(b"HTTP/1.1 200"), data
    for field in (b"sandbox-id: sb", b"grant-id: grant", b"generation: 1"):
        assert b"x-swarmlab-" + field in data
    assert b"403" in call(HOST)[:15]
    engine.steward_up = False
    assert b"503" in call(STEWARD)[:15]


@pytest.mark.slow
def test_live_19102(live: ssl.SSLContext, ports: dict[int, int]) -> None:
    with socket.create_connection((IP, ports[19102]), 3) as s:
        data = request(s, HOST + ":443", "CONNECT")
        assert data.startswith(b"HTTP/1.1 200"), data
        with live.wrap_socket(s, server_hostname=HOST) as client:
            assert b"200" in request(client)[:15]
    for host, method in [("other.org:443", "CONNECT"), (HOST, "GET")]:
        with socket.create_connection((IP, ports[19102]), 3) as s:
            assert b"403" in request(s, host, method)[:15]


@pytest.mark.slow
def test_live_19100(
    live: ssl.SSLContext, engine: SwarmlabAuthzEngine, ports: dict[int, int]
) -> None:
    with live.wrap_socket(
        socket.create_connection((IP, ports[19100]), 3), server_hostname=HOST
    ) as s:
        assert b"200" in request(s)[:15]
    live.check_hostname = False

    def deny(host: str | None) -> None:
        with (
            socket.create_connection((IP, ports[19100]), 3) as s,
            pytest.raises((ssl.SSLEOFError, ConnectionResetError)),
        ):
            live.wrap_socket(s, server_hostname=host)

    deny(None)
    deny("other.org")
    with socket.create_connection((IP, ports[19100]), 3) as s:
        s.sendall(b"GET / HTTP/1.1\r\nHost: example.org\r\n\r\n")
        with suppress(ConnectionResetError):
            assert not s.recv(10)
    engine.resolver = lambda n: [PUBLIC, IP]
    deny(HOST)
    engine.resolver = lambda n: [PUBLIC]
    clock = engine.registry.clock
    engine.registry.clock = lambda: 201
    deny(HOST)
    engine.registry.clock = clock
    engine.registry.revoke(IP, 1)
    deny(HOST)


def test_dns_tcp_limit(engine: SwarmlabAuthzEngine) -> None:
    udp, tcp = SyntheticDnsStub(engine).servers(IP, 0, tcp_limit=1)
    with udp, tcp:
        threading.Thread(target=tcp.serve_forever, args=(0.01,), daemon=True).start()
        try:
            address = (IP, tcp.server_address[1])
            with socket.create_connection(address, 2) as first:
                with socket.create_connection(address, 2) as excess:
                    assert excess.recv(1) == b""
                frame = len(query()).to_bytes(2, "big") + query()
                first.sendall(frame)
                size = int.from_bytes(first.recv(2, socket.MSG_WAITALL), "big")
                assert first.recv(size, socket.MSG_WAITALL).endswith(synthetic("sb", HOST).packed)
            # The worker releases its slot asynchronously after EOF.
            for _ in range(50):
                with socket.create_connection(address, 2) as fresh, suppress(ConnectionResetError):
                    fresh.sendall(frame)
                    if fresh.recv(2):
                        return
                time.sleep(0.01)
            pytest.fail("TCP worker slot not released")
        finally:
            tcp.shutdown()


def test_dns_wire(engine: SwarmlabAuthzEngine) -> None:
    stub = SyntheticDnsStub(engine)
    mixed = query("EXAMPLE.org")
    q = struct.pack("!6H", 7, 0x130, 1, 0, 0, 1) + mixed[12:]
    opt = struct.pack("!BHHIH", 0, 41, 1232, 0x8000, 4) + b"\0\x0c\0\0"
    assert question(q + opt) == (HOST, 1, len(q))
    reply = stub.reply(q + opt, IP)
    plain = stub.reply(query(), IP)
    assert plain[10:12] == b"\0\0" and len(plain) == len(mixed) + 16
    assert reply[:12] == struct.pack("!6H", 7, 0x8180, 1, 1, 0, 1)
    assert reply[12:-11] == mixed[12:] + plain[len(mixed) :]
    assert reply[-11:] == struct.pack("!BHHIH", 0, 41, 1232, 0, 0)
    assert stub.reply(mixed[:2] + b"\0\x20" + mixed[4:], IP)[2] == 0x80
    boundary = ".".join(["a" * 63] * 3 + ["b" * 61])
    assert question(query(boundary))[0] == boundary
    malformed = [
        query(boundary + "b"),
        q,
        q + opt[:-1],
        q + opt + b"x",
        q + b"\0\0\1" + opt[3:],
        q + opt[:-1] + b"\1",
        mixed + b"x",
    ]
    malformed.extend(
        mixed[:12] + wire
        for wire in (
            b"\xc0\x0c",
            b"\x03ab",
            b"\x40" + b"a" * 64 + b"\0\0\1\0\1",
            b"\x03a.b\0\0\1\0\1",
            b"\1\xff\0\0\1\0\1",
        )
    )
    malformed.extend(
        mixed[:2] + struct.pack("!H", flag) + mixed[4:] for flag in (0x8000, 0x800, 0x200, 0x40)
    )
    for packet in malformed:
        assert stub.reply(packet, IP)[3] & 15 == 1


def test_parallel_dns(engine: SwarmlabAuthzEngine) -> None:
    udp, tcp = SyntheticDnsStub(engine).servers(IP, 0)

    def client(stream: bool) -> bytes:
        with socket.socket(type=socket.SOCK_STREAM if stream else socket.SOCK_DGRAM) as sock:
            sock.settimeout(3)
            sock.connect(tcp.server_address)
            packet = query()
            sock.sendall((len(packet).to_bytes(2, "big") if stream else b"") + packet)
            if stream:
                size = int.from_bytes(sock.recv(2, socket.MSG_WAITALL), "big")
                return sock.recv(size, socket.MSG_WAITALL)
            return sock.recv(512)

    with udp, tcp, ExitStack() as stack, ThreadPoolExecutor(max_workers=6) as pool:
        for server in (udp, tcp):
            threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
            stack.callback(server.shutdown)
        for answer in pool.map(client, [True, False] * 6):
            assert answer[-4:] == synthetic("sb", HOST).packed


def test_socket_lifecycle(engine: SwarmlabAuthzEngine, tmp_path: Path) -> None:
    path = tmp_path / "pep"
    path.write_text("keep")
    with pytest.raises(FileExistsError):
        engine.server(str(path))
    assert path.read_text() == "keep"
    path.unlink()
    with socket.socket(socket.AF_UNIX) as stale:
        stale.bind(str(path))
    with engine.server(str(path)) as server, socket.socket(socket.AF_UNIX) as s:
        assert path.stat().st_mode & 0o777 == 0o600
        threading.Thread(target=server.handle_request, daemon=True).start()
        s.settimeout(3)
        s.connect(str(path))
        for _ in range(3):
            s.sendall(
                b"GET / HTTP/1.1\r\nHost: authz\r\nx-pep-listener: 19100\r\nx-pep-name: example.org\r\nx-pep-ip: 127.0.0.1\r\n\r\n"
            )
            with HTTPResponse(s) as response:
                response.begin()
                assert response.status == 200 and response.version == 11 and response.read() == b""


def test_jwt_headers() -> None:
    for typ in ("JWT", "swarmlab-egress+jwt", "other", None, 42):
        h = encode(json.dumps(dict(alg="EdDSA", kid="key", typ=typ)).encode())
        msg = h + "." + token().split(".")[1]
        signed = msg + "." + encode(KEY.sign(msg.encode()))
        if typ in ("JWT", "swarmlab-egress+jwt"):
            registry().bind(IP, "sb", 1, signed)
        else:
            with pytest.raises(ValueError):
                registry().bind(IP, "sb", 1, signed)


def test_address_count_is_bounded(engine: SwarmlabAuthzEngine) -> None:
    drawn = 0

    def addresses(count: int) -> Iterator[str]:
        nonlocal drawn
        for _ in range(count):
            drawn += 1
            yield PUBLIC

    for count, status in ((MAX_ADDRESSES, 200), (MAX_ADDRESSES + 1, 403), (10**9, 403)):
        drawn = 0
        engine.resolver = lambda name, count=count: addresses(count)
        assert engine.authorize(IP, 19100, HOST)[0] == status
        assert drawn == min(count, MAX_ADDRESSES + 1)


def test_dns_udp_limit(engine: SwarmlabAuthzEngine, monkeypatch: pytest.MonkeyPatch) -> None:
    stub = SyntheticDnsStub(engine)
    real, entered, gate = stub.reply, threading.Semaphore(0), threading.Event()

    def held(data: bytes, ip: str) -> bytes:
        entered.release()
        assert gate.wait(5)
        return real(data, ip)

    monkeypatch.setattr(stub, "reply", held)
    udp, tcp = stub.servers(IP, 0, udp_limit=2)
    with udp, tcp, socket.socket(type=socket.SOCK_DGRAM) as sock:
        sock.settimeout(3)
        sock.connect(udp.server_address)
        for ident in range(3):  # One datagram each, handled in order by this thread.
            sock.send(ident.to_bytes(2, "big") + query()[2:])
            udp.handle_request()
        assert entered.acquire(timeout=3) and entered.acquire(timeout=3)
        assert not entered.acquire(timeout=0.1)
        gate.set()
        assert {sock.recv(512)[:2] for _ in range(2)} == {b"\0\0", b"\0\1"}
        for _ in range(50):  # A slot is released just after its reply.
            sock.send(query())
            udp.handle_request()
            if entered.acquire(timeout=0.1):
                break
        assert sock.recv(512)[:2] == query()[:2]


def test_dns_tcp_lifetime(engine: SwarmlabAuthzEngine) -> None:
    udp, tcp = SyntheticDnsStub(engine).servers(IP, 0, tcp_lifetime_s=1)
    with udp, tcp, socket.create_connection((IP, tcp.server_address[1]), 5) as sock:
        tcp.handle_request()
        start = time.monotonic()
        frame = len(query()).to_bytes(2, "big") + query()
        for part in (frame[:1], frame[1:9], frame[9:]):  # In parts, within the lifetime
            sock.sendall(part)
            time.sleep(0.02)
        size = int.from_bytes(sock.recv(2, socket.MSG_WAITALL), "big")
        assert sock.recv(size, socket.MSG_WAITALL).endswith(synthetic("sb", HOST).packed)
        sock.sendall(b"\xff\xff")
        closed = False
        while not closed and time.monotonic() < start + 4:  # Each byte beats the read timeout.
            try:
                sock.sendall(b"x")
                sock.settimeout(0.05)
                closed = sock.recv(1) == b""
            except TimeoutError:
                continue
            except OSError:
                closed = True
        assert closed and time.monotonic() - start >= 0.9


@pytest.mark.parametrize(
    ("read_at", "reply_at", "timeouts"),
    [
        (9.5, 9.75, [3, 0.25]),
        (9.5, 10, [3]),
        (10, 10, [3]),
        (6, 6.5, [3, 3]),
    ],
    ids=["just in time", "reply too late", "frame too late", "write limit"],
)
def test_dns_tcp_deadline_covers_the_reply(
    engine: SwarmlabAuthzEngine,
    monkeypatch: pytest.MonkeyPatch,
    read_at: float,
    reply_at: float,
    timeouts: list[float],
) -> None:
    """Two frames on one connection, with a clock that only the reads and replies move."""
    now, asked = 0.0, 0
    sent: list[tuple[bytes, float]] = []
    chunks = [(b"\0\1", 1.0), (b"a", 2.0), (b"\0\1", 5.0), (b"b", read_at)]
    intervals: list[float] = []

    class Wire:
        limit = 0.0

        def settimeout(self, value: float) -> None:
            self.limit = value

        def recv(self, size: int) -> bytes:
            nonlocal now
            if not chunks:
                return b""
            assert self.limit == min(3, 10 - now)
            data, now = chunks.pop(0)
            return data

        def sendall(self, data: bytes) -> None:
            sent.append((data, self.limit))

        def makefile(self, *args: object) -> io.BytesIO:
            return io.BytesIO()

    class IdleTimer(threading.Timer):
        def start(self) -> None:
            intervals.append(self.interval)

        def join(self, timeout: float | None = None) -> None:
            assert self.finished.is_set()

    def reply(data: bytes, ip: str) -> bytes:
        nonlocal now, asked
        asked += 1
        now = 4.0 if data == b"a" else reply_at
        return data

    stub = SyntheticDnsStub(engine)
    monkeypatch.setattr(stub, "reply", reply)
    udp, tcp = stub.servers(IP, 0, tcp_lifetime_s=10)
    with udp, tcp, monkeypatch.context() as patch:
        patch.setattr(synthetic_dns, "time", SimpleNamespace(monotonic=lambda: now))
        patch.setattr(threading, "Timer", IdleTimer)
        tcp.finish_request(cast(Any, Wire()), (IP, 1))
    assert sent == list(zip((b"\0\1a", b"\0\1b"), timeouts, strict=False))
    assert asked == (1 if read_at == 10 else 2)
    assert intervals == [10]


def test_dns_tcp_is_cut_off_during_a_policy_check(
    engine: SwarmlabAuthzEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub, gate = SyntheticDnsStub(engine), threading.Event()

    def held(data: bytes, ip: str) -> bytes:
        assert gate.wait(10)
        return b"late"

    monkeypatch.setattr(stub, "reply", held)
    udp, tcp = stub.servers(IP, 0, tcp_lifetime_s=0.5)
    with udp, tcp, socket.create_connection((IP, tcp.server_address[1]), 5) as sock:
        try:
            start = time.monotonic()
            tcp.handle_request()
            sock.sendall(b"\0\1x")
            assert sock.recv(8) == b"" and 0.4 <= time.monotonic() - start < 4
        finally:
            gate.set()


def test_dns_tcp_slow_reader(engine: SwarmlabAuthzEngine, monkeypatch: pytest.MonkeyPatch) -> None:
    """The reader takes a little at a time, so that the reply is sent in many parts."""
    stub, done = SyntheticDnsStub(engine), threading.Event()
    monkeypatch.setattr(stub, "reply", Mock(return_value=b"x" * 60000))
    udp, tcp = stub.servers(IP, 0, tcp_lifetime_s=1)
    ours, theirs = socket.socketpair()
    taken = 0

    def read() -> None:
        nonlocal taken
        while not done.wait(0.02):
            taken += len(theirs.recv(256))

    with udp, tcp, ours, theirs:
        ours.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
        theirs.sendall(b"\0\1x")
        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        start = time.monotonic()
        try:
            with pytest.raises(OSError):  # The send times out or finds the socket shut down.
                tcp.finish_request(ours, (IP, 1))
            assert 0.9 <= time.monotonic() - start < 3
        finally:
            done.set()
            reader.join(5)
    assert 0 < taken < 60000
