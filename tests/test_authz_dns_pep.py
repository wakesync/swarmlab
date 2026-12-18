import base64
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
from typing import Any

import pytest

from swarmlab.cluster import ed25519
from swarmlab.sandbox.authz_pep import STEWARD, SandboxIdentityRegistry, SwarmlabAuthzEngine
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
def live(engine: SwarmlabAuthzEngine, monkeypatch: pytest.MonkeyPatch) -> Iterator[ssl.SSLContext]:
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
        config.write_text(generate(True, runtime_dir=root, bind_address=IP))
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
                    with socket.create_connection((IP, 19101), timeout=1):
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
        f"{method} {path} HTTP/1.1\r\nHost: {host}\r\nx-swarmlab-fake: fake\r\nx-pep-ip: fake\r\nx-tunnel-source: fake\r\nx-tunnel-sni: example.org\r\nx-swarmlab-pinned-dst: fake\r\nx-envoy-original-dst-host: fake\r\nConnection: close\r\n\r\n".encode()
    )
    data = b""
    while block := s.recv(4096):
        data += block
        if method == "CONNECT" and b"\r\n\r\n" in data:
            break
    return data


@pytest.mark.slow
def test_live_19101(live: ssl.SSLContext, engine: SwarmlabAuthzEngine) -> None:
    engine.registry.bind(IP, "sb", 2, token(profile="web-scrape-bulk"))
    with socket.create_connection((IP, 19101), 3) as s:
        data = request(s)
        assert data.startswith(b"HTTP/1.1 200"), data
        assert (
            b"x-swarmlab-" not in data
            and b"x-pep-" not in data
            and b"x-tunnel-" not in data
            and b"x-envoy-original-dst-host" not in data
        )
    with socket.create_connection((IP, 19101), 3) as s:
        assert b"403" in request(s, "other.org")[:15]


@pytest.mark.slow
def test_live_19103(live: ssl.SSLContext, engine: SwarmlabAuthzEngine) -> None:
    def call(host: str) -> bytes:
        with live.wrap_socket(
            socket.create_connection((IP, 19103), 3), server_hostname=STEWARD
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
def test_live_19102(live: ssl.SSLContext) -> None:
    with socket.create_connection((IP, 19102), 3) as s:
        data = request(s, HOST + ":443", "CONNECT")
        assert data.startswith(b"HTTP/1.1 200"), data
        with live.wrap_socket(s, server_hostname=HOST) as client:
            assert b"200" in request(client)[:15]
    for host, method in [("other.org:443", "CONNECT"), (HOST, "GET")]:
        with socket.create_connection((IP, 19102), 3) as s:
            assert b"403" in request(s, host, method)[:15]


@pytest.mark.slow
def test_live_19100(live: ssl.SSLContext, engine: SwarmlabAuthzEngine) -> None:
    with live.wrap_socket(socket.create_connection((IP, 19100), 3), server_hostname=HOST) as s:
        assert b"200" in request(s)[:15]
    live.check_hostname = False

    def deny(host: str | None) -> None:
        with (
            socket.create_connection((IP, 19100), 3) as s,
            pytest.raises((ssl.SSLEOFError, ConnectionResetError)),
        ):
            live.wrap_socket(s, server_hostname=host)

    deny(None)
    deny("other.org")
    with socket.create_connection((IP, 19100), 3) as s:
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


def test_dns_wire(engine: SwarmlabAuthzEngine) -> None:
    stub = SyntheticDnsStub(engine)
    mixed = query("EXAMPLE.org")
    q = struct.pack("!6H", 7, 0x130, 1, 0, 0, 1) + mixed[12:]
    opt = struct.pack("!BHHIH", 0, 41, 1232, 0x8000, 4) + b"\0\x0c\0\0"
    assert question(q + opt) == (HOST, 1, len(q))
    reply = stub.reply(q + opt, IP)
    assert reply[:12] == struct.pack("!6H", 7, 0x8180, 1, 1, 0, 0)
    assert reply[12:] == mixed[12:] + stub.reply(query(), IP)[len(mixed) :]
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
