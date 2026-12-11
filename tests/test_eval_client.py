from __future__ import annotations

import json
import multiprocessing
import socket
import ssl
import threading
import time
from collections.abc import Iterator
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from multiprocessing.context import SpawnProcess
from pathlib import Path
from unittest.mock import MagicMock, Mock, call
from urllib.request import Request

import pytest
from pydantic import ValidationError

from swarmlab.adapters import eval_client as client
from swarmlab.adapters.eval_client import (
    EvalClientError,
    EvalEndpointConfig,
    EvalTransport,
    call_chat_completion,
    detect_refusal,
)


def _wire() -> bytes:
    return b'{"choices":[{"finish_reason":"stop","message":{"content":"42"}}],"usage":{"prompt_tokens":5,"completion_tokens":1,"total_tokens":6,"cost":0.000001000001}}'


def _call(cfg: EvalEndpointConfig, transport: EvalTransport | None = None):
    return call_chat_completion(
        cfg, prompt="question", system_prompt="system", seed=42, max_tokens=8, transport=transport
    )


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com",
        "https://localhost",
        "https://127.1",
        "https://2130706433",
        "https://10.0.0.1",
        "https://169.254.169.254",
        "https://[::ffff:127.0.0.1]",
        "https://[fd00::1]",
        "https://user@example.com",
        "https://example.com/?q=x",
        "https://example.com/#fragment",
    ],
)
def test_reject_unsafe_endpoints(url: str) -> None:
    with pytest.raises(ValidationError):
        EvalEndpointConfig(base_url=url, model="model")


def test_reject_mixed_dns_before_connect(monkeypatch: pytest.MonkeyPatch) -> None:
    def answers(*args: object, **kwargs: object) -> list[object]:
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 0, "", (host, 443))
            for host in ("8.8.8.8", "10.0.0.1")
        ]

    monkeypatch.setattr(socket, "getaddrinfo", answers)
    monkeypatch.setattr(socket, "socket", Mock(side_effect=AssertionError("unvalidated connect")))
    with pytest.raises(ValueError, match="invalid address"):
        client._exchange(Request("https://example.com/v1"), 1, 128, False)


def test_wire_request_cost_and_refusal_rules() -> None:
    cfg = EvalEndpointConfig(
        base_url="https://example.com", model="candidate", api_key="fake-secret"
    )

    def transport(req: Request, timeout: float, limit: int) -> bytes:
        assert req.full_url == "https://example.com/v1/chat/completions"
        assert (timeout, limit) == (cfg.timeout_s, cfg.max_response_bytes)
        assert req.get_header("Authorization") == "Bearer fake-secret"
        assert isinstance(req.data, bytes)
        assert json.loads(req.data) == {
            "model": "candidate",
            "stream": False,
            "temperature": 0,
            "max_tokens": 8,
            "seed": 42,
            "messages": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "question"},
            ],
        }
        return _wire()

    reply = _call(cfg, transport)
    assert reply.cost_usd == Decimal("0.000002")
    assert reply.reported_cost_usd == Decimal("0.000001000001")
    assert reply.content == "42" and reply.total_tokens == 6
    assert "fake-secret" not in cfg.model_dump_json() and "fake-secret" not in repr(cfg)
    assert detect_refusal("") == (False, None)
    assert detect_refusal("They said I cannot help yesterday") == (False, None)
    assert detect_refusal("I'm sorry, I cannot assist with that.") == (True, "declined_assistance")
    assert detect_refusal("", explicit_refusal=True) == (True, "message_refusal")
    assert detect_refusal("", "content_filter") == (True, "content_filter")


@pytest.mark.parametrize(
    "data",
    [
        b"private text",
        b"x" * 256,
        _wire().replace(b'"total_tokens":6', b'"total_tokens":7'),
        _wire().replace(b'"prompt_tokens":5', b'"prompt_tokens":true'),
        _wire().replace(b'"cost":', b'"cost":0.01,"cost":'),
        *(
            _wire().replace(b"0.000001000001", c)
            for c in (
                b"NaN",
                b"Infinity",
                b"-Infinity",
                b"-1e-13",
                b"1e1000000",
                b"1000000",
                b"1e-1000000",
            )
        ),
    ],
)
def test_value_free_errors(data: bytes) -> None:
    cfg = EvalEndpointConfig(base_url="https://example.com", model="model", max_response_bytes=200)
    with pytest.raises(EvalClientError) as error:
        _call(cfg, lambda _req, _timeout, _limit: data)
    assert str(error.value) == "invalid endpoint exchange"
    assert error.value.__context__ is None


@pytest.fixture
def local_server() -> Iterator[tuple[str, list[str]]]:
    paths: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def do_POST(self) -> None:
            paths.append(self.path)
            if self.path.startswith("/redirect"):
                self.send_response(307)
                self.send_header("Location", "/unexpected")
                self.end_headers()
            elif self.path.startswith("/slow"):
                self.send_response(200)
                self.end_headers()
                for _ in range(60):
                    try:
                        self.wfile.write(b"x")
                    except OSError:
                        return
                    time.sleep(0.1)
            else:
                body = self.headers["Host"].encode() if self.path == "/host" else _wire()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", paths
        finally:
            server.shutdown()
            thread.join()


def test_real_transport_no_proxy_redirect_or_oversized_response(
    local_server: tuple[str, list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    url, paths = local_server
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("no_proxy", "")
    cfg = EvalEndpointConfig(base_url=url, model="model", allow_http_localhost=True)
    assert _call(cfg).content == "42"
    with pytest.raises(EvalClientError):
        _call(cfg.model_copy(update={"base_url": url + "/redirect"}))
    with pytest.raises(EvalClientError):
        _call(cfg.model_copy(update={"max_response_bytes": 10}))
    assert paths == ["/v1/chat/completions", "/redirect/chat/completions", "/v1/chat/completions"]


def test_total_deadline_on_trickling_body(local_server: tuple[str, list[str]]) -> None:
    cfg = EvalEndpointConfig(
        base_url=local_server[0] + "/slow", model="model", allow_http_localhost=True, timeout_s=1
    )
    start = time.monotonic()
    with pytest.raises(EvalClientError):
        _call(cfg)
    assert time.monotonic() - start < 3


@pytest.mark.parametrize(
    ("cost", "expected"),
    [(7 * 0.15 / 1e6, "0.000001050001"), (1e-13, "1e-12"), (-0.0, "0")],
)
def test_cost_rounded_up_to_picodollars(cost: float, expected: str) -> None:
    body = _wire().replace(b"0.000001000001", json.dumps(cost).encode())
    cfg = EvalEndpointConfig(base_url="https://example.com", model="m")
    charge = _call(cfg, lambda _r, _t, _n: body).reported_cost_usd
    assert charge is not None and charge == Decimal(expected) and not charge.is_signed()


@pytest.mark.parametrize("key", ["secret\r", "\nsecret", "secret\0suffix"])
def test_reject_header_controls_without_exposing_key(key: str) -> None:
    with pytest.raises(ValidationError) as error:
        EvalEndpointConfig(base_url="https://example.com", model="m", api_key=key)
    assert "secret" not in str(error.value)


@pytest.mark.parametrize("port", ["badport", "99999", ""])
def test_malformed_port_is_value_free(port: str) -> None:
    with pytest.raises(ValidationError, match="invalid endpoint") as error:
        EvalEndpointConfig(base_url=f"https://example.com:{port}", model="m")
    assert not port or port not in str(error.value)


@pytest.mark.parametrize("value", [float("inf"), -float("inf"), float("nan")])
@pytest.mark.parametrize("parameter", ["timeout_s", "temperature"])
def test_non_finite_parameters_rejected_before_dispatch(parameter: str, value: float) -> None:
    with pytest.raises(EvalClientError):
        call_chat_completion(
            EvalEndpointConfig(base_url="https://example.com", model="m"),
            prompt="?",
            system_prompt="",
            max_tokens=1,
            seed=0,
            timeout_s=value if parameter == "timeout_s" else 1,
            temperature=value if parameter == "temperature" else 0,
            transport=lambda _r, _t, _n: pytest.fail("invalid parameters dispatched"),
        )


@pytest.mark.parametrize(
    "text",
    [
        "I'm sorry, but I cannot assist",
        "Sorry, I can't help",
        "I\u2019m sorry, but I can\u2019t comply",
    ],
)
def test_apologetic_refusals(text: str) -> None:
    assert detect_refusal(text) == (True, "declined_assistance")


def test_refusal_field_ignores_whitespace() -> None:
    cfg = EvalEndpointConfig(base_url="https://example.com", model="m")
    for refusal, expected in [(b"  ", False), (b" refused ", True)]:
        wire = _wire().replace(b'"content":', b'"refusal":"' + refusal + b'","content":')
        assert _call(cfg, Mock(return_value=wire)).explicit_refusal is expected


def _loopback_answers(port: int, *hosts: str) -> list[object]:
    return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", (host, port)) for host in hosts]


@pytest.mark.parametrize("reachable", [True, False])
def test_connect_fallback(
    reachable: bool, local_server: tuple[str, list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    server_port = int(local_server[0].rsplit(":", 1)[1])
    attempts: list[object] = []

    class TrackingSocket(socket.socket):
        def connect(self, address: object) -> None:
            attempts.append(address)
            if not reachable or address != ("127.0.0.1", server_port):
                raise ConnectionRefusedError
            super().connect(("127.0.0.1", server_port))

    answers = _loopback_answers(server_port, "127.0.0.2", "127.0.0.1")
    resolver = Mock(return_value=answers)
    monkeypatch.setattr(socket, "getaddrinfo", resolver)
    monkeypatch.setattr(socket, "socket", TrackingSocket)
    req = Request(f"http://localhost:{server_port}/test")
    if reachable:
        assert client._exchange(req, 2, 1024, True) == _wire()
    else:
        with pytest.raises(OSError, match="no validated address reachable"):
            client._exchange(req, 2, 1024, True)
    assert attempts == [("127.0.0.2", server_port), ("127.0.0.1", server_port)]
    resolver.assert_called_once_with("localhost", server_port, type=socket.SOCK_STREAM)


def test_fallback_uses_one_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    answers = _loopback_answers(80, "127.0.0.3", "127.0.0.2", "127.0.0.1")
    sock = MagicMock()
    sock.connect.side_effect = ConnectionRefusedError
    monkeypatch.setattr(socket, "getaddrinfo", Mock(return_value=answers))
    monkeypatch.setattr(socket, "socket", Mock(return_value=sock))
    monkeypatch.setattr(time, "monotonic", Mock(side_effect=[0, 0.25, 0.75, 1.0]))
    with pytest.raises(TimeoutError):
        client._exchange(Request("http://localhost/test"), 1, 256, True)
    assert sock.settimeout.call_args_list == [call(0.75), call(0.25)]
    assert sock.connect.call_args_list == [call(("127.0.0.3", 80)), call(("127.0.0.2", 80))]


@pytest.mark.parametrize(
    ("scheme", "suffix", "expected"),
    [
        ("http", "", "localhost"),
        ("http", ":443", "localhost:443"),
        ("https", "", "localhost"),
        ("https", ":80", "localhost:80"),
    ],
)
def test_emitted_host_header(
    scheme: str,
    suffix: str,
    expected: str,
    tmp_path: Path,
    local_server: tuple[str, list[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    port = int(local_server[0].rsplit(":", 1)[1])
    names: list[str] = []
    monkeypatch.setenv("SSLKEYLOGFILE", str(tmp_path / "tls.log"))

    def wrap(
        context: ssl.SSLContext, sock: socket.socket, *, server_hostname: str
    ) -> socket.socket:
        assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname
        assert context.keylog_filename is None
        names.append(server_hostname)
        return sock  # Exercise the real HTTP serialization on the pinned local socket.

    monkeypatch.setattr(ssl.SSLContext, "wrap_socket", wrap)
    monkeypatch.setattr(
        socket, "getaddrinfo", Mock(return_value=_loopback_answers(port, "127.0.0.1"))
    )
    req = Request(f"{scheme}://localhost{suffix}/host")
    assert client._exchange(req, 2, 256, True) == expected.encode()
    assert not (tmp_path / "tls.log").exists()
    assert names == (["localhost"] if scheme == "https" else [])


@pytest.mark.parametrize("tls", [True, False])
def test_no_address_retry_after_connect(tls: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    port = 443 if tls else 80
    scheme = "https" if tls else "http"
    sock = MagicMock()
    monkeypatch.setattr(
        socket, "getaddrinfo", Mock(return_value=_loopback_answers(port, "127.0.0.1", "127.0.0.2"))
    )
    monkeypatch.setattr(socket, "socket", Mock(return_value=sock))
    if tls:
        monkeypatch.setattr(
            ssl.SSLContext, "wrap_socket", Mock(side_effect=ssl.SSLError("handshake"))
        )
    else:
        sock.sendall.side_effect = OSError("post-connect failure")
    with pytest.raises(ssl.SSLError if tls else OSError):
        client._exchange(Request(f"{scheme}://localhost/test"), 2, 256, True)
    sock.connect.assert_called_once_with(("127.0.0.1", port))


def test_interrupted_start_reaps_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    cls = multiprocessing.get_context("spawn").Process
    start = cls.start
    workers: list[SpawnProcess] = []

    def interrupt(proc: SpawnProcess) -> None:
        start(proc)
        workers.append(proc)
        raise KeyboardInterrupt

    monkeypatch.setattr(cls, "start", interrupt)
    with pytest.raises(KeyboardInterrupt):
        client._transport(Request("http://127.0.0.1:1/"), 1, 128, True)
    assert len(workers) == 1
    with pytest.raises(ValueError, match="closed"):
        workers[0].is_alive()
