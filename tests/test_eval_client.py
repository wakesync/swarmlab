from __future__ import annotations

import json
import socket
import threading
import time
from collections.abc import Iterator
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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
                body = _wire()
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
