"""Boundary checks for MCP and CLI inputs."""

import io
import json
import os
import socket
import tempfile
import threading
from pathlib import Path
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from swarmlab import cli
from swarmlab.mcp import attested, contributor_doctor, demo, prescreen, server
from swarmlab.mcp._mcp_bounded import read_file
from swarmlab.mcp.models import McpError

PING = b'{"jsonrpc":"2.0","method":"ping","id":1}'


@pytest.mark.parametrize(
    "raw",
    [
        b"[",
        b"[]",
        b"[" * 50 + b"0" + b"]" * 50,
        b'{"id":"\\ud800"}',
        b'{"v":1e999}',
        b'{"a":1,"a":2}',
        b"\xff",
        b"[" + b"0," * 100000 + b"0]",
    ],
)
def test_bad_rpc(raw: bytes) -> None:
    session = server.McpSession(Mock())
    reply = session.handle(raw)
    assert reply and "error" in reply
    assert session.handle(PING) == {"jsonrpc": "2.0", "id": 1, "result": {}}


def test_frame_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "MAX_MESSAGE_BYTES", 64)
    out = io.BytesIO()
    server.serve_stdio(
        Mock(), io.BytesIO(PING.ljust(62) + b"\n" + PING.ljust(64) + b"\n" + PING + b"\n"), out
    )
    assert ["error" in json.loads(line) for line in out.getvalue().splitlines()] == [
        False,
        True,
        False,
    ]
    assert "error" in json.loads(server.encode({"result": "\udfff"}))
    assert "error" in json.loads(server.encode({"result": "x" * (server.MAX_BYTES + 1)}))


def test_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    link = tmp_path / "alias"
    root = tmp_path / "root"
    root.mkdir()
    link.symlink_to(root)
    monkeypatch.setattr(tempfile, "tempdir", str(link))
    target = link / "dir" / "file"
    cli._write_file(target, "abc")  # pyright: ignore[reportPrivateUsage]
    target.parent.chmod(0o311)
    try:
        assert read_file(target, 4) == b"abc"
        with pytest.raises(ValueError):
            read_file(target, 2)
    finally:
        target.parent.chmod(0o700)
    alias = link / "other"
    alias.symlink_to(target)
    with pytest.raises(OSError):
        cli._write_file(alias, "bad")  # pyright: ignore[reportPrivateUsage]
    os.mkfifo(link / "fifo")
    for path in (alias, link / "fifo", link / "..", Path(".")):
        with pytest.raises(OSError):
            read_file(path)
    assert target.read_text() == "abc"


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "-1", "1e999"])
def test_gc_numbers(value: str) -> None:
    assert cli.main(["gc", "--min-age-s=" + value]) == 2


@pytest.mark.parametrize(
    "text", ['{"x":NaN}', '{"x":1e999}', '{"x":"\\ud800"}', "[" * 60 + "0" + "]" * 60]
)
def test_cli_json(text: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO(text))
    with pytest.raises(ValueError):
        cli._load_json_object(None, allow_stdin=True)  # pyright: ignore[reportPrivateUsage]


def test_local_limits(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        contributor_doctor.diagnose_submission(tmp_path / "missing", "p", max_patch_bytes=True)
    with pytest.raises(ValueError):
        contributor_doctor.diagnose_submission(
            tmp_path / "missing", "p", allowed_paths=["a"] * 1025
        )
    with pytest.raises(demo.DemoError):
        demo.make_diff("p", "a", "x" * 1048577)
    with pytest.raises(McpError):
        prescreen.canonical_patch("x" * (prescreen.MAX_PATCH_BYTES + 1))
    assert (
        len(prescreen.canonical_patch("x" * (prescreen.MAX_PATCH_BYTES - 1)))
        == prescreen.MAX_PATCH_BYTES
    )
    with pytest.raises(McpError):
        prescreen.canonical_patch("\ud800")
    with pytest.raises(ValueError):
        attested.AttestedEvalImporter(Mock(), ("a" * 64 for _ in range(1025)))
    with pytest.raises(ValidationError):
        attested.AttestedEval(
            record_id="a" * 64,
            runner_public_key_hex="a" * 64,
            model_id="m",
            bounty_id="b",
            metric_value=1.0,
            log_improvement_score=0.0,
            evaluated_at_utc="now",
            signature_b64="x" * 89,
        )


@pytest.mark.parametrize(
    ("headers", "code"),
    [
        (b"Content-Length: 1\r\nContent-Length: 1", 400),
        (b"Transfer-Encoding: chunked\r\nContent-Length: 1", 400),
        (b"Content-Length: 2097153", 413),
        (b"X: " + b"x" * 33000 + b"\r\nY: " + b"y" * 33000, 431),
    ],
    ids=["duplicate", "transfer", "body", "headers"],
)
def test_http_limits(headers: bytes, code: int) -> None:
    with server.McpHttpServer(("127.0.0.1", 0), Mock(), None) as http:
        http.timeout = 2
        worker = threading.Thread(target=http.handle_request)
        worker.start()
        try:
            with socket.create_connection(("127.0.0.1", http.server_port), timeout=3) as client:
                client.sendall(
                    b"POST /mcp HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
                    + headers
                    + b"\r\n\r\n"
                )
                with client.makefile("rb") as response:
                    assert response.readline().startswith(f"HTTP/1.1 {code} ".encode())
                    body = response.read(4096).split(b"\r\n\r\n", 1)[1]
                    assert "error" in json.loads(body)
        finally:
            worker.join(timeout=3)


def test_bounded_stdin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "_MAX_BYTES", 16)
    monkeypatch.setattr("sys.stdin", io.StringIO("{}".ljust(17)))
    with pytest.raises(ValueError, match="too large"):
        cli._load_json_object(None, allow_stdin=True)  # pyright: ignore[reportPrivateUsage]
