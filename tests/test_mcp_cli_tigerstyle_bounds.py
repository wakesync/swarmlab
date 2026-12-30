"""Boundary checks for MCP and CLI inputs."""

import hashlib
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
from swarmlab.sandbox.patch_guard import inspect_unified_diff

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
    assert cli.main(["gc", "--min-age-s=" + value]) == 1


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


@pytest.mark.parametrize("alias", [True, False])
def test_stop_bound_run(tmp_path: Path, alias: bool) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "tickets.sqlite").touch()
    link = tmp_path / "alias"
    link.symlink_to(run)
    stop = tmp_path / "custom-stop"
    owner = run / "ticket-owner.json"
    owner.write_text(json.dumps(["host", "repo", str(stop)]))
    args = ["tickets", "stop", "--run-dir", str(link if alias else run / ".." / "run")]
    assert cli.main(args) == 0 and stop.exists()
    owner.unlink()
    owner.symlink_to(run / "missing")
    assert cli.main(args) != 0
    assert not (run / "STOP").exists()


def test_output_modes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import errno

    target = tmp_path / "out"
    monkeypatch.setattr(os, "mkdir", Mock(side_effect=OSError(errno.EROFS, "read only")))
    previous = os.umask(0o027)
    try:
        cli._write_file(target, "first")  # pyright: ignore[reportPrivateUsage]
        assert target.stat().st_mode & 0o777 == 0o640
        target.chmod(0o644)
        cli._write_file(target, "second")  # pyright: ignore[reportPrivateUsage]
        assert target.stat().st_mode & 0o777 == 0o644
    finally:
        os.umask(previous)


def test_input_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "x.json"
    target.write_text("{}")
    child = tmp_path / "child"
    child.mkdir()
    monkeypatch.chdir(child)
    Path("file").symlink_to(target)
    Path("dir").symlink_to(tmp_path)
    for path in ("../x.json", "file", "dir/x.json"):
        assert cli._load_json_object(Path(path)) == {}  # pyright: ignore[reportPrivateUsage]
    reader, writer = os.pipe()
    with os.fdopen(reader, "rb") as pipe:
        with os.fdopen(writer, "wb") as stream:
            stream.write(b"{}")
        assert cli._load_json_object(Path(f"/dev/fd/{pipe.fileno()}")) == {}  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(ValueError):
        cli._read_input(target, 1)  # pyright: ignore[reportPrivateUsage]


def test_portable_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "file"
    target.write_bytes(b"x")
    monkeypatch.delattr(os, "O_PATH", raising=False)
    monkeypatch.setattr(tempfile, "gettempdir", Mock(side_effect=OSError))
    for read in (read_file, cli._read_file):  # pyright: ignore[reportPrivateUsage]
        assert read(target, 1) == b"x"
        for limit in (-1, True, server.MAX_BYTES + 1):
            with pytest.raises(ValueError):
                read(target, limit)


def test_response_ids() -> None:
    for text in ("x" * (server.MAX_BYTES + 1), "\n" * (server.MAX_BYTES // 2)):
        reply = json.loads(server.encode({"id": 42, "result": {"content": [{"text": text}]}}))
        assert reply["id"] == 42 and reply["error"]["code"] == -32603
    raw = json.dumps(
        {
            "jsonrpc": "2.0",
            "method": "tools/call",
            "params": {"name": "example", "arguments": {"text": "\ud800"}},
            "id": 42,
        }
    )
    error = server.McpSession(Mock(), require_initialize=False).handle(raw.encode())
    assert (
        error and error["id"] == 42 and json.loads(server.encode(error))["error"]["code"] == -32602
    )


def test_long_frame_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "MAX_MESSAGE_BYTES", 64)
    output = io.BytesIO()
    server.serve_stdio(Mock(), io.BytesIO(b"x" * 150000 + b"\n" + PING + b"\n"), output)
    error, pong = map(json.loads, output.getvalue().splitlines())
    assert "error" in error and pong["result"] == {}


@pytest.mark.parametrize(
    "request_bytes, status",
    [
        (
            b"POST /mcp HTTP/1.1\nHost: localhost\nContent-Type: application/json\nContent-Length: 70000 \t\n\n"
            + PING.ljust(70000),
            200,
        ),
        (
            b"POST /mcp HTTP/1.1\nHost: localhost\nContent-Type: application/json\nContent-Length: 70000\n\r\n"
            + PING.ljust(70000),
            200,
        ),
        (b"POST /mcp HTTP/1.1\r\n" + b"X: a\r\n" * 101 + b"\r\n", 431),
        (b"malformed\r\n\r\n", 400),
    ],
    ids=["lf-ows", "mixed", "header-count", "bad-line"],
)
def test_http_framing(request_bytes: bytes, status: int) -> None:
    with server.McpHttpServer(("127.0.0.1", 0), Mock(), None) as http:
        http.timeout = 2
        worker = threading.Thread(target=http.handle_request)
        worker.start()
        try:
            with socket.create_connection(("127.0.0.1", http.server_port), timeout=3) as client:
                client.sendall(request_bytes)
                with client.makefile("rb") as response:
                    headers, body = response.read(4096).split(b"\r\n\r\n", 1)
                    assert headers.startswith(f"HTTP/1.1 {status} ".encode())
                    assert ("result" if status == 200 else "error") in json.loads(body)
        finally:
            worker.join(timeout=3)


def test_http_disconnect() -> None:
    handler = server._HttpHandler.__new__(server._HttpHandler)  # pyright: ignore[reportPrivateUsage]
    handler.wfile = Mock(write=Mock(side_effect=BrokenPipeError))
    handler.send_error(408)


def test_demo_cleanup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    process, timer, kill = Mock(), Mock(), Mock()
    monkeypatch.setattr(demo.subprocess, "Popen", Mock(return_value=process))
    monkeypatch.setattr(threading, "Timer", Mock(return_value=timer))
    monkeypatch.setattr(os, "killpg", kill)
    process.wait.side_effect = OSError
    with pytest.raises(OSError), demo.StdioClient(tmp_path) as client:
        process.poll.return_value = 0
        client._kill()  # pyright: ignore[reportPrivateUsage]
        kill.assert_not_called()
    timer.cancel.assert_called_once()
    process.stdout.close.assert_called_once()


def test_unicode_limits() -> None:
    for separator in ("\r", "\x85", "\u2028", "\u2029"):
        with pytest.raises(demo.DemoError):
            demo.make_diff("file", separator * 131072, "x")
    record = attested.AttestedEval.model_construct(
        record_id="a" * 64,
        runner_public_key_hex="a" * 64,
        model_id="\ud800",
        bounty_id="b",
        metric_value=1.0,
        log_improvement_score=0.0,
        evaluated_at_utc="now",
        signature_b64="",
    )
    assert not attested.attested_ok(record, frozenset({"a" * 64}))


def test_fdopen_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "file"
    path.write_bytes(b"original")
    failed = Mock(side_effect=MemoryError)
    monkeypatch.setattr(os, "fdopen", failed)
    for read in (read_file, cli._read_file):  # pyright: ignore[reportPrivateUsage]
        with pytest.raises(MemoryError):
            read(path)
        with pytest.raises(OSError):
            os.fstat(failed.call_args.args[0])
    with pytest.raises(MemoryError):
        cli._write_file(path, "replacement")  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(OSError):
        os.fstat(failed.call_args.args[0])
    assert list(tmp_path.iterdir()) == [path] and path.read_bytes() == b"original"


@pytest.mark.parametrize("limit", [-1, True, (8 << 20) + 1])
def test_invalid_input_limit(tmp_path: Path, limit: int) -> None:
    with pytest.raises(ValueError, match="invalid read limit"):
        cli._read_input(tmp_path / "absent", limit)  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize("newline", ["\r\n", "\r"])
def test_patch_newlines(tmp_path: Path, capsys: pytest.CaptureFixture[str], newline: str) -> None:
    payload = tmp_path / "input.json"
    payload.write_text(json.dumps({"problem_id": "p", "base_sha": "a" * 40}))
    patch = tmp_path / "change.diff"
    diff = "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-old\n+new\n"
    patch.write_bytes(diff.replace("\n", newline).encode())
    assert cli.main(["step", "propose", "--input", str(payload), "--patch-file", str(patch)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["patch_diff"] == diff
    assert result["patch_diff_sha256"] == hashlib.sha256(diff.encode()).hexdigest()
    assert inspect_unified_diff(result["patch_diff"], ("x",), ()).ok


@pytest.mark.parametrize("out", ["../x.json", "linkdir/x.json", "linkfile"])
def test_import_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, out: str) -> None:
    results = Path(__file__).resolve().parent / "fixtures" / "flashprove_results_sample.yaml"
    child = tmp_path / "child"
    child.mkdir()
    monkeypatch.chdir(child)
    target = tmp_path / "x.json"
    target.write_text("{}")
    Path("linkfile").symlink_to(target)
    Path("linkdir").symlink_to(tmp_path)
    assert (
        cli.main(
            [
                "import-flashprove",
                "--results-yaml",
                str(results),
                "--base-sha",
                "a" * 40,
                "--ledger",
                "ledger",
                "--out",
                out,
            ]
        )
        == 0
    )
    assert json.loads(target.read_text())["base_sha"] == "a" * 40
    assert Path("linkfile").is_symlink()


@pytest.mark.parametrize("method", ["tools/call", "ping"])
def test_invalid_params_keep_id(method: str) -> None:
    value = "[" * 50 + "0" + "]" * 50 if method == "tools/call" else r'"\ud800"'
    raw = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": "abc",
            "method": method,
            "params": {"arguments": {"x": json.loads(value)}},
        }
    )
    reply = server.McpSession(Mock(), require_initialize=False).handle(raw.encode())
    assert (
        reply
        and reply["id"] == "abc"
        and json.loads(server.encode(reply))["error"]["code"] == -32602
    )
