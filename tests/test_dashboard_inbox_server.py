"""Loss-curve and decision-inbox routes, HTTP and file bounds, and the static export view."""

from __future__ import annotations

import errno
import gc
import hashlib
import http.client
import json
import os
import re
import select
import selectors
import shutil
import socket
import sys
import threading
import time
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from swarmlab.contracts import EvidenceLevel, MetricDirection, Verdict
from swarmlab.contracts.ledger import LedgerStore
from swarmlab.dashboard import (
    ClusterSimulator,
    DashboardServer,
    DemoSource,
    LossCurveCodec,
    ProxySource,
    StaticExportError,
    UpstreamError,
    export_static_frontier,
    resolve_static,
    verify_static_bundle,
)
from swarmlab.dashboard import loss_curve as view_mod
from swarmlab.dashboard import server as server_mod
from swarmlab.dashboard import static_export as export_mod
from swarmlab.dashboard.bounded_io import open_directory, read_at
from swarmlab.dashboard.loss_curve import LossCurveError, LossCurveSource
from swarmlab.dashboard.server import (
    MAX_REQUEST_HEAD_BYTES,
    MAX_REQUEST_PATH_BYTES,
    read_static,
)
from swarmlab.telemetry import loss_curve_inbox as codec
from swarmlab.telemetry.loss_curve_inbox import (
    DecisionCategory,
    DecisionInbox,
    DecisionItem,
    FrontierPoint,
    FrontierSeries,
    LossCurveDashboard,
    MetricSpec,
    RunKind,
    export_dashboard,
)
from swarmlab.telemetry.loss_curve_ingestor import ingest

NOW = datetime(2026, 1, 5, 12, tzinfo=UTC)
EVIL = "<script>alert(1)</script>\"'><img src=x onerror=alert(2)>"
ROUTES = ("/loss-curve", "/api/loss-curve", "/api/decision-inbox")
# Joined at run time so the repository hygiene scan does not flag this file.
SECRET = "gh" + "p_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"

type Start = Callable[..., DashboardServer]


def _item(name: str, **changes: Any) -> DecisionItem:
    fields: dict[str, Any] = {
        "item_id": name,
        "category": DecisionCategory.SPEC_TRADEOFF,
        "urgency": 1,
        "title": f"Decide {name}",
        "recommendation": "Accept the weaker bound.",
        "impact": "Unblocks two lanes.",
        "cost_usd_micros": 1_500_000,
        "created_at": NOW,
    }
    return DecisionItem(**{**fields, **changes})


def _board(**changes: Any) -> LossCurveDashboard:
    metric = MetricSpec(
        name="Validation loss", direction=MetricDirection.MINIMIZE, baseline=10.0, target=0.0
    )
    points = (
        FrontierPoint(
            point_id="a",
            verdict=Verdict.PASS,
            score=8.0,
            evidence_level=EvidenceLevel.VERIFIED_ORACLE,
            security_acceptance=True,
            receipt_id="receipt-a",
            usd=1.0,
        ),
        FrontierPoint(point_id="b", verdict=Verdict.FAIL, usd=2.0, note=EVIL),
    )
    series = FrontierSeries(
        series_id="full-repeat",
        run_kind=RunKind.REPEAT_TASK,
        ablation_group="full",
        model_version="model-a",
        metric=metric,
        points=points,
    )
    fields: dict[str, Any] = {
        "title": "Nightly frontier",
        "source": "run nightly-7",
        "as_of": NOW,
        "series": (series,),
        "inbox": DecisionInbox(items=(_item("one", title=EVIL),)),
    }
    return LossCurveDashboard(**{**fields, **changes})


@pytest.fixture
def export(tmp_path: Path) -> Path:
    out = tmp_path / "loss"
    export_dashboard(_board(), out)
    return out


@pytest.fixture
def start() -> Iterator[Start]:
    servers: list[DashboardServer] = []

    def run(**options: Any) -> DashboardServer:
        source = DemoSource(ClusterSimulator(seed=3), auto_tick=False)
        server = DashboardServer(source, port=0, **options)
        servers.append(server)
        server.start()
        return server

    yield run
    for server in servers:
        server.stop()


def _get(
    server: DashboardServer, path: str, *, method: str = "GET"
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
    try:
        conn.request(method, path)
        response = conn.getresponse()
        headers = {name.lower(): value for name, value in response.getheaders()}
        return response.status, headers, response.read()
    finally:
        conn.close()


def _raw(server: DashboardServer, request: bytes) -> bytes:
    """Send ``request`` and read until the server closes the connection."""
    with socket.create_connection(("127.0.0.1", server.server_port), timeout=10) as sock:
        sock.sendall(request)
        data = b""
        while chunk := sock.recv(65536):
            data += chunk
    return data


def _httpd(server: DashboardServer) -> server_mod.DashboardHTTPServer:
    assert server._httpd is not None
    return server._httpd


def _handlers(server: DashboardServer) -> list[threading.Thread]:
    httpd = _httpd(server)
    with httpd._active_lock:
        return list(httpd._active)


def _descriptors() -> int:
    gc.collect()  # Sockets that an earlier test dropped must not close between two counts.
    fds = Path("/proc/self/fd")
    return len(os.listdir(fds)) if fds.is_dir() else 0


def _refusal(response: bytes) -> tuple[int, object]:
    head, _, body = response.partition(b"\r\n\r\n")
    assert b"Connection: close" in head
    assert b"application/json" in head
    return int(head.split(b" ")[1]), json.loads(body)


def _assert_refused(server: DashboardServer, *routes: str) -> None:
    for route in routes:
        status, headers, body = _get(server, route)
        assert (status, json.loads(body)) == (503, {"error": "artifact_unavailable"}), route
        assert headers["content-type"] == "application/json"


# Routes --------------------------------------------------------------------


def test_routes_serve_the_verified_export(start: Start, export: Path) -> None:
    server = start(loss_curve_dir=export, loss_curve_codec=codec)
    page = (export / "index.html").read_bytes()
    status, headers, body = _get(server, "/loss-curve?x=1")
    assert (status, body) == (200, page)
    assert headers["content-type"] == "text/html; charset=utf-8"
    assert headers["cache-control"] == "no-store"
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["x-frame-options"] == "DENY"

    status, headers, body = _get(server, "/api/loss-curve")
    assert (status, body) == (200, (export / "dashboard.json").read_bytes())
    assert headers["content-type"] == "application/json"

    status, _, body = _get(server, "/api/decision-inbox")
    view = json.loads(body)
    board = _board()
    assert status == 200
    assert view["origin"] == "dashboard"
    assert view["inbox"] == board.inbox.model_dump(mode="json")
    assert view["derived"]["item_sha256"] == {"one": board.inbox.items[0].sha256()}

    for route in ROUTES:
        status, headers, body = _get(server, route, method="HEAD")
        assert (status, body) == (200, b"")
        assert int(headers["content-length"]) > 0


def test_page_header_policy_is_the_pages_own_and_input_is_escaped(
    start: Start, export: Path
) -> None:
    server = start(loss_curve_dir=export, loss_curve_codec=codec)
    _, headers, body = _get(server, "/loss-curve")
    text = body.decode()
    meta = re.search(r'Content-Security-Policy" content="([^"]+)"', text)
    assert meta is not None
    policy = headers["content-security-policy"]
    assert policy == f"{meta[1]}; frame-ancestors 'none'"
    assert "default-src 'none'" in policy
    assert "unsafe" not in policy
    assert "alert(1)" in text
    assert "<script>alert" not in text
    assert "<img" not in text
    # Other pages keep the console's policy.
    assert _get(server, "/")[1]["content-security-policy"] == server_mod.CSP


def test_unconfigured_routes_are_404(start: Start) -> None:
    server = start()
    for route in ROUTES:
        status, _, body = _get(server, route)
        assert (status, json.loads(body)) == (404, {"error": "not_configured"})


def test_routes_do_not_accept_other_methods(start: Start, export: Path) -> None:
    server = start(loss_curve_dir=export, loss_curve_codec=codec)
    for route in ROUTES:
        status, _, body = _get(server, route, method="POST")
        assert (status, json.loads(body)) == (501, {"error": "method_not_supported"})


def test_a_path_without_a_codec_is_a_configuration_error(tmp_path: Path) -> None:
    source = DemoSource(auto_tick=False)
    with pytest.raises(ValueError, match="need a loss_curve_codec"):
        DashboardServer(source, loss_curve_dir=tmp_path)
    with pytest.raises(ValueError, match="need a loss_curve_codec"):
        DashboardServer(source, inbox_path=tmp_path / "inbox.json")
    with pytest.raises(ValueError, match="needs loss_curve_dir or inbox_path"):
        DashboardServer(source, loss_curve_codec=codec)


def test_ingested_artifacts_are_served(start: Start, tmp_path: Path) -> None:
    episode = {
        "point_id": "p1",
        "arm_id": "full",
        "run_kind": "repeat",
        "metric": {"name": "loss", "direction": "minimize", "baseline": 2.0, "target": 1.0},
        "verdict": "fail",
        "usd": 1.0,
        "recorded_at": "2026-01-05T12:00:00Z",
    }
    episodes = tmp_path / "episodes.jsonl"
    episodes.write_text(json.dumps(episode) + "\n", encoding="utf-8")
    board = ingest([episodes], title="Ingested", source="run one")
    export_dashboard(board, tmp_path / "out")
    server = start(loss_curve_dir=tmp_path / "out", loss_curve_codec=codec)
    status, _, body = _get(server, "/api/loss-curve")
    assert status == 200
    assert json.loads(body)["dashboard"]["title"] == "Ingested"
    assert _get(server, "/loss-curve")[0] == 200


# Refusals ------------------------------------------------------------------


def _forge_number(root: Path) -> None:
    path = root / "dashboard.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["derived"]["series"]["full-repeat"]["best"] = 0.0
    path.write_text(json.dumps(raw, sort_keys=True, indent=1) + "\n", encoding="utf-8")


def _forge_page(root: Path) -> None:
    path = root / "index.html"
    path.write_bytes(path.read_bytes().replace(b"</body>", b"<script>alert(1)</script></body>"))


def _mix_exports(root: Path) -> None:
    other = root.with_name("other")
    export_dashboard(_board(title="Another run"), other)
    shutil.copy(other / "index.html", root / "index.html")


def _symlink_json(root: Path) -> None:
    moved = root.with_name("moved.json")
    (root / "dashboard.json").rename(moved)
    (root / "dashboard.json").symlink_to(moved)


def _symlink_dir(root: Path) -> None:
    moved = root.with_name("moved")
    root.rename(moved)
    root.symlink_to(moved)


def _fifo(root: Path) -> None:
    (root / "index.html").unlink()
    os.mkfifo(root / "index.html")


def _not_utf8(root: Path) -> None:
    (root / "dashboard.json").write_bytes(b"\xff\xfe")


def _deep(root: Path) -> None:
    (root / "dashboard.json").write_bytes(b"[" * 200_000)


def _missing(root: Path) -> None:
    (root / "dashboard.json").unlink()


@pytest.mark.parametrize(
    "corrupt",
    [
        _forge_number,
        _forge_page,
        _mix_exports,
        _symlink_json,
        _symlink_dir,
        _fifo,
        _not_utf8,
        _deep,
        _missing,
    ],
)
def test_corrupt_or_forged_exports_are_refused(
    start: Start, export: Path, corrupt: Callable[[Path], None]
) -> None:
    server = start(loss_curve_dir=export, loss_curve_codec=codec)
    # A good read first, so a cached view cannot hide the change.
    assert _get(server, "/loss-curve")[0] == 200
    corrupt(export)
    _assert_refused(server, *ROUTES)
    assert _get(server, "/healthz")[0] == 200


def test_oversized_artifacts_are_refused(
    start: Start, export: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    size = (export / "dashboard.json").stat().st_size
    server = start(loss_curve_dir=export, loss_curve_codec=codec)
    monkeypatch.setattr(view_mod, "MAX_DASHBOARD_JSON_BYTES", size)
    assert _get(server, "/loss-curve")[0] == 200
    monkeypatch.setattr(view_mod, "MAX_DASHBOARD_JSON_BYTES", size - 1)
    _assert_refused(server, *ROUTES)


def test_private_strings_are_never_served(start: Start, export: Path, tmp_path: Path) -> None:
    clean = (export / "dashboard.json").read_text(encoding="utf-8")
    (export / "dashboard.json").write_text(clean.replace("run nightly-7", SECRET), "utf-8")
    inbox = tmp_path / "inbox.json"
    leaky = DecisionInbox(items=(_item("one", impact=SECRET),))
    inbox.write_text(leaky.model_dump_json(), encoding="utf-8")
    server = start(loss_curve_dir=export, inbox_path=inbox, loss_curve_codec=codec)
    for route in ROUTES:
        status, _, body = _get(server, route)
        assert status == 503
        assert SECRET.encode() not in body


def test_a_page_without_the_strict_policy_is_refused(export: Path) -> None:
    class Weak:
        LossCurveDashboard = LossCurveDashboard
        load_dashboard_json = staticmethod(codec.load_dashboard_json)
        render_dashboard_json = staticmethod(codec.render_dashboard_json)

        def render_dashboard_html(self, board: LossCurveDashboard) -> str:
            page = codec.render_dashboard_html(board)
            return page.replace("script-src 'sha256-", "script-src 'unsafe-inline' 'sha256-")

    weak: LossCurveCodec = Weak()
    page = weak.render_dashboard_html(_board()).encode()
    with pytest.raises(LossCurveError, match="no strict content security policy"):
        view_mod.verify_view(weak, (export / "dashboard.json").read_bytes(), page)


def test_verification_is_cached_only_for_identical_bytes(
    export: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []
    real = view_mod.verify_view

    def counted(*args: Any) -> view_mod.LossCurveView:
        calls.append(1)
        return real(*args)

    monkeypatch.setattr(view_mod, "verify_view", counted)
    source = LossCurveSource(codec, loss_curve_dir=export)
    first = source.view()
    assert source.view() is first
    assert len(calls) == 1
    shutil.rmtree(export)
    export_dashboard(_board(title="Next run"), export)
    second = source.view()
    assert second is not None
    assert b"Next run" in second.page
    assert len(calls) == 2


# Inbox file ----------------------------------------------------------------


def test_inbox_file_replaces_the_exported_inbox_in_json_only(
    start: Start, export: Path, tmp_path: Path
) -> None:
    inbox = tmp_path / "inbox.json"
    live = DecisionInbox(items=(_item("two"), _item("three", urgency=0)))
    inbox.write_text(live.model_dump_json(), encoding="utf-8")
    server = start(loss_curve_dir=export, inbox_path=inbox, loss_curve_codec=codec)
    view = json.loads(_get(server, "/api/decision-inbox")[2])
    assert view["origin"] == "inbox_file"
    assert view["as_of"] is None
    assert [item["item_id"] for item in view["inbox"]["items"]] == ["three", "two"]
    assert view["derived"]["pending"] == 2
    assert view["derived"]["item_sha256"] == {item.item_id: item.sha256() for item in live.items}
    assert _get(server, "/loss-curve")[2] == (export / "index.html").read_bytes()

    # A broken inbox file never falls back to the older exported inbox.
    inbox.write_text("{}x", encoding="utf-8")
    _assert_refused(server, "/api/decision-inbox")
    assert _get(server, "/loss-curve")[0] == 200


def test_inbox_file_alone_leaves_the_curve_unconfigured(start: Start, tmp_path: Path) -> None:
    inbox = tmp_path / "inbox.json"
    inbox.write_text("{}", encoding="utf-8")
    server = start(inbox_path=inbox, loss_curve_codec=codec)
    assert _get(server, "/api/decision-inbox")[0] == 200
    assert _get(server, "/loss-curve")[0] == 404
    assert _get(server, "/api/loss-curve")[0] == 404


@pytest.mark.parametrize(
    "data",
    [
        b"[]",
        b'{"items": [], "items": []}',
        b'{"capacity": true}',
        b'{"capacity": 1000}',
        b'{"extra": 1}',
        b'{"items": [{}]}',
        b"\xff",
        b"",
    ],
)
def test_invalid_inbox_files_are_refused(tmp_path: Path, data: bytes) -> None:
    inbox = tmp_path / "inbox.json"
    inbox.write_bytes(data)
    with pytest.raises(LossCurveError):
        LossCurveSource(codec, inbox_path=inbox).inbox_json()


def test_symlinked_and_oversized_inbox_files_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = tmp_path / "real.json"
    real.write_text("{}", encoding="utf-8")
    link = tmp_path / "link.json"
    link.symlink_to(real)
    with pytest.raises(LossCurveError, match="cannot be read"):
        LossCurveSource(codec, inbox_path=link).inbox_json()
    monkeypatch.setattr(view_mod, "MAX_INBOX_BYTES", 1)
    with pytest.raises(LossCurveError, match="cannot be read"):
        LossCurveSource(codec, inbox_path=real).inbox_json()


# Static files --------------------------------------------------------------


@pytest.fixture
def site(tmp_path: Path) -> Path:
    root = tmp_path / "site"
    (root / "sub").mkdir(parents=True)
    (root / "index.html").write_text("home", encoding="utf-8")
    (root / "sub" / "ok.txt").write_text("fine", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "ok.txt").write_text("private", encoding="utf-8")
    (root / "file.txt").symlink_to(outside / "ok.txt")
    (root / "dir").symlink_to(outside)
    (root / "inner.txt").symlink_to(root / "sub" / "ok.txt")
    return root


def test_traversal_and_symlinks_are_refused_over_http(start: Start, site: Path) -> None:
    server = start(static_dir=site)
    assert _get(server, "/sub/ok.txt")[2] == b"fine"
    for path in (
        "/file.txt",
        "/dir/ok.txt",
        "/inner.txt",
        "/../outside/ok.txt",
        "/%2e%2e/outside/ok.txt",
        "/sub/..%2f..%2foutside/ok.txt",
        "/sub/%00",
        "/" + "a" * 1000,
    ):
        status, _, body = _get(server, path)
        assert (status, json.loads(body)) == (404, {"error": "not_found"}), path


def test_a_symlink_swapped_in_after_the_check_is_not_followed(site: Path, tmp_path: Path) -> None:
    target = resolve_static(site, "/sub/ok.txt")
    assert target is not None
    assert read_static(site, target) == b"fine"
    (site / "sub").rename(tmp_path / "old-sub")
    (site / "sub").symlink_to(tmp_path / "outside")
    with pytest.raises(OSError):
        read_static(site, target)
    (site / "sub").unlink()
    (site / "sub").mkdir()
    (site / "sub" / "ok.txt").symlink_to(tmp_path / "outside" / "ok.txt")
    with pytest.raises(OSError):
        read_static(site, target)


def test_read_at_refuses_ambiguous_parts_and_leaks_no_descriptor(site: Path) -> None:
    before = len(os.listdir("/proc/self/fd")) if Path("/proc/self/fd").is_dir() else 0
    with open_directory(site) as fd:
        assert read_at(fd, ("sub", "ok.txt"), 4) == b"fine"
        for parts in (
            (),
            ("..", "outside"),
            ("sub/ok.txt",),
            ("",),
            ("sub",),
            ("dir", "ok.txt"),
            ("a\0b",),
        ):
            with pytest.raises(OSError):
                read_at(fd, parts, 100)
        with pytest.raises(OSError):
            read_at(fd, ("sub", "ok.txt"), 3)
    if before:
        assert len(os.listdir("/proc/self/fd")) == before


def test_oversized_static_files_and_responses_are_503(
    start: Start, site: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = start(static_dir=site)
    monkeypatch.setattr(server_mod, "MAX_STATIC_FILE_BYTES", 3)
    status, _, body = _get(server, "/index.html")
    assert (status, json.loads(body)) == (503, {"error": "asset_unavailable"})
    monkeypatch.setattr(server_mod, "MAX_RESPONSE_BYTES", 100)
    status, _, body = _get(server, "/api/state")
    assert (status, json.loads(body)) == (503, {"error": "response_too_large"})


# Requests ------------------------------------------------------------------


def test_request_path_limit_is_exact(start: Start) -> None:
    server = start()
    prefix = "/healthz?"
    fits = prefix + "a" * (MAX_REQUEST_PATH_BYTES - len(prefix))
    assert _get(server, fits)[0] == 200
    status, _, body = _get(server, fits + "a")
    assert (status, json.loads(body)) == (414, {"error": "request_path_too_long"})


@pytest.mark.parametrize(
    ("request_bytes", "status", "error"),
    [
        (b"GET /" + b"a" * 100_000 + b" HTTP/1.1\r\n\r\n", 414, "request_path_too_long"),
        (
            b"GET / HTTP/1.1\r\nX: " + b"a" * MAX_REQUEST_HEAD_BYTES + b"\r\n\r\n",
            431,
            "request_headers_too_large",
        ),
        (b"GET / HTTP/1.1\r\n" + b"X: a\r\n" * 101 + b"\r\n", 431, "request_headers_too_large"),
        (b"GET / HTTP/1.1\r\nContent-Length: 5\r\n\r\nhello", 413, "request_body_refused"),
        (b"GET / HTTP/1.1\r\nContent-Length: x\r\n\r\n", 413, "request_body_refused"),
        (
            b"GET / HTTP/1.1\r\nContent-Length: 0\r\nContent-Length: 5\r\n\r\nhello",
            413,
            "request_body_refused",
        ),
        (
            b"GET / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
            413,
            "request_body_refused",
        ),
        (b"GET / HTTP/1.1\r\nExpect: 100-continue\r\n\r\n", 417, "expectation_failed"),
        (b"<b>x</b> / HTTP/1.1\r\n\r\n", 501, "method_not_supported"),
        (b"GET / HTTP/<b>\r\n\r\n", 400, "bad_request"),
        (b"GET http://[ HTTP/1.1\r\n\r\n", 400, "bad_request"),
        (b"GET /\r\n\r\n", 400, "bad_request"),
        (b"GET / HTTP/2.0\r\n\r\n", 505, "http_version_not_supported"),
    ],
    ids=[
        "long-path",
        "long-header",
        "many-headers",
        "body",
        "bad-length",
        "two-lengths",
        "chunked",
        "expect",
        "method",
        "version",
        "bad-url",
        "http-0.9",
        "http-2",
    ],
)
def test_bad_requests_get_a_fixed_refusal_and_close(
    start: Start, request_bytes: bytes, status: int, error: str
) -> None:
    server = start()
    # _refusal parses the whole rest as one JSON body, so a second response would fail it.
    assert _refusal(_raw(server, request_bytes)) == (status, {"error": error})
    assert _get(server, "/healthz")[0] == 200


def test_keep_alive_and_pipelining_still_work(start: Start) -> None:
    server = start()
    one = b"GET /healthz HTTP/1.1\r\nHost: x\r\nContent-Length: 0\r\n\r\n"
    last = b"GET /healthz HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n"
    assert _raw(server, one + one + last).count(b"HTTP/1.1 200 OK") == 3


@pytest.mark.parametrize(
    ("oversized", "status", "error"),
    [
        (b"GET /" + b"a" * (MAX_REQUEST_PATH_BYTES + 100), 414, "request_path_too_long"),
        (
            b"GET / HTTP/1.1\r\nX: " + b"a" * MAX_REQUEST_HEAD_BYTES,
            431,
            "request_headers_too_large",
        ),
    ],
    ids=["path", "head"],
)
def test_a_refusal_after_head_on_the_same_connection_has_its_body(
    start: Start, oversized: bytes, status: int, error: str
) -> None:
    server = start()
    head = b"HEAD /healthz HTTP/1.1\r\nHost: x\r\n\r\n"
    first, _, second = _raw(server, head + oversized).partition(b"\r\n\r\n")
    assert first.startswith(b"HTTP/1.1 200 ")
    assert _refusal(second) == (status, {"error": error})
    fields, _, body = second.partition(b"\r\n\r\n")
    assert f"Content-Length: {len(body)}".encode() in fields.split(b"\r\n")


@pytest.mark.parametrize("failure", [RuntimeError, MemoryError, KeyboardInterrupt])
def test_a_handler_thread_that_cannot_start_is_not_tracked(
    monkeypatch: pytest.MonkeyPatch, failure: type[BaseException]
) -> None:
    def refuse(self: threading.Thread) -> None:
        raise failure

    httpd = server_mod.DashboardHTTPServer(("127.0.0.1", 0), DemoSource(auto_tick=False))
    ours, theirs = socket.socketpair()
    with ours, theirs:
        monkeypatch.setattr(threading.Thread, "start", refuse)
        with pytest.raises(failure):
            httpd.process_request(ours, ("127.0.0.1", 1))
        monkeypatch.undo()
        active = dict(httpd._active)
        httpd._active.clear()
    httpd.server_close()
    assert active == {}


@pytest.mark.slow
def test_dripped_headers_hit_a_total_deadline(start: Start) -> None:
    server = start(client_socket_timeout_seconds=0.5)
    started = time.monotonic()
    with socket.create_connection(("127.0.0.1", server.server_port), timeout=5) as sock:
        sock.sendall(b"GET /healthz HTTP/1.1\r\n")
        sock.settimeout(0.05)
        closed = False
        while not closed and time.monotonic() - started < 5:
            try:
                sock.sendall(b"X")  # Faster than the timeout, so only a total deadline helps.
                closed = sock.recv(1) == b""
            except TimeoutError:
                continue
            except OSError:
                closed = True
    assert closed
    assert time.monotonic() - started < 3


@pytest.mark.slow
def test_connection_cap_drops_extra_clients_and_recovers(start: Start) -> None:
    with pytest.raises(ValueError, match="max_connections"):
        start(max_connections=0)
    server = start(max_connections=1)
    holder = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    holder.request("GET", "/healthz")
    assert holder.getresponse().read()
    with pytest.raises((http.client.HTTPException, OSError)):
        _get(server, "/healthz")
    holder.close()
    deadline = time.monotonic() + 5
    while True:
        try:
            assert _get(server, "/healthz")[0] == 200
            break
        except (http.client.HTTPException, OSError):
            assert time.monotonic() < deadline
            time.sleep(0.02)


@pytest.mark.slow
def test_stop_ends_idle_and_streaming_connections(start: Start) -> None:
    server = start()
    idle = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    idle.request("GET", "/healthz")
    idle.getresponse().read()
    stream = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    stream.request("GET", "/api/events")
    assert stream.getresponse().status == 200
    handlers = _handlers(server)
    assert len(handlers) == 2
    started = time.monotonic()
    server.stop()
    server.stop()  # Stopping twice is harmless.
    assert time.monotonic() - started < 4
    assert not any(thread.is_alive() for thread in handlers)
    idle.close()
    stream.close()


@pytest.mark.slow
def test_dripped_upstream_state_hits_a_total_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server_mod, "UPSTREAM_STATE_SECONDS", 0.3)
    done = threading.Event()
    with socket.create_server(("127.0.0.1", 0)) as listener:

        def drip() -> None:
            connection, _ = listener.accept()
            with connection:
                connection.recv(4096)
                try:
                    connection.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\n")
                    while not done.wait(0.05):
                        connection.sendall(b" ")
                except OSError:
                    return

        thread = threading.Thread(target=drip, daemon=True)
        thread.start()
        started = time.monotonic()
        try:
            with pytest.raises(UpstreamError, match="too long"):
                ProxySource(f"http://127.0.0.1:{listener.getsockname()[1]}").state_bytes()
        finally:
            done.set()
            thread.join(5)
        assert time.monotonic() - started < 3


@contextmanager
def _upstream(
    prefix: bytes, *, drip: bytes = b""
) -> Generator[tuple[ProxySource, threading.Event, threading.Event]]:
    """One-connection coordinator: sends ``prefix``, then stays idle or repeats ``drip``.

    The events tell that the prefix was sent and that the dashboard hung up.
    """
    sent, hung_up = threading.Event(), threading.Event()

    def serve() -> None:
        try:
            connection, _ = listener.accept()
        except OSError:  # The test ended without a call.
            return
        with connection:
            connection.recv(4096)
            connection.sendall(prefix)
            sent.set()
            connection.settimeout(0.05 if drip else 30)
            while True:
                try:
                    if drip:
                        connection.sendall(drip)
                    if connection.recv(4096) == b"":
                        break
                except TimeoutError:
                    if not drip:
                        return
                except OSError:
                    break
            hung_up.set()

    with socket.create_server(("127.0.0.1", 0)) as listener:
        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        try:
            # Long timeouts, so that only the behavior under test can end a call early.
            yield ProxySource(url, timeout_seconds=30), sent, hung_up
        finally:
            with suppress(OSError):
                listener.shutdown(socket.SHUT_RDWR)  # Ends an accept that is still waiting.
            thread.join(5)
        assert not thread.is_alive()


OK = b"HTTP/1.1 200 OK\r\n"
CHUNKED = OK + b"Transfer-Encoding: chunked\r\n\r\n"


@pytest.mark.slow
@pytest.mark.parametrize(
    ("path", "prefix", "status"),
    [
        ("/api/state", b"", 502),
        ("/api/state", b"HTTP/1.1 2", 502),
        ("/api/state", OK + b"Content-Length: 100\r\n\r\n{", 502),
        ("/api/state", CHUNKED + b"5\r\n{", 502),
        ("/api/events", b"", 502),
        ("/api/events", OK + b"\r\n", 502),
        ("/api/events", CHUNKED, 502),
        ("/api/events", OK + b"\r\nevent: state\ndata: {}\n\n", 200),
    ],
    ids=[
        "state-silent",
        "state-status-line",
        "state-body",
        "state-chunk",
        "events-silent",
        "events-no-frame",
        "events-chunked",
        "events-idle",
    ],
)
def test_stop_interrupts_a_blocked_upstream_call(
    capfd: pytest.CaptureFixture[str], path: str, prefix: bytes, status: int
) -> None:
    before = _descriptors()
    with _upstream(prefix) as (source, sent, hung_up):
        server = DashboardServer(source, port=0)
        server.start()
        httpd = _httpd(server)
        client = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
        client.request("GET", path)
        assert sent.wait(5)
        if status == 200:  # The stream is up, and waits for its second frame.
            response = client.getresponse()
            assert response.readline() == b"event: state\n"
        else:
            time.sleep(0.1)
            response = None
        handlers = _handlers(server)
        assert len(handlers) == 1
        assert len(httpd.upstreams._sockets) == 1
        started = time.monotonic()
        server.stop()
        assert time.monotonic() - started < server_mod.SHUTDOWN_GRACE_SECONDS
        assert not handlers[0].is_alive()
        assert not httpd.upstreams._sockets
        assert not httpd._active
        assert hung_up.wait(5)
        response = response or client.getresponse()
        assert response.status == status
        response.read()
        response.close()
        client.close()
        # A handler that gets this far only now may not start another call.
        with pytest.raises(UpstreamError):
            source.state_bytes(httpd.upstreams)
    if before:
        assert _descriptors() == before
    assert "Traceback" not in capfd.readouterr().err


@pytest.mark.slow
def test_shutdown_interrupts_upstream_calls_before_the_server_closes() -> None:
    with _upstream(b"") as (source, sent, hung_up):
        server = DashboardServer(source, port=0)
        server.start()
        try:
            with socket.create_connection(("127.0.0.1", server.server_port), timeout=10) as client:
                client.sendall(b"GET /api/state HTTP/1.1\r\nHost: x\r\n\r\n")
                assert sent.wait(5)
                _httpd(server).shutdown()
                assert hung_up.wait(5)
                assert client.recv(4096).startswith(b"HTTP/1.1 502 ")
        finally:
            server.stop()


@contextmanager
def _listener(*, full: bool) -> Generator[tuple[socket.socket, set[int]]]:
    """Listener that nobody accepts from, and the ports of the clients that fill its queue.

    If it is ``full``, another connect to it stays pending.
    """
    fillers: list[socket.socket] = []
    with socket.create_server(("127.0.0.1", 0), backlog=0 if full else 16) as listener:
        try:
            for _ in range(4 if full else 0):
                filler = socket.socket()
                fillers.append(filler)
                filler.setblocking(False)
                filler.connect_ex(listener.getsockname())
            yield listener, {filler.getsockname()[1] for filler in fillers}
        finally:
            for filler in fillers:
                filler.close()


needs_linux_queue = pytest.mark.skipif(
    sys.platform != "linux", reason="needs Linux listen queue behavior"
)


@pytest.mark.parametrize("full", [False, pytest.param(True, marks=needs_linux_queue)])
@pytest.mark.parametrize("started", [False, True], ids=["before-connect", "after-connect"])
def test_an_interrupt_around_the_start_of_a_connect_ends_the_call(
    full: bool, started: bool
) -> None:
    class Interleaved(server_mod.UpstreamSockets):
        """Interrupts right before or right after the connect is started."""

        def start_connect(self, sock: socket.socket, address: Any) -> int:
            if not started:
                self.interrupt()
            code = super().start_connect(sock, address)
            self.interrupt()
            return code

    before = _descriptors()
    with _listener(full=full) as (listener, filler_ports):
        source = ProxySource(f"http://127.0.0.1:{listener.getsockname()[1]}", timeout_seconds=30)
        upstreams = Interleaved()
        began = time.monotonic()
        with pytest.raises(UpstreamError):
            source.state_bytes(upstreams)
        assert time.monotonic() - began < server_mod.SHUTDOWN_GRACE_SECONDS / 2
        assert not upstreams._sockets

        listener.setblocking(False)
        connected = 0
        while True:
            try:
                connection, peer = listener.accept()
            except BlockingIOError:
                break
            with connection:
                if peer[1] not in filler_ports:
                    connected += 1
                    connection.settimeout(5)
                    assert connection.recv(1) == b""  # Closed without a request.
        # Only a connect that was started before the interrupt can reach the queue.
        assert connected == (1 if started and not full else 0)
    assert _descriptors() == before


@needs_linux_queue
def test_a_connect_that_times_out_leaves_no_descriptors() -> None:
    before = _descriptors()
    with _listener(full=True) as (listener, _):
        upstreams = server_mod.UpstreamSockets()
        url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        began = time.monotonic()
        with pytest.raises(UpstreamError):
            ProxySource(url, timeout_seconds=0.2).state_bytes(upstreams)
        assert 0.15 < time.monotonic() - began < 2
        assert not upstreams._sockets
    assert _descriptors() == before


def test_a_failed_address_is_released_before_the_next_one(monkeypatch: pytest.MonkeyPatch) -> None:
    upstreams = server_mod.UpstreamSockets()
    with _listener(full=False) as (listener, _), socket.socket() as closed:
        closed.bind(("127.0.0.1", 0))  # Bound but not listening, so it refuses.
        found = [
            (socket.AF_INET, socket.SOCK_STREAM, 0, "", sock.getsockname())
            for sock in (closed, closed, listener)
        ]

        def resolve(*args: object, **options: object) -> list[Any]:
            return found

        monkeypatch.setattr(socket, "getaddrinfo", resolve)
        before = _descriptors()
        with (
            upstreams.lease() as lease,
            server_mod._dial("coordinator", 1, 5.0, lease) as sock,
        ):
            assert sock.getpeername() == listener.getsockname()
            assert sock.gettimeout() == 5.0
            assert len(upstreams._sockets) == 1
            if before:  # The connection and its one duplicate.
                assert _descriptors() == before + 2
        assert not upstreams._sockets
        assert _descriptors() == before


class _Dialed(server_mod.UpstreamSockets):
    """Records the address of every connect that :func:`_dial` starts."""

    def __init__(self) -> None:
        super().__init__()
        self.addresses: list[Any] = []

    def start_connect(self, sock: socket.socket, address: Any) -> int:
        self.addresses.append(address)
        return super().start_connect(sock, address)


def _assert_dial_stops(
    monkeypatch: pytest.MonkeyPatch,
    upstreams: _Dialed,
    first: socket.socket,
    *,
    timeout: float,
    code: int | None,
    dialed: int = 1,
) -> None:
    """Dial ``first`` and then a reachable listener, which must never be tried.

    ``code`` is the expected ``errno``, or ``None`` for a :class:`TimeoutError`.
    """
    opened: list[socket.socket] = []

    class Recorded(socket.socket):
        def __init__(self, *args: Any, **options: Any) -> None:
            super().__init__(*args, **options)
            if self.family == socket.AF_INET:  # Not the wakeup pair.
                opened.append(self)

    with _listener(full=False) as (second, _):
        found = [
            (socket.AF_INET, socket.SOCK_STREAM, 0, "", sock.getsockname())
            for sock in (first, second)
        ]

        def resolve(*args: object, **options: object) -> list[Any]:
            return found

        before = _descriptors()
        with monkeypatch.context() as patch, upstreams.lease() as lease:
            patch.setattr(socket, "getaddrinfo", resolve)
            patch.setattr(socket, "socket", Recorded)
            with pytest.raises(TimeoutError if code is None else OSError) as caught:
                server_mod._dial("coordinator", 1, timeout, lease)
        if code is not None:
            assert caught.value.errno == code
        assert upstreams.addresses == [first.getsockname()][:dialed]
        assert len(opened) == dialed
        assert all(sock.fileno() == -1 for sock in opened)
        assert not upstreams._sockets
        assert _descriptors() == before
        second.setblocking(False)
        with pytest.raises(BlockingIOError):
            second.accept()


@needs_linux_queue
def test_an_address_that_uses_up_the_timeout_is_the_last_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _listener(full=True) as (first, _):
        began = time.monotonic()
        _assert_dial_stops(monkeypatch, _Dialed(), first, timeout=0.2, code=None)
        assert 0.15 < time.monotonic() - began < 2


@pytest.mark.parametrize("full", [False, pytest.param(True, marks=needs_linux_queue)])
@pytest.mark.parametrize("started", [False, True], ids=["before-connect", "after-connect"])
def test_an_interrupt_leaves_later_addresses_alone(
    monkeypatch: pytest.MonkeyPatch, full: bool, started: bool
) -> None:
    class Interrupted(_Dialed):
        def start_connect(self, sock: socket.socket, address: Any) -> int:
            if not started:
                self.interrupt()
            code = super().start_connect(sock, address)
            self.interrupt()
            return code

    with _listener(full=full) as (first, _):
        _assert_dial_stops(monkeypatch, Interrupted(), first, timeout=30, code=errno.ECANCELED)


def test_an_expired_deadline_starts_no_connect(monkeypatch: pytest.MonkeyPatch) -> None:
    with _listener(full=False) as (first, _):
        _assert_dial_stops(monkeypatch, _Dialed(), first, timeout=0, code=None, dialed=0)


@pytest.mark.parametrize("late", ["immediate-success", "before-wait", "during-wait"])
def test_a_ready_socket_is_refused_after_the_deadline(
    monkeypatch: pytest.MonkeyPatch, late: str
) -> None:
    now = 100.0

    def expire() -> None:
        nonlocal now
        now = 200.0

    class Ready(_Dialed):
        def start_connect(self, sock: socket.socket, address: Any) -> int:
            assert super().start_connect(sock, address) in (0, errno.EINPROGRESS)
            assert select.select([], [sock], [], 5)[1] == [sock]
            if late != "during-wait":
                expire()
            return 0 if late == "immediate-success" else errno.EINPROGRESS

    class Selector(selectors.DefaultSelector):
        def select(self, timeout: float | None = None) -> list[Any]:
            assert late == "during-wait"  # An expired deadline is not waited for.
            ready = super().select(timeout)
            assert ready
            expire()
            return ready

    monkeypatch.setattr(server_mod, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(selectors, "DefaultSelector", Selector)
    with _listener(full=False) as (first, _):
        _assert_dial_stops(monkeypatch, Ready(), first, timeout=5, code=None)


@pytest.mark.parametrize("failure", [BrokenPipeError, ConnectionResetError])
def test_event_frames_are_closed_if_the_client_leaves_during_the_headers(
    monkeypatch: pytest.MonkeyPatch, start: Start, failure: type[OSError]
) -> None:
    class Frames:
        """Not a generator, because garbage collection would close that one too."""

        def __init__(self) -> None:
            self.closed = threading.Event()

        def __iter__(self) -> Iterator[bytes]:
            return self

        def __next__(self) -> bytes:
            return server_mod.PING_FRAME

        def close(self) -> None:
            self.closed.set()

    def leave(self: server_mod.DashboardRequestHandler) -> None:
        raise failure

    frames = Frames()

    def event_frames(stop: threading.Event) -> Frames:
        return frames

    server = start(max_sse_subscribers=1)
    monkeypatch.setattr(server.source, "event_frames", event_frames)
    monkeypatch.setattr(server_mod.DashboardRequestHandler, "end_headers", leave)
    assert _raw(server, b"GET /api/events HTTP/1.1\r\nHost: x\r\n\r\n") == b""
    assert frames.closed.wait(5)
    slots = _httpd(server).sse_slots
    assert slots.acquire(timeout=5)
    slots.release()


@pytest.mark.slow
@needs_linux_queue
def test_an_interrupt_ends_a_pending_connect() -> None:
    upstreams = server_mod.UpstreamSockets()
    with _listener(full=True) as (listener, _):
        url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        source = ProxySource(url, timeout_seconds=30)
        failures: list[UpstreamError] = []

        def call() -> None:
            try:
                source.state_bytes(upstreams)
            except UpstreamError as exc:
                failures.append(exc)

        thread = threading.Thread(target=call, daemon=True)
        thread.start()
        try:
            time.sleep(0.2)
            assert thread.is_alive()
        finally:
            upstreams.interrupt()
            thread.join(server_mod.SHUTDOWN_GRACE_SECONDS / 2)
        assert not thread.is_alive()
        assert len(failures) == 1
        assert not upstreams._sockets


@pytest.mark.slow
@pytest.mark.parametrize(
    ("prefix", "drip"),
    [
        (OK + b"Content-Length: 100\r\n\r\n{", b""),
        (CHUNKED + b"1\r\n{\r\n", b""),
        # The whole drip is one chunk size line, so it stays inside a single read1 call.
        (CHUNKED, b"0"),
    ],
    ids=["body", "chunked", "chunk-size-line"],
)
def test_one_slow_upstream_read_cannot_outlast_the_state_deadline(
    monkeypatch: pytest.MonkeyPatch, prefix: bytes, drip: bytes
) -> None:
    monkeypatch.setattr(server_mod, "UPSTREAM_STATE_SECONDS", 0.3)
    with _upstream(prefix, drip=drip) as (source, _, hung_up):
        started = time.monotonic()
        with pytest.raises(UpstreamError, match="too long"):
            source.state_bytes()
        assert time.monotonic() - started < 3
        assert hung_up.wait(5)


@pytest.mark.parametrize(
    ("reads", "accepted"),
    [
        ([(1.0, b"{}"), (1.0, b"")], True),
        ([(1.0, b"{}"), (14.0, b"")], False),  # End of file exactly at the deadline.
        ([(1.0, b"{}"), (20.0, b"")], False),
        ([(20.0, b"{}"), (0.0, b"")], False),
    ],
    ids=["in-time", "eof-at-deadline", "late-eof", "late-chunk"],
)
def test_state_that_ends_after_the_deadline_is_refused(
    monkeypatch: pytest.MonkeyPatch, reads: list[tuple[float, bytes]], accepted: bool
) -> None:
    now = 100.0
    pending = iter(reads)

    def read1(limit: int) -> bytes:
        nonlocal now
        seconds, data = next(pending)
        now += seconds
        return data

    reader = SimpleNamespace(deadline=None)
    response: Any = SimpleNamespace(read1=read1, reader=reader)
    monkeypatch.setattr(server_mod, "time", SimpleNamespace(monotonic=lambda: now))
    source = ProxySource("http://127.0.0.1:1")
    if accepted:
        assert source._read_state(response) == b"{}"
    else:
        with pytest.raises(TimeoutError):
            source._read_state(response)
    assert reader.deadline == 100.0 + server_mod.UPSTREAM_STATE_SECONDS


# Static export -------------------------------------------------------------

VIEW_FILES = ("index.html", "dashboard.json", "decision-inbox.json")


@pytest.fixture
def ledger(tmp_path: Path) -> Path:
    root = tmp_path / "ledger"
    LedgerStore(root)
    root.mkdir(exist_ok=True)
    return root


def _tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_static_export_holds_the_verified_view(ledger: Path, export: Path, tmp_path: Path) -> None:
    out = tmp_path / "bundle"
    result = export_static_frontier(ledger, out, loss_curve_dir=export, loss_curve_codec=codec)
    view = out / "loss-curve"
    assert sorted(p.name for p in view.iterdir()) == sorted(VIEW_FILES)
    for name in ("index.html", "dashboard.json"):
        assert (view / name).read_bytes() == (export / name).read_bytes()
    inbox = json.loads((view / "decision-inbox.json").read_bytes())
    assert inbox["inbox"]["items"][0]["item_id"] == "one"
    assert {f"loss-curve/{name}" for name in VIEW_FILES} <= {f[0] for f in result.manifest.files}
    assert (view.stat().st_mode & 0o777, (view / "index.html").stat().st_mode & 0o777) == (
        0o755,
        0o644,
    )
    assert verify_static_bundle(out) == []
    assert verify_static_bundle(out, loss_curve_codec=codec) == []

    again = tmp_path / "again"
    export_static_frontier(ledger, again, loss_curve_dir=export, loss_curve_codec=codec)
    assert _tree(again) == _tree(out)

    # The view can be dropped and added back in place.
    export_static_frontier(ledger, out)
    assert not view.exists()
    assert verify_static_bundle(out, loss_curve_codec=codec) == []
    export_static_frontier(ledger, out, loss_curve_dir=export, loss_curve_codec=codec)
    assert _tree(again) == _tree(out)


@pytest.mark.parametrize("corrupt", [_forge_number, _forge_page, _symlink_json, _missing])
def test_static_export_refuses_a_bad_view_and_keeps_the_old_bundle(
    ledger: Path, export: Path, tmp_path: Path, corrupt: Callable[[Path], None]
) -> None:
    out = tmp_path / "bundle"
    export_static_frontier(ledger, out)
    before = _tree(out)
    corrupt(export)
    with pytest.raises(StaticExportError, match="loss-curve view refused"):
        export_static_frontier(ledger, out, loss_curve_dir=export, loss_curve_codec=codec)
    assert _tree(out) == before
    assert not list(tmp_path.glob(".bundle.staging.*"))


def test_static_export_checks_its_options(
    ledger: Path, export: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "bundle"
    with pytest.raises(StaticExportError, match="go together"):
        export_static_frontier(ledger, out, loss_curve_dir=export)
    with pytest.raises(StaticExportError, match="go together"):
        export_static_frontier(ledger, out, loss_curve_codec=codec)
    with pytest.raises(StaticExportError, match="loss-curve directory and output"):
        export_static_frontier(
            ledger, export / "sub", loss_curve_dir=export, loss_curve_codec=codec
        )
    monkeypatch.setattr(export_mod, "MAX_BUNDLE_FILE_BYTES", 10)
    with pytest.raises(StaticExportError, match="size limit"):
        export_static_frontier(ledger, out)
    assert not out.exists()


def test_static_export_scans_the_view_for_leaks(ledger: Path, tmp_path: Path) -> None:
    # The codec accepts this text. The bundle's own scan is stricter.
    text = "see file:" + "//srv/results"
    source = tmp_path / "loss"
    export_dashboard(_board(source=text), source)
    out = tmp_path / "bundle"
    with pytest.raises(StaticExportError, match="leak check failed"):
        export_static_frontier(ledger, out, loss_curve_dir=source, loss_curve_codec=codec)
    assert not out.exists()


def test_bundle_verification_covers_the_view(ledger: Path, export: Path, tmp_path: Path) -> None:
    out = tmp_path / "bundle"
    export_static_frontier(ledger, out, loss_curve_dir=export, loss_curve_codec=codec)
    page = out / "loss-curve" / "index.html"
    original = page.read_bytes()
    forged = original.replace(b"Nightly", b"Forged!")
    page.write_bytes(forged)
    assert verify_static_bundle(out) == ["loss-curve/index.html: sha256 mismatch"]

    # A forger who also fixes the manifest passes the checksum, but not the codec.
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry = manifest["files"]["loss-curve/index.html"]
    entry["sha256"] = hashlib.sha256(forged).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert verify_static_bundle(out) == []
    assert verify_static_bundle(out, loss_curve_codec=codec) == [
        "loss-curve: index.html does not match dashboard.json"
    ]

    page.unlink()
    assert verify_static_bundle(out) == ["loss-curve/index.html: missing"]
    page.symlink_to(export / "index.html")
    assert verify_static_bundle(out) == ["loss-curve/index.html: symlink inside bundle"]
    with pytest.raises(StaticExportError, match="refusing to replace"):
        export_static_frontier(ledger, out)
    shutil.rmtree(out / "loss-curve")
    assert verify_static_bundle(out) == [
        "manifest.json: file table does not match the bundle file set"
    ]


def test_bundle_verification_does_not_follow_a_directory_swapped_in_after_the_layout_check(
    ledger: Path, export: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "bundle"
    export_static_frontier(ledger, out, loss_curve_dir=export, loss_curve_codec=codec)
    real = export_mod._load_manifest

    def swap(root: Path) -> tuple[dict[str, object] | None, list[str]]:
        loaded = real(root)
        (out / "loss-curve").rename(tmp_path / "moved")
        (out / "loss-curve").symlink_to(tmp_path / "moved")  # Same bytes, so hashes still match.
        return loaded

    monkeypatch.setattr(export_mod, "_load_manifest", swap)
    problems = verify_static_bundle(out)
    assert len(problems) == len(VIEW_FILES)
    assert all(problem.startswith("loss-curve/") for problem in problems)


def test_a_failed_file_wrapper_leaks_no_descriptor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[int] = []

    def refuse(fd: int, mode: str) -> None:
        opened.append(fd)
        raise MemoryError

    monkeypatch.setattr(os, "fdopen", refuse)
    with pytest.raises(MemoryError):
        export_mod._write_new(tmp_path / "new", b"data")
    monkeypatch.undo()
    assert len(opened) == 1
    with pytest.raises(OSError):
        os.fstat(opened[0])


def test_staging_never_writes_through_an_existing_path(tmp_path: Path) -> None:
    victim = tmp_path / "victim"
    victim.write_text("keep", encoding="utf-8")
    link = tmp_path / "link"
    link.symlink_to(victim)
    for path in (victim, link):
        with pytest.raises(FileExistsError):
            export_mod._write_new(path, b"overwritten")
    assert victim.read_text(encoding="utf-8") == "keep"
