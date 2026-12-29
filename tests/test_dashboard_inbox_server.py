"""Loss-curve and decision-inbox routes, HTTP and file bounds, and the static export view."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import shutil
import socket
import threading
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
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
        for parts in ((), ("..", "outside"), ("sub/ok.txt",), ("",), ("sub",), ("dir", "ok.txt")):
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
    before = set(threading.enumerate())
    idle = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    idle.request("GET", "/healthz")
    idle.getresponse().read()
    stream = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    stream.request("GET", "/api/events")
    assert stream.getresponse().status == 200
    handlers = set(threading.enumerate()) - before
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


def test_staging_never_writes_through_an_existing_path(tmp_path: Path) -> None:
    victim = tmp_path / "victim"
    victim.write_text("keep", encoding="utf-8")
    link = tmp_path / "link"
    link.symlink_to(victim)
    for path in (victim, link):
        with pytest.raises(FileExistsError):
            export_mod._write_new(path, b"overwritten")
    assert victim.read_text(encoding="utf-8") == "keep"
