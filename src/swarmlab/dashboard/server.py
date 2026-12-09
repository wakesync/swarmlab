"""Stdlib HTTP server for the SwarmLab cluster visualization dashboard.

Serves the static console from ``swarmlab/dashboard/static`` and exposes the
cluster telemetry contract:

- ``GET /api/state``: ``ClusterStateSnapshot`` JSON.
- ``GET /api/events``: Server-Sent Events, ``event: state`` frames.
- ``GET /healthz``: liveness probe.

Two data sources are supported. ``DemoSource`` runs the in-process simulator.
``ProxySource`` forwards to a cluster coordinator with bounded body size,
timeouts, and ``502`` on upstream failure. Upstream redirects and environment
proxies are refused, and SSE frame assembly is bounded in bytes and wall-clock
time.

Inbound sockets carry a timeout and concurrent ``/api/events`` subscribers are
capped (``503`` when full). Liveness is sent as ``event: ping`` frames because
EventSource listeners never observe ``:`` comment lines.
"""

from __future__ import annotations

import json
import mimetypes
import queue
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from email.message import Message
from http.client import HTTPResponse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import IO, Final, Protocol, cast

from swarmlab.dashboard.demo import ClusterSimulator

DEFAULT_HOST: Final = "127.0.0.1"
DEFAULT_PORT: Final = 18920
STATIC_DIR: Final = Path(__file__).resolve().parent / "static"
MAX_UPSTREAM_STATE_BYTES: Final = 8 * 1024 * 1024
MAX_SSE_LINE_BYTES: Final = 8 * 1024 * 1024
UPSTREAM_TIMEOUT_SECONDS: Final = 5.0
STREAM_IDLE_TIMEOUT_SECONDS: Final = 60.0
MAX_SSE_FRAME_SECONDS: Final = 30.0
SSE_READ_CHUNK_BYTES: Final = 64 * 1024
KEEPALIVE_SECONDS: Final = 15.0
CLIENT_SOCKET_TIMEOUT_SECONDS: Final = 15.0
MAX_SSE_SUBSCRIBERS: Final = 32

CONTENT_TYPES: Final = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
    ".png": "image/png",
}

CSP: Final = (
    "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)


class UpstreamError(Exception):
    """Raised when the coordinator upstream is unreachable or misbehaves."""


class DataSource(Protocol):
    """Provider of cluster snapshots and SSE frames."""

    mode: str

    def state_bytes(self) -> bytes:
        """Return the current snapshot as UTF-8 JSON bytes."""
        ...

    def event_frames(self, stop: threading.Event) -> Iterator[bytes]:
        """Yield complete SSE frames (or keepalive comments) until ``stop`` is set."""
        ...


def format_sse(event: str, data: str) -> bytes:
    """Format one SSE frame. ``data`` must be single-line (compact JSON)."""
    return f"event: {event}\ndata: {data}\n\n".encode()


# Comment lines are invisible to EventSource listeners, so liveness is a named event.
PING_FRAME: Final = format_sse("ping", "{}")


def _is_comment_frame(lines: list[bytes]) -> bool:
    return all(line.startswith(b":") for line in lines)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse every 3xx so a coordinator cannot bounce requests to another host."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: Message,
        newurl: str,
    ) -> urllib.request.Request | None:
        return None


def _build_upstream_opener() -> urllib.request.OpenerDirector:
    # ProxyHandler({}) ignores *_proxy environment variables: the coordinator is dialed directly.
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler())


class DemoSource:
    """Serve snapshots from the in-process FlashProve cluster simulator."""

    mode = "demo"

    def __init__(
        self,
        simulator: ClusterSimulator | None = None,
        *,
        interval_seconds: float = 1.0,
        auto_tick: bool = True,
    ) -> None:
        self.simulator = simulator or ClusterSimulator()
        self.interval_seconds = interval_seconds
        self._auto_tick = auto_tick
        self._stop = threading.Event()
        self._cond = threading.Condition()
        self._version = 0
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if not self._auto_tick or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="swarmlab-demo-sim", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def advance(self, seconds: float = 1.0) -> None:
        """Tick the simulator and wake SSE subscribers."""
        self.simulator.tick(seconds)
        with self._cond:
            self._version += 1
            self._cond.notify_all()

    def _run(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            self.advance(self.interval_seconds)

    def state_bytes(self) -> bytes:
        return json.dumps(self.simulator.snapshot(), separators=(",", ":")).encode("utf-8")

    def event_frames(self, stop: threading.Event) -> Iterator[bytes]:
        with self._cond:
            seen = self._version
        yield format_sse("state", self.state_bytes().decode("utf-8"))
        while not stop.is_set() and not self._stop.is_set():
            with self._cond:
                self._cond.wait_for(
                    lambda seen=seen: self._version != seen or stop.is_set() or self._stop.is_set(),
                    timeout=KEEPALIVE_SECONDS,
                )
                changed = self._version != seen
                seen = self._version
            if stop.is_set() or self._stop.is_set():
                return
            if changed:
                yield format_sse("state", self.state_bytes().decode("utf-8"))
            else:
                yield PING_FRAME


class ProxySource:
    """Forward state and events to a cluster coordinator over HTTP."""

    mode = "proxy"

    def __init__(
        self,
        coordinator_url: str,
        *,
        timeout_seconds: float = UPSTREAM_TIMEOUT_SECONDS,
        max_state_bytes: int = MAX_UPSTREAM_STATE_BYTES,
        stream_idle_timeout_seconds: float = STREAM_IDLE_TIMEOUT_SECONDS,
        max_sse_frame_bytes: int = MAX_SSE_LINE_BYTES,
        max_sse_frame_seconds: float = MAX_SSE_FRAME_SECONDS,
        keepalive_seconds: float = KEEPALIVE_SECONDS,
    ) -> None:
        url = coordinator_url.strip()
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("coordinator URL must be an absolute http:// or https:// URL")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("coordinator URL must not embed credentials")
        if parsed.query or parsed.fragment or "?" in url or "#" in url:
            raise ValueError("coordinator URL must not include a query string or fragment")
        try:
            _ = parsed.port
        except ValueError as exc:
            raise ValueError("coordinator URL has an invalid port") from exc
        if not parsed.hostname:
            raise ValueError("coordinator URL must include a host")
        if min(timeout_seconds, stream_idle_timeout_seconds, max_sse_frame_seconds) <= 0:
            raise ValueError("timeouts must be positive")
        if max_state_bytes <= 0 or max_sse_frame_bytes <= 0:
            raise ValueError("size limits must be positive")
        self.base_url = url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_state_bytes = max_state_bytes
        self.stream_idle_timeout_seconds = stream_idle_timeout_seconds
        self.max_sse_frame_bytes = max_sse_frame_bytes
        self.max_sse_frame_seconds = max_sse_frame_seconds
        self.keepalive_seconds = keepalive_seconds
        self._opener = _build_upstream_opener()

    def _open(self, path: str, accept: str) -> HTTPResponse:
        request = urllib.request.Request(
            self.base_url + path, headers={"Accept": accept}, method="GET"
        )
        try:
            response = cast(HTTPResponse, self._opener.open(request, timeout=self.timeout_seconds))
        except urllib.error.HTTPError as exc:
            # Non-2xx, including every refused 3xx redirect.
            exc.close()
            raise UpstreamError(f"upstream status {exc.code}") from exc
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise UpstreamError(f"upstream request failed: {type(exc).__name__}") from exc
        if response.status != 200:
            response.close()
            raise UpstreamError(f"upstream status {response.status}")
        return response

    def state_bytes(self) -> bytes:
        response = self._open("/api/state", "application/json")
        try:
            body = response.read(self.max_state_bytes + 1)
        except OSError as exc:
            raise UpstreamError("upstream read failed") from exc
        finally:
            response.close()
        if len(body) > self.max_state_bytes:
            raise UpstreamError("upstream state exceeds size limit")
        try:
            parsed: object = json.loads(body)
        except ValueError as exc:
            raise UpstreamError("upstream state is not valid JSON") from exc
        if not isinstance(parsed, dict):
            raise UpstreamError("upstream state is not a JSON object")
        return json.dumps(parsed, separators=(",", ":")).encode("utf-8")

    def event_frames(self, stop: threading.Event) -> Iterator[bytes]:
        """Relay upstream SSE frames.

        One frame (its complete lines plus any partial line) may not exceed
        ``max_sse_frame_bytes`` and must finish within ``max_sse_frame_seconds``
        of the moment assembly started, so a slow-drip upstream cannot pin a
        worker thread. Comment-only frames become ``event: ping`` frames,
        throttled to one per ``keepalive_seconds``.
        """
        response = self._open("/api/events", "text/event-stream")
        sock = getattr(getattr(response, "fp", None), "raw", None)
        sock = getattr(sock, "_sock", None)
        stream_sock = sock if isinstance(sock, socket.socket) else None
        try:
            buffer = bytearray()
            pending: list[bytes] = []
            pending_size = 0
            frame_started: float | None = None
            # The first frame relayed must be real data, so pings only follow a quiet interval.
            last_yield = time.monotonic()
            while not stop.is_set():
                newline = buffer.find(b"\n")
                while newline >= 0:
                    line = bytes(buffer[: newline + 1])
                    del buffer[: newline + 1]
                    newline = buffer.find(b"\n")
                    if line not in (b"\n", b"\r\n"):
                        pending.append(line)
                        pending_size += len(line)
                        continue
                    frame, pending, pending_size = pending, [], 0
                    frame_started = None
                    if not frame:
                        continue
                    if not _is_comment_frame(frame):
                        last_yield = time.monotonic()
                        yield b"".join(frame) + b"\n"
                    elif time.monotonic() - last_yield >= self.keepalive_seconds:
                        last_yield = time.monotonic()
                        yield PING_FRAME
                if pending_size + len(buffer) > self.max_sse_frame_bytes:
                    return
                timeout = self.stream_idle_timeout_seconds
                if pending or buffer:
                    now = time.monotonic()
                    if frame_started is None:
                        frame_started = now
                    remaining = self.max_sse_frame_seconds - (now - frame_started)
                    if remaining <= 0:
                        return
                    timeout = min(timeout, remaining)
                if stream_sock is not None:
                    stream_sock.settimeout(timeout)
                try:
                    chunk = response.read1(SSE_READ_CHUNK_BYTES)
                except (TimeoutError, OSError, ValueError):
                    # Upstream idle or frame budget exhausted: end so the client reconnects.
                    return
                if not chunk:
                    return
                buffer += chunk
        finally:
            response.close()


def resolve_static(static_dir: Path, url_path: str) -> Path | None:
    """Map a URL path to a file strictly inside ``static_dir`` or return ``None``."""
    decoded = urllib.parse.unquote(url_path)
    if "\0" in decoded or "\\" in decoded:
        return None
    relative = decoded.lstrip("/") or "index.html"
    parts = relative.split("/")
    if any(part in ("", ".", "..") or part.startswith(".") for part in parts):
        return None
    root = static_dir.resolve()
    candidate = (root / relative).resolve()
    if not candidate.is_relative_to(root) or not candidate.is_file():
        return None
    return candidate


class DashboardHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        address: tuple[str, int],
        source: DataSource,
        static_dir: Path = STATIC_DIR,
        *,
        client_socket_timeout_seconds: float | None = CLIENT_SOCKET_TIMEOUT_SECONDS,
        max_sse_subscribers: int = MAX_SSE_SUBSCRIBERS,
    ) -> None:
        if client_socket_timeout_seconds is not None and client_socket_timeout_seconds <= 0:
            raise ValueError("client_socket_timeout_seconds must be positive")
        if max_sse_subscribers < 1:
            raise ValueError("max_sse_subscribers must be at least 1")
        self.source = source
        self.static_dir = static_dir
        self.client_socket_timeout_seconds = client_socket_timeout_seconds
        self.max_sse_subscribers = max_sse_subscribers
        self.sse_slots = threading.BoundedSemaphore(max_sse_subscribers)
        self.stop_event = threading.Event()
        super().__init__(address, DashboardRequestHandler)

    def shutdown(self) -> None:
        self.stop_event.set()
        super().shutdown()


class DashboardRequestHandler(BaseHTTPRequestHandler):
    server_version = "swarmlab-dashboard"
    sys_version = ""
    protocol_version = "HTTP/1.1"

    def setup(self) -> None:
        super().setup()
        # Bound slow request lines/headers, idle keep-alive, and writes to clients that stop
        # reading. SSE handlers only write after the headers, so live streams are unaffected.
        timeout = self._server.client_socket_timeout_seconds
        if timeout is not None:
            cast(socket.socket, self.request).settimeout(timeout)

    def log_message(self, format: str, *args: object) -> None:
        return

    @property
    def _server(self) -> DashboardHTTPServer:
        return cast(DashboardHTTPServer, self.server)

    def _common_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")

    def _send_bytes(
        self, status: int, body: bytes, content_type: str, *, head: bool = False
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self._common_headers()
        if content_type.startswith("text/html"):
            self.send_header("Content-Security-Policy", CSP)
        self.end_headers()
        if not head:
            self.wfile.write(body)

    def _send_json(self, status: int, payload: dict[str, object], *, head: bool = False) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self._send_bytes(status, body, "application/json", head=head)

    def do_HEAD(self) -> None:
        self._dispatch(head=True)

    def do_GET(self) -> None:
        self._dispatch(head=False)

    def _dispatch(self, *, head: bool) -> None:
        path = urllib.parse.urlsplit(self.path).path
        if path == "/healthz":
            self._send_json(200, {"status": "ok", "mode": self._server.source.mode}, head=head)
            return
        if path == "/api/state":
            try:
                body = self._server.source.state_bytes()
            except UpstreamError:
                self._send_json(502, {"error": "upstream_unavailable"}, head=head)
                return
            self._send_bytes(200, body, "application/json", head=head)
            return
        if path == "/api/events":
            if head:
                self._send_bytes(200, b"", "text/event-stream; charset=utf-8", head=True)
                return
            self._stream_events()
            return
        if path.startswith("/api/"):
            self._send_json(404, {"error": "not_found"}, head=head)
            return
        target = resolve_static(self._server.static_dir, path)
        if target is None:
            self._send_json(404, {"error": "not_found"}, head=head)
            return
        content_type = CONTENT_TYPES.get(target.suffix.lower())
        if content_type is None:
            guessed, _ = mimetypes.guess_type(target.name)
            content_type = guessed or "application/octet-stream"
        self._send_bytes(200, target.read_bytes(), content_type, head=head)

    def _stream_events(self) -> None:
        slots = self._server.sse_slots
        if not slots.acquire(blocking=False):
            self.close_connection = True
            self._send_json(503, {"error": "too_many_subscribers"})
            return
        try:
            self._relay_events()
        finally:
            slots.release()

    def _relay_events(self) -> None:
        source = self._server.source
        stop = self._server.stop_event
        frames = source.event_frames(stop)
        try:
            first = next(frames)
        except UpstreamError:
            self._send_json(502, {"error": "upstream_unavailable"})
            return
        except StopIteration:
            self._send_json(502, {"error": "upstream_closed"})
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self._common_headers()
        self.end_headers()
        self.close_connection = True
        try:
            self.wfile.write(first)
            self.wfile.flush()
            for frame in frames:
                self.wfile.write(frame)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError, UpstreamError):
            return
        finally:
            frames_close = getattr(frames, "close", None)
            if callable(frames_close):
                frames_close()


class DashboardServer:
    """Lifecycle wrapper that runs the dashboard HTTP server on a background thread."""

    def __init__(
        self,
        source: DataSource,
        *,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        static_dir: Path = STATIC_DIR,
        client_socket_timeout_seconds: float | None = CLIENT_SOCKET_TIMEOUT_SECONDS,
        max_sse_subscribers: int = MAX_SSE_SUBSCRIBERS,
    ) -> None:
        self.source = source
        self.host = host
        self.port = port
        self.static_dir = static_dir
        self.client_socket_timeout_seconds = client_socket_timeout_seconds
        self.max_sse_subscribers = max_sse_subscribers
        self._httpd: DashboardHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def server_port(self) -> int:
        if self._httpd is not None:
            return int(self._httpd.server_address[1])
        return self.port

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.server_port}"

    def start(self) -> None:
        if self._httpd is not None:
            return
        self._httpd = DashboardHTTPServer(
            (self.host, self.port),
            self.source,
            self.static_dir,
            client_socket_timeout_seconds=self.client_socket_timeout_seconds,
            max_sse_subscribers=self.max_sse_subscribers,
        )
        if isinstance(self.source, DemoSource):
            self.source.start()
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.1},
            name="swarmlab-dashboard",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        if isinstance(self.source, DemoSource):
            self.source.stop()
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def serve_forever(self) -> None:
        """Block the calling thread until interrupted."""
        self.start()
        done = queue.Queue[None]()
        try:
            done.get()
        finally:
            self.stop()

    def __enter__(self) -> DashboardServer:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.stop()
