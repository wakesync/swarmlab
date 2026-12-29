"""Stdlib HTTP server for the SwarmLab cluster visualization dashboard.

Serves the static console from ``swarmlab/dashboard/static`` and exposes the
cluster telemetry contract:

- ``GET /api/state``: ``ClusterStateSnapshot`` JSON.
- ``GET /api/events``: Server-Sent Events, ``event: state`` frames.
- ``GET /healthz``: liveness probe.
- ``GET /loss-curve``: verified loss-curve and decision-inbox page.
- ``GET /api/loss-curve``: the ``dashboard.json`` behind that page.
- ``GET /api/decision-inbox``: decision inbox JSON.

The last three answer ``404`` when not configured and ``503`` when the artifact is
missing or does not verify (see :mod:`swarmlab.dashboard.loss_curve`).

Two data sources are supported. ``DemoSource`` runs the in-process simulator.
``ProxySource`` forwards to a cluster coordinator with bounded body size,
timeouts, and ``502`` on upstream failure. Upstream redirects and environment
proxies are refused, and SSE frame assembly is bounded in bytes and wall-clock
time.

Inbound sockets carry a timeout and concurrent ``/api/events`` subscribers are
capped (``503`` when full). Liveness is sent as ``event: ping`` frames because
EventSource listeners never observe ``:`` comment lines.

Request line, header block, response size, connection count and the time to receive a
request head are all bounded. Request bodies are refused. Static files are read without
following symlinks. Stopping the server also interrupts its running upstream calls.
"""

from __future__ import annotations

import contextlib
import errno
import io
import json
import mimetypes
import os
import queue
import selectors
import socket
import ssl
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Generator, Iterator
from email.message import Message
from functools import partial
from http.client import HTTPS_PORT, HTTPConnection, HTTPException, HTTPResponse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import IO, Any, Final, Protocol, cast

from swarmlab.dashboard.bounded_io import open_directory, read_at
from swarmlab.dashboard.demo import ClusterSimulator
from swarmlab.dashboard.loss_curve import (
    LossCurveCodec,
    LossCurveError,
    LossCurveSource,
    loss_curve_source,
)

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
MAX_CONNECTIONS: Final = 128
MAX_REQUEST_PATH_BYTES: Final = 2048
# Room for the method, two spaces, the protocol version and the line ending.
MAX_REQUEST_LINE_BYTES: Final = MAX_REQUEST_PATH_BYTES + 32
MAX_REQUEST_HEAD_BYTES: Final = 32 * 1024
MAX_STATIC_FILE_BYTES: Final = 8 * 1024 * 1024
MAX_RESPONSE_BYTES: Final = 64 * 1024 * 1024
UPSTREAM_STATE_SECONDS: Final = 15.0
SHUTDOWN_GRACE_SECONDS: Final = 2.0
LINGER_SECONDS: Final = 1.0
LINGER_BYTES: Final = 256 * 1024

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


ERROR_NAMES: Final = {
    400: "bad_request",
    413: "request_body_refused",
    414: "request_path_too_long",
    417: "expectation_failed",
    431: "request_headers_too_large",
    501: "method_not_supported",
    505: "http_version_not_supported",
}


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


class UpstreamSockets:
    """Sockets of running upstream calls, so that another thread can end those calls.

    It keeps duplicates of connected sockets: shutting one down ends the connection even after
    TLS took over the original, and a descriptor number reused by another thread is never
    touched. A pending connect is represented by one end of a socket pair instead.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sockets: set[socket.socket] = set()
        self._interrupted = False

    def _refuse_if_interrupted(self) -> None:
        if self._interrupted:
            raise OSError(errno.ECANCELED, "the server is stopping")

    @contextlib.contextmanager
    def lease(self) -> Generator[UpstreamLease]:
        """Yield a lease whose sockets stay registered until the end of the ``with`` block."""
        held: list[socket.socket] = []
        try:
            yield UpstreamLease(self, held)
        finally:
            with self._lock:
                self._sockets.difference_update(held)
                for duplicate in held:
                    duplicate.close()

    def hold(self, sock: socket.socket, held: list[socket.socket]) -> None:
        """Register a duplicate of a connected socket, and add it to ``held``."""
        with self._lock:
            self._refuse_if_interrupted()
            duplicate = sock.dup()
            held.append(duplicate)
            self._sockets.add(duplicate)

    @contextlib.contextmanager
    def wakeup(self) -> Generator[socket.socket]:
        """Yield a socket that becomes readable when :meth:`interrupt` runs."""
        reader, writer = socket.socketpair()
        with reader, writer:
            with self._lock:
                self._refuse_if_interrupted()
                self._sockets.add(writer)
            try:
                yield reader
            finally:
                with self._lock:
                    self._sockets.discard(writer)

    def start_connect(self, sock: socket.socket, address: Any) -> int:
        """Start a nonblocking connect, unless interrupted. No interrupt fits in between."""
        with self._lock:
            self._refuse_if_interrupted()
            return sock.connect_ex(address)

    def interrupt(self) -> None:
        """End every running call, and refuse new ones from now on."""
        with self._lock:
            self._interrupted = True
            for sock in self._sockets:
                with contextlib.suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)


class UpstreamLease:
    """Access of one upstream call to the :class:`UpstreamSockets` that can end it."""

    def __init__(self, upstreams: UpstreamSockets, held: list[socket.socket]) -> None:
        self.upstreams = upstreams
        self._held = held

    def hold(self, sock: socket.socket) -> None:
        self.upstreams.hold(sock, self._held)


class _DeadlineReader(io.RawIOBase):
    """Socket reader in which every single receive is limited to the time left.

    One ``HTTPResponse.read1`` can receive many times while it parses chunk framing, so a
    timeout set once per call would not bound it.
    """

    def __init__(self, sock: socket.socket, raw: io.RawIOBase) -> None:
        super().__init__()
        self._sock = sock
        self._raw = raw
        timeout = sock.gettimeout()
        # Until the caller sets another deadline, this one covers the response head.
        self.deadline = None if timeout is None else time.monotonic() + timeout

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any, /) -> int | None:
        if self.deadline is not None:
            remaining = self.deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("upstream deadline passed")
            self._sock.settimeout(remaining)
        return self._raw.readinto(buffer)

    def close(self) -> None:
        try:
            self._raw.close()
        finally:
            super().close()


class _UpstreamResponse(HTTPResponse):
    def __init__(
        self,
        sock: socket.socket,
        debuglevel: int = 0,
        method: str | None = None,
        url: str | None = None,
    ) -> None:
        super().__init__(sock, debuglevel, method, url)
        self.reader = _DeadlineReader(sock, self.fp.detach())
        self.fp = io.BufferedReader(self.reader)


def _connect_time_left(deadline: float | None) -> float | None:
    """Return the seconds until ``deadline``. Raise if it has passed."""
    if deadline is None:
        return None
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("upstream connect timed out")
    return remaining


def _finish_connect(sock: socket.socket, wakeup: socket.socket, deadline: float | None) -> None:
    """Wait until a started connect succeeds. Raise if it fails, times out or is interrupted."""
    with selectors.DefaultSelector() as selector:
        selector.register(sock, selectors.EVENT_WRITE)
        selector.register(wakeup, selectors.EVENT_READ)
        ready = {key.fileobj for key, _ in selector.select(_connect_time_left(deadline))}
    if wakeup in ready:
        raise OSError(errno.ECANCELED, "the server is stopping")
    _connect_time_left(deadline)  # A socket that became ready too late is refused.
    if not ready:
        raise TimeoutError("upstream connect timed out")
    if code := sock.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR):
        raise OSError(code, os.strerror(code))


def _dial(host: str, port: int, timeout: float | None, lease: UpstreamLease) -> socket.socket:
    """Connect to the first address that answers. All addresses share one ``timeout``.

    A timeout or an interrupt ends the whole call, so later addresses are not tried.
    """
    addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    deadline = None if timeout is None else time.monotonic() + timeout
    failure = OSError("host has no address")
    with lease.upstreams.wakeup() as wakeup:
        for family, kind, proto, _, address in addresses:
            _connect_time_left(deadline)
            sock = socket.socket(family, kind, proto)
            try:
                sock.setblocking(False)
                code = lease.upstreams.start_connect(sock, address)
                if code == errno.EINPROGRESS:
                    _finish_connect(sock, wakeup, deadline)
                elif code:
                    raise OSError(code, os.strerror(code))
                else:
                    _connect_time_left(deadline)
                sock.settimeout(timeout)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                # Last, so a failed address leaves nothing behind. Refuses after an interrupt.
                lease.hold(sock)
                return sock
            except OSError as exc:
                sock.close()
                if isinstance(exc, TimeoutError) or exc.errno == errno.ECANCELED:
                    raise
                failure = exc
            except BaseException:
                sock.close()
                raise
    raise failure


class _UpstreamConnection(HTTPConnection):
    response_class = _UpstreamResponse

    def __init__(self, lease: UpstreamLease, host: str, *, timeout: float | None = None) -> None:
        super().__init__(host, timeout=timeout)
        self._lease = lease

    def connect(self) -> None:
        self.sock = _dial(self.host, self.port, self.timeout, self._lease)


class _UpstreamTLSConnection(_UpstreamConnection):
    default_port = HTTPS_PORT

    def __init__(
        self,
        lease: UpstreamLease,
        context: ssl.SSLContext,
        host: str,
        *,
        timeout: float | None = None,
    ) -> None:
        super().__init__(lease, host, timeout=timeout)
        self._context = context

    def connect(self) -> None:
        super().connect()
        self.sock = self._context.wrap_socket(self.sock, server_hostname=self.host)


class _UpstreamRequest(urllib.request.Request):
    def __init__(self, url: str, accept: str, lease: UpstreamLease) -> None:
        super().__init__(url, headers={"Accept": accept}, method="GET")
        self.lease = lease


class _UpstreamHTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req: urllib.request.Request) -> HTTPResponse:
        lease = cast(_UpstreamRequest, req).lease
        connection: Any = partial(_UpstreamConnection, lease)
        return self.do_open(connection, req)


class _UpstreamHTTPSHandler(urllib.request.HTTPSHandler):
    def __init__(self) -> None:
        self._tls = ssl.create_default_context()
        self._tls.set_alpn_protocols(["http/1.1"])
        super().__init__(context=self._tls)

    def https_open(self, req: urllib.request.Request) -> HTTPResponse:
        lease = cast(_UpstreamRequest, req).lease
        connection: Any = partial(_UpstreamTLSConnection, lease, self._tls)
        return self.do_open(connection, req)


def _build_upstream_opener() -> urllib.request.OpenerDirector:
    # ProxyHandler({}) ignores *_proxy environment variables: the coordinator is dialed directly.
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _NoRedirectHandler(),
        _UpstreamHTTPHandler(),
        _UpstreamHTTPSHandler(),
    )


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

    def _open(self, path: str, accept: str, lease: UpstreamLease) -> _UpstreamResponse:
        request = _UpstreamRequest(self.base_url + path, accept, lease)
        try:
            response = cast(
                _UpstreamResponse, self._opener.open(request, timeout=self.timeout_seconds)
            )
        except urllib.error.HTTPError as exc:
            # Non-2xx, including every refused 3xx redirect.
            exc.close()
            raise UpstreamError(f"upstream status {exc.code}") from exc
        except (urllib.error.URLError, OSError, ValueError, HTTPException) as exc:
            raise UpstreamError(f"upstream request failed: {type(exc).__name__}") from exc
        if response.status != 200:
            response.close()
            raise UpstreamError(f"upstream status {response.status}")
        return response

    def state_bytes(self, upstreams: UpstreamSockets | None = None) -> bytes:
        with (upstreams or UpstreamSockets()).lease() as lease:
            response = self._open("/api/state", "application/json", lease)
            try:
                body = self._read_state(response)
            except TimeoutError as exc:
                raise UpstreamError("upstream state took too long") from exc
            except (OSError, HTTPException) as exc:
                raise UpstreamError("upstream read failed") from exc
            finally:
                response.close()
        if len(body) > self.max_state_bytes:
            raise UpstreamError("upstream state exceeds size limit")
        try:
            parsed: object = json.loads(body)
        except (ValueError, RecursionError) as exc:
            raise UpstreamError("upstream state is not valid JSON") from exc
        if not isinstance(parsed, dict):
            raise UpstreamError("upstream state is not a JSON object")
        return json.dumps(parsed, separators=(",", ":")).encode("utf-8")

    def _read_state(self, response: _UpstreamResponse) -> bytes:
        """Read one byte past the limit at most, within a total time budget."""
        deadline = time.monotonic() + UPSTREAM_STATE_SECONDS
        response.reader.deadline = deadline  # Each receive gets only the time that is left.
        body = bytearray()
        while len(body) <= self.max_state_bytes:
            wanted = self.max_state_bytes + 1 - len(body)
            chunk = response.read1(min(SSE_READ_CHUNK_BYTES, wanted))
            if time.monotonic() >= deadline:  # Also for an end of file that came too late.
                raise TimeoutError("upstream deadline passed")
            if not chunk:
                break
            body += chunk
        return bytes(body)

    def event_frames(
        self, stop: threading.Event, upstreams: UpstreamSockets | None = None
    ) -> Iterator[bytes]:
        """Relay upstream SSE frames.

        One frame (its complete lines plus any partial line) may not exceed
        ``max_sse_frame_bytes`` and must finish within ``max_sse_frame_seconds``
        of the moment assembly started, so a slow-drip upstream cannot pin a
        worker thread. Comment-only frames become ``event: ping`` frames,
        throttled to one per ``keepalive_seconds``.
        """
        with (upstreams or UpstreamSockets()).lease() as lease:
            response = self._open("/api/events", "text/event-stream", lease)
            try:
                yield from self._relay_frames(response, stop)
            finally:
                response.close()

    def _relay_frames(self, response: _UpstreamResponse, stop: threading.Event) -> Iterator[bytes]:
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
            response.reader.deadline = time.monotonic() + timeout
            try:
                chunk = response.read1(SSE_READ_CHUNK_BYTES)
            except (OSError, ValueError, HTTPException):
                # Upstream idle or frame budget exhausted: end so the client reconnects.
                return
            if not chunk:
                return
            buffer += chunk


def resolve_static(static_dir: Path, url_path: str) -> Path | None:
    """Map a URL path to a file strictly inside ``static_dir`` or return ``None``.

    A path that crosses any symlink below ``static_dir`` is refused, even one that stays
    inside.
    """
    decoded = urllib.parse.unquote(url_path)
    if "\0" in decoded or "\\" in decoded:
        return None
    relative = decoded.lstrip("/") or "index.html"
    parts = relative.split("/")
    if any(part in ("", ".", "..") or part.startswith(".") for part in parts):
        return None
    try:
        root = static_dir.resolve()
        candidate = root / relative
        if candidate.resolve() != candidate or not candidate.is_file():
            return None
    except OSError:  # For example a component longer than the file system allows.
        return None
    return candidate


def read_static(static_dir: Path, target: Path) -> bytes:
    """Read a path from :func:`resolve_static`, walking it again without symlinks."""
    root = static_dir.resolve()
    with open_directory(root) as directory:
        return read_at(directory, target.relative_to(root).parts, MAX_STATIC_FILE_BYTES)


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
        max_connections: int = MAX_CONNECTIONS,
        loss_curve: LossCurveSource | None = None,
    ) -> None:
        if client_socket_timeout_seconds is not None and client_socket_timeout_seconds <= 0:
            raise ValueError("client_socket_timeout_seconds must be positive")
        if max_sse_subscribers < 1:
            raise ValueError("max_sse_subscribers must be at least 1")
        if max_connections < 1:
            raise ValueError("max_connections must be at least 1")
        self.source = source
        self.static_dir = static_dir
        self.client_socket_timeout_seconds = client_socket_timeout_seconds
        self.max_sse_subscribers = max_sse_subscribers
        self.sse_slots = threading.BoundedSemaphore(max_sse_subscribers)
        self.stop_event = threading.Event()
        self.max_connections = max_connections
        self.loss_curve = loss_curve
        self.upstreams = UpstreamSockets()
        self._active: dict[threading.Thread, socket.socket] = {}
        self._active_lock = threading.Lock()
        super().__init__(address, DashboardRequestHandler)

    def state_bytes(self) -> bytes:
        if isinstance(self.source, ProxySource):
            return self.source.state_bytes(self.upstreams)
        return self.source.state_bytes()

    def event_frames(self) -> Iterator[bytes]:
        if isinstance(self.source, ProxySource):
            return self.source.event_frames(self.stop_event, self.upstreams)
        return self.source.event_frames(self.stop_event)

    def shutdown(self) -> None:
        self.stop_event.set()
        self.upstreams.interrupt()
        super().shutdown()

    def process_request(
        self, request: socket.socket | tuple[bytes, socket.socket], client_address: Any
    ) -> None:
        """Serve on a tracked thread, or drop the connection if the server is full."""
        thread = threading.Thread(
            target=self.process_request_thread, args=(request, client_address), daemon=True
        )
        with self._active_lock:
            admitted = len(self._active) < self.max_connections
            if admitted:
                self._active[thread] = cast(socket.socket, request)
        if not admitted:
            self.shutdown_request(request)
            return
        try:
            thread.start()
        except BaseException:
            with self._active_lock:
                self._active.pop(thread, None)
            raise

    def process_request_thread(
        self, request: socket.socket | tuple[bytes, socket.socket], client_address: Any
    ) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            with self._active_lock:
                self._active.pop(threading.current_thread(), None)

    def handle_error(
        self, request: socket.socket | tuple[bytes, socket.socket], client_address: Any
    ) -> None:
        # A client that went away is not a server fault.
        if not isinstance(sys.exception(), ConnectionError):
            super().handle_error(request, client_address)

    def server_close(self) -> None:
        """Stop listening, end upstream calls, let responses finish, then cut what is left."""
        super().server_close()
        self.upstreams.interrupt()
        self._end_connections(socket.SHUT_RD)
        self._end_connections(socket.SHUT_RDWR)

    def _end_connections(self, how: int) -> None:
        with self._active_lock:
            active = list(self._active.items())
        for _, connection in active:
            with contextlib.suppress(OSError):
                connection.shutdown(how)
        deadline = time.monotonic() + SHUTDOWN_GRACE_SECONDS / 2
        for thread, _ in active:
            thread.join(max(0.0, deadline - time.monotonic()))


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

    def handle_one_request(self) -> None:
        # The stdlib parser accepts megabytes of headers and has no total deadline. It gets
        # a complete head that is already within bounds.
        stream = self.rfile
        # A refused head must not be answered as if it were the previous request.
        self.requestline = ""
        self.command = ""
        try:
            head = self._read_head(cast(io.BufferedReader, stream))
        except TimeoutError:
            head = None
        if head is None:
            self.close_connection = True
            return
        self.rfile = io.BytesIO(head)
        try:
            super().handle_one_request()
        finally:
            self.rfile = stream

    def _read_head(self, stream: io.BufferedReader) -> bytes | None:
        """Request line and headers, or ``None`` if the client left or was refused."""
        connection = cast(socket.socket, self.connection)
        timeout = self._server.client_socket_timeout_seconds
        deadline = None if timeout is None else time.monotonic() + timeout
        head = bytearray()
        line_start = 0
        while True:
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError
                connection.settimeout(remaining)
            buffered = stream.peek(1)  # At most one receive.
            if not buffered:
                return None
            newline = buffered.find(b"\n")
            head += stream.read(newline + 1 if newline >= 0 else len(buffered))
            if line_start == 0 and len(head) > MAX_REQUEST_LINE_BYTES:
                self.send_error(414)
                return None
            if len(head) > MAX_REQUEST_HEAD_BYTES:
                self.send_error(431)
                return None
            if newline < 0:
                continue
            if bytes(head[line_start:]) in (b"\n", b"\r\n"):
                connection.settimeout(timeout)
                return bytes(head)
            line_start = len(head)

    def handle_expect_100(self) -> bool:
        self.send_error(417)
        return False

    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        """Refuse the request with a fixed JSON body and close. Never echoes the request."""
        self.close_connection = True
        self.request_version = self.protocol_version
        error = ERROR_NAMES.get(code, "request_refused")
        self._send_json(code, {"error": error}, head=self.command == "HEAD")
        self._linger()

    def _linger(self) -> None:
        """Discard some unread input. Closing over it would reset the refusal away."""
        connection = cast(socket.socket, self.connection)
        deadline = time.monotonic() + LINGER_SECONDS
        budget = LINGER_BYTES
        with contextlib.suppress(OSError):
            connection.shutdown(socket.SHUT_WR)
            while budget > 0 and (remaining := deadline - time.monotonic()) > 0:
                connection.settimeout(remaining)
                chunk = connection.recv(min(SSE_READ_CHUNK_BYTES, budget))
                if not chunk:
                    return
                budget -= len(chunk)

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
        self,
        status: int,
        body: bytes,
        content_type: str,
        *,
        head: bool = False,
        csp: str = CSP,
    ) -> None:
        if len(body) > MAX_RESPONSE_BYTES:
            self._send_json(503, {"error": "response_too_large"}, head=head)
            return
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if self.close_connection:
            self.send_header("Connection", "close")
        self._common_headers()
        if content_type.startswith("text/html"):
            self.send_header("Content-Security-Policy", csp)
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
        if self.request_version == "HTTP/0.9":  # Its responses carry no security headers.
            self.send_error(400)
            return
        if len(self.path) > MAX_REQUEST_PATH_BYTES:
            self.send_error(414)
            return
        # An unread body would be parsed as the next request on this connection.
        lengths: list[str] = self.headers.get_all("Content-Length", [])
        if "Transfer-Encoding" in self.headers or any(n.strip() != "0" for n in lengths):
            self.send_error(413)
            return
        try:
            path = urllib.parse.urlsplit(self.path).path
        except ValueError:
            self.send_error(400)
            return
        if path == "/healthz":
            self._send_json(200, {"status": "ok", "mode": self._server.source.mode}, head=head)
            return
        if path == "/api/state":
            try:
                body = self._server.state_bytes()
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
        if path in ("/loss-curve", "/api/loss-curve", "/api/decision-inbox"):
            self._send_loss_curve(path, head=head)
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
        try:
            body = read_static(self._server.static_dir, target)
        except OSError:
            self._send_json(503, {"error": "asset_unavailable"}, head=head)
            return
        self._send_bytes(200, body, content_type, head=head)

    def _send_loss_curve(self, path: str, *, head: bool) -> None:
        source = self._server.loss_curve
        try:
            if path == "/api/decision-inbox":
                inbox = None if source is None else source.inbox_json()
                if inbox is not None:
                    self._send_bytes(200, inbox, "application/json", head=head)
                    return
            elif source is not None and (view := source.view()) is not None:
                if path == "/api/loss-curve":
                    self._send_bytes(200, view.dashboard_json, "application/json", head=head)
                    return
                # The page's own policy, plus the directive that a meta tag cannot carry.
                csp = f"{view.page_csp}; frame-ancestors 'none'"
                html = CONTENT_TYPES[".html"]
                self._send_bytes(200, view.page, html, head=head, csp=csp)
                return
        except LossCurveError:
            self._send_json(503, {"error": "artifact_unavailable"}, head=head)
            return
        self._send_json(404, {"error": "not_configured"}, head=head)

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
        frames = self._server.event_frames()
        try:
            first = next(frames)
        except UpstreamError:
            self._send_json(502, {"error": "upstream_unavailable"})
            return
        except StopIteration:
            self._send_json(502, {"error": "upstream_closed"})
            return
        self.close_connection = True
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            self._common_headers()
            self.end_headers()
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
        max_connections: int = MAX_CONNECTIONS,
        loss_curve_dir: Path | None = None,
        inbox_path: Path | None = None,
        loss_curve_codec: LossCurveCodec | None = None,
    ) -> None:
        self.loss_curve = loss_curve_source(loss_curve_codec, loss_curve_dir, inbox_path)
        self.max_connections = max_connections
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
            max_connections=self.max_connections,
            loss_curve=self.loss_curve,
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
