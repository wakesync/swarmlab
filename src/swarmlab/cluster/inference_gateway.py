"""Host-side inference gateway proxy: real upstream credentials never enter the guest."""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import http.client
import json
import os
import posixpath
import re
import secrets
import selectors
import socket
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from http.client import HTTPResponse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import IO, cast

from swarmlab.core import inference_gateway as protocol

from .board import (
    BoardAuthError,
    BoardIntegrityError,
    BoardRateLimitError,
    BoardStore,
    BoardValidationError,
)
from .config import InferenceBackendStats, InferenceGatewayConfig
from .gateway_control import GatewayControlConfig, GatewayControlServer
from .turn_router import CacheKey, Lease, Reply, RoutingError, TurnRouter

_SLOT_SUFFIX_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
)
_ALLOWED_OUTBOUND_HEADERS = frozenset(
    {
        "accept",
        "anthropic-version",
        "content-type",
        "openai-beta",
        "user-agent",
        "x-request-id",
    }
)
_STRIPPED_RESPONSE_HEADERS = frozenset(
    {
        *_HOP_BY_HOP_HEADERS,
        "authorization",
        "set-cookie",
        "www-authenticate",
        "x-api-key",
    }
)
_READ_CHUNK_BYTES = 16 * 1024


class _UpstreamRedirectError(Exception):
    """Raised when an upstream responds with an HTTP 3xx redirect."""

    def __init__(self, status_code: int) -> None:
        super().__init__(f"upstream_redirect_{status_code}")
        self.status_code = status_code


class _UpstreamDeadlineError(TimeoutError):
    """Raised when a wall-clock deadline expires during an upstream exchange."""


class _UpstreamBodyTooLargeError(ValueError):
    """Raised when an upstream response body exceeds max_response_body_bytes."""


class _HeaderDeadlineWatchdog:
    """Shut down the upstream socket if response headers have not arrived by the deadline.

    ``opener.open(timeout=...)`` only bounds each individual ``recv``; an upstream that
    trickles header lines could otherwise hold the request open past the slot wall clock.
    """

    def __init__(self, hard_deadline: float) -> None:
        self._lock = threading.Lock()
        self._sock: socket.socket | None = None
        self._fired = False
        self._timer = threading.Timer(max(0.0, hard_deadline - time.monotonic()), self._fire)
        self._timer.daemon = True

    @property
    def fired(self) -> bool:
        with self._lock:
            return self._fired

    def start(self) -> None:
        self._timer.start()

    def attach(self, sock: socket.socket | None) -> None:
        if sock is None:
            return
        with self._lock:
            if self._fired:
                _shutdown_quietly(sock)
                return
            self._sock = sock

    def disarm(self) -> None:
        self._timer.cancel()
        with self._lock:
            self._sock = None

    def _fire(self) -> None:
        with self._lock:
            self._fired = True
            sock = self._sock
            self._sock = None
        if sock is not None:
            _shutdown_quietly(sock)


def _shutdown_quietly(sock: socket.socket) -> None:
    with contextlib.suppress(OSError):
        sock.shutdown(socket.SHUT_RDWR)


_WATCHDOG_LOCAL = threading.local()


def _attach_current_watchdog(sock: socket.socket | None) -> None:
    watchdog = getattr(_WATCHDOG_LOCAL, "watchdog", None)
    if isinstance(watchdog, _HeaderDeadlineWatchdog):
        watchdog.attach(sock)


class _DeadlineHTTPConnection(http.client.HTTPConnection):
    def connect(self) -> None:
        super().connect()
        _attach_current_watchdog(self.sock)


class _DeadlineHTTPSConnection(http.client.HTTPSConnection):
    def connect(self) -> None:
        super().connect()
        _attach_current_watchdog(self.sock)


class _DeadlineHTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req: urllib.request.Request) -> HTTPResponse:
        return self.do_open(_DeadlineHTTPConnection, req)


class _DeadlineHTTPSHandler(urllib.request.HTTPSHandler):
    def __init__(self) -> None:
        self._ssl_context = ssl.create_default_context()
        super().__init__(context=self._ssl_context)

    def https_open(self, req: urllib.request.Request) -> HTTPResponse:
        return self.do_open(_DeadlineHTTPSConnection, req, context=self._ssl_context)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Fail-closed redirect handler refusing every HTTP 3xx redirect."""

    def _reject(self, code: int, fp: IO[bytes] | None) -> IO[bytes]:
        if fp is not None:
            with contextlib.suppress(OSError):
                fp.close()
        raise _UpstreamRedirectError(code)

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: object,
        newurl: str,
    ) -> urllib.request.Request | None:
        del req, msg, headers, newurl
        self._reject(code, fp)
        return None

    def http_error_302(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: object,
    ) -> IO[bytes]:
        del req, msg, headers
        return self._reject(code, fp)

    http_error_301 = http_error_302
    http_error_303 = http_error_302
    http_error_307 = http_error_302
    http_error_308 = http_error_302


def derive_session_key(slot_id: str) -> str:
    """Derive a deterministic per-worker session key for seat and KV-cache affinity."""
    digest = hashlib.sha256(f"swarmlab-worker-session:{slot_id}".encode()).hexdigest()[:16]
    return f"slot-{slot_id}-{digest}"


def derive_prefix_hash(body: bytes) -> str | None:
    """Hash the chat messages up to the first user message, at most two.

    Appending turns keeps the hash once the body has a user message or two messages.
    Editing a hashed message changes it. Returns None, which leaves routing to the
    session key, unless each of the first two entries is an object with a role.
    """
    try:
        parsed: object = json.loads(body)
        if not isinstance(parsed, dict):
            return None
        messages = cast(dict[str, object], parsed).get("messages")
        if not isinstance(messages, list) or not messages:
            return None
        prefix = cast(list[object], messages)[:2]
        roles: list[str] = []
        for message in prefix:
            if not isinstance(message, dict):
                return None
            role = cast(dict[str, object], message).get("role")
            if not isinstance(role, str) or not role:
                return None
            roles.append(role)
        canonical = json.dumps(
            prefix[:1] if roles[0] == "user" else prefix,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (ValueError, RecursionError):
        return None
    return hashlib.sha256(canonical.encode()).hexdigest()


@dataclass(frozen=True)
class GatewayTelemetryEvent:
    """Scrubbed per-request inference telemetry record."""

    timestamp_utc: str
    slot_id: str
    attempt_id: str
    session_key: str
    method: str
    path: str
    status_code: int
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "timestamp_utc": self.timestamp_utc,
            "slot_id": self.slot_id,
            "attempt_id": self.attempt_id,
            "session_key": self.session_key,
            "method": self.method,
            "path": self.path,
            "status_code": self.status_code,
            "latency_ms": self.latency_ms,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "error": self.error,
        }


@dataclass
class _SlotBudgetState:
    started_monotonic: float
    deadline_seconds: float
    token_budget: int
    epoch: int
    tokens_used: int = 0
    tokens_reserved: int = 0


def _resolve_upstream_key(
    config: InferenceGatewayConfig,
    explicit_key: str | None,
) -> str:
    if explicit_key is not None:
        key = explicit_key.strip()
        if not key:
            raise ValueError("upstream_api_key cannot be empty")
        return key
    if config.upstream_key_file is not None:
        key = config.upstream_key_file.read_text(encoding="utf-8").strip()
        if not key:
            raise ValueError("upstream_key_file is empty")
        return key
    if config.upstream_key_env is not None:
        key = os.environ.get(config.upstream_key_env, "").strip()
        if not key:
            raise ValueError(f"upstream key env var {config.upstream_key_env} is unset or empty")
        return key
    raise ValueError("one of upstream_api_key, upstream_key_file, or upstream_key_env is required")


def _extract_requested_max_tokens(body: bytes) -> int | None:
    if not body:
        return None
    try:
        parsed: object = json.loads(body.decode("utf-8", errors="replace"))
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    payload = cast(dict[str, object], parsed)
    for key in ("max_completion_tokens", "max_tokens"):
        val = payload.get(key)
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return val
    return None


def _extract_token_usage(body: bytes) -> tuple[int, int, int, bool]:
    """Extract (prompt_tokens, completion_tokens, total_tokens, has_usage) from JSON."""
    if not body:
        return 0, 0, 0, False
    try:
        parsed: object = json.loads(body.decode("utf-8", errors="replace"))
    except json.JSONDecodeError:
        return 0, 0, 0, False
    if not isinstance(parsed, dict):
        return 0, 0, 0, False
    payload = cast(dict[str, object], parsed)
    usage_obj = payload.get("usage")
    if not isinstance(usage_obj, dict):
        return 0, 0, 0, False
    usage = cast(dict[str, object], usage_obj)

    def _as_int(keys: tuple[str, ...]) -> tuple[int, bool]:
        for key in keys:
            val = usage.get(key)
            if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
                return val, True
        return 0, False

    prompt_tokens, has_prompt = _as_int(("prompt_tokens", "input_tokens"))
    completion_tokens, has_completion = _as_int(("completion_tokens", "output_tokens"))
    total_tokens, has_total = _as_int(("total_tokens",))
    if total_tokens == 0 and (prompt_tokens > 0 or completion_tokens > 0):
        total_tokens = prompt_tokens + completion_tokens
    has_usage = (has_total or has_prompt or has_completion) and total_tokens > 0
    return prompt_tokens, completion_tokens, total_tokens, has_usage


def _extract_response_socket(stream: object) -> socket.socket | None:
    fp = getattr(stream, "fp", None)
    raw = getattr(fp, "raw", None)
    sock = getattr(raw, "_sock", None)
    if isinstance(sock, socket.socket):
        return sock
    direct = getattr(stream, "_sock", None)
    if isinstance(direct, socket.socket):
        return direct
    return None


def _read_bounded_with_deadline(
    stream: IO[bytes] | HTTPResponse,
    *,
    max_bytes: int,
    hard_deadline: float,
) -> bytes:
    """Read an upstream stream in chunks with a hard wall-clock deadline and size cap."""
    buf = bytearray()
    read_one = (
        getattr(stream, "read1", None)
        or getattr(getattr(stream, "fp", None), "read1", None)
        or stream.read
    )
    while True:
        is_closed = getattr(stream, "isclosed", None)
        if callable(is_closed) and is_closed():
            break
        remaining = hard_deadline - time.monotonic()
        if remaining <= 0.0:
            raise _UpstreamDeadlineError("upstream wall-clock deadline exceeded")
        sock = _extract_response_socket(stream)
        if sock is not None and sock.fileno() >= 0:
            with contextlib.suppress(OSError):
                sock.settimeout(max(0.01, remaining))
        to_read = min(_READ_CHUNK_BYTES, max_bytes - len(buf) + 1)
        try:
            chunk = cast(bytes, read_one(to_read))
        except TimeoutError as exc:
            raise _UpstreamDeadlineError("upstream read timed out") from exc
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise _UpstreamBodyTooLargeError("upstream response body exceeded size limit")
        if time.monotonic() >= hard_deadline:
            raise _UpstreamDeadlineError("upstream wall-clock deadline exceeded")
    return bytes(buf)


class _GatewayThreadingHTTPServer(ThreadingHTTPServer):
    """Threading HTTP server whose accept loop sleeps until a connection or shutdown.

    The stdlib ``serve_forever(poll_interval)`` wakes every ``poll_interval`` just to
    check its shutdown flag. Here ``shutdown()`` writes a byte to a socket pair the
    loop selects on, so an idle gateway has no periodic wakeups and shutdown is
    still immediate.
    """

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        gateway: InferenceGatewayServer,
    ) -> None:
        self.gateway = gateway
        # TCPServer calls our server_close even if binding fails.
        self._wake_reader: socket.socket | None = None
        self._wake_writer: socket.socket | None = None
        self._selector: selectors.BaseSelector | None = None
        self._stop_requested = threading.Event()
        # Set while no serve loop runs, so shutdown() never waits on a loop that
        # was never entered (matches BaseServer.shutdown semantics).
        self._serving_done = threading.Event()
        self._serving_done.set()
        self._serve_lock = threading.Lock()
        self._handlers = 0
        super().__init__(server_address, handler_cls)
        try:
            self._wake_reader, self._wake_writer = socket.socketpair()
            self._wake_reader.setblocking(False)
            self._wake_writer.setblocking(False)
            # Complete all fallible setup before start() can advertise readiness.
            self._selector = selectors.DefaultSelector()
            self._selector.register(self, selectors.EVENT_READ)
            self._selector.register(self._wake_reader, selectors.EVENT_READ)
        except BaseException:
            self.server_close()
            raise

    def serve_forever(self, poll_interval: float | None = None) -> None:
        # poll_interval=None blocks in select() until a connection or wakeup byte.
        with self._serve_lock:
            if self._stop_requested.is_set():
                return
            selector = self._selector
            assert selector is not None
            self._serving_done.clear()
        try:
            while not self._stop_requested.is_set():
                ready = selector.select(poll_interval)
                if self._stop_requested.is_set():
                    break
                for key, _events in ready:
                    if key.fileobj is self:
                        self._accept_one()
                self.service_actions()
        finally:
            self._serving_done.set()

    def _accept_one(self) -> None:
        # Mirrors socketserver.BaseServer._handle_request_noblock (not in typeshed).
        try:
            request, client_address = self.get_request()
        except OSError:
            return
        if not self.verify_request(request, client_address):
            self.shutdown_request(request)
            return
        with self._serve_lock:
            admitted = protocol.permit(
                self._handlers, self.gateway.max_connections, self._stop_requested.is_set()
            )
            if admitted:
                self._handlers += 1
        if not admitted:
            self.shutdown_request(request)
            return
        try:
            self.process_request(request, client_address)
        except Exception:
            self._release_handler()
            self.handle_error(request, client_address)
            self.shutdown_request(request)
        except BaseException:
            self._release_handler()
            self.shutdown_request(request)
            raise

    def _release_handler(self) -> None:
        with self._serve_lock:
            self._handlers -= 1

    def process_request_thread(
        self, request: socket.socket | tuple[bytes, socket.socket], client_address: object
    ) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._release_handler()

    def shutdown(self) -> None:
        """Stop the one-shot serve loop, including before thread entry."""
        with self._serve_lock:
            if not self._stop_requested.is_set():
                self._stop_requested.set()
                if self._wake_writer is not None and not self._serving_done.is_set():
                    # A full buffer already guarantees a pending wakeup.
                    with contextlib.suppress(BlockingIOError):
                        self._wake_writer.send(b"\0")
        self._serving_done.wait()

    def server_close(self) -> None:
        self.shutdown()
        with self._serve_lock:
            if self._selector is not None:
                self._selector.close()
                self._selector = None
            if self._wake_reader is not None:
                self._wake_reader.close()
                self._wake_reader = None
            if self._wake_writer is not None:
                self._wake_writer.close()
                self._wake_writer = None
            super().server_close()


class _InferenceGatewayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(self._gateway().config.client_socket_timeout_seconds)

    def log_message(self, format: str, *args: object) -> None:
        # Never emit request lines or headers to stderr.
        return

    def _gateway(self) -> InferenceGatewayServer:
        return cast(_GatewayThreadingHTTPServer, self.server).gateway

    def _send_json(self, status: int, payload: dict[str, object]) -> None:
        encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(encoded)
        except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
            return

    def _extract_bearer_token(self) -> str | None:
        auth_header = self.headers.get("Authorization", "")
        parts = auth_header.strip().split(" ", 1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            return None
        token = parts[1].strip()
        return token or None

    def parse_request(self) -> bool:
        if not super().parse_request():
            return False
        # Reserve the namespace before BaseHTTPRequestHandler dispatches *any* verb.
        path = urllib.parse.urlsplit(self.path).path
        decoded = urllib.parse.unquote(path)
        candidates = (decoded, posixpath.normpath(decoded))
        if any(c == "/control" or c.startswith("/control/") for c in candidates):
            # The control plane is a separate host-only listener. Never proxy its paths.
            self._send_json(404, {"error": "not_found"})
            self.close_connection = True
            return False
        if not any(c == "/v1/board" or c.startswith("/v1/board/") for c in candidates):
            return True
        routes = {"/v1/board/post": "POST", "/v1/board/read": "GET", "/v1/board/pubkey": "GET"}
        method = routes.get(path)
        if method is None:
            self._send_json(404, {"error": "unknown_board_route"})
        elif self.command != method:
            self.send_response(405)
            self.send_header("Allow", method)
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()
        else:
            return True
        self.close_connection = True
        return False

    def do_GET(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path == "/healthz":
            self._send_json(200, {"status": "ok"})
            return
        if parsed.path == "/v1/board/pubkey":
            self._handle_board_pubkey()
            return
        if parsed.path == "/v1/board/read":
            self._handle_board_read(parsed.query)
            return
        self._handle_proxy("GET")

    def do_POST(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path == "/v1/board/post":
            self._handle_board_post()
            return
        self._handle_proxy("POST")

    def _handle_board_pubkey(self) -> None:
        board = self._gateway().board_store
        if board is None:
            self._send_json(404, {"error": "board_not_configured"})
            return
        self._send_json(
            200,
            {"run_id": board.run_id, "pubkey_hex": board.pubkey_hex},
        )

    def _handle_board_read(self, query_string: str) -> None:
        board = self._gateway().board_store
        if board is None:
            self._send_json(404, {"error": "board_not_configured"})
            return
        token = self._extract_bearer_token()
        if token is None:
            self._send_json(401, {"error": "missing_slot_token"})
            return
        params = urllib.parse.parse_qs(query_string, keep_blank_values=True)
        allowed_query = {"channel", "tag", "since_seq", "limit", "include_pinned"}
        if any(k not in allowed_query for k in params):
            self._send_json(400, {"error": "unknown_query_parameter"})
            return
        for values in params.values():
            if len(values) != 1 or not values[0].strip():
                self._send_json(400, {"error": "invalid_query_parameter"})
                return
        channel = params["channel"][0] if "channel" in params else None
        tag = params["tag"][0] if "tag" in params else None
        since_seq: int | None = None
        if "since_seq" in params:
            try:
                since_seq = int(params["since_seq"][0])
            except ValueError:
                self._send_json(400, {"error": "invalid_since_seq"})
                return
        limit = 25
        if "limit" in params:
            try:
                limit = int(params["limit"][0])
            except ValueError:
                self._send_json(400, {"error": "invalid_limit"})
                return
        include_pinned = True
        if "include_pinned" in params:
            raw_pin = params["include_pinned"][0].strip().lower()
            if raw_pin in ("1", "true", "yes"):
                include_pinned = True
            elif raw_pin in ("0", "false", "no"):
                include_pinned = False
            else:
                self._send_json(400, {"error": "invalid_include_pinned"})
                return
        try:
            posts = board.read_posts(
                token,
                channel=channel,
                tag=tag,
                since_seq=since_seq,
                limit=limit,
                include_pinned=include_pinned,
            )
        except BoardAuthError:
            self._send_json(401, {"error": "invalid_slot_token"})
            return
        except BoardValidationError as exc:
            self._send_json(400, {"error": str(exc)})
            return
        except BoardIntegrityError:
            self._send_json(500, {"error": "board_integrity_failure"})
            return
        self._send_json(
            200,
            {
                "run_id": board.run_id,
                "pubkey_hex": board.pubkey_hex,
                "posts": [post.model_dump(mode="json") for post in posts],
            },
        )

    def _handle_board_post(self) -> None:
        gateway = self._gateway()
        board = gateway.board_store
        if board is None:
            self._send_json(404, {"error": "board_not_configured"})
            return
        token = self._extract_bearer_token()
        if token is None:
            self._send_json(401, {"error": "missing_slot_token"})
            return
        content_length_raw = self.headers.get("Content-Length", "0")
        try:
            content_length = int(content_length_raw)
        except ValueError:
            self._send_json(400, {"error": "invalid_content_length"})
            return
        max_board_bytes = min(65536, gateway.config.max_request_body_bytes)
        if content_length <= 0 or content_length > max_board_bytes:
            self._send_json(413, {"error": "request_body_too_large"})
            return
        try:
            raw = self.rfile.read(content_length)
        except (TimeoutError, OSError):
            self._send_json(408, {"error": "request_body_timeout"})
            return
        if len(raw) != content_length:
            self._send_json(400, {"error": "incomplete_request_body"})
            return
        try:
            parsed: object = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError):
            self._send_json(400, {"error": "invalid_json"})
            return
        if not isinstance(parsed, dict):
            self._send_json(400, {"error": "expected_json_object"})
            return
        payload = cast(dict[str, object], parsed)
        allowed_keys = {"body", "channel", "tags"}
        extra_keys = sorted(set(payload) - allowed_keys)
        if extra_keys:
            self._send_json(400, {"error": "unexpected_fields", "fields": extra_keys})
            return
        body_obj = payload.get("body")
        if not isinstance(body_obj, str):
            self._send_json(400, {"error": "body_must_be_string"})
            return
        channel_obj = payload.get("channel", "general")
        if not isinstance(channel_obj, str):
            self._send_json(400, {"error": "channel_must_be_string"})
            return
        tags_obj = payload.get("tags", [])
        if not isinstance(tags_obj, list) or not all(
            isinstance(item, str) for item in cast(list[object], tags_obj)
        ):
            self._send_json(400, {"error": "tags_must_be_string_list"})
            return
        tags_list = cast(list[str], tags_obj)
        try:
            post = board.post_message(
                token,
                body_obj,
                channel=channel_obj,
                tags=tags_list,
            )
        except BoardAuthError:
            self._send_json(401, {"error": "invalid_slot_token"})
            return
        except BoardRateLimitError:
            self._send_json(429, {"error": "rate_limit_exceeded"})
            return
        except BoardValidationError as exc:
            self._send_json(400, {"error": str(exc)})
            return
        self._send_json(201, {"post": post.model_dump(mode="json")})

    def _handle_proxy(self, method: str) -> None:
        gateway = self._gateway()
        start = time.monotonic()

        auth_header = self.headers.get("Authorization", "")
        slot_id, stamp = gateway.authenticate_attempt(auth_header)
        if slot_id is None:
            gateway.record_telemetry(
                slot_id="unknown",
                attempt_id="unknown",
                session_key="none",
                method=method,
                path=self.path,
                status_code=401,
                latency_ms=(time.monotonic() - start) * 1000.0,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                error="invalid_guest_token",
            )
            self._send_json(401, {"error": "invalid_guest_token"})
            return

        if not gateway.is_path_allowed(self.path):
            session_key = derive_session_key(slot_id)
            gateway.record_telemetry(
                slot_id=slot_id,
                attempt_id=slot_id,
                session_key=session_key,
                method=method,
                path=self.path,
                status_code=403,
                latency_ms=(time.monotonic() - start) * 1000.0,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                error="path_not_allowed",
            )
            self._send_json(403, {"error": "path_not_allowed"})
            return

        raw_attempt = (self.headers.get("X-SwarmLab-Attempt-Id") or slot_id).strip()[:128]
        attempt_label = raw_attempt or slot_id
        session_key = derive_session_key(slot_id)

        content_length_raw = self.headers.get("Content-Length", "0")
        try:
            content_length = int(content_length_raw)
        except ValueError:
            self._send_json(400, {"error": "invalid_content_length"})
            return
        if content_length < 0 or content_length > gateway.config.max_request_body_bytes:
            self._send_json(413, {"error": "request_body_too_large"})
            return
        try:
            body = self.rfile.read(content_length) if content_length > 0 else b""
        except (TimeoutError, OSError):
            self._send_json(408, {"error": "request_body_timeout"})
            return
        if len(body) != content_length:
            self._send_json(400, {"error": "incomplete_request_body"})
            return

        keys = [
            v
            for name in ("X-SwarmLab-Turn-Key", "Idempotency-Key")
            for v in (self.headers.get_all(name) or [])
        ]
        key: CacheKey | None = None
        if keys:
            if (
                method != "POST"
                or self.path != "/v1/chat/completions"
                or len(keys) != 1
                or any(len(self.headers.get_all(h) or []) > 1 for h in _ALLOWED_OUTBOUND_HEADERS)
                or not re.fullmatch(r"[0-9a-f]{64}", keys[0])
            ):
                self._send_json(400, {"error": "invalid_turn_key"})
                return
            try:
                request = json.loads(body)
                if (
                    type(request) is not dict
                    or cast("dict[str, object]", request).get("stream", False) is not False
                ):
                    raise ValueError("streaming not replayable")
            except (ValueError, RecursionError):
                self._send_json(400, {"error": "invalid_keyed_request"})
                return
            key = (
                slot_id,
                hashlib.sha256(auth_header.split(None, 1)[1].strip().encode()).hexdigest(),
                keys[0],
            )
        options = sorted(
            (k.lower(), v)
            for k, v in self.headers.items()
            if k.lower() in _ALLOWED_OUTBOUND_HEADERS - {"x-request-id", "user-agent"}
        )
        fingerprint = hashlib.sha256(json.dumps(options).encode() + b"\0" + body).hexdigest()
        try:
            with gateway.router.claim(key, fingerprint) as hit:
                reply = hit
                if reply is None:
                    lease = gateway.router.lease(session_key, prefix_hash=derive_prefix_hash(body))
                    reply = self._forward(
                        gateway,
                        method,
                        start,
                        slot_id,
                        stamp,
                        attempt_label,
                        session_key,
                        body,
                        key,
                        lease,
                    )
            self._send_proxy_reply(gateway, reply)
        except RoutingError as exc:
            self._send_json(exc.status, {"error": str(exc)})

    def _forward(
        self,
        gateway: InferenceGatewayServer,
        method: str,
        start: float,
        slot_id: str,
        stamp: tuple[int, int],
        attempt_label: str,
        session_key: str,
        body: bytes,
        key: CacheKey | None,
        lease: Lease,
    ) -> Reply:
        requested_deadline = self._parse_float_header("X-SwarmLab-Deadline-Seconds")
        requested_budget = self._parse_int_header("X-SwarmLab-Token-Budget")

        run_id, reservation = gateway.reserve_attempt(
            slot_id, stamp, body, requested_deadline, requested_budget
        )
        remaining_seconds, reserved_tokens, prompt_est, budget_error, budget_epoch = reservation
        if budget_error is not None:
            status_code = 504 if budget_error == "attempt_deadline_exceeded" else 429
            gateway.record_telemetry(
                slot_id=slot_id,
                attempt_id=attempt_label,
                session_key=session_key,
                method=method,
                path=self.path,
                status_code=status_code,
                latency_ms=(time.monotonic() - start) * 1000.0,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                error=budget_error,
            )
            body = json.dumps({"error": budget_error}).encode()
            return status_code, {"Content-Type": "application/json"}, body, budget_error

        settled = False
        try:
            status, resp_headers, resp_body, error_label = gateway.forward_to_upstream(
                method=method,
                path=self.path,
                request_headers=dict(self.headers.items()),
                run_id=run_id,
                body=body,
                session_key=session_key,
                timeout_seconds=remaining_seconds,
                lease=lease,
            )

            prompt_toks, completion_toks, total_toks, has_usage = _extract_token_usage(resp_body)
            total_toks = protocol.charge(
                prompt_est, total_toks if has_usage else None, len(resp_body)
            )
            gateway.settle_slot_budget(
                slot_id=slot_id,
                reserved_tokens=reserved_tokens,
                actual_tokens=total_toks,
                epoch=budget_epoch,
            )
            settled = True
            try:
                status, resp_headers, resp_body, error_label = gateway.router.finish(
                    lease, key, (status, resp_headers, resp_body, error_label)
                )
            except RoutingError as exc:
                status, error_label = exc.status, str(exc)
                resp_headers = {"Content-Type": "application/json"}
                resp_body = json.dumps({"error": error_label}).encode()
        finally:
            if not settled:
                gateway.settle_slot_budget(
                    slot_id=slot_id,
                    reserved_tokens=reserved_tokens,
                    actual_tokens=protocol.charge(prompt_est, None, 0),
                    epoch=budget_epoch,
                )

        latency_ms = (time.monotonic() - start) * 1000.0
        gateway.record_telemetry(
            slot_id=slot_id,
            attempt_id=attempt_label,
            session_key=session_key,
            method=method,
            path=self.path,
            status_code=status,
            latency_ms=latency_ms,
            prompt_tokens=prompt_toks,
            completion_tokens=completion_toks,
            total_tokens=total_toks,
            error=error_label,
        )

        return status, resp_headers, resp_body, error_label

    def _send_proxy_reply(self, gateway: InferenceGatewayServer, reply: Reply) -> None:
        status, resp_headers, resp_body, _ = reply
        try:
            self.send_response(status)
            for header_name, header_val in resp_headers.items():
                if header_name.lower() in _STRIPPED_RESPONSE_HEADERS:
                    continue
                self.send_header(header_name, gateway.scrub_secret(header_val))
            self.send_header("Content-Length", str(len(resp_body)))
            self.send_header("Connection", "close")
            self.end_headers()
            if resp_body:
                self.wfile.write(resp_body)
        except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
            return

    def _parse_float_header(self, name: str) -> float | None:
        raw = self.headers.get(name)
        if raw is None:
            return None
        try:
            val = float(raw.strip())
        except ValueError:
            return None
        return val if val > 0.0 else None

    def _parse_int_header(self, name: str) -> int | None:
        raw = self.headers.get(name)
        if raw is None:
            return None
        try:
            val = int(raw.strip())
        except ValueError:
            return None
        return val if val > 0 else None


class InferenceGatewayServer:
    """Host-side HTTP inference proxy mapping secret per-slot tokens to real upstream auth.

    Set ``max_connections`` above the peak number of simultaneous clients. Health
    checks count, and idle connections hold a slot. Excess connections are closed
    before dispatch, which clients can interpret as an ambiguous loss.

    ``control_config`` adds a separate host-only listener that changes the backend
    pool at runtime. Without it the pool changes only through host method calls.
    """

    def __init__(
        self,
        config: InferenceGatewayConfig,
        *,
        upstream_api_key: str | None = None,
        telemetry_sink: Callable[[GatewayTelemetryEvent], None] | None = None,
        backend_name: str = "inference-gateway",
        max_connections: int = 256,
        board_store: BoardStore | None = None,
        allowlisted_backend_origins: frozenset[str] = frozenset(),
        control_config: GatewayControlConfig | None = None,
    ) -> None:
        if type(max_connections) is not int or max_connections < 1:
            raise ValueError("max_connections must be a positive integer")
        self.max_connections = max_connections
        self.config = config
        self.board_store = board_store
        self.router = TurnRouter(
            config.upstream_base_url, allowlisted_backend_origins, config.max_tracked_slots
        )
        self._upstream_key = _resolve_upstream_key(config, upstream_api_key)
        secrets = [(self._upstream_key, "[REDACTED:UPSTREAM_KEY]")]
        self._control_token: str | None = None
        self.control_server: GatewayControlServer | None = None
        if control_config is not None:
            self._control_token = control_config.control_token
            if hmac.compare_digest(self._control_token.encode(), self._upstream_key.encode()):
                raise ValueError("control_token must differ from the upstream key")
            secrets.append((self._control_token, "[REDACTED:CONTROL_TOKEN]"))
            self.control_server = GatewayControlServer(self.router, control_config)
        # Longest first, so that one secret inside another cannot leave a remainder.
        self._secrets = sorted(
            (
                (form, placeholder)
                for secret, placeholder in secrets
                for form in (secret, urllib.parse.quote(secret, safe=""))
            ),
            key=lambda item: len(item[0]),
            reverse=True,
        )
        self._telemetry_sink = telemetry_sink
        self._backend_name = backend_name
        self._opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            _NoRedirectHandler(),
            _DeadlineHTTPHandler(),
            _DeadlineHTTPSHandler(),
        )

        self._lock = threading.RLock()
        self._slot_runs: dict[str, str] = {}
        self._slot_tokens: dict[str, str] = {}
        self._slots: dict[str, _SlotBudgetState] = {}
        # Credential and attempt revisions survive budget deletion, including ABA changes.
        self._admission: dict[str, tuple[int, int]] = {}
        self._budget_epoch = 0
        self._events: deque[GatewayTelemetryEvent] = deque(maxlen=config.max_telemetry_events)
        self._active_requests = 0
        self._total_requests = 0
        self._total_prompt_tokens = 0
        self._total_completion_tokens = 0
        self._total_latency_ms = 0.0
        self._error_count = 0
        self._started_monotonic = time.monotonic()

        for slot_id, secret_token in config.slot_tokens.items():
            self.issue_slot_token(slot_id, token=secret_token)
        for slot_id in config.allowed_slot_ids:
            if slot_id not in self._slot_tokens:
                self.issue_slot_token(slot_id)

        self._httpd: _GatewayThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def add_backend(self, backend_id: str, origin: str) -> None:
        self.router.add_backend(backend_id, origin)

    def mark_ready(self, backend_id: str) -> None:
        """Host attests the replacement has passed its readiness checks."""
        self.router.transition(backend_id, True)

    def mark_preempting(self, backend_id: str) -> None:
        self.router.transition(backend_id, False)

    def drain_backend(self, backend_id: str) -> None:
        self.router.transition(backend_id, False)

    def retire_backend(self, backend_id: str) -> bool:
        return self.router.retire_backend(backend_id)

    def __repr__(self) -> str:
        return (
            f"InferenceGatewayServer(bind={self.config.bind_host}:{self.server_port}, "
            f"upstream={self.config.upstream_base_url!r})"
        )

    @property
    def server_port(self) -> int:
        if self._httpd is not None:
            return int(self._httpd.server_address[1])
        return self.config.bind_port

    @property
    def url(self) -> str:
        return f"http://{self.config.bind_host}:{self.server_port}"

    def issue_slot_token(self, slot_id: str, *, token: str | None = None) -> str:
        """Register or mint a secret bearer token for an allowed worker slot."""
        if not _SLOT_SUFFIX_RE.fullmatch(slot_id):
            raise ValueError(f"invalid slot_id: {slot_id!r}")
        if token is None:
            secret_token = f"{self.config.dummy_token_prefix}{slot_id}.{secrets.token_urlsafe(24)}"
        else:
            secret_token = token.strip()
            if not secret_token or secret_token != token:
                raise ValueError("slot token cannot be empty or have outer whitespace")
        secret_bytes = secret_token.encode("utf-8")
        if self._control_token is not None and hmac.compare_digest(
            self._control_token.encode(), secret_bytes
        ):
            raise ValueError("slot token must differ from the control token")
        with self._lock:
            for other_slot, other_token in self._slot_tokens.items():
                if other_slot != slot_id and hmac.compare_digest(
                    other_token.encode("utf-8"), secret_bytes
                ):
                    # A shared value would let auth misattribute one slot's traffic to another.
                    raise ValueError("slot token value is already registered to another slot")
            if slot_id not in self._slot_tokens and (
                len(self._slot_tokens) >= self.config.max_tracked_slots
            ):
                raise ValueError("max_tracked_slots limit reached")
            if self._slot_tokens.get(slot_id) != secret_token:
                credential, attempt = self._admission.get(slot_id, (0, 0))
                self._admission[slot_id] = credential + 1, attempt
            self._slot_tokens[slot_id] = secret_token
        return secret_token

    def _advance_attempt(self, slot_id: str) -> None:
        if slot_id in self._admission:
            credential, attempt = self._admission[slot_id]
            self._admission[slot_id] = credential, attempt + 1

    def bind_slot_run(self, slot_id: str, run_id: str) -> None:
        """Host-only attribution for a leased slot on a shared gateway."""
        with self._lock:
            if slot_id not in self._slot_tokens or not re.fullmatch(r"[!-~]+", run_id):
                raise ValueError("invalid slot or run ID")
            if self.config.run_id is not None and self.config.run_id != run_id:
                raise ValueError("gateway is pinned to a different run")
            if self._slot_runs.get(slot_id) != run_id:
                self._advance_attempt(slot_id)
            self._slot_runs[slot_id] = run_id

    def unbind_slot_run(self, slot_id: str) -> None:
        with self._lock:
            if self._slot_runs.pop(slot_id, None) is not None:
                self._advance_attempt(slot_id)

    def slot_run(self, slot_id: str) -> str | None:
        with self._lock:
            return self._slot_runs.get(slot_id, self.config.run_id)

    def reset_slot_budget(self, slot_id: str) -> None:
        """Host-only: re-arm one slot's wall clock and token counters for a new attempt.

        Call this from the host when a Firecracker slot starts a new attempt. It is not
        reachable from the guest HTTP surface. Requests still in flight from the previous
        attempt settle against the retired budget, never against the fresh one.
        """
        if not _SLOT_SUFFIX_RE.fullmatch(slot_id):
            raise ValueError(f"invalid slot_id: {slot_id!r}")
        with self._lock:
            self._advance_attempt(slot_id)
            self._slots.pop(slot_id, None)

    def reset_all_slot_budgets(self) -> None:
        """Host-only: re-arm every slot's wall clock and token counters."""
        with self._lock:
            for slot_id in self._admission:
                self._advance_attempt(slot_id)
            self._slots.clear()

    def slot_token(self, slot_id: str) -> str:
        """Return the registered secret bearer token for a configured slot."""
        with self._lock:
            return self._slot_tokens[slot_id]

    def start(self) -> None:
        if self._httpd is not None:
            return
        if self.control_server is not None:
            self.control_server.start()
        try:
            self._start_listener()
        except BaseException:
            if self.control_server is not None:
                self.control_server.stop()
            raise

    def _start_listener(self) -> None:
        httpd = _GatewayThreadingHTTPServer(
            (self.config.bind_host, self.config.bind_port),
            _InferenceGatewayHandler,
            self,
        )
        try:
            thread = threading.Thread(
                target=httpd.serve_forever,
                name="swarmlab-inference-gateway",
                daemon=True,
            )
            thread.start()
        except BaseException:
            httpd.server_close()
            raise
        self._httpd = httpd
        self._thread = thread

    def stop(self) -> None:
        """Close the listeners. Accepted guest handlers may finish and charge after return."""
        if self.control_server is not None:
            self.control_server.stop()
        httpd = self._httpd
        thread = self._thread
        self._httpd = None
        self._thread = None
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
        if thread is not None:
            thread.join(timeout=5.0)

    def __enter__(self) -> InferenceGatewayServer:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.stop()

    def scrub_secret(self, text: str) -> str:
        """Remove any literal or URL-encoded copy of the upstream key or control token."""
        for secret, placeholder in self._secrets:
            text = text.replace(secret, placeholder)
        return text

    def scrub_bytes(self, data: bytes) -> bytes:
        """Scrub the upstream key and the control token from a byte payload."""
        for secret, placeholder in self._secrets:
            data = data.replace(secret.encode(), placeholder.encode())
        return data

    def is_path_allowed(self, raw_path: str) -> bool:
        """Allow only normalized paths under configured allowed_path_prefixes."""
        if not raw_path or "\x00" in raw_path or "\\" in raw_path:
            return False
        parsed = urllib.parse.urlsplit(raw_path)
        if parsed.scheme or parsed.netloc:
            return False
        decoded_path = urllib.parse.unquote(parsed.path)
        if "\x00" in decoded_path or "\\" in decoded_path:
            return False
        if not parsed.path.startswith("/"):
            return False
        raw_segments = parsed.path.split("/")
        decoded_segments = decoded_path.split("/")
        if ".." in raw_segments or ".." in decoded_segments:
            return False
        return any(
            parsed.path.startswith(prefix) and decoded_path.startswith(prefix)
            for prefix in self.config.allowed_path_prefixes
        )

    def validate_guest_auth(self, authorization_header: str) -> str | None:
        """Validate a per-slot secret bearer token in constant time; fail closed when unconfigured."""
        parts = authorization_header.strip().split(" ", 1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            return None
        candidate = parts[1].strip()
        if not candidate:
            return None
        candidate_bytes = candidate.encode("utf-8")
        with self._lock:
            if not self._slot_tokens:
                return None
            items = tuple(self._slot_tokens.items())
        matched_slot: str | None = None
        for slot_id, expected_token in items:
            if hmac.compare_digest(candidate_bytes, expected_token.encode("utf-8")):
                matched_slot = slot_id
        return matched_slot

    def authenticate_attempt(self, header: str) -> tuple[str | None, tuple[int, int]]:
        """Capture the credential and host attempt with the authentication decision."""
        with self._lock:
            slot_id = self.validate_guest_auth(header)
            return slot_id, self._admission[slot_id] if slot_id is not None else (0, 0)

    def reserve_attempt(
        self,
        slot_id: str,
        stamp: tuple[int, int],
        body: bytes,
        requested_deadline: float | None,
        requested_budget: int | None,
    ) -> tuple[str | None, tuple[float, int, int, str | None, int]]:
        """Fence stale handlers before creating a budget or reading run attribution."""
        with self._lock:
            status = protocol.fence(stamp, self._admission[slot_id])
            if status == 401:
                raise RoutingError(401, "invalid_guest_token")
            if status == 409:
                raise RoutingError(409, "stale_slot_attempt")
            run_id = self.slot_run(slot_id)
            reservation = self.reserve_slot_budget(
                slot_id=slot_id,
                body=body,
                requested_deadline=requested_deadline,
                requested_budget=requested_budget,
            )
            return run_id, reservation

    def reserve_slot_budget(
        self,
        *,
        slot_id: str,
        body: bytes,
        requested_deadline: float | None,
        requested_budget: int | None,
    ) -> tuple[float, int, int, str | None, int]:
        """Atomically verify deadline and reserve token budget for an authenticated slot.

        Returns ``(remaining_seconds, reserved_tokens, prompt_estimate, error, epoch)``.
        """
        now = time.monotonic()
        prompt_est = max(1, (len(body) + 3) // 4)
        explicit_cap = _extract_requested_max_tokens(body)

        with self._lock:
            state = self._slots.get(slot_id)
            if state is None:
                if len(self._slots) >= self.config.max_tracked_slots:
                    return 0.0, 0, prompt_est, "token_budget_exceeded", -1
                deadline = min(
                    requested_deadline or self.config.default_deadline_seconds,
                    self.config.max_deadline_seconds,
                )
                budget = (
                    min(requested_budget, self.config.default_token_budget)
                    if requested_budget is not None
                    else self.config.default_token_budget
                )
                self._budget_epoch += 1
                state = _SlotBudgetState(
                    started_monotonic=now,
                    deadline_seconds=deadline,
                    token_budget=budget,
                    epoch=self._budget_epoch,
                )
                self._slots[slot_id] = state

            elapsed = now - state.started_monotonic
            remaining = state.deadline_seconds - elapsed
            reserve, error = protocol.reserve(
                state.token_budget - state.tokens_used - state.tokens_reserved,
                remaining,
                prompt_est,
                explicit_cap,
                self.config.default_request_token_reserve,
            )
            if error:
                return max(0.0, remaining), 0, prompt_est, error, state.epoch
            state.tokens_reserved += reserve
            return remaining, reserve, prompt_est, None, state.epoch

    def settle_slot_budget(
        self,
        *,
        slot_id: str,
        reserved_tokens: int,
        actual_tokens: int,
        epoch: int | None = None,
    ) -> None:
        """Release reserved tokens and charge settled tokens for an authenticated slot.

        When ``epoch`` is given and the slot was reset after the reservation, the
        settlement is dropped so a previous attempt cannot charge the fresh budget.
        """
        with self._lock:
            state = self._slots.get(slot_id)
            if state is not None:
                state.tokens_used, state.tokens_reserved = protocol.settle(
                    state.tokens_used,
                    state.tokens_reserved,
                    state.epoch,
                    epoch,
                    reserved_tokens,
                    actual_tokens,
                )

    def forward_to_upstream(
        self,
        *,
        method: str,
        path: str,
        request_headers: dict[str, str],
        body: bytes,
        session_key: str,
        timeout_seconds: float,
        lease: Lease | None = None,
        run_id: str | None = None,
    ) -> tuple[int, dict[str, str], bytes, str | None]:
        """Forward a sanitized guest request to the real upstream inference endpoint."""
        clean_path = path if path.startswith("/") else f"/{path}"
        lease = lease or self.router.lease(session_key, prefix_hash=derive_prefix_hash(body))
        self.router.check_lease(lease)
        target_url = f"{lease.origin}{clean_path}"

        outbound_headers: dict[str, str] = {}
        for key, value in request_headers.items():
            lower = key.lower()
            if lower in _ALLOWED_OUTBOUND_HEADERS and "\r" not in value and "\n" not in value:
                outbound_headers[key] = value
        trusted_run = self.config.run_id or run_id
        if trusted_run is not None:
            outbound_headers["X-SwarmLab-Run-Id"] = trusted_run
        # Force identity encoding so upstream responses cannot hide token usage inside gzip.
        outbound_headers["Accept-Encoding"] = "identity"

        auth_value = (
            f"{self.config.upstream_auth_scheme} {self._upstream_key}"
            if self.config.upstream_auth_scheme
            else self._upstream_key
        )
        outbound_headers[self.config.upstream_auth_header] = auth_value
        outbound_headers[self.config.session_key_header] = session_key

        req = urllib.request.Request(
            target_url,
            data=body if method == "POST" else None,
            headers=outbound_headers,
            method=method,
        )

        effective_timeout = max(0.01, min(self.config.upstream_timeout_seconds, timeout_seconds))
        hard_deadline = time.monotonic() + effective_timeout
        watchdog = _HeaderDeadlineWatchdog(hard_deadline)
        with self._lock:
            self._active_requests += 1

        try:
            _WATCHDOG_LOCAL.watchdog = watchdog
            watchdog.start()
            try:
                opened = self._opener.open(req, timeout=effective_timeout)
            finally:
                watchdog.disarm()
                _WATCHDOG_LOCAL.watchdog = None
            if watchdog.fired:
                with contextlib.suppress(OSError):
                    opened.close()
                raise _UpstreamDeadlineError("upstream response headers exceeded deadline")
            with opened as raw_resp:
                resp = cast(HTTPResponse, raw_resp)
                raw_body = _read_bounded_with_deadline(
                    resp,
                    max_bytes=self.config.max_response_body_bytes,
                    hard_deadline=hard_deadline,
                )
                lengths = resp.headers.get_all("Content-Length")
                if lengths and (
                    lengths != [str(len(raw_body))] or resp.headers.get("Transfer-Encoding")
                ):
                    raise http.client.IncompleteRead(raw_body)
                resp_body = self.scrub_bytes(raw_body)
                resp_headers = {k: v for k, v in resp.headers.items()}
                return int(resp.status), resp_headers, resp_body, None
        except _UpstreamRedirectError as exc:
            payload = json.dumps({"error": "upstream_redirect_forbidden"}).encode("utf-8")
            return (
                502,
                {"Content-Type": "application/json"},
                payload,
                f"upstream_redirect_{exc.status_code}",
            )
        except _UpstreamBodyTooLargeError:
            payload = json.dumps({"error": "upstream_response_too_large"}).encode("utf-8")
            return 502, {"Content-Type": "application/json"}, payload, "upstream_response_too_large"
        except _UpstreamDeadlineError:
            payload = json.dumps({"error": "upstream_timeout"}).encode("utf-8")
            return 504, {"Content-Type": "application/json"}, payload, "upstream_timeout"
        except urllib.error.HTTPError as exc:
            if 300 <= exc.code < 400:
                exc.close()
                payload = json.dumps({"error": "upstream_redirect_forbidden"}).encode("utf-8")
                return (
                    502,
                    {"Content-Type": "application/json"},
                    payload,
                    f"upstream_redirect_{exc.code}",
                )
            try:
                raw_err = _read_bounded_with_deadline(
                    exc,
                    max_bytes=self.config.max_response_body_bytes,
                    hard_deadline=hard_deadline,
                )
            except _UpstreamBodyTooLargeError:
                payload = json.dumps({"error": "upstream_response_too_large"}).encode("utf-8")
                return (
                    502,
                    {"Content-Type": "application/json"},
                    payload,
                    "upstream_response_too_large",
                )
            except _UpstreamDeadlineError:
                payload = json.dumps({"error": "upstream_timeout"}).encode("utf-8")
                return 504, {"Content-Type": "application/json"}, payload, "upstream_timeout"
            finally:
                exc.close()
            scrubbed_err = self.scrub_bytes(raw_err)
            resp_headers = {k: v for k, v in exc.headers.items()} if exc.headers else {}
            if not scrubbed_err:
                scrubbed_err = json.dumps({"error": f"upstream_http_{exc.code}"}).encode("utf-8")
            return int(exc.code), resp_headers, scrubbed_err, f"upstream_http_{exc.code}"
        except TimeoutError:
            payload = json.dumps({"error": "upstream_timeout"}).encode("utf-8")
            return 504, {"Content-Type": "application/json"}, payload, "upstream_timeout"
        except urllib.error.URLError as exc:
            is_timeout = isinstance(exc.reason, TimeoutError) or (
                "timed out" in str(exc.reason).lower()
            )
            if is_timeout:
                payload = json.dumps({"error": "upstream_timeout"}).encode("utf-8")
                return 504, {"Content-Type": "application/json"}, payload, "upstream_timeout"
            reason = self.scrub_secret(type(exc.reason).__name__ if exc.reason else "url_error")
            payload = json.dumps({"error": "upstream_unreachable", "detail": reason}).encode(
                "utf-8"
            )
            return 502, {"Content-Type": "application/json"}, payload, f"upstream_error:{reason}"
        except (OSError, http.client.HTTPException) as exc:
            if watchdog.fired or time.monotonic() >= hard_deadline:
                payload = json.dumps({"error": "upstream_timeout"}).encode("utf-8")
                return 504, {"Content-Type": "application/json"}, payload, "upstream_timeout"
            reason = self.scrub_secret(type(exc).__name__)
            payload = json.dumps({"error": "upstream_unreachable", "detail": reason}).encode(
                "utf-8"
            )
            return 502, {"Content-Type": "application/json"}, payload, f"upstream_error:{reason}"
        finally:
            with self._lock:
                self._active_requests = max(0, self._active_requests - 1)

    def record_telemetry(
        self,
        *,
        slot_id: str,
        attempt_id: str,
        session_key: str,
        method: str,
        path: str,
        status_code: int,
        latency_ms: float,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int,
        error: str | None,
    ) -> None:
        event = GatewayTelemetryEvent(
            timestamp_utc=datetime.now(UTC).isoformat(),
            slot_id=self.scrub_secret(slot_id),
            attempt_id=self.scrub_secret(attempt_id),
            session_key=self.scrub_secret(session_key),
            method=method,
            path=self.scrub_secret(path),
            status_code=status_code,
            latency_ms=round(latency_ms, 3),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            error=self.scrub_secret(error) if error is not None else None,
        )
        with self._lock:
            self._events.append(event)
            self._total_requests += 1
            self._total_prompt_tokens += prompt_tokens
            self._total_completion_tokens += completion_tokens
            self._total_latency_ms += latency_ms
            if status_code >= 400:
                self._error_count += 1
        if self._telemetry_sink is not None:
            self._telemetry_sink(event)

    def telemetry_events(self) -> tuple[GatewayTelemetryEvent, ...]:
        with self._lock:
            return tuple(self._events)

    def stats(self) -> InferenceBackendStats:
        with self._lock:
            elapsed = max(0.001, time.monotonic() - self._started_monotonic)
            total_tokens = self._total_prompt_tokens + self._total_completion_tokens
            avg_latency = (
                self._total_latency_ms / self._total_requests if self._total_requests > 0 else 0.0
            )
            return InferenceBackendStats(
                backend_name=self._backend_name,
                active_requests=self._active_requests,
                total_requests=self._total_requests,
                total_prompt_tokens=self._total_prompt_tokens,
                total_completion_tokens=self._total_completion_tokens,
                tokens_per_second=round(total_tokens / elapsed, 3),
                prefix_cache_hit_pct=None,
                avg_latency_ms=round(avg_latency, 3),
                error_count=self._error_count,
            )
