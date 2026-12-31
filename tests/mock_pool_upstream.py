"""Deterministic loopback mock upstream for InferenceGatewayServer stress tests.

Binds strictly to 127.0.0.1:0 (zero external network calls) and implements both
OpenAI-compatible (/v1/chat/completions, /v1/models) and Anthropic-compatible
(/v1/messages) contracts with configurable per-seat and pool RPM/TPM buckets,
concurrency limits, latency distributions, 429 + Retry-After, 503 preemption
faults, connection drops, and payload digest recording for dedupe checks.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import re
import selectors
import socket
import threading
import time
import urllib.parse
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Literal, cast

ProviderName = Literal["openai", "anthropic", "codex", "gemini", "mock"]

DEFAULT_MAX_REQUEST_BODY_BYTES = 1 * 1024 * 1024
DEFAULT_SOCKET_TIMEOUT_SECONDS = 5.0
_READ_CHUNK_BYTES = 16 * 1024
_SAFE_MODEL_RE = re.compile(r"^[A-Za-z0-9._:/-]{1,128}$")
_SECRET_MODEL_RE = re.compile(
    r"(?:sk"
    + r"-(?:ant-|proj-|svcacct-|[A-Za-z0-9_-]{12,})|gh"
    + r"[pousr]_|github"
    + r"_pat_|xox[abprs]-|AI"
    + r"za|AK"
    + r"IA|-----BEGIN)",
    re.IGNORECASE,
)


def _hash_optional(value: str | None) -> str | None:
    if value is None or not value:
        return None
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _safe_model_label(model: str, default_model: str) -> str:
    cleaned = model.strip()
    if not cleaned:
        return default_model
    if _SECRET_MODEL_RE.search(cleaned) or not _SAFE_MODEL_RE.fullmatch(cleaned):
        return "[REDACTED:MODEL]"
    return cleaned


# SPEC-1000 Axis B deterministic latency mixture: 70% 3s, 25% 15s, 5% 60s.
SPEC_LATENCY_DISTRIBUTION: tuple[tuple[float, float], ...] = (
    (0.70, 3.0),
    (0.25, 15.0),
    (0.05, 60.0),
)


@dataclass(frozen=True)
class UpstreamFault:
    """Explicit fault specification for scripted or injected upstream behavior."""

    status_code: int = 200
    reason: str = "scripted_fault"
    retry_after_s: float | None = None
    delay_s: float = 0.0
    drop_connection: bool = False
    incomplete_body: bool = False
    padding_bytes: int = 0
    omit_usage: bool = False
    body_override: bytes | None = None


@dataclass(frozen=True)
class MockPoolUpstreamConfig:
    """Configuration for MockPoolUpstreamServer."""

    provider: ProviderName = "openai"
    seed: int = 2312
    seat_count: int = 4
    seat_rpm_limit: int | None = None
    seat_tpm_limit: int | None = None
    seat_max_concurrent: int | None = None
    pool_rpm_limit: int | None = None
    pool_tpm_limit: int | None = None
    window_seconds: float = 60.0
    retry_after_seconds: float = 5.0
    retry_after_long_seconds: float = 30.0
    prompt_tokens: int = 1024
    completion_tokens: int = 128
    derive_tokens_from_payload: bool = False
    base_latency_s: float = 0.0
    latency_distribution: tuple[tuple[float, float], ...] | None = None
    latency_scale: float = 1.0
    inject_429_rate: float = 0.0
    inject_503_rate: float = 0.0
    inject_drop_rate: float = 0.0
    inject_timeout_rate: float = 0.0
    timeout_delay_s: float = 2.0
    response_padding_bytes: int = 0
    expected_auth_header: str | None = None
    expected_auth_value: str | None = None
    max_request_body_bytes: int = DEFAULT_MAX_REQUEST_BODY_BYTES
    socket_timeout_seconds: float = DEFAULT_SOCKET_TIMEOUT_SECONDS
    fault_schedule: dict[int, UpstreamFault] = field(default_factory=dict[int, UpstreamFault])

    def __post_init__(self) -> None:
        if self.seat_count < 1:
            raise ValueError("seat_count must be >= 1")
        if not math.isfinite(self.window_seconds) or self.window_seconds <= 0.0:
            raise ValueError("window_seconds must be finite and positive")
        if not math.isfinite(self.retry_after_seconds) or self.retry_after_seconds < 0.0:
            raise ValueError("retry_after_seconds must be finite and non-negative")
        if not math.isfinite(self.retry_after_long_seconds) or self.retry_after_long_seconds < 0.0:
            raise ValueError("retry_after_long_seconds must be finite and non-negative")
        if not math.isfinite(self.latency_scale) or self.latency_scale < 0.0:
            raise ValueError("latency_scale must be finite and non-negative")
        if not math.isfinite(self.base_latency_s) or self.base_latency_s < 0.0:
            raise ValueError("base_latency_s must be finite and non-negative")
        if not math.isfinite(self.timeout_delay_s) or self.timeout_delay_s < 0.0:
            raise ValueError("timeout_delay_s must be finite and non-negative")
        if self.max_request_body_bytes < 1:
            raise ValueError("max_request_body_bytes must be >= 1")
        if not math.isfinite(self.socket_timeout_seconds) or self.socket_timeout_seconds <= 0.0:
            raise ValueError("socket_timeout_seconds must be finite and positive")
        if self.prompt_tokens < 0 or self.completion_tokens < 0 or self.response_padding_bytes < 0:
            raise ValueError("token counts and padding bytes must be non-negative")
        for rate_name, rate in (
            ("inject_429_rate", self.inject_429_rate),
            ("inject_503_rate", self.inject_503_rate),
            ("inject_drop_rate", self.inject_drop_rate),
            ("inject_timeout_rate", self.inject_timeout_rate),
        ):
            if not math.isfinite(rate) or not 0.0 <= rate <= 1.0:
                raise ValueError(f"{rate_name} must be in [0.0, 1.0]")
        if (
            self.inject_429_rate
            + self.inject_503_rate
            + self.inject_drop_rate
            + self.inject_timeout_rate
            > 1.0 + 1e-9
        ):
            raise ValueError("combined fault injection rates must not exceed 1.0")
        for limit_name, limit_val in (
            ("seat_rpm_limit", self.seat_rpm_limit),
            ("seat_tpm_limit", self.seat_tpm_limit),
            ("seat_max_concurrent", self.seat_max_concurrent),
            ("pool_rpm_limit", self.pool_rpm_limit),
            ("pool_tpm_limit", self.pool_tpm_limit),
        ):
            if limit_val is not None and limit_val < 1:
                raise ValueError(f"{limit_name} must be >= 1 when set")
        if self.latency_distribution is not None:
            if not self.latency_distribution:
                raise ValueError("latency_distribution cannot be empty")
            total_prob = 0.0
            for prob, seconds in self.latency_distribution:
                if not math.isfinite(prob) or prob <= 0.0:
                    raise ValueError("latency distribution weights must be positive")
                if not math.isfinite(seconds) or seconds < 0.0:
                    raise ValueError("latency distribution seconds must be non-negative")
                total_prob += prob
            if abs(total_prob - 1.0) > 1e-6:
                raise ValueError("latency_distribution probabilities must sum to 1.0")


@dataclass(frozen=True)
class UpstreamRequestRecord:
    """Redacted per-request upstream audit record (zero raw body or secret retention)."""

    seq: int
    timestamp_monotonic: float
    method: str
    path: str
    provider: ProviderName
    seat_id: str
    session_key_sha256: str
    run_id_sha256: str | None
    request_id_sha256: str | None
    auth_present: bool
    auth_matched: bool
    body_sha256: str
    body_bytes: int
    model: str = field(repr=False)
    status_code: int
    reason: str
    fault_tag: str
    retry_after_s: float | None
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "model", _hash_optional(self.model))


def _deterministic_unit(seed: int, namespace: str, provider: str, seat_id: str, seq: int) -> float:
    """Map (seed, namespace, provider, seat_id, seq) deterministically to [0.0, 1.0)."""
    material = f"{seed}:{namespace}:{provider}:{seat_id}:{seq}".encode()
    digest = hashlib.sha256(material).digest()
    integer = int.from_bytes(digest[:8], "big")
    return integer / float(1 << 64)


class _WakeableHTTPServer(ThreadingHTTPServer):
    """Loopback ThreadingHTTPServer with tracked non-daemon handlers and clean draining."""

    allow_reuse_address = True
    daemon_threads = False
    block_on_close = True  # ThreadingMixIn.server_close joins every handler.

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        upstream: MockPoolUpstreamServer,
    ) -> None:
        if server_address[0] != "127.0.0.1":
            raise ValueError("MockPoolUpstreamServer may only bind to 127.0.0.1")
        self.upstream = upstream
        self._wake_reader: socket.socket | None = None
        self._wake_writer: socket.socket | None = None
        self._selector: selectors.BaseSelector | None = None
        self._stop_requested = threading.Event()
        self._serving_done = threading.Event()
        self._serving_done.set()
        self._serve_lock = threading.Lock()
        self._handler_lock = threading.Lock()
        self._active_sockets: set[socket.socket] = set()
        super().__init__(server_address, handler_cls)
        try:
            self._wake_reader, self._wake_writer = socket.socketpair()
            self._wake_reader.setblocking(False)
            self._wake_writer.setblocking(False)
            self._selector = selectors.DefaultSelector()
            self._selector.register(self, selectors.EVENT_READ)
            self._selector.register(self._wake_reader, selectors.EVENT_READ)
        except BaseException:
            self.server_close()
            raise

    @property
    def active_handler_count(self) -> int:
        with self._handler_lock:
            return len(self._active_sockets)

    def process_request(
        self,
        request: socket.socket | tuple[bytes, socket.socket],
        client_address: object,
    ) -> None:
        with self._handler_lock:
            if self._stop_requested.is_set():
                self.shutdown_request(request)
                return
            if isinstance(request, socket.socket):
                self._active_sockets.add(request)
        try:
            super().process_request(request, client_address)
        except BaseException:
            with self._handler_lock:
                if isinstance(request, socket.socket):
                    self._active_sockets.discard(request)
            raise

    def process_request_thread(
        self,
        request: socket.socket | tuple[bytes, socket.socket],
        client_address: object,
    ) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            with self._handler_lock:
                if isinstance(request, socket.socket):
                    self._active_sockets.discard(request)

    def drain_handlers(self) -> None:
        """Unblock socket reads before server_close joins the non-daemon threads."""
        with self._handler_lock:
            sockets = list(self._active_sockets)
        for sock in sockets:
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
            with contextlib.suppress(OSError):
                sock.close()

    def serve_forever(self, poll_interval: float | None = None) -> None:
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
        try:
            request, client_address = self.get_request()
        except OSError:
            return
        if not self.verify_request(request, client_address):
            self.shutdown_request(request)
            return
        try:
            self.process_request(request, client_address)
        except Exception:
            self.handle_error(request, client_address)
            self.shutdown_request(request)
        except BaseException:
            self.shutdown_request(request)
            raise

    def shutdown(self) -> None:
        with self._serve_lock:
            if not self._stop_requested.is_set():
                self._stop_requested.set()
                if self._wake_writer is not None and not self._serving_done.is_set():
                    with contextlib.suppress(BlockingIOError, OSError):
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


class _MockPoolUpstreamHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(self._upstream().config.socket_timeout_seconds)

    def log_message(self, format: str, *args: object) -> None:
        return

    def _upstream(self) -> MockPoolUpstreamServer:
        return cast(_WakeableHTTPServer, self.server).upstream

    def do_GET(self) -> None:
        upstream = self._upstream()
        parsed_path = urllib.parse.urlsplit(self.path).path
        if parsed_path == "/v1/models":
            body = json.dumps(
                {
                    "object": "list",
                    "data": [
                        {
                            "id": f"mock-{upstream.config.provider}-model",
                            "object": "model",
                            "owned_by": upstream.config.provider,
                        }
                    ],
                },
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
            self._write_response(200, {"Content-Type": "application/json"}, body)
            return
        self._write_json(404, {"error": {"type": "not_found", "message": "unknown_path"}})

    def _read_bounded_body(
        self, content_length: int
    ) -> tuple[bytes | None, int | None, str | None]:
        """Read exactly ``content_length`` bytes in bounded chunks under socket timeout."""
        if content_length == 0:
            return b"", None, None
        buf = bytearray()
        remaining = content_length
        while remaining > 0:
            try:
                chunk = self.rfile.read(min(_READ_CHUNK_BYTES, remaining))
            except (TimeoutError, OSError):
                return None, 408, "request_body_timeout"
            if not chunk:
                return None, 400, "incomplete_request_body"
            buf.extend(chunk)
            remaining -= len(chunk)
        if len(buf) != content_length:
            return None, 400, "incomplete_request_body"
        return bytes(buf), None, None

    def do_POST(self) -> None:
        upstream = self._upstream()
        parsed_path = urllib.parse.urlsplit(self.path).path
        if parsed_path not in ("/v1/chat/completions", "/v1/messages"):
            self._write_json(404, {"error": {"type": "not_found", "message": "unknown_path"}})
            return

        if self.headers.get("Transfer-Encoding") is not None:
            self._write_json(
                400,
                {
                    "error": {
                        "type": "invalid_request_error",
                        "message": "transfer_encoding_not_supported",
                    }
                },
            )
            return

        content_length_values = self.headers.get_all("Content-Length") or []
        if len(content_length_values) > 1:
            self._write_json(
                400,
                {"error": {"type": "invalid_request_error", "message": "duplicate_content_length"}},
            )
            return
        content_length_raw = content_length_values[0] if content_length_values else "0"
        try:
            content_length = int(content_length_raw.strip())
        except ValueError:
            self._write_json(
                400, {"error": {"type": "invalid_request_error", "message": "bad_content_length"}}
            )
            return
        if content_length < 0:
            self._write_json(
                400, {"error": {"type": "invalid_request_error", "message": "bad_content_length"}}
            )
            return
        if content_length > upstream.config.max_request_body_bytes:
            self._write_json(
                413,
                {"error": {"type": "invalid_request_error", "message": "request_body_too_large"}},
            )
            return

        raw_body, read_err_status, read_err_reason = self._read_bounded_body(content_length)
        if read_err_status is not None or raw_body is None:
            self._write_json(
                read_err_status or 400,
                {
                    "error": {
                        "type": "invalid_request_error",
                        "message": read_err_reason or "incomplete_request_body",
                    }
                },
            )
            return

        headers_lower = {k.lower(): v for k, v in self.headers.items()}
        result = upstream.handle_inference_request(
            method="POST",
            path=parsed_path,
            headers_lower=headers_lower,
            raw_body=raw_body,
        )
        if result.drop_connection:
            with contextlib.suppress(OSError):
                self.connection.shutdown(socket.SHUT_RDWR)
            return
        self._write_response(
            result.status_code,
            result.headers,
            result.body,
            extra_content_length=result.extra_content_length,
        )

    def _write_json(
        self,
        status_code: int,
        payload: dict[str, object],
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if extra_headers:
            headers.update(extra_headers)
        self._write_response(status_code, headers, body)

    def _write_response(
        self,
        status_code: int,
        headers: dict[str, str],
        body: bytes,
        *,
        extra_content_length: int = 0,
    ) -> None:
        try:
            self.send_response(status_code)
            for key, value in headers.items():
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(body) + extra_content_length))
            self.send_header("Connection", "close")
            self.end_headers()
            if body:
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
            return


@dataclass(frozen=True)
class _PreparedReply:
    status_code: int
    headers: dict[str, str]
    body: bytes
    drop_connection: bool = False
    extra_content_length: int = 0


class MockPoolUpstreamServer:
    """Deterministic local HTTP mock upstream with RPM/TPM limits and fault injection."""

    def __init__(
        self,
        config: MockPoolUpstreamConfig | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] | None = None,
        gate_event: threading.Event | None = None,
        max_request_records: int | None = None,
        on_request_started: Callable[[int], None] | None = None,
    ) -> None:
        self.config = config or MockPoolUpstreamConfig()
        self._clock = clock
        self._custom_sleep = sleep_fn
        self._stop_event = threading.Event()
        self._gate_event = gate_event
        self._on_request_started = on_request_started

        self._lock = threading.Lock()
        self._seq = 0
        self._records: list[UpstreamRequestRecord] | deque[UpstreamRequestRecord] = (
            [] if max_request_records is None else deque(maxlen=max_request_records)
        )
        self._seat_events: dict[str, deque[tuple[float, int]]] = {}
        self._pool_events: deque[tuple[float, int]] = deque()
        self._seat_inflight: dict[str, int] = {}
        self._seat_requests: dict[str, int] = {}
        self._seat_429s: dict[str, int] = {}
        self._seat_tokens: dict[str, int] = {}
        self._billed_requests = 0
        self._total_prompt_tokens = 0
        self._total_completion_tokens = 0
        self._total_tokens = 0

        self._httpd: _WakeableHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def _wait_interruptible(self, seconds: float) -> bool:
        """Sleep up to ``seconds``, waking immediately on server stop."""
        if seconds <= 0.0:
            return not self._stop_event.is_set()
        if self._custom_sleep is not None:
            self._custom_sleep(seconds)
            return not self._stop_event.is_set()
        return not self._stop_event.wait(timeout=seconds)

    def _wait_gate_interruptible(self, timeout_s: float = 10.0) -> None:
        if self._gate_event is None:
            return
        deadline = time.monotonic() + timeout_s
        while not self._stop_event.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return
            if self._gate_event.wait(timeout=min(0.05, remaining)):
                return

    def start(self) -> None:
        if self._httpd is not None:
            return
        self._stop_event.clear()
        httpd = _WakeableHTTPServer(("127.0.0.1", 0), _MockPoolUpstreamHandler, self)
        try:
            thread = threading.Thread(
                target=httpd.serve_forever,
                name=f"swarmlab-mock-upstream-{self.config.provider}",
                daemon=False,
            )
            thread.start()
        except BaseException:
            httpd.server_close()
            raise
        self._httpd = httpd
        self._thread = thread

    def stop(self) -> None:
        self._stop_event.set()
        httpd = self._httpd
        thread = self._thread
        if httpd is not None:
            httpd.shutdown()
            httpd.drain_handlers()
            httpd.server_close()
        if thread is not None:
            thread.join()
        self._httpd = None
        self._thread = None

    @property
    def active_handler_count(self) -> int:
        httpd = self._httpd
        return httpd.active_handler_count if httpd is not None else 0

    def __enter__(self) -> MockPoolUpstreamServer:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.stop()

    @property
    def server_port(self) -> int:
        if self._httpd is None:
            return 0
        return int(self._httpd.server_address[1])

    @property
    def url(self) -> str:
        if self._httpd is None:
            raise RuntimeError("MockPoolUpstreamServer is not started")
        return f"http://127.0.0.1:{self.server_port}"

    @property
    def request_count(self) -> int:
        with self._lock:
            return self._seq

    @property
    def billed_requests(self) -> int:
        with self._lock:
            return self._billed_requests

    @property
    def total_prompt_tokens(self) -> int:
        with self._lock:
            return self._total_prompt_tokens

    @property
    def total_completion_tokens(self) -> int:
        with self._lock:
            return self._total_completion_tokens

    @property
    def total_tokens(self) -> int:
        with self._lock:
            return self._total_tokens

    def records(self) -> tuple[UpstreamRequestRecord, ...]:
        with self._lock:
            return tuple(self._records)

    def seat_stats(self) -> dict[str, dict[str, int]]:
        with self._lock:
            seats = sorted(set(self._seat_requests) | set(self._seat_429s) | set(self._seat_tokens))
            return {
                seat: {
                    "requests": self._seat_requests.get(seat, 0),
                    "rate_limited_429": self._seat_429s.get(seat, 0),
                    "tokens": self._seat_tokens.get(seat, 0),
                    "inflight": self._seat_inflight.get(seat, 0),
                }
                for seat in seats
            }

    def reset_stats(self) -> None:
        with self._lock:
            self._seq = 0
            self._records.clear()
            self._seat_events.clear()
            self._pool_events.clear()
            self._seat_inflight.clear()
            self._seat_requests.clear()
            self._seat_429s.clear()
            self._seat_tokens.clear()
            self._billed_requests = 0
            self._total_prompt_tokens = 0
            self._total_completion_tokens = 0
            self._total_tokens = 0

    def _assign_seat(self, session_key: str, seq: int) -> str:
        if session_key:
            digest = hashlib.sha256(f"{self.config.seed}:seat:{session_key}".encode()).digest()
            idx = int.from_bytes(digest[:4], "big") % self.config.seat_count
        else:
            idx = (seq - 1) % self.config.seat_count
        return f"{self.config.provider}-seat-{idx:02d}"

    def _compute_tokens(
        self, parsed_body: dict[str, object] | None, raw_body: bytes
    ) -> tuple[int, int]:
        if not self.config.derive_tokens_from_payload or parsed_body is None:
            return self.config.prompt_tokens, self.config.completion_tokens
        prompt_est = max(1, (len(raw_body) + 3) // 4)
        max_out = self.config.completion_tokens
        for key in ("max_completion_tokens", "max_tokens"):
            val = parsed_body.get(key)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                max_out = min(val, max_out) if max_out > 0 else val
                break
        return prompt_est, max_out

    def _sample_latency(self, seat_id: str, seq: int) -> float:
        cfg = self.config
        if cfg.latency_distribution is not None:
            u = _deterministic_unit(cfg.seed, "latency", cfg.provider, seat_id, seq)
            acc = 0.0
            sampled = cfg.latency_distribution[-1][1]
            for prob, seconds in cfg.latency_distribution:
                acc += prob
                if u < acc:
                    sampled = seconds
                    break
            return max(0.0, sampled * cfg.latency_scale)
        return max(0.0, cfg.base_latency_s * cfg.latency_scale)

    def _prune_window_locked(self, events: deque[tuple[float, int]], now: float) -> None:
        cutoff = now - self.config.window_seconds
        while events and events[0][0] <= cutoff:
            events.popleft()

    def _retry_after_for_window(self, events: deque[tuple[float, int]], now: float) -> float:
        if not events:
            return self.config.retry_after_seconds
        oldest = events[0][0]
        wait = max(0.05, (oldest + self.config.window_seconds) - now)
        return round(max(wait, self.config.retry_after_seconds), 3)

    def handle_inference_request(
        self,
        *,
        method: str,
        path: str,
        headers_lower: dict[str, str],
        raw_body: bytes,
    ) -> _PreparedReply:
        started = self._clock()
        session_key = headers_lower.get("x-swarmlab-session-key", "")
        session_key_sha256 = _hash_optional(session_key) or ""
        run_id_sha256 = _hash_optional(headers_lower.get("x-swarmlab-run-id"))
        request_id_sha256 = _hash_optional(headers_lower.get("x-request-id"))
        body_sha256 = hashlib.sha256(raw_body).hexdigest()

        parsed_body: dict[str, object] | None = None
        if raw_body:
            try:
                loaded: object = json.loads(raw_body.decode("utf-8"))
                if isinstance(loaded, dict):
                    parsed_body = cast(dict[str, object], loaded)
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                parsed_body = None

        default_model = f"mock-{self.config.provider}-model"
        model_obj = parsed_body.get("model") if parsed_body is not None else None
        raw_model = model_obj if isinstance(model_obj, str) and model_obj else default_model
        safe_model = _safe_model_label(raw_model, default_model)

        auth_header_name = (self.config.expected_auth_header or "authorization").lower()
        auth_val = headers_lower.get(auth_header_name)
        auth_present = bool(auth_val)
        if self.config.expected_auth_value is not None:
            auth_matched = auth_val == self.config.expected_auth_value
        else:
            auth_matched = auth_present

        prompt_tokens, completion_tokens = self._compute_tokens(parsed_body, raw_body)
        total_tokens = prompt_tokens + completion_tokens
        # Drop parsed body immediately; never retain raw prompts or user payloads.
        del parsed_body

        with self._lock:
            self._seq += 1
            seq = self._seq
            seat_id = self._assign_seat(session_key, seq)
            self._seat_requests[seat_id] = self._seat_requests.get(seat_id, 0) + 1
            self._seat_inflight[seat_id] = self._seat_inflight.get(seat_id, 0) + 1
            inflight_now = self._seat_inflight[seat_id]

        try:
            if self._on_request_started is not None:
                self._on_request_started(seq)
            if self._gate_event is not None:
                self._wait_gate_interruptible(timeout_s=10.0)
            if self._stop_event.is_set():
                return _PreparedReply(status_code=0, headers={}, body=b"", drop_connection=True)

            if self.config.expected_auth_value is not None and not auth_matched:
                return self._finish_error(
                    seq=seq,
                    started=started,
                    method=method,
                    path=path,
                    seat_id=seat_id,
                    session_key_sha256=session_key_sha256,
                    run_id_sha256=run_id_sha256,
                    request_id_sha256=request_id_sha256,
                    auth_present=auth_present,
                    auth_matched=auth_matched,
                    body_sha256=body_sha256,
                    body_bytes=len(raw_body),
                    model=safe_model,
                    status_code=401,
                    reason="unauthorized",
                    retry_after_s=None,
                )

            scripted = self.config.fault_schedule.get(seq)
            if scripted is not None:
                return self._execute_scripted_fault(
                    fault=scripted,
                    seq=seq,
                    started=started,
                    method=method,
                    path=path,
                    seat_id=seat_id,
                    session_key_sha256=session_key_sha256,
                    run_id_sha256=run_id_sha256,
                    request_id_sha256=request_id_sha256,
                    auth_present=auth_present,
                    auth_matched=auth_matched,
                    body_sha256=body_sha256,
                    body_bytes=len(raw_body),
                    model=safe_model,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                )

            # Check deterministic rate limits atomically against the sliding window.
            limit_reason, retry_after = self._admit_rate_limits(
                seat_id=seat_id,
                inflight_now=inflight_now,
                total_tokens=total_tokens,
            )
            if limit_reason is not None:
                with self._lock:
                    self._seat_429s[seat_id] = self._seat_429s.get(seat_id, 0) + 1
                return self._finish_error(
                    seq=seq,
                    started=started,
                    method=method,
                    path=path,
                    seat_id=seat_id,
                    session_key_sha256=session_key_sha256,
                    run_id_sha256=run_id_sha256,
                    request_id_sha256=request_id_sha256,
                    auth_present=auth_present,
                    auth_matched=auth_matched,
                    body_sha256=body_sha256,
                    body_bytes=len(raw_body),
                    model=safe_model,
                    status_code=429,
                    reason=limit_reason,
                    retry_after_s=retry_after,
                )

            # Deterministic probabilistic fault injection.
            fault_roll = _deterministic_unit(
                self.config.seed, "fault", self.config.provider, seat_id, seq
            )
            r429 = self.config.inject_429_rate
            r503 = r429 + self.config.inject_503_rate
            rdrop = r503 + self.config.inject_drop_rate
            rtimeout = rdrop + self.config.inject_timeout_rate
            if fault_roll < r429:
                ra_roll = _deterministic_unit(
                    self.config.seed, "retry_after", self.config.provider, seat_id, seq
                )
                ra = (
                    self.config.retry_after_seconds
                    if ra_roll < 0.5
                    else self.config.retry_after_long_seconds
                )
                with self._lock:
                    self._seat_429s[seat_id] = self._seat_429s.get(seat_id, 0) + 1
                return self._finish_error(
                    seq=seq,
                    started=started,
                    method=method,
                    path=path,
                    seat_id=seat_id,
                    session_key_sha256=session_key_sha256,
                    run_id_sha256=run_id_sha256,
                    request_id_sha256=request_id_sha256,
                    auth_present=auth_present,
                    auth_matched=auth_matched,
                    body_sha256=body_sha256,
                    body_bytes=len(raw_body),
                    model=safe_model,
                    status_code=429,
                    reason="injected_429",
                    retry_after_s=ra,
                )
            if fault_roll < r503:
                return self._finish_error(
                    seq=seq,
                    started=started,
                    method=method,
                    path=path,
                    seat_id=seat_id,
                    session_key_sha256=session_key_sha256,
                    run_id_sha256=run_id_sha256,
                    request_id_sha256=request_id_sha256,
                    auth_present=auth_present,
                    auth_matched=auth_matched,
                    body_sha256=body_sha256,
                    body_bytes=len(raw_body),
                    model=safe_model,
                    status_code=503,
                    reason="injected_503",
                    retry_after_s=None,
                )
            if fault_roll < rdrop:
                latency_ms = round((self._clock() - started) * 1000.0, 3)
                self._record_and_return(
                    UpstreamRequestRecord(
                        seq=seq,
                        timestamp_monotonic=started,
                        method=method,
                        path=path,
                        provider=self.config.provider,
                        seat_id=seat_id,
                        session_key_sha256=session_key_sha256,
                        run_id_sha256=run_id_sha256,
                        request_id_sha256=request_id_sha256,
                        auth_present=auth_present,
                        auth_matched=auth_matched,
                        body_sha256=body_sha256,
                        body_bytes=len(raw_body),
                        model=safe_model,
                        status_code=0,
                        reason="injected_drop",
                        fault_tag="injected_drop",
                        retry_after_s=None,
                        prompt_tokens=0,
                        completion_tokens=0,
                        total_tokens=0,
                        latency_ms=latency_ms,
                    )
                )
                return _PreparedReply(status_code=0, headers={}, body=b"", drop_connection=True)
            if fault_roll < rtimeout:
                if self.config.timeout_delay_s > 0.0 and not self._wait_interruptible(
                    self.config.timeout_delay_s
                ):
                    return _PreparedReply(status_code=0, headers={}, body=b"", drop_connection=True)
                return self._finish_error(
                    seq=seq,
                    started=started,
                    method=method,
                    path=path,
                    seat_id=seat_id,
                    session_key_sha256=session_key_sha256,
                    run_id_sha256=run_id_sha256,
                    request_id_sha256=request_id_sha256,
                    auth_present=auth_present,
                    auth_matched=auth_matched,
                    body_sha256=body_sha256,
                    body_bytes=len(raw_body),
                    model=safe_model,
                    status_code=504,
                    reason="injected_timeout",
                    retry_after_s=None,
                )

            delay_s = self._sample_latency(seat_id, seq)
            if delay_s > 0.0 and not self._wait_interruptible(delay_s):
                return _PreparedReply(status_code=0, headers={}, body=b"", drop_connection=True)

            body = self._build_success_body(
                path=path,
                seq=seq,
                model=safe_model,
                seat_id=seat_id,
                body_sha256=body_sha256,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                padding_bytes=self.config.response_padding_bytes,
                omit_usage=False,
            )
            latency_ms = round(max(0.0, (self._clock() - started) * 1000.0), 3)
            with self._lock:
                self._billed_requests += 1
                self._total_prompt_tokens += prompt_tokens
                self._total_completion_tokens += completion_tokens
                self._total_tokens += total_tokens
                self._seat_tokens[seat_id] = self._seat_tokens.get(seat_id, 0) + total_tokens
                self._records.append(
                    UpstreamRequestRecord(
                        seq=seq,
                        timestamp_monotonic=started,
                        method=method,
                        path=path,
                        provider=self.config.provider,
                        seat_id=seat_id,
                        session_key_sha256=session_key_sha256,
                        run_id_sha256=run_id_sha256,
                        request_id_sha256=request_id_sha256,
                        auth_present=auth_present,
                        auth_matched=auth_matched,
                        body_sha256=body_sha256,
                        body_bytes=len(raw_body),
                        model=safe_model,
                        status_code=200,
                        reason="ok",
                        fault_tag="ok",
                        retry_after_s=None,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        total_tokens=total_tokens,
                        latency_ms=latency_ms,
                    )
                )
            return _PreparedReply(
                status_code=200,
                headers={
                    "Content-Type": "application/json",
                    "X-Mock-Seat": seat_id,
                    "X-Mock-Upstream-Latency-Ms": f"{latency_ms:.3f}",
                },
                body=body,
            )
        finally:
            with self._lock:
                self._seat_inflight[seat_id] = max(0, self._seat_inflight.get(seat_id, 1) - 1)

    def _admit_rate_limits(
        self,
        *,
        seat_id: str,
        inflight_now: int,
        total_tokens: int,
    ) -> tuple[str | None, float | None]:
        cfg = self.config
        if cfg.seat_max_concurrent is not None and inflight_now > cfg.seat_max_concurrent:
            return "seat_concurrency_429", cfg.retry_after_seconds

        now = self._clock()
        with self._lock:
            seat_q = self._seat_events.setdefault(seat_id, deque())
            self._prune_window_locked(seat_q, now)
            self._prune_window_locked(self._pool_events, now)

            if cfg.seat_rpm_limit is not None and len(seat_q) >= cfg.seat_rpm_limit:
                return "seat_rpm_429", self._retry_after_for_window(seat_q, now)
            if (
                cfg.seat_tpm_limit is not None
                and sum(tok for _, tok in seat_q) + total_tokens > cfg.seat_tpm_limit
            ):
                return "seat_tpm_429", self._retry_after_for_window(seat_q, now)
            if cfg.pool_rpm_limit is not None and len(self._pool_events) >= cfg.pool_rpm_limit:
                return "pool_rpm_429", self._retry_after_for_window(self._pool_events, now)
            if (
                cfg.pool_tpm_limit is not None
                and sum(tok for _, tok in self._pool_events) + total_tokens > cfg.pool_tpm_limit
            ):
                return "pool_tpm_429", self._retry_after_for_window(self._pool_events, now)

            seat_q.append((now, total_tokens))
            self._pool_events.append((now, total_tokens))
        return None, None

    def _execute_scripted_fault(
        self,
        *,
        fault: UpstreamFault,
        seq: int,
        started: float,
        method: str,
        path: str,
        seat_id: str,
        session_key_sha256: str,
        run_id_sha256: str | None,
        request_id_sha256: str | None,
        auth_present: bool,
        auth_matched: bool,
        body_sha256: str,
        body_bytes: int,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> _PreparedReply:
        if fault.delay_s > 0.0 and not self._wait_interruptible(fault.delay_s):
            return _PreparedReply(status_code=0, headers={}, body=b"", drop_connection=True)
        if fault.drop_connection:
            latency_ms = round(max(0.0, (self._clock() - started) * 1000.0), 3)
            self._record_and_return(
                UpstreamRequestRecord(
                    seq=seq,
                    timestamp_monotonic=started,
                    method=method,
                    path=path,
                    provider=self.config.provider,
                    seat_id=seat_id,
                    session_key_sha256=session_key_sha256,
                    run_id_sha256=run_id_sha256,
                    request_id_sha256=request_id_sha256,
                    auth_present=auth_present,
                    auth_matched=auth_matched,
                    body_sha256=body_sha256,
                    body_bytes=body_bytes,
                    model=model,
                    status_code=0,
                    reason=fault.reason,
                    fault_tag=fault.reason,
                    retry_after_s=None,
                    prompt_tokens=0,
                    completion_tokens=0,
                    total_tokens=0,
                    latency_ms=latency_ms,
                )
            )
            return _PreparedReply(status_code=0, headers={}, body=b"", drop_connection=True)

        if fault.status_code != 200:
            if fault.status_code == 429:
                with self._lock:
                    self._seat_429s[seat_id] = self._seat_429s.get(seat_id, 0) + 1
            return self._finish_error(
                seq=seq,
                started=started,
                method=method,
                path=path,
                seat_id=seat_id,
                session_key_sha256=session_key_sha256,
                run_id_sha256=run_id_sha256,
                request_id_sha256=request_id_sha256,
                auth_present=auth_present,
                auth_matched=auth_matched,
                body_sha256=body_sha256,
                body_bytes=body_bytes,
                model=model,
                status_code=fault.status_code,
                reason=fault.reason,
                retry_after_s=fault.retry_after_s,
            )

        body = (
            fault.body_override
            if fault.body_override is not None
            else self._build_success_body(
                path=path,
                seq=seq,
                model=model,
                seat_id=seat_id,
                body_sha256=body_sha256,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                padding_bytes=fault.padding_bytes,
                omit_usage=fault.omit_usage,
            )
        )
        billed_prompt = 0 if fault.omit_usage else prompt_tokens
        billed_completion = 0 if fault.omit_usage else completion_tokens
        billed_total = billed_prompt + billed_completion
        latency_ms = round(max(0.0, (self._clock() - started) * 1000.0), 3)
        with self._lock:
            self._billed_requests += 1
            self._total_prompt_tokens += billed_prompt
            self._total_completion_tokens += billed_completion
            self._total_tokens += billed_total
            self._seat_tokens[seat_id] = self._seat_tokens.get(seat_id, 0) + billed_total
            self._records.append(
                UpstreamRequestRecord(
                    seq=seq,
                    timestamp_monotonic=started,
                    method=method,
                    path=path,
                    provider=self.config.provider,
                    seat_id=seat_id,
                    session_key_sha256=session_key_sha256,
                    run_id_sha256=run_id_sha256,
                    request_id_sha256=request_id_sha256,
                    auth_present=auth_present,
                    auth_matched=auth_matched,
                    body_sha256=body_sha256,
                    body_bytes=body_bytes,
                    model=model,
                    status_code=200,
                    reason=fault.reason,
                    fault_tag=fault.reason,
                    retry_after_s=None,
                    prompt_tokens=billed_prompt,
                    completion_tokens=billed_completion,
                    total_tokens=billed_total,
                    latency_ms=latency_ms,
                )
            )
        return _PreparedReply(
            status_code=200,
            headers={
                "Content-Type": "application/json",
                "X-Mock-Seat": seat_id,
                "X-Mock-Upstream-Latency-Ms": f"{latency_ms:.3f}",
            },
            body=body,
            extra_content_length=1 if fault.incomplete_body else 0,
        )

    def _build_success_body(
        self,
        *,
        path: str,
        seq: int,
        model: str,
        seat_id: str,
        body_sha256: str,
        prompt_tokens: int,
        completion_tokens: int,
        padding_bytes: int,
        omit_usage: bool,
    ) -> bytes:
        marker = f"ok:{self.config.provider}:{seat_id}:seq={seq}:req={body_sha256[:12]}"
        if padding_bytes > 0:
            marker = f"{marker}:{'x' * padding_bytes}"
        if path == "/v1/messages":
            payload: dict[str, object] = {
                "id": f"msg-mock-{seq}",
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [{"type": "text", "text": marker}],
                "stop_reason": "end_turn",
            }
            if not omit_usage:
                payload["usage"] = {
                    "input_tokens": prompt_tokens,
                    "output_tokens": completion_tokens,
                }
        else:
            payload = {
                "id": f"chatcmpl-mock-{seq}",
                "object": "chat.completion",
                "created": 1_700_000_000 + seq,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": marker},
                        "finish_reason": "stop",
                    }
                ],
            }
            if not omit_usage:
                payload["usage"] = {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                }
        return json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")

    def _record_and_return(self, record: UpstreamRequestRecord) -> None:
        with self._lock:
            self._records.append(record)

    def _finish_error(
        self,
        *,
        seq: int,
        started: float,
        method: str,
        path: str,
        seat_id: str,
        session_key_sha256: str,
        run_id_sha256: str | None,
        request_id_sha256: str | None,
        auth_present: bool,
        auth_matched: bool,
        body_sha256: str,
        body_bytes: int,
        model: str,
        status_code: int,
        reason: str,
        retry_after_s: float | None,
    ) -> _PreparedReply:
        latency_ms = round(max(0.0, (self._clock() - started) * 1000.0), 3)
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "X-Mock-Seat": seat_id,
            "X-Mock-Upstream-Latency-Ms": f"{latency_ms:.3f}",
        }
        error_obj: dict[str, object] = {
            "type": reason,
            "code": reason,
            "message": f"mock upstream {reason}",
        }
        if retry_after_s is not None:
            headers["Retry-After"] = str(retry_after_s)
            error_obj["retry_after"] = retry_after_s
        body = json.dumps({"error": error_obj}, separators=(",", ":"), allow_nan=False).encode(
            "utf-8"
        )
        self._record_and_return(
            UpstreamRequestRecord(
                seq=seq,
                timestamp_monotonic=started,
                method=method,
                path=path,
                provider=self.config.provider,
                seat_id=seat_id,
                session_key_sha256=session_key_sha256,
                run_id_sha256=run_id_sha256,
                request_id_sha256=request_id_sha256,
                auth_present=auth_present,
                auth_matched=auth_matched,
                body_sha256=body_sha256,
                body_bytes=body_bytes,
                model=model,
                status_code=status_code,
                reason=reason,
                fault_tag=reason,
                retry_after_s=retry_after_s,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                latency_ms=latency_ms,
            )
        )
        return _PreparedReply(status_code=status_code, headers=headers, body=body)
