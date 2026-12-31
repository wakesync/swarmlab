"""Deterministic loopback mock upstream for InferenceGatewayServer stress tests.

Binds strictly to 127.0.0.1:0 (zero external network calls) and implements both
OpenAI-compatible (/v1/chat/completions, /v1/models) and Anthropic-compatible
(/v1/messages) contracts with configurable per-seat and pool RPM/TPM buckets,
concurrency limits, latency distributions, 429 + Retry-After, 503 preemption
faults, connection drops, and exact request/payload recording for dedupe checks.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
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
    fault_schedule: dict[int, UpstreamFault] = field(default_factory=dict[int, UpstreamFault])

    def __post_init__(self) -> None:
        if self.seat_count < 1:
            raise ValueError("seat_count must be >= 1")
        if not math.isfinite(self.window_seconds) or self.window_seconds <= 0.0:
            raise ValueError("window_seconds must be finite and positive")
        if not math.isfinite(self.retry_after_seconds) or self.retry_after_seconds < 0.0:
            raise ValueError("retry_after_seconds must be finite and non-negative")
        if not math.isfinite(self.latency_scale) or self.latency_scale < 0.0:
            raise ValueError("latency_scale must be finite and non-negative")
        if self.prompt_tokens < 0 or self.completion_tokens < 0:
            raise ValueError("token counts must be non-negative")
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
    """Redacted per-request upstream audit record for accounting and dedupe oracles."""

    seq: int
    timestamp_monotonic: float
    method: str
    path: str
    provider: ProviderName
    seat_id: str
    session_key: str
    run_id: str | None
    request_id: str | None
    auth_present: bool
    auth_matched: bool
    body_sha256: str
    body_bytes: int
    model: str
    status_code: int
    reason: str
    retry_after_s: float | None
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    parsed_body: dict[str, object] | None = None


def _deterministic_unit(seed: int, namespace: str, provider: str, seat_id: str, seq: int) -> float:
    """Map (seed, namespace, provider, seat_id, seq) deterministically to [0.0, 1.0)."""
    material = f"{seed}:{namespace}:{provider}:{seat_id}:{seq}".encode()
    digest = hashlib.sha256(material).digest()
    integer = int.from_bytes(digest[:8], "big")
    return integer / float(1 << 64)


class _WakeableHTTPServer(ThreadingHTTPServer):
    """Loopback ThreadingHTTPServer with immediate wakeable shutdown."""

    allow_reuse_address = True
    daemon_threads = True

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
            ).encode("utf-8")
            self._write_response(200, {"Content-Type": "application/json"}, body)
            return
        self._write_json(404, {"error": {"type": "not_found", "message": "unknown_path"}})

    def do_POST(self) -> None:
        upstream = self._upstream()
        parsed_path = urllib.parse.urlsplit(self.path).path
        if parsed_path not in ("/v1/chat/completions", "/v1/messages"):
            self._write_json(404, {"error": {"type": "not_found", "message": "unknown_path"}})
            return

        content_length_raw = self.headers.get("Content-Length", "0")
        try:
            content_length = int(content_length_raw)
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

        raw_body = self.rfile.read(content_length) if content_length > 0 else b""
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
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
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
        sleep_fn: Callable[[float], None] = time.sleep,
        gate_event: threading.Event | None = None,
        on_request_started: Callable[[int], None] | None = None,
    ) -> None:
        self.config = config or MockPoolUpstreamConfig()
        self._clock = clock
        self._sleep = sleep_fn
        self._gate_event = gate_event
        self._on_request_started = on_request_started

        self._lock = threading.Lock()
        self._seq = 0
        self._records: list[UpstreamRequestRecord] = []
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

    def start(self) -> None:
        if self._httpd is not None:
            return
        httpd = _WakeableHTTPServer(("127.0.0.1", 0), _MockPoolUpstreamHandler, self)
        try:
            thread = threading.Thread(
                target=httpd.serve_forever,
                name=f"swarmlab-mock-upstream-{self.config.provider}",
                daemon=True,
            )
            thread.start()
        except BaseException:
            httpd.server_close()
            raise
        self._httpd = httpd
        self._thread = thread

    def stop(self) -> None:
        httpd = self._httpd
        thread = self._thread
        self._httpd = None
        self._thread = None
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
        if thread is not None:
            thread.join(timeout=5.0)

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
        run_id = headers_lower.get("x-swarmlab-run-id")
        request_id = headers_lower.get("x-request-id")
        body_sha256 = hashlib.sha256(raw_body).hexdigest()

        parsed_body: dict[str, object] | None = None
        if raw_body:
            try:
                loaded: object = json.loads(raw_body.decode("utf-8"))
                if isinstance(loaded, dict):
                    parsed_body = cast(dict[str, object], loaded)
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                parsed_body = None

        model_obj = parsed_body.get("model") if parsed_body is not None else None
        model = (
            model_obj
            if isinstance(model_obj, str) and model_obj
            else f"mock-{self.config.provider}-model"
        )

        auth_header_name = (self.config.expected_auth_header or "authorization").lower()
        auth_val = headers_lower.get(auth_header_name)
        auth_present = bool(auth_val)
        if self.config.expected_auth_value is not None:
            auth_matched = auth_val == self.config.expected_auth_value
        else:
            auth_matched = auth_present

        prompt_tokens, completion_tokens = self._compute_tokens(parsed_body, raw_body)
        total_tokens = prompt_tokens + completion_tokens

        with self._lock:
            self._seq += 1
            seq = self._seq
            seat_id = self._assign_seat(session_key, seq)
            self._seat_requests[seat_id] = self._seat_requests.get(seat_id, 0) + 1
            self._seat_inflight[seat_id] = self._seat_inflight.get(seat_id, 0) + 1
            inflight_now = self._seat_inflight[seat_id]

        if self._on_request_started is not None:
            self._on_request_started(seq)

        try:
            if self._gate_event is not None:
                self._gate_event.wait(timeout=10.0)

            if self.config.expected_auth_value is not None and not auth_matched:
                return self._finish_error(
                    seq=seq,
                    started=started,
                    method=method,
                    path=path,
                    seat_id=seat_id,
                    session_key=session_key,
                    run_id=run_id,
                    request_id=request_id,
                    auth_present=auth_present,
                    auth_matched=auth_matched,
                    body_sha256=body_sha256,
                    body_bytes=len(raw_body),
                    model=model,
                    status_code=401,
                    reason="unauthorized",
                    retry_after_s=None,
                    parsed_body=parsed_body,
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
                    session_key=session_key,
                    run_id=run_id,
                    request_id=request_id,
                    auth_present=auth_present,
                    auth_matched=auth_matched,
                    body_sha256=body_sha256,
                    body_bytes=len(raw_body),
                    model=model,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    parsed_body=parsed_body,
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
                    session_key=session_key,
                    run_id=run_id,
                    request_id=request_id,
                    auth_present=auth_present,
                    auth_matched=auth_matched,
                    body_sha256=body_sha256,
                    body_bytes=len(raw_body),
                    model=model,
                    status_code=429,
                    reason=limit_reason,
                    retry_after_s=retry_after,
                    parsed_body=parsed_body,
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
                    session_key=session_key,
                    run_id=run_id,
                    request_id=request_id,
                    auth_present=auth_present,
                    auth_matched=auth_matched,
                    body_sha256=body_sha256,
                    body_bytes=len(raw_body),
                    model=model,
                    status_code=429,
                    reason="injected_429",
                    retry_after_s=ra,
                    parsed_body=parsed_body,
                )
            if fault_roll < r503:
                return self._finish_error(
                    seq=seq,
                    started=started,
                    method=method,
                    path=path,
                    seat_id=seat_id,
                    session_key=session_key,
                    run_id=run_id,
                    request_id=request_id,
                    auth_present=auth_present,
                    auth_matched=auth_matched,
                    body_sha256=body_sha256,
                    body_bytes=len(raw_body),
                    model=model,
                    status_code=503,
                    reason="injected_503",
                    retry_after_s=None,
                    parsed_body=parsed_body,
                )
            if fault_roll < rdrop:
                self._record_and_return(
                    UpstreamRequestRecord(
                        seq=seq,
                        timestamp_monotonic=started,
                        method=method,
                        path=path,
                        provider=self.config.provider,
                        seat_id=seat_id,
                        session_key=session_key,
                        run_id=run_id,
                        request_id=request_id,
                        auth_present=auth_present,
                        auth_matched=auth_matched,
                        body_sha256=body_sha256,
                        body_bytes=len(raw_body),
                        model=model,
                        status_code=0,
                        reason="injected_drop",
                        retry_after_s=None,
                        prompt_tokens=0,
                        completion_tokens=0,
                        total_tokens=0,
                        latency_ms=round((self._clock() - started) * 1000.0, 3),
                        parsed_body=parsed_body,
                    )
                )
                return _PreparedReply(status_code=0, headers={}, body=b"", drop_connection=True)
            if fault_roll < rtimeout:
                if self.config.timeout_delay_s > 0.0:
                    self._sleep(self.config.timeout_delay_s)
                return self._finish_error(
                    seq=seq,
                    started=started,
                    method=method,
                    path=path,
                    seat_id=seat_id,
                    session_key=session_key,
                    run_id=run_id,
                    request_id=request_id,
                    auth_present=auth_present,
                    auth_matched=auth_matched,
                    body_sha256=body_sha256,
                    body_bytes=len(raw_body),
                    model=model,
                    status_code=504,
                    reason="injected_timeout",
                    retry_after_s=None,
                    parsed_body=parsed_body,
                )

            delay_s = self._sample_latency(seat_id, seq)
            if delay_s > 0.0:
                self._sleep(delay_s)

            body = self._build_success_body(
                path=path,
                seq=seq,
                model=model,
                seat_id=seat_id,
                body_sha256=body_sha256,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                padding_bytes=self.config.response_padding_bytes,
                omit_usage=False,
            )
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
                        session_key=session_key,
                        run_id=run_id,
                        request_id=request_id,
                        auth_present=auth_present,
                        auth_matched=auth_matched,
                        body_sha256=body_sha256,
                        body_bytes=len(raw_body),
                        model=model,
                        status_code=200,
                        reason="ok",
                        retry_after_s=None,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        total_tokens=total_tokens,
                        latency_ms=round((self._clock() - started) * 1000.0, 3),
                        parsed_body=parsed_body,
                    )
                )
            return _PreparedReply(
                status_code=200,
                headers={"Content-Type": "application/json", "X-Mock-Seat": seat_id},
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
        session_key: str,
        run_id: str | None,
        request_id: str | None,
        auth_present: bool,
        auth_matched: bool,
        body_sha256: str,
        body_bytes: int,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int,
        parsed_body: dict[str, object] | None,
    ) -> _PreparedReply:
        if fault.delay_s > 0.0:
            self._sleep(fault.delay_s)
        if fault.drop_connection:
            self._record_and_return(
                UpstreamRequestRecord(
                    seq=seq,
                    timestamp_monotonic=started,
                    method=method,
                    path=path,
                    provider=self.config.provider,
                    seat_id=seat_id,
                    session_key=session_key,
                    run_id=run_id,
                    request_id=request_id,
                    auth_present=auth_present,
                    auth_matched=auth_matched,
                    body_sha256=body_sha256,
                    body_bytes=body_bytes,
                    model=model,
                    status_code=0,
                    reason=fault.reason,
                    retry_after_s=None,
                    prompt_tokens=0,
                    completion_tokens=0,
                    total_tokens=0,
                    latency_ms=round((self._clock() - started) * 1000.0, 3),
                    parsed_body=parsed_body,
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
                session_key=session_key,
                run_id=run_id,
                request_id=request_id,
                auth_present=auth_present,
                auth_matched=auth_matched,
                body_sha256=body_sha256,
                body_bytes=body_bytes,
                model=model,
                status_code=fault.status_code,
                reason=fault.reason,
                retry_after_s=fault.retry_after_s,
                parsed_body=parsed_body,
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
                    session_key=session_key,
                    run_id=run_id,
                    request_id=request_id,
                    auth_present=auth_present,
                    auth_matched=auth_matched,
                    body_sha256=body_sha256,
                    body_bytes=body_bytes,
                    model=model,
                    status_code=200,
                    reason=fault.reason,
                    retry_after_s=None,
                    prompt_tokens=billed_prompt,
                    completion_tokens=billed_completion,
                    total_tokens=billed_total,
                    latency_ms=round((self._clock() - started) * 1000.0, 3),
                    parsed_body=parsed_body,
                )
            )
        return _PreparedReply(
            status_code=200,
            headers={"Content-Type": "application/json", "X-Mock-Seat": seat_id},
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
        return json.dumps(payload, separators=(",", ":")).encode("utf-8")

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
        session_key: str,
        run_id: str | None,
        request_id: str | None,
        auth_present: bool,
        auth_matched: bool,
        body_sha256: str,
        body_bytes: int,
        model: str,
        status_code: int,
        reason: str,
        retry_after_s: float | None,
        parsed_body: dict[str, object] | None,
    ) -> _PreparedReply:
        headers: dict[str, str] = {"Content-Type": "application/json", "X-Mock-Seat": seat_id}
        error_obj: dict[str, object] = {
            "type": reason,
            "code": reason,
            "message": f"mock upstream {reason}",
        }
        if retry_after_s is not None:
            headers["Retry-After"] = str(retry_after_s)
            error_obj["retry_after"] = retry_after_s
        body = json.dumps({"error": error_obj}, separators=(",", ":")).encode("utf-8")
        self._record_and_return(
            UpstreamRequestRecord(
                seq=seq,
                timestamp_monotonic=started,
                method=method,
                path=path,
                provider=self.config.provider,
                seat_id=seat_id,
                session_key=session_key,
                run_id=run_id,
                request_id=request_id,
                auth_present=auth_present,
                auth_matched=auth_matched,
                body_sha256=body_sha256,
                body_bytes=body_bytes,
                model=model,
                status_code=status_code,
                reason=reason,
                retry_after_s=retry_after_s,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                latency_ms=round((self._clock() - started) * 1000.0, 3),
                parsed_body=parsed_body,
            )
        )
        return _PreparedReply(status_code=status_code, headers=headers, body=body)
