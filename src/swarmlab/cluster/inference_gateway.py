"""Host-side inference gateway proxy: real upstream credentials never enter the guest."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import cast

from .config import InferenceBackendStats, InferenceGatewayConfig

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
_STRIPPED_RESPONSE_HEADERS = frozenset(
    {
        *_HOP_BY_HOP_HEADERS,
        "authorization",
        "set-cookie",
        "www-authenticate",
        "x-api-key",
    }
)


def derive_session_key(slot_id: str) -> str:
    """Derive a deterministic per-worker session key for seat and KV-cache affinity."""
    digest = hashlib.sha256(f"swarmlab-worker-session:{slot_id}".encode()).hexdigest()[:16]
    return f"slot-{slot_id}-{digest}"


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
class _AttemptBudgetState:
    started_monotonic: float
    deadline_seconds: float
    token_budget: int
    tokens_used: int = 0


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


def _extract_token_usage(body: bytes) -> tuple[int, int, int]:
    """Extract (prompt_tokens, completion_tokens, total_tokens) from OpenAI/Anthropic JSON."""
    if not body:
        return 0, 0, 0
    try:
        parsed: object = json.loads(body.decode("utf-8", errors="replace"))
    except json.JSONDecodeError:
        return 0, 0, 0
    if not isinstance(parsed, dict):
        return 0, 0, 0
    payload = cast(dict[str, object], parsed)
    usage_obj = payload.get("usage")
    if not isinstance(usage_obj, dict):
        return 0, 0, 0
    usage = cast(dict[str, object], usage_obj)

    def _as_int(keys: tuple[str, ...]) -> int:
        for key in keys:
            val = usage.get(key)
            if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
                return val
        return 0

    prompt_tokens = _as_int(("prompt_tokens", "input_tokens"))
    completion_tokens = _as_int(("completion_tokens", "output_tokens"))
    total_tokens = _as_int(("total_tokens",))
    if total_tokens == 0 and (prompt_tokens > 0 or completion_tokens > 0):
        total_tokens = prompt_tokens + completion_tokens
    return prompt_tokens, completion_tokens, total_tokens


class _GatewayThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        gateway: InferenceGatewayServer,
    ) -> None:
        self.gateway = gateway
        super().__init__(server_address, handler_cls)


class _InferenceGatewayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:
        # Never emit request lines or headers to stderr.
        return

    def _gateway(self) -> InferenceGatewayServer:
        return cast(_GatewayThreadingHTTPServer, self.server).gateway

    def _send_json(self, status: int, payload: dict[str, object]) -> None:
        encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:
        if self.path == "/healthz":
            self._send_json(200, {"status": "ok"})
            return
        self._handle_proxy("GET")

    def do_POST(self) -> None:
        self._handle_proxy("POST")

    def _handle_proxy(self, method: str) -> None:
        gateway = self._gateway()
        start = time.monotonic()

        auth_header = self.headers.get("Authorization", "")
        slot_id = gateway.validate_guest_auth(auth_header)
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

        attempt_id = (self.headers.get("X-SwarmLab-Attempt-Id") or slot_id).strip()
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
        body = self.rfile.read(content_length) if content_length > 0 else b""

        requested_deadline = self._parse_float_header("X-SwarmLab-Deadline-Seconds")
        requested_budget = self._parse_int_header("X-SwarmLab-Token-Budget")

        remaining_seconds, budget_error = gateway.check_attempt_limits(
            attempt_id=attempt_id,
            requested_deadline=requested_deadline,
            requested_budget=requested_budget,
        )
        if budget_error is not None:
            status_code = 504 if budget_error == "attempt_deadline_exceeded" else 429
            gateway.record_telemetry(
                slot_id=slot_id,
                attempt_id=attempt_id,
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
            self._send_json(status_code, {"error": budget_error})
            return

        status, resp_headers, resp_body, error_label = gateway.forward_to_upstream(
            method=method,
            path=self.path,
            request_headers=dict(self.headers.items()),
            body=body,
            session_key=session_key,
            timeout_seconds=remaining_seconds,
        )

        prompt_toks, completion_toks, total_toks = _extract_token_usage(resp_body)
        if total_toks > 0:
            gateway.record_attempt_tokens(attempt_id, total_toks)

        latency_ms = (time.monotonic() - start) * 1000.0
        gateway.record_telemetry(
            slot_id=slot_id,
            attempt_id=attempt_id,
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
    """Host-side HTTP inference proxy mapping dummy guest tokens to real upstream auth."""

    def __init__(
        self,
        config: InferenceGatewayConfig,
        *,
        upstream_api_key: str | None = None,
        telemetry_sink: Callable[[GatewayTelemetryEvent], None] | None = None,
        backend_name: str = "inference-gateway",
    ) -> None:
        self.config = config
        self._upstream_key = _resolve_upstream_key(config, upstream_api_key)
        self._upstream_key_urlencoded = urllib.parse.quote(self._upstream_key, safe="")
        self._telemetry_sink = telemetry_sink
        self._backend_name = backend_name

        self._lock = threading.RLock()
        self._attempts: dict[str, _AttemptBudgetState] = {}
        self._events: deque[GatewayTelemetryEvent] = deque(maxlen=config.max_telemetry_events)
        self._active_requests = 0
        self._total_requests = 0
        self._total_prompt_tokens = 0
        self._total_completion_tokens = 0
        self._total_latency_ms = 0.0
        self._error_count = 0
        self._started_monotonic = time.monotonic()

        self._httpd: _GatewayThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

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

    def start(self) -> None:
        if self._httpd is not None:
            return
        self._httpd = _GatewayThreadingHTTPServer(
            (self.config.bind_host, self.config.bind_port),
            _InferenceGatewayHandler,
            self,
        )
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.1},
            name="swarmlab-inference-gateway",
            daemon=True,
        )
        self._thread.start()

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

    def __enter__(self) -> InferenceGatewayServer:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.stop()

    def scrub_secret(self, text: str) -> str:
        """Remove any literal or URL-encoded copy of the real upstream secret key."""
        cleaned = text.replace(self._upstream_key, "[REDACTED:UPSTREAM_KEY]")
        if self._upstream_key_urlencoded != self._upstream_key:
            cleaned = cleaned.replace(self._upstream_key_urlencoded, "[REDACTED:UPSTREAM_KEY]")
        return cleaned

    def scrub_bytes(self, data: bytes) -> bytes:
        """Scrub the real upstream secret key from a byte payload."""
        if not data:
            return data
        raw_key = self._upstream_key.encode("utf-8")
        encoded_key = self._upstream_key_urlencoded.encode("utf-8")
        placeholder = b"[REDACTED:UPSTREAM_KEY]"
        out = data.replace(raw_key, placeholder)
        if encoded_key != raw_key:
            out = out.replace(encoded_key, placeholder)
        return out

    def validate_guest_auth(self, authorization_header: str) -> str | None:
        """Validate a dummy guest bearer token and return its slot_id or None."""
        parts = authorization_header.strip().split(" ", 1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            return None
        token = parts[1].strip()
        prefix = self.config.dummy_token_prefix
        if not token.startswith(prefix):
            return None
        slot_id = token[len(prefix) :]
        if not _SLOT_SUFFIX_RE.fullmatch(slot_id):
            return None
        if self.config.allowed_slot_ids and slot_id not in self.config.allowed_slot_ids:
            return None
        return slot_id

    def check_attempt_limits(
        self,
        *,
        attempt_id: str,
        requested_deadline: float | None,
        requested_budget: int | None,
    ) -> tuple[float, str | None]:
        """Verify attempt wall-clock deadline and token budget; return remaining seconds."""
        now = time.monotonic()
        with self._lock:
            state = self._attempts.get(attempt_id)
            if state is None:
                deadline = min(
                    requested_deadline or self.config.default_deadline_seconds,
                    self.config.max_deadline_seconds,
                )
                budget = (
                    min(requested_budget, self.config.default_token_budget)
                    if requested_budget is not None
                    else self.config.default_token_budget
                )
                state = _AttemptBudgetState(
                    started_monotonic=now,
                    deadline_seconds=deadline,
                    token_budget=budget,
                )
                self._attempts[attempt_id] = state

            elapsed = now - state.started_monotonic
            remaining = state.deadline_seconds - elapsed
            if remaining <= 0.0:
                return 0.0, "attempt_deadline_exceeded"
            if state.tokens_used >= state.token_budget:
                return remaining, "token_budget_exceeded"
            return remaining, None

    def record_attempt_tokens(self, attempt_id: str, total_tokens: int) -> None:
        with self._lock:
            state = self._attempts.get(attempt_id)
            if state is not None:
                state.tokens_used += total_tokens

    def forward_to_upstream(
        self,
        *,
        method: str,
        path: str,
        request_headers: dict[str, str],
        body: bytes,
        session_key: str,
        timeout_seconds: float,
    ) -> tuple[int, dict[str, str], bytes, str | None]:
        """Forward a sanitized guest request to the real upstream inference endpoint."""
        clean_path = path if path.startswith("/") else f"/{path}"
        target_url = f"{self.config.upstream_base_url}{clean_path}"

        outbound_headers: dict[str, str] = {}
        for key, value in request_headers.items():
            lower = key.lower()
            if lower in _HOP_BY_HOP_HEADERS:
                continue
            if lower in {"authorization", "x-api-key", self.config.upstream_auth_header.lower()}:
                continue
            outbound_headers[key] = value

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

        with self._lock:
            self._active_requests += 1

        try:
            with urllib.request.urlopen(req, timeout=max(0.01, timeout_seconds)) as resp:
                resp_body = self.scrub_bytes(resp.read())
                resp_headers = {k: v for k, v in resp.headers.items()}
                return int(resp.status), resp_headers, resp_body, None
        except urllib.error.HTTPError as exc:
            raw_err = exc.read()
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
                avg_latency_ms=round(avg_latency, 3),
                error_count=self._error_count,
            )
