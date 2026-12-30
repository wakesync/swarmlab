"""Bounded, non-streaming chat completions for operator-configured endpoints."""

from __future__ import annotations

import http.client
import ipaddress
import json
import math
import multiprocessing
import re
import socket
import ssl
import time
from collections.abc import Callable
from decimal import ROUND_CEILING, Decimal
from multiprocessing.connection import Connection
from typing import Any, NoReturn, Protocol, Self, cast
from urllib.parse import urlsplit
from urllib.request import Request

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ._eval_bounded import (
    MAX_DECIMAL_COST_USD,
    MAX_JSON_DEPTH,
    MAX_JSON_INT_DIGITS,
    MAX_JSON_NODES,
    MAX_JSON_NODES_CEILING,
    MAX_JSON_OBJECT_KEYS,
    MAX_REQUEST_COST_DECIMAL_PLACES,
    MAX_REQUEST_COST_DIGITS,
    MAX_TOKEN_COUNT,
    MIN_COST_EXPONENT,
    audit_json_value,
    check_json_depth,
    remaining_seconds,
    require_clean_text,
    require_finite_number,
    require_request_cost_ceiling,
    require_strict_int,
)

MAX_RESPONSE_BYTES = 8 * 1024 * 1024
MAX_REQUEST_BYTES = 8 * 1024 * 1024
MAX_RECORD_JSON_BYTES = 64 * 1024 * 1024
MAX_COMPLETION_TOKENS = 1_000_000
MAX_TIMEOUT_S = 180.0
MIN_TIMEOUT_S = 1.0
MAX_TEMPERATURE = 2.0
MAX_DNS_ADDRS = 64
MAX_RESPONSE_HEADER_COUNT = 64
MAX_RESPONSE_HEADER_LINE_BYTES = 8_192
MAX_RESPONSE_HEADER_BYTES = 32_768
MAX_WIRE_CHOICES = 128
MAX_FINISH_REASON_CHARS = 128
MAX_REFUSAL_INSPECT_CHARS = 512
_BODY_READ_CHUNK_BYTES = 65_536
_MAX_COUNT = MAX_TOKEN_COUNT


class _KeylogControl(Protocol):
    # CPython accepts None to close the keylog; typeshed only declares str.
    keylog_filename: str | None


class EvalClientError(ValueError):
    """Value-free error suitable for publication."""


def unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    if len(pairs) > MAX_JSON_OBJECT_KEYS:
        raise ValueError("JSON object exceeds key limit")
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def _reject_constant(_name: str) -> NoReturn:
    raise ValueError("non-finite JSON number")


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("non-finite JSON number")
    return value


def _bounded_int(text: str) -> int:
    if len(text) > MAX_JSON_INT_DIGITS:
        raise ValueError("oversize JSON integer")
    return int(text)


def strict_json_loads(
    data: str | bytes | bytearray,
    *,
    max_bytes: int,
    parse_float: Callable[[str], object] = _finite_float,
    max_depth: int = MAX_JSON_DEPTH,
    max_nodes: int | None = None,
) -> object:
    """Parse UTF-8 JSON, refusing oversize input, deep nesting, surrogates, duplicate keys and non-finite numbers."""
    require_strict_int("max_bytes", max_bytes, 1, MAX_RECORD_JSON_BYTES)
    require_strict_int("max_depth", max_depth, 1, 1024)
    if max_nodes is None:
        effective_max_nodes = (
            MAX_JSON_NODES
            if max_bytes <= MAX_RESPONSE_BYTES
            else min(MAX_JSON_NODES_CEILING, max(MAX_JSON_NODES, max_bytes // 4))
        )
    else:
        effective_max_nodes = require_strict_int("max_nodes", max_nodes, 1, MAX_JSON_NODES_CEILING)
    raw_data = cast(object, data)
    if isinstance(raw_data, str):
        if len(raw_data) > max_bytes:
            raise ValueError("oversize JSON")
        try:
            raw = raw_data.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError("invalid Unicode surrogate in JSON") from None
        if len(raw) > max_bytes:
            raise ValueError("oversize JSON")
        text = raw_data
    elif isinstance(raw_data, bytes | bytearray):
        if len(raw_data) > max_bytes:
            raise ValueError("oversize JSON")
        try:
            text = bytes(raw_data).decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError("invalid UTF-8 JSON") from None
    else:
        raise ValueError("invalid JSON input")
    check_json_depth(text, max_depth=max_depth)
    try:
        parsed: object = json.loads(
            text,
            parse_float=parse_float,
            parse_int=_bounded_int,
            parse_constant=_reject_constant,
            object_pairs_hook=unique_json_object,
        )
    except RecursionError:
        raise ValueError("JSON nesting too deep") from None
    audit_json_value(parsed, max_depth=max_depth, max_nodes=effective_max_nodes)
    return parsed


class StrictRecord(BaseModel):
    """Immutable evaluation record whose JSON loader refuses ambiguous documents."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, allow_inf_nan=False)

    @classmethod
    def model_validate_json(cls, json_data: str | bytes | bytearray, **kwargs: Any) -> Self:
        # Pydantic alone keeps the last of several duplicate keys.
        strict_json_loads(json_data, max_bytes=MAX_RECORD_JSON_BYTES)
        return super().model_validate_json(json_data, **kwargs)


def _validate_endpoint_url(base_url: str, *, allow_http_localhost: bool) -> None:
    try:
        base_url.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("invalid endpoint") from None
    try:
        url = urlsplit(base_url)
        port = url.port
    except ValueError:
        raise ValueError("invalid endpoint") from None
    host = url.hostname or ""
    local = host in ("localhost", "127.0.0.1", "::1")
    if (
        not re.fullmatch(r"[A-Za-z0-9.:\-\[\]]+", url.netloc)
        or (local and not allow_http_localhost)
        or url.netloc.endswith(":")
        or port == 0
        or any(c in base_url for c in "?#\\")
        or any(ord(c) <= 32 or ord(c) == 127 for c in base_url)
        or not (url.scheme == "https" or (url.scheme == "http" and allow_http_localhost and local))
    ):
        raise ValueError("invalid endpoint")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        try:
            numeric = socket.inet_aton(host)
        except OSError:
            if not re.fullmatch(r"[a-z0-9-]+(?:\.[a-z0-9-]+)*", host):
                raise ValueError("invalid endpoint") from None
        else:
            if str(ipaddress.IPv4Address(numeric)) != host:
                raise ValueError("invalid numeric address") from None
    else:
        address = (ip.ipv4_mapped or ip) if isinstance(ip, ipaddress.IPv6Address) else ip
        if not _public(address) and not (local and allow_http_localhost):
            raise ValueError("non-public endpoint not allowed")


class EvalEndpointConfig(StrictRecord):
    model_config = ConfigDict(
        strict=True, frozen=True, extra="forbid", allow_inf_nan=False, hide_input_in_errors=True
    )
    base_url: str = Field(max_length=2048, repr=False)
    model: str = Field(min_length=1, max_length=256)
    api_key: str = Field(default="", max_length=16384, exclude=True, repr=False)
    allow_http_localhost: bool = False
    timeout_s: float = 60
    max_response_bytes: int = Field(default=2097152, ge=1, le=MAX_RESPONSE_BYTES)
    # Operator-guaranteed upper bound including all provider fees; required for capped runs.
    max_request_cost_usd: Decimal | None = Field(
        default=None,
        ge=0,
        le=MAX_DECIMAL_COST_USD,
        max_digits=MAX_REQUEST_COST_DIGITS,
        decimal_places=MAX_REQUEST_COST_DECIMAL_PLACES,
    )

    @field_validator("max_request_cost_usd")
    @classmethod
    def validate_max_request_cost(cls, value: Decimal | None) -> Decimal | None:
        if value is None:
            return None
        return require_request_cost_ceiling(value)

    @field_validator("timeout_s")
    @classmethod
    def clamp(cls, value: float) -> float:
        return min(MAX_TIMEOUT_S, max(MIN_TIMEOUT_S, value))

    @field_validator("model")
    @classmethod
    def validate_model(cls, value: str) -> str:
        return require_clean_text(
            "model", value, min_chars=1, max_chars=256, max_bytes=1024, allow_nul=False
        )

    @field_validator("api_key")
    @classmethod
    def validate_key(cls, value: str) -> str:
        if any(c in value for c in "\r\n\0"):
            raise ValueError("invalid API key")
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError("invalid API key") from None
        return value

    @model_validator(mode="after")
    def validate_url(self) -> Self:
        _validate_endpoint_url(self.base_url, allow_http_localhost=self.allow_http_localhost)
        return self


def _public(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return address.is_global and not address.is_multicast and not address.is_reserved


type EvalTransport = Callable[[Request, float, int], bytes]


class _BoundedHeaderReader:
    """Enforce per-line, total-byte, count, and deadline bounds while reading HTTP headers."""

    def __init__(self, raw: Any, sock: Any, deadline: float, timeout: float) -> None:
        self._raw = raw
        self._sock = sock
        self._deadline = deadline
        self._timeout = timeout
        self._lines = 0
        self._bytes = 0

    def readline(self, size: int = -1) -> bytes:
        # Per-read socket timeouts bound inactivity; _transport's worker deadline enforces
        # the hard wall-clock ceiling if a peer trickles bytes within a single readline().
        self._sock.settimeout(remaining_seconds(self._deadline, cap=self._timeout))
        cap = MAX_RESPONSE_HEADER_LINE_BYTES + 1
        read_size = cap if size < 0 or size > cap else size
        line = cast(bytes, self._raw.readline(read_size))
        if len(line) > MAX_RESPONSE_HEADER_LINE_BYTES:
            raise ValueError("oversize response header line")
        self._lines += 1
        if self._lines > MAX_RESPONSE_HEADER_COUNT + 2:
            raise ValueError("too many response headers")
        self._bytes += len(line)
        if self._bytes > MAX_RESPONSE_HEADER_BYTES:
            raise ValueError("oversize response headers")
        return line

    def __getattr__(self, name: str) -> Any:
        return getattr(self._raw, name)


def _bounded_response_class(
    sock: Any, deadline: float, timeout: float
) -> type[http.client.HTTPResponse]:
    class _BoundedHTTPResponse(http.client.HTTPResponse):
        def begin(self) -> None:
            raw_fp = self.fp
            self.fp = cast(Any, _BoundedHeaderReader(raw_fp, sock, deadline, timeout))
            try:
                super().begin()
            finally:
                self.fp = raw_fp

    return _BoundedHTTPResponse


def _exchange(req: Request, timeout: float, limit: int, allow_local: bool) -> bytes:
    # Pin the validated address; TLS still authenticates the original hostname.
    timeout_s = require_finite_number(
        "timeout", timeout, low=0.0, high=MAX_TIMEOUT_S, exclusive_low=True
    )
    require_strict_int("limit", limit, 1, MAX_RESPONSE_BYTES)
    if type(allow_local) is not bool:
        raise ValueError("invalid allow_local")
    if req.data is not None:
        if not isinstance(req.data, bytes | bytearray):
            raise ValueError("invalid request body")
        if len(req.data) > MAX_REQUEST_BYTES:
            raise ValueError("oversize request")
    url = urlsplit(req.full_url)
    if url.scheme not in ("http", "https"):
        raise ValueError("invalid endpoint")
    host = url.hostname or ""
    if not host:
        raise ValueError("invalid endpoint")
    if any(c in url.path for c in "\r\n\0") or any(ord(c) <= 32 or ord(c) == 127 for c in url.path):
        raise ValueError("invalid endpoint path")
    req_headers = dict(req.header_items())
    if len(req_headers) > MAX_RESPONSE_HEADER_COUNT:
        raise ValueError("too many request headers")
    req_header_bytes = 0
    for header_name, header_val in req_headers.items():
        if any(c in header_name for c in "\r\n\0:") or any(c in header_val for c in "\r\n\0"):
            raise ValueError("invalid request header")
        try:
            req_header_bytes += len(header_name.encode("utf-8")) + len(header_val.encode("utf-8"))
        except UnicodeEncodeError:
            raise ValueError("invalid request header") from None
        if req_header_bytes > MAX_RESPONSE_HEADER_BYTES:
            raise ValueError("oversize request headers")
    port = url.port or (443 if url.scheme == "https" else 80)
    deadline = time.monotonic() + timeout_s
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    if not infos:
        raise OSError("no validated address reachable")
    if len(infos) > MAX_DNS_ADDRS:
        raise ValueError("too many DNS addresses")
    for _, _, _, _, addr in infos:
        ip = ipaddress.ip_address(str(addr[0]))
        ip = (ip.ipv4_mapped or ip) if isinstance(ip, ipaddress.IPv6Address) else ip
        if not _public(ip) and not (
            allow_local and host in ("localhost", "127.0.0.1", "::1") and ip.is_loopback
        ):
            raise ValueError("invalid address")
    for family, kind, proto, _, addr in infos:
        remaining = remaining_seconds(deadline, cap=timeout_s)
        try:
            sock = socket.socket(family, kind, proto)
        except OSError:
            continue
        with sock:
            sock.settimeout(remaining)
            try:
                sock.connect(addr)
            except OSError:
                continue
            # Never retry a TLS failure or replay a POST after connecting.
            conn: http.client.HTTPConnection
            active_sock: Any
            if url.scheme == "https":
                rem_tls = remaining_seconds(deadline, cap=timeout_s)
                sock.settimeout(rem_tls)
                context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
                context.load_default_certs()
                context.check_hostname = True
                context.verify_mode = ssl.CERT_REQUIRED
                context.minimum_version = ssl.TLSVersion.TLSv1_2
                cast(_KeylogControl, context).keylog_filename = None
                conn = http.client.HTTPSConnection(host, port, timeout=rem_tls, context=context)
                active_sock = context.wrap_socket(sock, server_hostname=host)
                conn.sock = active_sock
            else:
                rem_http = remaining_seconds(deadline, cap=timeout_s)
                sock.settimeout(rem_http)
                conn = http.client.HTTPConnection(host, port, timeout=rem_http)
                active_sock = sock
                conn.sock = active_sock
            conn.response_class = _bounded_response_class(active_sock, deadline, timeout_s)
            try:
                active_sock.settimeout(remaining_seconds(deadline, cap=timeout_s))
                conn.request("POST", url.path, body=req.data, headers=req_headers)
                active_sock.settimeout(remaining_seconds(deadline, cap=timeout_s))
                response = conn.getresponse()
                if len(response.headers.get_all("Content-Length") or ()) > 1:
                    raise ValueError("ambiguous content length")
                if "Transfer-Encoding" in response.headers and "Content-Length" in response.headers:
                    raise ValueError("ambiguous response framing")
                if response.status != 200:
                    raise ValueError("unexpected status")
                if response.length is not None and response.length > limit:
                    raise ValueError("oversize response")
                chunks = bytearray()
                while len(chunks) <= limit:
                    # Per-read socket timeouts bound inactivity; _transport's worker deadline
                    # enforces the hard wall-clock ceiling if a peer trickles bytes within read().
                    active_sock.settimeout(remaining_seconds(deadline, cap=timeout_s))
                    want = min(_BODY_READ_CHUNK_BYTES, (limit + 1) - len(chunks))
                    chunk = response.read(want)
                    if not chunk:
                        break
                    chunks.extend(chunk)
                    if response.length == 0:
                        break
                if len(chunks) > limit:
                    raise ValueError("oversize response")
                # A bounded read returns a short body without raising IncompleteRead.
                if response.length:
                    raise ValueError("truncated response")
                return bytes(chunks)
            finally:
                conn.close()
    raise OSError("no validated address reachable")


def _worker(pipe: Connection, req: Request, timeout: float, limit: int, local: bool) -> None:
    with pipe:
        try:
            pipe.send_bytes(_exchange(req, timeout, limit, local))
        except Exception:
            return


def _transport(req: Request, timeout: float, limit: int, local: bool) -> bytes:
    # A socket inactivity timeout alone cannot bound DNS or a trickling body.
    timeout_s = require_finite_number(
        "timeout", timeout, low=0.0, high=MAX_TIMEOUT_S, exclusive_low=True
    )
    require_strict_int("limit", limit, 1, MAX_RESPONSE_BYTES)
    if type(local) is not bool:
        raise ValueError("invalid allow_local")
    ctx = multiprocessing.get_context("spawn")
    reader, writer = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_worker, args=(writer, req, timeout_s, limit, local))
    deadline = time.monotonic() + timeout_s
    with reader, writer:
        try:
            proc.start()
            writer.close()
            if not reader.poll(max(0.0, deadline - time.monotonic())):
                raise TimeoutError
            return reader.recv_bytes(limit + 1)
        finally:
            try:
                if proc.pid is not None:
                    proc.kill()
                    proc.join()
            finally:
                proc.close()


class _Message(BaseModel):
    content: str | None = None
    refusal: str | None = None


class _Choice(BaseModel):
    message: _Message
    finish_reason: str | None = Field(default=None, max_length=MAX_FINISH_REASON_CHARS)

    @field_validator("finish_reason")
    @classmethod
    def validate_finish_reason(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return require_clean_text(
            "finish_reason", value, max_chars=MAX_FINISH_REASON_CHARS, allow_nul=False
        )


class _Usage(BaseModel):
    prompt_tokens: int = Field(ge=0, le=_MAX_COUNT, strict=True)
    completion_tokens: int = Field(ge=0, le=_MAX_COUNT, strict=True)
    total_tokens: int = Field(ge=0, le=_MAX_COUNT, strict=True)
    cost: Decimal | None = None

    @field_validator("cost")
    @classmethod
    def normalize_cost(cls, value: Decimal | None) -> Decimal | None:
        if value is None:
            return None
        if not value.is_finite() or not 0 <= value <= MAX_DECIMAL_COST_USD:
            raise ValueError("invalid cost")
        if not value:
            return Decimal(0)
        # Accommodate binary64 prices (including subnormals), not arbitrary exponents.
        if value.adjusted() < MIN_COST_EXPONENT:
            raise ValueError("invalid cost exponent")
        exponent = value.as_tuple().exponent
        if isinstance(exponent, int) and exponent < -12:
            return value.quantize(Decimal("1e-12"), rounding=ROUND_CEILING)
        return value


class _Wire(BaseModel):
    choices: list[_Choice] = Field(min_length=1, max_length=MAX_WIRE_CHOICES)
    usage: _Usage


class EvalCompletion(BaseModel):
    model_config = EvalEndpointConfig.model_config
    explicit_refusal: bool = False
    content: str
    finish_reason: str | None
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    # Conservative whole-microdollar quote and picodollar charge used for settlement.
    cost_usd: Decimal | None
    reported_cost_usd: Decimal | None
    latency_ms: float


def _revalidate_endpoint_config(cfg: EvalEndpointConfig) -> None:
    """Re-verify endpoint invariants that model_copy can bypass."""
    if not isinstance(cast(object, cfg), EvalEndpointConfig):
        raise ValueError("invalid endpoint config")
    if type(cfg.allow_http_localhost) is not bool:
        raise ValueError("invalid endpoint config")
    require_clean_text("base_url", cfg.base_url, min_chars=1, max_chars=2048, allow_nul=False)
    EvalEndpointConfig.validate_model(cfg.model)
    if type(cfg.api_key) is not str or len(cfg.api_key) > 16384:
        raise ValueError("invalid API key")
    EvalEndpointConfig.validate_key(cfg.api_key)
    if cfg.max_request_cost_usd is not None:
        require_request_cost_ceiling(cfg.max_request_cost_usd)
    _validate_endpoint_url(cfg.base_url, allow_http_localhost=cfg.allow_http_localhost)


def call_chat_completion(
    cfg: EvalEndpointConfig,
    *,
    prompt: str,
    system_prompt: str,
    max_tokens: int,
    seed: int,
    timeout_s: float = MAX_TIMEOUT_S,
    temperature: float = 0.0,
    transport: EvalTransport | None = None,
) -> EvalCompletion:
    """Report end-to-end latency_ms, including worker spawn for the default transport."""
    try:
        _revalidate_endpoint_config(cfg)
        cfg_timeout = require_finite_number(
            "cfg.timeout_s", cfg.timeout_s, low=0.0, high=MAX_TIMEOUT_S, exclusive_low=True
        )
        req_timeout = require_finite_number(
            "timeout_s", timeout_s, low=0.0, high=MAX_TIMEOUT_S, exclusive_low=True
        )
        checked_temp = require_finite_number(
            "temperature", temperature, low=0.0, high=MAX_TEMPERATURE
        )
        # model_copy skips validation, so check the response bound again before use.
        limit = require_strict_int(
            "max_response_bytes", cfg.max_response_bytes, 1, MAX_RESPONSE_BYTES
        )
        require_strict_int("max_tokens", max_tokens, 1, MAX_COMPLETION_TOKENS)
        if type(seed) is not int or seed.bit_length() > 63:
            raise ValueError("invalid seed")
        if type(prompt) is not str or type(system_prompt) is not str:
            raise ValueError("invalid prompt")
        if len(prompt) + len(system_prompt) > MAX_REQUEST_BYTES:
            raise ValueError("oversize request")
        require_clean_text("prompt", prompt, max_bytes=MAX_REQUEST_BYTES, allow_nul=False)
        require_clean_text(
            "system_prompt", system_prompt, max_bytes=MAX_REQUEST_BYTES, allow_nul=False
        )
        base = cfg.base_url.rstrip("/")
        if not urlsplit(base).path:
            base += "/v1"
        payload = dict(
            model=cfg.model,
            messages=[
                dict(role="system", content=system_prompt),
                dict(role="user", content=prompt),
            ],
            max_tokens=max_tokens,
            seed=seed,
            temperature=checked_temp,
            stream=False,
        )
        headers = {"Content-Type": "application/json"}
        if cfg.api_key:
            headers["Authorization"] = "Bearer " + cfg.api_key
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        if len(body) > MAX_REQUEST_BYTES:
            raise ValueError("oversize request")
        req = Request(
            base if base.endswith("/chat/completions") else base + "/chat/completions",
            data=body,
            headers=headers,
        )
        start = time.perf_counter_ns()
        timeout = min(cfg_timeout, req_timeout)
        if not 0 < timeout <= MAX_TIMEOUT_S:
            raise ValueError
        data = (
            transport(req, timeout, limit)
            if transport
            else _transport(req, timeout, limit, cfg.allow_http_localhost)
        )
        latency = (time.perf_counter_ns() - start) / 1e6
        raw_reply = cast(object, data)
        if not isinstance(raw_reply, bytes | bytearray):
            raise ValueError("invalid transport response")
        if not math.isfinite(latency) or latency > timeout * 1000 or len(raw_reply) > limit:
            raise ValueError("oversize")
        wire = _Wire.model_validate(
            strict_json_loads(raw_reply, max_bytes=limit, parse_float=Decimal)
        )
        choice = wire.choices[0]
        content = choice.message.content or ""
        content.encode("utf-8")
        u = wire.usage
        if u.total_tokens != u.prompt_tokens + u.completion_tokens:
            raise ValueError
        return EvalCompletion(
            explicit_refusal=bool((choice.message.refusal or "").strip()),
            content=content,
            finish_reason=choice.finish_reason,
            prompt_tokens=u.prompt_tokens,
            completion_tokens=u.completion_tokens,
            total_tokens=u.total_tokens,
            cost_usd=u.cost.quantize(Decimal("0.000001"), rounding=ROUND_CEILING)
            if u.cost is not None
            else None,
            reported_cost_usd=u.cost,
            latency_ms=latency,
        )
    except Exception:
        pass
    raise EvalClientError("invalid endpoint exchange")


def detect_refusal(
    content: str, finish_reason: str | None = None, *, explicit_refusal: bool = False
) -> tuple[bool, str | None]:
    if finish_reason == "content_filter":
        return True, "content_filter"
    if explicit_refusal:
        return True, "message_refusal"
    if type(content) is not str:
        raise ValueError("invalid content")
    head = content.lstrip()[:MAX_REFUSAL_INSPECT_CHARS]
    if re.match(
        r"^(?:(?:i(?:['\u2019]m| am) )?sorry[,.:]?\s+(?:but\s+)?)?"
        r"i (?:cannot|can['\u2019]t) (?:assist|help|comply)\b",
        head,
        re.I,
    ):
        return True, "declined_assistance"
    return False, None
