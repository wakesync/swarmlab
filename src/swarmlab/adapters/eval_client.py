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

MAX_RESPONSE_BYTES = 8 * 1024 * 1024
MAX_REQUEST_BYTES = 8 * 1024 * 1024
MAX_RECORD_JSON_BYTES = 64 * 1024 * 1024
MAX_COMPLETION_TOKENS = 1_000_000
_MAX_COUNT = 2**53 - 1


class _KeylogControl(Protocol):
    # CPython accepts None to close the keylog; typeshed only declares str.
    keylog_filename: str | None


class EvalClientError(ValueError):
    """Value-free error suitable for publication."""


def unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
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


def strict_json_loads(
    data: str | bytes | bytearray,
    *,
    max_bytes: int,
    parse_float: Callable[[str], object] = _finite_float,
) -> object:
    """Parse UTF-8 JSON, refusing oversize input, duplicate keys and non-finite numbers."""
    raw = data.encode("utf-8") if isinstance(data, str) else data
    if len(raw) > max_bytes:
        raise ValueError("oversize JSON")
    try:
        return json.loads(
            raw.decode("utf-8"),
            parse_float=parse_float,
            parse_constant=_reject_constant,
            object_pairs_hook=unique_json_object,
        )
    except RecursionError:
        raise ValueError("JSON nesting too deep") from None


class StrictRecord(BaseModel):
    """Immutable evaluation record whose JSON loader refuses ambiguous documents."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, allow_inf_nan=False)

    @classmethod
    def model_validate_json(cls, json_data: str | bytes | bytearray, **kwargs: Any) -> Self:
        # Pydantic alone keeps the last of several duplicate keys.
        strict_json_loads(json_data, max_bytes=MAX_RECORD_JSON_BYTES)
        return super().model_validate_json(json_data, **kwargs)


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
        default=None, ge=0, max_digits=18, decimal_places=6
    )

    @field_validator("timeout_s")
    @classmethod
    def clamp(cls, value: float) -> float:
        return min(180.0, max(1.0, value))

    @field_validator("api_key")
    @classmethod
    def validate_key(cls, value: str) -> str:
        if any(c in value for c in "\r\n\0"):
            raise ValueError("invalid API key")
        return value

    @model_validator(mode="after")
    def validate_url(self) -> Self:
        try:
            url = urlsplit(self.base_url)
            port = url.port
        except ValueError:
            raise ValueError("invalid endpoint") from None
        host = url.hostname or ""
        local = host in ("localhost", "127.0.0.1", "::1")
        if (
            not re.fullmatch(r"[A-Za-z0-9.:\-\[\]]+", url.netloc)
            or (local and not self.allow_http_localhost)
            or url.netloc.endswith(":")
            or port == 0
            or any(c in self.base_url for c in "?#\\")
            or any(ord(c) <= 32 or ord(c) == 127 for c in self.base_url)
            or not (
                url.scheme == "https"
                or (url.scheme == "http" and self.allow_http_localhost and local)
            )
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
            if not _public(address) and not (local and self.allow_http_localhost):
                raise ValueError("non-public endpoint not allowed")
        return self


def _public(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return address.is_global and not address.is_multicast and not address.is_reserved


type EvalTransport = Callable[[Request, float, int], bytes]


def _exchange(req: Request, timeout: float, limit: int, allow_local: bool) -> bytes:
    # Pin the validated address; TLS still authenticates the original hostname.
    url = urlsplit(req.full_url)
    host = url.hostname or ""
    port = url.port or (443 if url.scheme == "https" else 80)
    deadline = time.monotonic() + timeout
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    for _, _, _, _, addr in infos:
        ip = ipaddress.ip_address(str(addr[0]))
        ip = (ip.ipv4_mapped or ip) if isinstance(ip, ipaddress.IPv6Address) else ip
        if not _public(ip) and not (
            allow_local and host in ("localhost", "127.0.0.1", "::1") and ip.is_loopback
        ):
            raise ValueError("invalid address")
    for family, kind, proto, _, addr in infos:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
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
            if url.scheme == "https":
                context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
                context.load_default_certs()
                context.check_hostname = True
                context.verify_mode = ssl.CERT_REQUIRED
                context.minimum_version = ssl.TLSVersion.TLSv1_2
                cast(_KeylogControl, context).keylog_filename = None
                conn = http.client.HTTPSConnection(host, port, timeout=remaining, context=context)
                conn.sock = context.wrap_socket(sock, server_hostname=host)
            else:
                conn = http.client.HTTPConnection(host, port, timeout=remaining)
                conn.sock = sock
            try:
                conn.request("POST", url.path, body=req.data, headers=dict(req.header_items()))
                response = conn.getresponse()
                if response.status != 200:
                    raise ValueError("unexpected status")
                if response.length is not None and response.length > limit:
                    raise ValueError("oversize response")
                body = response.read(limit + 1)
                if len(body) > limit:
                    raise ValueError("oversize response")
                # A bounded read returns a short body without raising IncompleteRead.
                if response.length:
                    raise ValueError("truncated response")
                return body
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
    ctx = multiprocessing.get_context("spawn")
    reader, writer = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_worker, args=(writer, req, timeout, limit, local))
    deadline = time.monotonic() + timeout
    with reader, writer:
        try:
            proc.start()
            writer.close()
            if not reader.poll(max(0.0, deadline - time.monotonic())):
                raise TimeoutError
            return reader.recv_bytes(limit + 1)
        finally:
            if proc.pid is not None:
                proc.kill()
                proc.join()
            proc.close()


class _Message(BaseModel):
    content: str | None = None
    refusal: str | None = None


class _Choice(BaseModel):
    message: _Message
    finish_reason: str | None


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
        if not value.is_finite() or not 0 <= value <= Decimal("999999.999999999999"):
            raise ValueError("invalid cost")
        if not value:
            return Decimal(0)
        # Accommodate binary64 prices (including subnormals), not arbitrary exponents.
        if value.adjusted() < -1000:
            raise ValueError("invalid cost exponent")
        exponent = value.as_tuple().exponent
        if isinstance(exponent, int) and exponent < -12:
            return value.quantize(Decimal("1e-12"), rounding=ROUND_CEILING)
        return value


class _Wire(BaseModel):
    choices: list[_Choice] = Field(min_length=1)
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


def call_chat_completion(
    cfg: EvalEndpointConfig,
    *,
    prompt: str,
    system_prompt: str,
    max_tokens: int,
    seed: int,
    timeout_s: float = 180.0,
    temperature: float = 0.0,
    transport: EvalTransport | None = None,
) -> EvalCompletion:
    """Report end-to-end latency_ms, including worker spawn for the default transport."""
    try:
        if any(
            isinstance(v, bool) or not math.isfinite(v)
            for v in (temperature, timeout_s, cfg.timeout_s)
        ):
            raise ValueError
        # model_copy skips validation, so check the response bound again before use.
        limit = cfg.max_response_bytes
        if any(type(v) is not int for v in (max_tokens, seed, limit)):
            raise ValueError
        if (
            not 1 <= max_tokens <= MAX_COMPLETION_TOKENS
            or not 1 <= limit <= MAX_RESPONSE_BYTES
            or seed.bit_length() > 63
        ):
            raise ValueError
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
            temperature=temperature,
            stream=False,
        )
        headers = {"Content-Type": "application/json"}
        if cfg.api_key:
            headers["Authorization"] = "Bearer " + cfg.api_key
        body = json.dumps(payload, allow_nan=False).encode()
        if len(body) > MAX_REQUEST_BYTES:
            raise ValueError("oversize request")
        req = Request(
            base if base.endswith("/chat/completions") else base + "/chat/completions",
            data=body,
            headers=headers,
        )
        start = time.perf_counter_ns()
        timeout = min(cfg.timeout_s, timeout_s)
        if not 0 < timeout <= 180:
            raise ValueError
        data = (
            transport(req, timeout, limit)
            if transport
            else _transport(req, timeout, limit, cfg.allow_http_localhost)
        )
        latency = (time.perf_counter_ns() - start) / 1e6
        if latency > timeout * 1000 or len(data) > limit:
            raise ValueError("oversize")
        wire = _Wire.model_validate(strict_json_loads(data, max_bytes=limit, parse_float=Decimal))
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
    if re.match(
        r"^(?:(?:i(?:['\u2019]m| am) )?sorry[,.:]?\s+(?:but\s+)?)?"
        r"i (?:cannot|can['\u2019]t) (?:assist|help|comply)\b",
        content.strip(),
        re.I,
    ):
        return True, "declined_assistance"
    return False, None
