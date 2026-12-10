"""Bounded, non-streaming chat completions for operator-configured endpoints."""

from __future__ import annotations

import http.client
import ipaddress
import json
import multiprocessing
import re
import socket
import ssl
import time
from collections.abc import Callable
from decimal import ROUND_CEILING, Decimal
from multiprocessing.connection import Connection
from typing import Self
from urllib.parse import urlsplit
from urllib.request import Request

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class EvalClientError(ValueError):
    """Value-free error suitable for publication."""


class EvalEndpointConfig(BaseModel):
    model_config = ConfigDict(
        strict=True, frozen=True, extra="forbid", allow_inf_nan=False, hide_input_in_errors=True
    )
    base_url: str = Field(repr=False)
    model: str = Field(min_length=1)
    api_key: str = Field(default="", exclude=True, repr=False)
    allow_http_localhost: bool = False
    timeout_s: float = 60
    max_response_bytes: int = Field(default=2097152, ge=1, le=8388608)
    # Operator-guaranteed upper bound including all provider fees; required for capped runs.
    max_request_cost_usd: Decimal | None = Field(
        default=None, ge=0, max_digits=18, decimal_places=6
    )

    @field_validator("timeout_s")
    @classmethod
    def clamp(cls, value: float) -> float:
        return min(180.0, max(1.0, value))

    @model_validator(mode="after")
    def validate_url(self) -> Self:
        url = urlsplit(self.base_url)
        host = url.hostname or ""
        local = host in ("localhost", "127.0.0.1", "::1")
        if (
            not re.fullmatch(r"[A-Za-z0-9.:\-\[\]]+", url.netloc)
            or (local and not self.allow_http_localhost)
            or url.port == 0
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
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    for _, _, _, _, addr in infos:
        ip = ipaddress.ip_address(str(addr[0]))
        ip = (ip.ipv4_mapped or ip) if isinstance(ip, ipaddress.IPv6Address) else ip
        if not _public(ip) and not (
            allow_local and host in ("localhost", "127.0.0.1", "::1") and ip.is_loopback
        ):
            raise ValueError("invalid address")
    family, kind, proto, _, addr = infos[0]
    with socket.socket(family, kind, proto) as sock:
        sock.settimeout(timeout)
        sock.connect(addr)
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
        try:
            conn.sock = (
                ssl.create_default_context().wrap_socket(sock, server_hostname=host)
                if url.scheme == "https"
                else sock
            )
            conn.request("POST", url.path, body=req.data, headers=dict(req.header_items()))
            response = conn.getresponse()
            if response.status != 200:
                raise ValueError("unexpected status")
            return response.read(limit + 1)
        finally:
            conn.close()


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
        proc.start()
        writer.close()
        try:
            if not reader.poll(max(0.0, deadline - time.monotonic())):
                raise TimeoutError
            return reader.recv_bytes(limit + 1)
        finally:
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
    prompt_tokens: int = Field(ge=0, strict=True)
    completion_tokens: int = Field(ge=0, strict=True)
    total_tokens: int = Field(ge=0, strict=True)
    cost: Decimal | None = Field(None, ge=0, max_digits=18, decimal_places=12)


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
    # Conservative whole-microdollar quote and exact charge used for budget settlement.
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
    try:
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
        req = Request(
            base if base.endswith("/chat/completions") else base + "/chat/completions",
            data=json.dumps(payload).encode(),
            headers=headers,
        )
        start = time.perf_counter_ns()
        timeout = min(cfg.timeout_s, timeout_s)
        if not 0 < timeout <= 180:
            raise ValueError
        data = (
            transport(req, timeout, cfg.max_response_bytes)
            if transport
            else _transport(req, timeout, cfg.max_response_bytes, cfg.allow_http_localhost)
        )
        latency = (time.perf_counter_ns() - start) / 1e6
        if latency > timeout * 1000 or len(data) > cfg.max_response_bytes:
            raise ValueError("oversize")
        wire = _Wire.model_validate(json.loads(data, parse_float=Decimal))
        choice = wire.choices[0]
        content = choice.message.content or ""
        content.encode("utf-8")
        u = wire.usage
        if u.total_tokens != u.prompt_tokens + u.completion_tokens:
            raise ValueError
        return EvalCompletion(
            explicit_refusal=bool(choice.message.refusal),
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
        r"^(?:i(?:'m| am) sorry[,.:]?\s+)?i (?:cannot|can't) (?:assist|help|comply)\b",
        content.strip(),
        re.I,
    ):
        return True, "declined_assistance"
    return False, None
