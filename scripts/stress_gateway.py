#!/usr/bin/env python3
"""Offline gateway stress ladder, token/dedupe oracle, knee detector, and live interlocks.

Exercises the real ``InferenceGatewayServer``, ``TurnRouter``, ``GatewaySlotPool``,
``GatewayRoute``, and ``X-SwarmLab-Turn-Key`` headers against a local loopback
mock upstream by default (zero external network calls, zero live spend).

Live mode is disabled by default and refused unless explicit ``--live`` is passed
alongside hard budget and quota interlocks (<= $5.00, <= 300 calls/provider,
<= 1024 input tokens, <= 128 output tokens, zero automatic live retries, atomic
worst-case reservation before dispatch, cooldown on first 429, halt on sustained
throttling or missing pricing/telemetry).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import http.client
import importlib.util
import ipaddress
import json
import math
import os
import platform
import re
import secrets
import socket
import stat
import sys
import threading
import time
import urllib.parse
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Literal, Protocol, cast

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from swarmlab.cluster.config import InferenceGatewayConfig  # noqa: E402
from swarmlab.cluster.gateway_lease import (  # noqa: E402
    ATTEMPT_ID_HEADER,
    TURN_KEY_HEADER,
    GatewayRoute,
    GatewaySlotLease,
    GatewaySlotPool,
    openai_gateway_client_factory,
)
from swarmlab.cluster.inference_gateway import InferenceGatewayServer  # noqa: E402

# ---------------------------------------------------------------------------
# Hard SPEC-1000 live-mode limits
# ---------------------------------------------------------------------------

MAX_LIVE_BUDGET_USD = Decimal("5.00")
MAX_LIVE_CALLS_PER_PROVIDER = 300
MAX_LIVE_INPUT_TOKENS = 1024
MAX_LIVE_OUTPUT_TOKENS = 128
LIVE_PROMPT_FRAMING_OVERHEAD_TOKENS = 4
MAX_LIVE_INFLIGHT_PER_SEAT = 1
MAX_LIVE_RETRIES = 0
MAX_LIVE_QUOTA_FRACTION = 0.10
DEFAULT_SUSTAINED_429_THRESHOLD = 3
DEFAULT_COOLDOWN_SECONDS = 30.0
RECEIPT_SCHEMA_VERSION = "swarmlab.stress_gateway.receipt.v1"
MAX_RECEIPT_BYTES = 2 * 1024 * 1024
_LOCAL_429_LABELS = frozenset({"token_budget_exceeded", "rate_limit_exceeded"})
_LOCAL_504_LABELS = frozenset({"attempt_deadline_exceeded"})

# Secret-detection patterns built by concatenation so public hygiene scanners
# do not flag regex definitions as literal credentials.
_SECRET_VALUE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "pem_private_key",
        re.compile(r"-----BEGIN " + r"[^\r\n]+?-----[\s\S]*?-----END " + r"[^\r\n]+?-----"),
    ),
    (
        "pem_private_key",
        re.compile(
            r"-----BEGIN "
            + r"[A-Z0-9 ]*(?:PRIVATE KEY|CERTIFICATE|RSA|EC|OPENSSH)-----"
            + r"(?:(?:\\r|\\n|[\r\n])+[A-Za-z0-9+/=\\rn\r\n]+)?"
            + r"|-----END "
            + r"[A-Z0-9 ]*PRIVATE KEY-----"
        ),
    ),
    (
        "bearer_token",
        re.compile(r"(?i)\bBearer\s+[^\s\"',;}{\\]{4,}"),
    ),
    (
        "api_key_token",
        re.compile(
            r"(?:sk"
            + r"-|gh[pousr]_|github"
            + r"_pat_)[A-Za-z0-9._~+/=-]+"
            + r"|xox"
            + r"[abprs]-[A-Za-z0-9-]{8,}"
            + r"|AI"
            + r"za[0-9A-Za-z_-]{16,}"
            + r"|AK"
            + r"IA[0-9A-Z]{16}"
        ),
    ),
    (
        "home_path",
        re.compile(r"(?<![\w.:/])/" + r"(?:home|Users)/[A-Za-z0-9._-]+/"),
    ),
    (
        "remote_url",
        re.compile(
            r"https?://(?!(?:127\.0\.0\.1|localhost|\[::1\])(?::\d+)?(?:/|$|\s|\"|'))"
            r"[^\s\"',;}{\\]+"
        ),
    ),
    (
        "robot_swarm_host",
        re.compile(
            r"(?i)(?<![A-Za-z0-9])robot-swarm-\d+(?:\.[A-Za-z0-9-]+)*(?::\d{1,5}(?![0-9]))?"
            r"(?![A-Za-z0-9])"
        ),
    ),
    (
        "bare_hostname",
        re.compile(
            r"(?i)(?<![A-Za-z0-9])"
            r"(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+"
            r"[a-z]{2,63}"
            r"(?::\d{1,5}(?![0-9]))?(?![A-Za-z0-9_]|\.[A-Za-z0-9_-])"
        ),
    ),
)

_IPV4_CANDIDATE_RE = re.compile(
    r"(?<![0-9])(?<![0-9]\.)(\d{1,3}(?:\.\d{1,3}){3})(?::\d{1,5}(?![0-9]))?(?![0-9]|\.[0-9])"
)
_IPV6_CANDIDATE_RE = re.compile(
    r"\[([A-Fa-f0-9:.]+(?:%[A-Za-z0-9._-]+)?)\](?::\d{1,5}(?![0-9]))?|"
    r"(?<![A-Fa-f0-9:])"
    r"([A-Fa-f0-9]{0,64}(?::[A-Fa-f0-9]{0,64}){2,10}(?:\.\d{1,3}){0,3})"
    r"(?![A-Fa-f0-9]|:[A-Fa-f0-9:]|\.[0-9])"
)

_SENSITIVE_FIELD_NAMES = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "x-api-key",
        "api-key",
        "api_key",
        "upstream_api_key",
        "upstream_key",
        "slot_token",
        "slot_tokens",
        "auth_token",
        "access_token",
        "refresh_token",
        "bearer_token",
        "secret",
        "secrets",
        "password",
        "cookie",
        "set-cookie",
        "x-auth-token",
        "hostname",
        "host",
        "fqdn",
        "node_host",
        "upstream_host",
        "upstream_url",
        "upstream_base_url",
    }
)

_SENSITIVE_KEY_WORDS = frozenset(
    {
        "secret",
        "secrets",
        "password",
        "passwd",
        "passphrase",
        "pwd",
        "credential",
        "credentials",
        "cookie",
        "cookies",
        "authorization",
        "auth",
        "bearer",
        "apikey",
        "jwt",
        "pem",
        "private",
        "hostname",
        "fqdn",
        "host",
        "ipv4",
        "ipv6",
        "ip",
        "ipaddr",
        "endpoint",
        "key",
        "keys",
        "url",
        "uri",
    }
)


# ---------------------------------------------------------------------------
# Protocol for optional upstream oracle verification (duck-typed for tests)
# ---------------------------------------------------------------------------


class UpstreamOracleHandle(Protocol):
    """Minimal read-only counter interface implemented by MockPoolUpstreamServer."""

    @property
    def url(self) -> str: ...

    @property
    def request_count(self) -> int: ...

    @property
    def billed_requests(self) -> int: ...

    @property
    def total_prompt_tokens(self) -> int: ...

    @property
    def total_completion_tokens(self) -> int: ...

    @property
    def total_tokens(self) -> int: ...

    def seat_stats(self) -> dict[str, dict[str, int]]: ...


class _MockUpstreamContext(UpstreamOracleHandle, Protocol):
    def __enter__(self) -> _MockUpstreamContext: ...

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None: ...


class _MockUpstreamModule(Protocol):
    MockPoolUpstreamConfig: Callable[..., object]
    MockPoolUpstreamServer: Callable[..., _MockUpstreamContext]


def _load_mock_upstream_module() -> _MockUpstreamModule:
    name = "swarmlab_stress_gateway_mock_upstream"
    existing = sys.modules.get(name)
    if existing is not None:
        return cast(_MockUpstreamModule, existing)
    path = ROOT / "tests" / "mock_pool_upstream.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load mock upstream module from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return cast(_MockUpstreamModule, mod)


# ---------------------------------------------------------------------------
# Redaction & receipt hashing
# ---------------------------------------------------------------------------


def _is_non_loopback_ipv4(candidate: str) -> bool:
    try:
        addr = ipaddress.IPv4Address(candidate)
    except ValueError:
        return False
    return not addr.is_loopback


def _is_non_loopback_ipv6(candidate: str) -> bool:
    bare = candidate.split("%", 1)[0]
    try:
        addr = ipaddress.IPv6Address(bare)
    except ValueError:
        return False
    return not addr.is_loopback


def _extract_non_loopback_ipv6(match: re.Match[str]) -> tuple[bool, str, str]:
    """Return ``(is_non_loopback_ipv6, preserved_leading, preserved_trailing)``."""
    bracketed = match.group(1)
    if bracketed is not None:
        return (_is_non_loopback_ipv6(bracketed), "", "")
    raw = match.group(2) or ""
    if not raw:
        return (False, "", "")

    def _check_candidate(candidate: str, leading: str) -> tuple[bool, str, str] | None:
        if _is_non_loopback_ipv6(candidate):
            return (True, leading, "")
        if (
            candidate.endswith(":")
            and (not candidate.endswith("::") or candidate.endswith(":::"))
            and _is_non_loopback_ipv6(candidate[:-1])
        ):
            return (True, leading, ":")
        return None

    direct = _check_candidate(raw, "")
    if direct is not None:
        return direct

    # If a label (including hex-ending labels like ``node:``, ``peer1:``, or
    # ``abc123:``) precedes an IPv6 address, retry after each colon boundary
    # while preserving the label text as ``preserved_leading``.
    pos = 0
    while True:
        colon_idx = raw.find(":", pos)
        if colon_idx < 0:
            break
        leading = raw[: colon_idx + 1]
        rest = raw[colon_idx + 1 :]
        if rest:
            found = _check_candidate(rest, leading)
            if found is not None:
                return found
        pos = colon_idx + 1
    return (False, "", "")


def _redact_ip_literals(text: str) -> str:
    def _sub_v6(match: re.Match[str]) -> str:
        matched, leading, trailing = _extract_non_loopback_ipv6(match)
        return f"{leading}[REDACTED:IP]{trailing}" if matched else match.group(0)

    def _sub_v4(match: re.Match[str]) -> str:
        return "[REDACTED:IP]" if _is_non_loopback_ipv4(match.group(1)) else match.group(0)

    out = _IPV6_CANDIDATE_RE.sub(_sub_v6, text)
    return _IPV4_CANDIDATE_RE.sub(_sub_v4, out)


def _has_non_loopback_ip(text: str) -> bool:
    for match in _IPV4_CANDIDATE_RE.finditer(text):
        if _is_non_loopback_ipv4(match.group(1)):
            return True
    for match in _IPV6_CANDIDATE_RE.finditer(text):
        matched, _, _ = _extract_non_loopback_ipv6(match)
        if matched:
            return True
    return False


def _is_sensitive_key(key: str, value: object = None) -> bool:
    lower = key.lower().strip()
    if lower in _SENSITIVE_FIELD_NAMES:
        return True
    words = set(re.findall(r"[a-z0-9]+", re.sub(r"([a-z])([A-Z])", r"\1_\2", key).lower()))
    if re.search(r"secret|password|credential|apikey|authorization", lower):
        return True
    if words & _SENSITIVE_KEY_WORDS:
        return True
    if "token" in words:
        return True
    return "tokens" in words and (isinstance(value, bool) or not isinstance(value, (int, float)))


def scan_for_secrets(text: str, extra_secrets: Sequence[str] = ()) -> list[str]:
    """Return labels of any detected secrets or forbidden credentials in ``text``."""
    findings: list[str] = []
    for label, pattern in _SECRET_VALUE_PATTERNS:
        if pattern.search(text) and label not in findings:
            findings.append(label)
    if _has_non_loopback_ip(text):
        findings.append("non_loopback_ip")
    for secret in extra_secrets:
        if secret and len(secret) >= 4 and secret in text:
            findings.append("explicit_secret")
            break
    return findings


def _local_hostnames() -> tuple[str, ...]:
    candidates: list[str] = []
    for raw in (socket.gethostname(), platform.node()):
        cleaned = raw.strip()
        if (
            cleaned
            and cleaned.lower() not in {"localhost", "127.0.0.1"}
            and cleaned not in candidates
        ):
            candidates.append(cleaned)
    return tuple(candidates)


def redact_string(
    text: str,
    *,
    extra_secrets: Sequence[str] = (),
    hostnames: Sequence[str] | None = None,
) -> str:
    """Scrub secrets, API keys, PEM blocks, home paths, hostnames, and non-loopback IPs."""
    out = text
    for secret in extra_secrets:
        if secret and len(secret) >= 4:
            out = out.replace(secret, "[REDACTED:SECRET]")
    active_hosts = _local_hostnames() if hostnames is None else tuple(hostnames)
    for host in active_hosts:
        if host and len(host) >= 3:
            out = out.replace(host, "[REDACTED:HOST]")
    for label, pattern in _SECRET_VALUE_PATTERNS:
        if label in ("remote_url", "bare_hostname", "robot_swarm_host"):
            tag = "[REDACTED:HOST]"
        else:
            tag = f"[REDACTED:{label.upper()}]"
        out = pattern.sub(tag, out)
    return _redact_ip_literals(out)


def redact_headers(
    headers: Mapping[str, str],
    *,
    extra_secrets: Sequence[str] = (),
) -> dict[str, str]:
    """Return a copy of HTTP headers with all auth/cookie/host headers scrubbed."""
    cleaned: dict[str, str] = {}
    for key, value in headers.items():
        raw_key = key
        key = redact_string(key, extra_secrets=extra_secrets)
        if key != raw_key or _is_sensitive_key(raw_key, value):
            cleaned[key] = "[REDACTED]"
        else:
            cleaned[key] = redact_string(value, extra_secrets=extra_secrets)
    return cleaned


def redact_value(
    value: object,
    *,
    extra_secrets: Sequence[str] = (),
    hostnames: Sequence[str] | None = None,
) -> object:
    """Recursively scrub sensitive keys and values from a JSON-compatible object."""
    active_hosts = _local_hostnames() if hostnames is None else tuple(hostnames)
    if isinstance(value, str):
        return redact_string(value, extra_secrets=extra_secrets, hostnames=active_hosts)
    if isinstance(value, Mapping):
        result: dict[str, object] = {}
        for raw_k, raw_v in cast(Mapping[object, object], value).items():
            raw_key = str(raw_k)
            clean_key = redact_string(raw_key, extra_secrets=extra_secrets, hostnames=active_hosts)
            if clean_key != raw_key or _is_sensitive_key(raw_key, raw_v):
                result[clean_key] = "[REDACTED]"
            else:
                result[clean_key] = redact_value(
                    raw_v, extra_secrets=extra_secrets, hostnames=active_hosts
                )
        return result
    if isinstance(value, (list, tuple)):
        return [
            redact_value(item, extra_secrets=extra_secrets, hostnames=active_hosts)
            for item in cast(Sequence[object], value)
        ]
    return value


def _canonical_json_bytes(payload: Mapping[str, object]) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def assert_receipt_clean(
    serialized_json: str,
    *,
    extra_secrets: Sequence[str] = (),
    hostnames: Sequence[str] | None = None,
) -> None:
    """Fail closed if any secret, API key, PEM block, hostname, or IP survives in a receipt."""
    findings = scan_for_secrets(serialized_json, extra_secrets=extra_secrets)
    active_hosts = _local_hostnames() if hostnames is None else tuple(hostnames)
    for host in active_hosts:
        if host and len(host) >= 3 and host in serialized_json:
            findings.append("local_hostname")
            break
    if findings:
        raise ValueError(f"receipt redaction check failed: {','.join(sorted(set(findings)))}")


def build_receipt(
    payload: Mapping[str, object],
    *,
    extra_secrets: Sequence[str] = (),
    hostnames: Sequence[str] | None = None,
) -> dict[str, object]:
    """Redact a receipt dictionary, verify cleanliness, and attach its SHA-256 digest."""
    base = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    redacted_obj = redact_value(base, extra_secrets=extra_secrets, hostnames=hostnames)
    assert isinstance(redacted_obj, dict)
    redacted = cast(dict[str, object], redacted_obj)
    redacted["schema_version"] = RECEIPT_SCHEMA_VERSION
    canonical = _canonical_json_bytes(redacted)
    assert_receipt_clean(
        canonical.decode("utf-8"), extra_secrets=extra_secrets, hostnames=hostnames
    )
    digest = hashlib.sha256(canonical).hexdigest()
    redacted["receipt_sha256"] = digest
    return redacted


def verify_receipt_digest(receipt: Mapping[str, object]) -> bool:
    """Recompute and verify ``receipt_sha256`` over the redacted receipt body."""
    claimed = receipt.get("receipt_sha256")
    if not isinstance(claimed, str) or not re.fullmatch(r"[0-9a-f]{64}", claimed):
        return False
    body = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    try:
        expected = hashlib.sha256(_canonical_json_bytes(body)).hexdigest()
    except (TypeError, ValueError):
        return False
    return claimed == expected


def write_receipt(
    output_path: Path,
    payload: Mapping[str, object],
    *,
    extra_secrets: Sequence[str] = (),
    max_bytes: int = MAX_RECEIPT_BYTES,
) -> dict[str, object]:
    """Build, validate, and safely atomically write a bounded redacted JSON receipt."""
    if not 1 <= max_bytes <= MAX_RECEIPT_BYTES:
        raise ValueError("invalid receipt byte limit")
    target_name = output_path.name
    if not target_name or target_name in (".", ".."):
        raise ValueError(f"invalid receipt output path: {output_path}")

    receipt = build_receipt(payload, extra_secrets=extra_secrets)
    encoded = (json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(
        "utf-8"
    )
    if len(encoded) > max_bytes:
        raise ValueError(f"receipt size {len(encoded)} bytes exceeds cap {max_bytes} bytes")

    parent = output_path.parent
    if parent.is_symlink() or any(part.is_symlink() for part in parent.parents):
        raise OSError(f"refusing symlink receipt parent directory: {parent}")
    parent.mkdir(parents=True, exist_ok=True)

    nofollow = os.O_NOFOLLOW
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | nofollow
    dir_fd = os.open(str(parent), dir_flags)
    tmp_name: str | None = None
    try:
        try:
            st = os.lstat(target_name, dir_fd=dir_fd)
        except FileNotFoundError:
            st = None
        if st is not None:
            if stat.S_ISLNK(st.st_mode):
                raise OSError(f"refusing symlink receipt target: {output_path}")
            if not stat.S_ISREG(st.st_mode):
                raise OSError(f"refusing non-regular receipt target: {output_path}")

        fd: int | None = None
        for _ in range(16):
            candidate = f".{target_name}.{secrets.token_hex(12)}.tmp"
            try:
                fd = os.open(
                    candidate,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | nofollow,
                    0o600,
                    dir_fd=dir_fd,
                )
                tmp_name = candidate
                break
            except FileExistsError:
                continue
        if fd is None or tmp_name is None:
            raise OSError("failed to allocate unique temporary receipt file")

        try:
            view = memoryview(encoded)
            written = 0
            while written < len(view):
                written += os.write(fd, view[written:])
            os.fsync(fd)
        finally:
            os.close(fd)

        try:
            st_after = os.lstat(target_name, dir_fd=dir_fd)
        except FileNotFoundError:
            st_after = None
        if st_after is not None and (
            stat.S_ISLNK(st_after.st_mode) or not stat.S_ISREG(st_after.st_mode)
        ):
            raise OSError(f"refusing symlink or non-regular receipt target: {output_path}")

        os.replace(tmp_name, target_name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        tmp_name = None
        with contextlib.suppress(OSError):
            os.fsync(dir_fd)
    except BaseException:
        if tmp_name is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name, dir_fd=dir_fd)
        raise
    finally:
        os.close(dir_fd)
    return receipt


# ---------------------------------------------------------------------------
# Live-mode safety interlocks (SPEC-1000 §3)
# ---------------------------------------------------------------------------


class LiveInterlockError(RuntimeError):
    """Raised whenever a live-mode precondition, budget, quota, or safety gate fails."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ModelPrice:
    """Per-million-token pricing for live worst-case cost reservation."""

    input_usd_per_1m: Decimal
    output_usd_per_1m: Decimal

    def __post_init__(self) -> None:
        if not self.input_usd_per_1m.is_finite() or self.input_usd_per_1m < 0:
            raise LiveInterlockError("invalid_pricing", "input_usd_per_1m must be finite and >= 0")
        if not self.output_usd_per_1m.is_finite() or self.output_usd_per_1m < 0:
            raise LiveInterlockError("invalid_pricing", "output_usd_per_1m must be finite and >= 0")

    def cost_usd(self, input_tokens: int, output_tokens: int) -> Decimal:
        million = Decimal("1000000")
        return (
            Decimal(input_tokens) * self.input_usd_per_1m
            + Decimal(output_tokens) * self.output_usd_per_1m
        ) / million


@dataclass(frozen=True)
class ProviderQuota:
    """Approved and documented remaining provider quotas for live-mode capping."""

    approved_rpm: int
    approved_tpm: int
    documented_remaining_rpm: int
    documented_remaining_tpm: int
    documented_remaining_daily_calls: int
    seat_count: int = 1

    def __post_init__(self) -> None:
        if isinstance(self.seat_count, bool) or self.seat_count < 1:
            raise LiveInterlockError("invalid_quota", "seat_count must be >= 1")

    def effective_rpm_cap(self) -> int:
        ten_pct = math.floor(self.documented_remaining_rpm * MAX_LIVE_QUOTA_FRACTION)
        return min(self.approved_rpm, ten_pct)

    def effective_tpm_cap(self) -> int:
        ten_pct = math.floor(self.documented_remaining_tpm * MAX_LIVE_QUOTA_FRACTION)
        return min(self.approved_tpm, ten_pct)

    def effective_daily_calls_cap(self) -> int:
        ten_pct = math.floor(self.documented_remaining_daily_calls * MAX_LIVE_QUOTA_FRACTION)
        return min(MAX_LIVE_CALLS_PER_PROVIDER, ten_pct)


@dataclass(frozen=True)
class LiveInterlockPolicy:
    """Strict SPEC-1000 §3 live-mode authorization and hard cap configuration."""

    live_enabled: bool = False
    authorization_ref: str | None = None
    budget_cap_usd: Decimal | None = None
    subscription_only: bool = False
    max_calls_per_provider: int = 0
    max_input_tokens: int = MAX_LIVE_INPUT_TOKENS
    max_output_tokens: int = MAX_LIVE_OUTPUT_TOKENS
    max_inflight_per_seat: int = MAX_LIVE_INFLIGHT_PER_SEAT
    retries: int = MAX_LIVE_RETRIES
    cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS
    sustained_429_threshold: int = DEFAULT_SUSTAINED_429_THRESHOLD
    pricing: Mapping[tuple[str, str], ModelPrice] = field(
        default_factory=dict[tuple[str, str], ModelPrice]
    )
    quotas: Mapping[str, ProviderQuota] = field(default_factory=dict[str, ProviderQuota])
    target_models: tuple[tuple[str, str], ...] = ()


def validate_live_policy(policy: LiveInterlockPolicy) -> dict[str, dict[str, int]]:
    """Fail-closed validation of all SPEC-1000 live interlocks before any live dispatch."""
    if not policy.live_enabled:
        raise LiveInterlockError("live_disabled", "live mode requires explicit --live opt-in")
    if not policy.authorization_ref or not policy.authorization_ref.strip():
        raise LiveInterlockError(
            "missing_authorization",
            "live mode requires an explicit written authorization reference",
        )
    if policy.budget_cap_usd is None:
        raise LiveInterlockError(
            "missing_budget_cap",
            "live mode requires an explicit hard budget cap <= $5.00",
        )
    if not policy.budget_cap_usd.is_finite():
        raise LiveInterlockError("invalid_budget_cap", "budget cap must be finite")
    if policy.subscription_only:
        if policy.budget_cap_usd != Decimal("0"):
            raise LiveInterlockError(
                "budget_cap_exceeded",
                "subscription_only live mode requires budget_cap_usd == 0.00",
            )
    else:
        if policy.budget_cap_usd <= Decimal("0"):
            raise LiveInterlockError(
                "missing_budget_cap",
                "live budget_cap_usd must be positive and <= $5.00",
            )
        if policy.budget_cap_usd > MAX_LIVE_BUDGET_USD:
            raise LiveInterlockError(
                "budget_cap_exceeded",
                f"live budget cap ${policy.budget_cap_usd} exceeds hard limit ${MAX_LIVE_BUDGET_USD}",
            )
    if (
        policy.max_calls_per_provider < 1
        or policy.max_calls_per_provider > MAX_LIVE_CALLS_PER_PROVIDER
    ):
        raise LiveInterlockError(
            "calls_cap_exceeded",
            f"max_calls_per_provider must be in [1, {MAX_LIVE_CALLS_PER_PROVIDER}]",
        )
    if policy.max_input_tokens < 1 or policy.max_input_tokens > MAX_LIVE_INPUT_TOKENS:
        raise LiveInterlockError(
            "input_tokens_exceeded",
            f"max_input_tokens must be in [1, {MAX_LIVE_INPUT_TOKENS}]",
        )
    if policy.max_output_tokens < 1 or policy.max_output_tokens > MAX_LIVE_OUTPUT_TOKENS:
        raise LiveInterlockError(
            "output_tokens_exceeded",
            f"max_output_tokens must be in [1, {MAX_LIVE_OUTPUT_TOKENS}]",
        )
    if policy.retries != MAX_LIVE_RETRIES:
        raise LiveInterlockError(
            "retries_forbidden_in_live_mode",
            "automatic retries are forbidden in live mode (retries must be 0)",
        )
    if policy.max_inflight_per_seat != MAX_LIVE_INFLIGHT_PER_SEAT:
        raise LiveInterlockError(
            "inflight_per_seat_exceeded",
            "live mode permits at most 1 in-flight request per seat",
        )
    if not math.isfinite(policy.cooldown_seconds) or policy.cooldown_seconds <= 0.0:
        raise LiveInterlockError("invalid_cooldown", "cooldown_seconds must be finite and > 0")
    if policy.sustained_429_threshold < 1:
        raise LiveInterlockError("invalid_threshold", "sustained_429_threshold must be >= 1")
    if not policy.target_models:
        raise LiveInterlockError("missing_targets", "live mode requires explicit target_models")

    effective_caps: dict[str, dict[str, int]] = {}
    for provider, model in policy.target_models:
        if (provider, model) not in policy.pricing:
            raise LiveInterlockError(
                "missing_pricing",
                f"missing pricing entry for ({provider}, {model})",
            )
        quota = policy.quotas.get(provider)
        if quota is None:
            raise LiveInterlockError(
                "missing_quota",
                f"missing documented remaining quota for provider {provider}",
            )
        eff_rpm = quota.effective_rpm_cap()
        eff_tpm = quota.effective_tpm_cap()
        eff_daily = quota.effective_daily_calls_cap()
        if eff_rpm < 1 or eff_tpm < 1 or eff_daily < 1:
            raise LiveInterlockError(
                "quota_insufficient",
                f"10% of documented remaining quota for {provider} yields < 1 allowed unit",
            )
        effective_caps[provider] = {
            "effective_rpm_cap": eff_rpm,
            "effective_tpm_cap": eff_tpm,
            "effective_calls_cap": min(policy.max_calls_per_provider, eff_daily),
        }
    return effective_caps


@dataclass(frozen=True)
class LiveReservation:
    """Atomic pre-dispatch budget and token reservation handle bound to its guard."""

    reservation_id: int
    provider: str
    model: str
    seat_id: str
    reserved_usd: Decimal
    reserved_input_tokens: int
    reserved_output_tokens: int
    guard_id: str = ""


@dataclass
class _RollingWindowEntry:
    timestamp: float
    reservation_id: int
    tokens: int


@dataclass(frozen=True)
class _StoredReservation:
    reservation: LiveReservation
    price: ModelPrice
    window_entry: _RollingWindowEntry


class LiveBudgetGuard:
    """Thread-safe atomic reservation, quota/seat enforcement, and fail-closed halt controller."""

    def __init__(
        self,
        policy: LiveInterlockPolicy,
        *,
        clock: Callable[[], float] = time.monotonic,
        extra_secrets: Sequence[str] = (),
    ) -> None:
        self._effective_caps = validate_live_policy(policy)
        self.policy = policy
        self._guard_id = secrets.token_hex(16)
        self._allowed_targets = frozenset(policy.target_models)
        self._clock = clock
        self._extra_secrets = tuple(extra_secrets)
        self._lock = threading.Lock()
        self._next_id = 1
        self._active: dict[int, _StoredReservation] = {}
        self._settled: dict[int, LiveReservation] = {}
        self._inflight_seats: set[tuple[str, str]] = set()
        self._known_seats: dict[str, set[str]] = {}
        self._cooldown_until: dict[tuple[str, str], float] = {}
        self._provider_calls: dict[str, int] = {}
        self._provider_429s: dict[str, int] = {}
        self._provider_window: dict[str, deque[_RollingWindowEntry]] = {}
        self._spent_usd = Decimal("0")
        self._reserved_usd = Decimal("0")
        self._spent_tokens = 0
        self._reserved_tokens = 0
        self._halted = False
        self._halt_reason: str | None = None

    @property
    def guard_id(self) -> str:
        return self._guard_id

    @property
    def halted(self) -> bool:
        with self._lock:
            return self._halted

    @property
    def halt_reason(self) -> str | None:
        with self._lock:
            return self._halt_reason

    def effective_caps(self) -> dict[str, dict[str, int]]:
        return {k: dict(v) for k, v in self._effective_caps.items()}

    def _prune_window_locked(self, provider: str, now: float) -> deque[_RollingWindowEntry]:
        window = self._provider_window.setdefault(provider, deque())
        cutoff = now - 60.0
        while window and window[0].timestamp <= cutoff:
            window.popleft()
        return window

    def reserve_call(
        self,
        *,
        provider: str,
        model: str,
        seat_id: str,
        prompt_text: str,
        input_tokens: int,
        max_output_tokens: int,
    ) -> LiveReservation:
        """Atomically reserve worst-case charge and tokens before dispatching a live call."""
        findings = scan_for_secrets(prompt_text, extra_secrets=self._extra_secrets)
        if findings:
            raise LiveInterlockError(
                "secret_leak_detected",
                f"refusing outbound live payload containing secret pattern: {','.join(findings)}",
            )

        clean_seat = seat_id.strip()
        if not clean_seat:
            raise LiveInterlockError("invalid_seat", "seat_id must be a non-empty string")

        if type(input_tokens) is not int or not 1 <= input_tokens <= self.policy.max_input_tokens:
            raise LiveInterlockError(
                "input_tokens_exceeded",
                f"input_tokens={input_tokens} exceeds cap {self.policy.max_input_tokens}",
            )
        prompt_bytes = len(prompt_text.encode("utf-8"))
        conservative_input_tokens = prompt_bytes + LIVE_PROMPT_FRAMING_OVERHEAD_TOKENS
        if conservative_input_tokens > self.policy.max_input_tokens:
            raise LiveInterlockError(
                "input_tokens_exceeded",
                f"conservative prompt upper bound {conservative_input_tokens} exceeds cap "
                f"{self.policy.max_input_tokens}",
            )
        if input_tokens < conservative_input_tokens:
            raise LiveInterlockError(
                "input_tokens_understated",
                f"declared input_tokens={input_tokens} is below conservative prompt upper bound "
                f"{conservative_input_tokens}",
            )
        reserved_input_tokens = max(input_tokens, conservative_input_tokens)
        if (
            type(max_output_tokens) is not int
            or max_output_tokens < 1
            or max_output_tokens > self.policy.max_output_tokens
        ):
            raise LiveInterlockError(
                "output_tokens_exceeded",
                f"max_output_tokens={max_output_tokens} exceeds cap {self.policy.max_output_tokens}",
            )

        scope = (provider, clean_seat)
        with self._lock:
            now = self._clock()
            if self._halted:
                raise LiveInterlockError("halted", f"live guard halted: {self._halt_reason}")

            price = self.policy.pricing.get((provider, model))
            if price is None:
                self._halted = True
                self._halt_reason = f"missing_pricing:{provider}:{model}"
                raise LiveInterlockError(
                    "missing_pricing", f"no pricing registered for ({provider}, {model})"
                )
            caps = self._effective_caps.get(provider)
            quota = self.policy.quotas.get(provider)
            if caps is None or quota is None:
                self._halted = True
                self._halt_reason = f"missing_quota:{provider}"
                raise LiveInterlockError("missing_quota", f"no quota registered for {provider}")
            if (provider, model) not in self._allowed_targets:
                self._halted = True
                self._halt_reason = f"unapproved_target:{provider}:{model}"
                raise LiveInterlockError(
                    "unapproved_target",
                    f"target ({provider}, {model}) is not in approved target_models",
                )

            known_seats = self._known_seats.setdefault(provider, set())
            if clean_seat not in known_seats and len(known_seats) >= quota.seat_count:
                raise LiveInterlockError(
                    "seat_count_exceeded",
                    f"provider {provider} already registered {len(known_seats)} seats "
                    f"(limit {quota.seat_count})",
                )

            cooldown_end = self._cooldown_until.get(scope, 0.0)
            if now < cooldown_end:
                raise LiveInterlockError(
                    "cooldown_active",
                    f"scope {provider}/{clean_seat} in cooldown for {cooldown_end - now:.2f}s",
                )
            if scope in self._inflight_seats:
                raise LiveInterlockError(
                    "seat_inflight_limit",
                    f"seat {provider}/{clean_seat} already has an in-flight live request",
                )

            worst_case_usd = price.cost_usd(reserved_input_tokens, max_output_tokens)
            worst_case_tokens = reserved_input_tokens + max_output_tokens

            window = self._prune_window_locked(provider, now)
            if len(window) + 1 > caps["effective_rpm_cap"]:
                raise LiveInterlockError(
                    "rpm_cap_exceeded",
                    f"provider {provider} rolling 60s RPM cap {caps['effective_rpm_cap']} reached",
                )
            rolling_tpm = sum(entry.tokens for entry in window)
            if rolling_tpm + worst_case_tokens > caps["effective_tpm_cap"]:
                raise LiveInterlockError(
                    "tpm_cap_exceeded",
                    f"provider {provider} rolling 60s TPM cap {caps['effective_tpm_cap']} exceeded",
                )

            used_calls = self._provider_calls.get(provider, 0)
            if used_calls + 1 > caps["effective_calls_cap"]:
                self._halted = True
                self._halt_reason = f"calls_cap_exhausted:{provider}"
                raise LiveInterlockError(
                    "calls_cap_exhausted",
                    f"provider {provider} reached call cap {caps['effective_calls_cap']}",
                )
            budget_cap = self.policy.budget_cap_usd
            assert budget_cap is not None
            if self._spent_usd + self._reserved_usd + worst_case_usd > budget_cap:
                self._halted = True
                self._halt_reason = "budget_exhausted"
                raise LiveInterlockError(
                    "budget_exhausted",
                    f"worst-case charge ${worst_case_usd} exceeds remaining budget cap ${budget_cap}",
                )

            res_id = self._next_id
            self._next_id += 1
            reservation = LiveReservation(
                reservation_id=res_id,
                provider=provider,
                model=model,
                seat_id=clean_seat,
                reserved_usd=worst_case_usd,
                reserved_input_tokens=reserved_input_tokens,
                reserved_output_tokens=max_output_tokens,
                guard_id=self._guard_id,
            )
            entry = _RollingWindowEntry(
                timestamp=now,
                reservation_id=res_id,
                tokens=worst_case_tokens,
            )
            window.append(entry)
            known_seats.add(clean_seat)
            self._active[res_id] = _StoredReservation(
                reservation=replace(reservation),
                price=price,
                window_entry=entry,
            )
            self._inflight_seats.add(scope)
            self._provider_calls[provider] = used_calls + 1
            self._reserved_usd += worst_case_usd
            self._reserved_tokens += worst_case_tokens
            return reservation

    def settle_call(
        self,
        reservation: LiveReservation,
        *,
        status_code: int,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        retry_after_s: float | None = None,
        telemetry_present: bool = True,
    ) -> None:
        """Settle an active reservation strictly against stored guard-bound state."""
        with self._lock:
            now = self._clock()
            if type(reservation) is not LiveReservation:
                self._halted = True
                self._halt_reason = "invalid_reservation"
                raise LiveInterlockError(
                    "invalid_reservation", "reservation must be a LiveReservation instance"
                )
            if reservation.guard_id != self._guard_id:
                self._halted = True
                self._halt_reason = "foreign_reservation"
                raise LiveInterlockError(
                    "foreign_reservation",
                    "reservation does not belong to this LiveBudgetGuard instance",
                )
            if (
                type(reservation.reservation_id) is not int
                or type(reservation.reserved_input_tokens) is not int
                or type(reservation.reserved_output_tokens) is not int
                or type(reservation.reserved_usd) is not Decimal
            ):
                self._halted = True
                self._halt_reason = "reservation_mismatch"
                raise LiveInterlockError(
                    "reservation_mismatch",
                    "reservation field types do not match stored reservation",
                )
            stored = self._active.get(reservation.reservation_id)
            if stored is None:
                prev = self._settled.get(reservation.reservation_id)
                if prev is not None and prev == reservation:
                    return
                self._halted = True
                code = "reservation_mismatch" if prev is not None else "unknown_reservation"
                self._halt_reason = code
                raise LiveInterlockError(
                    code,
                    f"reservation_id={reservation.reservation_id} is not an active reservation",
                )
            active = stored.reservation
            if reservation != active:
                self._halted = True
                self._halt_reason = "reservation_mismatch"
                raise LiveInterlockError(
                    "reservation_mismatch",
                    "reservation fields do not match stored active reservation",
                )
            self._active.pop(reservation.reservation_id)
            self._settled[reservation.reservation_id] = active
            price = stored.price
            scope = (active.provider, active.seat_id)
            self._inflight_seats.discard(scope)
            self._reserved_usd = max(Decimal("0"), self._reserved_usd - active.reserved_usd)
            reserved_toks = active.reserved_input_tokens + active.reserved_output_tokens
            self._reserved_tokens = max(0, self._reserved_tokens - reserved_toks)

            if any(
                count is not None and (type(count) is not int or count < 0)
                for count in (prompt_tokens, completion_tokens)
            ):
                self._spent_usd += active.reserved_usd
                self._spent_tokens += reserved_toks
                self._halted = True
                self._halt_reason = "invalid_usage"
                raise LiveInterlockError("invalid_usage", "expected nonnegative integer counts")
            if (prompt_tokens or 0) > active.reserved_input_tokens or (
                completion_tokens or 0
            ) > active.reserved_output_tokens:
                actual_usd = price.cost_usd(prompt_tokens or 0, completion_tokens or 0)
                charged_tokens = max(reserved_toks, (prompt_tokens or 0) + (completion_tokens or 0))
                self._spent_usd += max(active.reserved_usd, actual_usd)
                self._spent_tokens += charged_tokens
                stored.window_entry.tokens = charged_tokens
                self._halted = True
                self._halt_reason = "usage_exceeded_reservation"
                raise LiveInterlockError(self._halt_reason, "actual usage exceeded reservation")

            if status_code in (401, 403):
                stored.window_entry.tokens = 0
                self._halted = True
                self._halt_reason = f"auth_error:{status_code}"
                return

            if status_code == 429:
                stored.window_entry.tokens = 0
                ra = (
                    retry_after_s
                    if retry_after_s is not None
                    and math.isfinite(retry_after_s)
                    and retry_after_s > 0.0
                    else 0.0
                )
                wait_s = max(self.policy.cooldown_seconds, ra)
                self._cooldown_until[scope] = max(
                    self._cooldown_until.get(scope, 0.0), now + wait_s
                )
                count_429 = self._provider_429s.get(active.provider, 0) + 1
                self._provider_429s[active.provider] = count_429
                if count_429 >= self.policy.sustained_429_threshold:
                    self._halted = True
                    self._halt_reason = f"sustained_throttling:{active.provider}:{count_429}"
                return

            if 200 <= status_code < 300:
                if not telemetry_present or prompt_tokens is None or completion_tokens is None:
                    # Missing telemetry on a successful live call charges worst-case and halts.
                    self._spent_usd += active.reserved_usd
                    self._spent_tokens += reserved_toks
                    self._halted = True
                    self._halt_reason = "missing_telemetry"
                    return
                actual_usd = price.cost_usd(prompt_tokens, completion_tokens)
                actual_tokens = prompt_tokens + completion_tokens
                self._spent_usd += actual_usd
                self._spent_tokens += actual_tokens
                stored.window_entry.tokens = actual_tokens
                self._provider_429s[active.provider] = 0
                return

            # Ambiguous 5xx/transport outcome: charge worst-case to never undercount spend.
            self._spent_usd += active.reserved_usd
            self._spent_tokens += reserved_toks

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            return {
                "live_enabled": self.policy.live_enabled,
                "budget_cap_usd": str(self.policy.budget_cap_usd),
                "spent_usd": str(self._spent_usd),
                "reserved_usd": str(self._reserved_usd),
                "spent_tokens": self._spent_tokens,
                "reserved_tokens": self._reserved_tokens,
                "provider_calls": dict(self._provider_calls),
                "provider_429s": dict(self._provider_429s),
                "seat_counts": {k: len(v) for k, v in self._known_seats.items()},
                "halted": self._halted,
                "halt_reason": self._halt_reason,
                "effective_caps": self.effective_caps(),
            }


# ---------------------------------------------------------------------------
# Knee detection & bracket reporting (SPEC-1000 §3)
# ---------------------------------------------------------------------------

KneeStatus = Literal["bracketed", "lower_bound", "inconclusive"]


@dataclass(frozen=True)
class KneePolicy:
    """SPEC-1000 §3 knee definition thresholds."""

    upstream_429_rate_threshold: float = 0.02
    max_error_rate: float = 0.02
    queue_p95_seconds_threshold: float = 5.0
    min_goodput_gain_ratio: float = 0.05
    min_load_increase_ratio: float = 0.10
    offered_rate_tolerance: float = 0.10
    required_windows: int = 2
    min_calls_per_window: int = 50
    min_window_duration_seconds: float = 300.0

    def __post_init__(self) -> None:
        for name, val in (
            ("upstream_429_rate_threshold", self.upstream_429_rate_threshold),
            ("max_error_rate", self.max_error_rate),
            ("queue_p95_seconds_threshold", self.queue_p95_seconds_threshold),
            ("min_goodput_gain_ratio", self.min_goodput_gain_ratio),
            ("min_load_increase_ratio", self.min_load_increase_ratio),
            ("offered_rate_tolerance", self.offered_rate_tolerance),
            ("min_window_duration_seconds", self.min_window_duration_seconds),
        ):
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.offered_rate_tolerance >= 1 or not 0 < self.max_error_rate <= 1:
            raise ValueError("invalid rate tolerance or error threshold")
        if self.required_windows < 1:
            raise ValueError("required_windows must be >= 1")
        if self.min_calls_per_window < 1:
            raise ValueError("min_calls_per_window must be >= 1")


@dataclass(frozen=True)
class WindowObservation:
    """Measured telemetry for one offered-RPM window."""

    offered_rpm: float
    window_index: int
    duration_seconds: float
    offered_calls: int
    completed_calls: int
    upstream_429_count: int
    local_429_count: int
    queue_p95_seconds: float
    achieved_goodput_rpm: float
    achieved_tpm: float
    active_seats: int
    gateway_overhead_p95_ms: float = 0.0
    client_e2e_p95_ms: float = 0.0
    local_504_count: int = 0
    error_5xx_count: int = 0
    timeout_count: int = 0
    other_error_count: int = 0
    retry_after_honored_count: int = 0
    configured_duration_seconds: float | None = None

    def __post_init__(self) -> None:
        for name, val in (
            ("offered_rpm", self.offered_rpm),
            ("duration_seconds", self.duration_seconds),
            ("queue_p95_seconds", self.queue_p95_seconds),
            ("achieved_goodput_rpm", self.achieved_goodput_rpm),
            ("achieved_tpm", self.achieved_tpm),
            ("gateway_overhead_p95_ms", self.gateway_overhead_p95_ms),
            ("client_e2e_p95_ms", self.client_e2e_p95_ms),
        ):
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.configured_duration_seconds is not None and (
            not math.isfinite(self.configured_duration_seconds)
            or self.configured_duration_seconds <= 0.0
        ):
            raise ValueError("configured_duration_seconds must be finite and positive")

    @property
    def elapsed_seconds(self) -> float:
        return self.duration_seconds

    @property
    def actual_offered_rpm(self) -> float:
        if self.duration_seconds <= 0.0 or self.offered_calls <= 0:
            return 0.0
        return (self.offered_calls / self.duration_seconds) * 60.0

    @property
    def upstream_429_rate(self) -> float:
        if self.offered_calls <= 0:
            return 0.0
        return self.upstream_429_count / float(self.offered_calls)

    def to_dict(self) -> dict[str, object]:
        return {
            "offered_rpm": round(self.offered_rpm, 3),
            "actual_offered_rpm": round(self.actual_offered_rpm, 3),
            "window_index": self.window_index,
            "duration_seconds": round(self.duration_seconds, 4),
            "elapsed_seconds": self.duration_seconds,
            "configured_duration_seconds": (
                round(self.configured_duration_seconds, 4)
                if self.configured_duration_seconds is not None
                else None
            ),
            "offered_calls": self.offered_calls,
            "completed_calls": self.completed_calls,
            "upstream_429_count": self.upstream_429_count,
            "local_429_count": self.local_429_count,
            "local_504_count": self.local_504_count,
            "upstream_429_rate": round(self.upstream_429_rate, 6),
            "queue_p95_seconds": round(self.queue_p95_seconds, 4),
            "achieved_goodput_rpm": round(self.achieved_goodput_rpm, 3),
            "achieved_tpm": round(self.achieved_tpm, 3),
            "active_seats": self.active_seats,
            "gateway_overhead_p95_ms": round(self.gateway_overhead_p95_ms, 3),
            "client_e2e_p95_ms": round(self.client_e2e_p95_ms, 3),
            "error_5xx_count": self.error_5xx_count,
            "timeout_count": self.timeout_count,
            "other_error_count": self.other_error_count,
            "retry_after_honored_count": self.retry_after_honored_count,
        }


@dataclass(frozen=True)
class LevelEvaluation:
    """Evaluated status of one offered-RPM level across its measured windows."""

    offered_rpm: float
    qualifying_windows: int
    passing_windows: int
    failing_windows: int
    verdict: Literal["pass", "fail", "inconclusive"]
    mean_goodput_rpm: float
    mean_tpm: float
    max_upstream_429_rate: float
    max_queue_p95_seconds: float
    active_seats: int
    triggers: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "offered_rpm": round(self.offered_rpm, 3),
            "qualifying_windows": self.qualifying_windows,
            "passing_windows": self.passing_windows,
            "failing_windows": self.failing_windows,
            "verdict": self.verdict,
            "mean_goodput_rpm": round(self.mean_goodput_rpm, 3),
            "mean_tpm": round(self.mean_tpm, 3),
            "max_upstream_429_rate": round(self.max_upstream_429_rate, 6),
            "max_queue_p95_seconds": round(self.max_queue_p95_seconds, 4),
            "active_seats": self.active_seats,
            "triggers": list(self.triggers),
        }


@dataclass(frozen=True)
class KneeReport:
    """Honest bracket, lower-bound, or inconclusive knee report (never invents an exact knee)."""

    status: KneeStatus
    reason: str
    last_passing_rpm: float | None
    first_failing_rpm: float | None
    last_passing_tpm: float | None
    first_failing_tpm: float | None
    lower_bound_rpm: float | None
    active_seats: int
    exact_knee_rpm: None
    spec_window_compliant: bool
    levels: tuple[LevelEvaluation, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "reason": self.reason,
            "last_passing_rpm": (
                round(self.last_passing_rpm, 3) if self.last_passing_rpm is not None else None
            ),
            "first_failing_rpm": (
                round(self.first_failing_rpm, 3) if self.first_failing_rpm is not None else None
            ),
            "last_passing_tpm": (
                round(self.last_passing_tpm, 3) if self.last_passing_tpm is not None else None
            ),
            "first_failing_tpm": (
                round(self.first_failing_tpm, 3) if self.first_failing_tpm is not None else None
            ),
            "lower_bound_rpm": (
                round(self.lower_bound_rpm, 3) if self.lower_bound_rpm is not None else None
            ),
            "active_seats": self.active_seats,
            "exact_knee_rpm": None,
            "spec_window_compliant": self.spec_window_compliant,
            "levels": [level.to_dict() for level in self.levels],
        }


def _offered_rate_matches(window: WindowObservation, tolerance: float) -> bool:
    if window.offered_rpm <= 0.0 or window.duration_seconds <= 0.0:
        return False
    return (
        abs(window.actual_offered_rpm - window.offered_rpm) <= window.offered_rpm * tolerance + 1e-9
    )


def _met_configured_duration(window: WindowObservation) -> bool:
    if window.configured_duration_seconds is None:
        return True
    return window.duration_seconds + 1e-9 >= window.configured_duration_seconds


def detect_knee(
    windows: Sequence[WindowObservation],
    policy: KneePolicy | None = None,
) -> KneeReport:
    """Evaluate offered-RPM windows using the SPEC-1000 §3 knee definition.

    A window fails when:
      - upstream 429 rate >= 2%, OR
      - queue p95 > 5s AND goodput gain < 5% over a preceding >= 10% load increase, OR
      - upstream timeout/5xx error rate >= max_error_rate or zero goodput.

    A window with local gateway errors (local 504 / local 429 / unexpected HTTP errors)
    cannot pass and marks the level inconclusive rather than passing.
    A level qualifies only with ``required_windows`` (2) distinct ``window_index``
    windows meeting duration, call-count, and offered-rate requirements.
    Never fabricates an exact knee point.
    """
    pol = policy or KneePolicy()
    grouped: dict[float, list[WindowObservation]] = {}
    for w in windows:
        grouped.setdefault(w.offered_rpm, []).append(w)

    sorted_rpms = sorted(grouped)
    evaluations: list[LevelEvaluation] = []
    passing_baselines: list[LevelEvaluation] = []
    first_failing: LevelEvaluation | None = None
    last_passing_before_fail: LevelEvaluation | None = None
    max_seats = max((w.active_seats for w in windows), default=0)

    spec_compliant = bool(windows)
    for rpm in sorted_rpms:
        level_windows = grouped[rpm]
        idx_counts: dict[int, int] = {}
        for w in level_windows:
            idx_counts[w.window_index] = idx_counts.get(w.window_index, 0) + 1
        has_duplicate_index = any(count > 1 or idx < 0 for idx, count in idx_counts.items())
        if (
            has_duplicate_index
            or len(level_windows) < max(2, pol.required_windows)
            or not all(
                w.duration_seconds >= max(300.0, pol.min_window_duration_seconds)
                and _met_configured_duration(w)
                and w.offered_calls >= max(50, pol.min_calls_per_window)
                and _offered_rate_matches(w, pol.offered_rate_tolerance)
                for w in level_windows
            )
        ):
            spec_compliant = False

        # Reject duplicate or negative window_index entries from qualifying counts.
        unique_windows = [
            w for w in level_windows if w.window_index >= 0 and idx_counts[w.window_index] == 1
        ]
        qualifying: list[WindowObservation] = []
        disqualify_triggers: list[str] = []
        if has_duplicate_index:
            disqualify_triggers.append("duplicate_window_index")
        for w in unique_windows:
            if w.offered_calls < max(50, pol.min_calls_per_window):
                if "insufficient_calls_per_window" not in disqualify_triggers:
                    disqualify_triggers.append("insufficient_calls_per_window")
                continue
            if (
                w.duration_seconds + 1e-9 < pol.min_window_duration_seconds
                or not _met_configured_duration(w)
            ):
                if "insufficient_window_duration" not in disqualify_triggers:
                    disqualify_triggers.append("insufficient_window_duration")
                continue
            if not _offered_rate_matches(w, pol.offered_rate_tolerance):
                if "offered_rate_mismatch" not in disqualify_triggers:
                    disqualify_triggers.append("offered_rate_mismatch")
                continue
            qualifying.append(w)

        seats = max((w.active_seats for w in level_windows), default=0)
        mean_goodput = (
            sum(w.achieved_goodput_rpm for w in qualifying) / len(qualifying) if qualifying else 0.0
        )
        mean_tpm = sum(w.achieved_tpm for w in qualifying) / len(qualifying) if qualifying else 0.0
        max_429 = max((w.upstream_429_rate for w in level_windows), default=0.0)
        max_qp95 = max((w.queue_p95_seconds for w in level_windows), default=0.0)

        if len(qualifying) < pol.required_windows:
            if "insufficient_qualifying_windows" not in disqualify_triggers:
                disqualify_triggers.append("insufficient_qualifying_windows")
            evaluations.append(
                LevelEvaluation(
                    offered_rpm=rpm,
                    qualifying_windows=len(qualifying),
                    passing_windows=0,
                    failing_windows=0,
                    verdict="inconclusive",
                    mean_goodput_rpm=mean_goodput,
                    mean_tpm=mean_tpm,
                    max_upstream_429_rate=max_429,
                    max_queue_p95_seconds=max_qp95,
                    active_seats=seats,
                    triggers=tuple(disqualify_triggers),
                )
            )
            continue

        # Find highest prior passing level at least min_load_increase_ratio below rpm.
        baseline: LevelEvaluation | None = None
        for candidate in reversed(passing_baselines):
            if candidate.offered_rpm > 0.0 and (
                (rpm - candidate.offered_rpm) / candidate.offered_rpm
                >= pol.min_load_increase_ratio - 1e-9
            ):
                baseline = candidate
                break

        fail_count = 0
        pass_count = 0
        inconclusive_count = 0
        trigger_set: list[str] = list(disqualify_triggers)
        for w in qualifying:
            hit_429 = w.upstream_429_rate >= pol.upstream_429_rate_threshold
            hit_queue_sat = False
            if baseline is not None and w.queue_p95_seconds > pol.queue_p95_seconds_threshold:
                if baseline.mean_goodput_rpm <= 0.0:
                    gain = 0.0
                else:
                    gain = (
                        w.achieved_goodput_rpm - baseline.mean_goodput_rpm
                    ) / baseline.mean_goodput_rpm
                if gain < pol.min_goodput_gain_ratio:
                    hit_queue_sat = True

            denom = float(max(1, w.offered_calls))
            upstream_err_rate = (w.error_5xx_count + w.timeout_count) / denom
            local_or_other_err_rate = (
                w.local_429_count + w.local_504_count + w.other_error_count
            ) / denom
            hit_timeout_5xx = upstream_err_rate >= pol.max_error_rate
            hit_zero_goodput = w.completed_calls <= 0 or w.achieved_goodput_rpm <= 0.0
            hit_local_err = w.local_504_count > 0 or local_or_other_err_rate > 0

            if hit_429 and "upstream_429" not in trigger_set:
                trigger_set.append("upstream_429")
            if hit_queue_sat and "queue_p95_and_goodput_saturation" not in trigger_set:
                trigger_set.append("queue_p95_and_goodput_saturation")
            if hit_timeout_5xx and "timeout_or_5xx_error_rate" not in trigger_set:
                trigger_set.append("timeout_or_5xx_error_rate")
            if hit_zero_goodput and "zero_goodput" not in trigger_set:
                trigger_set.append("zero_goodput")
            if hit_local_err and "local_gateway_or_http_error" not in trigger_set:
                trigger_set.append("local_gateway_or_http_error")

            if hit_local_err and not (hit_429 or hit_queue_sat or hit_timeout_5xx):
                inconclusive_count += 1
            elif hit_429 or hit_queue_sat or hit_timeout_5xx or hit_zero_goodput:
                fail_count += 1
            else:
                pass_count += 1

        if fail_count >= pol.required_windows:
            verdict: Literal["pass", "fail", "inconclusive"] = "fail"
        elif (
            pass_count >= pol.required_windows
            and fail_count == 0
            and inconclusive_count == 0
            and not has_duplicate_index
        ):
            verdict = "pass"
        else:
            verdict = "inconclusive"
            if (
                "unrepeated_window_failure" not in trigger_set
                and "local_gateway_or_http_error" not in trigger_set
            ):
                trigger_set.append("unrepeated_window_failure")

        ev = LevelEvaluation(
            offered_rpm=rpm,
            qualifying_windows=len(qualifying),
            passing_windows=pass_count,
            failing_windows=fail_count,
            verdict=verdict,
            mean_goodput_rpm=mean_goodput,
            mean_tpm=mean_tpm,
            max_upstream_429_rate=max_429,
            max_queue_p95_seconds=max_qp95,
            active_seats=seats,
            triggers=tuple(trigger_set),
        )
        evaluations.append(ev)

        if verdict == "pass" and first_failing is None:
            passing_baselines.append(ev)
        elif verdict == "fail" and first_failing is None:
            first_failing = ev
            last_passing_before_fail = passing_baselines[-1] if passing_baselines else None

    if first_failing is not None and last_passing_before_fail is not None:
        return KneeReport(
            status="bracketed",
            reason="bracketed_between_last_passing_and_first_failing_rpm",
            last_passing_rpm=last_passing_before_fail.offered_rpm,
            first_failing_rpm=first_failing.offered_rpm,
            last_passing_tpm=last_passing_before_fail.mean_tpm,
            first_failing_tpm=first_failing.mean_tpm,
            lower_bound_rpm=last_passing_before_fail.offered_rpm,
            active_seats=max(last_passing_before_fail.active_seats, first_failing.active_seats),
            exact_knee_rpm=None,
            spec_window_compliant=spec_compliant,
            levels=tuple(evaluations),
        )

    if first_failing is not None and last_passing_before_fail is None:
        return KneeReport(
            status="inconclusive",
            reason="first_tested_rpm_failed_without_passing_baseline",
            last_passing_rpm=None,
            first_failing_rpm=first_failing.offered_rpm,
            last_passing_tpm=None,
            first_failing_tpm=first_failing.mean_tpm,
            lower_bound_rpm=None,
            active_seats=first_failing.active_seats,
            exact_knee_rpm=None,
            spec_window_compliant=spec_compliant,
            levels=tuple(evaluations),
        )

    if passing_baselines:
        highest = passing_baselines[-1]
        return KneeReport(
            status="lower_bound",
            reason="no_failing_level_reached_within_cap_or_ladder",
            last_passing_rpm=highest.offered_rpm,
            first_failing_rpm=None,
            last_passing_tpm=highest.mean_tpm,
            first_failing_tpm=None,
            lower_bound_rpm=highest.offered_rpm,
            active_seats=highest.active_seats,
            exact_knee_rpm=None,
            spec_window_compliant=spec_compliant,
            levels=tuple(evaluations),
        )

    return KneeReport(
        status="inconclusive",
        reason="insufficient_qualifying_windows_or_calls",
        last_passing_rpm=None,
        first_failing_rpm=None,
        last_passing_tpm=None,
        first_failing_tpm=None,
        lower_bound_rpm=None,
        active_seats=max_seats,
        exact_knee_rpm=None,
        spec_window_compliant=spec_compliant,
        levels=tuple(evaluations),
    )


def next_bisection_rpm(report: KneeReport, *, min_step_rpm: float = 1.0) -> float | None:
    """Return midpoint RPM strictly inside (last_passing_rpm, first_failing_rpm), or None."""
    if not math.isfinite(min_step_rpm) or min_step_rpm <= 0.0:
        raise ValueError("min_step_rpm must be finite and positive")
    if (
        report.status != "bracketed"
        or report.last_passing_rpm is None
        or report.first_failing_rpm is None
    ):
        return None
    low = report.last_passing_rpm
    high = report.first_failing_rpm
    gap = high - low
    if gap <= min_step_rpm:
        return None
    raw_mid = (low + high) / 2.0
    floored = float(math.floor(raw_mid))
    if low < floored < high:
        return floored
    if low < raw_mid < high:
        return raw_mid
    return None


# ---------------------------------------------------------------------------
# HTTP client helpers against real InferenceGatewayServer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GatewayHTTPResult:
    status_code: int
    headers: dict[str, str]
    body: bytes
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    retry_after_s: float | None
    error_label: str | None
    upstream_latency_ms: float | None = None

    @property
    def gateway_overhead_ms(self) -> float:
        if self.upstream_latency_ms is not None:
            return max(0.0, self.latency_ms - self.upstream_latency_ms)
        return max(0.0, self.latency_ms)


def _parse_usage_fields(body: bytes) -> tuple[int, int, int]:
    if not body:
        return 0, 0, 0
    try:
        parsed: object = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return 0, 0, 0
    if not isinstance(parsed, dict):
        return 0, 0, 0
    usage_obj = cast(dict[str, object], parsed).get("usage")
    if not isinstance(usage_obj, dict):
        return 0, 0, 0
    usage = cast(dict[str, object], usage_obj)
    p = usage.get("prompt_tokens", usage.get("input_tokens", 0))
    c = usage.get("completion_tokens", usage.get("output_tokens", 0))
    t = usage.get("total_tokens", 0)
    prompt = p if isinstance(p, int) and not isinstance(p, bool) else 0
    completion = c if isinstance(c, int) and not isinstance(c, bool) else 0
    total = t if isinstance(t, int) and not isinstance(t, bool) and t > 0 else prompt + completion
    return prompt, completion, total


def _parse_retry_after(headers: Mapping[str, str]) -> float | None:
    for k, v in headers.items():
        if k.lower() == "retry-after":
            try:
                parsed = float(v.strip())
                return parsed if math.isfinite(parsed) and parsed >= 0.0 else None
            except ValueError:
                return None
    return None


def _parse_upstream_latency_ms(headers: Mapping[str, str]) -> float | None:
    for k, v in headers.items():
        if k.lower() == "x-mock-upstream-latency-ms":
            try:
                parsed = float(v.strip())
                return parsed if math.isfinite(parsed) and parsed >= 0.0 else None
            except ValueError:
                return None
    return None


def _parse_error_label(body: bytes) -> str | None:
    if not body:
        return None
    try:
        parsed: object = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return None
    if not isinstance(parsed, dict):
        return None
    err = cast(dict[str, object], parsed).get("error")
    if isinstance(err, str):
        return err
    if isinstance(err, dict):
        err_dict = cast(dict[str, object], err)
        code = err_dict.get("code") or err_dict.get("type")
        if isinstance(code, str):
            return code
    return None


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


def _validate_loopback_gateway_url(gateway_url: str) -> tuple[str, int]:
    """Enforce strictly loopback HTTP endpoints for the offline gateway helper."""
    parsed = urllib.parse.urlsplit(gateway_url)
    if parsed.scheme.lower() != "http":
        raise ValueError("offline gateway helper requires an http:// loopback URL")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("offline gateway URL must not embed credentials")
    raw_host = parsed.hostname
    if raw_host is None or raw_host.lower() not in _LOOPBACK_HOSTS:
        raise ValueError(
            "refusing non-loopback gateway host; only 127.0.0.1, ::1, or localhost allowed"
        )
    try:
        port = parsed.port if parsed.port is not None else 80
    except ValueError as exc:
        raise ValueError("invalid gateway port") from exc
    if not 1 <= port <= 65535:
        raise ValueError("gateway port must be in 1..65535")
    return ("127.0.0.1" if raw_host == "localhost" else raw_host), port


def send_gateway_turn(
    gateway_url: str,
    *,
    slot_token: str,
    headers: Mapping[str, str],
    payload: Mapping[str, object],
    path: str = "/v1/chat/completions",
    timeout_s: float = 15.0,
) -> GatewayHTTPResult:
    """Send one non-streaming JSON inference turn to a loopback InferenceGatewayServer."""
    host, port = _validate_loopback_gateway_url(gateway_url)
    if not math.isfinite(timeout_s) or timeout_s <= 0.0:
        raise ValueError("timeout_s must be finite and positive")
    body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
    req_headers: dict[str, str] = {
        "Authorization": f"Bearer {slot_token}",
        "Content-Type": "application/json",
    }
    req_headers.update(headers)
    started = time.monotonic()
    conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
    try:
        conn.request("POST", path, body=body, headers=req_headers)
        resp = conn.getresponse()
        raw = resp.read()
        resp_headers = {k: v for k, v in resp.getheaders()}
        latency_ms = (time.monotonic() - started) * 1000.0
        prompt, completion, total = _parse_usage_fields(raw)
        return GatewayHTTPResult(
            status_code=int(resp.status),
            headers=resp_headers,
            body=raw,
            latency_ms=latency_ms,
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=total,
            retry_after_s=_parse_retry_after(resp_headers),
            error_label=_parse_error_label(raw) if resp.status >= 400 else None,
            upstream_latency_ms=_parse_upstream_latency_ms(resp_headers),
        )
    except (TimeoutError, OSError, http.client.HTTPException) as exc:
        latency_ms = (time.monotonic() - started) * 1000.0
        return GatewayHTTPResult(
            status_code=599,
            headers={},
            body=b"",
            latency_ms=latency_ms,
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            retry_after_s=None,
            error_label=type(exc).__name__,
            upstream_latency_ms=None,
        )
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Token accounting & X-SwarmLab-Turn-Key dedupe oracle
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DedupeOracleReport:
    """Verification receipt proving idempotent replay, 409 conflict, and exact token accounting."""

    passed: bool
    unique_turns_sent: int
    duplicate_replays_sent: int
    duplicate_replays_matched_bytes: int
    duplicate_upstream_calls: int
    double_charged_tokens: int
    conflict_status_code: int
    conflict_upstream_calls: int
    conflict_charged_tokens: int
    cross_slot_isolated: bool
    gateway_prompt_tokens: int
    gateway_completion_tokens: int
    gateway_total_tokens: int
    upstream_prompt_tokens: int
    upstream_completion_tokens: int
    upstream_total_tokens: int
    upstream_total_calls: int
    expected_upstream_calls: int
    failures: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "unique_turns_sent": self.unique_turns_sent,
            "duplicate_replays_sent": self.duplicate_replays_sent,
            "duplicate_replays_matched_bytes": self.duplicate_replays_matched_bytes,
            "duplicate_upstream_calls": self.duplicate_upstream_calls,
            "double_charged_tokens": self.double_charged_tokens,
            "conflict_status_code": self.conflict_status_code,
            "conflict_upstream_calls": self.conflict_upstream_calls,
            "conflict_charged_tokens": self.conflict_charged_tokens,
            "cross_slot_isolated": self.cross_slot_isolated,
            "gateway_prompt_tokens": self.gateway_prompt_tokens,
            "gateway_completion_tokens": self.gateway_completion_tokens,
            "gateway_total_tokens": self.gateway_total_tokens,
            "upstream_prompt_tokens": self.upstream_prompt_tokens,
            "upstream_completion_tokens": self.upstream_completion_tokens,
            "upstream_total_tokens": self.upstream_total_tokens,
            "upstream_total_calls": self.upstream_total_calls,
            "expected_upstream_calls": self.expected_upstream_calls,
            "failures": list(self.failures),
        }


def run_dedupe_and_accounting_oracle(
    gateway: InferenceGatewayServer,
    upstream: UpstreamOracleHandle,
    *,
    run_id: str = "stress-oracle-run",
    model: str = "mock-openai-model",
    unique_turns: int = 3,
    duplicate_replays: int = 3,
    stop_file: Path | None = None,
) -> DedupeOracleReport:
    """Exercise real InferenceGatewayServer + GatewaySlotPool dedupe and token accounting."""
    route = GatewayRoute(
        authority=gateway,
        client_factory=openai_gateway_client_factory(
            gateway.url, (model,), free_models=frozenset({model})
        ),
        slot_prefix="oracle-",
        deadline_s=30.0,
        token_budget=500_000,
    )
    pool = GatewaySlotPool.for_route(route, run_id=run_id)
    failures: list[str] = []

    base_gw_stats = gateway.stats()
    base_up_calls = upstream.request_count
    base_up_prompt = upstream.total_prompt_tokens
    base_up_completion = upstream.total_completion_tokens
    base_up_total = upstream.total_tokens

    lease_a: GatewaySlotLease | None = None
    lease_b: GatewaySlotLease | None = None
    first_reply_body = b""
    first_headers: dict[str, str] = {}
    first_payload: dict[str, object] = {}

    duplicate_matched = 0
    dup_upstream_delta = 0
    dup_tokens_delta = 0
    conflict_status = 0
    conflict_upstream_delta = 0
    conflict_tokens_delta = 0
    cross_slot_ok = False

    def check_stop() -> None:
        if stop_file is not None and stop_file.exists():
            raise InterruptedError("oracle aborted by stop file")

    try:
        lease_a = pool.acquire("slot-a", "ep-oracle-a")
        lease_b = pool.acquire("slot-b", "ep-oracle-b")

        # 1. Issue distinct keyed turns on slot A.
        for turn_idx in range(unique_turns):
            check_stop()
            headers = lease_a.headers(turn_idx)
            payload: dict[str, object] = {
                "model": model,
                "messages": [{"role": "user", "content": f"oracle-turn-{turn_idx}"}],
                "max_tokens": 128,
            }
            res = send_gateway_turn(
                gateway.url,
                slot_token=lease_a.token,
                headers=headers,
                payload=payload,
            )
            if res.status_code != 200:
                failures.append(f"turn_{turn_idx}_status_{res.status_code}")
            if turn_idx == 0:
                first_reply_body = res.body
                first_headers = dict(headers)
                first_payload = payload

        # 2. Replay turn 0 with identical payload and identical turn key (and Idempotency-Key alias).
        before_dup_calls = upstream.request_count
        before_dup_gw = gateway.stats()
        before_dup_tokens = (
            before_dup_gw.total_prompt_tokens + before_dup_gw.total_completion_tokens
        )
        for rep_idx in range(duplicate_replays):
            check_stop()
            replay_headers = dict(first_headers)
            if rep_idx == duplicate_replays - 1:
                turn_key = replay_headers.pop(TURN_KEY_HEADER)
                replay_headers["Idempotency-Key"] = turn_key
            res = send_gateway_turn(
                gateway.url,
                slot_token=lease_a.token,
                headers=replay_headers,
                payload=first_payload,
            )
            if res.status_code == 200 and res.body == first_reply_body:
                duplicate_matched += 1
            else:
                failures.append(f"replay_{rep_idx}_mismatch_status_{res.status_code}")

        after_dup_calls = upstream.request_count
        after_dup_gw = gateway.stats()
        after_dup_tokens = after_dup_gw.total_prompt_tokens + after_dup_gw.total_completion_tokens
        dup_upstream_delta = after_dup_calls - before_dup_calls
        dup_tokens_delta = after_dup_tokens - before_dup_tokens
        if dup_upstream_delta != 0:
            failures.append(f"duplicate_upstream_calls={dup_upstream_delta}")
        if dup_tokens_delta != 0:
            failures.append(f"double_charged_tokens={dup_tokens_delta}")

        # 3. Conflicting payload fingerprint with the same turn key MUST fail closed (409).
        before_conflict_calls = upstream.request_count
        before_conflict_gw = gateway.stats()
        before_conflict_tokens = (
            before_conflict_gw.total_prompt_tokens + before_conflict_gw.total_completion_tokens
        )
        conflicting_payload: dict[str, object] = {
            "model": model,
            "messages": [{"role": "user", "content": "CONFLICTING-PAYLOAD-MUTATION"}],
            "max_tokens": 128,
        }
        check_stop()
        conflict_res = send_gateway_turn(
            gateway.url,
            slot_token=lease_a.token,
            headers=first_headers,
            payload=conflicting_payload,
        )
        conflict_status = conflict_res.status_code
        after_conflict_calls = upstream.request_count
        after_conflict_gw = gateway.stats()
        after_conflict_tokens = (
            after_conflict_gw.total_prompt_tokens + after_conflict_gw.total_completion_tokens
        )
        conflict_upstream_delta = after_conflict_calls - before_conflict_calls
        conflict_tokens_delta = after_conflict_tokens - before_conflict_tokens
        if conflict_status != 409:
            failures.append(f"expected_conflict_409_got_{conflict_status}")
        if conflict_upstream_delta != 0:
            failures.append(f"conflict_upstream_calls={conflict_upstream_delta}")
        if conflict_tokens_delta != 0:
            failures.append(f"conflict_charged_tokens={conflict_tokens_delta}")

        # 4. Cross-slot isolation: slot B reusing the exact same turn key must NOT get slot A's cached reply.
        before_cross_calls = upstream.request_count
        cross_headers = {
            TURN_KEY_HEADER: first_headers[TURN_KEY_HEADER],
            ATTEMPT_ID_HEADER: "ep-oracle-b",
        }
        check_stop()
        cross_res = send_gateway_turn(
            gateway.url,
            slot_token=lease_b.token,
            headers=cross_headers,
            payload=first_payload,
        )
        cross_calls_delta = upstream.request_count - before_cross_calls
        cross_slot_ok = (
            cross_res.status_code == 200
            and cross_calls_delta == 1
            and cross_res.body != first_reply_body
        )
        if not cross_slot_ok:
            failures.append("cross_slot_isolation_failed")
    finally:
        pool.release(lease_a)
        pool.release(lease_b)
        if pool.active_leases():
            failures.append("leaked_active_leases_after_oracle")

    end_gw = gateway.stats()
    gw_prompt = end_gw.total_prompt_tokens - base_gw_stats.total_prompt_tokens
    gw_completion = end_gw.total_completion_tokens - base_gw_stats.total_completion_tokens
    gw_total = gw_prompt + gw_completion
    up_calls = upstream.request_count - base_up_calls
    up_prompt = upstream.total_prompt_tokens - base_up_prompt
    up_completion = upstream.total_completion_tokens - base_up_completion
    up_total = upstream.total_tokens - base_up_total
    expected_calls = unique_turns + 1  # unique_turns on slot A + 1 isolated call on slot B

    if up_calls != expected_calls:
        failures.append(f"upstream_calls={up_calls}_expected_{expected_calls}")
    if gw_prompt != up_prompt or gw_completion != up_completion or gw_total != up_total:
        failures.append(
            f"token_mismatch_gw=({gw_prompt},{gw_completion},{gw_total})_"
            f"up=({up_prompt},{up_completion},{up_total})"
        )

    return DedupeOracleReport(
        passed=not failures,
        unique_turns_sent=unique_turns,
        duplicate_replays_sent=duplicate_replays,
        duplicate_replays_matched_bytes=duplicate_matched,
        duplicate_upstream_calls=dup_upstream_delta,
        double_charged_tokens=dup_tokens_delta,
        conflict_status_code=conflict_status,
        conflict_upstream_calls=conflict_upstream_delta,
        conflict_charged_tokens=conflict_tokens_delta,
        cross_slot_isolated=cross_slot_ok,
        gateway_prompt_tokens=gw_prompt,
        gateway_completion_tokens=gw_completion,
        gateway_total_tokens=gw_total,
        upstream_prompt_tokens=up_prompt,
        upstream_completion_tokens=up_completion,
        upstream_total_tokens=up_total,
        upstream_total_calls=up_calls,
        expected_upstream_calls=expected_calls,
        failures=tuple(failures),
    )


# ---------------------------------------------------------------------------
# Offline gateway load ladder
# ---------------------------------------------------------------------------


def offline_control(
    clients: int, seconds: float, observe: Callable[[float], None]
) -> dict[str, int | bool]:
    """Run the replay probes, then cycle logical clients with one outstanding call.

    The pending probe is deliberately blocked and excluded from overhead samples.
    Each measured cycle uses fresh keys. No external URL or account is accepted.
    """
    if (
        type(clients) is not int
        or clients < 1
        or type(seconds) not in (int, float)
        or seconds < 0
        or not math.isfinite(seconds)
    ):
        raise ValueError("invalid control limits")
    mock = _load_mock_upstream_module()
    started, release = threading.Event(), threading.Event()

    def on_start(_seq: int) -> None:
        started.set()

    with (
        mock.MockPoolUpstreamServer(
            mock.MockPoolUpstreamConfig(),
            max_request_records=1024,
            gate_event=release,
            on_request_started=on_start,
        ) as upstream,
        InferenceGatewayServer(
            InferenceGatewayConfig(
                bind_host="127.0.0.1",
                bind_port=0,
                upstream_base_url=upstream.url,
                max_tracked_slots=max(1024, clients + 32),
                default_token_budget=10_000_000,
            ),
            upstream_api_key="mock-offline-upstream-key-not-real",
        ) as gateway,
    ):
        pool = GatewaySlotPool(gateway, run_id="combined", slot_prefix="control-")
        payload: dict[str, object] = {
            "model": "mock-openai",
            "messages": [{"role": "user", "content": "control"}],
        }

        def send(lease: GatewaySlotLease, turn: int) -> GatewayHTTPResult:
            response = send_gateway_turn(
                gateway.url,
                slot_token=lease.token,
                headers=lease.headers(turn),
                payload=payload,
                timeout_s=5,
            )
            if response.status_code in (408, 504, 599):
                raise TimeoutError(int(response.latency_ms))
            return response

        probe = pool.acquire("probe", "probe")
        try:
            with ThreadPoolExecutor(max_workers=1) as worker:
                first = worker.submit(send, probe, 0)
                try:
                    if not started.wait(5):
                        raise TimeoutError
                    pending = send(probe, 0).status_code
                finally:
                    release.set()
                if first.result().status_code != 200:
                    raise RuntimeError("control failed")
            for turn in range(1, 17):
                if send(probe, turn).status_code != 200:
                    raise RuntimeError("control failed")
            evicted = send(probe, 0).status_code
            extra = abs(upstream.request_count - 17)
        finally:
            pool.release(probe)
        oracle = run_dedupe_and_accounting_oracle(gateway, upstream)
        before = upstream.request_count
        deadline = time.monotonic() + seconds

        def turn_for_client(index: int, cycle: int) -> float:
            lease = pool.acquire(f"client-{index}", f"episode-{cycle}-{index}")
            try:
                result = send(lease, 0)
                if result.status_code != 200:
                    raise RuntimeError("control failed")
                return result.gateway_overhead_ms
            finally:
                pool.release(lease)

        completed = 0
        cycle = 0
        # Bounded batches keep the generator queue short and drain on failure.
        with ThreadPoolExecutor(max_workers=4) as workers:
            while True:
                for start in range(0, clients, 4):
                    batch = [
                        workers.submit(turn_for_client, i, cycle)
                        for i in range(start, min(start + 4, clients))
                    ]
                    for future in batch:
                        observe(future.result())
                        completed += 1
                cycle += 1
                if time.monotonic() >= deadline:
                    break
        stats = gateway.stats()
        charge_delta = abs(stats.total_prompt_tokens - upstream.total_prompt_tokens) + abs(
            stats.total_completion_tokens - upstream.total_completion_tokens
        )
        return dict(
            oracle_passed=oracle.passed and upstream.billed_requests == upstream.request_count,
            pending_status=pending,
            evicted_status=evicted,
            conflict_status=oracle.conflict_status_code,
            extra_calls=extra
            + oracle.duplicate_upstream_calls
            + oracle.conflict_upstream_calls
            + abs(upstream.request_count - before - completed),
            double_charged=max(
                charge_delta, oracle.double_charged_tokens + oracle.conflict_charged_tokens
            ),
            leaked_permits=len(pool.active_leases()) + gateway.stats().active_requests,
            completed=completed,
        )


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return ordered[rank]


@dataclass(frozen=True)
class LadderConfig:
    """Parameters for an offline gateway load ladder."""

    rpm_levels: tuple[float, ...] = (60.0, 120.0)
    windows_per_level: int = 2
    calls_per_window: int = 50
    window_duration_seconds: float = 0.25
    logical_slots: int = 8
    max_workers: int = 16
    model: str = "mock-openai-model"
    run_id: str = "stress-ladder-run"
    seed: int = 2312
    pace_requests: bool = True
    honor_retry_after: bool = True
    max_retry_after_sleep_s: float | None = None
    lease_deadline_seconds: float | None = None
    request_timeout_seconds: float = 15.0
    stop_file: Path | None = None

    def __post_init__(self) -> None:
        if not self.rpm_levels or any(not math.isfinite(r) or r <= 0.0 for r in self.rpm_levels):
            raise ValueError("rpm_levels must contain finite positive values")
        if self.windows_per_level < 1:
            raise ValueError("windows_per_level must be >= 1")
        if self.calls_per_window < 1:
            raise ValueError("calls_per_window must be >= 1")
        if not math.isfinite(self.window_duration_seconds) or self.window_duration_seconds <= 0.0:
            raise ValueError("window_duration_seconds must be finite and positive")
        if self.logical_slots < 1 or self.max_workers < 1:
            raise ValueError("logical_slots and max_workers must be >= 1")
        if self.max_retry_after_sleep_s is not None and (
            not math.isfinite(self.max_retry_after_sleep_s) or self.max_retry_after_sleep_s < 0.0
        ):
            raise ValueError("max_retry_after_sleep_s must be finite and non-negative")
        if self.lease_deadline_seconds is not None and (
            not math.isfinite(self.lease_deadline_seconds) or self.lease_deadline_seconds <= 0.0
        ):
            raise ValueError("lease_deadline_seconds must be finite and positive")
        if not math.isfinite(self.request_timeout_seconds) or self.request_timeout_seconds <= 0.0:
            raise ValueError("request_timeout_seconds must be finite and positive")


@dataclass(frozen=True)
class LadderResult:
    """Aggregate result of running the gateway load ladder."""

    windows: tuple[WindowObservation, ...]
    knee: KneeReport
    aborted_by_stop_file: bool
    total_offered_calls: int
    total_completed_calls: int
    total_prompt_tokens: int
    total_completion_tokens: int
    total_tokens: int
    cross_slot_mismatches: int
    leaked_leases: int
    lease_renewals: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "windows": [w.to_dict() for w in self.windows],
            "knee": self.knee.to_dict(),
            "aborted_by_stop_file": self.aborted_by_stop_file,
            "total_offered_calls": self.total_offered_calls,
            "total_completed_calls": self.total_completed_calls,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_tokens,
            "cross_slot_mismatches": self.cross_slot_mismatches,
            "leaked_leases": self.leaked_leases,
            "lease_renewals": self.lease_renewals,
        }


class _SlotLeaseCell:
    """Per-slot renewable lease manager preventing spurious 504 deadline expiry."""

    def __init__(self, slot_name: str, pool: GatewaySlotPool, renew_after_s: float) -> None:
        self.slot_name = slot_name
        self.pool = pool
        self.renew_after_s = renew_after_s
        self.retry_lock = threading.Lock()
        self._cond = threading.Condition()
        self._lease: GatewaySlotLease | None = None
        self._lease_started_at: float = 0.0
        self._turn_counter: int = 0
        self._renewal_seq: int = 0
        self._inflight: int = 0
        self._renewing: bool = False
        self._renewals: int = 0

    @property
    def renewals(self) -> int:
        with self._cond:
            return self._renewals

    def checkout(self, episode_prefix: str) -> tuple[GatewaySlotLease, int]:
        with self._cond:
            while True:
                while self._renewing:
                    self._cond.wait()
                now = time.monotonic()
                needs_acquire = self._lease is None or (
                    now - self._lease_started_at >= self.renew_after_s
                )
                if not needs_acquire:
                    assert self._lease is not None
                    self._inflight += 1
                    turn = self._turn_counter
                    self._turn_counter += 1
                    return self._lease, turn

                self._renewing = True
                try:
                    while self._inflight > 0:
                        self._cond.wait()
                    was_existing = self._lease is not None
                    if self._lease is not None:
                        self.pool.release(self._lease)
                        self._lease = None
                    ep_id = f"{episode_prefix}-r{self._renewal_seq}"
                    self._renewal_seq += 1
                    self._lease = self.pool.acquire(self.slot_name, ep_id)
                    self._lease_started_at = time.monotonic()
                    self._turn_counter = 0
                    if was_existing:
                        self._renewals += 1
                    self._inflight += 1
                    turn = self._turn_counter
                    self._turn_counter += 1
                    return self._lease, turn
                finally:
                    self._renewing = False
                    self._cond.notify_all()

    def checkin(self) -> None:
        with self._cond:
            self._inflight = max(0, self._inflight - 1)
            if self._inflight == 0:
                self._cond.notify_all()

    def release(self) -> None:
        with self._cond:
            while self._renewing or self._inflight > 0:
                self._cond.wait()
            if self._lease is not None:
                self.pool.release(self._lease)
                self._lease = None


def _sleep_interruptible(duration_s: float, should_abort: Callable[[], bool]) -> bool:
    """Sleep up to ``duration_s`` in short slices; return True if full sleep completed."""
    if duration_s <= 0.0:
        return not should_abort()
    deadline = time.monotonic() + duration_s
    while True:
        if should_abort():
            return False
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            return True
        time.sleep(min(remaining, 0.05))


class _ProviderCooldown:
    """Seats are assigned upstream, so all slots share the provider's latest deadline."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._until = 0.0

    def extend(self, seconds: float) -> None:
        with self._lock:
            self._until = max(self._until, time.monotonic() + seconds)

    def remaining(self) -> float:
        with self._lock:
            return self._until - time.monotonic()


def _run_ladder_window(
    gateway: InferenceGatewayServer,
    *,
    pool: GatewaySlotPool,
    slot_cells: Sequence[_SlotLeaseCell],
    cooldown: _ProviderCooldown,
    abort_event: threading.Event,
    ladder_config: LadderConfig,
    level_idx: int,
    win_idx: int,
    offered_rpm: float,
    upstream: UpstreamOracleHandle | None,
) -> tuple[WindowObservation, int, int, int, bool]:
    """Execute one offered-RPM window across renewable leased slots and collect metrics."""
    calls_target = ladder_config.calls_per_window
    interval_s = 60.0 / offered_rpm if offered_rpm > 0.0 else 0.0
    before_seat_reqs: dict[str, int] = (
        {seat: int(stats.get("requests", 0)) for seat, stats in upstream.seat_stats().items()}
        if upstream is not None
        else {}
    )
    win_start = time.monotonic()

    queue_waits_s: list[float] = []
    client_e2e_ms: list[float] = []
    gw_overhead_ms: list[float] = []
    observed_seats: set[str] = set()
    completed_in_win = 0
    upstream_429 = 0
    local_429 = 0
    local_504 = 0
    errors_5xx = 0
    timeouts = 0
    other_errors = 0
    win_tokens = 0
    win_prompt_tokens = 0
    win_completion_tokens = 0
    retry_after_honored = 0
    cross_slot_mismatches = 0
    win_lock = threading.Lock()

    def _should_abort() -> bool:
        if abort_event.is_set():
            return True
        if ladder_config.stop_file is not None and ladder_config.stop_file.exists():
            abort_event.set()
            return True
        return False

    def _execute_one(call_idx: int, scheduled_at: float) -> None:
        cell = slot_cells[call_idx % len(slot_cells)]
        # Serialize a slot's cooldown check, dispatch and response update when enabled.
        with cell.retry_lock if ladder_config.honor_retry_after else contextlib.nullcontext():
            _dispatch(call_idx, scheduled_at)

    def _dispatch(call_idx: int, scheduled_at: float) -> None:
        nonlocal completed_in_win, upstream_429, local_429, local_504, errors_5xx
        nonlocal timeouts, other_errors, win_tokens, retry_after_honored
        nonlocal win_prompt_tokens, win_completion_tokens, cross_slot_mismatches
        if _should_abort():
            return

        slot_i = call_idx % len(slot_cells)
        cell = slot_cells[slot_i]

        honored_wait = False
        if ladder_config.honor_retry_after:
            while (wait_ra := cooldown.remaining()) > 0.0:
                cap = ladder_config.max_retry_after_sleep_s
                if cap is not None and wait_ra > cap:
                    # Cooldown exceeds sleep cap: skip rather than dispatching before expiry.
                    return
                slept_full = _sleep_interruptible(wait_ra, _should_abort)
                if not slept_full or _should_abort():
                    return
                honored_wait = True

        if _should_abort():
            return

        payload: dict[str, object] = {
            "model": ladder_config.model,
            "messages": [
                {
                    "role": "user",
                    "content": f"ladder:l{level_idx}:w{win_idx}:c{call_idx}:s{slot_i}",
                }
            ],
            "max_tokens": 128,
        }
        expected_digest = hashlib.sha256(
            json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()[:12]

        lease, turn_num = cell.checkout(f"ep-l{level_idx}-w{win_idx}-s{slot_i:03d}")
        try:
            if _should_abort():
                return
            with pool.attempt(lease):
                # Another slot may have received a throttle during lease checkout.
                if ladder_config.honor_retry_after and cooldown.remaining() > 0.0:
                    return
                q_wait = max(0.0, time.monotonic() - scheduled_at)
                res = send_gateway_turn(
                    gateway.url,
                    slot_token=lease.token,
                    headers=lease.headers(turn_num),
                    payload=payload,
                    timeout_s=ladder_config.request_timeout_seconds,
                )
                if res.retry_after_s is not None and res.retry_after_s > 0.0:
                    cooldown.extend(res.retry_after_s)
        finally:
            cell.checkin()

        seat_hdr = res.headers.get("X-Mock-Seat") or res.headers.get("x-mock-seat")
        with win_lock:
            if honored_wait:
                retry_after_honored += 1
            queue_waits_s.append(q_wait)
            client_e2e_ms.append(res.latency_ms)
            if res.upstream_latency_ms is not None:
                gw_overhead_ms.append(res.gateway_overhead_ms)
            if seat_hdr:
                observed_seats.add(seat_hdr)
            if res.status_code == 200:
                completed_in_win += 1
                win_tokens += res.total_tokens
                win_prompt_tokens += res.prompt_tokens
                win_completion_tokens += res.completion_tokens
                if f"req={expected_digest}".encode() not in res.body:
                    cross_slot_mismatches += 1
            elif res.status_code == 429:
                if not seat_hdr and res.error_label in _LOCAL_429_LABELS:
                    local_429 += 1
                else:
                    upstream_429 += 1
            elif res.status_code == 504:
                if not seat_hdr and res.error_label in _LOCAL_504_LABELS:
                    local_504 += 1
                else:
                    timeouts += 1
            elif res.status_code == 599:
                timeouts += 1
            elif 500 <= res.status_code < 600:
                errors_5xx += 1
            else:
                other_errors += 1

    aborted = False
    max_workers = max(1, min(ladder_config.max_workers, ladder_config.logical_slots * 2))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures: list[Future[None]] = []
        for c_idx in range(calls_target):
            if _should_abort():
                aborted = True
                break
            scheduled_at = (
                win_start + c_idx * interval_s if ladder_config.pace_requests else win_start
            )
            if ladder_config.pace_requests:
                sleep_needed = scheduled_at - time.monotonic()
                if sleep_needed > 0.0 and not _sleep_interruptible(sleep_needed, _should_abort):
                    aborted = True
                    break
            if _should_abort():
                aborted = True
                break
            futures.append(executor.submit(_execute_one, c_idx, scheduled_at))
        if aborted:
            for fut in futures:
                fut.cancel()
        for fut in futures:
            if not fut.cancelled():
                fut.result()

    if not aborted and not _should_abort() and ladder_config.pace_requests:
        tail_remaining = (win_start + ladder_config.window_duration_seconds) - time.monotonic()
        if tail_remaining > 0.0 and not _sleep_interruptible(tail_remaining, _should_abort):
            aborted = True

    aborted = aborted or abort_event.is_set()
    elapsed_s = time.monotonic() - win_start
    offered_in_win = len(queue_waits_s)
    achieved_goodput = completed_in_win * 60.0 / elapsed_s if elapsed_s else 0.0
    achieved_tpm = win_tokens * 60.0 / elapsed_s if elapsed_s else 0.0

    if upstream is not None:
        after_seat_stats = upstream.seat_stats()
        delta_seats = {
            seat
            for seat, stats in after_seat_stats.items()
            if int(stats.get("requests", 0)) > before_seat_reqs.get(seat, 0)
        }
        seats_active = len(delta_seats) if delta_seats else len(observed_seats)
    elif observed_seats:
        seats_active = len(observed_seats)
    elif offered_in_win > 0:
        seats_active = min(ladder_config.logical_slots, offered_in_win)
    else:
        seats_active = 0

    obs = WindowObservation(
        offered_rpm=offered_rpm,
        window_index=win_idx,
        duration_seconds=elapsed_s,
        offered_calls=offered_in_win,
        completed_calls=completed_in_win,
        upstream_429_count=upstream_429,
        local_429_count=local_429,
        local_504_count=local_504,
        queue_p95_seconds=_percentile(queue_waits_s, 95.0),
        achieved_goodput_rpm=achieved_goodput,
        achieved_tpm=achieved_tpm,
        active_seats=seats_active,
        gateway_overhead_p95_ms=_percentile(gw_overhead_ms, 95.0),
        client_e2e_p95_ms=_percentile(client_e2e_ms, 95.0),
        error_5xx_count=errors_5xx,
        timeout_count=timeouts,
        other_error_count=other_errors,
        retry_after_honored_count=retry_after_honored,
        configured_duration_seconds=ladder_config.window_duration_seconds,
    )
    return (
        obs,
        win_prompt_tokens,
        win_completion_tokens,
        cross_slot_mismatches,
        aborted,
    )


def run_gateway_load_ladder(
    gateway: InferenceGatewayServer,
    *,
    ladder_config: LadderConfig,
    knee_policy: KneePolicy | None = None,
    upstream: UpstreamOracleHandle | None = None,
) -> LadderResult:
    """Drive real InferenceGatewayServer + GatewaySlotPool across offered-RPM windows."""
    requested_deadline = (
        ladder_config.lease_deadline_seconds
        if ladder_config.lease_deadline_seconds is not None
        else min(30.0, gateway.config.default_deadline_seconds)
    )
    effective_deadline = min(requested_deadline, gateway.config.max_deadline_seconds)
    renew_after_s = effective_deadline * 0.6

    max_attempts = max(
        1024,
        ladder_config.calls_per_window
        * ladder_config.windows_per_level
        * len(ladder_config.rpm_levels)
        + 64,
    )
    route = GatewayRoute(
        authority=gateway,
        client_factory=openai_gateway_client_factory(
            gateway.url,
            (ladder_config.model,),
            free_models=frozenset({ladder_config.model}),
        ),
        slot_prefix="ladder-",
        deadline_s=effective_deadline,
        token_budget=10_000_000,
        max_attempts_per_slot=max_attempts,
    )
    pool = GatewaySlotPool.for_route(route, run_id=ladder_config.run_id)
    windows: list[WindowObservation] = []
    aborted = False
    total_offered = 0
    total_completed = 0
    total_prompt = 0
    total_completion = 0
    cross_slot_mismatches = 0
    abort_event = threading.Event()
    cooldown = _ProviderCooldown()

    slot_cells = [
        _SlotLeaseCell(f"slot-{slot_idx:03d}", pool, renew_after_s)
        for slot_idx in range(ladder_config.logical_slots)
    ]
    try:
        for level_idx, offered_rpm in enumerate(ladder_config.rpm_levels):
            if abort_event.is_set() or (
                ladder_config.stop_file is not None and ladder_config.stop_file.exists()
            ):
                abort_event.set()
                aborted = True
                break
            for win_idx in range(ladder_config.windows_per_level):
                if abort_event.is_set() or (
                    ladder_config.stop_file is not None and ladder_config.stop_file.exists()
                ):
                    abort_event.set()
                    aborted = True
                    break
                try:
                    obs, win_prompt, win_comp, win_mismatches, win_aborted = _run_ladder_window(
                        gateway,
                        pool=pool,
                        slot_cells=slot_cells,
                        cooldown=cooldown,
                        abort_event=abort_event,
                        ladder_config=ladder_config,
                        level_idx=level_idx,
                        win_idx=win_idx,
                        offered_rpm=offered_rpm,
                        upstream=upstream,
                    )
                finally:
                    # Release leases cleanly between windows so each window gets fresh budgets.
                    for cell in slot_cells:
                        cell.release()
                windows.append(obs)
                total_offered += obs.offered_calls
                total_completed += obs.completed_calls
                total_prompt += win_prompt
                total_completion += win_comp
                cross_slot_mismatches += win_mismatches
                if win_aborted:
                    aborted = True
                    break
    finally:
        for cell in slot_cells:
            cell.release()
        leaked = len(pool.active_leases())
        total_renewals = sum(cell.renewals for cell in slot_cells)

    # Never lower SPEC-1000 min_calls_per_window below 50 by default.
    effective_policy = knee_policy or KneePolicy(
        min_window_duration_seconds=ladder_config.window_duration_seconds,
        min_calls_per_window=50,
    )
    knee = detect_knee(windows, effective_policy)
    return LadderResult(
        windows=tuple(windows),
        knee=knee,
        aborted_by_stop_file=aborted,
        total_offered_calls=total_offered,
        total_completed_calls=total_completed,
        total_prompt_tokens=total_prompt,
        total_completion_tokens=total_completion,
        total_tokens=total_prompt + total_completion,
        cross_slot_mismatches=cross_slot_mismatches,
        leaked_leases=leaked,
        lease_renewals=total_renewals,
    )


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def _parse_rpm_levels(raw: str) -> tuple[float, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("rpm-levels must contain at least one positive number")
    values: list[float] = []
    for part in parts:
        try:
            val = float(part)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"invalid rpm level: {part!r}") from exc
        if not math.isfinite(val) or val <= 0.0:
            raise argparse.ArgumentTypeError(f"rpm level must be finite and > 0: {part!r}")
        values.append(val)
    return tuple(values)


def _parse_positive_float(raw: str) -> float:
    try:
        val = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid float: {raw!r}") from exc
    if not math.isfinite(val) or val <= 0.0:
        raise argparse.ArgumentTypeError(f"value must be finite and > 0: {raw!r}")
    return val


def _parse_non_negative_float(raw: str) -> float:
    try:
        val = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid float: {raw!r}") from exc
    if not math.isfinite(val) or val < 0.0:
        raise argparse.ArgumentTypeError(f"value must be finite and >= 0: {raw!r}")
    return val


def _parse_budget(raw: str) -> str:
    _parse_positive_float(raw)
    return raw  # Preserve decimal precision for the live interlock.


def _parse_positive_int(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer: {raw!r}") from exc
    if val < 1:
        raise argparse.ArgumentTypeError(f"value must be >= 1: {raw!r}")
    return val


def _parse_non_negative_int(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer: {raw!r}") from exc
    if val < 0:
        raise argparse.ArgumentTypeError(f"value must be >= 0: {raw!r}")
    return val


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Offline InferenceGatewayServer stress ladder, dedupe/token oracle, "
            "knee detector, and live-mode interlocks."
        ),
        allow_abbrev=False,
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Emit redacted execution plan receipt without sending traffic.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Enable live mode (refused unless all SPEC-1000 budget/quota/pricing gates pass).",
    )
    parser.add_argument(
        "--live-authorization",
        default=None,
        help="Written authorization reference required for --live.",
    )
    parser.add_argument(
        "--live-budget-usd",
        type=_parse_budget,
        default=None,
        help="Hard live budget cap in USD (must be <= 5.00).",
    )
    parser.add_argument(
        "--live-max-calls",
        type=_parse_positive_int,
        default=0,
        help="Max live calls per provider (must be in 1..300).",
    )
    parser.add_argument(
        "--live-max-input-tokens",
        type=_parse_positive_int,
        default=MAX_LIVE_INPUT_TOKENS,
        help="Max live input tokens per call (<= 1024).",
    )
    parser.add_argument(
        "--live-max-output-tokens",
        type=_parse_positive_int,
        default=MAX_LIVE_OUTPUT_TOKENS,
        help="Max live output tokens per call (<= 128).",
    )
    parser.add_argument(
        "--live-retries",
        type=_parse_non_negative_int,
        default=0,
        help="Live retries (must be 0; non-zero is refused).",
    )
    parser.add_argument(
        "--rpm-levels",
        type=_parse_rpm_levels,
        default=(600.0, 1200.0),
        help="Comma-separated offered RPM levels for the offline ladder.",
    )
    parser.add_argument(
        "--windows-per-level",
        type=_parse_positive_int,
        default=2,
        help="Measurement windows per offered RPM level (default 2).",
    )
    parser.add_argument(
        "--calls-per-window",
        type=_parse_positive_int,
        default=50,
        help="Calls per measurement window (default 50).",
    )
    parser.add_argument(
        "--window-seconds",
        type=_parse_positive_float,
        default=0.25,
        help="Duration of each mock measurement window in seconds (default 0.25).",
    )
    parser.add_argument(
        "--slots",
        type=_parse_positive_int,
        default=8,
        help="Concurrent gateway slots leased during the ladder (default 8).",
    )
    parser.add_argument(
        "--seat-count",
        type=_parse_positive_int,
        default=4,
        help="Mock upstream seat count (default 4).",
    )
    parser.add_argument(
        "--pool-rpm-limit",
        type=_parse_positive_int,
        default=None,
        help="Optional mock upstream per-window pool request limit.",
    )
    parser.add_argument(
        "--honor-retry-after",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enforce upstream Retry-After cooldowns before next dispatch (default: enabled).",
    )
    parser.add_argument(
        "--max-retry-after-sleep-s",
        type=_parse_non_negative_float,
        default=None,
        help=(
            "Optional sleep cap in seconds for Retry-After waits; cooled-down calls exceeding "
            "this cap are skipped rather than dispatched early."
        ),
    )
    parser.add_argument(
        "--seed",
        type=_parse_positive_int,
        default=2312,
        help="Deterministic seed (default 2312 per SPEC-1000).",
    )
    parser.add_argument(
        "--stop-file",
        type=Path,
        default=None,
        help="Optional stop file path; if created, aborts new requests cleanly.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output path for the redacted JSON receipt.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    if args.live:
        budget_dec: Decimal | None = None
        if args.live_budget_usd is not None:
            try:
                budget_dec = Decimal(args.live_budget_usd)
            except Exception:
                print("live interlock refused: invalid_budget_cap", file=sys.stderr)
                return 2
        policy = LiveInterlockPolicy(
            live_enabled=True,
            authorization_ref=args.live_authorization,
            budget_cap_usd=budget_dec,
            max_calls_per_provider=args.live_max_calls,
            max_input_tokens=args.live_max_input_tokens,
            max_output_tokens=args.live_max_output_tokens,
            retries=args.live_retries,
        )
        try:
            validate_live_policy(policy)
        except LiveInterlockError as exc:
            print(f"live interlock refused: {exc}", file=sys.stderr)
            return 2
        # T1-02 intentionally keeps live dispatch offline-only until separate live qualification.
        print(
            "live interlock refused: live_dispatch_not_enabled_in_t1_02",
            file=sys.stderr,
        )
        return 2

    if args.dry_run:
        plan_payload: dict[str, object] = {
            "mode": "dry_run",
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "seed": args.seed,
            "rpm_levels": list(args.rpm_levels),
            "windows_per_level": args.windows_per_level,
            "calls_per_window": args.calls_per_window,
            "window_seconds": args.window_seconds,
            "slots": args.slots,
            "seat_count": args.seat_count,
            "honor_retry_after": args.honor_retry_after,
            "max_retry_after_sleep_s": args.max_retry_after_sleep_s,
            "live_enabled": False,
        }
        receipt = (
            write_receipt(args.out, plan_payload)
            if args.out is not None
            else build_receipt(plan_payload)
        )
        print(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False))
        return 0

    # Check --stop-file BEFORE running oracle or ladder (0 upstream calls if pre-existing).
    if args.stop_file is not None and args.stop_file.exists():
        aborted_payload: dict[str, object] = {
            "mode": "mock",
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "seed": args.seed,
            "live_enabled": False,
            "aborted_by_stop_file": True,
            "dedupe_oracle": None,
            "ladder": None,
            "upstream_summary": {
                "request_count": 0,
                "billed_requests": 0,
                "total_prompt_tokens": 0,
                "total_completion_tokens": 0,
                "total_tokens": 0,
                "seats": {},
            },
        }
        receipt = (
            write_receipt(args.out, aborted_payload)
            if args.out is not None
            else build_receipt(aborted_payload)
        )
        print(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False))
        return 1

    mock_mod = _load_mock_upstream_module()
    mock_cfg = mock_mod.MockPoolUpstreamConfig(
        provider="openai",
        seed=args.seed,
        seat_count=args.seat_count,
        pool_rpm_limit=args.pool_rpm_limit,
        window_seconds=args.window_seconds,
    )
    dummy_upstream_key = "mock-offline-upstream-key-not-real"
    with mock_mod.MockPoolUpstreamServer(mock_cfg) as upstream:
        gw_cfg = InferenceGatewayConfig(
            bind_host="127.0.0.1",
            bind_port=0,
            upstream_base_url=upstream.url,
            default_token_budget=10_000_000,
            max_tracked_slots=max(64, args.slots * 2),
        )
        with InferenceGatewayServer(
            gw_cfg,
            upstream_api_key=dummy_upstream_key,
            max_connections=max(64, args.slots * 4),
        ) as gateway:
            try:
                oracle = run_dedupe_and_accounting_oracle(
                    gateway, upstream, stop_file=args.stop_file
                )
            except InterruptedError as exc:
                print(str(exc), file=sys.stderr)
                return 1
            ladder_cfg = LadderConfig(
                rpm_levels=args.rpm_levels,
                windows_per_level=args.windows_per_level,
                calls_per_window=args.calls_per_window,
                window_duration_seconds=args.window_seconds,
                logical_slots=args.slots,
                seed=args.seed,
                honor_retry_after=args.honor_retry_after,
                max_retry_after_sleep_s=args.max_retry_after_sleep_s,
                stop_file=args.stop_file,
            )
            # Never lower the SPEC-1000 50-call qualification threshold to match --calls-per-window.
            ladder = run_gateway_load_ladder(
                gateway,
                ladder_config=ladder_cfg,
                knee_policy=KneePolicy(
                    min_window_duration_seconds=args.window_seconds,
                    min_calls_per_window=50,
                ),
                upstream=upstream,
            )
            gw_stats = gateway.stats()
            receipt_payload: dict[str, object] = {
                "mode": "mock",
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "seed": args.seed,
                "live_enabled": False,
                "aborted_by_stop_file": ladder.aborted_by_stop_file,
                "dedupe_oracle": oracle.to_dict(),
                "ladder": ladder.to_dict(),
                "gateway_stats": {
                    "backend_name": gw_stats.backend_name,
                    "total_requests": gw_stats.total_requests,
                    "total_prompt_tokens": gw_stats.total_prompt_tokens,
                    "total_completion_tokens": gw_stats.total_completion_tokens,
                    "error_count": gw_stats.error_count,
                    "avg_latency_ms": gw_stats.avg_latency_ms,
                },
                "upstream_summary": {
                    "request_count": upstream.request_count,
                    "billed_requests": upstream.billed_requests,
                    "total_prompt_tokens": upstream.total_prompt_tokens,
                    "total_completion_tokens": upstream.total_completion_tokens,
                    "total_tokens": upstream.total_tokens,
                    "seats": upstream.seat_stats(),
                },
            }
            receipt = (
                write_receipt(
                    args.out,
                    receipt_payload,
                    extra_secrets=(dummy_upstream_key,),
                )
                if args.out is not None
                else build_receipt(receipt_payload, extra_secrets=(dummy_upstream_key,))
            )
    print(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False))
    ladder_ok = (
        not ladder.aborted_by_stop_file
        and ladder.cross_slot_mismatches == 0
        and ladder.leaked_leases == 0
        and ladder.knee.status in ("bracketed", "lower_bound")
        and all(level.verdict != "inconclusive" for level in ladder.knee.levels)
        and all(
            w.completed_calls > 0
            and not (w.local_429_count or w.local_504_count or w.other_error_count)
            and (w.timeout_count + w.error_5xx_count) < 0.02 * w.offered_calls
            for w in ladder.windows
        )
    )
    return 0 if (oracle.passed and ladder_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
