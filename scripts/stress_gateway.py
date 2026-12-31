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
import hashlib
import http.client
import importlib.util
import json
import math
import platform
import re
import socket
import sys
import threading
import time
import urllib.parse
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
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
MAX_LIVE_INFLIGHT_PER_SEAT = 1
MAX_LIVE_RETRIES = 0
MAX_LIVE_QUOTA_FRACTION = 0.10
DEFAULT_SUSTAINED_429_THRESHOLD = 3
DEFAULT_COOLDOWN_SECONDS = 30.0
RECEIPT_SCHEMA_VERSION = "swarmlab.stress_gateway.receipt.v1"

# Secret-detection patterns built by concatenation so public hygiene scanners
# do not flag regex definitions as literal credentials.
_SECRET_VALUE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "api_key_prefix",
        re.compile(
            r"sk"
            + r"-(?:ant-|proj-|[A-Za-z0-9]{16,})"
            + r"|gh"
            + r"[pousr]_[A-Za-z0-9]{10,}"
            + r"|github"
            + r"_pat_[A-Za-z0-9_]{10,}"
            + r"|xox"
            + r"[abprs]-[A-Za-z0-9-]{8,}"
            + r"|AI"
            + r"za[0-9A-Za-z_-]{16,}"
            + r"|AK"
            + r"IA[0-9A-Z]{16}"
        ),
    ),
    (
        "pem_private_key",
        re.compile(r"-----BEGIN " + r"(?:[A-Z0-9]+ )*PRIVATE KEY-----"),
    ),
    (
        "bearer_token",
        re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}"),
    ),
    (
        "home_path",
        re.compile(r"(?<![\w.:/])/" + r"(?:home|Users)/[A-Za-z0-9._-]+/"),
    ),
    (
        "remote_url",
        re.compile(
            r"https?://(?!(?:127\.0\.0\.1|localhost|\[::1\])(?::\d+)?(?:/|$|\s))"
            r"[A-Za-z0-9._:@-]+(?::\d+)?"
        ),
    ),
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


def scan_for_secrets(text: str, extra_secrets: Sequence[str] = ()) -> list[str]:
    """Return labels of any detected secrets or forbidden credentials in ``text``."""
    findings: list[str] = []
    for label, pattern in _SECRET_VALUE_PATTERNS:
        if pattern.search(text):
            findings.append(label)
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
    """Scrub secrets, API keys, home paths, remote hostnames, and local hostnames."""
    out = text
    for secret in extra_secrets:
        if secret and len(secret) >= 4:
            out = out.replace(secret, "[REDACTED:SECRET]")
    active_hosts = _local_hostnames() if hostnames is None else tuple(hostnames)
    for host in active_hosts:
        if host and len(host) >= 3:
            out = out.replace(host, "[REDACTED:HOST]")
    for label, pattern in _SECRET_VALUE_PATTERNS:
        tag = "[REDACTED:HOST]" if label == "remote_url" else f"[REDACTED:{label.upper()}]"
        out = pattern.sub(tag, out)
    return out


def redact_headers(
    headers: Mapping[str, str],
    *,
    extra_secrets: Sequence[str] = (),
) -> dict[str, str]:
    """Return a copy of HTTP headers with all auth/cookie/host headers scrubbed."""
    cleaned: dict[str, str] = {}
    for key, value in headers.items():
        lower = key.lower()
        if (
            lower in _SENSITIVE_FIELD_NAMES
            or "auth" in lower
            or "secret" in lower
            or "key" in lower
        ):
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
    if isinstance(value, dict):
        result: dict[str, object] = {}
        for raw_k, raw_v in cast(dict[object, object], value).items():
            key = str(raw_k)
            lower = key.lower()
            if lower in _SENSITIVE_FIELD_NAMES:
                result[key] = "[REDACTED]"
            elif lower == "headers" and isinstance(raw_v, Mapping):
                str_map = {
                    str(hk): str(hv) for hk, hv in cast(Mapping[object, object], raw_v).items()
                }
                result[key] = redact_headers(str_map, extra_secrets=extra_secrets)
            else:
                result[key] = redact_value(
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
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )


def assert_receipt_clean(
    serialized_json: str,
    *,
    extra_secrets: Sequence[str] = (),
    hostnames: Sequence[str] | None = None,
) -> None:
    """Fail closed if any secret, API key prefix, or hostname survives in a receipt."""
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
    expected = hashlib.sha256(_canonical_json_bytes(body)).hexdigest()
    return claimed == expected


def write_receipt(
    output_path: Path,
    payload: Mapping[str, object],
    *,
    extra_secrets: Sequence[str] = (),
) -> dict[str, object]:
    """Build, validate, and atomically write a redacted JSON receipt."""
    receipt = build_receipt(payload, extra_secrets=extra_secrets)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    tmp_path.write_text(encoded, encoding="utf-8")
    tmp_path.replace(output_path)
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
    """Atomic pre-dispatch budget and token reservation handle."""

    reservation_id: int
    provider: str
    model: str
    seat_id: str
    reserved_usd: Decimal
    reserved_input_tokens: int
    reserved_output_tokens: int


class LiveBudgetGuard:
    """Thread-safe atomic reservation, cooldown, and fail-closed halt controller."""

    def __init__(
        self,
        policy: LiveInterlockPolicy,
        *,
        clock: Callable[[], float] = time.monotonic,
        extra_secrets: Sequence[str] = (),
    ) -> None:
        self._effective_caps = validate_live_policy(policy)
        self.policy = policy
        self._clock = clock
        self._extra_secrets = tuple(extra_secrets)
        self._lock = threading.Lock()
        self._next_id = 1
        self._active: dict[int, LiveReservation] = {}
        self._inflight_seats: set[tuple[str, str]] = set()
        self._cooldown_until: dict[tuple[str, str], float] = {}
        self._provider_calls: dict[str, int] = {}
        self._provider_429s: dict[str, int] = {}
        self._spent_usd = Decimal("0")
        self._reserved_usd = Decimal("0")
        self._spent_tokens = 0
        self._reserved_tokens = 0
        self._halted = False
        self._halt_reason: str | None = None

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
        if input_tokens < 1 or input_tokens > self.policy.max_input_tokens:
            raise LiveInterlockError(
                "input_tokens_exceeded",
                f"input_tokens={input_tokens} exceeds cap {self.policy.max_input_tokens}",
            )
        if max_output_tokens < 1 or max_output_tokens > self.policy.max_output_tokens:
            raise LiveInterlockError(
                "output_tokens_exceeded",
                f"max_output_tokens={max_output_tokens} exceeds cap {self.policy.max_output_tokens}",
            )
        price = self.policy.pricing.get((provider, model))
        if price is None:
            raise LiveInterlockError(
                "missing_pricing", f"no pricing registered for ({provider}, {model})"
            )
        caps = self._effective_caps.get(provider)
        if caps is None:
            raise LiveInterlockError("missing_quota", f"no quota registered for {provider}")

        worst_case_usd = price.cost_usd(input_tokens, max_output_tokens)
        worst_case_tokens = input_tokens + max_output_tokens
        scope = (provider, seat_id)
        now = self._clock()

        with self._lock:
            if self._halted:
                raise LiveInterlockError("halted", f"live guard halted: {self._halt_reason}")
            cooldown_end = self._cooldown_until.get(scope, 0.0)
            if now < cooldown_end:
                raise LiveInterlockError(
                    "cooldown_active",
                    f"scope {provider}/{seat_id} in cooldown for {cooldown_end - now:.2f}s",
                )
            if scope in self._inflight_seats:
                raise LiveInterlockError(
                    "seat_inflight_limit",
                    f"seat {provider}/{seat_id} already has an in-flight live request",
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
                seat_id=seat_id,
                reserved_usd=worst_case_usd,
                reserved_input_tokens=input_tokens,
                reserved_output_tokens=max_output_tokens,
            )
            self._active[res_id] = reservation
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
        """Settle an active reservation and apply cooldown / fail-closed halt rules."""
        price = self.policy.pricing[(reservation.provider, reservation.model)]
        scope = (reservation.provider, reservation.seat_id)
        now = self._clock()
        with self._lock:
            active = self._active.pop(reservation.reservation_id, None)
            if active is None:
                return
            self._inflight_seats.discard(scope)
            self._reserved_usd = max(Decimal("0"), self._reserved_usd - active.reserved_usd)
            reserved_toks = active.reserved_input_tokens + active.reserved_output_tokens
            self._reserved_tokens = max(0, self._reserved_tokens - reserved_toks)

            if status_code in (401, 403):
                self._halted = True
                self._halt_reason = f"auth_error:{status_code}"
                return

            if status_code == 429:
                wait_s = max(self.policy.cooldown_seconds, retry_after_s or 0.0)
                self._cooldown_until[scope] = now + wait_s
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
                self._spent_usd += actual_usd
                self._spent_tokens += prompt_tokens + completion_tokens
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
    queue_p95_seconds_threshold: float = 5.0
    min_goodput_gain_ratio: float = 0.05
    min_load_increase_ratio: float = 0.10
    required_windows: int = 2
    min_calls_per_window: int = 50
    min_window_duration_seconds: float = 300.0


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
    error_5xx_count: int = 0
    timeout_count: int = 0
    retry_after_honored_count: int = 0

    @property
    def upstream_429_rate(self) -> float:
        if self.offered_calls <= 0:
            return 0.0
        return self.upstream_429_count / float(self.offered_calls)

    def to_dict(self) -> dict[str, object]:
        return {
            "offered_rpm": round(self.offered_rpm, 3),
            "window_index": self.window_index,
            "duration_seconds": round(self.duration_seconds, 4),
            "offered_calls": self.offered_calls,
            "completed_calls": self.completed_calls,
            "upstream_429_count": self.upstream_429_count,
            "local_429_count": self.local_429_count,
            "upstream_429_rate": round(self.upstream_429_rate, 6),
            "queue_p95_seconds": round(self.queue_p95_seconds, 4),
            "achieved_goodput_rpm": round(self.achieved_goodput_rpm, 3),
            "achieved_tpm": round(self.achieved_tpm, 3),
            "active_seats": self.active_seats,
            "gateway_overhead_p95_ms": round(self.gateway_overhead_p95_ms, 3),
            "error_5xx_count": self.error_5xx_count,
            "timeout_count": self.timeout_count,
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


def detect_knee(
    windows: Sequence[WindowObservation],
    policy: KneePolicy | None = None,
) -> KneeReport:
    """Evaluate offered-RPM windows using the SPEC-1000 §3 knee definition.

    A window fails when:
      - upstream 429 rate >= 2%, OR
      - queue p95 > 5s AND goodput gain < 5% over a preceding >= 10% load increase.

    A level fails only when the failure repeats across ``required_windows`` (2)
    qualifying windows of at least ``min_calls_per_window`` (50) calls each.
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
    spec_compliant = bool(windows) and all(
        w.duration_seconds >= 300.0 and w.offered_calls >= 50 for w in windows
    )

    for rpm in sorted_rpms:
        level_windows = grouped[rpm]
        qualifying = [
            w
            for w in level_windows
            if w.offered_calls >= pol.min_calls_per_window
            and w.duration_seconds + 1e-9 >= pol.min_window_duration_seconds
        ]
        seats = max((w.active_seats for w in level_windows), default=0)
        mean_goodput = (
            sum(w.achieved_goodput_rpm for w in qualifying) / len(qualifying) if qualifying else 0.0
        )
        mean_tpm = sum(w.achieved_tpm for w in qualifying) / len(qualifying) if qualifying else 0.0
        max_429 = max((w.upstream_429_rate for w in level_windows), default=0.0)
        max_qp95 = max((w.queue_p95_seconds for w in level_windows), default=0.0)

        if len(qualifying) < pol.required_windows:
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
                    triggers=("insufficient_qualifying_windows",),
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
        trigger_set: list[str] = []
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

            if hit_429 and "upstream_429" not in trigger_set:
                trigger_set.append("upstream_429")
            if hit_queue_sat and "queue_p95_and_goodput_saturation" not in trigger_set:
                trigger_set.append("queue_p95_and_goodput_saturation")

            if hit_429 or hit_queue_sat:
                fail_count += 1
            else:
                pass_count += 1

        if fail_count >= pol.required_windows:
            verdict: Literal["pass", "fail", "inconclusive"] = "fail"
        elif pass_count >= pol.required_windows and fail_count == 0:
            verdict = "pass"
        else:
            verdict = "inconclusive"
            if "unrepeated_window_failure" not in trigger_set:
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
    """Return midpoint RPM to refine a bracketed knee, or None if already resolved."""
    if (
        report.status != "bracketed"
        or report.last_passing_rpm is None
        or report.first_failing_rpm is None
    ):
        return None
    gap = report.first_failing_rpm - report.last_passing_rpm
    if gap <= min_step_rpm:
        return None
    return math.floor((report.last_passing_rpm + report.first_failing_rpm) / 2.0)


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
    parsed = urllib.parse.urlsplit(gateway_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 80
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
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

    try:
        lease_a = pool.acquire("slot-a", "ep-oracle-a")
        lease_b = pool.acquire("slot-b", "ep-oracle-b")

        # 1. Issue distinct keyed turns on slot A.
        for turn_idx in range(unique_turns):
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
    honor_retry_after: bool = False
    stop_file: Path | None = None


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
        }


def _run_ladder_window(
    gateway: InferenceGatewayServer,
    *,
    leases: Sequence[GatewaySlotLease],
    ladder_config: LadderConfig,
    level_idx: int,
    win_idx: int,
    offered_rpm: float,
    turn_start: int,
    upstream: UpstreamOracleHandle | None,
) -> tuple[WindowObservation, int, int, int, int, bool]:
    """Execute one offered-RPM window across leased slots and collect metrics."""
    calls_target = ladder_config.calls_per_window
    interval_s = 60.0 / offered_rpm if offered_rpm > 0.0 else 0.0
    win_start = time.monotonic()

    queue_waits_s: list[float] = []
    latencies_ms: list[float] = []
    completed_in_win = 0
    upstream_429 = 0
    local_429 = 0
    errors_5xx = 0
    timeouts = 0
    win_tokens = 0
    win_prompt_tokens = 0
    win_completion_tokens = 0
    retry_after_honored = 0
    cross_slot_mismatches = 0
    win_lock = threading.Lock()
    slot_cooldown_until: dict[int, float] = {}

    def _execute_one(call_idx: int, turn_num: int, scheduled_at: float) -> None:
        nonlocal completed_in_win, upstream_429, local_429, errors_5xx
        nonlocal timeouts, win_tokens, retry_after_honored
        nonlocal win_prompt_tokens, win_completion_tokens, cross_slot_mismatches
        slot_i = call_idx % len(leases)
        lease = leases[slot_i]

        if ladder_config.honor_retry_after:
            with win_lock:
                until = slot_cooldown_until.get(slot_i, 0.0)
            wait_ra = until - time.monotonic()
            if wait_ra > 0.0:
                time.sleep(min(wait_ra, 0.25))
                with win_lock:
                    retry_after_honored += 1

        dispatch_at = time.monotonic()
        q_wait = max(0.0, dispatch_at - scheduled_at)
        headers = lease.headers(turn_num)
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
            json.dumps(payload, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:12]
        res = send_gateway_turn(
            gateway.url,
            slot_token=lease.token,
            headers=headers,
            payload=payload,
        )
        with win_lock:
            queue_waits_s.append(q_wait)
            latencies_ms.append(res.latency_ms)
            if res.status_code == 200:
                completed_in_win += 1
                win_tokens += res.total_tokens
                win_prompt_tokens += res.prompt_tokens
                win_completion_tokens += res.completion_tokens
                if f"req={expected_digest}".encode() not in res.body:
                    cross_slot_mismatches += 1
            elif res.status_code == 429:
                if res.error_label == "token_budget_exceeded":
                    local_429 += 1
                else:
                    upstream_429 += 1
                    if res.retry_after_s is not None and res.retry_after_s > 0.0:
                        slot_cooldown_until[slot_i] = time.monotonic() + res.retry_after_s
            elif res.status_code in (504, 599):
                timeouts += 1
            elif res.status_code >= 500:
                errors_5xx += 1

    aborted = False
    turn_counter = turn_start
    max_workers = max(1, min(ladder_config.max_workers, ladder_config.logical_slots * 2))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures: list[Future[None]] = []
        for c_idx in range(calls_target):
            scheduled_at = (
                win_start + c_idx * interval_s if ladder_config.pace_requests else win_start
            )
            if ladder_config.pace_requests:
                sleep_needed = scheduled_at - time.monotonic()
                if sleep_needed > 0.0:
                    time.sleep(sleep_needed)
            if ladder_config.stop_file is not None and ladder_config.stop_file.exists():
                aborted = True
                break
            t_num = turn_counter
            turn_counter += 1
            futures.append(executor.submit(_execute_one, c_idx, t_num, scheduled_at))
        for fut in futures:
            fut.result()

    elapsed_s = max(
        ladder_config.window_duration_seconds,
        time.monotonic() - win_start,
        1e-6,
    )
    offered_in_win = len(queue_waits_s)
    achieved_goodput = (completed_in_win / elapsed_s) * 60.0
    achieved_tpm = (win_tokens / elapsed_s) * 60.0
    seats_active = (
        len(upstream.seat_stats())
        if upstream is not None and upstream.seat_stats()
        else ladder_config.logical_slots
    )
    obs = WindowObservation(
        offered_rpm=offered_rpm,
        window_index=win_idx,
        duration_seconds=elapsed_s,
        offered_calls=offered_in_win,
        completed_calls=completed_in_win,
        upstream_429_count=upstream_429,
        local_429_count=local_429,
        queue_p95_seconds=_percentile(queue_waits_s, 95.0),
        achieved_goodput_rpm=achieved_goodput,
        achieved_tpm=achieved_tpm,
        active_seats=seats_active,
        gateway_overhead_p95_ms=_percentile(latencies_ms, 95.0),
        error_5xx_count=errors_5xx,
        timeout_count=timeouts,
        retry_after_honored_count=retry_after_honored,
    )
    return (
        obs,
        turn_counter,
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
    route = GatewayRoute(
        authority=gateway,
        client_factory=openai_gateway_client_factory(
            gateway.url,
            (ladder_config.model,),
            free_models=frozenset({ladder_config.model}),
        ),
        slot_prefix="ladder-",
        deadline_s=30.0,
        token_budget=10_000_000,
    )
    pool = GatewaySlotPool.for_route(route, run_id=ladder_config.run_id)
    windows: list[WindowObservation] = []
    aborted = False
    total_offered = 0
    total_completed = 0
    total_prompt = 0
    total_completion = 0
    cross_slot_mismatches = 0

    leases: list[GatewaySlotLease] = []
    try:
        for slot_idx in range(ladder_config.logical_slots):
            leases.append(pool.acquire(f"slot-{slot_idx:03d}", f"ep-ladder-{slot_idx:03d}"))

        turn_counter = 0
        for level_idx, offered_rpm in enumerate(ladder_config.rpm_levels):
            if ladder_config.stop_file is not None and ladder_config.stop_file.exists():
                aborted = True
                break
            for win_idx in range(ladder_config.windows_per_level):
                if ladder_config.stop_file is not None and ladder_config.stop_file.exists():
                    aborted = True
                    break
                obs, turn_counter, win_prompt, win_comp, win_mismatches, win_aborted = (
                    _run_ladder_window(
                        gateway,
                        leases=leases,
                        ladder_config=ladder_config,
                        level_idx=level_idx,
                        win_idx=win_idx,
                        offered_rpm=offered_rpm,
                        turn_start=turn_counter,
                        upstream=upstream,
                    )
                )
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
        for lease in leases:
            pool.release(lease)
        leaked = len(pool.active_leases())

    effective_policy = knee_policy or KneePolicy(
        min_window_duration_seconds=ladder_config.window_duration_seconds,
        min_calls_per_window=min(50, ladder_config.calls_per_window),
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
        type=str,
        default=None,
        help="Hard live budget cap in USD (must be <= 5.00).",
    )
    parser.add_argument(
        "--live-max-calls",
        type=int,
        default=0,
        help="Max live calls per provider (must be in 1..300).",
    )
    parser.add_argument(
        "--live-max-input-tokens",
        type=int,
        default=MAX_LIVE_INPUT_TOKENS,
        help="Max live input tokens per call (<= 1024).",
    )
    parser.add_argument(
        "--live-max-output-tokens",
        type=int,
        default=MAX_LIVE_OUTPUT_TOKENS,
        help="Max live output tokens per call (<= 128).",
    )
    parser.add_argument(
        "--live-retries",
        type=int,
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
        type=int,
        default=2,
        help="Measurement windows per offered RPM level (default 2).",
    )
    parser.add_argument(
        "--calls-per-window",
        type=int,
        default=50,
        help="Calls per measurement window (default 50).",
    )
    parser.add_argument(
        "--window-seconds",
        type=float,
        default=0.25,
        help="Duration of each mock measurement window in seconds (default 0.25).",
    )
    parser.add_argument(
        "--slots",
        type=int,
        default=8,
        help="Concurrent gateway slots leased during the ladder (default 8).",
    )
    parser.add_argument(
        "--seat-count",
        type=int,
        default=4,
        help="Mock upstream seat count (default 4).",
    )
    parser.add_argument(
        "--pool-rpm-limit",
        type=int,
        default=None,
        help="Optional mock upstream per-window pool request limit.",
    )
    parser.add_argument(
        "--seed",
        type=int,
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
    args = parser.parse_args(argv)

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
            "live_enabled": False,
        }
        receipt = (
            write_receipt(args.out, plan_payload)
            if args.out is not None
            else build_receipt(plan_payload)
        )
        print(json.dumps(receipt, indent=2, sort_keys=True))
        return 0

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
            oracle = run_dedupe_and_accounting_oracle(gateway, upstream)
            ladder_cfg = LadderConfig(
                rpm_levels=args.rpm_levels,
                windows_per_level=args.windows_per_level,
                calls_per_window=args.calls_per_window,
                window_duration_seconds=args.window_seconds,
                logical_slots=args.slots,
                seed=args.seed,
                stop_file=args.stop_file,
            )
            ladder = run_gateway_load_ladder(
                gateway,
                ladder_config=ladder_cfg,
                knee_policy=KneePolicy(
                    min_window_duration_seconds=args.window_seconds,
                    min_calls_per_window=args.calls_per_window,
                ),
                upstream=upstream,
            )
            gw_stats = gateway.stats()
            receipt_payload: dict[str, object] = {
                "mode": "mock",
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "seed": args.seed,
                "live_enabled": False,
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
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0 if oracle.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
