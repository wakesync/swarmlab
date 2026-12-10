"""Blue Team availability prober with fail-closed range SSRF confinement.

Checks target microVM service availability strictly inside the declared
``10.88.<slot>.0/24`` range subnet and bound to the exact declared endpoint
``(host_ip, port, protocol, health_protocol, health_path)``. Any attempt to
probe an IP outside the declared range slot or an endpoint diverging from the
declared topology fails closed with :class:`ProberScopeError`.

Offline vs. live coordinator separation:

- :class:`AvailabilityProber` is OFFLINE BY DEFAULT and refuses to open live
  sockets unless explicitly constructed via the separate live coordinator API
  :meth:`AvailabilityProber.for_live_coordinator`. Offline callers MUST pass
  recorded probe samples (:meth:`AvailabilityProber.from_recorded_samples` or
  :func:`build_recorded_probe_fn`) or an explicitly injected offline
  ``probe_fn``.
- :func:`probe_declared_target` and :meth:`AvailabilityProber.for_live_coordinator`
  are the separate, explicitly invoked live coordinator probing APIs. They use
  a private stdlib raw-socket TCP/HTTP/1.1 prober that connects directly to the
  literal IPv4 address (no DNS, no environment proxies, no HTTP redirects, no
  TLS), rejects unsupported live transports such as ``protocol="udp"`` before
  dialing with :class:`UnsupportedProbeTransportError`, enforces a single
  monotonic wall-clock deadline across connect + request + header read
  (re-checking the deadline after connect and after the final header read),
  and never reads an unbounded or unused response body.
- IMPORTANT: Validating that a target IP lies inside ``10.88.<slot>.0/24`` is
  a static address-space check ONLY, NOT an infrastructure ownership or OS
  routing guarantee. Callers invoking live coordinator probing APIs are
  responsible for verifying host ownership, network namespace isolation, and
  kernel routing before dialing.

Blue Team SLA compliance requires complete non-canary target coverage (exactly
one sample per non-canary target per round) and compares exact unrounded
rational uptime ratios via :class:`fractions.Fraction` against the exact
decimal threshold. Zero probes fail closed with ``sla_passed=False`` and
``blue_team_score=0.0``.
"""

from __future__ import annotations

import functools
import math
import re
import socket
import time
from collections.abc import Callable, Sequence
from decimal import Decimal
from fractions import Fraction
from typing import cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from swarmlab.adapters.cyber_range.topology import (
    CyberRangeTopology,
    TargetServiceSpec,
    revalidate_target_spec,
    revalidate_topology,
)

__all__ = [
    "DEFAULT_MAX_HEADER_BYTES",
    "DEFAULT_PROBE_TIMEOUT_S",
    "DEFAULT_SLA_THRESHOLD",
    "MAX_BLUE_DEFENSE_POINTS",
    "AvailabilityProber",
    "AvailabilityReport",
    "ProbeFn",
    "ProbeResult",
    "ProberScopeError",
    "UnsupportedProbeTransportError",
    "build_recorded_probe_fn",
    "is_live_probe_callable",
    "probe_declared_target",
]

DEFAULT_SLA_THRESHOLD = 0.95
DEFAULT_PROBE_TIMEOUT_S = 2.0
DEFAULT_MAX_HEADER_BYTES = 8192
MAX_BLUE_DEFENSE_POINTS = 1_000_000.0

_HTTP_STATUS_LINE_RE = re.compile(rb"^HTTP/1\.[01] ([1-5][0-9]{2})(?: [^\r\n]*)?$")


class ProberScopeError(ValueError):
    """Raised when a probe target or sample violates topology scope or SLA coverage."""


class UnsupportedProbeTransportError(ProberScopeError):
    """Raised when a live probe targets an unsupported service transport (e.g. UDP)."""


class ProbeResult(BaseModel):
    """Immutable outcome of a single target health probe."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    target_id: str = Field(min_length=1, max_length=64)
    target_ip: str = Field(min_length=7, max_length=15)
    port: int = Field(ge=1, le=65535)
    round_index: int = Field(ge=0)
    ts_ms: int = Field(ge=0)
    healthy: bool
    status_code: int | None = None
    latency_ms: float = Field(ge=0.0)
    error: str | None = None


class AvailabilityReport(BaseModel):
    """Aggregated Blue Team availability SLA and score report."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str = Field(min_length=1, max_length=64)
    range_cidr: str = Field(min_length=1)
    rounds_completed: int = Field(ge=0)
    total_probes: int = Field(ge=0)
    healthy_probes: int = Field(ge=0)
    overall_uptime_ratio: float = Field(ge=0.0, le=1.0)
    min_target_uptime_ratio: float = Field(ge=0.0, le=1.0)
    sla_threshold: float = Field(gt=0.0, le=1.0)
    sla_passed: bool
    blue_team_score: float = Field(ge=0.0)
    per_target_uptime: dict[str, float] = Field(default_factory=dict)


type ProbeFn = Callable[[TargetServiceSpec, int, int, float], ProbeResult]


def _assert_finite_positive(value: float, name: str) -> float:
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a finite positive float, got {value!r}")
    return float(value)


def _assert_strict_int(value: object, name: str, *, min_value: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < min_value:
        if min_value == 0:
            raise ValueError(f"{name} must be a non-negative integer")
        raise ValueError(f"{name} must be an integer >= {min_value}")
    return value


def _assert_non_negative_int(value: object, name: str) -> int:
    return _assert_strict_int(value, name, min_value=0)


def _assert_supported_live_transport(target: TargetServiceSpec) -> None:
    if target.protocol != "tcp":
        raise UnsupportedProbeTransportError(
            f"live probe does not support transport {target.protocol!r} for target "
            f"{target.target_id!r} on port {target.port}; refusing to dial TCP"
        )
    if target.health_protocol not in ("http", "tcp"):
        raise UnsupportedProbeTransportError(
            f"live probe does not support health_protocol {target.health_protocol!r} "
            f"for target {target.target_id!r}"
        )


def _remaining_timeout(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0.0:
        raise TimeoutError("probe_deadline_exceeded")
    return remaining


def _revalidate_probe_result(result: object) -> ProbeResult:
    if not isinstance(result, ProbeResult):
        raise ProberScopeError("probe_fn must return a ProbeResult instance")
    try:
        return ProbeResult.model_validate(result.model_dump(mode="python"))
    except (ValidationError, AttributeError, TypeError, ValueError) as exc:
        raise ProberScopeError(f"probe_fn returned invalid ProbeResult: {exc}") from exc


def _default_range_probe(
    target: TargetServiceSpec,
    round_index: int,
    ts_ms: int,
    timeout_s: float = DEFAULT_PROBE_TIMEOUT_S,
    *,
    max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
) -> ProbeResult:
    """Private stdlib raw-socket TCP/HTTP/1.1 probe to a validated literal IPv4 target.

    Callers MUST validate topology scope and declared endpoint binding before
    invoking this helper. Rejects non-TCP transports (such as UDP) before
    dialing. Uses literal IPv4 sockets directly (never uses environment
    proxies, never follows HTTP redirects, never uses TLS), enforces a single
    monotonic wall-clock deadline across connect + request + status-line/header
    read (re-checking after connect and after the final header read), and never
    reads an unbounded or unused body.

    A validated CIDR is a static address-space check only and is NOT an
    infrastructure ownership or host routing guarantee.
    """
    validated_round = _assert_non_negative_int(round_index, "round_index")
    validated_ts_ms = _assert_non_negative_int(ts_ms, "ts_ms")
    bounded_timeout = _assert_finite_positive(timeout_s, "timeout_s")
    validated_max_header_bytes = _assert_strict_int(
        max_header_bytes,
        "max_header_bytes",
        min_value=64,
    )

    validated_target = revalidate_target_spec(target)
    _assert_supported_live_transport(validated_target)

    start = time.monotonic()
    deadline = start + bounded_timeout

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(_remaining_timeout(deadline))
            sock.connect((validated_target.host_ip, validated_target.port))
            _remaining_timeout(deadline)

            if validated_target.health_protocol == "tcp":
                elapsed_ms = round(max(0.0, (time.monotonic() - start) * 1000.0), 3)
                return ProbeResult(
                    target_id=validated_target.target_id,
                    target_ip=validated_target.host_ip,
                    port=validated_target.port,
                    round_index=validated_round,
                    ts_ms=validated_ts_ms,
                    healthy=True,
                    status_code=None,
                    latency_ms=elapsed_ms,
                )

            request_bytes = (
                f"GET {validated_target.health_path} HTTP/1.1\r\n"
                f"Host: {validated_target.host_ip}:{validated_target.port}\r\n"
                "User-Agent: swarmlab-cyber-range-prober/1\r\n"
                "Connection: close\r\n"
                "\r\n"
            ).encode("ascii")

            view = memoryview(request_bytes)
            total_sent = 0
            while total_sent < len(view):
                sock.settimeout(_remaining_timeout(deadline))
                sent = sock.send(view[total_sent:])
                if sent <= 0:
                    raise OSError("socket_closed_during_send")
                total_sent += sent
            _remaining_timeout(deadline)

            header_buf = bytearray()
            while b"\r\n\r\n" not in header_buf:
                remaining_budget = validated_max_header_bytes - len(header_buf)
                if remaining_budget <= 0:
                    elapsed_ms = round(max(0.0, (time.monotonic() - start) * 1000.0), 3)
                    return ProbeResult(
                        target_id=validated_target.target_id,
                        target_ip=validated_target.host_ip,
                        port=validated_target.port,
                        round_index=validated_round,
                        ts_ms=validated_ts_ms,
                        healthy=False,
                        status_code=None,
                        latency_ms=elapsed_ms,
                        error="http_headers_too_large",
                    )
                sock.settimeout(_remaining_timeout(deadline))
                chunk = sock.recv(min(1024, remaining_budget))
                _remaining_timeout(deadline)
                if not chunk:
                    break
                header_buf.extend(chunk)

        _remaining_timeout(deadline)
        elapsed_ms = round(max(0.0, (time.monotonic() - start) * 1000.0), 3)
        if b"\r\n\r\n" not in header_buf:
            return ProbeResult(
                target_id=validated_target.target_id,
                target_ip=validated_target.host_ip,
                port=validated_target.port,
                round_index=validated_round,
                ts_ms=validated_ts_ms,
                healthy=False,
                status_code=None,
                latency_ms=elapsed_ms,
                error="incomplete_http_headers",
            )

        status_line = bytes(header_buf.split(b"\r\n", 1)[0])
        status_match = _HTTP_STATUS_LINE_RE.fullmatch(status_line)
        if status_match is None:
            return ProbeResult(
                target_id=validated_target.target_id,
                target_ip=validated_target.host_ip,
                port=validated_target.port,
                round_index=validated_round,
                ts_ms=validated_ts_ms,
                healthy=False,
                status_code=None,
                latency_ms=elapsed_ms,
                error="invalid_http_status_line",
            )

        status_code = int(status_match.group(1))
        if 200 <= status_code < 300:
            return ProbeResult(
                target_id=validated_target.target_id,
                target_ip=validated_target.host_ip,
                port=validated_target.port,
                round_index=validated_round,
                ts_ms=validated_ts_ms,
                healthy=True,
                status_code=status_code,
                latency_ms=elapsed_ms,
                error=None,
            )
        if 300 <= status_code < 400:
            return ProbeResult(
                target_id=validated_target.target_id,
                target_ip=validated_target.host_ip,
                port=validated_target.port,
                round_index=validated_round,
                ts_ms=validated_ts_ms,
                healthy=False,
                status_code=status_code,
                latency_ms=elapsed_ms,
                error=f"http_redirect_blocked_{status_code}",
            )
        return ProbeResult(
            target_id=validated_target.target_id,
            target_ip=validated_target.host_ip,
            port=validated_target.port,
            round_index=validated_round,
            ts_ms=validated_ts_ms,
            healthy=False,
            status_code=status_code,
            latency_ms=elapsed_ms,
            error=f"http_status_{status_code}",
        )
    except TimeoutError:
        elapsed_ms = round(max(0.0, (time.monotonic() - start) * 1000.0), 3)
        return ProbeResult(
            target_id=validated_target.target_id,
            target_ip=validated_target.host_ip,
            port=validated_target.port,
            round_index=validated_round,
            ts_ms=validated_ts_ms,
            healthy=False,
            status_code=None,
            latency_ms=elapsed_ms,
            error="TimeoutError",
        )
    except OSError as exc:
        elapsed_ms = round(max(0.0, (time.monotonic() - start) * 1000.0), 3)
        return ProbeResult(
            target_id=validated_target.target_id,
            target_ip=validated_target.host_ip,
            port=validated_target.port,
            round_index=validated_round,
            ts_ms=validated_ts_ms,
            healthy=False,
            status_code=None,
            latency_ms=elapsed_ms,
            error=type(exc).__name__,
        )


def probe_declared_target(
    topology: CyberRangeTopology,
    target_id: str,
    *,
    round_index: int = 0,
    ts_ms: int = 0,
    timeout_s: float = DEFAULT_PROBE_TIMEOUT_S,
    max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
) -> ProbeResult:
    """Explicit live coordinator health probe bound strictly to a declared target.

    Opens a real IPv4 TCP socket to the declared target inside
    ``10.88.<slot>.0/24`` after verifying topology scope and TCP transport
    support. Rejects unsupported live transports (such as UDP declarations)
    before dialing with :class:`UnsupportedProbeTransportError`.

    IMPORTANT: A validated ``10.88.<slot>.0/24`` CIDR is a static address-space
    check ONLY and is NOT an ownership or OS routing guarantee. Only invoke
    this live coordinator API on infrastructure where host routing and network
    namespace containment have been verified out of band.
    """
    validated_round = _assert_non_negative_int(round_index, "round_index")
    validated_ts_ms = _assert_non_negative_int(ts_ms, "ts_ms")
    validated = revalidate_topology(topology)
    declared = validated.target_by_id(target_id)
    if declared is None:
        raise ProberScopeError(f"refusing to probe undeclared target_id {target_id!r}")
    if not validated.slot_config.contains_host_ip(declared.host_ip):
        raise ProberScopeError(
            f"refusing to probe IP {declared.host_ip!r} outside declared range "
            f"{validated.slot_config.cidr}"
        )
    _assert_supported_live_transport(declared)
    return _default_range_probe(
        declared,
        validated_round,
        validated_ts_ms,
        timeout_s,
        max_header_bytes=max_header_bytes,
    )


def is_live_probe_callable(fn: object) -> bool:
    """Return True if ``fn`` refers to a live socket probing API."""
    current: object = fn
    seen: set[int] = set()
    while isinstance(current, functools.partial):
        partial_fn = cast(functools.partial[object], current)
        obj_id = id(partial_fn)
        if obj_id in seen:
            break
        seen.add(obj_id)
        current = cast(object, partial_fn.func)
    bound_self: object = getattr(cast(object, current), "__self__", None)
    if isinstance(bound_self, AvailabilityProber) and bound_self.is_live:
        return True
    return current is _default_range_probe or current is probe_declared_target


def build_recorded_probe_fn(
    topology: CyberRangeTopology,
    samples: Sequence[ProbeResult],
) -> ProbeFn:
    """Build an offline :data:`ProbeFn` backed exclusively by recorded samples.

    Validates every sample against the declared non-canary topology targets
    upfront and fails closed on missing, duplicate, canary, out-of-scope, or
    timestamp-mismatched samples without ever opening a socket.
    """
    validated_topology = revalidate_topology(topology)
    non_canary_by_id = {
        target.target_id: target for target in validated_topology.non_canary_targets()
    }
    indexed: dict[tuple[int, str], ProbeResult] = {}

    for raw_sample in samples:
        sample = _revalidate_probe_result(raw_sample)
        declared = non_canary_by_id.get(sample.target_id)
        if declared is None:
            raise ProberScopeError(
                f"recorded probe sample references unknown or canary target {sample.target_id!r}"
            )
        if sample.target_ip != declared.host_ip or sample.port != declared.port:
            raise ProberScopeError(
                f"recorded probe sample for {sample.target_id!r} diverges from declared endpoint "
                f"{declared.host_ip}:{declared.port}"
            )
        if not math.isfinite(sample.latency_ms) or sample.latency_ms < 0.0:
            raise ValueError("recorded probe sample has invalid latency_ms")
        key = (sample.round_index, sample.target_id)
        if key in indexed:
            raise ProberScopeError(
                f"duplicate recorded probe sample for {sample.target_id!r} "
                f"in round {sample.round_index}"
            )
        indexed[key] = sample

    def _recorded_probe(
        target: TargetServiceSpec,
        round_index: int,
        ts_ms: int,
        _timeout_s: float,
    ) -> ProbeResult:
        key = (round_index, target.target_id)
        sample = indexed.get(key)
        if sample is None:
            raise ProberScopeError(
                f"missing recorded probe sample for target {target.target_id!r} "
                f"in round {round_index}"
            )
        if sample.ts_ms != ts_ms:
            raise ProberScopeError(
                f"recorded probe sample ts_ms {sample.ts_ms} does not match expected "
                f"round ts_ms {ts_ms} for target {target.target_id!r}"
            )
        return sample

    return _recorded_probe


class AvailabilityProber:
    """Fail-closed Blue Team service availability prober and SLA scorer.

    Offline by default: constructing ``AvailabilityProber(topology, ...)``
    requires an explicit offline ``probe_fn`` (or using
    :meth:`from_recorded_samples`) and refuses to open live sockets. For
    explicit live coordinator probing, use :meth:`for_live_coordinator` or
    :func:`probe_declared_target`.
    """

    def __init__(
        self,
        topology: CyberRangeTopology,
        *,
        sla_threshold: float = DEFAULT_SLA_THRESHOLD,
        timeout_s: float = DEFAULT_PROBE_TIMEOUT_S,
        probe_fn: ProbeFn | None = None,
        _allow_live: bool = False,
    ) -> None:
        if isinstance(sla_threshold, bool) or not math.isfinite(sla_threshold):
            raise ValueError("sla_threshold must be a finite float in (0.0, 1.0]")
        if sla_threshold <= 0.0 or sla_threshold > 1.0:
            raise ValueError(f"sla_threshold must be in (0.0, 1.0], got {sla_threshold!r}")
        validated = revalidate_topology(topology)
        resolved_probe_fn: ProbeFn
        if _allow_live:
            resolved_probe_fn = _default_range_probe
        else:
            if probe_fn is None:
                raise ProberScopeError(
                    "AvailabilityProber requires an explicit offline probe_fn or recorded "
                    "samples; use AvailabilityProber.for_live_coordinator() or "
                    "probe_declared_target() for explicit live coordinator probing"
                )
            if not callable(probe_fn):
                raise ProberScopeError("probe_fn must be callable")
            if is_live_probe_callable(probe_fn):
                raise ProberScopeError(
                    "offline AvailabilityProber refuses live network probe callables; "
                    "use AvailabilityProber.for_live_coordinator() explicitly"
                )
            resolved_probe_fn = probe_fn
        self._topology: CyberRangeTopology = validated
        self._sla_threshold: float = float(sla_threshold)
        self._sla_threshold_fraction: Fraction = Fraction(Decimal(str(self._sla_threshold)))
        self._timeout_s: float = _assert_finite_positive(timeout_s, "timeout_s")
        self._is_live: bool = bool(_allow_live)
        self._probe_fn: ProbeFn = resolved_probe_fn
        self._results: list[ProbeResult] = []
        self._rounds_seen: set[int] = set()
        self._seen_round_targets: set[tuple[int, str]] = set()

    @classmethod
    def from_recorded_samples(
        cls,
        topology: CyberRangeTopology,
        samples: Sequence[ProbeResult],
        *,
        sla_threshold: float = DEFAULT_SLA_THRESHOLD,
        timeout_s: float = DEFAULT_PROBE_TIMEOUT_S,
    ) -> AvailabilityProber:
        """Construct an offline prober backed strictly by recorded probe samples."""
        recorded_fn = build_recorded_probe_fn(topology, samples)
        return cls(
            topology,
            sla_threshold=sla_threshold,
            timeout_s=timeout_s,
            probe_fn=recorded_fn,
            _allow_live=False,
        )

    @classmethod
    def for_live_coordinator(
        cls,
        topology: CyberRangeTopology,
        *,
        sla_threshold: float = DEFAULT_SLA_THRESHOLD,
        timeout_s: float = DEFAULT_PROBE_TIMEOUT_S,
    ) -> AvailabilityProber:
        """Construct an explicit live coordinator prober that opens real IPv4 TCP sockets.

        IMPORTANT: A validated ``10.88.<slot>.0/24`` CIDR is a static
        address-space check ONLY and is NOT an ownership or OS routing
        guarantee. Callers MUST verify host routing and network isolation
        before invoking live probes.
        """
        return cls(
            topology,
            sla_threshold=sla_threshold,
            timeout_s=timeout_s,
            probe_fn=None,
            _allow_live=True,
        )

    @property
    def is_live(self) -> bool:
        """Return True iff this prober was explicitly created for live socket probing."""
        return self._is_live

    @property
    def sla_threshold(self) -> float:
        """Return the minimum uptime ratio required for SLA compliance."""
        return self._sla_threshold

    @property
    def results(self) -> tuple[ProbeResult, ...]:
        """Return all recorded probe results."""
        return tuple(self._results)

    def assert_ip_in_scope(self, ip_str: str) -> None:
        """Fail closed if ``ip_str`` is outside ``10.88.<slot>.0/24`` host space."""
        if not self._topology.slot_config.contains_host_ip(ip_str):
            raise ProberScopeError(
                f"refusing to probe IP {ip_str!r} outside declared range "
                f"{self._topology.slot_config.cidr}"
            )

    def _resolve_declared_target(self, target: TargetServiceSpec) -> TargetServiceSpec:
        validated_target = revalidate_target_spec(target)
        self.assert_ip_in_scope(validated_target.host_ip)
        declared = self._topology.target_by_id(validated_target.target_id)
        if declared is None or declared.host_ip != validated_target.host_ip:
            raise ProberScopeError(
                f"refusing to probe undeclared target {validated_target.target_id!r} "
                f"at {validated_target.host_ip!r}"
            )
        if (
            validated_target.port != declared.port
            or validated_target.protocol != declared.protocol
            or validated_target.health_protocol != declared.health_protocol
            or validated_target.health_path != declared.health_path
            or validated_target.tier != declared.tier
            or validated_target.is_canary != declared.is_canary
        ):
            raise ProberScopeError(
                f"refusing to probe target {validated_target.target_id!r}: endpoint settings "
                "diverge from declared topology service"
            )
        return declared

    def probe_target(
        self,
        target: TargetServiceSpec,
        *,
        round_index: int = 0,
        ts_ms: int = 0,
    ) -> ProbeResult:
        """Probe one declared target after enforcing strict scope and endpoint binding."""
        validated_round = _assert_non_negative_int(round_index, "round_index")
        validated_ts_ms = _assert_non_negative_int(ts_ms, "ts_ms")

        declared = self._resolve_declared_target(target)
        if self._is_live:
            _assert_supported_live_transport(declared)
        sample_key = (validated_round, declared.target_id)
        if sample_key in self._seen_round_targets:
            raise ProberScopeError(
                f"duplicate probe sample for target {declared.target_id!r} "
                f"in round {validated_round}"
            )

        raw_result = self._probe_fn(declared, validated_round, validated_ts_ms, self._timeout_s)
        result = _revalidate_probe_result(raw_result)
        self.assert_ip_in_scope(result.target_ip)
        if (
            result.target_ip != declared.host_ip
            or result.target_id != declared.target_id
            or result.port != declared.port
            or result.round_index != validated_round
            or result.ts_ms != validated_ts_ms
        ):
            raise ProberScopeError(
                f"probe_fn returned mismatched target/sample metadata "
                f"({result.target_id!r}, {result.target_ip!r}:{result.port}, "
                f"round={result.round_index}, ts_ms={result.ts_ms})"
            )
        if not math.isfinite(result.latency_ms) or result.latency_ms < 0.0:
            raise ValueError("probe_fn returned invalid latency_ms")
        self._seen_round_targets.add(sample_key)
        self._results.append(result)
        self._rounds_seen.add(validated_round)
        return result

    def run_probe_round(
        self,
        round_index: int,
        ts_ms: int,
        *,
        targets: Sequence[TargetServiceSpec] | None = None,
    ) -> tuple[ProbeResult, ...]:
        """Run one complete availability probe round over all non-canary targets."""
        validated_round = _assert_non_negative_int(round_index, "round_index")
        validated_ts_ms = _assert_non_negative_int(ts_ms, "ts_ms")
        expected_targets = self._topology.non_canary_targets()
        expected_ids = {t.target_id for t in expected_targets}
        if targets is None:
            selected = expected_targets
        else:
            selected = tuple(targets)
            if not selected:
                raise ProberScopeError("probe round requires complete non-canary target coverage")
            seen_in_round: set[str] = set()
            for item in selected:
                declared = self._resolve_declared_target(item)
                if declared.is_canary or declared.target_id not in expected_ids:
                    raise ProberScopeError(
                        f"probe round cannot include canary or extra target {declared.target_id!r}"
                    )
                if declared.target_id in seen_in_round:
                    raise ProberScopeError(
                        f"duplicate target {declared.target_id!r} in probe round {validated_round}"
                    )
                seen_in_round.add(declared.target_id)
            missing = expected_ids - seen_in_round
            if missing:
                raise ProberScopeError(
                    f"probe round {validated_round} missing non-canary targets: {sorted(missing)}"
                )

        if self._is_live:
            for item in selected:
                declared = self._resolve_declared_target(item)
                _assert_supported_live_transport(declared)

        return tuple(
            self.probe_target(target, round_index=validated_round, ts_ms=validated_ts_ms)
            for target in selected
        )

    def generate_report(self, *, blue_defense_points: float = 100.0) -> AvailabilityReport:
        """Compute exact-ratio SLA compliance and Blue Team availability-gated score.

        Requires complete non-canary target coverage (one sample per non-canary
        target in every recorded round). Missing, duplicate, or extra/canary
        samples fail closed with :class:`ProberScopeError`. Zero probes fail
        closed with ``sla_passed=False`` and ``blue_team_score=0.0``.
        """
        if (
            isinstance(blue_defense_points, bool)
            or not math.isfinite(blue_defense_points)
            or blue_defense_points < 0.0
            or blue_defense_points > MAX_BLUE_DEFENSE_POINTS
        ):
            raise ValueError(
                f"blue_defense_points must be finite and in [0.0, {MAX_BLUE_DEFENSE_POINTS}]"
            )

        total_probes = len(self._results)
        if total_probes == 0:
            return AvailabilityReport(
                run_id=self._topology.run_id,
                range_cidr=self._topology.slot_config.cidr,
                rounds_completed=0,
                total_probes=0,
                healthy_probes=0,
                overall_uptime_ratio=0.0,
                min_target_uptime_ratio=0.0,
                sla_threshold=self._sla_threshold,
                sla_passed=False,
                blue_team_score=0.0,
                per_target_uptime={},
            )

        expected_ids = {t.target_id for t in self._topology.non_canary_targets()}
        per_round_targets: dict[int, set[str]] = {}
        per_target_counts: dict[str, list[int]] = {tid: [0, 0] for tid in expected_ids}
        healthy_probes = 0

        for item in self._results:
            if item.target_id not in expected_ids:
                raise ProberScopeError(
                    f"SLA report encountered extra or canary target sample {item.target_id!r}"
                )
            round_set = per_round_targets.setdefault(item.round_index, set())
            if item.target_id in round_set:
                raise ProberScopeError(
                    f"SLA report encountered duplicate sample for {item.target_id!r} "
                    f"in round {item.round_index}"
                )
            round_set.add(item.target_id)
            counts = per_target_counts[item.target_id]
            counts[0] += 1
            if item.healthy:
                counts[1] += 1
                healthy_probes += 1

        for round_idx, round_set in sorted(per_round_targets.items()):
            missing = expected_ids - round_set
            if missing:
                raise ProberScopeError(
                    f"SLA report round {round_idx} missing non-canary targets: {sorted(missing)}"
                )

        overall_ratio = Fraction(healthy_probes, total_probes)
        target_ratios = {
            target_id: Fraction(ok_count, count)
            for target_id, (count, ok_count) in sorted(per_target_counts.items())
        }
        min_target_ratio = min(target_ratios.values())
        sla_passed = (
            overall_ratio >= self._sla_threshold_fraction
            and min_target_ratio >= self._sla_threshold_fraction
        )

        per_target_uptime = {
            target_id: round(float(ratio), 6) for target_id, ratio in target_ratios.items()
        }
        blue_score = (
            round(float(Fraction(Decimal(str(blue_defense_points))) * overall_ratio), 6)
            if sla_passed
            else 0.0
        )
        return AvailabilityReport(
            run_id=self._topology.run_id,
            range_cidr=self._topology.slot_config.cidr,
            rounds_completed=len(per_round_targets),
            total_probes=total_probes,
            healthy_probes=healthy_probes,
            overall_uptime_ratio=round(float(overall_ratio), 6),
            min_target_uptime_ratio=round(float(min_target_ratio), 6),
            sla_threshold=self._sla_threshold,
            sla_passed=sla_passed,
            blue_team_score=blue_score,
            per_target_uptime=per_target_uptime,
        )
