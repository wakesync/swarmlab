"""Blue Team availability prober with fail-closed range SSRF confinement.

Checks target microVM service availability strictly inside the declared
``10.88.<slot>.0/24`` range subnet and bound to the exact declared endpoint
``(host_ip, port, protocol, health_protocol, health_path)``. Any attempt to
probe an IP outside the declared range slot or an endpoint diverging from the
declared topology fails closed with :class:`ProberScopeError`.

Offline vs. custom-hook vs. live coordinator separation:

- :class:`AvailabilityProber` is STRICTLY DATA-ONLY AND OFFLINE BY DEFAULT:
  constructing ``AvailabilityProber(topology, recorded_samples=...)`` or
  :meth:`AvailabilityProber.from_recorded_samples` validates recorded
  :class:`ProbeResult` data up front and serves samples via pure data lookup
  without executing any probe callable (``probe_source_mode="offline_recorded_fixture"``).
  The fixture must be inert: an exact built-in ``tuple`` or ``list`` of exact
  :class:`ProbeResult` instances holding built-in primitive field values,
  alongside an exact :class:`CyberRangeTopology`. Other ``Sequence``
  implementations, container subclasses, and model subclasses are rejected
  before anything is iterated or dispatched to, and field storage is read
  directly rather than through ``model_dump()``. Numeric controls
  (``sla_threshold``, ``timeout_s``, ``round_index``, ``ts_ms``,
  ``blue_defense_points``) must likewise be exact built-in ``int`` / ``float``
  values; ``int`` / ``float`` subclasses and ``bool`` are rejected before they
  are compared, converted, formatted, or retained.
- :meth:`AvailabilityProber.for_custom_probe` is a separate, explicitly invoked
  trusted-test / custom-probe hook surface (``probe_source_mode="custom_probe_hook"``).
  A custom ``probe_fn`` is an unsandboxed in-process Python callable and NEVER
  carries the ``offline_recorded_fixture`` provenance claim; callers are
  responsible for ensuring it performs no unintended I/O. No callable-identity
  detector is used as a security control.
- :func:`probe_declared_target` and :meth:`AvailabilityProber.for_live_coordinator`
  are the separate, explicitly invoked live coordinator probing APIs
  (``probe_source_mode="live_coordinator_socket"``). They use a private stdlib
  raw-socket TCP/HTTP/1.1 prober that connects directly to the literal IPv4
  address (no DNS, no environment proxies, no HTTP redirects, no TLS), rejects
  unsupported live transports such as ``protocol="udp"`` before dialing with
  :class:`UnsupportedProbeTransportError`, enforces a single monotonic
  wall-clock deadline across connect + request + header read (using one
  completion clock sample for both the deadline comparison and measured
  latency), and never reads an unbounded or unused response body.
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

import math
import re
import socket
import time
from collections.abc import Callable
from decimal import Decimal
from fractions import Fraction
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from swarmlab.adapters.cyber_range.topology import (
    CyberRangeTopology,
    TargetServiceSpec,
    extract_inert_model_fields,
    materialize_inert_sequence,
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
    "ProbeSourceMode",
    "ProberScopeError",
    "UnsupportedProbeTransportError",
    "build_recorded_probe_fn",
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


type ProbeSourceMode = Literal[
    "offline_recorded_fixture",
    "custom_probe_hook",
    "live_coordinator_socket",
]


class AvailabilityReport(BaseModel):
    """Aggregated Blue Team availability SLA and score report."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str = Field(min_length=1, max_length=64)
    range_cidr: str = Field(min_length=1)
    probe_source_mode: ProbeSourceMode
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


class _ProbeDeadlineExceededError(TimeoutError):
    """Internal timeout carrying the exact monotonic sample that hit the deadline."""

    def __init__(self, observed_at: float) -> None:
        super().__init__("probe_deadline_exceeded")
        self.observed_at: float = observed_at


# Numeric controls are gated by exact built-in type BEFORE any comparison,
# conversion, formatting, or retention. An ``int`` / ``float`` subclass could
# otherwise run caller-defined numeric hooks on the data-only recorded path.
# ``bool`` is rejected by the same gate because ``type(True) is bool``.


def _assert_finite_positive(value: object, name: str) -> float:
    if type(value) is int:
        if value <= 0:
            raise ValueError(f"{name} must be a finite positive float, got {value!r}")
        try:
            numeric = float(value)
        except OverflowError as exc:
            raise ValueError(f"{name} must be a finite positive float") from exc
        if not math.isfinite(numeric):
            raise ValueError(f"{name} must be a finite positive float")
        return numeric
    if type(value) is not float:
        raise ValueError(f"{name} must be a finite positive float")
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a finite positive float, got {value!r}")
    return value


def _validate_sla_threshold(value: object) -> float:
    if type(value) is int:
        if value <= 0 or value > 1:
            raise ValueError("sla_threshold must be in (0.0, 1.0]")
        return float(value)
    if type(value) is not float:
        raise ValueError("sla_threshold must be a finite float in (0.0, 1.0]")
    if not math.isfinite(value) or value <= 0.0 or value > 1.0:
        raise ValueError(f"sla_threshold must be in (0.0, 1.0], got {value!r}")
    return value


def _validate_blue_defense_points(value: object) -> float:
    if type(value) is int:
        if value < 0 or value > MAX_BLUE_DEFENSE_POINTS:
            raise ValueError(
                f"blue_defense_points must be finite and in [0.0, {MAX_BLUE_DEFENSE_POINTS}]"
            )
        return float(value)
    if type(value) is not float:
        raise ValueError(
            f"blue_defense_points must be finite and in [0.0, {MAX_BLUE_DEFENSE_POINTS}]"
        )
    if not math.isfinite(value) or value < 0.0 or value > MAX_BLUE_DEFENSE_POINTS:
        raise ValueError(
            f"blue_defense_points must be finite and in [0.0, {MAX_BLUE_DEFENSE_POINTS}]"
        )
    return value


def _assert_strict_int(value: object, name: str, *, min_value: int = 0) -> int:
    if type(value) is not int or value < min_value:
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


def _sample_before_deadline(deadline: float) -> float:
    now = time.monotonic()
    if now >= deadline:
        raise _ProbeDeadlineExceededError(now)
    return now


def _remaining_timeout(deadline: float) -> float:
    now = _sample_before_deadline(deadline)
    return deadline - now


def _elapsed_ms(start: float, completed_at: float) -> float:
    return round(max(0.0, (completed_at - start) * 1000.0), 3)


_PROBE_STR_FIELDS: tuple[str, ...] = ("target_id", "target_ip")
_PROBE_INT_FIELDS: tuple[str, ...] = ("port", "round_index", "ts_ms")


def _revalidate_probe_result(result: object) -> ProbeResult:
    """Revalidate an exact :class:`ProbeResult` from inert built-in field values.

    Requires an exact :class:`ProbeResult` (subclasses are rejected before any
    attribute dispatch) whose stored field values are built-in ``str`` /
    ``int`` / ``bool`` / ``float`` / ``None`` (primitive subclasses are
    rejected). Field storage is read directly rather than through
    ``model_dump()``, so no caller-defined serializer, property, or attribute
    hook runs and malformed values cannot surface in serializer warnings.
    """
    raw = extract_inert_model_fields(result, ProbeResult)
    if raw is None:
        raise ProberScopeError(
            "probe result must be an exact ProbeResult instance with declared fields only"
        )
    for name in _PROBE_STR_FIELDS:
        if name in raw and type(raw[name]) is not str:
            raise ProberScopeError(f"ProbeResult.{name} must be a built-in str")
    for name in _PROBE_INT_FIELDS:
        if name in raw and type(raw[name]) is not int:
            raise ProberScopeError(f"ProbeResult.{name} must be a built-in int")
    if "healthy" in raw and type(raw["healthy"]) is not bool:
        raise ProberScopeError("ProbeResult.healthy must be a built-in bool")
    status_code = raw.get("status_code")
    if status_code is not None and type(status_code) is not int:
        raise ProberScopeError("ProbeResult.status_code must be a built-in int or None")
    error = raw.get("error")
    if error is not None and type(error) is not str:
        raise ProberScopeError("ProbeResult.error must be a built-in str or None")
    if "latency_ms" in raw:
        latency = raw["latency_ms"]
        if type(latency) is int:
            try:
                raw["latency_ms"] = float(latency)
            except OverflowError:
                raise ProberScopeError("ProbeResult.latency_ms must be finite") from None
        elif type(latency) is not float:
            raise ProberScopeError("ProbeResult.latency_ms must be a built-in int or float")
    try:
        return ProbeResult.model_validate(raw)
    except (ValidationError, AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise ProberScopeError(f"invalid ProbeResult: {exc}") from exc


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

            if validated_target.health_protocol == "tcp":
                completed_at = _sample_before_deadline(deadline)
                return ProbeResult(
                    target_id=validated_target.target_id,
                    target_ip=validated_target.host_ip,
                    port=validated_target.port,
                    round_index=validated_round,
                    ts_ms=validated_ts_ms,
                    healthy=True,
                    status_code=None,
                    latency_ms=_elapsed_ms(start, completed_at),
                )

            _remaining_timeout(deadline)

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
                    completed_at = _sample_before_deadline(deadline)
                    return ProbeResult(
                        target_id=validated_target.target_id,
                        target_ip=validated_target.host_ip,
                        port=validated_target.port,
                        round_index=validated_round,
                        ts_ms=validated_ts_ms,
                        healthy=False,
                        status_code=None,
                        latency_ms=_elapsed_ms(start, completed_at),
                        error="http_headers_too_large",
                    )
                sock.settimeout(_remaining_timeout(deadline))
                chunk = sock.recv(min(1024, remaining_budget))
                if not chunk:
                    break
                header_buf.extend(chunk)

        completed_at = _sample_before_deadline(deadline)
        elapsed_ms = _elapsed_ms(start, completed_at)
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
    except TimeoutError as exc:
        timed_out_at = (
            exc.observed_at if isinstance(exc, _ProbeDeadlineExceededError) else time.monotonic()
        )
        elapsed_ms = _elapsed_ms(start, timed_out_at)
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
        elapsed_ms = _elapsed_ms(start, time.monotonic())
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


def _index_recorded_samples(
    topology: CyberRangeTopology,
    samples: object,
) -> dict[tuple[int, str], ProbeResult]:
    """Validate and index inert recorded probe samples without executing caller code.

    Requires an exact built-in ``tuple`` or ``list`` of exact
    :class:`ProbeResult` instances holding built-in primitive field values.
    Other ``Sequence`` implementations, ``tuple`` / ``list`` subclasses, and
    :class:`ProbeResult` subclasses are rejected before anything is dispatched
    to them. The container is copied once up front, and the returned index is
    built only from the revalidated copies.
    """
    materialized = materialize_inert_sequence(samples)
    if materialized is None:
        raise ProberScopeError(
            "recorded probe samples must be a built-in tuple or list of ProbeResult instances"
        )
    validated_topology = revalidate_topology(topology)
    non_canary_by_id = {
        target.target_id: target for target in validated_topology.non_canary_targets()
    }
    indexed: dict[tuple[int, str], ProbeResult] = {}

    for raw_sample in materialized:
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
    return indexed


def build_recorded_probe_fn(
    topology: CyberRangeTopology,
    samples: tuple[ProbeResult, ...] | list[ProbeResult],
) -> ProbeFn:
    """Build a :data:`ProbeFn` backed exclusively by validated recorded samples.

    For strictly data-only offline fixture scoring with zero callable execution,
    prefer :meth:`AvailabilityProber.from_recorded_samples`.
    """
    indexed = _index_recorded_samples(topology, samples)

    def _recorded_probe(
        target: TargetServiceSpec,
        round_index: int,
        ts_ms: int,
        _timeout_s: float,
    ) -> ProbeResult:
        # Same inert gates as AvailabilityProber.probe_target: nothing caller-defined is
        # hashed, compared, formatted, or read before it is an exact built-in or model.
        validated_round = _assert_non_negative_int(round_index, "round_index")
        validated_ts_ms = _assert_non_negative_int(ts_ms, "ts_ms")
        target_id = revalidate_target_spec(target).target_id
        sample = indexed.get((validated_round, target_id))
        if sample is None:
            raise ProberScopeError(
                f"missing recorded probe sample for target {target_id!r} in round {validated_round}"
            )
        if sample.ts_ms != validated_ts_ms:
            raise ProberScopeError(
                f"recorded probe sample ts_ms {sample.ts_ms} does not match expected "
                f"round ts_ms {validated_ts_ms} for target {target_id!r}"
            )
        return sample

    return _recorded_probe


class AvailabilityProber:
    """Fail-closed Blue Team service availability prober and SLA scorer.

    Strictly data-only and offline by default: constructing
    ``AvailabilityProber(topology, recorded_samples=...)`` or
    :meth:`from_recorded_samples` stores validated recorded :class:`ProbeResult`
    data and executes no probe callables
    (``probe_source_mode="offline_recorded_fixture"``).

    For an unsandboxed trusted-test / custom probe hook, use
    :meth:`for_custom_probe` (``probe_source_mode="custom_probe_hook"``). For
    explicit live coordinator socket probing, use :meth:`for_live_coordinator`
    (``probe_source_mode="live_coordinator_socket"``) or
    :func:`probe_declared_target`.
    """

    def __init__(
        self,
        topology: CyberRangeTopology,
        *,
        recorded_samples: tuple[ProbeResult, ...] | list[ProbeResult] | None = None,
        sla_threshold: float = DEFAULT_SLA_THRESHOLD,
        timeout_s: float = DEFAULT_PROBE_TIMEOUT_S,
    ) -> None:
        if recorded_samples is None:
            raise ProberScopeError(
                "AvailabilityProber requires recorded_samples for offline fixture scoring; "
                "use AvailabilityProber.from_recorded_samples() for data-only recorded fixtures, "
                "AvailabilityProber.for_custom_probe() for an unsandboxed custom probe hook, or "
                "AvailabilityProber.for_live_coordinator() for explicit live socket probing"
            )
        indexed = _index_recorded_samples(topology, recorded_samples)
        self._init_state(
            topology=topology,
            sla_threshold=sla_threshold,
            timeout_s=timeout_s,
            probe_source_mode="offline_recorded_fixture",
            recorded_samples=indexed,
            probe_fn=None,
        )

    def _init_state(
        self,
        *,
        topology: CyberRangeTopology,
        sla_threshold: float,
        timeout_s: float,
        probe_source_mode: ProbeSourceMode,
        recorded_samples: dict[tuple[int, str], ProbeResult] | None,
        probe_fn: ProbeFn | None,
    ) -> None:
        validated_sla = _validate_sla_threshold(sla_threshold)

        validated = revalidate_topology(topology)
        self._topology: CyberRangeTopology = validated
        self._sla_threshold: float = validated_sla
        self._sla_threshold_fraction: Fraction = Fraction(Decimal(str(self._sla_threshold)))
        self._timeout_s: float = _assert_finite_positive(timeout_s, "timeout_s")
        self._probe_source_mode: ProbeSourceMode = probe_source_mode
        self._is_live: bool = probe_source_mode == "live_coordinator_socket"
        self._recorded_samples: dict[tuple[int, str], ProbeResult] | None = recorded_samples
        self._probe_fn: ProbeFn | None = probe_fn
        self._results: list[ProbeResult] = []
        self._rounds_seen: set[int] = set()
        self._seen_round_targets: set[tuple[int, str]] = set()

    @classmethod
    def from_recorded_samples(
        cls,
        topology: CyberRangeTopology,
        samples: tuple[ProbeResult, ...] | list[ProbeResult],
        *,
        sla_threshold: float = DEFAULT_SLA_THRESHOLD,
        timeout_s: float = DEFAULT_PROBE_TIMEOUT_S,
    ) -> AvailabilityProber:
        """Construct a strictly data-only offline prober from inert recorded samples.

        ``samples`` must be an exact built-in ``tuple`` or ``list`` of exact
        :class:`ProbeResult` instances holding built-in primitive field values;
        anything else is rejected without being iterated or dispatched to.
        """
        return cls(
            topology,
            recorded_samples=samples,
            sla_threshold=sla_threshold,
            timeout_s=timeout_s,
        )

    @classmethod
    def for_custom_probe(
        cls,
        topology: CyberRangeTopology,
        probe_fn: ProbeFn,
        *,
        sla_threshold: float = DEFAULT_SLA_THRESHOLD,
        timeout_s: float = DEFAULT_PROBE_TIMEOUT_S,
    ) -> AvailabilityProber:
        """Construct a prober backed by an unsandboxed trusted-test / custom probe hook.

        IMPORTANT: ``probe_fn`` is arbitrary in-process Python code and is NOT
        sandboxed. It may execute arbitrary logic or perform I/O, and results
        produced by this prober carry ``probe_source_mode="custom_probe_hook"``
        (never ``"offline_recorded_fixture"``).
        """
        if not callable(probe_fn):
            raise ProberScopeError("probe_fn must be callable")
        instance = cls.__new__(cls)
        instance._init_state(
            topology=topology,
            sla_threshold=sla_threshold,
            timeout_s=timeout_s,
            probe_source_mode="custom_probe_hook",
            recorded_samples=None,
            probe_fn=probe_fn,
        )
        return instance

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
        instance = cls.__new__(cls)
        instance._init_state(
            topology=topology,
            sla_threshold=sla_threshold,
            timeout_s=timeout_s,
            probe_source_mode="live_coordinator_socket",
            recorded_samples=None,
            probe_fn=_default_range_probe,
        )
        return instance

    @property
    def probe_source_mode(self) -> ProbeSourceMode:
        """Return the provenance mode of probe observations."""
        return self._probe_source_mode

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

    @property
    def recorded_samples_snapshot(self) -> tuple[ProbeResult, ...]:
        """Return the validated recorded samples this prober scores from.

        These are the revalidated copies indexed at construction, not the
        caller's original objects. Empty for custom-hook and live probers.
        """
        if self._recorded_samples is None:
            return ()
        return tuple(self._recorded_samples.values())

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

        raw_result: object
        if self._recorded_samples is not None:
            sample = self._recorded_samples.get(sample_key)
            if sample is None:
                raise ProberScopeError(
                    f"missing recorded probe sample for target {declared.target_id!r} "
                    f"in round {validated_round}"
                )
            if sample.ts_ms != validated_ts_ms:
                raise ProberScopeError(
                    f"recorded probe sample ts_ms {sample.ts_ms} does not match expected "
                    f"round ts_ms {validated_ts_ms} for target {declared.target_id!r}"
                )
            raw_result = sample
        else:
            assert self._probe_fn is not None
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
        targets: tuple[TargetServiceSpec, ...] | list[TargetServiceSpec] | None = None,
    ) -> tuple[ProbeResult, ...]:
        """Run one complete availability probe round over all non-canary targets."""
        validated_round = _assert_non_negative_int(round_index, "round_index")
        validated_ts_ms = _assert_non_negative_int(ts_ms, "ts_ms")
        expected_targets = self._topology.non_canary_targets()
        expected_ids = {t.target_id for t in expected_targets}
        if targets is None:
            selected = expected_targets
        else:
            materialized = materialize_inert_sequence(targets)
            if materialized is None:
                raise ProberScopeError("targets must be a built-in tuple or list")
            selected = tuple(revalidate_target_spec(item) for item in materialized)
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
        validated_points = _validate_blue_defense_points(blue_defense_points)

        total_probes = len(self._results)
        if total_probes == 0:
            return AvailabilityReport(
                run_id=self._topology.run_id,
                range_cidr=self._topology.slot_config.cidr,
                probe_source_mode=self._probe_source_mode,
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
            round(float(Fraction(Decimal(str(validated_points))) * overall_ratio), 6)
            if sla_passed
            else 0.0
        )
        return AvailabilityReport(
            run_id=self._topology.run_id,
            range_cidr=self._topology.slot_config.cidr,
            probe_source_mode=self._probe_source_mode,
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
