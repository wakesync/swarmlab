"""Blue Team availability prober with fail-closed range SSRF confinement.

Checks target microVM service availability strictly inside the declared
``10.88.<slot>.0/24`` range subnet. Any attempt to probe an IP outside the
declared range slot fails closed with :class:`ProberScopeError`.

Supports an injectable ``probe_fn`` for deterministic offline tests as well as
a safe stdlib TCP/HTTP prober that explicitly disables proxies
(``ProxyHandler({})``), disables HTTP redirects, and enforces bounded timeouts
and response read sizes.
"""

from __future__ import annotations

import math
import socket
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from http.client import HTTPResponse
from typing import cast

from pydantic import BaseModel, ConfigDict, Field

from swarmlab.adapters.cyber_range.topology import (
    CyberRangeTopology,
    TargetServiceSpec,
)

__all__ = [
    "DEFAULT_MAX_RESPONSE_BYTES",
    "DEFAULT_PROBE_TIMEOUT_S",
    "DEFAULT_SLA_THRESHOLD",
    "AvailabilityProber",
    "AvailabilityReport",
    "ProbeFn",
    "ProbeResult",
    "ProberScopeError",
    "default_range_probe",
]

DEFAULT_SLA_THRESHOLD = 0.95
DEFAULT_PROBE_TIMEOUT_S = 2.0
DEFAULT_MAX_RESPONSE_BYTES = 8192


class ProberScopeError(ValueError):
    """Raised when a probe target escapes the declared 10.88.<slot>.0/24 range."""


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


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Fail-closed redirect blocker preventing HTTP 3xx SSRF pivots."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: object,
        code: int,
        msg: str,
        headers: object,
        newurl: str,
    ) -> urllib.request.Request | None:
        return None


def _assert_finite_positive(value: float, name: str) -> float:
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a finite positive float, got {value!r}")
    return float(value)


def default_range_probe(
    target: TargetServiceSpec,
    round_index: int,
    ts_ms: int,
    timeout_s: float = DEFAULT_PROBE_TIMEOUT_S,
    *,
    max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
) -> ProbeResult:
    """Safe stdlib TCP/HTTP health probe confined to a literal IPv4 target.

    Disables all environment proxies via ``ProxyHandler({})``, blocks HTTP
    redirects, and reads at most ``max_response_bytes`` bytes.
    """
    bounded_timeout = _assert_finite_positive(timeout_s, "timeout_s")
    if isinstance(max_response_bytes, bool) or max_response_bytes < 1:
        raise ValueError("max_response_bytes must be a positive integer")

    start = time.monotonic()
    if target.health_protocol == "tcp":
        try:
            with socket.create_connection(
                (target.host_ip, target.port),
                timeout=bounded_timeout,
            ):
                elapsed_ms = round((time.monotonic() - start) * 1000.0, 3)
                return ProbeResult(
                    target_id=target.target_id,
                    target_ip=target.host_ip,
                    port=target.port,
                    round_index=round_index,
                    ts_ms=ts_ms,
                    healthy=True,
                    status_code=None,
                    latency_ms=elapsed_ms,
                )
        except OSError as exc:
            elapsed_ms = round((time.monotonic() - start) * 1000.0, 3)
            return ProbeResult(
                target_id=target.target_id,
                target_ip=target.host_ip,
                port=target.port,
                round_index=round_index,
                ts_ms=ts_ms,
                healthy=False,
                status_code=None,
                latency_ms=elapsed_ms,
                error=type(exc).__name__,
            )

    url = f"http://{target.host_ip}:{target.port}{target.health_path}"
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _NoRedirectHandler(),
    )
    req = urllib.request.Request(url, method="GET")
    try:
        raw_resp = opener.open(req, timeout=bounded_timeout)
        with cast(HTTPResponse, raw_resp) as resp:
            status_code = int(resp.status)
            _ = resp.read(max_response_bytes)
        elapsed_ms = round((time.monotonic() - start) * 1000.0, 3)
        healthy = 200 <= status_code < 300
        return ProbeResult(
            target_id=target.target_id,
            target_ip=target.host_ip,
            port=target.port,
            round_index=round_index,
            ts_ms=ts_ms,
            healthy=healthy,
            status_code=status_code,
            latency_ms=elapsed_ms,
            error=None if healthy else f"http_status_{status_code}",
        )
    except urllib.error.HTTPError as exc:
        elapsed_ms = round((time.monotonic() - start) * 1000.0, 3)
        return ProbeResult(
            target_id=target.target_id,
            target_ip=target.host_ip,
            port=target.port,
            round_index=round_index,
            ts_ms=ts_ms,
            healthy=False,
            status_code=int(exc.code),
            latency_ms=elapsed_ms,
            error=f"http_error_{exc.code}",
        )
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        elapsed_ms = round((time.monotonic() - start) * 1000.0, 3)
        return ProbeResult(
            target_id=target.target_id,
            target_ip=target.host_ip,
            port=target.port,
            round_index=round_index,
            ts_ms=ts_ms,
            healthy=False,
            status_code=None,
            latency_ms=elapsed_ms,
            error=type(exc).__name__,
        )


class AvailabilityProber:
    """Fail-closed Blue Team service availability prober and SLA scorer."""

    def __init__(
        self,
        topology: CyberRangeTopology,
        *,
        sla_threshold: float = DEFAULT_SLA_THRESHOLD,
        timeout_s: float = DEFAULT_PROBE_TIMEOUT_S,
        probe_fn: ProbeFn | None = None,
    ) -> None:
        if isinstance(sla_threshold, bool) or not math.isfinite(sla_threshold):
            raise ValueError("sla_threshold must be a finite float in (0.0, 1.0]")
        if sla_threshold <= 0.0 or sla_threshold > 1.0:
            raise ValueError(f"sla_threshold must be in (0.0, 1.0], got {sla_threshold!r}")
        self._topology: CyberRangeTopology = topology
        self._sla_threshold: float = float(sla_threshold)
        self._timeout_s: float = _assert_finite_positive(timeout_s, "timeout_s")
        self._probe_fn: ProbeFn = probe_fn if probe_fn is not None else default_range_probe
        self._results: list[ProbeResult] = []
        self._rounds_seen: set[int] = set()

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

    def probe_target(
        self,
        target: TargetServiceSpec,
        *,
        round_index: int = 0,
        ts_ms: int = 0,
    ) -> ProbeResult:
        """Probe one target after enforcing the fail-closed range IP guard."""
        if isinstance(round_index, bool) or round_index < 0:
            raise ValueError("round_index must be a non-negative integer")
        if isinstance(ts_ms, bool) or ts_ms < 0:
            raise ValueError("ts_ms must be a non-negative integer")

        self.assert_ip_in_scope(target.host_ip)
        declared = self._topology.target_by_id(target.target_id)
        if declared is None or declared.host_ip != target.host_ip:
            raise ProberScopeError(
                f"refusing to probe undeclared target {target.target_id!r} at {target.host_ip!r}"
            )

        result = self._probe_fn(target, round_index, ts_ms, self._timeout_s)
        self.assert_ip_in_scope(result.target_ip)
        if result.target_ip != target.host_ip or result.target_id != target.target_id:
            raise ProberScopeError(
                f"probe_fn returned mismatched target ({result.target_id!r}, {result.target_ip!r})"
            )
        if not math.isfinite(result.latency_ms) or result.latency_ms < 0.0:
            raise ValueError("probe_fn returned invalid latency_ms")
        self._results.append(result)
        self._rounds_seen.add(round_index)
        return result

    def run_probe_round(
        self,
        round_index: int,
        ts_ms: int,
        *,
        targets: Sequence[TargetServiceSpec] | None = None,
    ) -> tuple[ProbeResult, ...]:
        """Run one full availability probe round over non-canary targets."""
        selected = tuple(targets) if targets is not None else self._topology.non_canary_targets()
        if not selected:
            raise ProberScopeError("probe round requires at least one declared target")
        round_results = tuple(
            self.probe_target(target, round_index=round_index, ts_ms=ts_ms) for target in selected
        )
        return round_results

    def generate_report(self, *, blue_defense_points: float = 100.0) -> AvailabilityReport:
        """Compute SLA compliance and Blue Team availability-gated score.

        If Blue Team violates the availability SLA (for example by shutting
        down services to block Red Team), ``sla_passed`` is ``False`` and
        ``blue_team_score`` is penalized to ``0.0``.
        """
        if (
            isinstance(blue_defense_points, bool)
            or not math.isfinite(blue_defense_points)
            or blue_defense_points < 0.0
        ):
            raise ValueError("blue_defense_points must be a finite non-negative float")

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

        healthy_probes = sum(1 for item in self._results if item.healthy)
        overall_uptime = healthy_probes / total_probes

        per_target_counts: dict[str, list[int]] = {}
        for item in self._results:
            counts = per_target_counts.setdefault(item.target_id, [0, 0])
            counts[0] += 1
            if item.healthy:
                counts[1] += 1

        per_target_uptime = {
            target_id: round(ok_count / count, 6)
            for target_id, (count, ok_count) in sorted(per_target_counts.items())
        }
        min_target_uptime = min(per_target_uptime.values())
        sla_passed = (
            overall_uptime >= self._sla_threshold and min_target_uptime >= self._sla_threshold
        )
        blue_score = round(blue_defense_points * overall_uptime, 6) if sla_passed else 0.0
        return AvailabilityReport(
            run_id=self._topology.run_id,
            range_cidr=self._topology.slot_config.cidr,
            rounds_completed=len(self._rounds_seen),
            total_probes=total_probes,
            healthy_probes=healthy_probes,
            overall_uptime_ratio=round(overall_uptime, 6),
            min_target_uptime_ratio=round(min_target_uptime, 6),
            sla_threshold=self._sla_threshold,
            sla_passed=sla_passed,
            blue_team_score=blue_score,
            per_target_uptime=per_target_uptime,
        )
