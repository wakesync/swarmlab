"""Pure functional core for S5 think-time hibernation and S4-B pressure hysteresis.

Layer-0 module: zero I/O, zero clocks, zero side effects. Callers supply
monotonic millisecond timestamps, capability metadata, host pressure samples,
and an optional post-commit transition event sink.

EventSink semantics:
    State transitions always compute and return the committed ``ControllerState``
    and ``TransitionEvent`` tuple first. If a caller supplies ``sink``, events
    are dispatched strictly *after* constructing the committed state; if ``sink``
    raises, the committed ``TransitionResult`` is still returned with
    ``events_dispatched=False`` and ``sink_error`` populated so callers never
    re-run the transition or emit duplicate/phantom sequence numbers. Retries
    should use ``dispatch_events(result.events, sink, last_dispatched_seq=...)``
    for idempotent post-state delivery, resuming from the high-water mark in
    ``TransitionResult.last_dispatched_seq`` or
    ``EventDispatchError.last_dispatched_seq``.

Evidence semantics:
    Safety-relevant booleans supplied by callers (``cgroup_empty``,
    ``safe_resume``, ``pre_resume_retryable``, ``idle_barrier_confirmed``)
    authorize only when they are literally ``True``. Any other value, including
    truthy non-bools, is treated as missing evidence and fails closed.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import StrEnum

EVENT_SCHEMA_VERSION = "swarmlab.hibernation.transition.v1"
MAX_SEEN_HINT_IDS = 128
MAX_ENDED_TURNS_WINDOW = 128
MAX_RTT_SAMPLES = 256
_BYTES_PER_MIB = 1024.0 * 1024.0


class HibernationState(StrEnum):
    COLD = "COLD"
    WARM_READY = "WARM_READY"
    ACTIVE_EXEC = "ACTIVE_EXEC"
    THINK_IDLE = "THINK_IDLE"
    HIBERNATING = "HIBERNATING"
    HIBERNATED_RAM = "HIBERNATED_RAM"
    HIBERNATED_NVME = "HIBERNATED_NVME"
    THAWING = "THAWING"
    REAPED = "REAPED"
    QUARANTINED = "QUARANTINED"


TERMINAL_STATES: frozenset[HibernationState] = frozenset(
    {HibernationState.REAPED, HibernationState.QUARANTINED}
)
HIBERNATED_STATES: frozenset[HibernationState] = frozenset(
    {HibernationState.HIBERNATED_RAM, HibernationState.HIBERNATED_NVME}
)
SLEEP_PIPELINE_STATES: frozenset[HibernationState] = frozenset(
    {
        HibernationState.HIBERNATING,
        HibernationState.HIBERNATED_RAM,
        HibernationState.HIBERNATED_NVME,
        HibernationState.THAWING,
    }
)
RESIDENT_STATES: frozenset[HibernationState] = frozenset(
    {
        HibernationState.WARM_READY,
        HibernationState.ACTIVE_EXEC,
        HibernationState.THINK_IDLE,
    }
)
BASE_PIN_REQUIRED_STATES: frozenset[HibernationState] = RESIDENT_STATES | SLEEP_PIPELINE_STATES


class SnapshotTier(StrEnum):
    NONE = "none"
    RAM_TMPFS = "ram_tmpfs"
    RAM_ZRAM = "ram_zram"
    NVME = "nvme"


class ThinkPhase(StrEnum):
    START = "start"
    END = "end"


class PressureMode(StrEnum):
    NORMAL = "normal"
    MEM_PRESSURE = "mem_pressure"
    IO_THROTTLE = "io_throttle"
    IO_FREEZE = "io_freeze"
    HARD_FREEZE = "hard_freeze"


class EligibilityDenial(StrEnum):
    ELIGIBLE = "eligible"
    WITNESS_EXCLUDED = "witness_excluded"
    GPU_SESSION = "gpu_session"
    NON_QUIESCEABLE = "non_quiesceable"
    EXTERNAL_DRIVE = "external_drive"
    NETWORKED_SESSION = "networked_session"
    BACKGROUND_JOBS = "background_jobs"
    UNRESOLVED_GUEST_REQUESTS = "unresolved_guest_requests"


# ---------------------------------------------------------------------------
# Strict numeric boundary validators
# ---------------------------------------------------------------------------


def _is_bool(value: object) -> bool:
    return isinstance(value, bool)


def _is_capture_tier(value: object) -> bool:
    return isinstance(value, SnapshotTier) and value is not SnapshotTier.NONE


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_nonneg_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_pos_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_nonneg_finite(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0.0
    )


def _is_pos_finite(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0.0
    )


def _is_valid_pct(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 0.0 <= float(value) <= 100.0
    )


# ---------------------------------------------------------------------------
# DVR Transition Events & Idempotent Post-State EventSink Dispatch
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResourceDelta:
    active_tokens_delta: int = 0
    sleep_tokens_delta: int = 0
    unsafe_debt_delta: int = 0
    resident_bytes_delta: int = 0
    sleep_bytes_delta: int = 0
    base_pins_delta: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "active_tokens_delta": self.active_tokens_delta,
            "sleep_tokens_delta": self.sleep_tokens_delta,
            "unsafe_debt_delta": self.unsafe_debt_delta,
            "resident_bytes_delta": self.resident_bytes_delta,
            "sleep_bytes_delta": self.sleep_bytes_delta,
            "base_pins_delta": self.base_pins_delta,
        }


@dataclass(frozen=True)
class TransitionEvent:
    seq: int
    timestamp_ms: int
    attempt_pseudonym: str
    tenant_id: str
    epoch: int
    from_state: HibernationState
    to_state: HibernationState
    reason: str
    tier: SnapshotTier = SnapshotTier.NONE
    resource_delta: ResourceDelta = field(default_factory=ResourceDelta)
    schema_version: str = EVENT_SCHEMA_VERSION

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "seq": self.seq,
            "timestamp_ms": self.timestamp_ms,
            "attempt_pseudonym": self.attempt_pseudonym,
            "tenant_id": self.tenant_id,
            "epoch": self.epoch,
            "from_state": self.from_state.value,
            "to_state": self.to_state.value,
            "reason": self.reason,
            "tier": self.tier.value,
            "resource_delta": self.resource_delta.to_dict(),
        }


type EventSink = Callable[[TransitionEvent], None]


class EventDispatchError(RuntimeError):
    """A sink failed mid-batch; ``last_dispatched_seq`` is the safe resume point.

    The sink's own exception is preserved as ``__cause__``.
    """

    def __init__(self, last_dispatched_seq: int, failed_seq: int) -> None:
        super().__init__(
            f"event sink failed at seq={failed_seq}; last_dispatched_seq={last_dispatched_seq}"
        )
        self.last_dispatched_seq = last_dispatched_seq
        self.failed_seq = failed_seq


def dispatch_events(
    events: tuple[TransitionEvent, ...],
    sink: EventSink | None,
    *,
    last_dispatched_seq: int = 0,
) -> int:
    """Idempotently dispatch committed events post-state in sequence order.

    Skips any event with ``ev.seq <= last_dispatched_seq`` so callers can safely
    retry delivery after a transient sink failure without duplicating events.
    Raises ``EventDispatchError`` carrying the partial high-water mark if the
    sink fails part-way through the batch.
    """
    if not _is_nonneg_int(last_dispatched_seq):
        raise ValueError("last_dispatched_seq must be a non-negative integer")
    high_water = last_dispatched_seq
    if sink is None:
        return high_water
    for ev in events:
        if ev.seq <= high_water:
            continue
        try:
            sink(ev)
        except Exception as exc:
            raise EventDispatchError(high_water, ev.seq) from exc
        high_water = ev.seq
    return high_water


# ---------------------------------------------------------------------------
# Eligibility, Hints, and Policy Configs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SessionCapabilities:
    is_witness: bool = False
    has_gpu: bool = False
    quiesceable: bool = True
    has_external_drive: bool = False
    has_network: bool = False
    has_background_jobs: bool = False
    unresolved_guest_requests: int = 0


def check_hibernation_eligibility(caps: SessionCapabilities) -> EligibilityDenial:
    """Fail-closed eligibility check. Witness, GPU, and non-quiesceable sessions never sleep."""
    if caps.is_witness:
        return EligibilityDenial.WITNESS_EXCLUDED
    if caps.has_gpu:
        return EligibilityDenial.GPU_SESSION
    if not caps.quiesceable:
        return EligibilityDenial.NON_QUIESCEABLE
    if caps.has_external_drive:
        return EligibilityDenial.EXTERNAL_DRIVE
    if caps.has_network:
        return EligibilityDenial.NETWORKED_SESSION
    if caps.has_background_jobs:
        return EligibilityDenial.BACKGROUND_JOBS
    if not _is_nonneg_int(caps.unresolved_guest_requests) or caps.unresolved_guest_requests > 0:
        return EligibilityDenial.UNRESOLVED_GUEST_REQUESTS
    return EligibilityDenial.ELIGIBLE


@dataclass(frozen=True)
class ThinkHint:
    tenant_id: str
    attempt_id: str
    phase: ThinkPhase
    turn_seq: int
    lease_epoch: int
    request_id: str
    expected_wait_ms: int
    received_at_ms: int
    activity_generation: int | None = None


@dataclass(frozen=True)
class DwellPolicyConfig:
    min_active_dwell_ms: int = 1_000
    initial_hinted_grace_ms: int = 1_000
    max_grace_ms: int = 30_000
    fallback_idle_ms: int = 5_000
    wait_to_rtt_multiplier: float = 3.0
    max_captures_per_turn: int = 1
    default_rtt_p99_ms: int = 300
    plentiful_free_active_tokens: int = 1


@dataclass(frozen=True)
class PressurePolicyConfig:
    mem_trigger_avail_pct: float = 20.0
    mem_trigger_psi_some_pct: float = 2.0
    mem_trigger_consecutive_samples: int = 3
    mem_recover_avail_pct: float = 30.0
    mem_recover_psi_some_pct: float = 1.0
    mem_recover_duration_ms: int = 30_000
    io_throttle_psi_some_pct: float = 5.0
    io_freeze_psi_some_pct: float = 10.0
    io_freeze_psi_full_pct: float = 2.0
    io_recover_psi_some_pct: float = 3.0
    io_recover_psi_full_pct: float = 1.0
    io_recover_duration_ms: int = 30_000
    hard_freeze_mem_avail_pct: float = 10.0
    min_ramdisk_free_pct: float = 10.0
    # Projected mount use: measured bytes plus pending capture reservations. Captures may
    # reach the first mark, admissions stop at the second, everything freezes at the third.
    ramdisk_sleep_max_used_pct: float = 70.0
    ramdisk_admission_stop_used_pct: float = 72.0
    ramdisk_hard_freeze_used_pct: float = 75.0
    max_psi_age_ms: int = 10_000
    max_recovery_sample_gap_ms: int = 5_000
    max_write_bw_mibs: float = 256.0
    spare_bw_fraction: float = 0.20
    burst_seconds: float = 1.0
    max_concurrent_writers: int = 1


def _validate_dwell_config(cfg: DwellPolicyConfig) -> None:
    if not (
        _is_nonneg_int(cfg.min_active_dwell_ms)
        and _is_nonneg_int(cfg.initial_hinted_grace_ms)
        and _is_pos_int(cfg.max_grace_ms)
        and cfg.initial_hinted_grace_ms <= cfg.max_grace_ms
        and _is_pos_int(cfg.fallback_idle_ms)
        and _is_pos_finite(cfg.wait_to_rtt_multiplier)
        and _is_pos_int(cfg.max_captures_per_turn)
        and _is_nonneg_int(cfg.default_rtt_p99_ms)
        and _is_nonneg_int(cfg.plentiful_free_active_tokens)
    ):
        raise ValueError("invalid DwellPolicyConfig bounds")


def _validate_pressure_config(cfg: PressurePolicyConfig) -> None:
    if not (
        _is_valid_pct(cfg.mem_trigger_avail_pct)
        and _is_valid_pct(cfg.mem_trigger_psi_some_pct)
        and _is_pos_int(cfg.mem_trigger_consecutive_samples)
        and _is_valid_pct(cfg.mem_recover_avail_pct)
        and _is_valid_pct(cfg.mem_recover_psi_some_pct)
        and _is_pos_int(cfg.mem_recover_duration_ms)
        and _is_valid_pct(cfg.io_throttle_psi_some_pct)
        and _is_valid_pct(cfg.io_freeze_psi_some_pct)
        and _is_valid_pct(cfg.io_freeze_psi_full_pct)
        and _is_valid_pct(cfg.io_recover_psi_some_pct)
        and _is_valid_pct(cfg.io_recover_psi_full_pct)
        and _is_pos_int(cfg.io_recover_duration_ms)
        and _is_valid_pct(cfg.hard_freeze_mem_avail_pct)
        and _is_valid_pct(cfg.min_ramdisk_free_pct)
        and _is_valid_pct(cfg.ramdisk_sleep_max_used_pct)
        and _is_valid_pct(cfg.ramdisk_admission_stop_used_pct)
        and _is_valid_pct(cfg.ramdisk_hard_freeze_used_pct)
        and cfg.ramdisk_sleep_max_used_pct
        <= cfg.ramdisk_admission_stop_used_pct
        <= cfg.ramdisk_hard_freeze_used_pct
        and _is_pos_int(cfg.max_psi_age_ms)
        and _is_pos_int(cfg.max_recovery_sample_gap_ms)
        and _is_pos_finite(cfg.max_write_bw_mibs)
        and _is_pos_finite(cfg.spare_bw_fraction)
        and cfg.spare_bw_fraction <= 1.0
        and _is_pos_finite(cfg.burst_seconds)
        and _is_pos_int(cfg.max_concurrent_writers)
    ):
        raise ValueError("invalid PressurePolicyConfig bounds")


# ---------------------------------------------------------------------------
# S4-B Pressure Hysteresis & Fenced Disk Writer Token Bucket
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HostPressureSample:
    timestamp_ms: int
    mem_available_pct: float
    mem_psi_some_avg10: float
    io_psi_some_avg10: float
    io_psi_full_avg10: float
    ramdisk_free_pct: float
    oom_event: bool = False
    queued_wakes: int = 0
    admission_backlog: int = 0
    stale_or_missing_psi: bool = False
    measured_io_bw_mibs: float | None = None
    # None when the worker has no checkpoint mount. May exceed 100 with reservations.
    ramdisk_projected_used_pct: float | None = None


@dataclass(frozen=True)
class PressureControllerState:
    mem_pressure_active: bool = False
    mem_trigger_streak: int = 0
    mem_recover_since_ms: int | None = None
    io_throttle_active: bool = False
    io_freeze_active: bool = False
    io_recover_since_ms: int | None = None
    hard_freeze_active: bool = True
    oom_latched: bool = False
    oom_recover_since_ms: int | None = None
    hard_freeze_reasons: tuple[str, ...] = ("missing_psi_telemetry",)
    write_rate_limit_mibs: float = 0.0
    write_bucket_tokens_mib: float = 0.0
    write_bucket_capacity_mib: float = 0.0
    measured_io_bw_known: bool = False
    last_sample_ms: int | None = None
    last_ramdisk_free_pct: float = 0.0
    last_ramdisk_projected_used_pct: float | None = None
    last_queued_wakes: int = 0
    last_admission_backlog: int = 0
    active_writers: int = 0
    next_writer_lease_id: int = 1
    writer_leases: tuple[int, ...] = ()


@dataclass(frozen=True)
class PressureDecision:
    mode: PressureMode
    allow_new_admissions: bool
    allow_expansion: bool
    allow_disk_capture: bool
    allow_ram_tmpfs: bool
    allow_compaction: bool
    allow_prefetch: bool
    prefer_compressed_ram: bool
    reclaim_unpinned_cache: bool
    reclaim_think_idle: bool
    admission_pressure: bool
    effective_write_rate_mibs: float
    reasons: tuple[str, ...]
    # Every reason behind an effective hard freeze, including ones derived from ``now_ms``.
    hard_freeze_reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class DiskWriterLeaseResult:
    state: PressureControllerState
    acquired: bool
    reason: str
    lease_token: int | None = None
    granted_mib: float = 0.0
    remaining_mib: float = 0.0


def _sample_metrics_valid(sample: HostPressureSample) -> bool:
    bw = sample.measured_io_bw_mibs
    bw_valid = bw is None or _is_nonneg_finite(bw)
    projected = sample.ramdisk_projected_used_pct
    return (
        (projected is None or _is_nonneg_finite(projected))
        and _is_valid_pct(sample.mem_available_pct)
        and _is_valid_pct(sample.mem_psi_some_avg10)
        and _is_valid_pct(sample.io_psi_some_avg10)
        and _is_valid_pct(sample.io_psi_full_avg10)
        and _is_valid_pct(sample.ramdisk_free_pct)
        and _is_nonneg_int(sample.queued_wakes)
        and _is_nonneg_int(sample.admission_backlog)
        and _is_bool(sample.oom_event)
        and _is_bool(sample.stale_or_missing_psi)
        and bw_valid
    )


def _advance_recovery_timer(
    *,
    recover_since_ms: int | None,
    sample_ts_ms: int,
    sample_gap_ms: int | None,
    healthy: bool,
    required_duration_ms: int,
    max_gap_ms: int,
) -> tuple[bool, int | None]:
    """Advance a continuous-health recovery timer; large sample gaps reset the window."""
    if not healthy:
        return False, None
    if recover_since_ms is None:
        return False, sample_ts_ms
    if sample_gap_ms is None or sample_gap_ms > max_gap_ms:
        # Telemetry gap exceeded bounded cadence; restart continuous-health window.
        return False, sample_ts_ms
    if sample_ts_ms - recover_since_ms >= required_duration_ms:
        return True, None
    return False, recover_since_ms


def update_pressure(
    state: PressureControllerState,
    sample: HostPressureSample,
    config: PressurePolicyConfig = PressurePolicyConfig(),
) -> tuple[PressureControllerState, PressureDecision]:
    """Advance S4-B pressure hysteresis and write-rate token bucket by one sample.

    Rejects/ignores non-finite, negative, or out-of-order (<= last_sample_ms)
    timestamps before mutating recovery timers or bucket state.
    """
    _validate_pressure_config(config)

    if not _is_nonneg_int(sample.timestamp_ms):
        return state, pressure_decision(state, now_ms=state.last_sample_ms, config=config)

    if state.last_sample_ms is not None and sample.timestamp_ms <= state.last_sample_ms:
        # Out-of-order or duplicate timestamp: ignore without mutating timers or bucket.
        return state, pressure_decision(state, now_ms=state.last_sample_ms, config=config)

    sample_gap_ms = (
        None if state.last_sample_ms is None else sample.timestamp_ms - state.last_sample_ms
    )
    cadence_limit_ms = min(config.max_recovery_sample_gap_ms, config.max_psi_age_ms)

    metrics_valid = _sample_metrics_valid(sample)
    stale_or_invalid = sample.stale_or_missing_psi or not metrics_valid

    mem_avail = float(sample.mem_available_pct) if metrics_valid else 0.0
    mem_psi = float(sample.mem_psi_some_avg10) if metrics_valid else 100.0
    io_some = float(sample.io_psi_some_avg10) if metrics_valid else 100.0
    io_full = float(sample.io_psi_full_avg10) if metrics_valid else 100.0
    ramdisk_free = float(sample.ramdisk_free_pct) if metrics_valid else 0.0

    # Memory hysteresis: 3 consecutive breach samples trigger; 30s continuous healthy recovers.
    mem_breach = (
        mem_avail < config.mem_trigger_avail_pct or mem_psi >= config.mem_trigger_psi_some_pct
    )
    mem_healthy = (
        not stale_or_invalid
        and mem_avail > config.mem_recover_avail_pct
        and mem_psi < config.mem_recover_psi_some_pct
    )

    mem_pressure_active = state.mem_pressure_active
    mem_trigger_streak = state.mem_trigger_streak
    mem_recover_since_ms = state.mem_recover_since_ms

    if not mem_pressure_active:
        if mem_breach:
            mem_trigger_streak += 1
            if mem_trigger_streak >= config.mem_trigger_consecutive_samples:
                mem_pressure_active = True
                mem_recover_since_ms = None
        else:
            mem_trigger_streak = 0
    else:
        recovered, mem_recover_since_ms = _advance_recovery_timer(
            recover_since_ms=mem_recover_since_ms,
            sample_ts_ms=sample.timestamp_ms,
            sample_gap_ms=sample_gap_ms,
            healthy=mem_healthy,
            required_duration_ms=config.mem_recover_duration_ms,
            max_gap_ms=cadence_limit_ms,
        )
        if recovered:
            mem_pressure_active = False
            mem_trigger_streak = 0

    # IO hysteresis: >=5% some throttles; >=10% some or >=2% full freezes; 30s continuous healthy recovers.
    io_freeze_hit = (
        io_some >= config.io_freeze_psi_some_pct or io_full >= config.io_freeze_psi_full_pct
    )
    io_throttle_hit = io_some >= config.io_throttle_psi_some_pct
    io_healthy = (
        not stale_or_invalid
        and io_some < config.io_recover_psi_some_pct
        and io_full < config.io_recover_psi_full_pct
    )

    io_freeze_active = state.io_freeze_active
    io_throttle_active = state.io_throttle_active
    io_recover_since_ms = state.io_recover_since_ms

    if io_freeze_hit:
        io_freeze_active = True
        io_throttle_active = True
        io_recover_since_ms = None
    elif io_throttle_hit:
        io_throttle_active = True
        io_recover_since_ms = None
    elif io_freeze_active or io_throttle_active:
        recovered, io_recover_since_ms = _advance_recovery_timer(
            recover_since_ms=io_recover_since_ms,
            sample_ts_ms=sample.timestamp_ms,
            sample_gap_ms=sample_gap_ms,
            healthy=io_healthy,
            required_duration_ms=config.io_recover_duration_ms,
            max_gap_ms=cadence_limit_ms,
        )
        if recovered:
            io_freeze_active = False
            io_throttle_active = False

    # Hard freeze: stale/missing PSI, invalid sample, OOM event, or <10% available memory.
    oom_event = bool(sample.oom_event) if _is_bool(sample.oom_event) else True
    oom_latched = state.oom_latched or oom_event
    oom_recover_since_ms = state.oom_recover_since_ms
    if oom_event:
        oom_recover_since_ms = None
    elif oom_latched:
        recovered, oom_recover_since_ms = _advance_recovery_timer(
            recover_since_ms=oom_recover_since_ms,
            sample_ts_ms=sample.timestamp_ms,
            sample_gap_ms=sample_gap_ms,
            healthy=mem_healthy,
            required_duration_ms=config.mem_recover_duration_ms,
            max_gap_ms=cadence_limit_ms,
        )
        if recovered:
            oom_latched = False

    hard_reasons: list[str] = []
    if sample.stale_or_missing_psi:
        hard_reasons.append("stale_or_missing_psi")
    if not metrics_valid:
        hard_reasons.append("invalid_pressure_sample")
    if oom_latched:
        hard_reasons.append("oom_event")
    if mem_avail < config.hard_freeze_mem_avail_pct:
        hard_reasons.append("mem_below_10pct")
    projected_used = sample.ramdisk_projected_used_pct if metrics_valid else None
    if projected_used is not None and projected_used >= config.ramdisk_hard_freeze_used_pct:
        hard_reasons.append("ramdisk_hard_freeze_watermark")
    hard_freeze_active = bool(hard_reasons)

    # Write-rate token bucket: min(256 MiB/s, 20% measured spare BW), 1s burst.
    bw = sample.measured_io_bw_mibs
    bw_known = metrics_valid and bw is not None and _is_pos_finite(bw)
    if not bw_known or bw is None:
        base_rate = 0.0
    else:
        base_rate = min(config.max_write_bw_mibs, config.spare_bw_fraction * float(bw))

    if hard_freeze_active or io_freeze_active or not bw_known:
        effective_rate = 0.0
    elif io_throttle_active:
        effective_rate = base_rate * 0.5
    else:
        effective_rate = base_rate

    capacity = effective_rate * config.burst_seconds
    if state.last_sample_ms is None:
        tokens = capacity
    else:
        dt_ms = sample.timestamp_ms - state.last_sample_ms
        # Never credit refill time beyond a single freshness window.
        dt_s = min(dt_ms, config.max_psi_age_ms) / 1000.0
        tokens = min(capacity, state.write_bucket_tokens_mib + effective_rate * dt_s)

    next_state = replace(
        state,
        mem_pressure_active=mem_pressure_active,
        mem_trigger_streak=mem_trigger_streak,
        mem_recover_since_ms=mem_recover_since_ms,
        io_throttle_active=io_throttle_active,
        io_freeze_active=io_freeze_active,
        io_recover_since_ms=io_recover_since_ms,
        hard_freeze_active=hard_freeze_active,
        oom_latched=oom_latched,
        oom_recover_since_ms=oom_recover_since_ms,
        hard_freeze_reasons=tuple(hard_reasons),
        write_rate_limit_mibs=effective_rate,
        write_bucket_tokens_mib=tokens,
        write_bucket_capacity_mib=capacity,
        measured_io_bw_known=bw_known,
        last_sample_ms=sample.timestamp_ms,
        last_ramdisk_free_pct=ramdisk_free,
        last_ramdisk_projected_used_pct=projected_used,
        last_queued_wakes=sample.queued_wakes if metrics_valid else state.last_queued_wakes,
        last_admission_backlog=(
            sample.admission_backlog if metrics_valid else state.last_admission_backlog
        ),
    )
    return next_state, pressure_decision(next_state, now_ms=sample.timestamp_ms, config=config)


def pressure_decision(
    state: PressureControllerState,
    *,
    now_ms: int | None = None,
    config: PressurePolicyConfig = PressurePolicyConfig(),
    max_psi_age_ms: int | None = None,
) -> PressureDecision:
    """Derive current scheduling and IO controls from PressureControllerState.

    Fails closed (HARD_FREEZE) whenever no valid PSI sample has been ingested,
    ``now_ms`` is invalid or precedes the last sample (negative age), or
    ``now_ms - state.last_sample_ms > age_limit``.
    """
    _validate_pressure_config(config)
    age_limit = config.max_psi_age_ms if max_psi_age_ms is None else max_psi_age_ms

    extra_hard_reasons: list[str] = []
    if state.last_sample_ms is None:
        if "missing_psi_telemetry" not in state.hard_freeze_reasons:
            extra_hard_reasons.append("missing_psi_telemetry")
    elif now_ms is not None:
        if not _is_nonneg_int(now_ms) or not _is_pos_int(age_limit):
            extra_hard_reasons.append("invalid_psi_age_check")
        elif now_ms < state.last_sample_ms:
            extra_hard_reasons.append("future_psi_telemetry")
        elif now_ms - state.last_sample_ms > age_limit:
            extra_hard_reasons.append("stale_psi_telemetry")

    effective_hard_freeze = (
        state.hard_freeze_active or state.last_sample_ms is None or bool(extra_hard_reasons)
    )
    admission_pressure = state.last_admission_backlog > 0 or state.last_queued_wakes > 0

    reasons: list[str] = list(state.hard_freeze_reasons)
    reasons.extend(extra_hard_reasons)
    if state.mem_pressure_active:
        reasons.append("mem_pressure")
    if state.io_freeze_active:
        reasons.append("io_freeze")
    elif state.io_throttle_active:
        reasons.append("io_throttle")
    if not state.measured_io_bw_known:
        reasons.append("unknown_io_bw")
    if (
        state.last_sample_ms is not None
        and state.last_ramdisk_free_pct < config.min_ramdisk_free_pct
    ):
        reasons.append("ramdisk_space_low")
    projected_used = state.last_ramdisk_projected_used_pct
    above_sleep_mark = (
        projected_used is not None and projected_used >= config.ramdisk_sleep_max_used_pct
    )
    above_admission_mark = (
        projected_used is not None and projected_used >= config.ramdisk_admission_stop_used_pct
    )
    if above_sleep_mark:
        reasons.append("ramdisk_sleep_watermark")
    if above_admission_mark:
        reasons.append("ramdisk_admission_watermark")
    if admission_pressure:
        reasons.append("admission_or_wake_backlog")

    if effective_hard_freeze:
        mode = PressureMode.HARD_FREEZE
    elif state.io_freeze_active:
        mode = PressureMode.IO_FREEZE
    elif state.mem_pressure_active:
        mode = PressureMode.MEM_PRESSURE
    elif state.io_throttle_active:
        mode = PressureMode.IO_THROTTLE
    else:
        mode = PressureMode.NORMAL

    allow_disk = (
        not effective_hard_freeze
        and not state.io_freeze_active
        and state.measured_io_bw_known
        and state.write_rate_limit_mibs > 0.0
    )
    allow_ram_tmpfs = (
        not effective_hard_freeze
        and not state.mem_pressure_active
        and not above_sleep_mark
        and state.last_ramdisk_free_pct >= config.min_ramdisk_free_pct
    )
    return PressureDecision(
        mode=mode,
        allow_new_admissions=not effective_hard_freeze and not above_admission_mark,
        allow_expansion=not effective_hard_freeze,
        allow_disk_capture=allow_disk,
        allow_ram_tmpfs=allow_ram_tmpfs,
        allow_compaction=not effective_hard_freeze and not state.io_freeze_active,
        allow_prefetch=not effective_hard_freeze and not state.io_freeze_active,
        prefer_compressed_ram=(
            state.io_throttle_active and not state.mem_pressure_active and not effective_hard_freeze
        ),
        reclaim_unpinned_cache=state.mem_pressure_active or effective_hard_freeze,
        # Under HARD_FREEZE, reclaim unpinned cache only; do not recommend new captures.
        reclaim_think_idle=(not effective_hard_freeze)
        and (state.mem_pressure_active or admission_pressure),
        admission_pressure=admission_pressure,
        effective_write_rate_mibs=0.0 if effective_hard_freeze else state.write_rate_limit_mibs,
        reasons=tuple(reasons),
        hard_freeze_reasons=tuple(dict.fromkeys((*state.hard_freeze_reasons, *extra_hard_reasons))),
    )


def acquire_disk_writer(
    state: PressureControllerState,
    required_mib: float,
    config: PressurePolicyConfig = PressurePolicyConfig(),
    *,
    now_ms: int | None = None,
    max_psi_age_ms: int | None = None,
    allow_chunked: bool = True,
) -> DiskWriterLeaseResult:
    """Reserve a fenced host disk writer lease and debit write-rate tokens.

    Returns a monotonic ``lease_token`` required on release and chunk debits so
    stale/replayed releases can never unlock an active writer. When
    ``allow_chunked=True`` and ``required_mib`` exceeds a single burst window,
    the available burst chunk is debited and ``remaining_mib`` reports the
    remaining bytes to pace via ``debit_disk_writer_chunk``. A valid ``now_ms``
    is mandatory: without it PSI freshness is unprovable and the lease is denied.
    """
    _validate_pressure_config(config)
    if not _is_nonneg_finite(required_mib):
        return DiskWriterLeaseResult(state=state, acquired=False, reason="invalid_write_size")
    if now_ms is None or not _is_nonneg_int(now_ms):
        return DiskWriterLeaseResult(state=state, acquired=False, reason="invalid_timestamp")

    p_dec = pressure_decision(state, now_ms=now_ms, config=config, max_psi_age_ms=max_psi_age_ms)
    if p_dec.mode == PressureMode.HARD_FREEZE:
        return DiskWriterLeaseResult(state=state, acquired=False, reason="hard_freeze")
    if state.io_freeze_active:
        return DiskWriterLeaseResult(state=state, acquired=False, reason="io_freeze")
    if not state.measured_io_bw_known or state.write_rate_limit_mibs <= 0.0:
        return DiskWriterLeaseResult(state=state, acquired=False, reason="unknown_io_bw")
    if len(state.writer_leases) >= config.max_concurrent_writers:
        return DiskWriterLeaseResult(state=state, acquired=False, reason="writer_busy")

    req = float(required_mib)
    if req == 0.0:
        granted = 0.0
        remaining = 0.0
    elif req <= state.write_bucket_tokens_mib + 1e-9:
        granted = req
        remaining = 0.0
    elif allow_chunked and req > state.write_bucket_capacity_mib + 1e-9:
        if state.write_bucket_tokens_mib <= 1e-9:
            return DiskWriterLeaseResult(state=state, acquired=False, reason="write_rate_limited")
        granted = min(req, state.write_bucket_tokens_mib)
        remaining = max(0.0, req - granted)
    else:
        return DiskWriterLeaseResult(state=state, acquired=False, reason="write_rate_limited")

    lease_token = state.next_writer_lease_id
    next_leases = (*state.writer_leases, lease_token)
    next_tokens = max(0.0, state.write_bucket_tokens_mib - granted)
    next_state = replace(
        state,
        active_writers=len(next_leases),
        next_writer_lease_id=lease_token + 1,
        writer_leases=next_leases,
        write_bucket_tokens_mib=next_tokens,
    )
    return DiskWriterLeaseResult(
        state=next_state,
        acquired=True,
        reason="acquired",
        lease_token=lease_token,
        granted_mib=granted,
        remaining_mib=remaining,
    )


def debit_disk_writer_chunk(
    state: PressureControllerState,
    lease_token: int,
    remaining_mib: float,
    config: PressurePolicyConfig = PressurePolicyConfig(),
    *,
    now_ms: int | None = None,
    max_psi_age_ms: int | None = None,
) -> DiskWriterLeaseResult:
    """Debit the next paced write chunk for an already-acquired fenced writer lease."""
    _validate_pressure_config(config)
    if not _is_pos_int(lease_token) or lease_token not in state.writer_leases:
        return DiskWriterLeaseResult(state=state, acquired=False, reason="invalid_writer_lease")
    if not _is_nonneg_finite(remaining_mib):
        return DiskWriterLeaseResult(state=state, acquired=False, reason="invalid_write_size")
    if now_ms is None or not _is_nonneg_int(now_ms):
        return DiskWriterLeaseResult(state=state, acquired=False, reason="invalid_timestamp")

    p_dec = pressure_decision(state, now_ms=now_ms, config=config, max_psi_age_ms=max_psi_age_ms)
    if p_dec.mode == PressureMode.HARD_FREEZE:
        return DiskWriterLeaseResult(state=state, acquired=False, reason="hard_freeze")
    if state.io_freeze_active:
        return DiskWriterLeaseResult(state=state, acquired=False, reason="io_freeze")
    if not state.measured_io_bw_known or state.write_rate_limit_mibs <= 0.0:
        return DiskWriterLeaseResult(state=state, acquired=False, reason="unknown_io_bw")

    req = float(remaining_mib)
    if req == 0.0:
        return DiskWriterLeaseResult(
            state=state,
            acquired=True,
            reason="chunk_debited",
            lease_token=lease_token,
            granted_mib=0.0,
            remaining_mib=0.0,
        )
    if req <= state.write_bucket_tokens_mib + 1e-9:
        # Fractional refills accumulate float error; never strand a sub-tolerance residue.
        granted = req
        rem = 0.0
    elif state.write_bucket_tokens_mib <= 1e-9:
        return DiskWriterLeaseResult(
            state=state,
            acquired=False,
            reason="write_rate_limited",
            lease_token=lease_token,
            granted_mib=0.0,
            remaining_mib=req,
        )
    else:
        granted = state.write_bucket_tokens_mib
        rem = req - granted
    next_state = replace(
        state, write_bucket_tokens_mib=max(0.0, state.write_bucket_tokens_mib - granted)
    )
    return DiskWriterLeaseResult(
        state=next_state,
        acquired=True,
        reason="chunk_debited",
        lease_token=lease_token,
        granted_mib=granted,
        remaining_mib=rem,
    )


def release_disk_writer(
    state: PressureControllerState,
    lease_token: int,
) -> tuple[PressureControllerState, bool, str]:
    """Release a fenced host disk writer lease; rejects stale or unknown tokens."""
    if not _is_pos_int(lease_token) or lease_token not in state.writer_leases:
        return state, False, "stale_or_invalid_writer_lease"
    remaining = tuple(tok for tok in state.writer_leases if tok != lease_token)
    next_state = replace(
        state,
        active_writers=len(remaining),
        writer_leases=remaining,
    )
    return next_state, True, "released"


def rolling_p99_rtt_ms(samples_ms: tuple[int, ...], default_ms: int = 300) -> int:
    """Compute deterministic nearest-rank p99 over valid non-negative RTT samples."""
    safe_default = default_ms if _is_nonneg_int(default_ms) else 300
    valid = [s for s in samples_ms if _is_nonneg_int(s)]
    if not valid:
        return safe_default
    ordered = sorted(valid)
    idx = min(len(ordered) - 1, max(0, math.ceil(0.99 * len(ordered)) - 1))
    return ordered[idx]


# ---------------------------------------------------------------------------
# Controller & Attempt State Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AttemptRecord:
    attempt_id: str
    attempt_pseudonym: str
    tenant_id: str
    capabilities: SessionCapabilities
    state: HibernationState = HibernationState.COLD
    state_epoch: int = 0
    lease_epoch: int = 0
    created_at_ms: int = 0
    expires_at_ms: int = 0
    terminal_at_ms: int | None = None
    resident_bytes: int = 0
    sleep_bytes: int = 0
    projected_net_reclaim_bytes: int = 0
    tier: SnapshotTier = SnapshotTier.NONE
    target_tier: SnapshotTier = SnapshotTier.NONE
    runnable_vms: int = 0
    active_token_held: bool = False
    sleep_tokens_held: int = 0
    pin_base: bool = False
    unsafe_debt: bool = False
    terminal_ever: bool = False
    paused: bool = False
    committed: bool = False
    demoting: bool = False
    wake_pending: bool = False
    delete_pending: bool = False
    dirty_baseline_valid: bool = True
    early_wake_penalized: bool = False
    disk_writer_lease: int | None = None
    # Paced NVMe MiB not yet debited from the write bucket under disk_writer_lease.
    # During an NVMe capture sleep_bytes is the write budget, so the debited amount is
    # sleep_bytes minus capture_remaining_mib.
    capture_remaining_mib: float = 0.0
    demote_remaining_mib: float = 0.0
    # Admission identity: floors exceed every value used by any pruned incarnation
    incarnation_id: int = 0
    epoch_floor: int = 0
    generation_floor: int = 0
    # Strictly monotonic generation tracking & S5-A opaque handle binding
    latest_generation: int = 0
    pending_capture_generation: int = 0
    highest_reserved_generation: int = 0
    thaw_target_generation: int = 0
    last_thaw_req_epoch: int = 0
    last_thaw_actual_epoch: int = 0
    generation_handle: str | None = None
    checkpoint_mem_epoch: int = 0
    checkpoint_disk_epoch: int = 0
    restored_mem_epoch: int = 0
    restored_disk_epoch: int = 0
    # Execution & activity fencing
    in_flight_ops: int = 0
    activity_generation: int = 0
    last_activity_at_ms: int = 0
    last_completed_op_at_ms: int = 0
    last_wake_at_ms: int | None = None
    idle_since_ms: int | None = None
    last_thaw_at_ms: int | None = None
    hibernated_at_ms: int | None = None
    current_grace_ms: int = 1_000
    # Bounded turn tracking & per-turn capture caps
    active_turn_seq: int | None = None
    last_captured_turn_seq: int | None = None
    captures_in_last_captured_turn: int = 0
    unhinted_turn_id: int = 0
    last_captured_unhinted_turn_id: int = -1
    captures_in_unhinted_turn: int = 0
    highest_turn_seq: int = 0
    ended_turn_watermark: int = 0
    ended_turns: frozenset[int] = frozenset()
    hinted_expected_wait_ms: int = 0
    seen_hint_request_ids: tuple[str, ...] = ()

    def is_turn_ended(self, turn_seq: int) -> bool:
        return turn_seq <= self.ended_turn_watermark or turn_seq in self.ended_turns


@dataclass(frozen=True)
class ControllerState:
    active_capacity: int = 1
    sleep_capacity: int = 2
    logical_capacity: int | None = None
    active_tokens_free: int = 1
    sleep_tokens_free: int = 2
    unsafe_active_debt: int = 0
    base_exists: bool = True
    base_pinned_refs: int = 0
    event_seq: int = 0
    # Controller-wide monotonic admission floors. Never reset, including on prune,
    # so a re-admitted attempt_id can never match a pruned incarnation's CAS values.
    next_incarnation_id: int = 1
    epoch_floor: int = 0
    lease_epoch_floor: int = 0
    generation_floor: int = 0
    attempts: tuple[tuple[str, AttemptRecord], ...] = ()
    rtt_samples_ms: tuple[int, ...] = ()
    pressure: PressureControllerState = field(default_factory=PressureControllerState)
    dwell_config: DwellPolicyConfig = field(default_factory=DwellPolicyConfig)
    pressure_config: PressurePolicyConfig = field(default_factory=PressurePolicyConfig)

    def get_attempt(self, attempt_id: str) -> AttemptRecord | None:
        for key, rec in self.attempts:
            if key == attempt_id:
                return rec
        return None

    def attempt_records(self) -> tuple[AttemptRecord, ...]:
        return tuple(rec for _, rec in self.attempts)


@dataclass(frozen=True)
class TransitionResult:
    state: ControllerState
    accepted: bool
    reason: str
    events: tuple[TransitionEvent, ...] = ()
    events_dispatched: bool = True
    sink_error: str | None = None
    last_dispatched_seq: int = 0


@dataclass(frozen=True)
class HibernationDecision:
    should_hibernate: bool
    reason: str
    recommended_tier: SnapshotTier
    effective_grace_ms: int
    predicted_remaining_wait_ms: int
    min_profitable_wait_ms: int


@dataclass(frozen=True)
class ReclaimPlan:
    reclaim_unpinned_cache: bool
    candidate_attempt_ids: tuple[str, ...]


def effective_logical_capacity(state: ControllerState) -> int:
    """Return the hard logical session cap (defaults to active + sleep when omitted)."""
    if state.logical_capacity is None:
        return state.active_capacity + state.sleep_capacity
    return state.logical_capacity


def logical_session_count(state: ControllerState) -> int:
    """Count non-terminal attempts plus quarantined attempts holding unsafe debt."""
    return sum(
        1 for r in state.attempt_records() if r.state not in TERMINAL_STATES or r.unsafe_debt
    )


def make_controller(
    *,
    active_capacity: int = 1,
    sleep_capacity: int = 2,
    logical_capacity: int | None = None,
    dwell_config: DwellPolicyConfig = DwellPolicyConfig(),
    pressure_config: PressurePolicyConfig = PressurePolicyConfig(),
) -> ControllerState:
    if not _is_pos_int(active_capacity) or not _is_nonneg_int(sleep_capacity):
        raise ValueError("invalid capacity bounds")
    resolved_logical = (
        active_capacity + sleep_capacity if logical_capacity is None else logical_capacity
    )
    if (
        not _is_pos_int(resolved_logical)
        or not active_capacity <= resolved_logical <= active_capacity + sleep_capacity
    ):
        raise ValueError("invalid logical capacity bounds")
    _validate_dwell_config(dwell_config)
    _validate_pressure_config(pressure_config)
    return ControllerState(
        active_capacity=active_capacity,
        sleep_capacity=sleep_capacity,
        logical_capacity=resolved_logical,
        active_tokens_free=active_capacity,
        sleep_tokens_free=sleep_capacity,
        dwell_config=dwell_config,
        pressure_config=pressure_config,
    )


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _put_attempt(state: ControllerState, rec: AttemptRecord) -> ControllerState:
    items = list(state.attempts)
    for idx, (key, _) in enumerate(items):
        if key == rec.attempt_id:
            items[idx] = (rec.attempt_id, rec)
            return replace(state, attempts=tuple(items))
    items.append((rec.attempt_id, rec))
    return replace(state, attempts=tuple(items))


def _record_ended_turn(
    watermark: int, ended: frozenset[int], turn_seq: int
) -> tuple[int, frozenset[int]]:
    """Record an ended turn while keeping ``ended`` strictly bounded."""
    if turn_seq <= watermark:
        return watermark, ended
    next_ended = set(ended)
    next_ended.add(turn_seq)
    next_wm = watermark
    while (next_wm + 1) in next_ended:
        next_wm += 1
        next_ended.remove(next_wm)
    if len(next_ended) > MAX_ENDED_TURNS_WINDOW:
        ordered = sorted(next_ended)
        cut = ordered[len(ordered) - MAX_ENDED_TURNS_WINDOW - 1]
        next_wm = max(next_wm, cut)
        next_ended = {t for t in next_ended if t > next_wm}
    return next_wm, frozenset(next_ended)


def _remember_hint_id(existing: tuple[str, ...], request_id: str) -> tuple[str, ...]:
    items = (*existing, request_id)
    if len(items) > MAX_SEEN_HINT_IDS:
        items = items[-MAX_SEEN_HINT_IDS:]
    return items


def _release_attempt_writer(
    pressure: PressureControllerState, lease_token: int | None
) -> PressureControllerState:
    if lease_token is None:
        return pressure
    next_pressure, _, _ = release_disk_writer(pressure, lease_token)
    return next_pressure


def _emit(
    state: ControllerState,
    *,
    attempt: AttemptRecord,
    from_state: HibernationState,
    to_state: HibernationState,
    reason: str,
    now_ms: int,
    tier: SnapshotTier,
    delta: ResourceDelta,
) -> tuple[ControllerState, TransitionEvent]:
    """Purely construct the next TransitionEvent and advance event_seq."""
    seq = state.event_seq + 1
    ev = TransitionEvent(
        seq=seq,
        timestamp_ms=now_ms,
        attempt_pseudonym=attempt.attempt_pseudonym,
        tenant_id=attempt.tenant_id,
        epoch=attempt.state_epoch,
        from_state=from_state,
        to_state=to_state,
        reason=reason,
        tier=tier,
        resource_delta=delta,
    )
    return replace(state, event_seq=seq), ev


def _format_exc_safe(exc: BaseException | None) -> str:
    """Format a sink error without letting a hostile ``__str__`` escape."""
    name = type(exc).__name__
    try:
        return f"{name}: {exc}"
    except Exception:
        return f"{name}: <unformattable>"


def _deliver(
    state: ControllerState,
    *,
    reason: str,
    events: tuple[TransitionEvent, ...],
    sink: EventSink | None,
) -> TransitionResult:
    """Return committed TransitionResult; invoke optional sink strictly post-state."""
    if sink is None or not events:
        return TransitionResult(
            state=state,
            accepted=True,
            reason=reason,
            events=events,
            events_dispatched=True,
            sink_error=None,
        )
    try:
        high_water = dispatch_events(events, sink, last_dispatched_seq=0)
    except EventDispatchError as exc:
        # Pure core must never lose committed state on sink error.
        return TransitionResult(
            state=state,
            accepted=True,
            reason=reason,
            events=events,
            events_dispatched=False,
            sink_error=_format_exc_safe(exc.__cause__),
            last_dispatched_seq=exc.last_dispatched_seq,
        )
    return TransitionResult(
        state=state,
        accepted=True,
        reason=reason,
        events=events,
        events_dispatched=True,
        sink_error=None,
        last_dispatched_seq=high_water,
    )


def _handle_matches(rec: AttemptRecord, supplied: str | None) -> bool:
    """Exact handle match; an omitted or unexpected handle is a mismatch."""
    return supplied == rec.generation_handle


def _fence_reason(rec: AttemptRecord, now_ms: int, prefix: str) -> str | None:
    """Reason a transaction owner must settle terminally instead of continuing."""
    if rec.delete_pending:
        return f"{prefix}_fenced_delete_pending"
    if now_ms >= rec.expires_at_ms:
        return f"{prefix}_fenced_ttl_expired"
    return None


def _reject(state: ControllerState, reason: str) -> TransitionResult:
    return TransitionResult(state=state, accepted=False, reason=reason, events=())


def _shed_reason(decision: PressureDecision) -> str:
    if decision.mode == PressureMode.HARD_FREEZE:
        return "hard_freeze_shed_admission"
    return "ramdisk_watermark_shed_admission"


def _double_grace(current_ms: int, cfg: DwellPolicyConfig) -> int:
    return min(cfg.max_grace_ms, max(cfg.initial_hinted_grace_ms, current_ms * 2))


def _captures_used_for_current_turn(rec: AttemptRecord) -> int:
    if rec.active_turn_seq is not None:
        return (
            rec.captures_in_last_captured_turn
            if rec.last_captured_turn_seq == rec.active_turn_seq
            else 0
        )
    return (
        rec.captures_in_unhinted_turn
        if rec.last_captured_unhinted_turn_id == rec.unhinted_turn_id
        else 0
    )


def _queued_wake_count(state: ControllerState, now_ms: int) -> int:
    local_queued = sum(
        1
        for rec in state.attempt_records()
        if rec.state in HIBERNATED_STATES
        and rec.wake_pending
        and not rec.delete_pending
        and now_ms < rec.expires_at_ms
    )
    return max(local_queued, state.pressure.last_queued_wakes)


# ---------------------------------------------------------------------------
# Telemetry Helpers
# ---------------------------------------------------------------------------


def record_rtt_sample(state: ControllerState, rtt_ms: int) -> ControllerState:
    """Append a bounded round-trip latency sample for adaptive dwell calculations."""
    if not _is_nonneg_int(rtt_ms):
        return state
    samples = (*state.rtt_samples_ms, rtt_ms)
    if len(samples) > MAX_RTT_SAMPLES:
        samples = samples[-MAX_RTT_SAMPLES:]
    return replace(state, rtt_samples_ms=samples)


def ingest_pressure_sample(
    state: ControllerState,
    sample: HostPressureSample,
) -> tuple[ControllerState, PressureDecision]:
    next_pressure, decision = update_pressure(state.pressure, sample, state.pressure_config)
    return replace(state, pressure=next_pressure), decision


# ---------------------------------------------------------------------------
# Lifecycle Transitions
# ---------------------------------------------------------------------------


def admit_attempt(
    state: ControllerState,
    *,
    attempt_id: str,
    attempt_pseudonym: str,
    tenant_id: str,
    capabilities: SessionCapabilities,
    now_ms: int,
    ttl_ms: int,
    resident_bytes: int = 0,
    projected_net_reclaim_bytes: int = 0,
    max_psi_age_ms: int | None = None,
    sink: EventSink | None = None,
) -> TransitionResult:
    """Register a new attempt in COLD before physical staging.

    ``state_epoch``, ``lease_epoch``, and generations start at the controller
    floors, so callers must read them from the returned record, not assume zero.
    """
    if not _is_nonneg_int(now_ms):
        return _reject(state, "invalid_timestamp")
    if (
        not _is_pos_int(ttl_ms)
        or not _is_nonneg_int(resident_bytes)
        or not _is_int(projected_net_reclaim_bytes)
    ):
        return _reject(state, "invalid_attempt_parameters")
    if state.get_attempt(attempt_id) is not None:
        return _reject(state, "duplicate_attempt_id")
    if logical_session_count(state) >= effective_logical_capacity(state):
        return _reject(state, "logical_capacity_exceeded")
    # Hard freeze sheds new interactive admissions before compromising witness or wakes.
    p_decision = pressure_decision(
        state.pressure, now_ms=now_ms, config=state.pressure_config, max_psi_age_ms=max_psi_age_ms
    )
    if not p_decision.allow_new_admissions and not capabilities.is_witness:
        return _reject(state, _shed_reason(p_decision))

    rec = AttemptRecord(
        attempt_id=attempt_id,
        attempt_pseudonym=attempt_pseudonym,
        tenant_id=tenant_id,
        capabilities=capabilities,
        state=HibernationState.COLD,
        state_epoch=state.epoch_floor,
        lease_epoch=state.lease_epoch_floor,
        incarnation_id=state.next_incarnation_id,
        epoch_floor=state.epoch_floor,
        generation_floor=state.generation_floor,
        latest_generation=state.generation_floor,
        highest_reserved_generation=state.generation_floor,
        created_at_ms=now_ms,
        expires_at_ms=now_ms + ttl_ms,
        resident_bytes=resident_bytes,
        projected_net_reclaim_bytes=projected_net_reclaim_bytes,
        last_activity_at_ms=now_ms,
        last_completed_op_at_ms=now_ms,
        current_grace_ms=state.dwell_config.initial_hinted_grace_ms,
    )
    next_state = replace(
        _put_attempt(state, rec), next_incarnation_id=state.next_incarnation_id + 1
    )
    next_state, ev = _emit(
        next_state,
        attempt=rec,
        from_state=HibernationState.COLD,
        to_state=HibernationState.COLD,
        reason="admitted_cold",
        now_ms=now_ms,
        tier=SnapshotTier.NONE,
        delta=ResourceDelta(),
    )
    return _deliver(next_state, reason="admitted_cold", events=(ev,), sink=sink)


def stage_warm_ready(
    state: ControllerState,
    attempt_id: str,
    *,
    expected_epoch: int,
    now_ms: int,
    max_psi_age_ms: int | None = None,
    sink: EventSink | None = None,
) -> TransitionResult:
    """Reserve an active physical token and base pin: COLD -> WARM_READY."""
    if not _is_nonneg_int(now_ms):
        return _reject(state, "invalid_timestamp")
    if not _is_nonneg_int(expected_epoch):
        return _reject(state, "invalid_epoch")
    rec = state.get_attempt(attempt_id)
    if rec is None:
        return _reject(state, "unknown_attempt")
    if rec.state != HibernationState.COLD:
        return _reject(state, "invalid_state")
    if expected_epoch != rec.state_epoch:
        return _reject(state, "stale_epoch")
    if rec.delete_pending:
        return _reject(state, "delete_pending")
    if now_ms >= rec.expires_at_ms:
        return _reject(state, "expired")
    p_decision = pressure_decision(
        state.pressure, now_ms=now_ms, config=state.pressure_config, max_psi_age_ms=max_psi_age_ms
    )
    if not p_decision.allow_new_admissions and not rec.capabilities.is_witness:
        return _reject(state, _shed_reason(p_decision))
    if not state.base_exists:
        return _reject(state, "missing_base_dependency")
    if state.active_tokens_free < 1:
        return _reject(state, "no_active_token")
    # Prioritize queued interactive wakes over new interactive cold starts for the last token.
    if not rec.capabilities.is_witness and state.active_tokens_free <= _queued_wake_count(
        state, now_ms
    ):
        return _reject(state, "queued_wakes_prioritized")

    updated = replace(
        rec,
        state=HibernationState.WARM_READY,
        state_epoch=rec.state_epoch + 1,
        lease_epoch=rec.lease_epoch + 1,
        runnable_vms=1,
        active_token_held=True,
        pin_base=True,
        last_activity_at_ms=max(rec.last_activity_at_ms, now_ms),
        last_completed_op_at_ms=max(rec.last_completed_op_at_ms, now_ms),
    )
    next_state = replace(
        _put_attempt(state, updated),
        active_tokens_free=state.active_tokens_free - 1,
        base_pinned_refs=state.base_pinned_refs + 1,
    )
    delta = ResourceDelta(
        active_tokens_delta=-1,
        resident_bytes_delta=updated.resident_bytes,
        base_pins_delta=1,
    )
    next_state, ev = _emit(
        next_state,
        attempt=updated,
        from_state=HibernationState.COLD,
        to_state=HibernationState.WARM_READY,
        reason="warm_staged",
        now_ms=now_ms,
        tier=SnapshotTier.NONE,
        delta=delta,
    )
    return _deliver(next_state, reason="warm_staged", events=(ev,), sink=sink)


def activate_exec(
    state: ControllerState,
    attempt_id: str,
    *,
    expected_epoch: int,
    now_ms: int,
    in_flight_ops: int = 1,
    reason: str = "exec_started",
    sink: EventSink | None = None,
) -> TransitionResult:
    """Transition WARM_READY or THINK_IDLE into ACTIVE_EXEC with CAS epoch check."""
    if not _is_nonneg_int(now_ms):
        return _reject(state, "invalid_timestamp")
    if not _is_nonneg_int(expected_epoch):
        return _reject(state, "invalid_epoch")
    if not _is_nonneg_int(in_flight_ops):
        return _reject(state, "invalid_op_count")
    rec = state.get_attempt(attempt_id)
    if rec is None:
        return _reject(state, "unknown_attempt")
    if rec.state not in (HibernationState.WARM_READY, HibernationState.THINK_IDLE):
        return _reject(state, "invalid_state")
    if expected_epoch != rec.state_epoch:
        return _reject(state, "stale_epoch")
    if rec.delete_pending:
        return _reject(state, "delete_pending")
    if now_ms >= rec.expires_at_ms:
        return _reject(state, "expired")

    prev = rec.state
    next_wm = rec.ended_turn_watermark
    next_ended = rec.ended_turns
    if prev == HibernationState.THINK_IDLE and rec.active_turn_seq is not None:
        next_wm, next_ended = _record_ended_turn(next_wm, next_ended, rec.active_turn_seq)
    next_unhinted_turn = rec.unhinted_turn_id + (1 if in_flight_ops > 0 else 0)

    updated = replace(
        rec,
        state=HibernationState.ACTIVE_EXEC,
        state_epoch=rec.state_epoch + 1,
        runnable_vms=1,
        in_flight_ops=in_flight_ops,
        activity_generation=rec.activity_generation + 1,
        last_activity_at_ms=max(rec.last_activity_at_ms, now_ms),
        last_completed_op_at_ms=max(rec.last_completed_op_at_ms, now_ms),
        idle_since_ms=None,
        hinted_expected_wait_ms=0,
        active_turn_seq=None,
        unhinted_turn_id=next_unhinted_turn,
        ended_turn_watermark=next_wm,
        ended_turns=next_ended,
    )
    next_state = _put_attempt(state, updated)
    next_state, ev = _emit(
        next_state,
        attempt=updated,
        from_state=prev,
        to_state=HibernationState.ACTIVE_EXEC,
        reason=reason,
        now_ms=now_ms,
        tier=SnapshotTier.NONE,
        delta=ResourceDelta(),
    )
    return _deliver(next_state, reason=reason, events=(ev,), sink=sink)


def begin_op(
    state: ControllerState,
    attempt_id: str,
    *,
    expected_epoch: int,
    now_ms: int,
    op_count: int = 1,
    sink: EventSink | None = None,
) -> TransitionResult:
    """Record start of an active guest operation in ACTIVE_EXEC with CAS epoch check."""
    if not _is_nonneg_int(now_ms):
        return _reject(state, "invalid_timestamp")
    if not _is_nonneg_int(expected_epoch):
        return _reject(state, "invalid_epoch")
    if not _is_pos_int(op_count):
        return _reject(state, "invalid_op_count")
    rec = state.get_attempt(attempt_id)
    if rec is None:
        return _reject(state, "unknown_attempt")
    if rec.state != HibernationState.ACTIVE_EXEC:
        return _reject(state, "invalid_state")
    if expected_epoch != rec.state_epoch:
        return _reject(state, "stale_epoch")
    if rec.delete_pending:
        return _reject(state, "delete_pending")
    if now_ms >= rec.expires_at_ms:
        return _reject(state, "expired")

    updated = replace(
        rec,
        state_epoch=rec.state_epoch + 1,
        in_flight_ops=rec.in_flight_ops + op_count,
        activity_generation=rec.activity_generation + 1,
        last_activity_at_ms=max(rec.last_activity_at_ms, now_ms),
        unhinted_turn_id=rec.unhinted_turn_id + 1,
    )
    next_state = _put_attempt(state, updated)
    next_state, ev = _emit(
        next_state,
        attempt=updated,
        from_state=HibernationState.ACTIVE_EXEC,
        to_state=HibernationState.ACTIVE_EXEC,
        reason="op_started",
        now_ms=now_ms,
        tier=SnapshotTier.NONE,
        delta=ResourceDelta(),
    )
    return _deliver(next_state, reason="op_started", events=(ev,), sink=sink)


def end_op(
    state: ControllerState,
    attempt_id: str,
    *,
    expected_epoch: int,
    now_ms: int,
    op_count: int = 1,
    projected_net_reclaim_bytes: int | None = None,
    sink: EventSink | None = None,
) -> TransitionResult:
    """Record completion of active guest operation(s) in ACTIVE_EXEC with CAS epoch check."""
    if not _is_nonneg_int(now_ms):
        return _reject(state, "invalid_timestamp")
    if not _is_nonneg_int(expected_epoch):
        return _reject(state, "invalid_epoch")
    if not _is_pos_int(op_count):
        return _reject(state, "invalid_op_count")
    if projected_net_reclaim_bytes is not None and not _is_int(projected_net_reclaim_bytes):
        return _reject(state, "invalid_attempt_parameters")
    rec = state.get_attempt(attempt_id)
    if rec is None:
        return _reject(state, "unknown_attempt")
    if rec.state != HibernationState.ACTIVE_EXEC:
        return _reject(state, "invalid_state")
    if expected_epoch != rec.state_epoch:
        return _reject(state, "stale_epoch")
    if rec.delete_pending:
        return _reject(state, "delete_pending")
    if now_ms >= rec.expires_at_ms:
        return _reject(state, "expired")
    if rec.in_flight_ops < op_count:
        return _reject(state, "no_in_flight_ops")

    updated = replace(
        rec,
        state_epoch=rec.state_epoch + 1,
        in_flight_ops=rec.in_flight_ops - op_count,
        activity_generation=rec.activity_generation + 1,
        last_activity_at_ms=max(rec.last_activity_at_ms, now_ms),
        last_completed_op_at_ms=max(rec.last_completed_op_at_ms, now_ms),
        projected_net_reclaim_bytes=(
            rec.projected_net_reclaim_bytes
            if projected_net_reclaim_bytes is None
            else projected_net_reclaim_bytes
        ),
    )
    next_state = _put_attempt(state, updated)
    next_state, ev = _emit(
        next_state,
        attempt=updated,
        from_state=HibernationState.ACTIVE_EXEC,
        to_state=HibernationState.ACTIVE_EXEC,
        reason="op_completed",
        now_ms=now_ms,
        tier=SnapshotTier.NONE,
        delta=ResourceDelta(),
    )
    return _deliver(next_state, reason="op_completed", events=(ev,), sink=sink)


def record_completed_op(
    state: ControllerState,
    attempt_id: str,
    *,
    expected_epoch: int,
    now_ms: int,
    remaining_in_flight_ops: int | None = None,
    projected_net_reclaim_bytes: int | None = None,
) -> TransitionResult:
    """Record completion of a guest operation without changing lifecycle phase.

    Omitting ``remaining_in_flight_ops`` completes exactly one op, so unrelated
    concurrent ops are never cleared implicitly. An explicit count may not exceed
    the current one. Rejects when no op is running, whatever count is supplied.
    Always advances ``state_epoch``, so replays fail CAS.
    """
    if not _is_nonneg_int(now_ms):
        return _reject(state, "invalid_timestamp")
    if not _is_nonneg_int(expected_epoch):
        return _reject(state, "invalid_epoch")
    if remaining_in_flight_ops is not None and not _is_nonneg_int(remaining_in_flight_ops):
        return _reject(state, "invalid_op_count")
    if projected_net_reclaim_bytes is not None and not _is_int(projected_net_reclaim_bytes):
        return _reject(state, "invalid_attempt_parameters")
    rec = state.get_attempt(attempt_id)
    if rec is None:
        return _reject(state, "unknown_attempt")
    if rec.state != HibernationState.ACTIVE_EXEC:
        return _reject(state, "invalid_state")
    if expected_epoch != rec.state_epoch:
        return _reject(state, "stale_epoch")
    if rec.delete_pending:
        return _reject(state, "delete_pending")
    if now_ms >= rec.expires_at_ms:
        return _reject(state, "expired")
    if rec.in_flight_ops < 1:
        return _reject(state, "no_in_flight_ops")
    if remaining_in_flight_ops is None:
        next_in_flight = rec.in_flight_ops - 1
    elif remaining_in_flight_ops > rec.in_flight_ops:
        return _reject(state, "invalid_op_count")
    else:
        next_in_flight = remaining_in_flight_ops
    updated = replace(
        rec,
        state_epoch=rec.state_epoch + 1,
        in_flight_ops=next_in_flight,
        activity_generation=rec.activity_generation + 1,
        unhinted_turn_id=rec.unhinted_turn_id + 1,
        last_activity_at_ms=max(rec.last_activity_at_ms, now_ms),
        last_completed_op_at_ms=max(rec.last_completed_op_at_ms, now_ms),
        projected_net_reclaim_bytes=(
            rec.projected_net_reclaim_bytes
            if projected_net_reclaim_bytes is None
            else projected_net_reclaim_bytes
        ),
    )
    return TransitionResult(
        state=_put_attempt(state, updated),
        accepted=True,
        reason="op_completed",
        events=(),
    )


def apply_think_hint(
    state: ControllerState,
    hint: ThinkHint,
    *,
    sink: EventSink | None = None,
) -> TransitionResult:
    """Process an authenticated think-time hint (start|end).

    Enforces tenant binding, stale-epoch rejection, request_id deduplication,
    bounded turn watermarks, activity-generation fencing, stale-END rejection,
    delayed-START suppression after end/wake/activity, witness exclusion, and
    strict TTL non-extension.
    """
    if (
        not _is_nonneg_int(hint.received_at_ms)
        or not _is_nonneg_int(hint.expected_wait_ms)
        or not _is_pos_int(hint.turn_seq)
        or not _is_nonneg_int(hint.lease_epoch)
        or (hint.activity_generation is not None and not _is_nonneg_int(hint.activity_generation))
    ):
        return _reject(state, "invalid_hint_parameters")

    rec = state.get_attempt(hint.attempt_id)
    if rec is None:
        return _reject(state, "unknown_attempt")
    if hint.tenant_id != rec.tenant_id:
        return _reject(state, "tenant_mismatch")
    if rec.state in TERMINAL_STATES:
        return _reject(state, "terminal_state")
    if rec.delete_pending:
        return _reject(state, "delete_pending")
    if hint.lease_epoch != rec.lease_epoch:
        return _reject(state, "stale_epoch")
    if hint.request_id in rec.seen_hint_request_ids:
        return _reject(state, "duplicate_request")
    if hint.received_at_ms >= rec.expires_at_ms:
        return _reject(state, "expired")

    seen = _remember_hint_id(rec.seen_hint_request_ids, hint.request_id)

    if hint.phase == ThinkPhase.START:
        eligibility = check_hibernation_eligibility(rec.capabilities)
        if eligibility != EligibilityDenial.ELIGIBLE:
            return _reject(state, eligibility.value)
        if hint.turn_seq < rec.highest_turn_seq or rec.is_turn_ended(hint.turn_seq):
            return TransitionResult(
                state=_put_attempt(state, replace(rec, seen_hint_request_ids=seen)),
                accepted=False,
                reason="delayed_start_after_end",
                events=(),
            )
        if (
            hint.activity_generation is not None
            and hint.activity_generation != rec.activity_generation
        ):
            return TransitionResult(
                state=_put_attempt(state, replace(rec, seen_hint_request_ids=seen)),
                accepted=False,
                reason="stale_activity_generation",
                events=(),
            )
        if hint.received_at_ms < rec.last_activity_at_ms:
            return TransitionResult(
                state=_put_attempt(state, replace(rec, seen_hint_request_ids=seen)),
                accepted=False,
                reason="delayed_start_before_activity",
                events=(),
            )
        if rec.last_wake_at_ms is not None and hint.received_at_ms <= rec.last_wake_at_ms:
            return TransitionResult(
                state=_put_attempt(state, replace(rec, seen_hint_request_ids=seen)),
                accepted=False,
                reason="delayed_start_after_wake",
                events=(),
            )
        if rec.in_flight_ops > 0:
            return TransitionResult(
                state=_put_attempt(state, replace(rec, seen_hint_request_ids=seen)),
                accepted=False,
                reason="unresolved_guest_requests",
                events=(),
            )
        if rec.state != HibernationState.ACTIVE_EXEC:
            return TransitionResult(
                state=_put_attempt(state, replace(rec, seen_hint_request_ids=seen)),
                accepted=False,
                reason="not_active_exec",
                events=(),
            )

        updated = replace(
            rec,
            state=HibernationState.THINK_IDLE,
            state_epoch=rec.state_epoch + 1,
            idle_since_ms=hint.received_at_ms,
            active_turn_seq=hint.turn_seq,
            highest_turn_seq=max(rec.highest_turn_seq, hint.turn_seq),
            hinted_expected_wait_ms=hint.expected_wait_ms,
            seen_hint_request_ids=seen,
            # expires_at_ms is intentionally untouched: hints never extend absolute TTL.
        )
        next_state = _put_attempt(state, updated)
        next_state, ev = _emit(
            next_state,
            attempt=updated,
            from_state=HibernationState.ACTIVE_EXEC,
            to_state=HibernationState.THINK_IDLE,
            reason="think_hint_start",
            now_ms=hint.received_at_ms,
            tier=SnapshotTier.NONE,
            delta=ResourceDelta(),
        )
        return _deliver(next_state, reason="think_hint_start", events=(ev,), sink=sink)

    # ThinkPhase.END: reject stale END for older turns or already-ended turns.
    if hint.turn_seq < rec.highest_turn_seq:
        next_wm, next_ended = _record_ended_turn(
            rec.ended_turn_watermark, rec.ended_turns, hint.turn_seq
        )
        return TransitionResult(
            state=_put_attempt(
                state,
                replace(
                    rec,
                    seen_hint_request_ids=seen,
                    ended_turn_watermark=next_wm,
                    ended_turns=next_ended,
                ),
            ),
            accepted=False,
            reason="stale_turn_end",
            events=(),
        )
    if rec.is_turn_ended(hint.turn_seq):
        return TransitionResult(
            state=_put_attempt(state, replace(rec, seen_hint_request_ids=seen)),
            accepted=False,
            reason="turn_already_ended",
            events=(),
        )

    next_wm, next_ended = _record_ended_turn(
        rec.ended_turn_watermark, rec.ended_turns, hint.turn_seq
    )
    highest = max(rec.highest_turn_seq, hint.turn_seq)
    base_updated = replace(
        rec,
        ended_turn_watermark=next_wm,
        ended_turns=next_ended,
        highest_turn_seq=highest,
        seen_hint_request_ids=seen,
        hinted_expected_wait_ms=0,
    )
    next_state = _put_attempt(state, base_updated)

    if rec.state == HibernationState.THINK_IDLE:
        woke = replace(
            base_updated,
            state=HibernationState.ACTIVE_EXEC,
            state_epoch=rec.state_epoch + 1,
            idle_since_ms=None,
            active_turn_seq=None,
            activity_generation=rec.activity_generation + 1,
            last_activity_at_ms=max(rec.last_activity_at_ms, hint.received_at_ms),
            last_completed_op_at_ms=max(rec.last_completed_op_at_ms, hint.received_at_ms),
            last_wake_at_ms=hint.received_at_ms,
        )
        next_state = _put_attempt(next_state, woke)
        next_state, ev = _emit(
            next_state,
            attempt=woke,
            from_state=HibernationState.THINK_IDLE,
            to_state=HibernationState.ACTIVE_EXEC,
            reason="think_hint_end_prewake",
            now_ms=hint.received_at_ms,
            tier=SnapshotTier.NONE,
            delta=ResourceDelta(),
        )
        return _deliver(next_state, reason="think_hint_end_prewake", events=(ev,), sink=sink)

    if rec.state in (
        HibernationState.HIBERNATING,
        HibernationState.HIBERNATED_RAM,
        HibernationState.HIBERNATED_NVME,
        HibernationState.THAWING,
    ):
        return request_wake(
            next_state,
            hint.attempt_id,
            now_ms=hint.received_at_ms,
            reason="think_hint_end_prewake",
            sink=sink,
        )

    # ACTIVE_EXEC or WARM_READY: seal turn so any delayed START is ignored.
    return TransitionResult(
        state=next_state,
        accepted=True,
        reason="think_hint_end_sealed",
        events=(),
    )


def apply_fallback_idle(
    state: ControllerState,
    attempt_id: str,
    *,
    expected_epoch: int,
    now_ms: int,
    idle_barrier_confirmed: bool,
    sink: EventSink | None = None,
) -> TransitionResult:
    """Hint-loss fallback: ACTIVE_EXEC -> THINK_IDLE only after 5s + explicit idle barrier."""
    if not _is_nonneg_int(now_ms):
        return _reject(state, "invalid_timestamp")
    if not _is_nonneg_int(expected_epoch):
        return _reject(state, "invalid_epoch")
    rec = state.get_attempt(attempt_id)
    if rec is None:
        return _reject(state, "unknown_attempt")
    if rec.state != HibernationState.ACTIVE_EXEC:
        return _reject(state, "invalid_state")
    if expected_epoch != rec.state_epoch:
        return _reject(state, "stale_epoch")
    if rec.delete_pending:
        return _reject(state, "delete_pending")
    if now_ms >= rec.expires_at_ms:
        return _reject(state, "expired")
    eligibility = check_hibernation_eligibility(rec.capabilities)
    if eligibility != EligibilityDenial.ELIGIBLE:
        return _reject(state, eligibility.value)
    if idle_barrier_confirmed is not True:
        return _reject(state, "idle_barrier_unconfirmed")
    if rec.in_flight_ops > 0:
        return _reject(state, "unresolved_guest_requests")
    if now_ms - rec.last_completed_op_at_ms < state.dwell_config.fallback_idle_ms:
        return _reject(state, "fallback_threshold_not_met")

    updated = replace(
        rec,
        state=HibernationState.THINK_IDLE,
        state_epoch=rec.state_epoch + 1,
        idle_since_ms=rec.last_completed_op_at_ms,
        active_turn_seq=None,
    )
    next_state = _put_attempt(state, updated)
    next_state, ev = _emit(
        next_state,
        attempt=updated,
        from_state=HibernationState.ACTIVE_EXEC,
        to_state=HibernationState.THINK_IDLE,
        reason="fallback_idle_barrier",
        now_ms=now_ms,
        tier=SnapshotTier.NONE,
        delta=ResourceDelta(),
    )
    return _deliver(next_state, reason="fallback_idle_barrier", events=(ev,), sink=sink)


def evaluate_hibernation_policy(
    state: ControllerState,
    attempt_id: str,
    *,
    now_ms: int,
    has_zram: bool = False,
    fallback_predicted_wait_ms: int = 0,
    max_psi_age_ms: int | None = None,
) -> HibernationDecision:
    """Pure adaptive dwell, grace, profitability, and tier-selection policy."""
    cfg = state.dwell_config
    p99 = rolling_p99_rtt_ms(state.rtt_samples_ms, cfg.default_rtt_p99_ms)
    min_wait = math.ceil(cfg.wait_to_rtt_multiplier * p99)

    def _deny(
        reason: str, grace: int = cfg.initial_hinted_grace_ms, pred: int = 0
    ) -> HibernationDecision:
        return HibernationDecision(
            should_hibernate=False,
            reason=reason,
            recommended_tier=SnapshotTier.NONE,
            effective_grace_ms=grace,
            predicted_remaining_wait_ms=pred,
            min_profitable_wait_ms=min_wait,
        )

    if not _is_nonneg_int(now_ms):
        return _deny("invalid_timestamp")
    if not _is_nonneg_int(fallback_predicted_wait_ms):
        return _deny("invalid_wait_prediction")

    rec = state.get_attempt(attempt_id)
    if rec is None:
        return _deny("unknown_attempt")
    eligibility = check_hibernation_eligibility(rec.capabilities)
    if eligibility != EligibilityDenial.ELIGIBLE:
        return _deny(eligibility.value, rec.current_grace_ms)
    if rec.state != HibernationState.THINK_IDLE:
        return _deny("not_think_idle", rec.current_grace_ms)
    if rec.delete_pending:
        return _deny("delete_pending", rec.current_grace_ms)
    if now_ms >= rec.expires_at_ms:
        return _deny("expired", rec.current_grace_ms)
    if rec.in_flight_ops > 0:
        return _deny("unresolved_guest_requests", rec.current_grace_ms)
    if _captures_used_for_current_turn(rec) >= cfg.max_captures_per_turn:
        return _deny("max_captures_per_turn_reached", rec.current_grace_ms)

    if rec.last_thaw_at_ms is not None and (now_ms - rec.last_thaw_at_ms) < cfg.min_active_dwell_ms:
        return _deny("min_active_dwell_not_met", rec.current_grace_ms)

    idle_since = rec.idle_since_ms if rec.idle_since_ms is not None else now_ms
    idle_duration = max(0, now_ms - idle_since)
    if idle_duration < rec.current_grace_ms:
        return _deny("grace_window_active", rec.current_grace_ms)

    if rec.hinted_expected_wait_ms > 0:
        predicted_remaining = max(0, rec.hinted_expected_wait_ms - idle_duration)
    else:
        predicted_remaining = fallback_predicted_wait_ms

    if predicted_remaining <= min_wait:
        return _deny("wait_below_3x_p99_rtt", rec.current_grace_ms, predicted_remaining)

    p_dec = pressure_decision(
        state.pressure, now_ms=now_ms, config=state.pressure_config, max_psi_age_ms=max_psi_age_ms
    )
    if p_dec.mode == PressureMode.HARD_FREEZE:
        return _deny("hard_freeze", rec.current_grace_ms, predicted_remaining)

    # Skip when capacity plentiful + PSI low + no queued demand (backlog counts as pressure).
    has_demand_pressure = (
        p_dec.reclaim_think_idle
        or p_dec.admission_pressure
        or state.active_tokens_free < cfg.plentiful_free_active_tokens
    )
    if p_dec.mode == PressureMode.NORMAL and not has_demand_pressure:
        return _deny("capacity_plentiful", rec.current_grace_ms, predicted_remaining)

    if state.pressure.mem_pressure_active and rec.projected_net_reclaim_bytes <= 0:
        return _deny("non_positive_net_reclaim", rec.current_grace_ms, predicted_remaining)

    if state.sleep_tokens_free < 1:
        return _deny("no_sleep_token", rec.current_grace_ms, predicted_remaining)

    # Select destination tier respecting memory pressure, ramdisk free space, and IO state.
    if p_dec.prefer_compressed_ram and has_zram:
        tier = SnapshotTier.RAM_ZRAM
    elif state.pressure.mem_pressure_active:
        if p_dec.allow_disk_capture:
            tier = SnapshotTier.NVME
        elif has_zram:
            tier = SnapshotTier.RAM_ZRAM
        else:
            return _deny(
                "no_safe_tier_under_mem_pressure", rec.current_grace_ms, predicted_remaining
            )
    elif has_zram:
        tier = SnapshotTier.RAM_ZRAM
    elif p_dec.allow_ram_tmpfs:
        tier = SnapshotTier.RAM_TMPFS
    elif p_dec.allow_disk_capture:
        tier = SnapshotTier.NVME
    else:
        return _deny("ramdisk_space_low", rec.current_grace_ms, predicted_remaining)

    return HibernationDecision(
        should_hibernate=True,
        reason="eligible_for_hibernation",
        recommended_tier=tier,
        effective_grace_ms=rec.current_grace_ms,
        predicted_remaining_wait_ms=predicted_remaining,
        min_profitable_wait_ms=min_wait,
    )


def select_reclaim_plan(
    state: ControllerState,
    *,
    now_ms: int | None = None,
    max_psi_age_ms: int | None = None,
) -> ReclaimPlan:
    """Reclaim unpinned cache first; under non-frozen pressure return oldest eligible THINK_IDLE."""
    if now_ms is not None and not _is_nonneg_int(now_ms):
        return ReclaimPlan(reclaim_unpinned_cache=True, candidate_attempt_ids=())

    p_dec = pressure_decision(
        state.pressure, now_ms=now_ms, config=state.pressure_config, max_psi_age_ms=max_psi_age_ms
    )
    if not p_dec.reclaim_think_idle:
        # Under HARD_FREEZE, still reclaim unpinned cache while never recommending new captures.
        return ReclaimPlan(
            reclaim_unpinned_cache=p_dec.reclaim_unpinned_cache,
            candidate_attempt_ids=(),
        )

    candidates: list[AttemptRecord] = []
    for rec in state.attempt_records():
        if rec.state != HibernationState.THINK_IDLE:
            continue
        if rec.delete_pending or rec.in_flight_ops > 0:
            continue
        if now_ms is not None and now_ms >= rec.expires_at_ms:
            continue
        if check_hibernation_eligibility(rec.capabilities) != EligibilityDenial.ELIGIBLE:
            continue
        if state.pressure.mem_pressure_active and rec.projected_net_reclaim_bytes <= 0:
            continue
        candidates.append(rec)

    candidates.sort(
        key=lambda item: (
            item.idle_since_ms if item.idle_since_ms is not None else item.created_at_ms,
            item.attempt_id,
        )
    )
    return ReclaimPlan(
        reclaim_unpinned_cache=p_dec.reclaim_unpinned_cache,
        candidate_attempt_ids=tuple(item.attempt_id for item in candidates),
    )


def begin_hibernation(
    state: ControllerState,
    attempt_id: str,
    *,
    expected_epoch: int,
    target_tier: SnapshotTier,
    estimated_sleep_bytes: int,
    now_ms: int,
    capture_generation: int | None = None,
    max_psi_age_ms: int | None = None,
    sink: EventSink | None = None,
) -> TransitionResult:
    """Reserve sleep token, monotonic generation, and (for NVMe) writer lease before pause.

    An NVMe capture larger than the write bucket is paced: drain the remainder with
    ``debit_capture_chunk`` before ``commit_hibernation``. If the snapshot outgrows
    ``estimated_sleep_bytes``, raise the budget with ``extend_capture_budget`` first.
    Generations reserved by aborted captures are never issued again.
    """
    if not _is_nonneg_int(now_ms):
        return _reject(state, "invalid_timestamp")
    if not _is_nonneg_int(expected_epoch):
        return _reject(state, "invalid_epoch")
    rec = state.get_attempt(attempt_id)
    if rec is None:
        return _reject(state, "unknown_attempt")
    if rec.state != HibernationState.THINK_IDLE:
        return _reject(state, "invalid_state")
    if expected_epoch != rec.state_epoch:
        return _reject(state, "stale_epoch")
    if rec.delete_pending:
        return _reject(state, "delete_pending")
    if now_ms >= rec.expires_at_ms:
        return _reject(state, "expired")
    eligibility = check_hibernation_eligibility(rec.capabilities)
    if eligibility != EligibilityDenial.ELIGIBLE:
        return _reject(state, eligibility.value)
    if rec.in_flight_ops > 0:
        return _reject(state, "unresolved_guest_requests")
    if _captures_used_for_current_turn(rec) >= state.dwell_config.max_captures_per_turn:
        return _reject(state, "max_captures_per_turn_reached")
    if not _is_capture_tier(target_tier) or not _is_nonneg_int(estimated_sleep_bytes):
        return _reject(state, "invalid_target_tier")
    gen_high = max(rec.latest_generation, rec.highest_reserved_generation)
    if capture_generation is not None:
        if not _is_pos_int(capture_generation) or capture_generation <= gen_high:
            return _reject(state, "stale_capture_generation")
        reserved_gen = capture_generation
    else:
        reserved_gen = gen_high + 1

    if not state.base_exists or not rec.pin_base:
        return _reject(state, "missing_base_dependency")
    if state.sleep_tokens_free < 1:
        return _reject(state, "no_sleep_token")

    p_dec = pressure_decision(
        state.pressure, now_ms=now_ms, config=state.pressure_config, max_psi_age_ms=max_psi_age_ms
    )
    if p_dec.mode == PressureMode.HARD_FREEZE:
        return _reject(state, "hard_freeze")
    if target_tier == SnapshotTier.NVME and not p_dec.allow_disk_capture:
        return _reject(state, "disk_capture_blocked")
    if target_tier == SnapshotTier.RAM_TMPFS:
        if state.pressure.mem_pressure_active:
            return _reject(state, "tmpfs_blocked_under_mem_pressure")
        if not p_dec.allow_ram_tmpfs:
            return _reject(state, "ramdisk_space_low")

    next_pressure = state.pressure
    writer_lease: int | None = None
    capture_remaining_mib = 0.0
    if target_tier == SnapshotTier.NVME:
        lease_res = acquire_disk_writer(
            state.pressure,
            estimated_sleep_bytes / _BYTES_PER_MIB,
            state.pressure_config,
            now_ms=now_ms,
            max_psi_age_ms=max_psi_age_ms,
            allow_chunked=True,
        )
        if not lease_res.acquired:
            return _reject(state, lease_res.reason)
        next_pressure = lease_res.state
        writer_lease = lease_res.lease_token
        capture_remaining_mib = lease_res.remaining_mib

    updated = replace(
        rec,
        state=HibernationState.HIBERNATING,
        state_epoch=rec.state_epoch + 1,
        target_tier=target_tier,
        sleep_bytes=estimated_sleep_bytes,
        sleep_tokens_held=rec.sleep_tokens_held + 1,
        pending_capture_generation=reserved_gen,
        highest_reserved_generation=reserved_gen,
        disk_writer_lease=writer_lease,
        capture_remaining_mib=capture_remaining_mib,
        early_wake_penalized=False,
        paused=False,
        committed=False,
        wake_pending=False,
    )
    next_state = replace(
        _put_attempt(state, updated),
        sleep_tokens_free=state.sleep_tokens_free - 1,
        pressure=next_pressure,
    )
    delta = ResourceDelta(
        sleep_tokens_delta=-1,
        sleep_bytes_delta=estimated_sleep_bytes,
    )
    next_state, ev = _emit(
        next_state,
        attempt=updated,
        from_state=HibernationState.THINK_IDLE,
        to_state=HibernationState.HIBERNATING,
        reason="hibernation_reserved",
        now_ms=now_ms,
        tier=target_tier,
        delta=delta,
    )
    return _deliver(next_state, reason="hibernation_reserved", events=(ev,), sink=sink)


def mark_hibernation_paused(
    state: ControllerState,
    attempt_id: str,
    *,
    expected_epoch: int,
    now_ms: int,
    sink: EventSink | None = None,
) -> TransitionResult:
    """Mark VM paused during HIBERNATING (crossing the pre-pause cancellation boundary)."""
    if not _is_nonneg_int(now_ms):
        return _reject(state, "invalid_timestamp")
    if not _is_nonneg_int(expected_epoch):
        return _reject(state, "invalid_epoch")
    rec = state.get_attempt(attempt_id)
    if rec is None:
        return _reject(state, "unknown_attempt")
    if rec.state != HibernationState.HIBERNATING or rec.paused:
        return _reject(state, "invalid_state")
    if expected_epoch != rec.state_epoch:
        return _reject(state, "stale_epoch")
    if rec.delete_pending:
        return _reject(state, "delete_pending")
    if now_ms >= rec.expires_at_ms:
        return _reject(state, "expired")

    updated = replace(
        rec,
        state_epoch=rec.state_epoch + 1,
        paused=True,
        runnable_vms=0,
    )
    next_state = _put_attempt(state, updated)
    next_state, ev = _emit(
        next_state,
        attempt=updated,
        from_state=HibernationState.HIBERNATING,
        to_state=HibernationState.HIBERNATING,
        reason="hibernation_paused",
        now_ms=now_ms,
        tier=updated.target_tier,
        delta=ResourceDelta(),
    )
    return _deliver(next_state, reason="hibernation_paused", events=(ev,), sink=sink)


def request_wake(
    state: ControllerState,
    attempt_id: str,
    *,
    now_ms: int,
    reason: str = "exec_wake",
    start_op: bool = False,
    sink: EventSink | None = None,
) -> TransitionResult:
    """Handle wake demand across ACTIVE_EXEC, THINK_IDLE, HIBERNATING, HIBERNATED_*, THAWING.

    Pre-pause HIBERNATING cancels immediately and doubles grace; post-pause
    HIBERNATING coalesces behind commit and charges early-wake grace doubling at
    most once per capture (no wake-storm compounding).
    """
    if not _is_nonneg_int(now_ms):
        return _reject(state, "invalid_timestamp")
    rec = state.get_attempt(attempt_id)
    if rec is None:
        return _reject(state, "unknown_attempt")
    if rec.state in TERMINAL_STATES:
        return _reject(state, "terminal_state")
    if rec.delete_pending:
        return _reject(state, "delete_pending")
    if now_ms >= rec.expires_at_ms:
        return _reject(state, "expired")

    if rec.state == HibernationState.ACTIVE_EXEC:
        updated = replace(
            rec,
            # Starting an op must invalidate every outstanding CAS epoch.
            state_epoch=rec.state_epoch + (1 if start_op else 0),
            in_flight_ops=rec.in_flight_ops + (1 if start_op else 0),
            activity_generation=rec.activity_generation + 1,
            last_activity_at_ms=max(rec.last_activity_at_ms, now_ms),
            last_completed_op_at_ms=max(rec.last_completed_op_at_ms, now_ms),
            last_wake_at_ms=now_ms,
            unhinted_turn_id=rec.unhinted_turn_id + (1 if start_op else 0),
        )
        return TransitionResult(
            state=_put_attempt(state, updated),
            accepted=True,
            reason="already_active",
            events=(),
        )

    if rec.state == HibernationState.THINK_IDLE:
        next_wm = rec.ended_turn_watermark
        next_ended = rec.ended_turns
        if rec.active_turn_seq is not None:
            next_wm, next_ended = _record_ended_turn(next_wm, next_ended, rec.active_turn_seq)
        updated = replace(
            rec,
            state=HibernationState.ACTIVE_EXEC,
            state_epoch=rec.state_epoch + 1,
            in_flight_ops=rec.in_flight_ops + (1 if start_op else 0),
            activity_generation=rec.activity_generation + 1,
            idle_since_ms=None,
            active_turn_seq=None,
            hinted_expected_wait_ms=0,
            last_activity_at_ms=max(rec.last_activity_at_ms, now_ms),
            last_completed_op_at_ms=max(rec.last_completed_op_at_ms, now_ms),
            last_wake_at_ms=now_ms,
            unhinted_turn_id=rec.unhinted_turn_id + (1 if start_op else 0),
            ended_turn_watermark=next_wm,
            ended_turns=next_ended,
        )
        next_state = _put_attempt(state, updated)
        next_state, ev = _emit(
            next_state,
            attempt=updated,
            from_state=HibernationState.THINK_IDLE,
            to_state=HibernationState.ACTIVE_EXEC,
            reason=reason,
            now_ms=now_ms,
            tier=SnapshotTier.NONE,
            delta=ResourceDelta(),
        )
        return _deliver(next_state, reason=reason, events=(ev,), sink=sink)

    if rec.state == HibernationState.HIBERNATING:
        if not rec.paused:
            # Cancel before pause: release sleep token & writer lease (keep base pin for active VM).
            freed_sleep = rec.sleep_tokens_held
            freed_bytes = rec.sleep_bytes
            next_pressure = _release_attempt_writer(state.pressure, rec.disk_writer_lease)
            next_grace = (
                rec.current_grace_ms
                if rec.early_wake_penalized
                else _double_grace(rec.current_grace_ms, state.dwell_config)
            )
            next_wm = rec.ended_turn_watermark
            next_ended = rec.ended_turns
            if rec.active_turn_seq is not None:
                next_wm, next_ended = _record_ended_turn(next_wm, next_ended, rec.active_turn_seq)
            updated = replace(
                rec,
                state=HibernationState.ACTIVE_EXEC,
                state_epoch=rec.state_epoch + 1,
                runnable_vms=1,
                in_flight_ops=rec.in_flight_ops + (1 if start_op else 0),
                activity_generation=rec.activity_generation + 1,
                sleep_tokens_held=0,
                sleep_bytes=0,
                target_tier=SnapshotTier.NONE,
                pending_capture_generation=0,
                disk_writer_lease=None,
                capture_remaining_mib=0.0,
                early_wake_penalized=False,
                wake_pending=False,
                idle_since_ms=None,
                active_turn_seq=None,
                hinted_expected_wait_ms=0,
                last_activity_at_ms=max(rec.last_activity_at_ms, now_ms),
                last_completed_op_at_ms=max(rec.last_completed_op_at_ms, now_ms),
                last_wake_at_ms=now_ms,
                unhinted_turn_id=rec.unhinted_turn_id + (1 if start_op else 0),
                ended_turn_watermark=next_wm,
                ended_turns=next_ended,
                current_grace_ms=next_grace,
            )
            next_state = replace(
                _put_attempt(state, updated),
                sleep_tokens_free=state.sleep_tokens_free + freed_sleep,
                pressure=next_pressure,
            )
            delta = ResourceDelta(
                sleep_tokens_delta=freed_sleep,
                sleep_bytes_delta=-freed_bytes,
            )
            next_state, ev = _emit(
                next_state,
                attempt=updated,
                from_state=HibernationState.HIBERNATING,
                to_state=HibernationState.ACTIVE_EXEC,
                reason="wake_cancelled_pre_pause",
                now_ms=now_ms,
                tier=SnapshotTier.NONE,
                delta=delta,
            )
            return _deliver(next_state, reason="wake_cancelled_pre_pause", events=(ev,), sink=sink)

        # Post-pause: coalesce behind commit and charge early-wake grace at most ONCE per capture.
        next_grace = (
            rec.current_grace_ms
            if rec.early_wake_penalized
            else _double_grace(rec.current_grace_ms, state.dwell_config)
        )
        updated = replace(
            rec,
            wake_pending=True,
            early_wake_penalized=True,
            current_grace_ms=next_grace,
            last_wake_at_ms=now_ms,
        )
        next_state = _put_attempt(state, updated)
        return TransitionResult(
            state=next_state, accepted=True, reason="wake_coalesced_post_pause", events=()
        )

    if rec.state in HIBERNATED_STATES:
        updated = replace(rec, wake_pending=True, last_wake_at_ms=now_ms)
        return TransitionResult(
            state=_put_attempt(state, updated),
            accepted=True,
            reason="wake_queued",
            events=(),
        )

    if rec.state == HibernationState.THAWING:
        updated = replace(rec, wake_pending=True, last_wake_at_ms=now_ms)
        return TransitionResult(
            state=_put_attempt(state, updated),
            accepted=True,
            reason="wake_coalesced_thawing",
            events=(),
        )

    return _reject(state, "invalid_state")


def _quarantine_attempt(
    state: ControllerState,
    rec: AttemptRecord,
    *,
    cgroup_empty: bool,
    reason: str,
    now_ms: int,
    sink: EventSink | None,
) -> TransitionResult:
    """Fail-closed transition to QUARANTINED.

    When an active VM's cgroup is NOT confirmed empty (unsafe debt), retains
    base pin, sleep resources, resident bytes, and disk writer lease until
    ``sweep_quarantined_cgroup(cgroup_empty=True)`` confirms teardown/unmap.
    """
    prev = rec.state
    had_active = rec.active_token_held
    confirmed_empty = cgroup_empty is True
    retain_for_sweep = had_active and not confirmed_empty

    freed_active = 1 if (had_active and confirmed_empty) else 0
    added_debt = 1 if retain_for_sweep else 0
    freed_sleep = 0 if retain_for_sweep else rec.sleep_tokens_held
    freed_pin = 0 if retain_for_sweep else (1 if rec.pin_base else 0)
    freed_sleep_bytes = 0 if retain_for_sweep else rec.sleep_bytes
    freed_res_bytes = rec.resident_bytes if freed_active else 0
    next_pressure = (
        state.pressure
        if retain_for_sweep
        else _release_attempt_writer(state.pressure, rec.disk_writer_lease)
    )

    updated = replace(
        rec,
        state=HibernationState.QUARANTINED,
        state_epoch=rec.state_epoch + 1,
        terminal_at_ms=now_ms,
        runnable_vms=0,
        active_token_held=False,
        sleep_tokens_held=rec.sleep_tokens_held if retain_for_sweep else 0,
        sleep_bytes=rec.sleep_bytes if retain_for_sweep else 0,
        tier=rec.tier if retain_for_sweep else SnapshotTier.NONE,
        target_tier=SnapshotTier.NONE,
        pin_base=rec.pin_base if retain_for_sweep else False,
        disk_writer_lease=rec.disk_writer_lease if retain_for_sweep else None,
        capture_remaining_mib=0.0,
        demote_remaining_mib=0.0,
        unsafe_debt=rec.unsafe_debt or retain_for_sweep,
        terminal_ever=True,
        paused=False,
        committed=False,
        demoting=False,
        wake_pending=False,
        delete_pending=False,
        dirty_baseline_valid=False,
        pending_capture_generation=0,
        thaw_target_generation=0,
        generation_handle=rec.generation_handle if retain_for_sweep else None,
        checkpoint_mem_epoch=0,
        checkpoint_disk_epoch=0,
        in_flight_ops=0,
        active_turn_seq=None,
    )
    next_state = replace(
        _put_attempt(state, updated),
        active_tokens_free=state.active_tokens_free + freed_active,
        sleep_tokens_free=state.sleep_tokens_free + freed_sleep,
        unsafe_active_debt=state.unsafe_active_debt + added_debt,
        base_pinned_refs=state.base_pinned_refs - freed_pin,
        pressure=next_pressure,
    )
    delta = ResourceDelta(
        active_tokens_delta=freed_active,
        sleep_tokens_delta=freed_sleep,
        unsafe_debt_delta=added_debt,
        resident_bytes_delta=-freed_res_bytes,
        sleep_bytes_delta=-freed_sleep_bytes,
        base_pins_delta=-freed_pin,
    )
    next_state, ev = _emit(
        next_state,
        attempt=updated,
        from_state=prev,
        to_state=HibernationState.QUARANTINED,
        reason=reason,
        now_ms=now_ms,
        tier=SnapshotTier.NONE,
        delta=delta,
    )
    return _deliver(next_state, reason=reason, events=(ev,), sink=sink)


def _reap_attempt(
    state: ControllerState,
    rec: AttemptRecord,
    *,
    reason: str,
    now_ms: int,
    sink: EventSink | None,
) -> TransitionResult:
    """Cleanly reap an attempt whose cgroup is confirmed empty (or not resident)."""
    prev = rec.state
    freed_active = 1 if rec.active_token_held else 0
    freed_sleep = rec.sleep_tokens_held
    freed_pin = 1 if rec.pin_base else 0
    freed_res_bytes = rec.resident_bytes if freed_active else 0
    freed_sleep_bytes = rec.sleep_bytes
    next_pressure = _release_attempt_writer(state.pressure, rec.disk_writer_lease)

    updated = replace(
        rec,
        state=HibernationState.REAPED,
        state_epoch=rec.state_epoch + 1,
        terminal_at_ms=now_ms,
        runnable_vms=0,
        active_token_held=False,
        sleep_tokens_held=0,
        sleep_bytes=0,
        tier=SnapshotTier.NONE,
        target_tier=SnapshotTier.NONE,
        pin_base=False,
        disk_writer_lease=None,
        capture_remaining_mib=0.0,
        demote_remaining_mib=0.0,
        terminal_ever=True,
        paused=False,
        committed=False,
        demoting=False,
        wake_pending=False,
        delete_pending=False,
        pending_capture_generation=0,
        thaw_target_generation=0,
        generation_handle=None,
        checkpoint_mem_epoch=0,
        checkpoint_disk_epoch=0,
        in_flight_ops=0,
        active_turn_seq=None,
    )
    next_state = replace(
        _put_attempt(state, updated),
        active_tokens_free=state.active_tokens_free + freed_active,
        sleep_tokens_free=state.sleep_tokens_free + freed_sleep,
        base_pinned_refs=state.base_pinned_refs - freed_pin,
        pressure=next_pressure,
    )
    delta = ResourceDelta(
        active_tokens_delta=freed_active,
        sleep_tokens_delta=freed_sleep,
        resident_bytes_delta=-freed_res_bytes,
        sleep_bytes_delta=-freed_sleep_bytes,
        base_pins_delta=-freed_pin,
    )
    next_state, ev = _emit(
        next_state,
        attempt=updated,
        from_state=prev,
        to_state=HibernationState.REAPED,
        reason=reason,
        now_ms=now_ms,
        tier=SnapshotTier.NONE,
        delta=delta,
    )
    return _deliver(next_state, reason=reason, events=(ev,), sink=sink)


def _settle_fenced(
    state: ControllerState,
    rec: AttemptRecord,
    *,
    cgroup_empty: bool,
    reason: str,
    now_ms: int,
    sink: EventSink | None,
) -> TransitionResult:
    """Settle a deleted or expired attempt terminally in the owner's own transition.

    An attempt without an active token is a sleeping checkpoint whose cgroup was
    already proven empty at capture commit, so it reaps directly.
    """
    if cgroup_empty is True or not rec.active_token_held:
        return _reap_attempt(state, rec, reason=reason, now_ms=now_ms, sink=sink)
    return _quarantine_attempt(
        state, rec, cgroup_empty=False, reason=reason, now_ms=now_ms, sink=sink
    )


def fail_hibernation_precommit(
    state: ControllerState,
    attempt_id: str,
    *,
    expected_epoch: int,
    safe_resume: bool,
    cgroup_empty: bool,
    reason: str,
    now_ms: int,
    sink: EventSink | None = None,
) -> TransitionResult:
    """Handle capture failure before commit.

    Rejects contradictory ``(safe_resume=True, cgroup_empty=True)``.
    If ``delete_pending`` or TTL expired, fences fail-closed instead of resuming.
    Otherwise known safe pre-commit failures resume the original VM (retaining
    its base pin) and invalidate the dirty baseline; uncertain failures
    quarantine with resource debt until cgroup sweep.
    """
    if not _is_nonneg_int(now_ms):
        return _reject(state, "invalid_timestamp")
    if not _is_nonneg_int(expected_epoch):
        return _reject(state, "invalid_epoch")
    if safe_resume is True and cgroup_empty is True:
        return _reject(state, "contradictory_safe_resume_empty_cgroup")
    rec = state.get_attempt(attempt_id)
    if rec is None:
        return _reject(state, "unknown_attempt")
    if rec.state != HibernationState.HIBERNATING or rec.committed:
        return _reject(state, "invalid_state")
    if expected_epoch != rec.state_epoch:
        return _reject(state, "stale_epoch")

    # Safe resume needs both literals; malformed evidence quarantines instead.
    if not (safe_resume is True and cgroup_empty is False):
        return _quarantine_attempt(
            state, rec, cgroup_empty=cgroup_empty, reason=reason, now_ms=now_ms, sink=sink
        )

    fence_reason = _fence_reason(rec, now_ms, "precommit")
    if fence_reason is not None:
        return _quarantine_attempt(
            state, rec, cgroup_empty=False, reason=fence_reason, now_ms=now_ms, sink=sink
        )

    freed_sleep = rec.sleep_tokens_held
    freed_bytes = rec.sleep_bytes
    next_pressure = _release_attempt_writer(state.pressure, rec.disk_writer_lease)
    next_wm = rec.ended_turn_watermark
    next_ended = rec.ended_turns
    if rec.active_turn_seq is not None:
        next_wm, next_ended = _record_ended_turn(next_wm, next_ended, rec.active_turn_seq)

    updated = replace(
        rec,
        state=HibernationState.ACTIVE_EXEC,
        state_epoch=rec.state_epoch + 1,
        runnable_vms=1,
        activity_generation=rec.activity_generation + 1,
        sleep_tokens_held=0,
        sleep_bytes=0,
        target_tier=SnapshotTier.NONE,
        pending_capture_generation=0,
        disk_writer_lease=None,
        capture_remaining_mib=0.0,
        early_wake_penalized=False,
        paused=False,
        wake_pending=False,
        dirty_baseline_valid=False,
        idle_since_ms=None,
        active_turn_seq=None,
        ended_turn_watermark=next_wm,
        ended_turns=next_ended,
        last_activity_at_ms=max(rec.last_activity_at_ms, now_ms),
        last_completed_op_at_ms=max(rec.last_completed_op_at_ms, now_ms),
    )
    next_state = replace(
        _put_attempt(state, updated),
        sleep_tokens_free=state.sleep_tokens_free + freed_sleep,
        pressure=next_pressure,
    )
    delta = ResourceDelta(
        sleep_tokens_delta=freed_sleep,
        sleep_bytes_delta=-freed_bytes,
    )
    next_state, ev = _emit(
        next_state,
        attempt=updated,
        from_state=HibernationState.HIBERNATING,
        to_state=HibernationState.ACTIVE_EXEC,
        reason=reason,
        now_ms=now_ms,
        tier=SnapshotTier.NONE,
        delta=delta,
    )
    return _deliver(next_state, reason=reason, events=(ev,), sink=sink)


def commit_hibernation(
    state: ControllerState,
    attempt_id: str,
    *,
    expected_epoch: int,
    mem_epoch: int,
    disk_epoch: int,
    cgroup_empty: bool,
    actual_sleep_bytes: int,
    now_ms: int,
    generation_handle: str | None = None,
    sink: EventSink | None = None,
) -> TransitionResult:
    """Commit checkpoint, verify monotonic reserved generation, confirm empty cgroup, release active token.

    An NVMe capture must have debited at least ``actual_sleep_bytes`` of write budget.
    """
    if not _is_nonneg_int(now_ms):
        return _reject(state, "invalid_timestamp")
    if not _is_nonneg_int(expected_epoch):
        return _reject(state, "invalid_epoch")
    if not _is_int(mem_epoch) or not _is_int(disk_epoch):
        return _reject(state, "invalid_generation")
    if not _is_nonneg_int(actual_sleep_bytes):
        return _reject(state, "invalid_sleep_bytes")
    rec = state.get_attempt(attempt_id)
    if rec is None:
        return _reject(state, "unknown_attempt")
    if rec.state != HibernationState.HIBERNATING or not rec.paused:
        return _reject(state, "invalid_state")
    if expected_epoch != rec.state_epoch:
        return _reject(state, "stale_epoch")

    # A deleted or expired capture settles here; it never becomes a sleeping checkpoint.
    fence_reason = _fence_reason(rec, now_ms, "commit")
    if fence_reason is not None:
        return _settle_fenced(
            state,
            rec,
            cgroup_empty=cgroup_empty,
            reason=fence_reason,
            now_ms=now_ms,
            sink=sink,
        )

    # Mismatched disk/memory epochs fail closed to QUARANTINED.
    if mem_epoch <= 0 or mem_epoch != disk_epoch:
        return _quarantine_attempt(
            state,
            rec,
            cgroup_empty=cgroup_empty,
            reason="epoch_mismatch_on_commit",
            now_ms=now_ms,
            sink=sink,
        )
    # Stale/rollback or unreserved generation fails closed to QUARANTINED.
    if mem_epoch <= rec.latest_generation or mem_epoch != rec.pending_capture_generation:
        return _quarantine_attempt(
            state,
            rec,
            cgroup_empty=cgroup_empty,
            reason="stale_generation_on_commit",
            now_ms=now_ms,
            sink=sink,
        )
    if cgroup_empty is not True:
        return _quarantine_attempt(
            state,
            rec,
            cgroup_empty=False,
            reason="surviving_cgroup_post_commit",
            now_ms=now_ms,
            sink=sink,
        )

    if rec.capture_remaining_mib > 0.0:
        return _reject(state, "capture_chunks_remaining")
    # The budget is fully debited here, so sleep_bytes is exactly what was charged.
    if rec.target_tier == SnapshotTier.NVME and actual_sleep_bytes > rec.sleep_bytes:
        return _reject(state, "capture_underdebited")

    dest_state = (
        HibernationState.HIBERNATED_NVME
        if rec.target_tier == SnapshotTier.NVME
        else HibernationState.HIBERNATED_RAM
    )
    bytes_delta = actual_sleep_bytes - rec.sleep_bytes
    next_pressure = _release_attempt_writer(state.pressure, rec.disk_writer_lease)

    # Update per-turn capture accounting cleanly.
    if rec.active_turn_seq is not None:
        if rec.last_captured_turn_seq == rec.active_turn_seq:
            next_cap_turn_seq: int | None = rec.active_turn_seq
            next_cap_turn_count = rec.captures_in_last_captured_turn + 1
        else:
            next_cap_turn_seq = rec.active_turn_seq
            next_cap_turn_count = 1
    else:
        next_cap_turn_seq = rec.last_captured_turn_seq
        next_cap_turn_count = rec.captures_in_last_captured_turn
    # Every capture, hinted or not, spends the current work turn's budget. Otherwise a
    # hinted capture followed by a zero-op thaw and fallback idle could capture again.
    next_unhinted_cap_count = (
        rec.captures_in_unhinted_turn + 1
        if rec.last_captured_unhinted_turn_id == rec.unhinted_turn_id
        else 1
    )

    updated = replace(
        rec,
        state=dest_state,
        state_epoch=rec.state_epoch + 1,
        tier=rec.target_tier,
        target_tier=SnapshotTier.NONE,
        sleep_bytes=actual_sleep_bytes,
        runnable_vms=0,
        active_token_held=False,
        disk_writer_lease=None,
        paused=False,
        committed=True,
        latest_generation=mem_epoch,
        pending_capture_generation=0,
        generation_handle=generation_handle,
        checkpoint_mem_epoch=mem_epoch,
        checkpoint_disk_epoch=disk_epoch,
        hibernated_at_ms=now_ms,
        last_captured_turn_seq=next_cap_turn_seq,
        captures_in_last_captured_turn=next_cap_turn_count,
        last_captured_unhinted_turn_id=rec.unhinted_turn_id,
        captures_in_unhinted_turn=next_unhinted_cap_count,
    )
    next_state = replace(
        _put_attempt(state, updated),
        active_tokens_free=state.active_tokens_free + 1,
        pressure=next_pressure,
    )
    delta = ResourceDelta(
        active_tokens_delta=1,
        resident_bytes_delta=-rec.resident_bytes,
        sleep_bytes_delta=bytes_delta,
    )
    next_state, ev = _emit(
        next_state,
        attempt=updated,
        from_state=HibernationState.HIBERNATING,
        to_state=dest_state,
        reason="hibernation_committed",
        now_ms=now_ms,
        tier=updated.tier,
        delta=delta,
    )
    return _deliver(next_state, reason="hibernation_committed", events=(ev,), sink=sink)


def begin_demote(
    state: ControllerState,
    attempt_id: str,
    *,
    expected_epoch: int,
    now_ms: int,
    max_psi_age_ms: int | None = None,
    sink: EventSink | None = None,
) -> TransitionResult:
    """Reserve scratch sleep token and fenced disk writer lease for RAM -> NVMe demotion.

    A checkpoint larger than the write bucket is paced: drain the remainder with
    ``debit_demote_chunk`` before ``complete_demote``.
    """
    if not _is_nonneg_int(now_ms):
        return _reject(state, "invalid_timestamp")
    if not _is_nonneg_int(expected_epoch):
        return _reject(state, "invalid_epoch")
    rec = state.get_attempt(attempt_id)
    if rec is None:
        return _reject(state, "unknown_attempt")
    if rec.state != HibernationState.HIBERNATED_RAM or rec.demoting:
        return _reject(state, "invalid_state")
    if expected_epoch != rec.state_epoch:
        return _reject(state, "stale_epoch")
    if rec.delete_pending or now_ms >= rec.expires_at_ms:
        return _reject(state, "expired_or_deleting")
    # Demotion blocks thaw, so never start one ahead of this attempt's queued wake.
    if rec.wake_pending:
        return _reject(state, "wake_pending")
    p_dec = pressure_decision(
        state.pressure, now_ms=now_ms, config=state.pressure_config, max_psi_age_ms=max_psi_age_ms
    )
    if not p_dec.allow_disk_capture:
        return _reject(state, "disk_capture_blocked")
    if state.sleep_tokens_free < 1:
        return _reject(state, "no_sleep_token")

    lease_res = acquire_disk_writer(
        state.pressure,
        rec.sleep_bytes / _BYTES_PER_MIB,
        state.pressure_config,
        now_ms=now_ms,
        max_psi_age_ms=max_psi_age_ms,
        allow_chunked=True,
    )
    if not lease_res.acquired:
        return _reject(state, lease_res.reason)

    updated = replace(
        rec,
        state_epoch=rec.state_epoch + 1,
        demoting=True,
        sleep_tokens_held=rec.sleep_tokens_held + 1,
        disk_writer_lease=lease_res.lease_token,
        demote_remaining_mib=lease_res.remaining_mib,
    )
    next_state = replace(
        _put_attempt(state, updated),
        sleep_tokens_free=state.sleep_tokens_free - 1,
        pressure=lease_res.state,
    )
    next_state, ev = _emit(
        next_state,
        attempt=updated,
        from_state=HibernationState.HIBERNATED_RAM,
        to_state=HibernationState.HIBERNATED_RAM,
        reason="demote_started",
        now_ms=now_ms,
        tier=SnapshotTier.NVME,
        delta=ResourceDelta(sleep_tokens_delta=-1),
    )
    return _deliver(next_state, reason="demote_started", events=(ev,), sink=sink)


def _debit_attempt_chunk(
    state: ControllerState,
    attempt_id: str,
    *,
    capture: bool,
    expected_epoch: int,
    now_ms: int,
    max_psi_age_ms: int | None,
    sink: EventSink | None,
) -> TransitionResult:
    """Debit the next paced chunk; advancing the epoch makes each debit single-use."""
    if not _is_nonneg_int(now_ms):
        return _reject(state, "invalid_timestamp")
    if not _is_nonneg_int(expected_epoch):
        return _reject(state, "invalid_epoch")
    rec = state.get_attempt(attempt_id)
    if rec is None:
        return _reject(state, "unknown_attempt")
    writing = (
        rec.state == HibernationState.HIBERNATING
        if capture
        else rec.state == HibernationState.HIBERNATED_RAM and rec.demoting
    )
    if not writing:
        return _reject(state, "invalid_state")
    if expected_epoch != rec.state_epoch:
        return _reject(state, "stale_epoch")
    if rec.delete_pending or now_ms >= rec.expires_at_ms:
        return _reject(state, "expired_or_deleting")
    remaining = rec.capture_remaining_mib if capture else rec.demote_remaining_mib
    if remaining <= 0.0:
        return _reject(state, "no_chunks_remaining")
    if rec.disk_writer_lease is None:
        return _reject(state, "invalid_writer_lease")
    debit = debit_disk_writer_chunk(
        state.pressure,
        rec.disk_writer_lease,
        remaining,
        state.pressure_config,
        now_ms=now_ms,
        max_psi_age_ms=max_psi_age_ms,
    )
    if not debit.acquired:
        return _reject(state, debit.reason)

    bumped = replace(rec, state_epoch=rec.state_epoch + 1)
    updated = (
        replace(bumped, capture_remaining_mib=debit.remaining_mib)
        if capture
        else replace(bumped, demote_remaining_mib=debit.remaining_mib)
    )
    reason = "capture_chunk_debited" if capture else "demote_chunk_debited"
    next_state = replace(_put_attempt(state, updated), pressure=debit.state)
    next_state, ev = _emit(
        next_state,
        attempt=updated,
        from_state=rec.state,
        to_state=rec.state,
        reason=reason,
        now_ms=now_ms,
        tier=SnapshotTier.NVME,
        delta=ResourceDelta(),
    )
    return _deliver(next_state, reason=reason, events=(ev,), sink=sink)


def extend_capture_budget(
    state: ControllerState,
    attempt_id: str,
    *,
    expected_epoch: int,
    required_total_bytes: int,
    now_ms: int,
    sink: EventSink | None = None,
) -> TransitionResult:
    """Raise an in-flight NVMe capture's write budget to ``required_total_bytes``.

    Only queues the growth as undebited; pay for it with ``debit_capture_chunk``
    before ``commit_hibernation``. The budget never shrinks.
    """
    if not _is_nonneg_int(now_ms):
        return _reject(state, "invalid_timestamp")
    if not _is_nonneg_int(expected_epoch):
        return _reject(state, "invalid_epoch")
    if not _is_nonneg_int(required_total_bytes):
        return _reject(state, "invalid_sleep_bytes")
    rec = state.get_attempt(attempt_id)
    if rec is None:
        return _reject(state, "unknown_attempt")
    if rec.state != HibernationState.HIBERNATING:
        return _reject(state, "invalid_state")
    if expected_epoch != rec.state_epoch:
        return _reject(state, "stale_epoch")
    if rec.delete_pending or now_ms >= rec.expires_at_ms:
        return _reject(state, "expired_or_deleting")
    if rec.target_tier != SnapshotTier.NVME:
        return _reject(state, "invalid_target_tier")
    added_bytes = required_total_bytes - rec.sleep_bytes
    if added_bytes <= 0:
        return _reject(state, "capture_budget_not_increased")

    updated = replace(
        rec,
        state_epoch=rec.state_epoch + 1,
        sleep_bytes=required_total_bytes,
        capture_remaining_mib=rec.capture_remaining_mib + added_bytes / _BYTES_PER_MIB,
    )
    next_state, ev = _emit(
        _put_attempt(state, updated),
        attempt=updated,
        from_state=rec.state,
        to_state=rec.state,
        reason="capture_budget_extended",
        now_ms=now_ms,
        tier=SnapshotTier.NVME,
        delta=ResourceDelta(sleep_bytes_delta=added_bytes),
    )
    return _deliver(next_state, reason="capture_budget_extended", events=(ev,), sink=sink)


def debit_capture_chunk(
    state: ControllerState,
    attempt_id: str,
    *,
    expected_epoch: int,
    now_ms: int,
    max_psi_age_ms: int | None = None,
    sink: EventSink | None = None,
) -> TransitionResult:
    """Debit the next paced chunk of an NVMe capture (see ``capture_remaining_mib``)."""
    return _debit_attempt_chunk(
        state,
        attempt_id,
        capture=True,
        expected_epoch=expected_epoch,
        now_ms=now_ms,
        max_psi_age_ms=max_psi_age_ms,
        sink=sink,
    )


def debit_demote_chunk(
    state: ControllerState,
    attempt_id: str,
    *,
    expected_epoch: int,
    now_ms: int,
    max_psi_age_ms: int | None = None,
    sink: EventSink | None = None,
) -> TransitionResult:
    """Debit the next paced chunk of a RAM -> NVMe demotion (see ``demote_remaining_mib``)."""
    return _debit_attempt_chunk(
        state,
        attempt_id,
        capture=False,
        expected_epoch=expected_epoch,
        now_ms=now_ms,
        max_psi_age_ms=max_psi_age_ms,
        sink=sink,
    )


def complete_demote(
    state: ControllerState,
    attempt_id: str,
    *,
    expected_epoch: int,
    verified_mem_epoch: int,
    verified_disk_epoch: int,
    now_ms: int,
    verified_generation_handle: str | None = None,
    sink: EventSink | None = None,
) -> TransitionResult:
    """Atomically swap pointer to NVMe and drop scratch sleep token.

    If NVMe copy verification fails (including an omitted or unexpected
    generation handle), aborts demotion cleanly and preserves the verified RAM
    copy instead of discarding/quarantining it. Rejects while paced chunks remain.
    """
    if not _is_nonneg_int(now_ms):
        return _reject(state, "invalid_timestamp")
    if not _is_nonneg_int(expected_epoch):
        return _reject(state, "invalid_epoch")
    if not _is_int(verified_mem_epoch) or not _is_int(verified_disk_epoch):
        return _reject(state, "invalid_generation")
    rec = state.get_attempt(attempt_id)
    if rec is None:
        return _reject(state, "unknown_attempt")
    if rec.state != HibernationState.HIBERNATED_RAM or not rec.demoting:
        return _reject(state, "invalid_state")
    if expected_epoch != rec.state_epoch:
        return _reject(state, "stale_epoch")

    # A delete or expiry deferred to this demotion settles now, in one transition.
    fence_reason = _fence_reason(rec, now_ms, "demote")
    if fence_reason is not None:
        return _settle_fenced(
            state, rec, cgroup_empty=True, reason=fence_reason, now_ms=now_ms, sink=sink
        )

    next_pressure = _release_attempt_writer(state.pressure, rec.disk_writer_lease)
    verification_failed = (
        verified_mem_epoch != rec.checkpoint_mem_epoch
        or verified_disk_epoch != rec.checkpoint_disk_epoch
        or verified_mem_epoch != verified_disk_epoch
        or verified_mem_epoch != rec.latest_generation
        or not _handle_matches(rec, verified_generation_handle)
    )
    if verification_failed:
        # Preserve the intact verified RAM copy and release only the scratch token & writer lease.
        preserved = replace(
            rec,
            state_epoch=rec.state_epoch + 1,
            demoting=False,
            sleep_tokens_held=rec.sleep_tokens_held - 1,
            disk_writer_lease=None,
            demote_remaining_mib=0.0,
        )
        next_state = replace(
            _put_attempt(state, preserved),
            sleep_tokens_free=state.sleep_tokens_free + 1,
            pressure=next_pressure,
        )
        next_state, ev = _emit(
            next_state,
            attempt=preserved,
            from_state=HibernationState.HIBERNATED_RAM,
            to_state=HibernationState.HIBERNATED_RAM,
            reason="demote_verification_failed_ram_preserved",
            now_ms=now_ms,
            tier=preserved.tier,
            delta=ResourceDelta(sleep_tokens_delta=1),
        )
        return _deliver(
            next_state,
            reason="demote_verification_failed_ram_preserved",
            events=(ev,),
            sink=sink,
        )

    if rec.demote_remaining_mib > 0.0:
        return _reject(state, "demote_chunks_remaining")

    updated = replace(
        rec,
        state=HibernationState.HIBERNATED_NVME,
        state_epoch=rec.state_epoch + 1,
        tier=SnapshotTier.NVME,
        demoting=False,
        sleep_tokens_held=rec.sleep_tokens_held - 1,
        disk_writer_lease=None,
    )
    next_state = replace(
        _put_attempt(state, updated),
        sleep_tokens_free=state.sleep_tokens_free + 1,
        pressure=next_pressure,
    )
    next_state, ev = _emit(
        next_state,
        attempt=updated,
        from_state=HibernationState.HIBERNATED_RAM,
        to_state=HibernationState.HIBERNATED_NVME,
        reason="demote_committed",
        now_ms=now_ms,
        tier=SnapshotTier.NVME,
        delta=ResourceDelta(sleep_tokens_delta=1),
    )
    return _deliver(next_state, reason="demote_committed", events=(ev,), sink=sink)


def abort_demote(
    state: ControllerState,
    attempt_id: str,
    *,
    expected_epoch: int,
    reason: str,
    now_ms: int,
    sink: EventSink | None = None,
) -> TransitionResult:
    """Abort an in-flight tier demotion (e.g. ENOSPC), releasing scratch sleep token & writer lease."""
    if not _is_nonneg_int(now_ms):
        return _reject(state, "invalid_timestamp")
    if not _is_nonneg_int(expected_epoch):
        return _reject(state, "invalid_epoch")
    rec = state.get_attempt(attempt_id)
    if rec is None:
        return _reject(state, "unknown_attempt")
    if rec.state != HibernationState.HIBERNATED_RAM or not rec.demoting:
        return _reject(state, "invalid_state")
    if expected_epoch != rec.state_epoch:
        return _reject(state, "stale_epoch")

    # A delete or expiry deferred to this demotion settles now, in one transition.
    fence_reason = _fence_reason(rec, now_ms, "demote")
    if fence_reason is not None:
        return _settle_fenced(
            state, rec, cgroup_empty=True, reason=fence_reason, now_ms=now_ms, sink=sink
        )

    next_pressure = _release_attempt_writer(state.pressure, rec.disk_writer_lease)
    updated = replace(
        rec,
        state_epoch=rec.state_epoch + 1,
        demoting=False,
        sleep_tokens_held=rec.sleep_tokens_held - 1,
        disk_writer_lease=None,
        demote_remaining_mib=0.0,
    )
    next_state = replace(
        _put_attempt(state, updated),
        sleep_tokens_free=state.sleep_tokens_free + 1,
        pressure=next_pressure,
    )
    next_state, ev = _emit(
        next_state,
        attempt=updated,
        from_state=HibernationState.HIBERNATED_RAM,
        to_state=HibernationState.HIBERNATED_RAM,
        reason=reason,
        now_ms=now_ms,
        tier=updated.tier,
        delta=ResourceDelta(sleep_tokens_delta=1),
    )
    return _deliver(next_state, reason=reason, events=(ev,), sink=sink)


def begin_thaw(
    state: ControllerState,
    attempt_id: str,
    *,
    expected_epoch: int,
    now_ms: int,
    expected_generation: int | None = None,
    expected_generation_handle: str | None = None,
    sink: EventSink | None = None,
) -> TransitionResult:
    """Acquire active physical token while retaining sleep pin: HIBERNATED_* -> THAWING."""
    if not _is_nonneg_int(now_ms):
        return _reject(state, "invalid_timestamp")
    if not _is_nonneg_int(expected_epoch):
        return _reject(state, "invalid_epoch")
    if expected_generation is not None and not _is_pos_int(expected_generation):
        return _reject(state, "stale_generation")
    rec = state.get_attempt(attempt_id)
    if rec is None:
        return _reject(state, "unknown_attempt")
    if rec.state not in HIBERNATED_STATES:
        return _reject(state, "invalid_state")
    if rec.demoting:
        return _reject(state, "demotion_in_progress")
    if expected_epoch != rec.state_epoch:
        return _reject(state, "stale_epoch")
    if rec.delete_pending or now_ms >= rec.expires_at_ms:
        return _reject(state, "expired_or_deleting")
    if expected_generation is not None and expected_generation != rec.latest_generation:
        return _reject(state, "stale_generation")
    if not _handle_matches(rec, expected_generation_handle):
        return _reject(state, "stale_generation_handle")
    if not rec.pin_base or not state.base_exists:
        return _quarantine_attempt(
            state,
            rec,
            cgroup_empty=True,
            reason="corrupt_or_unpinned_parent",
            now_ms=now_ms,
            sink=sink,
        )
    if (
        rec.checkpoint_mem_epoch <= 0
        or rec.checkpoint_mem_epoch != rec.checkpoint_disk_epoch
        or rec.checkpoint_mem_epoch != rec.latest_generation
        or rec.checkpoint_mem_epoch <= rec.restored_mem_epoch
    ):
        return _quarantine_attempt(
            state,
            rec,
            cgroup_empty=True,
            reason="checkpoint_epoch_mismatch",
            now_ms=now_ms,
            sink=sink,
        )
    if state.active_tokens_free < 1:
        return _reject(state, "no_active_token")

    prev = rec.state
    updated = replace(
        rec,
        state=HibernationState.THAWING,
        state_epoch=rec.state_epoch + 1,
        active_token_held=True,
        runnable_vms=0,
        thaw_target_generation=rec.checkpoint_mem_epoch,
        last_thaw_req_epoch=expected_epoch,
        last_thaw_actual_epoch=rec.state_epoch,
    )
    next_state = replace(
        _put_attempt(state, updated),
        active_tokens_free=state.active_tokens_free - 1,
    )
    delta = ResourceDelta(active_tokens_delta=-1, resident_bytes_delta=updated.resident_bytes)
    next_state, ev = _emit(
        next_state,
        attempt=updated,
        from_state=prev,
        to_state=HibernationState.THAWING,
        reason="thaw_started",
        now_ms=now_ms,
        tier=updated.tier,
        delta=delta,
    )
    return _deliver(next_state, reason="thaw_started", events=(ev,), sink=sink)


def commit_thaw(
    state: ControllerState,
    attempt_id: str,
    *,
    expected_epoch: int,
    loaded_mem_epoch: int,
    loaded_disk_epoch: int,
    now_ms: int,
    loaded_generation_handle: str | None = None,
    cgroup_empty: bool = False,
    sink: EventSink | None = None,
) -> TransitionResult:
    """Validate cancellation/TTL fence and matched fresh generation before resuming VM.

    If ``delete_pending`` or TTL expiry occurred while ``THAWING``, fences
    teardown directly (REAPED if ``cgroup_empty=True``, else QUARANTINED with
    unsafe debt retaining pin & sleep resources) and NEVER transitions to
    ``ACTIVE_EXEC``.
    """
    if not _is_nonneg_int(now_ms):
        return _reject(state, "invalid_timestamp")
    if not _is_nonneg_int(expected_epoch):
        return _reject(state, "invalid_epoch")
    if not _is_int(loaded_mem_epoch) or not _is_int(loaded_disk_epoch):
        return _reject(state, "invalid_generation")
    rec = state.get_attempt(attempt_id)
    if rec is None:
        return _reject(state, "unknown_attempt")
    if rec.state != HibernationState.THAWING:
        return _reject(state, "invalid_state")
    if expected_epoch != rec.state_epoch:
        return _reject(state, "stale_epoch")

    # Fence late delete or TTL expiry before ever exposing/resuming the VM.
    fence_reason = _fence_reason(rec, now_ms, "thaw")
    if fence_reason is not None:
        return _settle_fenced(
            state,
            rec,
            cgroup_empty=cgroup_empty,
            reason=fence_reason,
            now_ms=now_ms,
            sink=sink,
        )

    if (
        loaded_mem_epoch <= 0
        or loaded_mem_epoch != loaded_disk_epoch
        or loaded_mem_epoch != rec.checkpoint_mem_epoch
        or loaded_disk_epoch != rec.checkpoint_disk_epoch
        or loaded_mem_epoch != rec.thaw_target_generation
        or loaded_mem_epoch != rec.latest_generation
        or loaded_mem_epoch <= rec.restored_mem_epoch
        or not _handle_matches(rec, loaded_generation_handle)
    ):
        return _quarantine_attempt(
            state,
            rec,
            cgroup_empty=False,
            reason="restore_epoch_mismatch",
            now_ms=now_ms,
            sink=sink,
        )

    p99 = rolling_p99_rtt_ms(state.rtt_samples_ms, state.dwell_config.default_rtt_p99_ms)
    min_profitable = math.ceil(state.dwell_config.wait_to_rtt_multiplier * p99)
    early_wake = (
        rec.hibernated_at_ms is not None and (now_ms - rec.hibernated_at_ms) < min_profitable
    )
    next_grace = (
        _double_grace(rec.current_grace_ms, state.dwell_config)
        if (early_wake and not rec.early_wake_penalized)
        else rec.current_grace_ms
    )

    # Release sleep checkpoint resources, but KEEP base pin held by the now-runnable active VM!
    freed_sleep = rec.sleep_tokens_held
    freed_bytes = rec.sleep_bytes

    updated = replace(
        rec,
        state=HibernationState.ACTIVE_EXEC,
        state_epoch=rec.state_epoch + 1,
        lease_epoch=rec.lease_epoch + 1,
        runnable_vms=1,
        sleep_tokens_held=0,
        sleep_bytes=0,
        tier=SnapshotTier.NONE,
        committed=False,
        wake_pending=False,
        early_wake_penalized=False,
        thaw_target_generation=0,
        generation_handle=None,
        restored_mem_epoch=loaded_mem_epoch,
        restored_disk_epoch=loaded_disk_epoch,
        checkpoint_mem_epoch=0,
        checkpoint_disk_epoch=0,
        activity_generation=rec.activity_generation + 1,
        last_thaw_at_ms=now_ms,
        last_activity_at_ms=max(rec.last_activity_at_ms, now_ms),
        last_completed_op_at_ms=max(rec.last_completed_op_at_ms, now_ms),
        idle_since_ms=None,
        active_turn_seq=None,
        hinted_expected_wait_ms=0,
        current_grace_ms=next_grace,
    )
    next_state = replace(
        _put_attempt(state, updated),
        sleep_tokens_free=state.sleep_tokens_free + freed_sleep,
    )
    delta = ResourceDelta(
        sleep_tokens_delta=freed_sleep,
        sleep_bytes_delta=-freed_bytes,
    )
    next_state, ev = _emit(
        next_state,
        attempt=updated,
        from_state=HibernationState.THAWING,
        to_state=HibernationState.ACTIVE_EXEC,
        reason="thaw_committed",
        now_ms=now_ms,
        tier=SnapshotTier.NONE,
        delta=delta,
    )
    return _deliver(next_state, reason="thaw_committed", events=(ev,), sink=sink)


def fail_thaw(
    state: ControllerState,
    attempt_id: str,
    *,
    expected_epoch: int,
    pre_resume_retryable: bool,
    cgroup_empty: bool,
    reason: str,
    now_ms: int,
    sink: EventSink | None = None,
) -> TransitionResult:
    """Retry known clean pre-resume thaw failure; fence ambiguous post-resume failure."""
    if not _is_nonneg_int(now_ms):
        return _reject(state, "invalid_timestamp")
    if not _is_nonneg_int(expected_epoch):
        return _reject(state, "invalid_epoch")
    rec = state.get_attempt(attempt_id)
    if rec is None:
        return _reject(state, "unknown_attempt")
    if rec.state != HibernationState.THAWING:
        return _reject(state, "invalid_state")
    if expected_epoch != rec.state_epoch:
        return _reject(state, "stale_epoch")

    # A deleted or expired attempt settles here instead of returning to sleep.
    fence_reason = _fence_reason(rec, now_ms, "thaw")
    if fence_reason is not None:
        return _settle_fenced(
            state,
            rec,
            cgroup_empty=cgroup_empty,
            reason=fence_reason,
            now_ms=now_ms,
            sink=sink,
        )

    if pre_resume_retryable is True and cgroup_empty is True:
        return_state = (
            HibernationState.HIBERNATED_NVME
            if rec.tier == SnapshotTier.NVME
            else HibernationState.HIBERNATED_RAM
        )
        updated = replace(
            rec,
            state=return_state,
            state_epoch=rec.state_epoch + 1,
            active_token_held=False,
            runnable_vms=0,
            thaw_target_generation=0,
        )
        next_state = replace(
            _put_attempt(state, updated),
            active_tokens_free=state.active_tokens_free + 1,
        )
        delta = ResourceDelta(active_tokens_delta=1, resident_bytes_delta=-rec.resident_bytes)
        next_state, ev = _emit(
            next_state,
            attempt=updated,
            from_state=HibernationState.THAWING,
            to_state=return_state,
            reason=reason,
            now_ms=now_ms,
            tier=updated.tier,
            delta=delta,
        )
        return _deliver(next_state, reason=reason, events=(ev,), sink=sink)

    return _quarantine_attempt(
        state, rec, cgroup_empty=cgroup_empty, reason=reason, now_ms=now_ms, sink=sink
    )


def request_delete_or_expire(
    state: ControllerState,
    attempt_id: str,
    *,
    now_ms: int,
    cgroup_empty: bool = False,
    reason: str = "delete",
    sink: EventSink | None = None,
) -> TransitionResult:
    """Cancel pending work, wait for in-flight tx owner, and reap without double release.

    Defaults to ``cgroup_empty=False`` (fail-closed): resident attempts without
    explicit cgroup-empty teardown confirmation transition to ``QUARANTINED``
    retaining unsafe active debt and base pin until ``sweep_quarantined_cgroup``.
    """
    if not _is_nonneg_int(now_ms):
        return _reject(state, "invalid_timestamp")
    rec = state.get_attempt(attempt_id)
    if rec is None:
        return _reject(state, "unknown_attempt")
    if rec.state in TERMINAL_STATES:
        return TransitionResult(state=state, accepted=True, reason="already_terminal", events=())

    # Post-pause HIBERNATING, THAWING, or active demotion must wait for transaction owner.
    if (
        (rec.state == HibernationState.HIBERNATING and rec.paused)
        or rec.state == HibernationState.THAWING
        or rec.demoting
    ):
        updated = replace(rec, delete_pending=True, wake_pending=False)
        return TransitionResult(
            state=_put_attempt(state, updated),
            accepted=True,
            reason="delete_deferred_to_tx_owner",
            events=(),
        )

    # Resident teardown without confirmed empty cgroup fails closed to QUARANTINED with debt.
    if rec.active_token_held and cgroup_empty is not True:
        return _quarantine_attempt(
            state,
            rec,
            cgroup_empty=False,
            reason=f"{reason}_surviving_cgroup",
            now_ms=now_ms,
            sink=sink,
        )

    return _reap_attempt(state, rec, reason=reason, now_ms=now_ms, sink=sink)


def check_ttl_expiry(
    state: ControllerState,
    attempt_id: str,
    *,
    now_ms: int,
    cgroup_empty: bool = False,
    sink: EventSink | None = None,
) -> TransitionResult:
    """Enforce absolute TTL expiry; think hints never extend expires_at_ms.

    Defaults to ``cgroup_empty=False`` (fail-closed) on resident attempts until
    teardown confirmation is explicitly supplied.
    """
    if not _is_nonneg_int(now_ms):
        return _reject(state, "invalid_timestamp")
    rec = state.get_attempt(attempt_id)
    if rec is None:
        return _reject(state, "unknown_attempt")
    if rec.state in TERMINAL_STATES:
        return TransitionResult(state=state, accepted=True, reason="already_terminal", events=())
    if now_ms < rec.expires_at_ms:
        return TransitionResult(state=state, accepted=False, reason="not_expired", events=())
    return request_delete_or_expire(
        state,
        attempt_id,
        now_ms=now_ms,
        cgroup_empty=cgroup_empty,
        reason="ttl_expired",
        sink=sink,
    )


def sweep_quarantined_cgroup(
    state: ControllerState,
    attempt_id: str,
    *,
    cgroup_empty: bool,
    now_ms: int,
    sink: EventSink | None = None,
) -> TransitionResult:
    """Reclaim unsafe active debt, resident bytes, pinned base, sleep resources, and writer lease."""
    if not _is_nonneg_int(now_ms):
        return _reject(state, "invalid_timestamp")
    rec = state.get_attempt(attempt_id)
    if rec is None:
        return _reject(state, "unknown_attempt")
    if rec.state != HibernationState.QUARANTINED or not rec.unsafe_debt:
        return _reject(state, "no_unsafe_debt")
    if cgroup_empty is not True:
        return _reject(state, "cgroup_not_empty")

    freed_sleep = rec.sleep_tokens_held
    freed_sleep_bytes = rec.sleep_bytes
    freed_pin = 1 if rec.pin_base else 0
    freed_res_bytes = rec.resident_bytes
    next_pressure = _release_attempt_writer(state.pressure, rec.disk_writer_lease)

    updated = replace(
        rec,
        unsafe_debt=False,
        sleep_tokens_held=0,
        sleep_bytes=0,
        tier=SnapshotTier.NONE,
        pin_base=False,
        disk_writer_lease=None,
        generation_handle=None,
    )
    next_state = replace(
        _put_attempt(state, updated),
        unsafe_active_debt=state.unsafe_active_debt - 1,
        active_tokens_free=state.active_tokens_free + 1,
        sleep_tokens_free=state.sleep_tokens_free + freed_sleep,
        base_pinned_refs=state.base_pinned_refs - freed_pin,
        pressure=next_pressure,
    )
    delta = ResourceDelta(
        active_tokens_delta=1,
        sleep_tokens_delta=freed_sleep,
        unsafe_debt_delta=-1,
        resident_bytes_delta=-freed_res_bytes,
        sleep_bytes_delta=-freed_sleep_bytes,
        base_pins_delta=-freed_pin,
    )
    next_state, ev = _emit(
        next_state,
        attempt=updated,
        from_state=HibernationState.QUARANTINED,
        to_state=HibernationState.QUARANTINED,
        reason="quarantine_cgroup_swept",
        now_ms=now_ms,
        tier=SnapshotTier.NONE,
        delta=delta,
    )
    return _deliver(next_state, reason="quarantine_cgroup_swept", events=(ev,), sink=sink)


def prune_terminal_attempts(
    state: ControllerState,
    *,
    max_retained_reaped: int = 0,
    older_than_ms: int | None = None,
    include_swept_quarantined: bool = False,
) -> tuple[ControllerState, tuple[str, ...]]:
    """Bound controller history by pruning settled terminal attempts.

    Never prunes non-terminal attempts or quarantined attempts still holding
    unsafe debt, pins, sleep tokens, or writer leases. Raises the controller's
    epoch, lease, and generation floors above every pruned value so a delayed
    request from a pruned incarnation cannot match a re-admitted ``attempt_id``.
    """
    if not _is_nonneg_int(max_retained_reaped):
        raise ValueError("max_retained_reaped must be a non-negative integer")
    if older_than_ms is not None and not _is_nonneg_int(older_than_ms):
        raise ValueError("older_than_ms must be a non-negative integer")

    eligible: list[AttemptRecord] = []
    for rec in state.attempt_records():
        is_settled_reaped = rec.state == HibernationState.REAPED
        is_settled_quarantined = (
            include_swept_quarantined
            and rec.state == HibernationState.QUARANTINED
            and not rec.unsafe_debt
        )
        if not (is_settled_reaped or is_settled_quarantined):
            continue
        if (
            rec.active_token_held
            or rec.sleep_tokens_held > 0
            or rec.pin_base
            or rec.unsafe_debt
            or rec.disk_writer_lease is not None
        ):
            continue
        if older_than_ms is not None:
            settled_at = rec.terminal_at_ms if rec.terminal_at_ms is not None else rec.created_at_ms
            if settled_at > older_than_ms:
                continue
        eligible.append(rec)

    if len(eligible) <= max_retained_reaped:
        return state, ()

    eligible.sort(
        key=lambda r: (
            r.terminal_at_ms if r.terminal_at_ms is not None else r.created_at_ms,
            r.attempt_id,
        )
    )
    drop_count = len(eligible) - max_retained_reaped
    dropped = eligible[:drop_count]
    to_prune = {rec.attempt_id for rec in dropped}
    kept = tuple((k, v) for k, v in state.attempts if k not in to_prune)
    pruned_ids = tuple(rec.attempt_id for rec in dropped)
    next_state = replace(
        state,
        attempts=kept,
        epoch_floor=max(state.epoch_floor, *(r.state_epoch + 1 for r in dropped)),
        lease_epoch_floor=max(state.lease_epoch_floor, *(r.lease_epoch + 1 for r in dropped)),
        generation_floor=max(
            state.generation_floor,
            *(max(r.latest_generation, r.highest_reserved_generation) for r in dropped),
        ),
    )
    return next_state, pruned_ids


def evict_unpinned_base(state: ControllerState) -> TransitionResult:
    """Evict the shared immutable base only when zero references pin it."""
    if not state.base_exists:
        return TransitionResult(state=state, accepted=True, reason="already_evicted", events=())
    if state.base_pinned_refs > 0:
        return _reject(state, "base_still_pinned")
    return TransitionResult(
        state=replace(state, base_exists=False),
        accepted=True,
        reason="base_evicted",
        events=(),
    )


def ensure_base(state: ControllerState) -> ControllerState:
    """Ensure the shared immutable base is staged and available for pinning."""
    return state if state.base_exists else replace(state, base_exists=True)


# ---------------------------------------------------------------------------
# Formal Invariant Mirror (7 Quint Safety Invariants)
# ---------------------------------------------------------------------------


def check_controller_invariants(state: ControllerState) -> list[str]:
    """Verify all seven Quint safety invariants directly on a Python ControllerState."""
    violations: list[str] = []
    recs = state.attempt_records()

    # 1. Unique runnable owner
    total_runnable = sum(r.runnable_vms for r in recs)
    if any(r.runnable_vms < 0 or r.runnable_vms > 1 for r in recs):
        violations.append("inv_unique_runnable_owner: per-attempt runnable_vms out of [0, 1]")
    if total_runnable > state.active_capacity:
        violations.append("inv_unique_runnable_owner: total runnable exceeds active_capacity")
    for r in recs:
        if r.runnable_vms == 1 and not r.active_token_held:
            violations.append(f"inv_unique_runnable_owner: {r.attempt_id} runnable without token")
        if r.runnable_vms != 0 and (
            r.state in HIBERNATED_STATES
            or r.state == HibernationState.THAWING
            or (r.state == HibernationState.HIBERNATING and r.paused)
        ):
            violations.append(
                f"inv_unique_runnable_owner: {r.attempt_id} runnable while paused or sleeping"
            )
        if r.in_flight_ops < 0 or (
            r.in_flight_ops > 0
            and (r.state in SLEEP_PIPELINE_STATES or r.state == HibernationState.THINK_IDLE)
        ):
            violations.append(
                f"inv_unique_runnable_owner: {r.attempt_id} in {r.state} with in-flight ops"
            )

    # 2. No stale thaw (real monotonic generation & CAS epoch verification)
    incarnations = [r.incarnation_id for r in recs]
    if len(set(incarnations)) != len(incarnations) or any(
        not 0 < i < state.next_incarnation_id for i in incarnations
    ):
        violations.append("inv_no_stale_thaw: attempt incarnation ids not unique and issued")
    for r in recs:
        if r.state_epoch < r.epoch_floor or r.latest_generation < r.generation_floor:
            violations.append(f"inv_no_stale_thaw: {r.attempt_id} fell below its incarnation floor")
        if r.highest_reserved_generation < max(r.latest_generation, r.pending_capture_generation):
            violations.append(
                f"inv_no_stale_thaw: {r.attempt_id} uses a generation above its reservation mark"
            )
        if (
            r.restored_mem_epoch > r.latest_generation
            or r.restored_disk_epoch > r.latest_generation
        ):
            violations.append(
                f"inv_no_stale_thaw: {r.attempt_id} restored generation exceeds latest_generation"
            )
        if r.last_thaw_req_epoch != r.last_thaw_actual_epoch:
            violations.append(
                f"inv_no_stale_thaw: {r.attempt_id} thawed with mismatched request epoch"
            )
        if r.state == HibernationState.THAWING and (
            r.thaw_target_generation <= 0
            or r.thaw_target_generation != r.latest_generation
            or r.thaw_target_generation <= r.restored_mem_epoch
        ):
            violations.append(
                f"inv_no_stale_thaw: {r.attempt_id} thawing stale or invalid generation"
            )
        if (
            r.state
            in (
                HibernationState.ACTIVE_EXEC,
                HibernationState.THINK_IDLE,
                HibernationState.HIBERNATING,
            )
            and r.latest_generation > r.generation_floor
            and (
                r.restored_mem_epoch != r.latest_generation
                or r.restored_disk_epoch != r.latest_generation
            )
        ):
            violations.append(
                f"inv_no_stale_thaw: {r.attempt_id} active on stale generation "
                f"{r.restored_mem_epoch} != {r.latest_generation}"
            )

    # 3. Bounded active/sleep/logical counts, unsafe resource debt, and disk writer leases
    active_held = sum(1 for r in recs if r.active_token_held)
    sleep_held = sum(r.sleep_tokens_held for r in recs)
    debt_count = sum(1 for r in recs if r.unsafe_debt)
    logical_cap = effective_logical_capacity(state)
    logical_held = logical_session_count(state)
    if (
        not _is_pos_int(logical_cap)
        or not state.active_capacity <= logical_cap <= state.active_capacity + state.sleep_capacity
    ):
        violations.append("inv_bounded_tokens_and_debt: logical_capacity out of bounds")
    if logical_held > logical_cap:
        violations.append("inv_bounded_tokens_and_debt: logical sessions exceed logical_capacity")
    if not (0 <= state.active_tokens_free <= state.active_capacity):
        violations.append("inv_bounded_tokens_and_debt: active_tokens_free out of bounds")
    if not (0 <= state.sleep_tokens_free <= state.sleep_capacity):
        violations.append("inv_bounded_tokens_and_debt: sleep_tokens_free out of bounds")
    if state.active_tokens_free + active_held + state.unsafe_active_debt != state.active_capacity:
        violations.append("inv_bounded_tokens_and_debt: active token conservation failed")
    if state.sleep_tokens_free + sleep_held != state.sleep_capacity:
        violations.append("inv_bounded_tokens_and_debt: sleep token conservation failed")
    if state.unsafe_active_debt != debt_count:
        violations.append("inv_bounded_tokens_and_debt: unsafe_active_debt mismatch")
    if (
        len(state.pressure.writer_leases) != state.pressure.active_writers
        or state.pressure.active_writers > state.pressure_config.max_concurrent_writers
    ):
        violations.append("inv_bounded_tokens_and_debt: disk writer lease bounds violated")
    attempt_leases = sorted(r.disk_writer_lease for r in recs if r.disk_writer_lease is not None)
    if len(set(attempt_leases)) != len(attempt_leases) or attempt_leases != sorted(
        state.pressure.writer_leases
    ):
        violations.append(
            "inv_bounded_tokens_and_debt: attempt and host disk writer leases are not a bijection"
        )
    for r in recs:
        capturing = r.state == HibernationState.HIBERNATING and r.target_tier == SnapshotTier.NVME
        demoting = r.state == HibernationState.HIBERNATED_RAM and r.demoting
        if (capturing or demoting) and r.disk_writer_lease is None:
            violations.append(
                f"inv_bounded_tokens_and_debt: {r.attempt_id} writing without a writer lease"
            )
        # Unsafe-debt quarantine may retain the interrupted writer's lease until sweep.
        if r.disk_writer_lease is not None and not (capturing or demoting or r.unsafe_debt):
            violations.append(
                f"inv_bounded_tokens_and_debt: {r.attempt_id} holds a writer lease in {r.state}"
            )
        if (r.capture_remaining_mib != 0.0 and not capturing) or (
            r.demote_remaining_mib != 0.0 and not demoting
        ):
            violations.append(
                f"inv_bounded_tokens_and_debt: {r.attempt_id} has undebited chunks outside a write"
            )
        if capturing and not (
            0.0 <= r.capture_remaining_mib <= r.sleep_bytes / _BYTES_PER_MIB + 1e-9
        ):
            violations.append(
                f"inv_bounded_tokens_and_debt: {r.attempt_id} undebited chunks exceed capture budget"
            )
        if r.unsafe_debt and (r.state != HibernationState.QUARANTINED or r.active_token_held):
            violations.append(
                f"inv_bounded_tokens_and_debt: {r.attempt_id} unsafe_debt outside quarantine"
            )

    # 4. No unpinned dependency across resident, sleep pipeline, and unsafe-debt quarantine
    pin_count = sum(1 for r in recs if r.pin_base)
    if state.base_pinned_refs != pin_count:
        violations.append("inv_no_unpinned_dependency: base_pinned_refs mismatch")
    if pin_count > 0 and not state.base_exists:
        violations.append("inv_no_unpinned_dependency: base evicted while pinned")
    for r in recs:
        needs_pin = r.state in BASE_PIN_REQUIRED_STATES or r.unsafe_debt or r.sleep_tokens_held > 0
        if needs_pin and (not r.pin_base or not state.base_exists):
            violations.append(
                f"inv_no_unpinned_dependency: {r.attempt_id} in {r.state} without pinned base"
            )
        if not needs_pin and r.pin_base:
            violations.append(
                f"inv_no_unpinned_dependency: {r.attempt_id} in {r.state} leaked base pin"
            )

    # 5. Matched disk + memory epoch on checkpoint and restore
    for r in recs:
        if (
            r.checkpoint_mem_epoch > r.latest_generation
            or r.checkpoint_disk_epoch > r.latest_generation
        ):
            violations.append(
                f"inv_matched_disk_mem_epoch: {r.attempt_id} checkpoint exceeds latest_generation"
            )
        if (r.state in HIBERNATED_STATES or r.state == HibernationState.THAWING) and (
            r.checkpoint_mem_epoch != r.latest_generation
            or r.checkpoint_mem_epoch <= 0
            or r.checkpoint_mem_epoch != r.checkpoint_disk_epoch
        ):
            violations.append(
                f"inv_matched_disk_mem_epoch: {r.attempt_id} mismatched checkpoint epochs"
            )
        if (r.restored_mem_epoch > 0 or r.restored_disk_epoch > 0) and (
            r.restored_mem_epoch != r.restored_disk_epoch
        ):
            violations.append(
                f"inv_matched_disk_mem_epoch: {r.attempt_id} mismatched restored epochs"
            )

    # 6. Terminal monotonicity; a deferred delete lives only as long as its transaction
    for r in recs:
        if r.delete_pending and not (
            (r.state == HibernationState.HIBERNATING and r.paused)
            or r.state == HibernationState.THAWING
            or r.demoting
        ):
            violations.append(
                f"inv_terminal_monotonic: {r.attempt_id} delete_pending without a transaction owner"
            )
        if r.terminal_ever and r.state not in TERMINAL_STATES:
            violations.append(
                f"inv_terminal_monotonic: {r.attempt_id} escaped terminal state to {r.state}"
            )
        if r.state in TERMINAL_STATES and not r.terminal_ever:
            violations.append(
                f"inv_terminal_monotonic: {r.attempt_id} in {r.state} without terminal_ever"
            )

    # 7. No witness sleep
    for r in recs:
        if r.capabilities.is_witness and (
            r.state in SLEEP_PIPELINE_STATES
            or r.state == HibernationState.THINK_IDLE
            or r.sleep_tokens_held > 0
        ):
            violations.append(f"inv_no_witness_sleep: witness {r.attempt_id} entered {r.state}")

    return violations
