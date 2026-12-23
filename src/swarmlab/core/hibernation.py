"""Pure functional core for S5 think-time hibernation and S4-B pressure hysteresis.

Layer-0 module: zero I/O, zero clocks, zero side effects. Callers supply
monotonic millisecond timestamps, capability metadata, host pressure samples,
and an optional transition event sink.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import StrEnum

EVENT_SCHEMA_VERSION = "swarmlab.hibernation.transition.v1"
MAX_SEEN_HINT_IDS = 128
MAX_RTT_SAMPLES = 256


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
    if caps.unresolved_guest_requests > 0:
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
    max_write_bw_mibs: float = 256.0
    spare_bw_fraction: float = 0.20
    burst_seconds: float = 1.0
    max_concurrent_writers: int = 1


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


@dataclass(frozen=True)
class PressureControllerState:
    mem_pressure_active: bool = False
    mem_trigger_streak: int = 0
    mem_recover_since_ms: int | None = None
    io_throttle_active: bool = False
    io_freeze_active: bool = False
    io_recover_since_ms: int | None = None
    hard_freeze_active: bool = False
    oom_latched: bool = False
    oom_recover_since_ms: int | None = None
    hard_freeze_reasons: tuple[str, ...] = ()
    write_rate_limit_mibs: float = 0.0
    write_bucket_tokens_mib: float = 0.0
    write_bucket_capacity_mib: float = 0.0
    measured_io_bw_known: bool = False
    last_sample_ms: int | None = None
    last_queued_wakes: int = 0
    last_admission_backlog: int = 0
    active_writers: int = 0


@dataclass(frozen=True)
class PressureDecision:
    mode: PressureMode
    allow_new_admissions: bool
    allow_expansion: bool
    allow_disk_capture: bool
    allow_compaction: bool
    allow_prefetch: bool
    prefer_compressed_ram: bool
    reclaim_unpinned_cache: bool
    reclaim_think_idle: bool
    admission_pressure: bool
    effective_write_rate_mibs: float
    reasons: tuple[str, ...]


def _is_valid_pct(value: float) -> bool:
    return math.isfinite(value) and 0.0 <= value <= 100.0


def _sample_metrics_valid(sample: HostPressureSample) -> bool:
    return (
        _is_valid_pct(sample.mem_available_pct)
        and _is_valid_pct(sample.mem_psi_some_avg10)
        and _is_valid_pct(sample.io_psi_some_avg10)
        and _is_valid_pct(sample.io_psi_full_avg10)
        and _is_valid_pct(sample.ramdisk_free_pct)
        and sample.queued_wakes >= 0
        and sample.admission_backlog >= 0
    )


def update_pressure(
    state: PressureControllerState,
    sample: HostPressureSample,
    config: PressurePolicyConfig = PressurePolicyConfig(),
) -> tuple[PressureControllerState, PressureDecision]:
    """Advance S4-B pressure hysteresis and write-rate token bucket by one sample."""
    metrics_valid = _sample_metrics_valid(sample)
    stale_or_invalid = sample.stale_or_missing_psi or not metrics_valid

    mem_avail = sample.mem_available_pct if metrics_valid else 0.0
    mem_psi = sample.mem_psi_some_avg10 if metrics_valid else 100.0
    io_some = sample.io_psi_some_avg10 if metrics_valid else 100.0
    io_full = sample.io_psi_full_avg10 if metrics_valid else 100.0

    # Memory hysteresis: 3 consecutive breach samples trigger; 30s healthy recovers.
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
    elif mem_healthy:
        if mem_recover_since_ms is None:
            mem_recover_since_ms = sample.timestamp_ms
        elif sample.timestamp_ms - mem_recover_since_ms >= config.mem_recover_duration_ms:
            mem_pressure_active = False
            mem_trigger_streak = 0
            mem_recover_since_ms = None
    else:
        mem_recover_since_ms = None

    # IO hysteresis: >=5% some throttles; >=10% some or >=2% full freezes; 30s <3%/<1% recovers.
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
        if io_healthy:
            if io_recover_since_ms is None:
                io_recover_since_ms = sample.timestamp_ms
            elif sample.timestamp_ms - io_recover_since_ms >= config.io_recover_duration_ms:
                io_freeze_active = False
                io_throttle_active = False
                io_recover_since_ms = None
        else:
            io_recover_since_ms = None

    # Hard freeze: stale/missing PSI, OOM event, or <10% available memory.
    oom_latched = state.oom_latched or sample.oom_event
    oom_recover_since_ms = state.oom_recover_since_ms
    if sample.oom_event:
        oom_recover_since_ms = None
    elif oom_latched:
        if mem_healthy:
            if oom_recover_since_ms is None:
                oom_recover_since_ms = sample.timestamp_ms
            elif sample.timestamp_ms - oom_recover_since_ms >= config.mem_recover_duration_ms:
                oom_latched = False
                oom_recover_since_ms = None
        else:
            oom_recover_since_ms = None

    hard_reasons: list[str] = []
    if sample.stale_or_missing_psi:
        hard_reasons.append("stale_or_missing_psi")
    if not metrics_valid:
        hard_reasons.append("invalid_pressure_sample")
    if oom_latched:
        hard_reasons.append("oom_event")
    if mem_avail < config.hard_freeze_mem_avail_pct:
        hard_reasons.append("mem_below_10pct")
    hard_freeze_active = bool(hard_reasons)

    # Write-rate token bucket: min(256 MiB/s, 20% measured spare BW), 1s burst.
    bw = sample.measured_io_bw_mibs
    bw_known = bw is not None and math.isfinite(bw) and bw > 0.0
    if not bw_known or bw is None:
        base_rate = 0.0
    else:
        base_rate = min(config.max_write_bw_mibs, config.spare_bw_fraction * bw)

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
        dt_s = max(0.0, (sample.timestamp_ms - state.last_sample_ms) / 1000.0)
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
        last_queued_wakes=max(0, sample.queued_wakes),
        last_admission_backlog=max(0, sample.admission_backlog),
    )
    return next_state, pressure_decision(next_state)


def pressure_decision(state: PressureControllerState) -> PressureDecision:
    """Derive current scheduling and IO controls from PressureControllerState."""
    admission_pressure = state.last_admission_backlog > 0 or state.last_queued_wakes > 0
    reasons: list[str] = list(state.hard_freeze_reasons)
    if state.mem_pressure_active:
        reasons.append("mem_pressure")
    if state.io_freeze_active:
        reasons.append("io_freeze")
    elif state.io_throttle_active:
        reasons.append("io_throttle")
    if not state.measured_io_bw_known:
        reasons.append("unknown_io_bw")
    if admission_pressure:
        reasons.append("admission_or_wake_backlog")

    if state.hard_freeze_active:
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
        not state.hard_freeze_active
        and not state.io_freeze_active
        and state.measured_io_bw_known
        and state.write_rate_limit_mibs > 0.0
    )
    return PressureDecision(
        mode=mode,
        allow_new_admissions=not state.hard_freeze_active,
        allow_expansion=not state.hard_freeze_active,
        allow_disk_capture=allow_disk,
        allow_compaction=not state.hard_freeze_active and not state.io_freeze_active,
        allow_prefetch=not state.hard_freeze_active and not state.io_freeze_active,
        prefer_compressed_ram=(
            state.io_throttle_active
            and not state.mem_pressure_active
            and not state.hard_freeze_active
        ),
        reclaim_unpinned_cache=state.mem_pressure_active or state.hard_freeze_active,
        reclaim_think_idle=(
            state.mem_pressure_active or state.hard_freeze_active or admission_pressure
        ),
        admission_pressure=admission_pressure,
        effective_write_rate_mibs=state.write_rate_limit_mibs,
        reasons=tuple(reasons),
    )


def acquire_disk_writer(
    state: PressureControllerState,
    required_mib: float,
    config: PressurePolicyConfig = PressurePolicyConfig(),
) -> tuple[PressureControllerState, bool, str]:
    """Reserve the single host disk writer slot and consume write-rate tokens."""
    if required_mib < 0.0 or not math.isfinite(required_mib):
        return state, False, "invalid_write_size"
    if state.hard_freeze_active:
        return state, False, "hard_freeze"
    if state.io_freeze_active:
        return state, False, "io_freeze"
    if not state.measured_io_bw_known or state.write_rate_limit_mibs <= 0.0:
        return state, False, "unknown_io_bw"
    if state.active_writers >= config.max_concurrent_writers:
        return state, False, "writer_busy"
    if required_mib > state.write_bucket_tokens_mib + 1e-9:
        return state, False, "write_rate_limited"
    next_tokens = max(0.0, state.write_bucket_tokens_mib - required_mib)
    return (
        replace(
            state,
            active_writers=state.active_writers + 1,
            write_bucket_tokens_mib=next_tokens,
        ),
        True,
        "acquired",
    )


def release_disk_writer(state: PressureControllerState) -> PressureControllerState:
    """Release the host disk writer slot cleanly without underflow."""
    if state.active_writers <= 0:
        return state
    return replace(state, active_writers=state.active_writers - 1)


def rolling_p99_rtt_ms(samples_ms: tuple[int, ...], default_ms: int = 300) -> int:
    """Compute deterministic nearest-rank p99 over recorded round-trip samples."""
    if not samples_ms:
        return default_ms
    ordered = sorted(samples_ms)
    idx = min(len(ordered) - 1, max(0, math.ceil(0.99 * len(ordered)) - 1))
    return ordered[idx]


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
    checkpoint_mem_epoch: int = 0
    checkpoint_disk_epoch: int = 0
    restored_mem_epoch: int = 0
    restored_disk_epoch: int = 0
    in_flight_ops: int = 0
    last_activity_at_ms: int = 0
    last_completed_op_at_ms: int = 0
    idle_since_ms: int | None = None
    last_thaw_at_ms: int | None = None
    hibernated_at_ms: int | None = None
    current_grace_ms: int = 1_000
    captures_in_current_turn: int = 0
    highest_turn_seq: int = 0
    ended_turns: frozenset[int] = frozenset()
    hinted_expected_wait_ms: int = 0
    seen_hint_request_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ControllerState:
    active_capacity: int = 1
    sleep_capacity: int = 2
    active_tokens_free: int = 1
    sleep_tokens_free: int = 2
    unsafe_active_debt: int = 0
    base_exists: bool = True
    base_pinned_refs: int = 0
    stale_thaw_seen: bool = False
    event_seq: int = 0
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


def make_controller(
    *,
    active_capacity: int = 1,
    sleep_capacity: int = 2,
    dwell_config: DwellPolicyConfig = DwellPolicyConfig(),
    pressure_config: PressurePolicyConfig = PressurePolicyConfig(),
) -> ControllerState:
    if active_capacity < 1 or sleep_capacity < 0:
        raise ValueError("invalid capacity bounds")
    return ControllerState(
        active_capacity=active_capacity,
        sleep_capacity=sleep_capacity,
        active_tokens_free=active_capacity,
        sleep_tokens_free=sleep_capacity,
        dwell_config=dwell_config,
        pressure_config=pressure_config,
    )


def _put_attempt(state: ControllerState, rec: AttemptRecord) -> ControllerState:
    items = list(state.attempts)
    for idx, (key, _) in enumerate(items):
        if key == rec.attempt_id:
            items[idx] = (rec.attempt_id, rec)
            return replace(state, attempts=tuple(items))
    items.append((rec.attempt_id, rec))
    return replace(state, attempts=tuple(items))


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
    sink: EventSink | None,
) -> tuple[ControllerState, TransitionEvent]:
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
    if sink is not None:
        sink(ev)
    return replace(state, event_seq=seq), ev


def _reject(state: ControllerState, reason: str) -> TransitionResult:
    return TransitionResult(state=state, accepted=False, reason=reason, events=())


def record_rtt_sample(state: ControllerState, rtt_ms: int) -> ControllerState:
    """Append a bounded round-trip latency sample for adaptive dwell calculations."""
    if rtt_ms < 0:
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
    sink: EventSink | None = None,
) -> TransitionResult:
    """Register a new attempt in COLD before physical staging."""
    if ttl_ms <= 0 or resident_bytes < 0:
        return _reject(state, "invalid_attempt_parameters")
    if state.get_attempt(attempt_id) is not None:
        return _reject(state, "duplicate_attempt_id")
    # Hard freeze sheds new interactive admissions before compromising witness or wakes.
    p_decision = pressure_decision(state.pressure)
    if not p_decision.allow_new_admissions and not capabilities.is_witness:
        return _reject(state, "hard_freeze_shed_admission")

    rec = AttemptRecord(
        attempt_id=attempt_id,
        attempt_pseudonym=attempt_pseudonym,
        tenant_id=tenant_id,
        capabilities=capabilities,
        state=HibernationState.COLD,
        state_epoch=0,
        lease_epoch=0,
        created_at_ms=now_ms,
        expires_at_ms=now_ms + ttl_ms,
        resident_bytes=resident_bytes,
        projected_net_reclaim_bytes=projected_net_reclaim_bytes,
        last_activity_at_ms=now_ms,
        last_completed_op_at_ms=now_ms,
        current_grace_ms=state.dwell_config.initial_hinted_grace_ms,
    )
    next_state = _put_attempt(state, rec)
    next_state, ev = _emit(
        next_state,
        attempt=rec,
        from_state=HibernationState.COLD,
        to_state=HibernationState.COLD,
        reason="admitted_cold",
        now_ms=now_ms,
        tier=SnapshotTier.NONE,
        delta=ResourceDelta(),
        sink=sink,
    )
    return TransitionResult(state=next_state, accepted=True, reason="admitted_cold", events=(ev,))


def stage_warm_ready(
    state: ControllerState,
    attempt_id: str,
    *,
    expected_epoch: int,
    now_ms: int,
    sink: EventSink | None = None,
) -> TransitionResult:
    """Reserve an active physical token and move COLD -> WARM_READY."""
    rec = state.get_attempt(attempt_id)
    if rec is None:
        return _reject(state, "unknown_attempt")
    if rec.state != HibernationState.COLD:
        return _reject(state, "invalid_state")
    if expected_epoch != rec.state_epoch:
        return _reject(state, "stale_epoch")
    if now_ms >= rec.expires_at_ms:
        return _reject(state, "expired")
    p_decision = pressure_decision(state.pressure)
    if not p_decision.allow_new_admissions and not rec.capabilities.is_witness:
        return _reject(state, "hard_freeze_shed_admission")
    if state.active_tokens_free < 1:
        return _reject(state, "no_active_token")

    updated = replace(
        rec,
        state=HibernationState.WARM_READY,
        state_epoch=rec.state_epoch + 1,
        lease_epoch=rec.lease_epoch + 1,
        runnable_vms=1,
        active_token_held=True,
        last_activity_at_ms=now_ms,
        last_completed_op_at_ms=now_ms,
    )
    next_state = replace(
        _put_attempt(state, updated),
        active_tokens_free=state.active_tokens_free - 1,
    )
    delta = ResourceDelta(active_tokens_delta=-1, resident_bytes_delta=updated.resident_bytes)
    next_state, ev = _emit(
        next_state,
        attempt=updated,
        from_state=HibernationState.COLD,
        to_state=HibernationState.WARM_READY,
        reason="warm_staged",
        now_ms=now_ms,
        tier=SnapshotTier.NONE,
        delta=delta,
        sink=sink,
    )
    return TransitionResult(state=next_state, accepted=True, reason="warm_staged", events=(ev,))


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
    updated = replace(
        rec,
        state=HibernationState.ACTIVE_EXEC,
        state_epoch=rec.state_epoch + 1,
        runnable_vms=1,
        in_flight_ops=max(0, in_flight_ops),
        last_activity_at_ms=now_ms,
        idle_since_ms=None,
        hinted_expected_wait_ms=0,
        captures_in_current_turn=0,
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
        sink=sink,
    )
    return TransitionResult(state=next_state, accepted=True, reason=reason, events=(ev,))


def record_completed_op(
    state: ControllerState,
    attempt_id: str,
    *,
    expected_epoch: int,
    now_ms: int,
    remaining_in_flight_ops: int = 0,
    projected_net_reclaim_bytes: int | None = None,
) -> TransitionResult:
    """Record completion of a guest operation without changing lifecycle phase."""
    rec = state.get_attempt(attempt_id)
    if rec is None:
        return _reject(state, "unknown_attempt")
    if rec.state != HibernationState.ACTIVE_EXEC:
        return _reject(state, "invalid_state")
    if expected_epoch != rec.state_epoch:
        return _reject(state, "stale_epoch")
    updated = replace(
        rec,
        in_flight_ops=max(0, remaining_in_flight_ops),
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


def _remember_hint_id(existing: tuple[str, ...], request_id: str) -> tuple[str, ...]:
    items = (*existing, request_id)
    if len(items) > MAX_SEEN_HINT_IDS:
        items = items[-MAX_SEEN_HINT_IDS:]
    return items


def apply_think_hint(
    state: ControllerState,
    hint: ThinkHint,
    *,
    sink: EventSink | None = None,
) -> TransitionResult:
    """Process an authenticated think-time hint (start|end).

    Enforces tenant binding, stale-epoch rejection, request_id deduplication,
    delayed-start suppression after end or newer activity, witness exclusion,
    and strict TTL non-extension.
    """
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
        if hint.turn_seq < rec.highest_turn_seq or hint.turn_seq in rec.ended_turns:
            return TransitionResult(
                state=_put_attempt(state, replace(rec, seen_hint_request_ids=seen)),
                accepted=False,
                reason="delayed_start_after_end",
                events=(),
            )
        if hint.received_at_ms < rec.last_activity_at_ms:
            return TransitionResult(
                state=_put_attempt(state, replace(rec, seen_hint_request_ids=seen)),
                accepted=False,
                reason="delayed_start_before_activity",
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
            highest_turn_seq=max(rec.highest_turn_seq, hint.turn_seq),
            hinted_expected_wait_ms=max(0, hint.expected_wait_ms),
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
            sink=sink,
        )
        return TransitionResult(
            state=next_state, accepted=True, reason="think_hint_start", events=(ev,)
        )

    # ThinkPhase.END: advisory prewake + turn seal so delayed start is ignored.
    ended = rec.ended_turns | {hint.turn_seq}
    highest = max(rec.highest_turn_seq, hint.turn_seq)
    base_updated = replace(
        rec,
        ended_turns=ended,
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
            last_activity_at_ms=max(rec.last_activity_at_ms, hint.received_at_ms),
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
            sink=sink,
        )
        return TransitionResult(
            state=next_state, accepted=True, reason="think_hint_end_prewake", events=(ev,)
        )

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

    return TransitionResult(
        state=next_state,
        accepted=True,
        reason="think_hint_end_recorded",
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
    """Fallback idle transition after 5s since last completed op with explicit idle barrier."""
    rec = state.get_attempt(attempt_id)
    if rec is None:
        return _reject(state, "unknown_attempt")
    if rec.state != HibernationState.ACTIVE_EXEC:
        return _reject(state, "invalid_state")
    if expected_epoch != rec.state_epoch:
        return _reject(state, "stale_epoch")
    eligibility = check_hibernation_eligibility(rec.capabilities)
    if eligibility != EligibilityDenial.ELIGIBLE:
        return _reject(state, eligibility.value)
    if not idle_barrier_confirmed:
        return _reject(state, "idle_barrier_unconfirmed")
    if rec.in_flight_ops > 0:
        return _reject(state, "unresolved_guest_requests")
    if now_ms - rec.last_completed_op_at_ms < state.dwell_config.fallback_idle_ms:
        return _reject(state, "fallback_threshold_not_met")
    if now_ms >= rec.expires_at_ms:
        return _reject(state, "expired")

    updated = replace(
        rec,
        state=HibernationState.THINK_IDLE,
        state_epoch=rec.state_epoch + 1,
        idle_since_ms=rec.last_completed_op_at_ms,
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
        sink=sink,
    )
    return TransitionResult(
        state=next_state, accepted=True, reason="fallback_idle_barrier", events=(ev,)
    )


def evaluate_hibernation_policy(
    state: ControllerState,
    attempt_id: str,
    *,
    now_ms: int,
    has_zram: bool = False,
    fallback_predicted_wait_ms: int = 0,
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

    rec = state.get_attempt(attempt_id)
    if rec is None:
        return _deny("unknown_attempt")
    eligibility = check_hibernation_eligibility(rec.capabilities)
    if eligibility != EligibilityDenial.ELIGIBLE:
        return _deny(eligibility.value, rec.current_grace_ms)
    if rec.state != HibernationState.THINK_IDLE:
        return _deny("not_think_idle", rec.current_grace_ms)
    if now_ms >= rec.expires_at_ms:
        return _deny("expired", rec.current_grace_ms)
    if rec.captures_in_current_turn >= cfg.max_captures_per_turn:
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
        predicted_remaining = max(0, fallback_predicted_wait_ms)

    if predicted_remaining <= min_wait:
        return _deny("wait_below_3x_p99_rtt", rec.current_grace_ms, predicted_remaining)

    p_dec = pressure_decision(state.pressure)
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

    # Select destination tier without creating full tmpfs copies under memory pressure.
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
    else:
        tier = SnapshotTier.RAM_TMPFS

    return HibernationDecision(
        should_hibernate=True,
        reason="eligible_for_hibernation",
        recommended_tier=tier,
        effective_grace_ms=rec.current_grace_ms,
        predicted_remaining_wait_ms=predicted_remaining,
        min_profitable_wait_ms=min_wait,
    )


def select_reclaim_plan(state: ControllerState) -> ReclaimPlan:
    """Under memory pressure, reclaim unpinned cache first then oldest THINK_IDLE with net reclaim."""
    p_dec = pressure_decision(state.pressure)
    if not p_dec.reclaim_think_idle:
        return ReclaimPlan(reclaim_unpinned_cache=False, candidate_attempt_ids=())

    candidates: list[AttemptRecord] = []
    for rec in state.attempt_records():
        if rec.state != HibernationState.THINK_IDLE:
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
    sink: EventSink | None = None,
) -> TransitionResult:
    """Reserve sleep token and base pin before pausing VM: THINK_IDLE -> HIBERNATING."""
    rec = state.get_attempt(attempt_id)
    if rec is None:
        return _reject(state, "unknown_attempt")
    if rec.state != HibernationState.THINK_IDLE:
        return _reject(state, "invalid_state")
    if expected_epoch != rec.state_epoch:
        return _reject(state, "stale_epoch")
    eligibility = check_hibernation_eligibility(rec.capabilities)
    if eligibility != EligibilityDenial.ELIGIBLE:
        return _reject(state, eligibility.value)
    if target_tier == SnapshotTier.NONE or estimated_sleep_bytes < 0:
        return _reject(state, "invalid_target_tier")
    if now_ms >= rec.expires_at_ms:
        return _reject(state, "expired")
    if not state.base_exists:
        return _reject(state, "missing_base_dependency")
    if state.sleep_tokens_free < 1:
        return _reject(state, "no_sleep_token")

    p_dec = pressure_decision(state.pressure)
    if p_dec.mode == PressureMode.HARD_FREEZE:
        return _reject(state, "hard_freeze")
    if target_tier == SnapshotTier.NVME and not p_dec.allow_disk_capture:
        return _reject(state, "disk_capture_blocked")
    if target_tier == SnapshotTier.RAM_TMPFS and state.pressure.mem_pressure_active:
        return _reject(state, "tmpfs_blocked_under_mem_pressure")

    updated = replace(
        rec,
        state=HibernationState.HIBERNATING,
        state_epoch=rec.state_epoch + 1,
        target_tier=target_tier,
        sleep_bytes=estimated_sleep_bytes,
        sleep_tokens_held=rec.sleep_tokens_held + 1,
        pin_base=True,
        paused=False,
        committed=False,
        wake_pending=False,
    )
    next_state = replace(
        _put_attempt(state, updated),
        sleep_tokens_free=state.sleep_tokens_free - 1,
        base_pinned_refs=state.base_pinned_refs + 1,
    )
    delta = ResourceDelta(
        sleep_tokens_delta=-1,
        sleep_bytes_delta=estimated_sleep_bytes,
        base_pins_delta=1,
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
        sink=sink,
    )
    return TransitionResult(
        state=next_state, accepted=True, reason="hibernation_reserved", events=(ev,)
    )


def mark_hibernation_paused(
    state: ControllerState,
    attempt_id: str,
    *,
    expected_epoch: int,
    now_ms: int,
    sink: EventSink | None = None,
) -> TransitionResult:
    """Mark VM paused during HIBERNATING (crossing the pre-pause cancellation boundary)."""
    rec = state.get_attempt(attempt_id)
    if rec is None:
        return _reject(state, "unknown_attempt")
    if rec.state != HibernationState.HIBERNATING or rec.paused:
        return _reject(state, "invalid_state")
    if expected_epoch != rec.state_epoch:
        return _reject(state, "stale_epoch")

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
        sink=sink,
    )
    return TransitionResult(
        state=next_state, accepted=True, reason="hibernation_paused", events=(ev,)
    )


def _double_grace(current_grace_ms: int, cfg: DwellPolicyConfig) -> int:
    return min(cfg.max_grace_ms, max(cfg.initial_hinted_grace_ms, current_grace_ms) * 2)


def request_wake(
    state: ControllerState,
    attempt_id: str,
    *,
    now_ms: int,
    reason: str = "exec_wake",
    sink: EventSink | None = None,
) -> TransitionResult:
    """Handle wake demand across THINK_IDLE, HIBERNATING, HIBERNATED_*, and THAWING.

    Pre-pause HIBERNATING cancels immediately and doubles grace; post-pause
    HIBERNATING coalesces behind commit.
    """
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
        return TransitionResult(state=state, accepted=True, reason="already_active", events=())

    if rec.state == HibernationState.THINK_IDLE:
        updated = replace(
            rec,
            state=HibernationState.ACTIVE_EXEC,
            state_epoch=rec.state_epoch + 1,
            idle_since_ms=None,
            hinted_expected_wait_ms=0,
            last_activity_at_ms=max(rec.last_activity_at_ms, now_ms),
            captures_in_current_turn=0,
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
            sink=sink,
        )
        return TransitionResult(state=next_state, accepted=True, reason=reason, events=(ev,))

    if rec.state == HibernationState.HIBERNATING:
        if not rec.paused:
            # Cancel before pause: release sleep token & base pin, double grace.
            freed_sleep = rec.sleep_tokens_held
            freed_pin = 1 if rec.pin_base else 0
            freed_bytes = rec.sleep_bytes
            updated = replace(
                rec,
                state=HibernationState.ACTIVE_EXEC,
                state_epoch=rec.state_epoch + 1,
                runnable_vms=1,
                sleep_tokens_held=0,
                sleep_bytes=0,
                target_tier=SnapshotTier.NONE,
                pin_base=False,
                wake_pending=False,
                idle_since_ms=None,
                hinted_expected_wait_ms=0,
                last_activity_at_ms=max(rec.last_activity_at_ms, now_ms),
                current_grace_ms=_double_grace(rec.current_grace_ms, state.dwell_config),
            )
            next_state = replace(
                _put_attempt(state, updated),
                sleep_tokens_free=state.sleep_tokens_free + freed_sleep,
                base_pinned_refs=state.base_pinned_refs - freed_pin,
            )
            delta = ResourceDelta(
                sleep_tokens_delta=freed_sleep,
                sleep_bytes_delta=-freed_bytes,
                base_pins_delta=-freed_pin,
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
                sink=sink,
            )
            return TransitionResult(
                state=next_state,
                accepted=True,
                reason="wake_cancelled_pre_pause",
                events=(ev,),
            )

        # Post-pause: coalesce behind commit and double grace on early wake.
        updated = replace(
            rec,
            wake_pending=True,
            current_grace_ms=_double_grace(rec.current_grace_ms, state.dwell_config),
        )
        next_state = _put_attempt(state, updated)
        return TransitionResult(
            state=next_state, accepted=True, reason="wake_coalesced_post_pause", events=()
        )

    if rec.state in HIBERNATED_STATES:
        updated = replace(rec, wake_pending=True)
        return TransitionResult(
            state=_put_attempt(state, updated),
            accepted=True,
            reason="wake_queued",
            events=(),
        )

    if rec.state == HibernationState.THAWING:
        updated = replace(rec, wake_pending=True)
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
    """Fail-closed transition to QUARANTINED, retaining unsafe debt if cgroup survives."""
    prev = rec.state
    had_active = rec.active_token_held
    freed_active = 1 if (had_active and cgroup_empty) else 0
    added_debt = 1 if (had_active and not cgroup_empty) else 0
    freed_sleep = rec.sleep_tokens_held
    freed_pin = 1 if rec.pin_base else 0
    freed_sleep_bytes = rec.sleep_bytes
    freed_res_bytes = rec.resident_bytes if freed_active else 0

    updated = replace(
        rec,
        state=HibernationState.QUARANTINED,
        state_epoch=rec.state_epoch + 1,
        runnable_vms=0,
        active_token_held=False,
        sleep_tokens_held=0,
        sleep_bytes=0,
        tier=SnapshotTier.NONE,
        target_tier=SnapshotTier.NONE,
        pin_base=False,
        unsafe_debt=rec.unsafe_debt or bool(added_debt),
        terminal_ever=True,
        paused=False,
        committed=False,
        demoting=False,
        wake_pending=False,
        delete_pending=False,
        dirty_baseline_valid=False,
        checkpoint_mem_epoch=0,
        checkpoint_disk_epoch=0,
    )
    next_state = replace(
        _put_attempt(state, updated),
        active_tokens_free=state.active_tokens_free + freed_active,
        sleep_tokens_free=state.sleep_tokens_free + freed_sleep,
        unsafe_active_debt=state.unsafe_active_debt + added_debt,
        base_pinned_refs=state.base_pinned_refs - freed_pin,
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
        sink=sink,
    )
    return TransitionResult(state=next_state, accepted=True, reason=reason, events=(ev,))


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

    Known safe pre-commit failures resume the original VM and invalidate the
    dirty baseline; uncertain or corrupt states quarantine with resource debt.
    """
    rec = state.get_attempt(attempt_id)
    if rec is None:
        return _reject(state, "unknown_attempt")
    if rec.state != HibernationState.HIBERNATING or rec.committed:
        return _reject(state, "invalid_state")
    if expected_epoch != rec.state_epoch:
        return _reject(state, "stale_epoch")

    if not safe_resume:
        return _quarantine_attempt(
            state, rec, cgroup_empty=cgroup_empty, reason=reason, now_ms=now_ms, sink=sink
        )

    freed_sleep = rec.sleep_tokens_held
    freed_pin = 1 if rec.pin_base else 0
    freed_bytes = rec.sleep_bytes
    updated = replace(
        rec,
        state=HibernationState.ACTIVE_EXEC,
        state_epoch=rec.state_epoch + 1,
        runnable_vms=1,
        sleep_tokens_held=0,
        sleep_bytes=0,
        target_tier=SnapshotTier.NONE,
        pin_base=False,
        paused=False,
        wake_pending=False,
        dirty_baseline_valid=False,
        idle_since_ms=None,
        last_activity_at_ms=max(rec.last_activity_at_ms, now_ms),
    )
    next_state = replace(
        _put_attempt(state, updated),
        sleep_tokens_free=state.sleep_tokens_free + freed_sleep,
        base_pinned_refs=state.base_pinned_refs - freed_pin,
    )
    delta = ResourceDelta(
        sleep_tokens_delta=freed_sleep,
        sleep_bytes_delta=-freed_bytes,
        base_pins_delta=-freed_pin,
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
        sink=sink,
    )
    return TransitionResult(state=next_state, accepted=True, reason=reason, events=(ev,))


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
    sink: EventSink | None = None,
) -> TransitionResult:
    """Commit checkpoint, confirm empty cgroup, and release active token exactly once."""
    rec = state.get_attempt(attempt_id)
    if rec is None:
        return _reject(state, "unknown_attempt")
    if rec.state != HibernationState.HIBERNATING or not rec.paused:
        return _reject(state, "invalid_state")
    if expected_epoch != rec.state_epoch:
        return _reject(state, "stale_epoch")
    if actual_sleep_bytes < 0:
        return _reject(state, "invalid_sleep_bytes")

    # Mismatched disk/memory epochs or surviving cgroup fail closed to QUARANTINED.
    if mem_epoch <= 0 or mem_epoch != disk_epoch:
        return _quarantine_attempt(
            state,
            rec,
            cgroup_empty=cgroup_empty,
            reason="epoch_mismatch_on_commit",
            now_ms=now_ms,
            sink=sink,
        )
    if not cgroup_empty:
        return _quarantine_attempt(
            state,
            rec,
            cgroup_empty=False,
            reason="surviving_cgroup_post_commit",
            now_ms=now_ms,
            sink=sink,
        )

    dest_state = (
        HibernationState.HIBERNATED_NVME
        if rec.target_tier == SnapshotTier.NVME
        else HibernationState.HIBERNATED_RAM
    )
    bytes_delta = actual_sleep_bytes - rec.sleep_bytes
    updated = replace(
        rec,
        state=dest_state,
        state_epoch=rec.state_epoch + 1,
        tier=rec.target_tier,
        target_tier=SnapshotTier.NONE,
        sleep_bytes=actual_sleep_bytes,
        runnable_vms=0,
        active_token_held=False,
        paused=False,
        committed=True,
        checkpoint_mem_epoch=mem_epoch,
        checkpoint_disk_epoch=disk_epoch,
        hibernated_at_ms=now_ms,
        captures_in_current_turn=rec.captures_in_current_turn + 1,
    )
    next_state = replace(
        _put_attempt(state, updated),
        active_tokens_free=state.active_tokens_free + 1,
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
        sink=sink,
    )
    return TransitionResult(
        state=next_state, accepted=True, reason="hibernation_committed", events=(ev,)
    )


def begin_demote(
    state: ControllerState,
    attempt_id: str,
    *,
    expected_epoch: int,
    now_ms: int,
    sink: EventSink | None = None,
) -> TransitionResult:
    """Reserve a scratch sleep token to copy-verify-swap HIBERNATED_RAM -> HIBERNATED_NVME."""
    rec = state.get_attempt(attempt_id)
    if rec is None:
        return _reject(state, "unknown_attempt")
    if rec.state != HibernationState.HIBERNATED_RAM or rec.demoting:
        return _reject(state, "invalid_state")
    if expected_epoch != rec.state_epoch:
        return _reject(state, "stale_epoch")
    if rec.delete_pending or now_ms >= rec.expires_at_ms:
        return _reject(state, "expired_or_deleting")
    p_dec = pressure_decision(state.pressure)
    if not p_dec.allow_disk_capture:
        return _reject(state, "disk_capture_blocked")
    if state.sleep_tokens_free < 1:
        return _reject(state, "no_sleep_token")

    updated = replace(
        rec,
        state_epoch=rec.state_epoch + 1,
        demoting=True,
        sleep_tokens_held=rec.sleep_tokens_held + 1,
    )
    next_state = replace(
        _put_attempt(state, updated),
        sleep_tokens_free=state.sleep_tokens_free - 1,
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
        sink=sink,
    )
    return TransitionResult(state=next_state, accepted=True, reason="demote_started", events=(ev,))


def complete_demote(
    state: ControllerState,
    attempt_id: str,
    *,
    expected_epoch: int,
    verified_mem_epoch: int,
    verified_disk_epoch: int,
    now_ms: int,
    sink: EventSink | None = None,
) -> TransitionResult:
    """Atomically swap pointer to NVMe and drop the old RAM sleep token."""
    rec = state.get_attempt(attempt_id)
    if rec is None:
        return _reject(state, "unknown_attempt")
    if rec.state != HibernationState.HIBERNATED_RAM or not rec.demoting:
        return _reject(state, "invalid_state")
    if expected_epoch != rec.state_epoch:
        return _reject(state, "stale_epoch")
    if (
        verified_mem_epoch != rec.checkpoint_mem_epoch
        or verified_disk_epoch != rec.checkpoint_disk_epoch
        or verified_mem_epoch != verified_disk_epoch
    ):
        return _quarantine_attempt(
            state,
            rec,
            cgroup_empty=True,
            reason="demote_verification_mismatch",
            now_ms=now_ms,
            sink=sink,
        )

    updated = replace(
        rec,
        state=HibernationState.HIBERNATED_NVME,
        state_epoch=rec.state_epoch + 1,
        tier=SnapshotTier.NVME,
        demoting=False,
        sleep_tokens_held=rec.sleep_tokens_held - 1,
    )
    next_state = replace(
        _put_attempt(state, updated),
        sleep_tokens_free=state.sleep_tokens_free + 1,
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
        sink=sink,
    )
    return TransitionResult(
        state=next_state, accepted=True, reason="demote_committed", events=(ev,)
    )


def abort_demote(
    state: ControllerState,
    attempt_id: str,
    *,
    expected_epoch: int,
    reason: str,
    now_ms: int,
    sink: EventSink | None = None,
) -> TransitionResult:
    """Abort an in-flight tier demotion (e.g. ENOSPC), releasing the scratch sleep token."""
    rec = state.get_attempt(attempt_id)
    if rec is None:
        return _reject(state, "unknown_attempt")
    if rec.state != HibernationState.HIBERNATED_RAM or not rec.demoting:
        return _reject(state, "invalid_state")
    if expected_epoch != rec.state_epoch:
        return _reject(state, "stale_epoch")

    updated = replace(
        rec,
        state_epoch=rec.state_epoch + 1,
        demoting=False,
        sleep_tokens_held=rec.sleep_tokens_held - 1,
    )
    next_state = replace(
        _put_attempt(state, updated),
        sleep_tokens_free=state.sleep_tokens_free + 1,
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
        sink=sink,
    )
    return TransitionResult(state=next_state, accepted=True, reason=reason, events=(ev,))


def begin_thaw(
    state: ControllerState,
    attempt_id: str,
    *,
    expected_epoch: int,
    now_ms: int,
    sink: EventSink | None = None,
) -> TransitionResult:
    """Acquire active physical token while retaining sleep pin: HIBERNATED_* -> THAWING."""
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
    if not rec.pin_base or not state.base_exists:
        return _quarantine_attempt(
            state,
            rec,
            cgroup_empty=True,
            reason="corrupt_or_unpinned_parent",
            now_ms=now_ms,
            sink=sink,
        )
    if rec.checkpoint_mem_epoch <= 0 or rec.checkpoint_mem_epoch != rec.checkpoint_disk_epoch:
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
        sink=sink,
    )
    return TransitionResult(state=next_state, accepted=True, reason="thaw_started", events=(ev,))


def commit_thaw(
    state: ControllerState,
    attempt_id: str,
    *,
    expected_epoch: int,
    loaded_mem_epoch: int,
    loaded_disk_epoch: int,
    now_ms: int,
    sink: EventSink | None = None,
) -> TransitionResult:
    """Validate matched disk+memory epoch, resume VM, bump lease epoch, and drop old sleep pin."""
    rec = state.get_attempt(attempt_id)
    if rec is None:
        return _reject(state, "unknown_attempt")
    if rec.state != HibernationState.THAWING:
        return _reject(state, "invalid_state")
    if expected_epoch != rec.state_epoch:
        return _reject(state, "stale_epoch")

    if (
        loaded_mem_epoch <= 0
        or loaded_mem_epoch != loaded_disk_epoch
        or loaded_mem_epoch != rec.checkpoint_mem_epoch
        or loaded_disk_epoch != rec.checkpoint_disk_epoch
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
        if early_wake
        else rec.current_grace_ms
    )

    freed_sleep = rec.sleep_tokens_held
    freed_pin = 1 if rec.pin_base else 0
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
        pin_base=False,
        committed=False,
        wake_pending=False,
        restored_mem_epoch=loaded_mem_epoch,
        restored_disk_epoch=loaded_disk_epoch,
        checkpoint_mem_epoch=0,
        checkpoint_disk_epoch=0,
        last_thaw_at_ms=now_ms,
        last_activity_at_ms=max(rec.last_activity_at_ms, now_ms),
        last_completed_op_at_ms=max(rec.last_completed_op_at_ms, now_ms),
        idle_since_ms=None,
        hinted_expected_wait_ms=0,
        current_grace_ms=next_grace,
    )
    next_state = replace(
        _put_attempt(state, updated),
        sleep_tokens_free=state.sleep_tokens_free + freed_sleep,
        base_pinned_refs=state.base_pinned_refs - freed_pin,
    )
    delta = ResourceDelta(
        sleep_tokens_delta=freed_sleep,
        sleep_bytes_delta=-freed_bytes,
        base_pins_delta=-freed_pin,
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
        sink=sink,
    )
    return TransitionResult(state=next_state, accepted=True, reason="thaw_committed", events=(ev,))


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
    rec = state.get_attempt(attempt_id)
    if rec is None:
        return _reject(state, "unknown_attempt")
    if rec.state != HibernationState.THAWING:
        return _reject(state, "invalid_state")
    if expected_epoch != rec.state_epoch:
        return _reject(state, "stale_epoch")

    if pre_resume_retryable and cgroup_empty:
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
            sink=sink,
        )
        return TransitionResult(state=next_state, accepted=True, reason=reason, events=(ev,))

    return _quarantine_attempt(
        state, rec, cgroup_empty=cgroup_empty, reason=reason, now_ms=now_ms, sink=sink
    )


def request_delete_or_expire(
    state: ControllerState,
    attempt_id: str,
    *,
    now_ms: int,
    cgroup_empty: bool = True,
    reason: str = "delete",
    sink: EventSink | None = None,
) -> TransitionResult:
    """Cancel pending work, wait for in-flight tx owner, and reap without double release."""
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

    # Resident teardown with surviving cgroup fails closed to QUARANTINED with unsafe debt.
    if rec.active_token_held and not cgroup_empty:
        return _quarantine_attempt(
            state,
            rec,
            cgroup_empty=False,
            reason=f"{reason}_surviving_cgroup",
            now_ms=now_ms,
            sink=sink,
        )

    prev = rec.state
    freed_active = 1 if rec.active_token_held else 0
    freed_sleep = rec.sleep_tokens_held
    freed_pin = 1 if rec.pin_base else 0
    freed_res_bytes = rec.resident_bytes if freed_active else 0
    freed_sleep_bytes = rec.sleep_bytes

    updated = replace(
        rec,
        state=HibernationState.REAPED,
        state_epoch=rec.state_epoch + 1,
        runnable_vms=0,
        active_token_held=False,
        sleep_tokens_held=0,
        sleep_bytes=0,
        tier=SnapshotTier.NONE,
        target_tier=SnapshotTier.NONE,
        pin_base=False,
        terminal_ever=True,
        paused=False,
        committed=False,
        demoting=False,
        wake_pending=False,
        delete_pending=False,
        checkpoint_mem_epoch=0,
        checkpoint_disk_epoch=0,
    )
    next_state = replace(
        _put_attempt(state, updated),
        active_tokens_free=state.active_tokens_free + freed_active,
        sleep_tokens_free=state.sleep_tokens_free + freed_sleep,
        base_pinned_refs=state.base_pinned_refs - freed_pin,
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
        sink=sink,
    )
    return TransitionResult(state=next_state, accepted=True, reason=reason, events=(ev,))


def check_ttl_expiry(
    state: ControllerState,
    attempt_id: str,
    *,
    now_ms: int,
    cgroup_empty: bool = True,
    sink: EventSink | None = None,
) -> TransitionResult:
    """Enforce absolute TTL expiry; think hints never extend expires_at_ms."""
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
    """Reclaim unsafe active token once a quarantined cgroup is confirmed empty."""
    rec = state.get_attempt(attempt_id)
    if rec is None:
        return _reject(state, "unknown_attempt")
    if rec.state != HibernationState.QUARANTINED or not rec.unsafe_debt:
        return _reject(state, "no_unsafe_debt")
    if not cgroup_empty:
        return _reject(state, "cgroup_not_empty")

    updated = replace(rec, unsafe_debt=False)
    next_state = replace(
        _put_attempt(state, updated),
        unsafe_active_debt=state.unsafe_active_debt - 1,
        active_tokens_free=state.active_tokens_free + 1,
    )
    next_state, ev = _emit(
        next_state,
        attempt=updated,
        from_state=HibernationState.QUARANTINED,
        to_state=HibernationState.QUARANTINED,
        reason="quarantine_cgroup_swept",
        now_ms=now_ms,
        tier=SnapshotTier.NONE,
        delta=ResourceDelta(active_tokens_delta=1, unsafe_debt_delta=-1),
        sink=sink,
    )
    return TransitionResult(
        state=next_state, accepted=True, reason="quarantine_cgroup_swept", events=(ev,)
    )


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

    # 2. No stale thaw
    if state.stale_thaw_seen:
        violations.append("inv_no_stale_thaw: stale_thaw_seen")

    # 3. Bounded active/sleep token counts and unsafe resource debt
    active_held = sum(1 for r in recs if r.active_token_held)
    sleep_held = sum(r.sleep_tokens_held for r in recs)
    debt_count = sum(1 for r in recs if r.unsafe_debt)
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
    for r in recs:
        if r.unsafe_debt and (r.state != HibernationState.QUARANTINED or r.active_token_held):
            violations.append(
                f"inv_bounded_tokens_and_debt: {r.attempt_id} unsafe_debt outside quarantine"
            )

    # 4. No unpinned dependency while referenced by sleeping/thawing attempt
    pin_count = sum(1 for r in recs if r.pin_base)
    if state.base_pinned_refs != pin_count:
        violations.append("inv_no_unpinned_dependency: base_pinned_refs mismatch")
    if pin_count > 0 and not state.base_exists:
        violations.append("inv_no_unpinned_dependency: base evicted while pinned")
    for r in recs:
        if r.state in SLEEP_PIPELINE_STATES and (not r.pin_base or not state.base_exists):
            violations.append(
                f"inv_no_unpinned_dependency: {r.attempt_id} in {r.state} without pinned base"
            )

    # 5. Matched disk + memory epoch on checkpoint and restore
    for r in recs:
        if (r.state in HIBERNATED_STATES or r.state == HibernationState.THAWING) and (
            r.checkpoint_mem_epoch <= 0 or r.checkpoint_mem_epoch != r.checkpoint_disk_epoch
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

    # 6. Terminal monotonicity
    for r in recs:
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
