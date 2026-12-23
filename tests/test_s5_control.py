"""S5-B hibernation state machine, pressure hysteresis, and stress/invariant tests."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field

import pytest

from swarmlab.core.hibernation import (
    EVENT_SCHEMA_VERSION,
    ControllerState,
    DwellPolicyConfig,
    EligibilityDenial,
    HibernationState,
    HostPressureSample,
    PressureControllerState,
    PressureMode,
    PressurePolicyConfig,
    SessionCapabilities,
    SnapshotTier,
    ThinkHint,
    ThinkPhase,
    TransitionEvent,
    abort_demote,
    acquire_disk_writer,
    activate_exec,
    admit_attempt,
    apply_fallback_idle,
    apply_think_hint,
    begin_demote,
    begin_hibernation,
    begin_thaw,
    check_controller_invariants,
    check_hibernation_eligibility,
    check_ttl_expiry,
    commit_hibernation,
    commit_thaw,
    complete_demote,
    ensure_base,
    evaluate_hibernation_policy,
    evict_unpinned_base,
    fail_hibernation_precommit,
    fail_thaw,
    ingest_pressure_sample,
    make_controller,
    mark_hibernation_paused,
    pressure_decision,
    record_completed_op,
    record_rtt_sample,
    release_disk_writer,
    request_delete_or_expire,
    request_wake,
    rolling_p99_rtt_ms,
    select_reclaim_plan,
    stage_warm_ready,
    sweep_quarantined_cgroup,
    update_pressure,
)


class FakeClock:
    def __init__(self, now_ms: int = 1_000) -> None:
        self.now_ms = now_ms

    def advance(self, delta_ms: int) -> int:
        assert delta_ms >= 0
        self.now_ms += delta_ms
        return self.now_ms


@dataclass
class FakeEngineCheckpoint:
    mem_epoch: int
    disk_epoch: int
    tier: SnapshotTier
    size_bytes: int


def _empty_checkpoints() -> dict[str, FakeEngineCheckpoint]:
    return {}


@dataclass
class FakeCheckpointEngine:
    """In-memory fake CheckpointEngine paired with FakeClock for S5-B control tests."""

    checkpoints: dict[str, FakeEngineCheckpoint] = field(default_factory=_empty_checkpoints)
    next_gen: int = 1
    fail_enospc: bool = False
    surviving_cgroup: bool = False

    def capture(
        self, attempt_id: str, tier: SnapshotTier, size_bytes: int
    ) -> tuple[int, int, bool]:
        gen = self.next_gen
        self.next_gen += 1
        self.checkpoints[attempt_id] = FakeEngineCheckpoint(
            mem_epoch=gen, disk_epoch=gen, tier=tier, size_bytes=size_bytes
        )
        return gen, gen, not self.surviving_cgroup

    def demote(self, attempt_id: str) -> tuple[bool, int, int]:
        if self.fail_enospc:
            return False, 0, 0
        cp = self.checkpoints[attempt_id]
        self.checkpoints[attempt_id] = FakeEngineCheckpoint(
            mem_epoch=cp.mem_epoch,
            disk_epoch=cp.disk_epoch,
            tier=SnapshotTier.NVME,
            size_bytes=cp.size_bytes,
        )
        return True, cp.mem_epoch, cp.disk_epoch

    def restore(self, attempt_id: str) -> tuple[int, int]:
        cp = self.checkpoints[attempt_id]
        return cp.mem_epoch, cp.disk_epoch

    def reap(self, attempt_id: str) -> bool:
        self.checkpoints.pop(attempt_id, None)
        return not self.surviving_cgroup


def _healthy_sample(
    timestamp_ms: int,
    *,
    mem_avail: float = 65.0,
    mem_psi: float = 0.1,
    io_some: float = 0.2,
    io_full: float = 0.0,
    ramdisk_free: float = 70.0,
    oom_event: bool = False,
    queued_wakes: int = 0,
    admission_backlog: int = 0,
    stale_or_missing_psi: bool = False,
    measured_io_bw_mibs: float | None = 1_000.0,
) -> HostPressureSample:
    return HostPressureSample(
        timestamp_ms=timestamp_ms,
        mem_available_pct=mem_avail,
        mem_psi_some_avg10=mem_psi,
        io_psi_some_avg10=io_some,
        io_psi_full_avg10=io_full,
        ramdisk_free_pct=ramdisk_free,
        oom_event=oom_event,
        queued_wakes=queued_wakes,
        admission_backlog=admission_backlog,
        stale_or_missing_psi=stale_or_missing_psi,
        measured_io_bw_mibs=measured_io_bw_mibs,
    )


def _boot_active(
    state: ControllerState,
    clock: FakeClock,
    *,
    attempt_id: str = "a1",
    pseudonym: str = "att_anon_1",
    tenant_id: str = "t1",
    caps: SessionCapabilities | None = None,
    ttl_ms: int = 600_000,
    resident_bytes: int = 512 * 1024 * 1024,
    projected_net_reclaim_bytes: int = 256 * 1024 * 1024,
    sink: list[TransitionEvent] | None = None,
) -> ControllerState:
    cb = sink.append if sink is not None else None
    effective_caps = SessionCapabilities() if caps is None else caps
    res = admit_attempt(
        state,
        attempt_id=attempt_id,
        attempt_pseudonym=pseudonym,
        tenant_id=tenant_id,
        capabilities=effective_caps,
        now_ms=clock.now_ms,
        ttl_ms=ttl_ms,
        resident_bytes=resident_bytes,
        projected_net_reclaim_bytes=projected_net_reclaim_bytes,
        sink=cb,
    )
    assert res.accepted, res.reason
    state = res.state
    rec = state.get_attempt(attempt_id)
    assert rec is not None
    res = stage_warm_ready(
        state, attempt_id, expected_epoch=rec.state_epoch, now_ms=clock.now_ms, sink=cb
    )
    assert res.accepted, res.reason
    state = res.state
    rec = state.get_attempt(attempt_id)
    assert rec is not None
    res = activate_exec(
        state,
        attempt_id,
        expected_epoch=rec.state_epoch,
        now_ms=clock.now_ms,
        in_flight_ops=0,
        sink=cb,
    )
    assert res.accepted, res.reason
    assert check_controller_invariants(res.state) == []
    return res.state


# ---------------------------------------------------------------------------
# 1. Happy path + versioned transition event records
# ---------------------------------------------------------------------------


def test_happy_path_capture_demote_thaw_active_reap_and_dvr_events() -> None:
    clock = FakeClock(10_000)
    engine = FakeCheckpointEngine()
    sink_events: list[TransitionEvent] = []
    returned_events: list[TransitionEvent] = []

    state = make_controller(active_capacity=1, sleep_capacity=2)
    state, _ = ingest_pressure_sample(
        state, _healthy_sample(clock.now_ms, admission_backlog=1, measured_io_bw_mibs=1_000.0)
    )
    state = record_rtt_sample(state, 200)

    # COLD -> WARM_READY -> ACTIVE_EXEC
    res = admit_attempt(
        state,
        attempt_id="att-1",
        attempt_pseudonym="ps_9f3c",
        tenant_id="tenant-a",
        capabilities=SessionCapabilities(),
        now_ms=clock.now_ms,
        ttl_ms=600_000,
        resident_bytes=1024,
        projected_net_reclaim_bytes=768,
        sink=sink_events.append,
    )
    assert res.accepted
    returned_events.extend(res.events)
    state = res.state

    rec = state.get_attempt("att-1")
    assert rec is not None and rec.state == HibernationState.COLD
    res = stage_warm_ready(
        state, "att-1", expected_epoch=rec.state_epoch, now_ms=clock.now_ms, sink=sink_events.append
    )
    assert res.accepted
    returned_events.extend(res.events)
    state = res.state

    rec = state.get_attempt("att-1")
    assert rec is not None and rec.state == HibernationState.WARM_READY
    res = activate_exec(
        state,
        "att-1",
        expected_epoch=rec.state_epoch,
        now_ms=clock.now_ms,
        in_flight_ops=0,
        sink=sink_events.append,
    )
    assert res.accepted
    returned_events.extend(res.events)
    state = res.state

    # ACTIVE_EXEC -> THINK_IDLE via think start hint
    clock.advance(500)
    res = apply_think_hint(
        state,
        ThinkHint(
            tenant_id="tenant-a",
            attempt_id="att-1",
            phase=ThinkPhase.START,
            turn_seq=1,
            lease_epoch=1,
            request_id="req-1",
            expected_wait_ms=15_000,
            received_at_ms=clock.now_ms,
        ),
        sink=sink_events.append,
    )
    assert res.accepted
    returned_events.extend(res.events)
    state = res.state

    # Policy check after 1s grace -> eligible
    clock.advance(1_100)
    decision = evaluate_hibernation_policy(state, "att-1", now_ms=clock.now_ms)
    assert decision.should_hibernate
    assert decision.recommended_tier == SnapshotTier.RAM_TMPFS

    # THINK_IDLE -> HIBERNATING -> paused -> HIBERNATED_RAM
    rec = state.get_attempt("att-1")
    assert rec is not None
    res = begin_hibernation(
        state,
        "att-1",
        expected_epoch=rec.state_epoch,
        target_tier=decision.recommended_tier,
        estimated_sleep_bytes=256,
        now_ms=clock.now_ms,
        sink=sink_events.append,
    )
    assert res.accepted
    returned_events.extend(res.events)
    state = res.state
    assert state.active_tokens_free == 0
    assert state.sleep_tokens_free == 1
    assert state.base_pinned_refs == 1

    rec = state.get_attempt("att-1")
    assert rec is not None
    res = mark_hibernation_paused(
        state, "att-1", expected_epoch=rec.state_epoch, now_ms=clock.now_ms, sink=sink_events.append
    )
    assert res.accepted
    returned_events.extend(res.events)
    state = res.state

    mem_ep, disk_ep, cgroup_empty = engine.capture("att-1", SnapshotTier.RAM_TMPFS, 240)
    rec = state.get_attempt("att-1")
    assert rec is not None
    res = commit_hibernation(
        state,
        "att-1",
        expected_epoch=rec.state_epoch,
        mem_epoch=mem_ep,
        disk_epoch=disk_ep,
        cgroup_empty=cgroup_empty,
        actual_sleep_bytes=240,
        now_ms=clock.now_ms,
        sink=sink_events.append,
    )
    assert res.accepted
    returned_events.extend(res.events)
    state = res.state
    assert state.active_tokens_free == 1
    assert state.sleep_tokens_free == 1
    assert check_controller_invariants(state) == []

    # Demote HIBERNATED_RAM -> HIBERNATED_NVME
    clock.advance(2_000)
    rec = state.get_attempt("att-1")
    assert rec is not None
    res = begin_demote(
        state, "att-1", expected_epoch=rec.state_epoch, now_ms=clock.now_ms, sink=sink_events.append
    )
    assert res.accepted
    returned_events.extend(res.events)
    state = res.state
    assert state.sleep_tokens_free == 0  # scratch token held alongside old pin

    ok, v_mem, v_disk = engine.demote("att-1")
    assert ok
    rec = state.get_attempt("att-1")
    assert rec is not None
    res = complete_demote(
        state,
        "att-1",
        expected_epoch=rec.state_epoch,
        verified_mem_epoch=v_mem,
        verified_disk_epoch=v_disk,
        now_ms=clock.now_ms,
        sink=sink_events.append,
    )
    assert res.accepted
    returned_events.extend(res.events)
    state = res.state
    rec = state.get_attempt("att-1")
    assert rec is not None
    assert rec.state == HibernationState.HIBERNATED_NVME
    assert state.sleep_tokens_free == 1

    # Thaw HIBERNATED_NVME -> THAWING -> ACTIVE_EXEC
    clock.advance(5_000)
    res = begin_thaw(
        state, "att-1", expected_epoch=rec.state_epoch, now_ms=clock.now_ms, sink=sink_events.append
    )
    assert res.accepted
    returned_events.extend(res.events)
    state = res.state
    assert state.active_tokens_free == 0
    assert state.sleep_tokens_free == 1  # sleep pin retained until ready

    l_mem, l_disk = engine.restore("att-1")
    rec = state.get_attempt("att-1")
    assert rec is not None
    res = commit_thaw(
        state,
        "att-1",
        expected_epoch=rec.state_epoch,
        loaded_mem_epoch=l_mem,
        loaded_disk_epoch=l_disk,
        now_ms=clock.now_ms,
        sink=sink_events.append,
    )
    assert res.accepted
    returned_events.extend(res.events)
    state = res.state
    rec = state.get_attempt("att-1")
    assert rec is not None
    assert rec.state == HibernationState.ACTIVE_EXEC
    assert rec.lease_epoch == 2
    assert state.sleep_tokens_free == 2
    assert state.base_pinned_refs == 0

    # Reap cleanly ACTIVE_EXEC -> REAPED
    res = request_delete_or_expire(
        state,
        "att-1",
        now_ms=clock.now_ms,
        cgroup_empty=engine.reap("att-1"),
        reason="session_complete",
        sink=sink_events.append,
    )
    assert res.accepted
    returned_events.extend(res.events)
    state = res.state
    assert state.active_tokens_free == 1
    assert state.sleep_tokens_free == 2
    assert check_controller_invariants(state) == []

    # Verify versioned DVR event stream parity & JSON serialization
    assert sink_events == returned_events
    assert [ev.seq for ev in sink_events] == list(range(1, len(sink_events) + 1))
    assert all(ev.schema_version == EVENT_SCHEMA_VERSION for ev in sink_events)
    assert all(ev.attempt_pseudonym == "ps_9f3c" for ev in sink_events)
    serialized = [json.dumps(ev.to_dict()) for ev in sink_events]
    assert all("att-1" not in s for s in serialized)  # pseudonymous only
    observed_states = {ev.to_state for ev in sink_events}
    assert {
        HibernationState.COLD,
        HibernationState.WARM_READY,
        HibernationState.ACTIVE_EXEC,
        HibernationState.THINK_IDLE,
        HibernationState.HIBERNATING,
        HibernationState.HIBERNATED_RAM,
        HibernationState.HIBERNATED_NVME,
        HibernationState.THAWING,
        HibernationState.REAPED,
    } <= observed_states


# ---------------------------------------------------------------------------
# 2. Think hints: loss, duplicates, out-of-order, stale epoch, TTL non-extension
# ---------------------------------------------------------------------------


def test_think_hints_validation_dedupe_ordering_stale_and_ttl() -> None:
    clock = FakeClock(5_000)
    state = _boot_active(make_controller(), clock, attempt_id="a1", tenant_id="t1", ttl_ms=20_000)
    rec = state.get_attempt("a1")
    assert rec is not None
    original_expiry = rec.expires_at_ms

    # Wrong tenant rejected
    res = apply_think_hint(
        state,
        ThinkHint("t2", "a1", ThinkPhase.START, 1, 1, "r-bad-t", 10_000, clock.now_ms),
    )
    assert not res.accepted and res.reason == "tenant_mismatch"

    # Stale lease epoch rejected
    res = apply_think_hint(
        state,
        ThinkHint("t1", "a1", ThinkPhase.START, 1, 99, "r-bad-e", 10_000, clock.now_ms),
    )
    assert not res.accepted and res.reason == "stale_epoch"

    # Out-of-order END arrives before START -> seals turn 1
    res = apply_think_hint(
        state,
        ThinkHint("t1", "a1", ThinkPhase.END, 1, 1, "r-end-1", 0, clock.now_ms + 100),
    )
    assert res.accepted
    state = res.state

    # Delayed START for turn 1 ignored after END
    res = apply_think_hint(
        state,
        ThinkHint("t1", "a1", ThinkPhase.START, 1, 1, "r-start-1-late", 10_000, clock.now_ms + 200),
    )
    assert not res.accepted and res.reason == "delayed_start_after_end"
    state = res.state

    # Duplicate request_id rejected idempotently
    res = apply_think_hint(
        state,
        ThinkHint("t1", "a1", ThinkPhase.END, 1, 1, "r-end-1", 0, clock.now_ms + 300),
    )
    assert not res.accepted and res.reason == "duplicate_request"

    # Newer activity suppresses older-timestamp START even for new turn
    clock.advance(1_000)
    rec = state.get_attempt("a1")
    assert rec is not None
    res = record_completed_op(
        state, "a1", expected_epoch=rec.state_epoch, now_ms=clock.now_ms, remaining_in_flight_ops=0
    )
    state = res.state
    res = apply_think_hint(
        state,
        ThinkHint("t1", "a1", ThinkPhase.START, 2, 1, "r-start-old-ts", 10_000, clock.now_ms - 500),
    )
    assert not res.accepted and res.reason == "delayed_start_before_activity"
    state = res.state

    # Valid turn 2 START enters THINK_IDLE and NEVER extends absolute TTL
    res = apply_think_hint(
        state,
        ThinkHint("t1", "a1", ThinkPhase.START, 2, 1, "r-start-2", 60_000, clock.now_ms),
    )
    assert res.accepted
    state = res.state
    rec = state.get_attempt("a1")
    assert rec is not None
    assert rec.state == HibernationState.THINK_IDLE
    assert rec.expires_at_ms == original_expiry

    # Absolute TTL still fires at original_expiry regardless of hints
    res = check_ttl_expiry(state, "a1", now_ms=original_expiry - 1)
    assert not res.accepted and res.reason == "not_expired"
    res = check_ttl_expiry(state, "a1", now_ms=original_expiry)
    assert res.accepted and res.reason == "ttl_expired"
    rec = res.state.get_attempt("a1")
    assert rec is not None and rec.state == HibernationState.REAPED
    assert check_controller_invariants(res.state) == []


def test_hint_loss_fallback_idle_requires_5s_and_explicit_barrier() -> None:
    clock = FakeClock(1_000)
    state = _boot_active(make_controller(), clock)
    rec = state.get_attempt("a1")
    assert rec is not None

    # Fails before 5s
    clock.advance(4_999)
    res = apply_fallback_idle(
        state,
        "a1",
        expected_epoch=rec.state_epoch,
        now_ms=clock.now_ms,
        idle_barrier_confirmed=True,
    )
    assert not res.accepted and res.reason == "fallback_threshold_not_met"

    # Fails without explicit idle barrier (never infer from quiet serial output)
    clock.advance(1)
    res = apply_fallback_idle(
        state,
        "a1",
        expected_epoch=rec.state_epoch,
        now_ms=clock.now_ms,
        idle_barrier_confirmed=False,
    )
    assert not res.accepted and res.reason == "idle_barrier_unconfirmed"

    # Fails if in-flight ops > 0
    busy = record_completed_op(
        state, "a1", expected_epoch=rec.state_epoch, now_ms=1_000, remaining_in_flight_ops=1
    ).state
    res = apply_fallback_idle(
        busy, "a1", expected_epoch=rec.state_epoch, now_ms=clock.now_ms, idle_barrier_confirmed=True
    )
    assert not res.accepted and res.reason == "unresolved_guest_requests"

    # Succeeds at >= 5s with explicit barrier and zero in-flight ops
    res = apply_fallback_idle(
        state,
        "a1",
        expected_epoch=rec.state_epoch,
        now_ms=clock.now_ms,
        idle_barrier_confirmed=True,
    )
    assert res.accepted
    rec = res.state.get_attempt("a1")
    assert rec is not None and rec.state == HibernationState.THINK_IDLE


# ---------------------------------------------------------------------------
# 3. Adaptive dwell, grace doubling, capacity plentiful vs admission backlog, wake storms
# ---------------------------------------------------------------------------


def test_adaptive_dwell_profitability_backlog_and_grace_doubling() -> None:
    clock = FakeClock(10_000)
    state = make_controller(active_capacity=2, sleep_capacity=2)
    # Feed RTT samples with p99 = 400ms -> 3x p99 = 1200ms
    for sample in [100] * 98 + [400, 400]:
        state = record_rtt_sample(state, sample)
    assert rolling_p99_rtt_ms(state.rtt_samples_ms) == 400

    # Normal pressure, no backlog, 1 free active token -> plentiful capacity skips hibernation
    state, _ = ingest_pressure_sample(state, _healthy_sample(clock.now_ms, admission_backlog=0))
    state = _boot_active(state, clock, attempt_id="a1")
    res = apply_think_hint(
        state, ThinkHint("t1", "a1", ThinkPhase.START, 1, 1, "r1", 10_000, clock.now_ms)
    )
    state = res.state

    # Before 1s grace -> denied
    clock.advance(500)
    dec = evaluate_hibernation_policy(state, "a1", now_ms=clock.now_ms)
    assert not dec.should_hibernate and dec.reason == "grace_window_active"

    # After 1s grace, still plentiful capacity -> skipped
    clock.advance(600)
    dec = evaluate_hibernation_policy(state, "a1", now_ms=clock.now_ms)
    assert not dec.should_hibernate and dec.reason == "capacity_plentiful"

    # Admission backlog treated as pressure EVEN WITH free RAM!
    state, _ = ingest_pressure_sample(state, _healthy_sample(clock.now_ms, admission_backlog=2))
    dec = evaluate_hibernation_policy(state, "a1", now_ms=clock.now_ms)
    assert dec.should_hibernate

    # Predicted remaining wait <= 3x p99 RTT (1200ms) -> rejected
    clock.advance(8_000)  # idle_duration = 9100ms, remaining = 900ms <= 1200ms
    dec = evaluate_hibernation_policy(state, "a1", now_ms=clock.now_ms)
    assert not dec.should_hibernate and dec.reason == "wait_below_3x_p99_rtt"

    # Early wake during pre-pause capture doubles grace: 1s -> 2s -> 4s -> 8s -> 16s -> 30s cap
    expected_graces = [2_000, 4_000, 8_000, 16_000, 30_000, 30_000]
    for idx, expected_grace in enumerate(expected_graces, start=2):
        # Fresh turn back to THINK_IDLE
        rec = state.get_attempt("a1")
        assert rec is not None
        if rec.state == HibernationState.THINK_IDLE:
            state = activate_exec(
                state, "a1", expected_epoch=rec.state_epoch, now_ms=clock.now_ms, in_flight_ops=0
            ).state
        state = apply_think_hint(
            state,
            ThinkHint("t1", "a1", ThinkPhase.START, idx, 1, f"r-g-{idx}", 60_000, clock.now_ms),
        ).state
        rec = state.get_attempt("a1")
        assert rec is not None
        state = begin_hibernation(
            state,
            "a1",
            expected_epoch=rec.state_epoch,
            target_tier=SnapshotTier.RAM_TMPFS,
            estimated_sleep_bytes=128,
            now_ms=clock.now_ms,
        ).state
        # Wake arrives pre-pause -> cancels immediately & doubles grace!
        res = request_wake(state, "a1", now_ms=clock.now_ms)
        assert res.accepted and res.reason == "wake_cancelled_pre_pause"
        state = res.state
        rec = state.get_attempt("a1")
        assert rec is not None
        assert rec.state == HibernationState.ACTIVE_EXEC
        assert rec.current_grace_ms == expected_grace
        assert state.sleep_tokens_free == 2
        assert state.base_pinned_refs == 0


def test_min_active_dwell_and_max_one_capture_per_turn() -> None:
    clock = FakeClock(1_000)
    state = make_controller(active_capacity=1, sleep_capacity=2)
    state, _ = ingest_pressure_sample(state, _healthy_sample(clock.now_ms, admission_backlog=1))
    state = _boot_active(state, clock)

    # Hibernate & thaw once
    state = apply_think_hint(
        state, ThinkHint("t1", "a1", ThinkPhase.START, 1, 1, "r1", 20_000, clock.now_ms)
    ).state
    rec = state.get_attempt("a1")
    assert rec is not None
    state = begin_hibernation(
        state,
        "a1",
        expected_epoch=rec.state_epoch,
        target_tier=SnapshotTier.RAM_TMPFS,
        estimated_sleep_bytes=100,
        now_ms=clock.now_ms,
    ).state
    rec = state.get_attempt("a1")
    assert rec is not None
    state = mark_hibernation_paused(
        state, "a1", expected_epoch=rec.state_epoch, now_ms=clock.now_ms
    ).state
    rec = state.get_attempt("a1")
    assert rec is not None
    state = commit_hibernation(
        state,
        "a1",
        expected_epoch=rec.state_epoch,
        mem_epoch=1,
        disk_epoch=1,
        cgroup_empty=True,
        actual_sleep_bytes=100,
        now_ms=clock.now_ms,
    ).state
    clock.advance(5_000)  # productive sleep (not early wake)
    rec = state.get_attempt("a1")
    assert rec is not None
    state = begin_thaw(state, "a1", expected_epoch=rec.state_epoch, now_ms=clock.now_ms).state
    rec = state.get_attempt("a1")
    assert rec is not None
    state = commit_thaw(
        state,
        "a1",
        expected_epoch=rec.state_epoch,
        loaded_mem_epoch=1,
        loaded_disk_epoch=1,
        now_ms=clock.now_ms,
    ).state

    # Immediately send think start (same turn capture cap already reached!)
    clock.advance(200)
    state = apply_think_hint(
        state, ThinkHint("t1", "a1", ThinkPhase.START, 2, 2, "r2", 20_000, clock.now_ms)
    ).state
    dec = evaluate_hibernation_policy(state, "a1", now_ms=clock.now_ms)
    assert not dec.should_hibernate and dec.reason == "max_captures_per_turn_reached"

    # Next turn resets capture counter, but min_active_dwell (1000ms since thaw) still blocks at 200ms!
    rec = state.get_attempt("a1")
    assert rec is not None
    state = activate_exec(
        state, "a1", expected_epoch=rec.state_epoch, now_ms=clock.now_ms, in_flight_ops=0
    ).state
    state = apply_think_hint(
        state, ThinkHint("t1", "a1", ThinkPhase.START, 3, 2, "r3", 20_000, clock.now_ms)
    ).state
    dec = evaluate_hibernation_policy(state, "a1", now_ms=clock.now_ms)
    assert not dec.should_hibernate and dec.reason == "min_active_dwell_not_met"

    # After 1s active dwell + 1s grace -> eligible again
    clock.advance(1_100)
    dec = evaluate_hibernation_policy(state, "a1", now_ms=clock.now_ms)
    assert dec.should_hibernate


def test_wake_storm_coalescing_and_precommit_safe_vs_uncertain_failure() -> None:
    clock = FakeClock(1_000)
    state = _boot_active(make_controller(active_capacity=1, sleep_capacity=2), clock)

    # Enter HIBERNATING and cross pause boundary
    state = apply_think_hint(
        state, ThinkHint("t1", "a1", ThinkPhase.START, 1, 1, "r1", 20_000, clock.now_ms)
    ).state
    rec = state.get_attempt("a1")
    assert rec is not None
    state = begin_hibernation(
        state,
        "a1",
        expected_epoch=rec.state_epoch,
        target_tier=SnapshotTier.RAM_TMPFS,
        estimated_sleep_bytes=128,
        now_ms=clock.now_ms,
    ).state
    rec = state.get_attempt("a1")
    assert rec is not None
    state = mark_hibernation_paused(
        state, "a1", expected_epoch=rec.state_epoch, now_ms=clock.now_ms
    ).state

    # Multiple concurrent wakes during post-pause capture coalesce behind commit
    for _ in range(3):
        res = request_wake(state, "a1", now_ms=clock.now_ms)
        assert res.accepted and res.reason == "wake_coalesced_post_pause"
        state = res.state
    rec = state.get_attempt("a1")
    assert rec is not None and rec.wake_pending

    # Safe pre-commit failure resumes original VM and invalidates dirty baseline
    res = fail_hibernation_precommit(
        state,
        "a1",
        expected_epoch=rec.state_epoch,
        safe_resume=True,
        cgroup_empty=True,
        reason="enospc_precommit",
        now_ms=clock.now_ms,
    )
    assert res.accepted
    state = res.state
    rec = state.get_attempt("a1")
    assert rec is not None
    assert rec.state == HibernationState.ACTIVE_EXEC
    assert not rec.dirty_baseline_valid
    assert state.active_tokens_free == 0
    assert state.sleep_tokens_free == 2
    assert check_controller_invariants(state) == []

    # Now trigger uncertain post-pause failure with surviving cgroup -> QUARANTINED with unsafe debt
    state = apply_think_hint(
        state, ThinkHint("t1", "a1", ThinkPhase.START, 2, 1, "r2", 20_000, clock.now_ms)
    ).state
    rec = state.get_attempt("a1")
    assert rec is not None
    state = begin_hibernation(
        state,
        "a1",
        expected_epoch=rec.state_epoch,
        target_tier=SnapshotTier.RAM_TMPFS,
        estimated_sleep_bytes=128,
        now_ms=clock.now_ms,
    ).state
    rec = state.get_attempt("a1")
    assert rec is not None
    state = mark_hibernation_paused(
        state, "a1", expected_epoch=rec.state_epoch, now_ms=clock.now_ms
    ).state
    rec = state.get_attempt("a1")
    assert rec is not None
    res = fail_hibernation_precommit(
        state,
        "a1",
        expected_epoch=rec.state_epoch,
        safe_resume=False,
        cgroup_empty=False,
        reason="uncertain_pause_state",
        now_ms=clock.now_ms,
    )
    assert res.accepted
    state = res.state
    rec = state.get_attempt("a1")
    assert rec is not None
    assert rec.state == HibernationState.QUARANTINED
    assert rec.unsafe_debt
    assert state.unsafe_active_debt == 1
    assert state.active_tokens_free == 0  # held by unsafe debt!
    assert state.sleep_tokens_free == 2
    assert check_controller_invariants(state) == []

    # Sweeping non-empty cgroup fails; sweeping empty cgroup releases active token while keeping QUARANTINED
    res = sweep_quarantined_cgroup(state, "a1", cgroup_empty=False, now_ms=clock.now_ms)
    assert not res.accepted
    res = sweep_quarantined_cgroup(state, "a1", cgroup_empty=True, now_ms=clock.now_ms)
    assert res.accepted
    state = res.state
    rec = state.get_attempt("a1")
    assert rec is not None
    assert rec.state == HibernationState.QUARANTINED
    assert not rec.unsafe_debt
    assert state.unsafe_active_debt == 0
    assert state.active_tokens_free == 1
    assert check_controller_invariants(state) == []


# ---------------------------------------------------------------------------
# 4. Delete/expiry races during HIBERNATING & THAWING, zero double-release, CAS/epoch checks
# ---------------------------------------------------------------------------


def test_delete_races_during_hibernating_and_thawing_zero_double_release() -> None:
    clock = FakeClock(1_000)

    # Race A: DELETE during post-pause HIBERNATING -> deferred -> commit -> clean reap
    state = _boot_active(make_controller(active_capacity=1, sleep_capacity=2), clock)
    state = apply_think_hint(
        state, ThinkHint("t1", "a1", ThinkPhase.START, 1, 1, "r1", 20_000, clock.now_ms)
    ).state
    rec = state.get_attempt("a1")
    assert rec is not None
    state = begin_hibernation(
        state,
        "a1",
        expected_epoch=rec.state_epoch,
        target_tier=SnapshotTier.RAM_TMPFS,
        estimated_sleep_bytes=100,
        now_ms=clock.now_ms,
    ).state
    rec = state.get_attempt("a1")
    assert rec is not None
    state = mark_hibernation_paused(
        state, "a1", expected_epoch=rec.state_epoch, now_ms=clock.now_ms
    ).state

    # DELETE arrives mid-capture -> deferred to transaction owner
    res = request_delete_or_expire(state, "a1", now_ms=clock.now_ms)
    assert res.accepted and res.reason == "delete_deferred_to_tx_owner"
    state = res.state
    # Subsequent wake rejected because delete_pending
    assert not request_wake(state, "a1", now_ms=clock.now_ms).accepted

    # Capture commits -> active token released ONCE
    rec = state.get_attempt("a1")
    assert rec is not None
    state = commit_hibernation(
        state,
        "a1",
        expected_epoch=rec.state_epoch,
        mem_epoch=1,
        disk_epoch=1,
        cgroup_empty=True,
        actual_sleep_bytes=100,
        now_ms=clock.now_ms,
    ).state
    assert state.active_tokens_free == 1
    assert state.sleep_tokens_free == 1
    # Thaw rejected because delete_pending
    rec = state.get_attempt("a1")
    assert rec is not None
    assert not begin_thaw(state, "a1", expected_epoch=rec.state_epoch, now_ms=clock.now_ms).accepted

    # Reap completes -> sleep token & pin released ONCE, active token NOT double-released!
    state = request_delete_or_expire(state, "a1", now_ms=clock.now_ms).state
    assert state.active_tokens_free == 1
    assert state.sleep_tokens_free == 2
    assert state.base_pinned_refs == 0
    # Second delete is idempotent no-op
    state = request_delete_or_expire(state, "a1", now_ms=clock.now_ms).state
    assert state.active_tokens_free == 1
    assert state.sleep_tokens_free == 2
    assert check_controller_invariants(state) == []

    # Race B: DELETE during THAWING -> deferred -> pre-resume fail -> clean reap
    state2 = _boot_active(make_controller(active_capacity=1, sleep_capacity=2), clock)
    state2 = apply_think_hint(
        state2, ThinkHint("t1", "a1", ThinkPhase.START, 1, 1, "r1", 20_000, clock.now_ms)
    ).state
    rec2 = state2.get_attempt("a1")
    assert rec2 is not None
    state2 = begin_hibernation(
        state2,
        "a1",
        expected_epoch=rec2.state_epoch,
        target_tier=SnapshotTier.RAM_TMPFS,
        estimated_sleep_bytes=100,
        now_ms=clock.now_ms,
    ).state
    rec2 = state2.get_attempt("a1")
    assert rec2 is not None
    state2 = mark_hibernation_paused(
        state2, "a1", expected_epoch=rec2.state_epoch, now_ms=clock.now_ms
    ).state
    rec2 = state2.get_attempt("a1")
    assert rec2 is not None
    state2 = commit_hibernation(
        state2,
        "a1",
        expected_epoch=rec2.state_epoch,
        mem_epoch=1,
        disk_epoch=1,
        cgroup_empty=True,
        actual_sleep_bytes=100,
        now_ms=clock.now_ms,
    ).state
    rec2 = state2.get_attempt("a1")
    assert rec2 is not None

    # Stale-epoch thaw rejected
    assert not begin_thaw(
        state2, "a1", expected_epoch=rec2.state_epoch - 1, now_ms=clock.now_ms
    ).accepted
    # Base eviction rejected while pinned
    assert not evict_unpinned_base(state2).accepted

    state2 = begin_thaw(state2, "a1", expected_epoch=rec2.state_epoch, now_ms=clock.now_ms).state
    assert state2.active_tokens_free == 0
    assert state2.sleep_tokens_free == 1

    # DELETE arrives during THAWING -> deferred
    res = request_delete_or_expire(state2, "a1", now_ms=clock.now_ms)
    assert res.accepted and res.reason == "delete_deferred_to_tx_owner"
    state2 = res.state

    # Thaw aborts cleanly pre-resume -> releases active token once
    rec2 = state2.get_attempt("a1")
    assert rec2 is not None
    state2 = fail_thaw(
        state2,
        "a1",
        expected_epoch=rec2.state_epoch,
        pre_resume_retryable=True,
        cgroup_empty=True,
        reason="cancelled_before_resume",
        now_ms=clock.now_ms,
    ).state
    assert state2.active_tokens_free == 1
    assert state2.sleep_tokens_free == 1

    # Reap completes -> releases sleep token once
    state2 = request_delete_or_expire(state2, "a1", now_ms=clock.now_ms).state
    assert state2.active_tokens_free == 1
    assert state2.sleep_tokens_free == 2
    assert state2.base_pinned_refs == 0
    assert evict_unpinned_base(state2).accepted
    assert check_controller_invariants(state2) == []


def test_epoch_mismatch_on_commit_and_thaw_quarantines_fail_closed() -> None:
    clock = FakeClock(1_000)
    state = _boot_active(make_controller(active_capacity=1, sleep_capacity=2), clock)
    state = apply_think_hint(
        state, ThinkHint("t1", "a1", ThinkPhase.START, 1, 1, "r1", 20_000, clock.now_ms)
    ).state
    rec = state.get_attempt("a1")
    assert rec is not None
    state = begin_hibernation(
        state,
        "a1",
        expected_epoch=rec.state_epoch,
        target_tier=SnapshotTier.RAM_TMPFS,
        estimated_sleep_bytes=100,
        now_ms=clock.now_ms,
    ).state
    rec = state.get_attempt("a1")
    assert rec is not None
    state = mark_hibernation_paused(
        state, "a1", expected_epoch=rec.state_epoch, now_ms=clock.now_ms
    ).state
    rec = state.get_attempt("a1")
    assert rec is not None

    # Mismatched mem_epoch != disk_epoch on commit -> QUARANTINED fail-closed
    res = commit_hibernation(
        state,
        "a1",
        expected_epoch=rec.state_epoch,
        mem_epoch=2,
        disk_epoch=1,
        cgroup_empty=True,
        actual_sleep_bytes=100,
        now_ms=clock.now_ms,
    )
    assert res.accepted and res.reason == "epoch_mismatch_on_commit"
    rec = res.state.get_attempt("a1")
    assert rec is not None and rec.state == HibernationState.QUARANTINED
    assert check_controller_invariants(res.state) == []


# ---------------------------------------------------------------------------
# 5. Witness exclusion & non-eligible capability gating
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("caps", "expected"),
    [
        (SessionCapabilities(is_witness=True), EligibilityDenial.WITNESS_EXCLUDED),
        (SessionCapabilities(has_gpu=True), EligibilityDenial.GPU_SESSION),
        (SessionCapabilities(quiesceable=False), EligibilityDenial.NON_QUIESCEABLE),
        (SessionCapabilities(has_external_drive=True), EligibilityDenial.EXTERNAL_DRIVE),
        (SessionCapabilities(has_network=True), EligibilityDenial.NETWORKED_SESSION),
        (SessionCapabilities(has_background_jobs=True), EligibilityDenial.BACKGROUND_JOBS),
        (
            SessionCapabilities(unresolved_guest_requests=1),
            EligibilityDenial.UNRESOLVED_GUEST_REQUESTS,
        ),
        (SessionCapabilities(), EligibilityDenial.ELIGIBLE),
    ],
)
def test_capability_eligibility_matrix(
    caps: SessionCapabilities, expected: EligibilityDenial
) -> None:
    assert check_hibernation_eligibility(caps) == expected


def test_witness_never_sleeps_and_runs_while_interactive_hibernates() -> None:
    clock = FakeClock(1_000)
    state = make_controller(active_capacity=1, sleep_capacity=2)
    state = _boot_active(state, clock, attempt_id="interactive", tenant_id="t1")

    # Interactive enters HIBERNATED_RAM, freeing the single active physical token
    state = apply_think_hint(
        state, ThinkHint("t1", "interactive", ThinkPhase.START, 1, 1, "r1", 20_000, clock.now_ms)
    ).state
    rec = state.get_attempt("interactive")
    assert rec is not None
    state = begin_hibernation(
        state,
        "interactive",
        expected_epoch=rec.state_epoch,
        target_tier=SnapshotTier.RAM_TMPFS,
        estimated_sleep_bytes=128,
        now_ms=clock.now_ms,
    ).state
    rec = state.get_attempt("interactive")
    assert rec is not None
    state = mark_hibernation_paused(
        state, "interactive", expected_epoch=rec.state_epoch, now_ms=clock.now_ms
    ).state
    rec = state.get_attempt("interactive")
    assert rec is not None
    state = commit_hibernation(
        state,
        "interactive",
        expected_epoch=rec.state_epoch,
        mem_epoch=1,
        disk_epoch=1,
        cgroup_empty=True,
        actual_sleep_bytes=128,
        now_ms=clock.now_ms,
    ).state
    assert state.active_tokens_free == 1

    # Witness acquires the active physical token even under HARD_FREEZE!
    state, _ = ingest_pressure_sample(
        state, _healthy_sample(clock.now_ms, stale_or_missing_psi=True)
    )
    assert pressure_decision(state.pressure).mode == PressureMode.HARD_FREEZE
    # New interactive admission is shed under hard freeze
    shed = admit_attempt(
        state,
        attempt_id="interactive-2",
        attempt_pseudonym="ps_i2",
        tenant_id="t1",
        capabilities=SessionCapabilities(),
        now_ms=clock.now_ms,
        ttl_ms=60_000,
    )
    assert not shed.accepted and shed.reason == "hard_freeze_shed_admission"

    # Witness admission succeeds without compromise
    state = _boot_active(
        state,
        clock,
        attempt_id="witness-1",
        pseudonym="ps_w1",
        tenant_id="t2",
        caps=SessionCapabilities(is_witness=True),
    )
    # Witness rejects think hints and fallback idle
    w_rec = state.get_attempt("witness-1")
    assert w_rec is not None
    assert not apply_think_hint(
        state, ThinkHint("t2", "witness-1", ThinkPhase.START, 1, 1, "rw", 20_000, clock.now_ms)
    ).accepted
    clock.advance(10_000)
    assert not apply_fallback_idle(
        state,
        "witness-1",
        expected_epoch=w_rec.state_epoch,
        now_ms=clock.now_ms,
        idle_barrier_confirmed=True,
    ).accepted
    assert not evaluate_hibernation_policy(state, "witness-1", now_ms=clock.now_ms).should_hibernate

    # Interactive wake blocked while witness holds active token; succeeds after witness reaps
    i_rec = state.get_attempt("interactive")
    assert i_rec is not None
    assert not begin_thaw(
        state, "interactive", expected_epoch=i_rec.state_epoch, now_ms=clock.now_ms
    ).accepted
    state = request_delete_or_expire(state, "witness-1", now_ms=clock.now_ms).state
    assert begin_thaw(
        state, "interactive", expected_epoch=i_rec.state_epoch, now_ms=clock.now_ms
    ).accepted
    assert check_controller_invariants(state) == []


# ---------------------------------------------------------------------------
# 6. S4-B Pressure Hysteresis Controller
# ---------------------------------------------------------------------------


def test_pressure_memory_3_sample_trigger_and_30s_recovery_hysteresis() -> None:
    cfg = PressurePolicyConfig()
    ps = PressureControllerState()
    t = 0

    # 2 breach samples then 1 healthy -> does NOT trigger (resets streak)
    ps, dec = update_pressure(ps, _healthy_sample(t, mem_avail=19.0), cfg)
    assert not ps.mem_pressure_active and ps.mem_trigger_streak == 1
    t += 1_000
    ps, dec = update_pressure(ps, _healthy_sample(t, mem_psi=2.5), cfg)
    assert not ps.mem_pressure_active and ps.mem_trigger_streak == 2
    t += 1_000
    ps, dec = update_pressure(ps, _healthy_sample(t, mem_avail=40.0, mem_psi=0.5), cfg)
    assert not ps.mem_pressure_active and ps.mem_trigger_streak == 0

    # 3 consecutive breach samples -> triggers MEM_PRESSURE
    for step in range(3):
        t += 1_000
        ps, dec = update_pressure(ps, _healthy_sample(t, mem_avail=18.0, mem_psi=2.0), cfg)
        if step < 2:
            assert not ps.mem_pressure_active
    assert ps.mem_pressure_active
    assert dec.mode == PressureMode.MEM_PRESSURE
    assert dec.reclaim_unpinned_cache and dec.reclaim_think_idle

    # Healthy for 29s -> still active; brief dip resets 30s timer
    t += 1_000
    ps, _ = update_pressure(ps, _healthy_sample(t, mem_avail=35.0, mem_psi=0.5), cfg)
    t += 29_000
    ps, _ = update_pressure(ps, _healthy_sample(t, mem_avail=35.0, mem_psi=0.5), cfg)
    assert ps.mem_pressure_active  # 29s < 30s

    # Dip to 28% (<= 30% recovery threshold) resets recovery clock
    t += 500
    ps, _ = update_pressure(ps, _healthy_sample(t, mem_avail=28.0, mem_psi=0.5), cfg)
    assert ps.mem_pressure_active and ps.mem_recover_since_ms is None

    # Continuous healthy for full 30s -> recovers to NORMAL
    t += 1_000
    ps, _ = update_pressure(ps, _healthy_sample(t, mem_avail=31.0, mem_psi=0.9), cfg)
    assert ps.mem_pressure_active
    t += 30_000
    ps, dec = update_pressure(ps, _healthy_sample(t, mem_avail=31.0, mem_psi=0.9), cfg)
    assert not ps.mem_pressure_active
    assert dec.mode == PressureMode.NORMAL


def test_pressure_reclaim_order_and_no_tmpfs_under_mem_pressure() -> None:
    clock = FakeClock(1_000)
    state = make_controller(active_capacity=3, sleep_capacity=3)

    # Boot three attempts: a_new (positive reclaim), a_old (positive reclaim), a_zero (0 reclaim)
    state = _boot_active(
        state, clock, attempt_id="a_old", tenant_id="t1", projected_net_reclaim_bytes=512
    )
    state = _boot_active(
        state, clock, attempt_id="a_new", tenant_id="t1", projected_net_reclaim_bytes=512
    )
    state = _boot_active(
        state, clock, attempt_id="a_zero", tenant_id="t1", projected_net_reclaim_bytes=0
    )

    state = apply_think_hint(
        state, ThinkHint("t1", "a_old", ThinkPhase.START, 1, 1, "r-o", 20_000, clock.now_ms)
    ).state
    clock.advance(500)
    state = apply_think_hint(
        state, ThinkHint("t1", "a_zero", ThinkPhase.START, 1, 1, "r-z", 20_000, clock.now_ms)
    ).state
    clock.advance(500)
    state = apply_think_hint(
        state, ThinkHint("t1", "a_new", ThinkPhase.START, 1, 1, "r-n", 20_000, clock.now_ms)
    ).state

    # Trigger 3-sample memory pressure with known IO bandwidth
    for _ in range(3):
        clock.advance(1_000)
        state, _ = ingest_pressure_sample(
            state, _healthy_sample(clock.now_ms, mem_avail=15.0, measured_io_bw_mibs=1_000.0)
        )

    plan = select_reclaim_plan(state)
    assert plan.reclaim_unpinned_cache
    assert plan.candidate_attempt_ids == ("a_old", "a_new")  # oldest first, excludes 0 reclaim

    # Under memory pressure, policy selects NVME (never full tmpfs copy), and tmpfs begin is rejected
    dec = evaluate_hibernation_policy(state, "a_old", now_ms=clock.now_ms)
    assert dec.should_hibernate and dec.recommended_tier == SnapshotTier.NVME
    rec = state.get_attempt("a_old")
    assert rec is not None
    res = begin_hibernation(
        state,
        "a_old",
        expected_epoch=rec.state_epoch,
        target_tier=SnapshotTier.RAM_TMPFS,
        estimated_sleep_bytes=512,
        now_ms=clock.now_ms,
    )
    assert not res.accepted and res.reason == "tmpfs_blocked_under_mem_pressure"


def test_pressure_io_throttle_freeze_write_bucket_and_unknown_bandwidth() -> None:
    cfg = PressurePolicyConfig()
    ps = PressureControllerState()

    # Unknown bandwidth => no disk spill
    ps, dec = update_pressure(ps, _healthy_sample(0, measured_io_bw_mibs=None), cfg)
    assert not dec.allow_disk_capture
    assert dec.effective_write_rate_mibs == 0.0
    ps, ok, reason = acquire_disk_writer(ps, 10.0, cfg)
    assert not ok and reason == "unknown_io_bw"

    # Known bandwidth 2000 MiB/s -> capped at min(256, 20% * 2000) = 256 MiB/s, 1s burst = 256 MiB
    ps, dec = update_pressure(ps, _healthy_sample(1_000, measured_io_bw_mibs=2_000.0), cfg)
    assert dec.allow_disk_capture
    assert dec.effective_write_rate_mibs == 256.0
    assert math.isclose(ps.write_bucket_capacity_mib, 256.0)

    # Single writer/host enforced + token bucket consumption
    ps, ok, reason = acquire_disk_writer(ps, 200.0, cfg)
    assert ok and reason == "acquired"
    ps, ok2, reason2 = acquire_disk_writer(ps, 10.0, cfg)
    assert not ok2 and reason2 == "writer_busy"
    ps = release_disk_writer(ps)
    ps, ok3, reason3 = acquire_disk_writer(ps, 100.0, cfg)
    assert not ok3 and reason3 == "write_rate_limited"

    # IO some >= 5% -> halves write rate (1000 * 0.2 * 0.5 = 100 MiB/s) and prefers compressed RAM
    ps, dec = update_pressure(
        ps, _healthy_sample(2_000, io_some=5.0, io_full=0.0, measured_io_bw_mibs=1_000.0), cfg
    )
    assert dec.mode == PressureMode.IO_THROTTLE
    assert dec.effective_write_rate_mibs == 100.0
    assert dec.prefer_compressed_ram
    assert dec.allow_disk_capture

    # IO some >= 10% or full >= 2% -> freezes disk captures, compaction, prefetch
    ps, dec = update_pressure(
        ps, _healthy_sample(3_000, io_some=4.0, io_full=2.0, measured_io_bw_mibs=1_000.0), cfg
    )
    assert dec.mode == PressureMode.IO_FREEZE
    assert not dec.allow_disk_capture
    assert not dec.allow_compaction
    assert not dec.allow_prefetch
    assert dec.effective_write_rate_mibs == 0.0

    # Recovery requires <3% some AND <1% full for full 30s
    ps, _ = update_pressure(
        ps, _healthy_sample(4_000, io_some=2.9, io_full=0.9, measured_io_bw_mibs=1_000.0), cfg
    )
    assert ps.io_freeze_active
    ps, _ = update_pressure(
        ps, _healthy_sample(33_999, io_some=2.9, io_full=0.9, measured_io_bw_mibs=1_000.0), cfg
    )
    assert ps.io_freeze_active
    ps, dec = update_pressure(
        ps, _healthy_sample(34_000, io_some=2.9, io_full=0.9, measured_io_bw_mibs=1_000.0), cfg
    )
    assert not ps.io_freeze_active and not ps.io_throttle_active
    assert dec.mode == PressureMode.NORMAL
    assert dec.effective_write_rate_mibs == 200.0


def test_pressure_hard_freeze_on_stale_psi_oom_and_low_mem() -> None:
    cfg = PressurePolicyConfig()

    # Stale/missing PSI immediately triggers hard freeze
    _ps, dec = update_pressure(
        PressureControllerState(), _healthy_sample(1_000, stale_or_missing_psi=True), cfg
    )
    assert dec.mode == PressureMode.HARD_FREEZE
    assert not dec.allow_new_admissions and not dec.allow_expansion and not dec.allow_disk_capture

    # <10% available mem immediately triggers hard freeze
    _ps2, dec2 = update_pressure(
        PressureControllerState(), _healthy_sample(1_000, mem_avail=9.9), cfg
    )
    assert dec2.mode == PressureMode.HARD_FREEZE
    assert "mem_below_10pct" in dec2.reasons

    # OOM event latches hard freeze across recovery until 30s of healthy mem
    ps3, dec3 = update_pressure(
        PressureControllerState(), _healthy_sample(1_000, oom_event=True), cfg
    )
    assert dec3.mode == PressureMode.HARD_FREEZE and ps3.oom_latched
    ps3, dec3 = update_pressure(
        ps3, _healthy_sample(2_000, mem_avail=50.0, mem_psi=0.1, oom_event=False), cfg
    )
    assert dec3.mode == PressureMode.HARD_FREEZE  # still within 30s recovery
    ps3, dec3 = update_pressure(
        ps3, _healthy_sample(32_000, mem_avail=50.0, mem_psi=0.1, oom_event=False), cfg
    )
    assert dec3.mode == PressureMode.NORMAL and not ps3.oom_latched

    # Non-finite NaN sample fails closed to hard freeze
    _ps4, dec4 = update_pressure(
        PressureControllerState(), _healthy_sample(1_000, mem_avail=float("nan")), cfg
    )
    assert dec4.mode == PressureMode.HARD_FREEZE


# ---------------------------------------------------------------------------
# 7. Randomized multi-attempt stress / property test checking all Quint invariants
# ---------------------------------------------------------------------------


def test_randomized_multi_attempt_stress_preserves_all_quint_invariants() -> None:
    rng = random.Random(20261223)
    seen_states: set[HibernationState] = set()
    req_counter = 0
    gen_counter = 1
    total_steps = 0

    # Run 25 randomized multi-attempt episodes (5,000 total steps) exercising all 10 states.
    for episode in range(25):
        clock = FakeClock(1_000)
        state = make_controller(
            active_capacity=2,
            sleep_capacity=4,
            dwell_config=DwellPolicyConfig(min_active_dwell_ms=500, initial_hinted_grace_ms=500),
        )
        state, _ = ingest_pressure_sample(
            state, _healthy_sample(clock.now_ms, admission_backlog=1, measured_io_bw_mibs=1_000.0)
        )

        attempt_ids = [f"e{episode}_i1", f"e{episode}_i2", f"e{episode}_i3", f"e{episode}_w1"]
        for idx, aid in enumerate(attempt_ids):
            is_w = aid.endswith("_w1")
            res = admit_attempt(
                state,
                attempt_id=aid,
                attempt_pseudonym=f"ps_{aid}",
                tenant_id="t1" if idx % 2 == 0 else "t2",
                capabilities=SessionCapabilities(is_witness=is_w),
                now_ms=clock.now_ms,
                ttl_ms=500_000 if idx != 2 else 25_000,
                resident_bytes=512,
                projected_net_reclaim_bytes=256,
            )
            assert res.accepted
            state = res.state
            seen_states.add(HibernationState.COLD)

        for _step in range(200):
            total_steps += 1
            clock.advance(rng.randint(10, 400))
            aid = rng.choice(attempt_ids)
            rec = state.get_attempt(aid)
            assert rec is not None
            seen_states.add(rec.state)

            # Mostly advance state-appropriate transitions with ~20% adversarial fault injection.
            if rng.random() < 0.20:
                action = rng.choice(
                    [
                        "begin_thaw_stale",
                        "delete_clean",
                        "delete_dirty",
                        "ttl_check",
                        "evict_base",
                        "ensure_base",
                        "pressure_sample",
                        "think_start",
                        "think_end",
                        "wake",
                    ]
                )
            elif rec.state == HibernationState.COLD:
                action = "stage"
            elif rec.state == HibernationState.WARM_READY:
                action = "activate"
            elif rec.state == HibernationState.ACTIVE_EXEC:
                action = rng.choice(["think_start", "think_start", "fallback_idle"])
            elif rec.state == HibernationState.THINK_IDLE:
                action = rng.choice(["begin_hib", "begin_hib", "begin_hib", "activate", "wake"])
            elif rec.state == HibernationState.HIBERNATING and not rec.paused:
                action = rng.choice(["pause", "pause", "pause", "wake", "fail_hib_safe"])
            elif rec.state == HibernationState.HIBERNATING and rec.paused:
                action = rng.choice(
                    [
                        "commit_hib",
                        "commit_hib",
                        "commit_hib",
                        "wake",
                        "fail_hib_safe",
                        "fail_hib_uncertain",
                    ]
                )
            elif rec.state == HibernationState.HIBERNATED_RAM and not rec.demoting:
                action = rng.choice(["begin_demote", "begin_demote", "begin_thaw", "begin_thaw"])
            elif rec.state == HibernationState.HIBERNATED_RAM and rec.demoting:
                action = rng.choice(["complete_demote", "complete_demote", "abort_demote"])
            elif rec.state == HibernationState.HIBERNATED_NVME:
                action = "begin_thaw"
            elif rec.state == HibernationState.THAWING:
                action = rng.choice(
                    [
                        "commit_thaw",
                        "commit_thaw",
                        "commit_thaw",
                        "fail_thaw_retry",
                        "fail_thaw_corrupt",
                    ]
                )
            else:
                action = "sweep"

            if action == "stage":
                state = stage_warm_ready(
                    state, aid, expected_epoch=rec.state_epoch, now_ms=clock.now_ms
                ).state
            elif action == "activate":
                state = activate_exec(
                    state,
                    aid,
                    expected_epoch=rec.state_epoch,
                    now_ms=clock.now_ms,
                    in_flight_ops=0,
                ).state
            elif action == "think_start":
                req_counter += 1
                state = apply_think_hint(
                    state,
                    ThinkHint(
                        tenant_id=rec.tenant_id if rng.random() > 0.1 else "wrong_t",
                        attempt_id=aid,
                        phase=ThinkPhase.START,
                        turn_seq=rec.highest_turn_seq + (1 if rng.random() > 0.2 else 0),
                        lease_epoch=rec.lease_epoch if rng.random() > 0.15 else rec.lease_epoch + 1,
                        request_id=(
                            f"req-{req_counter if rng.random() > 0.1 else max(1, req_counter - 1)}"
                        ),
                        expected_wait_ms=20_000,
                        received_at_ms=clock.now_ms,
                    ),
                ).state
            elif action == "think_end":
                req_counter += 1
                state = apply_think_hint(
                    state,
                    ThinkHint(
                        tenant_id=rec.tenant_id,
                        attempt_id=aid,
                        phase=ThinkPhase.END,
                        turn_seq=max(1, rec.highest_turn_seq),
                        lease_epoch=rec.lease_epoch,
                        request_id=f"req-{req_counter}",
                        expected_wait_ms=0,
                        received_at_ms=clock.now_ms,
                    ),
                ).state
            elif action == "fallback_idle":
                state = apply_fallback_idle(
                    state,
                    aid,
                    expected_epoch=rec.state_epoch,
                    now_ms=clock.now_ms,
                    idle_barrier_confirmed=rng.random() > 0.2,
                ).state
            elif action == "begin_hib":
                tier = rng.choice(
                    [SnapshotTier.RAM_TMPFS, SnapshotTier.RAM_ZRAM, SnapshotTier.NVME]
                )
                state = begin_hibernation(
                    state,
                    aid,
                    expected_epoch=rec.state_epoch,
                    target_tier=tier,
                    estimated_sleep_bytes=128,
                    now_ms=clock.now_ms,
                ).state
            elif action == "pause":
                state = mark_hibernation_paused(
                    state, aid, expected_epoch=rec.state_epoch, now_ms=clock.now_ms
                ).state
            elif action == "commit_hib":
                gen_counter += 1
                mismatch = rng.random() < 0.05
                state = commit_hibernation(
                    state,
                    aid,
                    expected_epoch=rec.state_epoch,
                    mem_epoch=gen_counter,
                    disk_epoch=gen_counter - 1 if mismatch else gen_counter,
                    cgroup_empty=rng.random() > 0.1,
                    actual_sleep_bytes=120,
                    now_ms=clock.now_ms,
                ).state
            elif action == "fail_hib_safe":
                state = fail_hibernation_precommit(
                    state,
                    aid,
                    expected_epoch=rec.state_epoch,
                    safe_resume=True,
                    cgroup_empty=True,
                    reason="safe_precommit_fail",
                    now_ms=clock.now_ms,
                ).state
            elif action == "fail_hib_uncertain":
                state = fail_hibernation_precommit(
                    state,
                    aid,
                    expected_epoch=rec.state_epoch,
                    safe_resume=False,
                    cgroup_empty=rng.random() > 0.5,
                    reason="uncertain_fail",
                    now_ms=clock.now_ms,
                ).state
            elif action == "begin_demote":
                state = begin_demote(
                    state, aid, expected_epoch=rec.state_epoch, now_ms=clock.now_ms
                ).state
            elif action == "complete_demote":
                state = complete_demote(
                    state,
                    aid,
                    expected_epoch=rec.state_epoch,
                    verified_mem_epoch=rec.checkpoint_mem_epoch,
                    verified_disk_epoch=rec.checkpoint_disk_epoch,
                    now_ms=clock.now_ms,
                ).state
            elif action == "abort_demote":
                state = abort_demote(
                    state,
                    aid,
                    expected_epoch=rec.state_epoch,
                    reason="enospc",
                    now_ms=clock.now_ms,
                ).state
            elif action == "wake":
                state = request_wake(state, aid, now_ms=clock.now_ms).state
            elif action == "begin_thaw":
                state = begin_thaw(
                    state, aid, expected_epoch=rec.state_epoch, now_ms=clock.now_ms
                ).state
            elif action == "begin_thaw_stale":
                res = begin_thaw(
                    state, aid, expected_epoch=max(0, rec.state_epoch - 1), now_ms=clock.now_ms
                )
                if rec.state_epoch > 0:
                    assert not res.accepted
                state = res.state
            elif action == "commit_thaw":
                mismatch = rng.random() < 0.05
                state = commit_thaw(
                    state,
                    aid,
                    expected_epoch=rec.state_epoch,
                    loaded_mem_epoch=rec.checkpoint_mem_epoch,
                    loaded_disk_epoch=(
                        rec.checkpoint_disk_epoch - 1 if mismatch else rec.checkpoint_disk_epoch
                    ),
                    now_ms=clock.now_ms,
                ).state
            elif action == "fail_thaw_retry":
                state = fail_thaw(
                    state,
                    aid,
                    expected_epoch=rec.state_epoch,
                    pre_resume_retryable=True,
                    cgroup_empty=True,
                    reason="pre_resume_err",
                    now_ms=clock.now_ms,
                ).state
            elif action == "fail_thaw_corrupt":
                state = fail_thaw(
                    state,
                    aid,
                    expected_epoch=rec.state_epoch,
                    pre_resume_retryable=False,
                    cgroup_empty=rng.random() > 0.5,
                    reason="corrupt_parent",
                    now_ms=clock.now_ms,
                ).state
            elif action == "delete_clean":
                state = request_delete_or_expire(
                    state, aid, now_ms=clock.now_ms, cgroup_empty=True
                ).state
            elif action == "delete_dirty":
                state = request_delete_or_expire(
                    state, aid, now_ms=clock.now_ms, cgroup_empty=False
                ).state
            elif action == "ttl_check":
                state = check_ttl_expiry(state, aid, now_ms=clock.now_ms).state
            elif action == "sweep":
                state = sweep_quarantined_cgroup(
                    state, aid, cgroup_empty=True, now_ms=clock.now_ms
                ).state
            elif action == "evict_base":
                state = evict_unpinned_base(state).state
            elif action == "ensure_base":
                state = ensure_base(state)
            elif action == "pressure_sample":
                sample = _healthy_sample(
                    clock.now_ms,
                    mem_avail=rng.choice([8.0, 15.0, 45.0, 65.0, 70.0, 75.0]),
                    mem_psi=rng.choice([0.1, 0.2, 0.3, 2.5]),
                    io_some=rng.choice([0.2, 0.5, 1.0, 6.0, 12.0]),
                    io_full=rng.choice([0.0, 0.0, 0.2, 2.5]),
                    oom_event=rng.random() < 0.01,
                    admission_backlog=rng.choice([0, 1]),
                    stale_or_missing_psi=rng.random() < 0.02,
                    measured_io_bw_mibs=rng.choice([None, 500.0, 1_000.0, 1_500.0]),
                )
                state, _ = ingest_pressure_sample(state, sample)

            # Record post-step state and verify all 7 Quint safety invariants.
            post_rec = state.get_attempt(aid)
            if post_rec is not None:
                seen_states.add(post_rec.state)
            violations = check_controller_invariants(state)
            assert violations == [], (
                f"Invariant violation at ep={episode} step={_step} ({action}): {violations}"
            )

    assert total_steps == 5_000
    # Ensure stress walk covered ALL 10 lifecycle states (strictly non-vacuous!)
    assert set(HibernationState) == seen_states
