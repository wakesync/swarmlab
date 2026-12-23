"""Comprehensive unit, race, policy, pressure, and randomized stress tests for S5-B."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field, replace
from typing import Any, cast

import pytest

from swarmlab.core.hibernation import (
    EVENT_SCHEMA_VERSION,
    MAX_ENDED_TURNS_WINDOW,
    AttemptRecord,
    ControllerState,
    DwellPolicyConfig,
    EligibilityDenial,
    EventDispatchError,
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
    begin_op,
    begin_thaw,
    check_controller_invariants,
    check_hibernation_eligibility,
    check_ttl_expiry,
    commit_hibernation,
    commit_thaw,
    complete_demote,
    debit_capture_chunk,
    debit_demote_chunk,
    debit_disk_writer_chunk,
    dispatch_events,
    end_op,
    ensure_base,
    evaluate_hibernation_policy,
    evict_unpinned_base,
    extend_capture_budget,
    fail_hibernation_precommit,
    fail_thaw,
    ingest_pressure_sample,
    make_controller,
    mark_hibernation_paused,
    pressure_decision,
    prune_terminal_attempts,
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
    handle: str


def _empty_checkpoints() -> dict[str, FakeEngineCheckpoint]:
    return {}


@dataclass
class FakeCheckpointEngine:
    """In-memory fake CheckpointEngine paired with FakeClock for S5-B control tests."""

    checkpoints: dict[str, FakeEngineCheckpoint] = field(default_factory=_empty_checkpoints)
    fail_enospc: bool = False
    surviving_cgroup: bool = False

    def capture(
        self, attempt_id: str, generation: int, tier: SnapshotTier, size_bytes: int
    ) -> tuple[int, int, str, bool]:
        handle = f"gen-{attempt_id}-{generation}:manifest"
        self.checkpoints[attempt_id] = FakeEngineCheckpoint(
            mem_epoch=generation,
            disk_epoch=generation,
            tier=tier,
            size_bytes=size_bytes,
            handle=handle,
        )
        return generation, generation, handle, not self.surviving_cgroup

    def demote(self, attempt_id: str) -> tuple[bool, int, int, str]:
        if self.fail_enospc:
            return False, 0, 0, ""
        cp = self.checkpoints[attempt_id]
        self.checkpoints[attempt_id] = FakeEngineCheckpoint(
            mem_epoch=cp.mem_epoch,
            disk_epoch=cp.disk_epoch,
            tier=SnapshotTier.NVME,
            size_bytes=cp.size_bytes,
            handle=cp.handle,
        )
        return True, cp.mem_epoch, cp.disk_epoch, cp.handle

    def restore(self, attempt_id: str) -> tuple[int, int, str]:
        cp = self.checkpoints[attempt_id]
        return cp.mem_epoch, cp.disk_epoch, cp.handle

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


def _feed_continuous_healthy(
    ps: PressureControllerState,
    cfg: PressurePolicyConfig,
    *,
    start_ms: int,
    duration_ms: int,
    step_ms: int = 5_000,
    mem_avail: float = 50.0,
    mem_psi: float = 0.5,
    io_some: float = 0.5,
    io_full: float = 0.1,
    measured_io_bw_mibs: float | None = 1_000.0,
) -> tuple[PressureControllerState, int]:
    """Feed strictly monotonic periodic healthy samples across ``duration_ms``."""
    t = start_ms
    end_ms = start_ms + duration_ms
    while True:
        ps, _ = update_pressure(
            ps,
            _healthy_sample(
                t,
                mem_avail=mem_avail,
                mem_psi=mem_psi,
                io_some=io_some,
                io_full=io_full,
                measured_io_bw_mibs=measured_io_bw_mibs,
            ),
            cfg,
        )
        if t >= end_ms:
            break
        t = min(end_ms, t + step_ms)
    return ps, t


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
    if state.pressure.last_sample_ms is None and not effective_caps.is_witness:
        state, _ = ingest_pressure_sample(state, _healthy_sample(clock.now_ms))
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


def _hibernate_to_ram(
    state: ControllerState,
    clock: FakeClock,
    attempt_id: str = "a1",
    *,
    turn_seq: int = 1,
    req_id: str = "r1",
    sleep_bytes: int = 128,
    capture_generation: int | None = None,
    generation_handle: str | None = None,
) -> ControllerState:
    rec = state.get_attempt(attempt_id)
    assert rec is not None
    if rec.state == HibernationState.ACTIVE_EXEC:
        res = apply_think_hint(
            state,
            ThinkHint(
                rec.tenant_id,
                attempt_id,
                ThinkPhase.START,
                turn_seq,
                rec.lease_epoch,
                req_id,
                20_000,
                clock.now_ms,
            ),
        )
        assert res.accepted, res.reason
        state = res.state
    rec = state.get_attempt(attempt_id)
    assert rec is not None
    res = begin_hibernation(
        state,
        attempt_id,
        expected_epoch=rec.state_epoch,
        target_tier=SnapshotTier.RAM_TMPFS,
        estimated_sleep_bytes=sleep_bytes,
        now_ms=clock.now_ms,
        capture_generation=capture_generation,
    )
    assert res.accepted, res.reason
    state = res.state
    rec = state.get_attempt(attempt_id)
    assert rec is not None
    res = mark_hibernation_paused(
        state, attempt_id, expected_epoch=rec.state_epoch, now_ms=clock.now_ms
    )
    assert res.accepted, res.reason
    state = res.state
    rec = state.get_attempt(attempt_id)
    assert rec is not None
    gen = rec.pending_capture_generation
    res = commit_hibernation(
        state,
        attempt_id,
        expected_epoch=rec.state_epoch,
        mem_epoch=gen,
        disk_epoch=gen,
        cgroup_empty=True,
        actual_sleep_bytes=sleep_bytes,
        now_ms=clock.now_ms,
        generation_handle=generation_handle,
    )
    assert res.accepted, res.reason
    assert check_controller_invariants(res.state) == []
    return res.state


# ---------------------------------------------------------------------------
# 1. Happy path + versioned transition event records + delta balance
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
    assert res.accepted and res.events_dispatched and res.sink_error is None
    returned_events.extend(res.events)
    state = res.state

    rec = state.get_attempt("att-1")
    assert rec is not None
    res = stage_warm_ready(
        state,
        "att-1",
        expected_epoch=rec.state_epoch,
        now_ms=clock.now_ms,
        sink=sink_events.append,
    )
    assert res.accepted
    returned_events.extend(res.events)
    state = res.state
    assert state.base_pinned_refs == 1  # Base pinned from WARM_READY onward

    rec = state.get_attempt("att-1")
    assert rec is not None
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

    rec = state.get_attempt("att-1")
    assert rec is not None
    mem_ep, disk_ep, handle, cgroup_empty = engine.capture(
        "att-1", rec.pending_capture_generation, SnapshotTier.RAM_TMPFS, 240
    )
    res = commit_hibernation(
        state,
        "att-1",
        expected_epoch=rec.state_epoch,
        mem_epoch=mem_ep,
        disk_epoch=disk_ep,
        cgroup_empty=cgroup_empty,
        actual_sleep_bytes=240,
        now_ms=clock.now_ms,
        generation_handle=handle,
        sink=sink_events.append,
    )
    assert res.accepted
    returned_events.extend(res.events)
    state = res.state
    assert state.active_tokens_free == 1
    assert state.sleep_tokens_free == 1
    assert state.base_pinned_refs == 1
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
    assert state.pressure.active_writers == 1

    ok, v_mem, v_disk, v_handle = engine.demote("att-1")
    assert ok
    rec = state.get_attempt("att-1")
    assert rec is not None
    res = complete_demote(
        state,
        "att-1",
        expected_epoch=rec.state_epoch,
        verified_mem_epoch=v_mem,
        verified_disk_epoch=v_disk,
        verified_generation_handle=v_handle,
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
    assert state.pressure.active_writers == 0

    # Thaw HIBERNATED_NVME -> THAWING -> ACTIVE_EXEC
    clock.advance(5_000)
    res = begin_thaw(
        state,
        "att-1",
        expected_epoch=rec.state_epoch,
        expected_generation=rec.latest_generation,
        expected_generation_handle=v_handle,
        now_ms=clock.now_ms,
        sink=sink_events.append,
    )
    assert res.accepted
    returned_events.extend(res.events)
    state = res.state
    assert state.active_tokens_free == 0
    assert state.sleep_tokens_free == 1  # sleep pin retained until ready

    l_mem, l_disk, l_handle = engine.restore("att-1")
    rec = state.get_attempt("att-1")
    assert rec is not None
    res = commit_thaw(
        state,
        "att-1",
        expected_epoch=rec.state_epoch,
        loaded_mem_epoch=l_mem,
        loaded_disk_epoch=l_disk,
        loaded_generation_handle=l_handle,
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
    assert state.base_pinned_refs == 1  # Thawed active VM still maps shared base!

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
    assert state.base_pinned_refs == 0
    assert check_controller_invariants(state) == []

    # Verify versioned DVR transition events and exact 0-sum resource conservation
    assert sink_events == returned_events
    assert [ev.seq for ev in sink_events] == list(range(1, len(sink_events) + 1))
    assert all(ev.schema_version == EVENT_SCHEMA_VERSION for ev in sink_events)
    serialized = [json.dumps(ev.to_dict()) for ev in sink_events]
    assert all("att-1" not in s for s in serialized)  # pseudonymous only
    assert sum(ev.resource_delta.active_tokens_delta for ev in sink_events) == 0
    assert sum(ev.resource_delta.sleep_tokens_delta for ev in sink_events) == 0
    assert sum(ev.resource_delta.unsafe_debt_delta for ev in sink_events) == 0
    assert sum(ev.resource_delta.resident_bytes_delta for ev in sink_events) == 0
    assert sum(ev.resource_delta.sleep_bytes_delta for ev in sink_events) == 0
    assert sum(ev.resource_delta.base_pins_delta for ev in sink_events) == 0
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
    res = begin_op(state, "a1", expected_epoch=rec.state_epoch, now_ms=clock.now_ms)
    assert res.accepted, res.reason
    state = res.state
    rec = state.get_attempt("a1")
    assert rec is not None
    res = record_completed_op(
        state, "a1", expected_epoch=rec.state_epoch, now_ms=clock.now_ms, remaining_in_flight_ops=0
    )
    assert res.accepted, res.reason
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
    res = check_ttl_expiry(state, "a1", now_ms=original_expiry - 1, cgroup_empty=True)
    assert not res.accepted and res.reason == "not_expired"
    res = check_ttl_expiry(state, "a1", now_ms=original_expiry, cgroup_empty=True)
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
    busy = begin_op(state, "a1", expected_epoch=rec.state_epoch, now_ms=1_000).state
    busy_rec = busy.get_attempt("a1")
    assert busy_rec is not None
    res = apply_fallback_idle(
        busy,
        "a1",
        expected_epoch=busy_rec.state_epoch,
        now_ms=clock.now_ms,
        idle_barrier_confirmed=True,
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
# 3. Adaptive dwell, grace doubling, capacity plentiful vs backlog, wake storms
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
    state, _ = ingest_pressure_sample(state, _healthy_sample(clock.now_ms, admission_backlog=2))
    dec = evaluate_hibernation_policy(state, "a1", now_ms=clock.now_ms)
    assert not dec.should_hibernate and dec.reason == "wait_below_3x_p99_rtt"

    # Early wake during pre-pause capture doubles grace: 1s -> 2s -> 4s -> 8s -> 16s -> 30s cap
    expected_graces = [2_000, 4_000, 8_000, 16_000, 30_000, 30_000]
    for idx, expected_grace in enumerate(expected_graces, start=2):
        clock.advance(10)
        rec = state.get_attempt("a1")
        assert rec is not None
        if rec.state == HibernationState.THINK_IDLE:
            state = activate_exec(
                state, "a1", expected_epoch=rec.state_epoch, now_ms=clock.now_ms, in_flight_ops=0
            ).state
        res = apply_think_hint(
            state,
            ThinkHint("t1", "a1", ThinkPhase.START, idx, 1, f"r-g-{idx}", 60_000, clock.now_ms),
        )
        assert res.accepted, res.reason
        state = res.state
        rec = state.get_attempt("a1")
        assert rec is not None
        res = begin_hibernation(
            state,
            "a1",
            expected_epoch=rec.state_epoch,
            target_tier=SnapshotTier.RAM_TMPFS,
            estimated_sleep_bytes=128,
            now_ms=clock.now_ms,
        )
        assert res.accepted, res.reason
        state = res.state
        # Wake arrives pre-pause -> cancels immediately & doubles grace!
        res = request_wake(state, "a1", now_ms=clock.now_ms)
        assert res.accepted and res.reason == "wake_cancelled_pre_pause"
        state = res.state
        rec = state.get_attempt("a1")
        assert rec is not None
        assert rec.state == HibernationState.ACTIVE_EXEC
        assert rec.current_grace_ms == expected_grace
        assert state.sleep_tokens_free == 2
        assert state.base_pinned_refs == 1  # Live VM retains shared base pin!


def test_min_active_dwell_and_max_one_capture_per_turn() -> None:
    clock = FakeClock(1_000)
    state = make_controller(active_capacity=1, sleep_capacity=2)
    state, _ = ingest_pressure_sample(state, _healthy_sample(clock.now_ms, admission_backlog=1))
    state = _boot_active(state, clock)

    # Hibernate & thaw turn 1
    state = _hibernate_to_ram(state, clock, "a1", turn_seq=1, req_id="r1", sleep_bytes=100)
    clock.advance(5_000)  # productive sleep (not early wake)
    state, _ = ingest_pressure_sample(state, _healthy_sample(clock.now_ms, admission_backlog=1))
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

    # Same turn (turn_seq=1) cannot capture a second time even after dwell + grace!
    clock.advance(2_000)
    state, _ = ingest_pressure_sample(state, _healthy_sample(clock.now_ms, admission_backlog=1))
    res = apply_think_hint(
        state, ThinkHint("t1", "a1", ThinkPhase.START, 1, 2, "r1-second", 20_000, clock.now_ms)
    )
    assert res.accepted, res.reason
    state = res.state
    clock.advance(1_100)
    dec = evaluate_hibernation_policy(state, "a1", now_ms=clock.now_ms)
    assert not dec.should_hibernate and dec.reason == "max_captures_per_turn_reached"
    rec = state.get_attempt("a1")
    assert rec is not None
    assert (
        begin_hibernation(
            state,
            "a1",
            expected_epoch=rec.state_epoch,
            target_tier=SnapshotTier.RAM_TMPFS,
            estimated_sleep_bytes=100,
            now_ms=clock.now_ms,
        ).reason
        == "max_captures_per_turn_reached"
    )

    # Wake out of turn 1 -> seals turn 1; trying START(turn=1) again is rejected!
    state = request_wake(state, "a1", now_ms=clock.now_ms).state
    clock.advance(10)
    assert (
        apply_think_hint(
            state, ThinkHint("t1", "a1", ThinkPhase.START, 1, 2, "r1-third", 20_000, clock.now_ms)
        ).reason
        == "delayed_start_after_end"
    )

    # Turns 2..6 all succeed (first checking min_active_dwell immediately after a thaw)!
    for turn in range(2, 7):
        clock.advance(10)
        state, _ = ingest_pressure_sample(state, _healthy_sample(clock.now_ms, admission_backlog=1))
        rec = state.get_attempt("a1")
        assert rec is not None
        res = apply_think_hint(
            state,
            ThinkHint(
                "t1",
                "a1",
                ThinkPhase.START,
                turn,
                rec.lease_epoch,
                f"r-{turn}",
                20_000,
                clock.now_ms,
            ),
        )
        assert res.accepted, res.reason
        state = res.state
        if turn == 3:
            # Immediately after turn 2's thaw (10ms < 1000ms), min_active_dwell blocks first!
            dec = evaluate_hibernation_policy(state, "a1", now_ms=clock.now_ms)
            assert not dec.should_hibernate and dec.reason == "min_active_dwell_not_met"
        clock.advance(1_100)
        state, _ = ingest_pressure_sample(state, _healthy_sample(clock.now_ms, admission_backlog=1))
        dec = evaluate_hibernation_policy(state, "a1", now_ms=clock.now_ms)
        assert dec.should_hibernate, (turn, dec)
        state = _hibernate_to_ram(state, clock, "a1", turn_seq=turn, req_id=f"rh-{turn}")
        clock.advance(5_000)
        state, _ = ingest_pressure_sample(state, _healthy_sample(clock.now_ms, admission_backlog=1))
        rec = state.get_attempt("a1")
        assert rec is not None
        gen = rec.latest_generation
        state = begin_thaw(state, "a1", expected_epoch=rec.state_epoch, now_ms=clock.now_ms).state
        rec = state.get_attempt("a1")
        assert rec is not None
        state = commit_thaw(
            state,
            "a1",
            expected_epoch=rec.state_epoch,
            loaded_mem_epoch=gen,
            loaded_disk_epoch=gen,
            now_ms=clock.now_ms,
        ).state
    assert check_controller_invariants(state) == []


def test_wake_storm_coalescing_no_grace_compounding_and_precommit_failures() -> None:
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

    # Multiple concurrent wakes during post-pause capture coalesce & double grace ONCE (1s -> 2s)!
    for _ in range(4):
        res = request_wake(state, "a1", now_ms=clock.now_ms)
        assert res.accepted and res.reason == "wake_coalesced_post_pause"
        state = res.state
    rec = state.get_attempt("a1")
    assert rec is not None and rec.wake_pending
    assert rec.current_grace_ms == 2_000  # NOT 16_000!

    # Commit + immediate early thaw MUST NOT charge early-wake grace a second time!
    state = commit_hibernation(
        state,
        "a1",
        expected_epoch=rec.state_epoch,
        mem_epoch=1,
        disk_epoch=1,
        cgroup_empty=True,
        actual_sleep_bytes=128,
        now_ms=clock.now_ms,
    ).state
    clock.advance(50)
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
    rec = state.get_attempt("a1")
    assert rec is not None
    assert rec.current_grace_ms == 2_000  # Charged ONCE across wake storm + early thaw!

    # Safe pre-commit failure: contradictory (safe_resume=True, cgroup_empty=True) rejected!
    clock.advance(10)
    state = apply_think_hint(
        state,
        ThinkHint("t1", "a1", ThinkPhase.START, 2, rec.lease_epoch, "r2", 20_000, clock.now_ms),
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
    bad_res = fail_hibernation_precommit(
        state,
        "a1",
        expected_epoch=rec.state_epoch,
        safe_resume=True,
        cgroup_empty=True,
        reason="contradictory",
        now_ms=clock.now_ms,
    )
    assert not bad_res.accepted and bad_res.reason == "contradictory_safe_resume_empty_cgroup"

    # Valid safe pre-commit failure (cgroup_empty=False) resumes VM and invalidates dirty baseline
    res = fail_hibernation_precommit(
        state,
        "a1",
        expected_epoch=rec.state_epoch,
        safe_resume=True,
        cgroup_empty=False,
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
    assert state.base_pinned_refs == 1
    assert check_controller_invariants(state) == []

    # Uncertain post-pause failure with surviving cgroup -> QUARANTINED with unsafe debt
    clock.advance(10)
    state = apply_think_hint(
        state,
        ThinkHint("t1", "a1", ThinkPhase.START, 3, rec.lease_epoch, "r3", 20_000, clock.now_ms),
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
    assert state.sleep_tokens_free == 1  # retained until cgroup sweep!
    assert state.base_pinned_refs == 1  # retained until cgroup sweep!
    assert check_controller_invariants(state) == []

    # Sweeping non-empty cgroup fails; sweeping empty cgroup releases active, sleep, and pin together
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
    assert state.sleep_tokens_free == 2
    assert state.base_pinned_refs == 0
    assert check_controller_invariants(state) == []


# ---------------------------------------------------------------------------
# 4. Delete/expiry races during HIBERNATING & THAWING, zero double-release
# ---------------------------------------------------------------------------


def test_delete_races_during_hibernating_and_thawing_zero_double_release() -> None:
    clock = FakeClock(1_000)

    # Race A: DELETE during post-pause HIBERNATING -> deferred -> commit reaps directly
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

    # Capture commits -> settles straight to REAPED, releasing every resource ONCE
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
    rec = state.get_attempt("a1")
    assert rec is not None
    assert rec.state == HibernationState.REAPED and not rec.delete_pending
    assert state.active_tokens_free == 1
    assert state.sleep_tokens_free == 2
    assert state.base_pinned_refs == 0
    assert not begin_thaw(state, "a1", expected_epoch=rec.state_epoch, now_ms=clock.now_ms).accepted
    # Second delete is idempotent no-op
    state = request_delete_or_expire(state, "a1", now_ms=clock.now_ms).state
    assert state.active_tokens_free == 1
    assert state.sleep_tokens_free == 2
    assert check_controller_invariants(state) == []

    # Race B: DELETE during THAWING -> deferred -> pre-resume fail reaps directly
    state2 = _boot_active(make_controller(active_capacity=1, sleep_capacity=2), clock)
    state2 = _hibernate_to_ram(state2, clock, "a1", turn_seq=1, req_id="r1", sleep_bytes=100)
    rec2 = state2.get_attempt("a1")
    assert rec2 is not None

    # Stale-epoch thaw rejected; base eviction rejected while pinned
    assert not begin_thaw(
        state2, "a1", expected_epoch=rec2.state_epoch - 1, now_ms=clock.now_ms
    ).accepted
    assert not evict_unpinned_base(state2).accepted

    state2 = begin_thaw(state2, "a1", expected_epoch=rec2.state_epoch, now_ms=clock.now_ms).state
    assert state2.active_tokens_free == 0
    assert state2.sleep_tokens_free == 1

    # DELETE arrives during THAWING -> deferred
    res = request_delete_or_expire(state2, "a1", now_ms=clock.now_ms)
    assert res.accepted and res.reason == "delete_deferred_to_tx_owner"
    state2 = res.state

    # Thaw aborts cleanly pre-resume -> settles straight to REAPED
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
    rec2 = state2.get_attempt("a1")
    assert rec2 is not None and rec2.state == HibernationState.REAPED
    # A later delete is an idempotent no-op; sleep token & base pin released once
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
    state = _hibernate_to_ram(state, clock, "interactive", turn_seq=1, req_id="r1", sleep_bytes=128)
    assert state.active_tokens_free == 1

    # Witness acquires the active physical token even under HARD_FREEZE!
    clock.advance(100)
    state, _ = ingest_pressure_sample(
        state, _healthy_sample(clock.now_ms, stale_or_missing_psi=True)
    )
    assert pressure_decision(state.pressure, now_ms=clock.now_ms).mode == PressureMode.HARD_FREEZE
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

    # Interactive wake blocked while witness holds active token; succeeds after witness reaps cleanly
    i_rec = state.get_attempt("interactive")
    assert i_rec is not None
    assert not begin_thaw(
        state, "interactive", expected_epoch=i_rec.state_epoch, now_ms=clock.now_ms
    ).accepted
    state = request_delete_or_expire(
        state, "witness-1", now_ms=clock.now_ms, cgroup_empty=True
    ).state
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

    # Continuous healthy for 29s -> still active
    ps, t = _feed_continuous_healthy(
        ps, cfg, start_ms=t + 1_000, duration_ms=29_000, step_ms=5_000, mem_avail=35.0, mem_psi=0.5
    )
    assert ps.mem_pressure_active

    # Dip to 28% (<= 30% recovery threshold) resets recovery clock
    t += 500
    ps, _ = update_pressure(ps, _healthy_sample(t, mem_avail=28.0, mem_psi=0.5), cfg)
    assert ps.mem_pressure_active and ps.mem_recover_since_ms is None

    # Continuous healthy for full 30s with bounded sample cadence -> recovers to NORMAL
    ps, t = _feed_continuous_healthy(
        ps, cfg, start_ms=t + 1_000, duration_ms=30_000, step_ms=5_000, mem_avail=31.0, mem_psi=0.9
    )
    assert not ps.mem_pressure_active
    assert pressure_decision(ps, now_ms=t, config=cfg).mode == PressureMode.NORMAL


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

    plan = select_reclaim_plan(state, now_ms=clock.now_ms)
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
    lease = acquire_disk_writer(ps, 10.0, cfg, now_ms=0)
    assert not lease.acquired and lease.reason == "unknown_io_bw"

    # Known bandwidth 2000 MiB/s -> capped at min(256, 20% * 2000) = 256 MiB/s, 1s burst = 256 MiB
    ps, dec = update_pressure(ps, _healthy_sample(1_000, measured_io_bw_mibs=2_000.0), cfg)
    assert dec.allow_disk_capture
    assert dec.effective_write_rate_mibs == 256.0
    assert math.isclose(ps.write_bucket_capacity_mib, 256.0)

    # Single writer/host enforced with fenced lease token + token bucket consumption
    lease1 = acquire_disk_writer(ps, 200.0, cfg, now_ms=1_000)
    assert lease1.acquired and lease1.reason == "acquired" and lease1.lease_token is not None
    ps = lease1.state
    lease2 = acquire_disk_writer(ps, 10.0, cfg, now_ms=1_000)
    assert not lease2.acquired and lease2.reason == "writer_busy"
    ps, released, rel_reason = release_disk_writer(ps, lease1.lease_token)
    assert released and rel_reason == "released"
    lease3 = acquire_disk_writer(ps, 100.0, cfg, now_ms=1_000)
    assert not lease3.acquired and lease3.reason == "write_rate_limited"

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

    # Recovery requires continuous valid healthy samples (<3% some AND <1% full) across full 30s
    ps, t = _feed_continuous_healthy(
        ps,
        cfg,
        start_ms=4_000,
        duration_ms=29_999,
        step_ms=5_000,
        io_some=2.9,
        io_full=0.9,
        measured_io_bw_mibs=1_000.0,
    )
    assert ps.io_freeze_active
    ps, dec = update_pressure(
        ps, _healthy_sample(t + 1, io_some=2.9, io_full=0.9, measured_io_bw_mibs=1_000.0), cfg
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

    # OOM event latches hard freeze across recovery until 30s of continuous healthy mem
    ps3, dec3 = update_pressure(
        PressureControllerState(), _healthy_sample(1_000, oom_event=True), cfg
    )
    assert dec3.mode == PressureMode.HARD_FREEZE and ps3.oom_latched
    ps3, t = _feed_continuous_healthy(
        ps3, cfg, start_ms=2_000, duration_ms=25_000, step_ms=5_000, mem_avail=50.0, mem_psi=0.1
    )
    assert pressure_decision(ps3, now_ms=t, config=cfg).mode == PressureMode.HARD_FREEZE
    ps3, dec3 = update_pressure(
        ps3, _healthy_sample(t + 5_000, mem_avail=50.0, mem_psi=0.1, oom_event=False), cfg
    )
    assert dec3.mode == PressureMode.NORMAL and not ps3.oom_latched

    # Non-finite NaN sample fails closed to hard freeze
    _ps4, dec4 = update_pressure(
        PressureControllerState(), _healthy_sample(1_000, mem_avail=float("nan")), cfg
    )
    assert dec4.mode == PressureMode.HARD_FREEZE


# ---------------------------------------------------------------------------
# 7. Dedicated R2 Regression Tests for ALL P1 (1..7) and P2 (1..6) Findings
# ---------------------------------------------------------------------------


def test_p1_1_delete_and_ttl_expiry_fenced_at_thaw_commit_and_all_guards() -> None:
    clock = FakeClock(1_000)

    # Case A: Late DELETE during THAWING -> commit_thaw(cgroup_empty=False) -> QUARANTINED (never ACTIVE_EXEC)
    state = _boot_active(make_controller(active_capacity=1, sleep_capacity=2), clock, ttl_ms=50_000)
    state = _hibernate_to_ram(state, clock, "a1")
    rec = state.get_attempt("a1")
    assert rec is not None
    state = begin_thaw(state, "a1", expected_epoch=rec.state_epoch, now_ms=clock.now_ms).state
    res = request_delete_or_expire(state, "a1", now_ms=clock.now_ms)
    assert res.accepted and res.reason == "delete_deferred_to_tx_owner"
    state = res.state
    rec = state.get_attempt("a1")
    assert rec is not None
    fenced = commit_thaw(
        state,
        "a1",
        expected_epoch=rec.state_epoch,
        loaded_mem_epoch=1,
        loaded_disk_epoch=1,
        now_ms=clock.now_ms,
        cgroup_empty=False,
    )
    assert fenced.accepted and fenced.reason == "thaw_fenced_delete_pending"
    rec = fenced.state.get_attempt("a1")
    assert rec is not None
    assert rec.state == HibernationState.QUARANTINED
    assert rec.runnable_vms == 0 and rec.unsafe_debt and rec.pin_base and rec.sleep_tokens_held == 1
    assert check_controller_invariants(fenced.state) == []

    # Case B: Late DELETE during THAWING -> commit_thaw(cgroup_empty=True) -> REAPED (never ACTIVE_EXEC)
    state2 = _boot_active(
        make_controller(active_capacity=1, sleep_capacity=2), clock, ttl_ms=50_000
    )
    state2 = _hibernate_to_ram(state2, clock, "a1")
    rec2 = state2.get_attempt("a1")
    assert rec2 is not None
    state2 = begin_thaw(state2, "a1", expected_epoch=rec2.state_epoch, now_ms=clock.now_ms).state
    state2 = request_delete_or_expire(state2, "a1", now_ms=clock.now_ms).state
    rec2 = state2.get_attempt("a1")
    assert rec2 is not None
    fenced2 = commit_thaw(
        state2,
        "a1",
        expected_epoch=rec2.state_epoch,
        loaded_mem_epoch=1,
        loaded_disk_epoch=1,
        now_ms=clock.now_ms,
        cgroup_empty=True,
    )
    assert fenced2.accepted and fenced2.reason == "thaw_fenced_delete_pending"
    rec2 = fenced2.state.get_attempt("a1")
    assert rec2 is not None and rec2.state == HibernationState.REAPED and rec2.runnable_vms == 0
    assert fenced2.state.active_tokens_free == 1 and fenced2.state.sleep_tokens_free == 2
    assert fenced2.state.base_pinned_refs == 0
    assert check_controller_invariants(fenced2.state) == []

    # Case C: TTL expiry during THAWING -> commit_thaw fences without ever resuming!
    state3 = _boot_active(make_controller(active_capacity=1, sleep_capacity=2), clock, ttl_ms=5_000)
    state3 = _hibernate_to_ram(state3, clock, "a1")
    rec3 = state3.get_attempt("a1")
    assert rec3 is not None
    state3 = begin_thaw(state3, "a1", expected_epoch=rec3.state_epoch, now_ms=clock.now_ms).state
    rec3 = state3.get_attempt("a1")
    assert rec3 is not None
    expired_commit = commit_thaw(
        state3,
        "a1",
        expected_epoch=rec3.state_epoch,
        loaded_mem_epoch=1,
        loaded_disk_epoch=1,
        now_ms=rec3.expires_at_ms,
        cgroup_empty=False,
    )
    assert expired_commit.accepted and expired_commit.reason == "thaw_fenced_ttl_expired"
    rec3_post = expired_commit.state.get_attempt("a1")
    assert rec3_post is not None
    assert rec3_post.state == HibernationState.QUARANTINED
    assert rec3_post.runnable_vms == 0 and rec3_post.unsafe_debt
    assert check_controller_invariants(expired_commit.state) == []

    # Case D: Guard delete_pending on non-teardown transitions (fallback_idle, begin_hibernation, etc.)
    state4 = _boot_active(
        make_controller(active_capacity=1, sleep_capacity=2), clock, ttl_ms=50_000
    )
    rec4 = state4.get_attempt("a1")
    assert rec4 is not None
    # Synthesize delete_pending on ACTIVE_EXEC and THINK_IDLE to verify guard defense-in-depth
    del_active = replace(state4, attempts=(("a1", replace(rec4, delete_pending=True)),))
    assert (
        apply_fallback_idle(
            del_active,
            "a1",
            expected_epoch=rec4.state_epoch,
            now_ms=clock.now_ms + 10_000,
            idle_barrier_confirmed=True,
        ).reason
        == "delete_pending"
    )
    assert (
        begin_op(del_active, "a1", expected_epoch=rec4.state_epoch, now_ms=clock.now_ms).reason
        == "delete_pending"
    )
    del_idle = replace(
        state4,
        attempts=(("a1", replace(rec4, state=HibernationState.THINK_IDLE, delete_pending=True)),),
    )
    assert (
        begin_hibernation(
            del_idle,
            "a1",
            expected_epoch=rec4.state_epoch,
            target_tier=SnapshotTier.RAM_TMPFS,
            estimated_sleep_bytes=64,
            now_ms=clock.now_ms,
        ).reason
        == "delete_pending"
    )

    # Case E: fail_hibernation_precommit(safe_resume=True) with delete_pending fences to QUARANTINED
    state5 = _boot_active(
        make_controller(active_capacity=1, sleep_capacity=2), clock, ttl_ms=50_000
    )
    state5 = apply_think_hint(
        state5, ThinkHint("t1", "a1", ThinkPhase.START, 1, 1, "r1", 20_000, clock.now_ms)
    ).state
    rec5 = state5.get_attempt("a1")
    assert rec5 is not None
    state5 = begin_hibernation(
        state5,
        "a1",
        expected_epoch=rec5.state_epoch,
        target_tier=SnapshotTier.RAM_TMPFS,
        estimated_sleep_bytes=64,
        now_ms=clock.now_ms,
    ).state
    rec5 = state5.get_attempt("a1")
    assert rec5 is not None
    state5 = mark_hibernation_paused(
        state5, "a1", expected_epoch=rec5.state_epoch, now_ms=clock.now_ms
    ).state
    state5 = request_delete_or_expire(state5, "a1", now_ms=clock.now_ms).state
    rec5 = state5.get_attempt("a1")
    assert rec5 is not None
    res5 = fail_hibernation_precommit(
        state5,
        "a1",
        expected_epoch=rec5.state_epoch,
        safe_resume=True,
        cgroup_empty=False,
        reason="precommit_abort",
        now_ms=clock.now_ms,
    )
    assert res5.accepted and res5.reason == "precommit_fenced_delete_pending"
    rec5_post = res5.state.get_attempt("a1")
    assert rec5_post is not None and rec5_post.state == HibernationState.QUARANTINED
    assert check_controller_invariants(res5.state) == []


def test_p1_2_monotonic_generation_freshness_handle_and_non_tautological_invariant() -> None:
    clock = FakeClock(1_000)
    state = _boot_active(make_controller(active_capacity=1, sleep_capacity=2), clock)

    # Capture & restore generation 9 with opaque S5-A GenerationHandle
    state = _hibernate_to_ram(
        state,
        clock,
        "a1",
        turn_seq=1,
        req_id="r1",
        capture_generation=9,
        generation_handle="gen-9:abc",
    )
    rec = state.get_attempt("a1")
    assert rec is not None and rec.latest_generation == 9 and rec.generation_handle == "gen-9:abc"

    # Stale expected_generation or handle rejected on begin_thaw
    assert (
        begin_thaw(
            state, "a1", expected_epoch=rec.state_epoch, expected_generation=1, now_ms=clock.now_ms
        ).reason
        == "stale_generation"
    )
    assert (
        begin_thaw(
            state,
            "a1",
            expected_epoch=rec.state_epoch,
            expected_generation_handle="gen-1:old",
            now_ms=clock.now_ms,
        ).reason
        == "stale_generation_handle"
    )

    state = begin_thaw(
        state,
        "a1",
        expected_epoch=rec.state_epoch,
        expected_generation=9,
        expected_generation_handle="gen-9:abc",
        now_ms=clock.now_ms,
    ).state
    rec = state.get_attempt("a1")
    assert rec is not None
    state = commit_thaw(
        state,
        "a1",
        expected_epoch=rec.state_epoch,
        loaded_mem_epoch=9,
        loaded_disk_epoch=9,
        loaded_generation_handle="gen-9:abc",
        now_ms=clock.now_ms,
    ).state
    assert check_controller_invariants(state) == []

    # Attempting rollback to generation 1 or repeating generation 9 is rejected!
    clock.advance(2_000)
    state, _ = ingest_pressure_sample(state, _healthy_sample(clock.now_ms))
    rec = state.get_attempt("a1")
    assert rec is not None
    state = apply_think_hint(
        state,
        ThinkHint("t1", "a1", ThinkPhase.START, 2, rec.lease_epoch, "r2", 20_000, clock.now_ms),
    ).state
    rec = state.get_attempt("a1")
    assert rec is not None
    assert (
        begin_hibernation(
            state,
            "a1",
            expected_epoch=rec.state_epoch,
            target_tier=SnapshotTier.RAM_TMPFS,
            estimated_sleep_bytes=100,
            capture_generation=1,
            now_ms=clock.now_ms,
        ).reason
        == "stale_capture_generation"
    )
    assert (
        begin_hibernation(
            state,
            "a1",
            expected_epoch=rec.state_epoch,
            target_tier=SnapshotTier.RAM_TMPFS,
            estimated_sleep_bytes=100,
            capture_generation=9,
            now_ms=clock.now_ms,
        ).reason
        == "stale_capture_generation"
    )

    # Default reserves gen 10; committing rollback (1, 1) quarantines fail-closed!
    hib = begin_hibernation(
        state,
        "a1",
        expected_epoch=rec.state_epoch,
        target_tier=SnapshotTier.RAM_TMPFS,
        estimated_sleep_bytes=100,
        now_ms=clock.now_ms,
    ).state
    rec_h = hib.get_attempt("a1")
    assert rec_h is not None and rec_h.pending_capture_generation == 10
    hib = mark_hibernation_paused(
        hib, "a1", expected_epoch=rec_h.state_epoch, now_ms=clock.now_ms
    ).state
    rec_h = hib.get_attempt("a1")
    assert rec_h is not None
    bad_commit = commit_hibernation(
        hib,
        "a1",
        expected_epoch=rec_h.state_epoch,
        mem_epoch=1,
        disk_epoch=1,
        cgroup_empty=True,
        actual_sleep_bytes=100,
        now_ms=clock.now_ms,
    )
    assert bad_commit.accepted and bad_commit.reason == "stale_generation_on_commit"
    rec_q = bad_commit.state.get_attempt("a1")
    assert rec_q is not None and rec_q.state == HibernationState.QUARANTINED

    # Non-tautological inv_no_stale_thaw catches real stale-generation / mismatched-epoch state!
    stale_active = replace(
        state,
        attempts=(
            (
                "a1",
                replace(
                    rec,
                    state=HibernationState.ACTIVE_EXEC,
                    latest_generation=10,
                    restored_mem_epoch=9,
                    restored_disk_epoch=9,
                ),
            ),
        ),
    )
    assert any("inv_no_stale_thaw" in v for v in check_controller_invariants(stale_active))


def test_p1_3_in_flight_ops_in_active_exec_and_fallback_idle_after_wake() -> None:
    clock = FakeClock(1_000)
    state = _boot_active(make_controller(active_capacity=1, sleep_capacity=2), clock)

    # Enter THINK_IDLE via hint, advance 6s, then wake via request_wake
    state = apply_think_hint(
        state, ThinkHint("t1", "a1", ThinkPhase.START, 1, 1, "r1", 20_000, clock.now_ms)
    ).state
    clock.advance(6_000)
    state = request_wake(state, "a1", now_ms=clock.now_ms).state
    rec = state.get_attempt("a1")
    assert rec is not None and rec.state == HibernationState.ACTIVE_EXEC

    # Fallback idle 1ms after wake MUST be rejected (last_completed_op_at_ms refreshed!)
    clock.advance(1)
    assert (
        apply_fallback_idle(
            state,
            "a1",
            expected_epoch=rec.state_epoch,
            now_ms=clock.now_ms,
            idle_barrier_confirmed=True,
        ).reason
        == "fallback_threshold_not_met"
    )

    # CAS-checked begin_op in ACTIVE_EXEC prevents START, fallback_idle, and hibernation mid-exec!
    res = begin_op(state, "a1", expected_epoch=rec.state_epoch, now_ms=clock.now_ms)
    assert res.accepted
    state = res.state
    rec = state.get_attempt("a1")
    assert rec is not None and rec.in_flight_ops == 1

    clock.advance(6_000)
    state, _ = ingest_pressure_sample(state, _healthy_sample(clock.now_ms))
    assert (
        apply_think_hint(
            state, ThinkHint("t1", "a1", ThinkPhase.START, 2, 1, "r2", 20_000, clock.now_ms)
        ).reason
        == "unresolved_guest_requests"
    )
    assert (
        apply_fallback_idle(
            state,
            "a1",
            expected_epoch=rec.state_epoch,
            now_ms=clock.now_ms,
            idle_barrier_confirmed=True,
        ).reason
        == "unresolved_guest_requests"
    )

    # Defense-in-depth: begin_hibernation also rechecks in_flight_ops == 0
    corrupted_idle = replace(
        state, attempts=(("a1", replace(rec, state=HibernationState.THINK_IDLE)),)
    )
    assert (
        begin_hibernation(
            corrupted_idle,
            "a1",
            expected_epoch=rec.state_epoch,
            target_tier=SnapshotTier.RAM_TMPFS,
            estimated_sleep_bytes=64,
            now_ms=clock.now_ms,
        ).reason
        == "unresolved_guest_requests"
    )

    # CAS-checked end_op completes the op -> now START and hibernation are allowed!
    res = end_op(state, "a1", expected_epoch=rec.state_epoch, now_ms=clock.now_ms)
    assert res.accepted
    state = res.state
    rec = state.get_attempt("a1")
    assert rec is not None and rec.in_flight_ops == 0
    # Underflow end_op rejected
    assert (
        end_op(state, "a1", expected_epoch=rec.state_epoch, now_ms=clock.now_ms).reason
        == "no_in_flight_ops"
    )
    assert apply_think_hint(
        state, ThinkHint("t1", "a1", ThinkPhase.START, 2, 1, "r2-ok", 20_000, clock.now_ms)
    ).accepted


def test_p1_4_base_pin_across_active_thawed_and_quarantined_states() -> None:
    clock = FakeClock(1_000)

    # 1. Fresh active VM pins base
    state = _boot_active(make_controller(active_capacity=1, sleep_capacity=2), clock)
    assert state.base_pinned_refs == 1
    assert not evict_unpinned_base(state).accepted
    assert check_controller_invariants(state) == []

    # 2. Thawed runnable VM keeps base pinned
    state = _hibernate_to_ram(state, clock, "a1", turn_seq=1, req_id="r1")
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
    assert state.base_pinned_refs == 1
    assert not evict_unpinned_base(state).accepted
    assert check_controller_invariants(state) == []

    # 3. Quarantined thaw with unsafe_debt=True keeps base pin AND sleep token until sweep!
    clock.advance(2_000)
    state, _ = ingest_pressure_sample(state, _healthy_sample(clock.now_ms))
    state = _hibernate_to_ram(state, clock, "a1", turn_seq=2, req_id="r2")
    rec = state.get_attempt("a1")
    assert rec is not None
    state = begin_thaw(state, "a1", expected_epoch=rec.state_epoch, now_ms=clock.now_ms).state
    rec = state.get_attempt("a1")
    assert rec is not None
    q_res = fail_thaw(
        state,
        "a1",
        expected_epoch=rec.state_epoch,
        pre_resume_retryable=False,
        cgroup_empty=False,
        reason="post_resume_ambiguous",
        now_ms=clock.now_ms,
    )
    assert q_res.accepted
    state = q_res.state
    rec = state.get_attempt("a1")
    assert rec is not None
    assert rec.state == HibernationState.QUARANTINED
    assert rec.unsafe_debt and rec.pin_base and rec.sleep_tokens_held == 1
    assert state.base_pinned_refs == 1
    assert state.sleep_tokens_free == 1  # NOT released early!
    assert not evict_unpinned_base(state).accepted
    assert check_controller_invariants(state) == []

    # Sweep releases debt, sleep token, and base pin together -> now eviction succeeds!
    state = sweep_quarantined_cgroup(state, "a1", cgroup_empty=True, now_ms=clock.now_ms).state
    assert state.unsafe_active_debt == 0
    assert state.active_tokens_free == 1
    assert state.sleep_tokens_free == 2
    assert state.base_pinned_refs == 0
    assert evict_unpinned_base(state).accepted
    assert check_controller_invariants(state) == []


def test_p1_5_delete_and_ttl_expiry_default_fail_closed_cgroup_empty_false() -> None:
    clock = FakeClock(1_000)

    # Default request_delete_or_expire without cgroup_empty fails closed on resident VM
    state = _boot_active(make_controller(active_capacity=1, sleep_capacity=2), clock, ttl_ms=10_000)
    res = request_delete_or_expire(state, "a1", now_ms=clock.now_ms)
    assert res.accepted and res.reason == "delete_surviving_cgroup"
    rec = res.state.get_attempt("a1")
    assert rec is not None and rec.state == HibernationState.QUARANTINED and rec.unsafe_debt
    assert res.state.active_tokens_free == 0
    assert res.state.base_pinned_refs == 1
    assert check_controller_invariants(res.state) == []

    # Default check_ttl_expiry without cgroup_empty also fails closed on resident VM
    state2 = _boot_active(
        make_controller(active_capacity=1, sleep_capacity=2), clock, ttl_ms=10_000
    )
    res2 = check_ttl_expiry(state2, "a1", now_ms=clock.now_ms + 10_000)
    assert res2.accepted and res2.reason == "ttl_expired_surviving_cgroup"
    rec2 = res2.state.get_attempt("a1")
    assert rec2 is not None and rec2.state == HibernationState.QUARANTINED and rec2.unsafe_debt
    assert res2.state.active_tokens_free == 0
    assert res2.state.base_pinned_refs == 1
    assert check_controller_invariants(res2.state) == []


def test_p1_6_pressure_fail_closed_freshness_monotonicity_and_cadence() -> None:
    cfg = PressurePolicyConfig(max_psi_age_ms=10_000, max_recovery_sample_gap_ms=5_000)

    # 1. Fresh controller starts fail-closed (HARD_FREEZE / allow_expansion=False)
    fresh = make_controller(pressure_config=cfg)
    dec0 = pressure_decision(fresh.pressure, now_ms=1_000, config=cfg)
    assert dec0.mode == PressureMode.HARD_FREEZE
    assert (
        not dec0.allow_expansion and not dec0.allow_new_admissions and not dec0.allow_disk_capture
    )
    assert (
        admit_attempt(
            fresh,
            attempt_id="i1",
            attempt_pseudonym="ps1",
            tenant_id="t1",
            capabilities=SessionCapabilities(),
            now_ms=1_000,
            ttl_ms=60_000,
        ).reason
        == "hard_freeze_shed_admission"
    )

    # 2. Stale sample (1 hour old, even with stale_or_missing_psi=False) fails closed!
    clock = FakeClock(1_000)
    state = _boot_active(make_controller(pressure_config=cfg), clock, ttl_ms=10_000_000)
    state = apply_think_hint(
        state, ThinkHint("t1", "a1", ThinkPhase.START, 1, 1, "r1", 20_000, clock.now_ms)
    ).state
    clock.advance(3_600_000)  # 1 hour later without new PSI
    stale_dec = pressure_decision(state.pressure, now_ms=clock.now_ms, config=cfg)
    assert stale_dec.mode == PressureMode.HARD_FREEZE
    assert "stale_psi_telemetry" in stale_dec.reasons
    rec = state.get_attempt("a1")
    assert rec is not None
    assert (
        begin_hibernation(
            state,
            "a1",
            expected_epoch=rec.state_epoch,
            target_tier=SnapshotTier.NVME,
            estimated_sleep_bytes=128,
            now_ms=clock.now_ms,
        ).reason
        == "hard_freeze"
    )

    # 3. Out-of-order timestamps (40_000 IO freeze -> 10_000 healthy -> 40_001 healthy)
    # MUST NOT exit IO_FREEZE in 1ms or rewind last_sample_ms!
    ps = PressureControllerState()
    ps, _dec = update_pressure(
        ps, _healthy_sample(40_000, io_some=12.0, io_full=3.0, measured_io_bw_mibs=1_000.0), cfg
    )
    assert ps.io_freeze_active and ps.last_sample_ms == 40_000
    ps_ooo, dec_ooo = update_pressure(
        ps, _healthy_sample(10_000, io_some=0.1, io_full=0.0, measured_io_bw_mibs=1_000.0), cfg
    )
    assert ps_ooo == ps  # Completely ignored!
    assert dec_ooo.mode == PressureMode.IO_FREEZE
    ps_next, dec_next = update_pressure(
        ps_ooo, _healthy_sample(40_001, io_some=0.1, io_full=0.0, measured_io_bw_mibs=1_000.0), cfg
    )
    assert ps_next.io_freeze_active and dec_next.mode == PressureMode.IO_FREEZE
    assert ps_next.io_recover_since_ms == 40_001

    # 4. Two healthy samples 30s apart with NO intermediate samples DO NOT recover!
    ps_gap, dec_gap = update_pressure(
        ps_next, _healthy_sample(70_001, io_some=0.1, io_full=0.0, measured_io_bw_mibs=1_000.0), cfg
    )
    assert ps_gap.io_freeze_active and dec_gap.mode == PressureMode.IO_FREEZE
    assert ps_gap.io_recover_since_ms == 70_001  # Reset recovery window!

    # Continuous healthy samples every 5s across 30s DO recover!
    ps_ok, end_t = _feed_continuous_healthy(
        ps_gap, cfg, start_ms=75_001, duration_ms=25_000, step_ms=5_000, io_some=0.1, io_full=0.0
    )
    assert not ps_ok.io_freeze_active
    assert pressure_decision(ps_ok, now_ms=end_t, config=cfg).mode == PressureMode.NORMAL


def test_p1_7_turn_cap_stale_end_delayed_start_and_bounded_ended_turns() -> None:
    clock = FakeClock(1_000)
    state = _boot_active(make_controller(active_capacity=1, sleep_capacity=2), clock)

    # 1. Stale END(turn=1) MUST NOT wake START(turn=2) in THINK_IDLE or queue wake in HIBERNATED_RAM
    state = apply_think_hint(
        state, ThinkHint("t1", "a1", ThinkPhase.START, 2, 1, "r-s2", 20_000, clock.now_ms)
    ).state
    stale_end = apply_think_hint(
        state, ThinkHint("t1", "a1", ThinkPhase.END, 1, 1, "r-e1-stale", 0, clock.now_ms + 10)
    )
    assert not stale_end.accepted and stale_end.reason == "stale_turn_end"
    rec = stale_end.state.get_attempt("a1")
    assert rec is not None and rec.state == HibernationState.THINK_IDLE
    state = stale_end.state

    state = _hibernate_to_ram(state, clock, "a1", turn_seq=2, req_id="r-s2-unused")
    stale_end2 = apply_think_hint(
        state, ThinkHint("t1", "a1", ThinkPhase.END, 1, 1, "r-e1-stale2", 0, clock.now_ms + 20)
    )
    assert not stale_end2.accepted and stale_end2.reason == "stale_turn_end"
    rec = stale_end2.state.get_attempt("a1")
    assert rec is not None and not rec.wake_pending

    # 2. Delayed START after request_wake MUST NOT flip back to THINK_IDLE
    state2 = _boot_active(make_controller(active_capacity=1, sleep_capacity=2), clock)
    rec2 = state2.get_attempt("a1")
    assert rec2 is not None
    gen_before_wake = rec2.activity_generation
    state2 = request_wake(state2, "a1", now_ms=clock.now_ms).state
    # Same-timestamp delayed START rejected
    res_same = apply_think_hint(
        state2, ThinkHint("t1", "a1", ThinkPhase.START, 2, 1, "r-del-1", 20_000, clock.now_ms)
    )
    assert not res_same.accepted and res_same.reason == "delayed_start_after_wake"
    # Stale activity_generation rejected even at future timestamp
    res_gen = apply_think_hint(
        state2,
        ThinkHint(
            "t1",
            "a1",
            ThinkPhase.START,
            2,
            1,
            "r-del-2",
            20_000,
            clock.now_ms + 100,
            activity_generation=gen_before_wake,
        ),
    )
    assert not res_gen.accepted and res_gen.reason == "stale_activity_generation"
    rec2 = state2.get_attempt("a1")
    assert rec2 is not None and rec2.state == HibernationState.ACTIVE_EXEC

    # 3. Bounded ended_turns (5,000 sequential AND sparse out-of-order turns stay <= 128)
    state3 = _boot_active(make_controller(), clock, ttl_ms=10_000_000)
    for t in range(1, 5_001):
        res = apply_think_hint(
            state3,
            ThinkHint("t1", "a1", ThinkPhase.END, t * 2, 1, f"r-end-{t}", 0, clock.now_ms + t),
        )
        assert res.accepted
        state3 = res.state
    rec3 = state3.get_attempt("a1")
    assert rec3 is not None
    assert len(rec3.ended_turns) <= MAX_ENDED_TURNS_WINDOW
    assert rec3.ended_turn_watermark > 0
    assert rec3.is_turn_ended(2) and rec3.is_turn_ended(10_000)


def test_p2_2_disk_writer_lease_fencing_enforcement_and_chunked_writes() -> None:
    cfg = PressurePolicyConfig()
    ps = PressureControllerState()
    ps, _ = update_pressure(ps, _healthy_sample(1_000, measured_io_bw_mibs=2_000.0), cfg)

    # 1. Lease fencing: replayed release of lease 1 cannot unlock active lease 2!
    r1 = acquire_disk_writer(ps, 100.0, cfg, now_ms=1_000)
    assert r1.acquired and r1.lease_token is not None
    ps, ok, _ = release_disk_writer(r1.state, r1.lease_token)
    assert ok
    r2 = acquire_disk_writer(ps, 50.0, cfg, now_ms=1_000)
    assert r2.acquired and r2.lease_token is not None and r2.lease_token != r1.lease_token
    ps_after_stale, ok_stale, reason_stale = release_disk_writer(r2.state, r1.lease_token)
    assert not ok_stale and reason_stale == "stale_or_invalid_writer_lease"
    assert ps_after_stale.active_writers == 1 and r2.lease_token in ps_after_stale.writer_leases
    ps, ok2, _ = release_disk_writer(ps_after_stale, r2.lease_token)
    assert ok2 and ps.active_writers == 0

    # 2. Chunked write pacing for capture > 256 MiB 1s burst (e.g. 600 MiB)
    ps, _ = update_pressure(ps, _healthy_sample(2_000, measured_io_bw_mibs=2_000.0), cfg)
    big = acquire_disk_writer(ps, 600.0, cfg, now_ms=2_000, allow_chunked=True)
    assert big.acquired and big.lease_token is not None
    assert math.isclose(big.granted_mib, 256.0)
    assert math.isclose(big.remaining_mib, 344.0)
    ps = big.state
    # Next chunk immediately blocked until bucket refills
    empty_chunk = debit_disk_writer_chunk(ps, big.lease_token, big.remaining_mib, cfg, now_ms=2_000)
    assert not empty_chunk.acquired and empty_chunk.reason == "write_rate_limited"
    # Refill 1s -> debit 256 MiB -> refill 1s -> debit remaining 88 MiB
    ps, _ = update_pressure(ps, _healthy_sample(3_000, measured_io_bw_mibs=2_000.0), cfg)
    c2 = debit_disk_writer_chunk(ps, big.lease_token, big.remaining_mib, cfg, now_ms=3_000)
    assert (
        c2.acquired and math.isclose(c2.granted_mib, 256.0) and math.isclose(c2.remaining_mib, 88.0)
    )
    ps, _ = update_pressure(c2.state, _healthy_sample(4_000, measured_io_bw_mibs=2_000.0), cfg)
    c3 = debit_disk_writer_chunk(ps, big.lease_token, c2.remaining_mib, cfg, now_ms=4_000)
    assert (
        c3.acquired and math.isclose(c3.granted_mib, 88.0) and math.isclose(c3.remaining_mib, 0.0)
    )
    ps, ok_rel, _ = release_disk_writer(c3.state, big.lease_token)
    assert ok_rel and ps.active_writers == 0

    # 3. Enforced (not advisory) writer lease on NVMe capture/demote across two attempts
    clock = FakeClock(10_000)
    state = make_controller(active_capacity=2, sleep_capacity=3)
    state, _ = ingest_pressure_sample(
        state, _healthy_sample(clock.now_ms, measured_io_bw_mibs=2_000.0)
    )
    state = _boot_active(state, clock, attempt_id="a1", tenant_id="t1")
    state = _boot_active(state, clock, attempt_id="a2", tenant_id="t2")
    state = apply_think_hint(
        state, ThinkHint("t1", "a1", ThinkPhase.START, 1, 1, "r1", 20_000, clock.now_ms)
    ).state
    state = apply_think_hint(
        state, ThinkHint("t2", "a2", ThinkPhase.START, 1, 1, "r2", 20_000, clock.now_ms)
    ).state
    r_a1 = state.get_attempt("a1")
    r_a2 = state.get_attempt("a2")
    assert r_a1 is not None and r_a2 is not None
    # a1 starts a 512 MiB (>256 MiB burst!) NVMe capture -> succeeds via chunked lease!
    res1 = begin_hibernation(
        state,
        "a1",
        expected_epoch=r_a1.state_epoch,
        target_tier=SnapshotTier.NVME,
        estimated_sleep_bytes=512 * 1024 * 1024,
        now_ms=clock.now_ms,
    )
    assert res1.accepted
    state = res1.state
    assert state.pressure.active_writers == 1
    # a2 attempting concurrent NVMe capture is automatically rejected writer_busy!
    res2 = begin_hibernation(
        state,
        "a2",
        expected_epoch=r_a2.state_epoch,
        target_tier=SnapshotTier.NVME,
        estimated_sleep_bytes=64 * 1024 * 1024,
        now_ms=clock.now_ms,
    )
    assert not res2.accepted and res2.reason == "writer_busy"
    assert check_controller_invariants(state) == []


def test_p2_3_strict_numeric_boundary_validation() -> None:
    clock = FakeClock(1_000)
    state = _boot_active(make_controller(), clock)
    rec = state.get_attempt("a1")
    assert rec is not None

    nan_val = cast(Any, float("nan"))
    inf_val = cast(Any, float("inf"))
    neg_val = -1
    bool_val = cast(Any, True)

    for bad in (nan_val, inf_val, neg_val, bool_val):
        assert not apply_fallback_idle(
            state, "a1", expected_epoch=rec.state_epoch, now_ms=bad, idle_barrier_confirmed=True
        ).accepted
        assert not admit_attempt(
            state,
            attempt_id="bad",
            attempt_pseudonym="p",
            tenant_id="t1",
            capabilities=SessionCapabilities(),
            now_ms=bad,
            ttl_ms=10_000,
        ).accepted
        assert not admit_attempt(
            state,
            attempt_id="bad2",
            attempt_pseudonym="p",
            tenant_id="t1",
            capabilities=SessionCapabilities(),
            now_ms=1_000,
            ttl_ms=bad,
        ).accepted
        assert not apply_think_hint(
            state, ThinkHint("t1", "a1", ThinkPhase.START, 1, 1, "rb", 10_000, bad)
        ).accepted
        assert not evaluate_hibernation_policy(state, "a1", now_ms=bad).should_hibernate
        assert not acquire_disk_writer(state.pressure, bad, state.pressure_config).acquired
        # record_rtt_sample silently ignores invalid values without crashing math.ceil
        st_rtt = record_rtt_sample(state, bad)
        assert st_rtt.rtt_samples_ms == ()

    # Invalid configs rejected at controller construction
    with pytest.raises(ValueError):
        make_controller(active_capacity=0)
    with pytest.raises(ValueError):
        make_controller(dwell_config=DwellPolicyConfig(wait_to_rtt_multiplier=float("nan")))
    with pytest.raises(ValueError):
        make_controller(pressure_config=PressurePolicyConfig(max_psi_age_ms=0))


def test_p2_4_dvr_resident_byte_balance_and_eventsink_retry_semantics() -> None:
    clock = FakeClock(1_000)
    events: list[TransitionEvent] = []

    # 1. Quarantine with unsafe debt during THAWING + cgroup-empty sweep balances ALL deltas to 0!
    state = _boot_active(
        make_controller(active_capacity=1, sleep_capacity=2),
        clock,
        resident_bytes=4096,
        sink=events,
    )
    res = apply_think_hint(
        state,
        ThinkHint("t1", "a1", ThinkPhase.START, 1, 1, "r1", 20_000, clock.now_ms),
        sink=events.append,
    )
    state = res.state
    rec = state.get_attempt("a1")
    assert rec is not None
    state = begin_hibernation(
        state,
        "a1",
        expected_epoch=rec.state_epoch,
        target_tier=SnapshotTier.RAM_TMPFS,
        estimated_sleep_bytes=500,
        now_ms=clock.now_ms,
        sink=events.append,
    ).state
    rec = state.get_attempt("a1")
    assert rec is not None
    state = mark_hibernation_paused(
        state, "a1", expected_epoch=rec.state_epoch, now_ms=clock.now_ms, sink=events.append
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
        actual_sleep_bytes=420,
        now_ms=clock.now_ms,
        sink=events.append,
    ).state
    rec = state.get_attempt("a1")
    assert rec is not None
    state = begin_thaw(
        state, "a1", expected_epoch=rec.state_epoch, now_ms=clock.now_ms, sink=events.append
    ).state
    rec = state.get_attempt("a1")
    assert rec is not None
    state = fail_thaw(
        state,
        "a1",
        expected_epoch=rec.state_epoch,
        pre_resume_retryable=False,
        cgroup_empty=False,
        reason="quarantine_debt_test",
        now_ms=clock.now_ms,
        sink=events.append,
    ).state
    state = sweep_quarantined_cgroup(
        state, "a1", cgroup_empty=True, now_ms=clock.now_ms, sink=events.append
    ).state
    assert check_controller_invariants(state) == []
    assert sum(ev.resource_delta.resident_bytes_delta for ev in events) == 0
    assert sum(ev.resource_delta.sleep_bytes_delta for ev in events) == 0
    assert sum(ev.resource_delta.active_tokens_delta for ev in events) == 0
    assert sum(ev.resource_delta.sleep_tokens_delta for ev in events) == 0
    assert sum(ev.resource_delta.unsafe_debt_delta for ev in events) == 0
    assert sum(ev.resource_delta.base_pins_delta for ev in events) == 0

    # 2. Flaky EventSink: committed state & events still returned, idempotent retry has zero dup seqs!
    delivered: list[TransitionEvent] = []

    def flaky_sink(_ev: TransitionEvent) -> None:
        raise RuntimeError("transient sink outage")

    s2 = make_controller()
    s2, _ = ingest_pressure_sample(s2, _healthy_sample(clock.now_ms))
    res_flaky = admit_attempt(
        s2,
        attempt_id="a-sink",
        attempt_pseudonym="ps-sink",
        tenant_id="t1",
        capabilities=SessionCapabilities(),
        now_ms=clock.now_ms,
        ttl_ms=60_000,
        sink=flaky_sink,
    )
    assert res_flaky.accepted
    assert not res_flaky.events_dispatched
    assert res_flaky.sink_error is not None and "RuntimeError" in res_flaky.sink_error
    assert res_flaky.state.get_attempt("a-sink") is not None
    assert len(res_flaky.events) == 1 and res_flaky.events[0].seq == 1

    # Retry delivery idempotently -> delivers seq 1 once, second call is a no-op
    hw = dispatch_events(res_flaky.events, delivered.append, last_dispatched_seq=0)
    assert hw == 1 and [e.seq for e in delivered] == [1]
    hw2 = dispatch_events(res_flaky.events, delivered.append, last_dispatched_seq=hw)
    assert hw2 == 1 and [e.seq for e in delivered] == [1]


def test_p2_5_cas_expected_epoch_mismatch_all_transitions_and_guards() -> None:
    clock = FakeClock(1_000)
    state = make_controller(active_capacity=1, sleep_capacity=2)
    state, _ = ingest_pressure_sample(
        state, _healthy_sample(clock.now_ms, measured_io_bw_mibs=1_000.0)
    )
    state = admit_attempt(
        state,
        attempt_id="a1",
        attempt_pseudonym="ps1",
        tenant_id="t1",
        capabilities=SessionCapabilities(),
        now_ms=clock.now_ms,
        ttl_ms=600_000,
    ).state

    def _bad_ep(s: ControllerState) -> int:
        r = s.get_attempt("a1")
        assert r is not None
        return r.state_epoch + 1

    # 1. stage_warm_ready
    bad = stage_warm_ready(state, "a1", expected_epoch=_bad_ep(state), now_ms=clock.now_ms)
    assert not bad.accepted and bad.reason == "stale_epoch" and bad.state == state
    state = stage_warm_ready(state, "a1", expected_epoch=0, now_ms=clock.now_ms).state

    # 2. activate_exec
    bad = activate_exec(state, "a1", expected_epoch=_bad_ep(state), now_ms=clock.now_ms)
    assert not bad.accepted and bad.reason == "stale_epoch" and bad.state == state
    rec = state.get_attempt("a1")
    assert rec is not None
    state = activate_exec(
        state, "a1", expected_epoch=rec.state_epoch, now_ms=clock.now_ms, in_flight_ops=0
    ).state

    # 3. begin_op
    bad = begin_op(state, "a1", expected_epoch=_bad_ep(state), now_ms=clock.now_ms)
    assert not bad.accepted and bad.reason == "stale_epoch" and bad.state == state
    rec = state.get_attempt("a1")
    assert rec is not None
    state = begin_op(state, "a1", expected_epoch=rec.state_epoch, now_ms=clock.now_ms).state

    # 4. end_op
    bad = end_op(state, "a1", expected_epoch=_bad_ep(state), now_ms=clock.now_ms)
    assert not bad.accepted and bad.reason == "stale_epoch" and bad.state == state
    rec = state.get_attempt("a1")
    assert rec is not None
    state = end_op(state, "a1", expected_epoch=rec.state_epoch, now_ms=clock.now_ms).state

    # 5. record_completed_op
    bad = record_completed_op(state, "a1", expected_epoch=_bad_ep(state), now_ms=clock.now_ms)
    assert not bad.accepted and bad.reason == "stale_epoch" and bad.state == state

    # 6. apply_fallback_idle
    clock.advance(6_000)
    state, _ = ingest_pressure_sample(
        state, _healthy_sample(clock.now_ms, measured_io_bw_mibs=1_000.0)
    )
    bad = apply_fallback_idle(
        state,
        "a1",
        expected_epoch=_bad_ep(state),
        now_ms=clock.now_ms,
        idle_barrier_confirmed=True,
    )
    assert not bad.accepted and bad.reason == "stale_epoch" and bad.state == state
    rec = state.get_attempt("a1")
    assert rec is not None
    state = apply_fallback_idle(
        state,
        "a1",
        expected_epoch=rec.state_epoch,
        now_ms=clock.now_ms,
        idle_barrier_confirmed=True,
    ).state

    # 7. begin_hibernation
    bad = begin_hibernation(
        state,
        "a1",
        expected_epoch=_bad_ep(state),
        target_tier=SnapshotTier.RAM_TMPFS,
        estimated_sleep_bytes=128,
        now_ms=clock.now_ms,
    )
    assert not bad.accepted and bad.reason == "stale_epoch" and bad.state == state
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

    # 8. mark_hibernation_paused & 9. fail_hibernation_precommit
    bad = mark_hibernation_paused(state, "a1", expected_epoch=_bad_ep(state), now_ms=clock.now_ms)
    assert not bad.accepted and bad.reason == "stale_epoch" and bad.state == state
    bad = fail_hibernation_precommit(
        state,
        "a1",
        expected_epoch=_bad_ep(state),
        safe_resume=True,
        cgroup_empty=False,
        reason="x",
        now_ms=clock.now_ms,
    )
    assert not bad.accepted and bad.reason == "stale_epoch" and bad.state == state
    rec = state.get_attempt("a1")
    assert rec is not None
    state = mark_hibernation_paused(
        state, "a1", expected_epoch=rec.state_epoch, now_ms=clock.now_ms
    ).state

    # 10. commit_hibernation
    bad = commit_hibernation(
        state,
        "a1",
        expected_epoch=_bad_ep(state),
        mem_epoch=1,
        disk_epoch=1,
        cgroup_empty=True,
        actual_sleep_bytes=128,
        now_ms=clock.now_ms,
    )
    assert not bad.accepted and bad.reason == "stale_epoch" and bad.state == state
    rec = state.get_attempt("a1")
    assert rec is not None
    state = commit_hibernation(
        state,
        "a1",
        expected_epoch=rec.state_epoch,
        mem_epoch=1,
        disk_epoch=1,
        cgroup_empty=True,
        actual_sleep_bytes=128,
        now_ms=clock.now_ms,
    ).state

    # 11. begin_demote
    bad = begin_demote(state, "a1", expected_epoch=_bad_ep(state), now_ms=clock.now_ms)
    assert not bad.accepted and bad.reason == "stale_epoch" and bad.state == state
    rec = state.get_attempt("a1")
    assert rec is not None
    state = begin_demote(state, "a1", expected_epoch=rec.state_epoch, now_ms=clock.now_ms).state

    # 12. complete_demote & 13. abort_demote
    bad = complete_demote(
        state,
        "a1",
        expected_epoch=_bad_ep(state),
        verified_mem_epoch=1,
        verified_disk_epoch=1,
        now_ms=clock.now_ms,
    )
    assert not bad.accepted and bad.reason == "stale_epoch" and bad.state == state
    bad = abort_demote(
        state, "a1", expected_epoch=_bad_ep(state), reason="enospc", now_ms=clock.now_ms
    )
    assert not bad.accepted and bad.reason == "stale_epoch" and bad.state == state
    rec = state.get_attempt("a1")
    assert rec is not None
    state = abort_demote(
        state, "a1", expected_epoch=rec.state_epoch, reason="enospc", now_ms=clock.now_ms
    ).state

    # 14. begin_thaw (+ TTL expiry rejection check)
    bad = begin_thaw(state, "a1", expected_epoch=_bad_ep(state), now_ms=clock.now_ms)
    assert not bad.accepted and bad.reason == "stale_epoch" and bad.state == state
    rec = state.get_attempt("a1")
    assert rec is not None
    expired_thaw = begin_thaw(state, "a1", expected_epoch=rec.state_epoch, now_ms=rec.expires_at_ms)
    assert not expired_thaw.accepted and expired_thaw.reason == "expired_or_deleting"
    state = begin_thaw(state, "a1", expected_epoch=rec.state_epoch, now_ms=clock.now_ms).state

    # 15. commit_thaw & 16. fail_thaw
    bad = commit_thaw(
        state,
        "a1",
        expected_epoch=_bad_ep(state),
        loaded_mem_epoch=1,
        loaded_disk_epoch=1,
        now_ms=clock.now_ms,
    )
    assert not bad.accepted and bad.reason == "stale_epoch" and bad.state == state
    bad = fail_thaw(
        state,
        "a1",
        expected_epoch=_bad_ep(state),
        pre_resume_retryable=True,
        cgroup_empty=True,
        reason="err",
        now_ms=clock.now_ms,
    )
    assert not bad.accepted and bad.reason == "stale_epoch" and bad.state == state

    # Loaded-vs-checkpoint mismatch (even when loaded_mem == loaded_disk) quarantines fail-closed!
    rec = state.get_attempt("a1")
    assert rec is not None
    mismatch = commit_thaw(
        state,
        "a1",
        expected_epoch=rec.state_epoch,
        loaded_mem_epoch=99,
        loaded_disk_epoch=99,
        now_ms=clock.now_ms,
    )
    assert mismatch.accepted and mismatch.reason == "restore_epoch_mismatch"
    rec_q = mismatch.state.get_attempt("a1")
    assert rec_q is not None and rec_q.state == HibernationState.QUARANTINED and rec_q.unsafe_debt
    assert check_controller_invariants(mismatch.state) == []


def test_p2_6_policy_and_state_machine_consistency() -> None:
    clock = FakeClock(1_000)

    # 1. Ramdisk/tmpfs at 0% free: neither recommended nor accepted by begin_hibernation
    state = make_controller(active_capacity=1, sleep_capacity=2)
    state, _ = ingest_pressure_sample(
        state,
        _healthy_sample(
            clock.now_ms, ramdisk_free=0.0, admission_backlog=1, measured_io_bw_mibs=None
        ),
    )
    state = _boot_active(state, clock, attempt_id="a1")
    state = apply_think_hint(
        state, ThinkHint("t1", "a1", ThinkPhase.START, 1, 1, "r1", 20_000, clock.now_ms)
    ).state
    clock.advance(1_100)
    dec = evaluate_hibernation_policy(state, "a1", now_ms=clock.now_ms)
    assert not dec.should_hibernate and dec.reason == "ramdisk_space_low"
    rec = state.get_attempt("a1")
    assert rec is not None
    assert (
        begin_hibernation(
            state,
            "a1",
            expected_epoch=rec.state_epoch,
            target_tier=SnapshotTier.RAM_TMPFS,
            estimated_sleep_bytes=128,
            now_ms=clock.now_ms,
        ).reason
        == "ramdisk_space_low"
    )
    # With known IO BW, policy falls back to NVME instead of recommending 0%-free tmpfs
    state, _ = ingest_pressure_sample(
        state,
        _healthy_sample(
            clock.now_ms, ramdisk_free=0.0, admission_backlog=1, measured_io_bw_mibs=1_000.0
        ),
    )
    dec_nvme = evaluate_hibernation_policy(state, "a1", now_ms=clock.now_ms)
    assert dec_nvme.should_hibernate and dec_nvme.recommended_tier == SnapshotTier.NVME

    # 2. Hard-freeze reclaim consistency: select_reclaim_plan reclaims cache only (no THINK_IDLE)
    clock.advance(100)
    hf_state, _ = ingest_pressure_sample(
        state, _healthy_sample(clock.now_ms, mem_avail=5.0, measured_io_bw_mibs=1_000.0)
    )
    plan = select_reclaim_plan(hf_state, now_ms=clock.now_ms)
    assert plan.reclaim_unpinned_cache and plan.candidate_attempt_ids == ()

    # 3. Prioritize queued wakes over new interactive cold starts for the last active token
    state_q = _boot_active(
        make_controller(active_capacity=1, sleep_capacity=2), clock, attempt_id="a1"
    )
    state_q = _hibernate_to_ram(state_q, clock, "a1")
    state_q = request_wake(state_q, "a1", now_ms=clock.now_ms).state
    state_q = admit_attempt(
        state_q,
        attempt_id="a2-cold",
        attempt_pseudonym="ps2",
        tenant_id="t2",
        capabilities=SessionCapabilities(),
        now_ms=clock.now_ms,
        ttl_ms=60_000,
    ).state
    assert (
        stage_warm_ready(state_q, "a2-cold", expected_epoch=0, now_ms=clock.now_ms).reason
        == "queued_wakes_prioritized"
    )
    rec_a1 = state_q.get_attempt("a1")
    assert rec_a1 is not None
    assert begin_thaw(
        state_q, "a1", expected_epoch=rec_a1.state_epoch, now_ms=clock.now_ms
    ).accepted

    # 4. Failed complete_demote verification preserves the good verified RAM copy!
    state_d = _boot_active(make_controller(active_capacity=1, sleep_capacity=2), clock)
    state_d = _hibernate_to_ram(state_d, clock, "a1", generation_handle="gen-1:good")
    rec_d = state_d.get_attempt("a1")
    assert rec_d is not None
    state_d = begin_demote(
        state_d, "a1", expected_epoch=rec_d.state_epoch, now_ms=clock.now_ms
    ).state
    rec_d = state_d.get_attempt("a1")
    assert rec_d is not None
    bad_demote = complete_demote(
        state_d,
        "a1",
        expected_epoch=rec_d.state_epoch,
        verified_mem_epoch=1,
        verified_disk_epoch=999,
        now_ms=clock.now_ms,
    )
    assert bad_demote.accepted and bad_demote.reason == "demote_verification_failed_ram_preserved"
    state_d = bad_demote.state
    rec_d = state_d.get_attempt("a1")
    assert rec_d is not None
    assert rec_d.state == HibernationState.HIBERNATED_RAM
    assert not rec_d.demoting and rec_d.sleep_tokens_held == 1 and state_d.sleep_tokens_free == 1
    assert state_d.pressure.active_writers == 0
    # Good RAM copy is still thawable!
    state_d = begin_thaw(
        state_d,
        "a1",
        expected_epoch=rec_d.state_epoch,
        expected_generation_handle="gen-1:good",
        now_ms=clock.now_ms,
    ).state
    rec_d = state_d.get_attempt("a1")
    assert rec_d is not None
    assert commit_thaw(
        state_d,
        "a1",
        expected_epoch=rec_d.state_epoch,
        loaded_mem_epoch=1,
        loaded_disk_epoch=1,
        loaded_generation_handle="gen-1:good",
        now_ms=clock.now_ms,
    ).accepted

    # 5. Bounded pruning of terminal REAPED attempt history (never prunes live or unsafe-debt)
    state_p = make_controller(active_capacity=2, sleep_capacity=2)
    state_p, _ = ingest_pressure_sample(state_p, _healthy_sample(clock.now_ms))
    for i in range(5):
        aid = f"done-{i}"
        state_p = _boot_active(state_p, clock, attempt_id=aid, pseudonym=f"p{i}")
        clock.advance(10)
        state_p = request_delete_or_expire(
            state_p, aid, now_ms=clock.now_ms, cgroup_empty=True
        ).state
    # Keep one live attempt and one quarantined attempt with unsafe debt
    state_p = _boot_active(state_p, clock, attempt_id="live-1", pseudonym="pl1")
    state_p = _boot_active(state_p, clock, attempt_id="debt-1", pseudonym="pd1")
    state_p = request_delete_or_expire(
        state_p, "debt-1", now_ms=clock.now_ms
    ).state  # default False
    state_p, pruned = prune_terminal_attempts(state_p, max_retained_reaped=2)
    assert pruned == ("done-0", "done-1", "done-2")
    assert state_p.get_attempt("done-3") is not None and state_p.get_attempt("done-4") is not None
    assert state_p.get_attempt("live-1") is not None and state_p.get_attempt("debt-1") is not None
    assert check_controller_invariants(state_p) == []


# ---------------------------------------------------------------------------
# 7b. Dedicated R3 Regression Tests
# ---------------------------------------------------------------------------

_MIB = 1024 * 1024
# Truthy values that are not evidence of anything.
_TRUTHY_NON_BOOLS = ("false", 1, [1])


def _rec(state: ControllerState, attempt_id: str = "a1") -> AttemptRecord:
    rec = state.get_attempt(attempt_id)
    assert rec is not None
    return rec


def _with_rec(state: ControllerState, **changes: Any) -> ControllerState:
    rec = _rec(state)
    attempts = tuple((k, replace(v, **changes) if k == "a1" else v) for k, v in state.attempts)
    assert rec.attempt_id == "a1"
    return replace(state, attempts=attempts)


def _think(state: ControllerState, clock: FakeClock, turn_seq: int = 1) -> ControllerState:
    rec = _rec(state)
    res = apply_think_hint(
        state,
        ThinkHint(
            rec.tenant_id,
            "a1",
            ThinkPhase.START,
            turn_seq,
            rec.lease_epoch,
            f"think-{rec.incarnation_id}-{turn_seq}",
            20_000,
            clock.now_ms,
        ),
    )
    assert res.accepted, res.reason
    return res.state


def _paused_capture(state: ControllerState, clock: FakeClock) -> ControllerState:
    state = _think(state, clock)
    res = begin_hibernation(
        state,
        "a1",
        expected_epoch=_rec(state).state_epoch,
        target_tier=SnapshotTier.RAM_TMPFS,
        estimated_sleep_bytes=128,
        now_ms=clock.now_ms,
    )
    assert res.accepted, res.reason
    res = mark_hibernation_paused(
        res.state, "a1", expected_epoch=_rec(res.state).state_epoch, now_ms=clock.now_ms
    )
    assert res.accepted, res.reason
    return res.state


def _thawing(
    state: ControllerState, clock: FakeClock, handle: str | None = None
) -> ControllerState:
    state = _hibernate_to_ram(state, clock, generation_handle=handle)
    res = begin_thaw(
        state,
        "a1",
        expected_epoch=_rec(state).state_epoch,
        expected_generation_handle=handle,
        now_ms=clock.now_ms,
    )
    assert res.accepted, res.reason
    return res.state


def _assert_resources_held(state: ControllerState) -> None:
    assert state.active_tokens_free == 0
    assert state.base_pinned_refs == 1
    assert check_controller_invariants(state) == []


def _assert_reaped_clean(state: ControllerState) -> None:
    rec = _rec(state)
    assert rec.state == HibernationState.REAPED and not rec.delete_pending
    assert state.active_tokens_free == state.active_capacity
    assert state.sleep_tokens_free == state.sleep_capacity
    assert state.base_pinned_refs == 0 and state.pressure.writer_leases == ()
    assert check_controller_invariants(state) == []


def test_r3_p1_1_every_op_count_mutation_advances_epoch_and_blocks_hibernation() -> None:
    clock = FakeClock()
    state = _boot_active(make_controller(), clock)
    epoch = _rec(state).state_epoch
    state = begin_op(state, "a1", expected_epoch=epoch, now_ms=clock.now_ms).state
    first_op_epoch = _rec(state).state_epoch
    assert first_op_epoch == epoch + 1

    state = request_wake(state, "a1", start_op=True, now_ms=clock.now_ms).state
    assert _rec(state).in_flight_ops == 2
    assert _rec(state).state_epoch == first_op_epoch + 1

    # The completion prepared before the second op started is now stale.
    stale = record_completed_op(state, "a1", expected_epoch=first_op_epoch, now_ms=clock.now_ms)
    assert not stale.accepted and stale.reason == "stale_epoch"

    current = _rec(state).state_epoch
    state = record_completed_op(state, "a1", expected_epoch=current, now_ms=clock.now_ms).state
    assert _rec(state).in_flight_ops == 1
    assert _rec(state).state_epoch == current + 1

    clock.advance(6_000)
    hint = ThinkHint("t1", "a1", ThinkPhase.START, 1, 1, "r1", 20_000, clock.now_ms)
    assert apply_think_hint(state, hint).reason == "unresolved_guest_requests"
    idle = apply_fallback_idle(
        state,
        "a1",
        expected_epoch=_rec(state).state_epoch,
        now_ms=clock.now_ms,
        idle_barrier_confirmed=True,
    )
    assert idle.reason == "unresolved_guest_requests"
    hib = begin_hibernation(
        state,
        "a1",
        expected_epoch=_rec(state).state_epoch,
        target_tier=SnapshotTier.RAM_TMPFS,
        estimated_sleep_bytes=1,
        now_ms=clock.now_ms,
    )
    assert not hib.accepted
    assert check_controller_invariants(state) == []


def test_r3_p1_1_duplicate_completion_and_invalid_counts_rejected() -> None:
    clock = FakeClock()
    state = _boot_active(make_controller(), clock)
    state = begin_op(
        state, "a1", expected_epoch=_rec(state).state_epoch, now_ms=clock.now_ms, op_count=2
    ).state
    epoch = _rec(state).state_epoch
    done = record_completed_op(
        state, "a1", expected_epoch=epoch, now_ms=clock.now_ms, remaining_in_flight_ops=0
    )
    assert done.accepted and _rec(done.state).in_flight_ops == 0
    replay = record_completed_op(
        done.state, "a1", expected_epoch=epoch, now_ms=clock.now_ms, remaining_in_flight_ops=1
    )
    assert not replay.accepted and replay.reason == "stale_epoch"
    assert replay.state == done.state

    for bad in (-1, True, 1.0, 3):
        res = record_completed_op(
            state,
            "a1",
            expected_epoch=epoch,
            now_ms=clock.now_ms,
            remaining_in_flight_ops=cast(Any, bad),
        )
        assert not res.accepted and res.reason == "invalid_op_count"
    underflow = record_completed_op(
        done.state, "a1", expected_epoch=_rec(done.state).state_epoch, now_ms=clock.now_ms
    )
    assert not underflow.accepted and underflow.reason == "no_in_flight_ops"


@pytest.mark.parametrize("bad", _TRUTHY_NON_BOOLS)
def test_r3_p1_2_truthy_non_bool_evidence_never_releases_resources(bad: object) -> None:
    fake = cast(Any, bad)
    clock = FakeClock()
    active = _boot_active(make_controller(), clock, ttl_ms=10_000)

    # Delete, expiry, then sweep
    deleted = request_delete_or_expire(active, "a1", now_ms=clock.now_ms, cgroup_empty=fake).state
    expired = check_ttl_expiry(
        active, "a1", now_ms=_rec(active).expires_at_ms, cgroup_empty=fake
    ).state
    for state in (deleted, expired):
        assert _rec(state).state == HibernationState.QUARANTINED and _rec(state).unsafe_debt
        _assert_resources_held(state)
        swept = sweep_quarantined_cgroup(state, "a1", cgroup_empty=fake, now_ms=clock.now_ms)
        assert not swept.accepted and swept.reason == "cgroup_not_empty"
        assert swept.state == state

    # Capture commit, plain and fenced by a deferred delete
    paused = _paused_capture(active, clock)
    deleting = request_delete_or_expire(paused, "a1", now_ms=clock.now_ms).state
    for state in (paused, deleting):
        committed = commit_hibernation(
            state,
            "a1",
            expected_epoch=_rec(state).state_epoch,
            mem_epoch=1,
            disk_epoch=1,
            cgroup_empty=fake,
            actual_sleep_bytes=1,
            now_ms=clock.now_ms,
        ).state
        assert _rec(committed).state == HibernationState.QUARANTINED
        _assert_resources_held(committed)

    # Safe resume requires literal safe_resume=True AND literal cgroup_empty=False
    for safe_resume, cgroup_empty in ((fake, False), (True, fake), (False, fake), (fake, fake)):
        failed = fail_hibernation_precommit(
            paused,
            "a1",
            expected_epoch=_rec(paused).state_epoch,
            safe_resume=safe_resume,
            cgroup_empty=cgroup_empty,
            reason="bad_evidence",
            now_ms=clock.now_ms,
        ).state
        assert _rec(failed).state == HibernationState.QUARANTINED and _rec(failed).unsafe_debt
        _assert_resources_held(failed)

    # Thaw retry and fenced thaw commit
    thawing = _thawing(active, clock)
    for retryable, cgroup_empty in ((True, fake), (fake, True), (False, fake)):
        retried = fail_thaw(
            thawing,
            "a1",
            expected_epoch=_rec(thawing).state_epoch,
            pre_resume_retryable=retryable,
            cgroup_empty=cgroup_empty,
            reason="bad_evidence",
            now_ms=clock.now_ms,
        ).state
        assert _rec(retried).state == HibernationState.QUARANTINED
        if cgroup_empty is not True:
            _assert_resources_held(retried)
    thaw_deleting = request_delete_or_expire(thawing, "a1", now_ms=clock.now_ms).state
    fenced = commit_thaw(
        thaw_deleting,
        "a1",
        expected_epoch=_rec(thaw_deleting).state_epoch,
        loaded_mem_epoch=1,
        loaded_disk_epoch=1,
        now_ms=clock.now_ms,
        cgroup_empty=fake,
    ).state
    assert _rec(fenced).state == HibernationState.QUARANTINED
    _assert_resources_held(fenced)

    # The idle barrier is evidence too
    idle = apply_fallback_idle(
        active,
        "a1",
        expected_epoch=_rec(active).state_epoch,
        now_ms=clock.now_ms + 6_000,
        idle_barrier_confirmed=fake,
    )
    assert idle.reason == "idle_barrier_unconfirmed"


def test_r3_p1_3_prune_readmit_cannot_replay_old_incarnation() -> None:
    clock = FakeClock()
    old = _thawing(_boot_active(make_controller(), clock), clock, "old")
    old_rec = _rec(old)
    state = request_delete_or_expire(old, "a1", now_ms=clock.now_ms).state
    state = commit_thaw(
        state,
        "a1",
        expected_epoch=old_rec.state_epoch,
        loaded_mem_epoch=1,
        loaded_disk_epoch=1,
        now_ms=clock.now_ms,
        cgroup_empty=True,
    ).state
    _assert_reaped_clean(state)
    reaped = _rec(state)
    state, pruned = prune_terminal_attempts(state)
    assert pruned == ("a1",)

    clock.advance(1)
    state = _boot_active(state, clock, tenant_id="other")
    fresh = _rec(state)
    assert fresh.incarnation_id > old_rec.incarnation_id
    assert fresh.epoch_floor > reaped.state_epoch
    assert fresh.lease_epoch > reaped.lease_epoch

    state = _thawing(state, clock, "new")
    rec = _rec(state)
    assert rec.latest_generation > old_rec.latest_generation
    # Astra's replay: a delayed commit from the pruned incarnation
    replay = commit_thaw(
        state,
        "a1",
        expected_epoch=old_rec.state_epoch,
        loaded_mem_epoch=1,
        loaded_disk_epoch=1,
        loaded_generation_handle="old",
        now_ms=clock.now_ms,
    )
    assert not replay.accepted and replay.reason == "stale_epoch" and replay.state == state
    # Even with a leaked current epoch, the old generation and handle cannot resume it.
    forged = commit_thaw(
        state,
        "a1",
        expected_epoch=rec.state_epoch,
        loaded_mem_epoch=1,
        loaded_disk_epoch=1,
        loaded_generation_handle="old",
        now_ms=clock.now_ms,
    )
    assert _rec(forged.state).state == HibernationState.QUARANTINED
    good = commit_thaw(
        state,
        "a1",
        expected_epoch=rec.state_epoch,
        loaded_mem_epoch=rec.checkpoint_mem_epoch,
        loaded_disk_epoch=rec.checkpoint_disk_epoch,
        loaded_generation_handle="new",
        now_ms=clock.now_ms,
    )
    assert good.accepted and _rec(good.state).state == HibernationState.ACTIVE_EXEC
    assert check_controller_invariants(good.state) == []


def test_r3_p1_3_floors_survive_repeated_prune_and_cover_aborted_reservations() -> None:
    clock = FakeClock()
    state = make_controller()
    last_epoch = last_incarnation = last_generation = -1
    for _ in range(4):
        clock.advance(10)
        state, _ = ingest_pressure_sample(state, _healthy_sample(clock.now_ms))
        state = _boot_active(state, clock)
        rec = _rec(state)
        assert rec.epoch_floor > last_epoch
        assert rec.incarnation_id > last_incarnation
        # Reserve a generation, then abort: it was visible to an engine, so never reuse it.
        state = _paused_capture(state, clock)
        reserved = _rec(state).pending_capture_generation
        assert reserved > last_generation
        state = fail_hibernation_precommit(
            state,
            "a1",
            expected_epoch=_rec(state).state_epoch,
            safe_resume=False,
            cgroup_empty=True,
            reason="aborted",
            now_ms=clock.now_ms,
        ).state
        last_epoch = _rec(state).state_epoch
        last_incarnation = _rec(state).incarnation_id
        last_generation = reserved
        state, pruned = prune_terminal_attempts(state, include_swept_quarantined=True)
        assert pruned == ("a1",)
        assert check_controller_invariants(state) == []


@pytest.mark.parametrize(
    ("committed", "supplied"), [("h1", None), ("h1", "h2"), (None, "h1"), ("h1", "")]
)
def test_r3_p1_3_generation_handle_must_match_exactly(
    committed: str | None, supplied: str | None
) -> None:
    clock = FakeClock()
    ram = _hibernate_to_ram(
        _boot_active(make_controller(), clock), clock, generation_handle=committed
    )
    res = begin_thaw(
        ram,
        "a1",
        expected_epoch=_rec(ram).state_epoch,
        expected_generation_handle=supplied,
        now_ms=clock.now_ms,
    )
    assert not res.accepted and res.reason == "stale_generation_handle"

    demoting = begin_demote(
        ram, "a1", expected_epoch=_rec(ram).state_epoch, now_ms=clock.now_ms
    ).state
    res = complete_demote(
        demoting,
        "a1",
        expected_epoch=_rec(demoting).state_epoch,
        verified_mem_epoch=1,
        verified_disk_epoch=1,
        verified_generation_handle=supplied,
        now_ms=clock.now_ms,
    )
    assert res.reason == "demote_verification_failed_ram_preserved"
    assert _rec(res.state).state == HibernationState.HIBERNATED_RAM
    assert check_controller_invariants(res.state) == []

    thawing = begin_thaw(
        ram,
        "a1",
        expected_epoch=_rec(ram).state_epoch,
        expected_generation_handle=committed,
        now_ms=clock.now_ms,
    ).state
    res = commit_thaw(
        thawing,
        "a1",
        expected_epoch=_rec(thawing).state_epoch,
        loaded_mem_epoch=1,
        loaded_disk_epoch=1,
        loaded_generation_handle=supplied,
        now_ms=clock.now_ms,
    )
    assert res.reason == "restore_epoch_mismatch"
    assert _rec(res.state).state == HibernationState.QUARANTINED


def test_r3_p2_4_future_dated_or_missing_clock_fails_closed() -> None:
    cfg = PressurePolicyConfig()
    ps, _ = update_pressure(PressureControllerState(), _healthy_sample(1_000_000), cfg)
    dec = pressure_decision(ps, now_ms=999_999, config=cfg)
    assert dec.mode == PressureMode.HARD_FREEZE and "future_psi_telemetry" in dec.reasons
    assert not dec.allow_new_admissions and not dec.allow_disk_capture
    assert pressure_decision(ps, now_ms=1_000_000, config=cfg).mode == PressureMode.NORMAL
    admitted = admit_attempt(
        replace(make_controller(), pressure=ps),
        attempt_id="a1",
        attempt_pseudonym="p",
        tenant_id="t1",
        capabilities=SessionCapabilities(),
        now_ms=1,
        ttl_ms=100,
    )
    assert admitted.reason == "hard_freeze_shed_admission"

    assert acquire_disk_writer(ps, 1.0, cfg).reason == "invalid_timestamp"
    assert acquire_disk_writer(ps, 1.0, cfg, now_ms=999_999).reason == "hard_freeze"
    stale_ms = 1_000_000 + cfg.max_psi_age_ms + 1
    assert acquire_disk_writer(ps, 1.0, cfg, now_ms=stale_ms).reason == "hard_freeze"
    lease = acquire_disk_writer(ps, 1.0, cfg, now_ms=1_000_000)
    assert lease.acquired and lease.lease_token is not None
    chunk = debit_disk_writer_chunk(lease.state, lease.lease_token, 1.0, cfg)
    assert not chunk.acquired and chunk.reason == "invalid_timestamp"


def test_r3_p2_5_queued_wake_takes_priority_over_demotion() -> None:
    clock = FakeClock()
    state = _hibernate_to_ram(_boot_active(make_controller(), clock), clock)
    state = request_wake(state, "a1", now_ms=clock.now_ms).state
    res = begin_demote(state, "a1", expected_epoch=_rec(state).state_epoch, now_ms=clock.now_ms)
    assert not res.accepted and res.reason == "wake_pending" and res.state == state
    assert begin_thaw(
        state, "a1", expected_epoch=_rec(state).state_epoch, now_ms=clock.now_ms
    ).accepted


def test_r3_p2_6_one_gib_demotion_is_paced_by_the_write_bucket() -> None:
    clock = FakeClock()
    state = _hibernate_to_ram(
        _boot_active(make_controller(), clock), clock, sleep_bytes=1024 * _MIB
    )
    assert math.isclose(state.pressure.write_bucket_tokens_mib, 200.0)
    state = begin_demote(
        state, "a1", expected_epoch=_rec(state).state_epoch, now_ms=clock.now_ms
    ).state
    assert math.isclose(_rec(state).demote_remaining_mib, 824.0)

    def complete(s: ControllerState) -> Any:
        return complete_demote(
            s,
            "a1",
            expected_epoch=_rec(s).state_epoch,
            verified_mem_epoch=1,
            verified_disk_epoch=1,
            now_ms=clock.now_ms,
        )

    early = complete(state)
    assert not early.accepted and early.reason == "demote_chunks_remaining"
    assert early.state == state
    empty = debit_demote_chunk(
        state, "a1", expected_epoch=_rec(state).state_epoch, now_ms=clock.now_ms
    )
    assert not empty.accepted and empty.reason == "write_rate_limited"

    for expected in (624.0, 424.0, 224.0, 24.0, 0.0):
        assert complete(state).reason == "demote_chunks_remaining"
        clock.advance(1_000)
        state, _ = ingest_pressure_sample(state, _healthy_sample(clock.now_ms))
        epoch = _rec(state).state_epoch
        res = debit_demote_chunk(state, "a1", expected_epoch=epoch, now_ms=clock.now_ms)
        assert res.accepted, res.reason
        state = res.state
        assert math.isclose(_rec(state).demote_remaining_mib, expected, abs_tol=1e-9)
        replay = debit_demote_chunk(state, "a1", expected_epoch=epoch, now_ms=clock.now_ms)
        assert replay.reason == "stale_epoch"
        assert check_controller_invariants(state) == []
    drained = debit_demote_chunk(
        state, "a1", expected_epoch=_rec(state).state_epoch, now_ms=clock.now_ms
    )
    assert drained.reason == "no_chunks_remaining"
    done = complete(state)
    assert done.accepted and _rec(done.state).state == HibernationState.HIBERNATED_NVME
    assert done.state.pressure.writer_leases == ()
    assert check_controller_invariants(done.state) == []


def test_r3_p2_6_nvme_capture_is_paced_and_cancel_clears_remainder() -> None:
    clock = FakeClock()
    state = _think(_boot_active(make_controller(), clock), clock)
    state = begin_hibernation(
        state,
        "a1",
        expected_epoch=_rec(state).state_epoch,
        target_tier=SnapshotTier.NVME,
        estimated_sleep_bytes=300 * _MIB,
        now_ms=clock.now_ms,
    ).state
    assert math.isclose(_rec(state).capture_remaining_mib, 100.0)
    cancelled = request_wake(state, "a1", now_ms=clock.now_ms).state
    assert _rec(cancelled).capture_remaining_mib == 0.0
    assert check_controller_invariants(cancelled) == []

    state = mark_hibernation_paused(
        state, "a1", expected_epoch=_rec(state).state_epoch, now_ms=clock.now_ms
    ).state

    def commit(s: ControllerState) -> Any:
        return commit_hibernation(
            s,
            "a1",
            expected_epoch=_rec(s).state_epoch,
            mem_epoch=1,
            disk_epoch=1,
            cgroup_empty=True,
            actual_sleep_bytes=300 * _MIB,
            now_ms=clock.now_ms,
        )

    early = commit(state)
    assert not early.accepted and early.reason == "capture_chunks_remaining"
    clock.advance(1_000)
    state, _ = ingest_pressure_sample(state, _healthy_sample(clock.now_ms))
    res = debit_capture_chunk(
        state, "a1", expected_epoch=_rec(state).state_epoch, now_ms=clock.now_ms
    )
    assert res.accepted and _rec(res.state).capture_remaining_mib == 0.0
    done = commit(res.state)
    assert done.accepted and _rec(done.state).state == HibernationState.HIBERNATED_NVME
    assert check_controller_invariants(done.state) == []


@pytest.mark.parametrize("expired", [False, True])
@pytest.mark.parametrize("owner", ["commit", "complete_demote", "abort_demote", "fail_thaw"])
def test_r3_p2_7_deferred_delete_settles_in_one_transition(owner: str, expired: bool) -> None:
    clock = FakeClock()
    state = _boot_active(make_controller(), clock, ttl_ms=5_000)
    if owner == "commit":
        state = _paused_capture(state, clock)
    elif owner == "fail_thaw":
        state = _thawing(state, clock)
    else:
        state = _hibernate_to_ram(state, clock)
        state = begin_demote(
            state, "a1", expected_epoch=_rec(state).state_epoch, now_ms=clock.now_ms
        ).state
    if expired:
        clock.advance(5_000)
    else:
        res = request_delete_or_expire(state, "a1", now_ms=clock.now_ms)
        assert res.reason == "delete_deferred_to_tx_owner"
        state = res.state
        assert check_controller_invariants(state) == []
    epoch = _rec(state).state_epoch

    def settle(cgroup_empty: bool) -> Any:
        if owner == "commit":
            return commit_hibernation(
                state,
                "a1",
                expected_epoch=epoch,
                mem_epoch=1,
                disk_epoch=1,
                cgroup_empty=cgroup_empty,
                actual_sleep_bytes=128,
                now_ms=clock.now_ms,
            )
        if owner == "complete_demote":
            return complete_demote(
                state,
                "a1",
                expected_epoch=epoch,
                verified_mem_epoch=1,
                verified_disk_epoch=1,
                now_ms=clock.now_ms,
            )
        if owner == "abort_demote":
            return abort_demote(
                state, "a1", expected_epoch=epoch, reason="enospc", now_ms=clock.now_ms
            )
        return fail_thaw(
            state,
            "a1",
            expected_epoch=epoch,
            pre_resume_retryable=True,
            cgroup_empty=cgroup_empty,
            reason="retry",
            now_ms=clock.now_ms,
        )

    settled = settle(True)
    assert settled.accepted
    assert settled.reason.endswith("ttl_expired" if expired else "delete_pending")
    _assert_reaped_clean(settled.state)
    if owner in ("commit", "fail_thaw"):
        dirty = settle(False).state
        assert _rec(dirty).state == HibernationState.QUARANTINED and _rec(dirty).unsafe_debt
        assert not _rec(dirty).delete_pending
        _assert_resources_held(dirty)


def test_r3_p2_8_invariants_catch_lease_generation_and_runnable_corruption() -> None:
    clock = FakeClock()
    active = _boot_active(make_controller(), clock)
    paused = _paused_capture(active, clock)
    ram = _hibernate_to_ram(active, clock)
    thawing = _thawing(active, clock)
    demoting = begin_demote(
        ram, "a1", expected_epoch=_rec(ram).state_epoch, now_ms=clock.now_ms
    ).state
    for good in (active, paused, ram, thawing, demoting):
        assert check_controller_invariants(good) == []

    lease = _rec(demoting).disk_writer_lease
    assert lease is not None
    released, ok, _ = release_disk_writer(demoting.pressure, lease)
    assert ok
    cases = [
        (replace(demoting, pressure=released), "bijection"),
        (_with_rec(demoting, disk_writer_lease=None), "without a writer lease"),
        (_with_rec(demoting, demoting=False), "holds a writer lease"),
        (_with_rec(ram, demote_remaining_mib=1.0), "undebited chunks"),
        (
            _with_rec(ram, checkpoint_mem_epoch=2, checkpoint_disk_epoch=2),
            "checkpoint exceeds latest_generation",
        ),
        (_with_rec(thawing, runnable_vms=1), "runnable while paused or sleeping"),
        (_with_rec(paused, runnable_vms=1), "runnable while paused or sleeping"),
        (_with_rec(ram, delete_pending=True), "without a transaction owner"),
        (_with_rec(paused, in_flight_ops=1), "with in-flight ops"),
        (_with_rec(active, incarnation_id=0), "incarnation ids"),
    ]
    for corrupted, expected in cases:
        violations = check_controller_invariants(corrupted)
        assert any(expected in v for v in violations), (expected, violations)


@pytest.mark.parametrize("tier", ["unknown", "nvme", SnapshotTier.NONE, None])
def test_r3_p2_9_unrecognized_target_tier_rejected_before_mutation(tier: object) -> None:
    clock = FakeClock()
    state = _think(_boot_active(make_controller(), clock), clock)
    res = begin_hibernation(
        state,
        "a1",
        expected_epoch=_rec(state).state_epoch,
        target_tier=cast(Any, tier),
        estimated_sleep_bytes=1,
        now_ms=clock.now_ms,
    )
    assert not res.accepted and res.reason == "invalid_target_tier" and res.state == state


def test_r3_p2_10_hinted_capture_then_fallback_idle_respects_turn_cap() -> None:
    clock = FakeClock()
    state = _thawing(_boot_active(make_controller(), clock), clock)
    state = commit_thaw(
        state,
        "a1",
        expected_epoch=_rec(state).state_epoch,
        loaded_mem_epoch=1,
        loaded_disk_epoch=1,
        now_ms=clock.now_ms,
    ).state

    def fallback_then_capture(s: ControllerState) -> tuple[Any, Any]:
        clock.advance(5_000)
        s, _ = ingest_pressure_sample(s, _healthy_sample(clock.now_ms, admission_backlog=1))
        idle = apply_fallback_idle(
            s,
            "a1",
            expected_epoch=_rec(s).state_epoch,
            now_ms=clock.now_ms,
            idle_barrier_confirmed=True,
        )
        assert idle.accepted, idle.reason
        policy = evaluate_hibernation_policy(
            idle.state, "a1", now_ms=clock.now_ms, fallback_predicted_wait_ms=20_000
        )
        capture = begin_hibernation(
            idle.state,
            "a1",
            expected_epoch=_rec(idle.state).state_epoch,
            target_tier=SnapshotTier.RAM_TMPFS,
            estimated_sleep_bytes=1,
            now_ms=clock.now_ms,
        )
        return policy, capture

    policy, capture = fallback_then_capture(state)
    assert policy.reason == "max_captures_per_turn_reached"
    assert not capture.accepted and capture.reason == "max_captures_per_turn_reached"

    # Intervening work opens a new turn.
    state = begin_op(state, "a1", expected_epoch=_rec(state).state_epoch, now_ms=clock.now_ms).state
    state = end_op(state, "a1", expected_epoch=_rec(state).state_epoch, now_ms=clock.now_ms).state
    policy, capture = fallback_then_capture(state)
    assert policy.should_hibernate and capture.accepted


def test_r3_p2_11_partial_dispatch_exposes_resume_point() -> None:
    clock = FakeClock()
    events: list[TransitionEvent] = []
    _boot_active(make_controller(), clock, sink=events)
    batch = tuple(events)
    assert [ev.seq for ev in batch] == [1, 2, 3]
    delivered: list[int] = []
    failures = [RuntimeError("transient")]

    def flaky(ev: TransitionEvent) -> None:
        if ev.seq == 2 and failures:
            raise failures.pop()
        delivered.append(ev.seq)

    with pytest.raises(EventDispatchError) as caught:
        dispatch_events(batch, flaky)
    assert caught.value.last_dispatched_seq == 1 and caught.value.failed_seq == 2
    assert isinstance(caught.value.__cause__, RuntimeError)
    high_water = dispatch_events(batch, flaky, last_dispatched_seq=caught.value.last_dispatched_seq)
    assert high_water == 3 and delivered == [1, 2, 3]


def _begin_capture(
    state: ControllerState,
    clock: FakeClock,
    *,
    tier: SnapshotTier = SnapshotTier.RAM_TMPFS,
    sleep_bytes: int = 128,
    capture_generation: int | None = None,
) -> Any:
    return begin_hibernation(
        state,
        "a1",
        expected_epoch=_rec(state).state_epoch,
        target_tier=tier,
        estimated_sleep_bytes=sleep_bytes,
        now_ms=clock.now_ms,
        capture_generation=capture_generation,
    )


def _pause(state: ControllerState, clock: FakeClock) -> ControllerState:
    res = mark_hibernation_paused(
        state, "a1", expected_epoch=_rec(state).state_epoch, now_ms=clock.now_ms
    )
    assert res.accepted, res.reason
    return res.state


def _commit_capture(state: ControllerState, clock: FakeClock, actual_bytes: int) -> Any:
    generation = _rec(state).pending_capture_generation
    return commit_hibernation(
        state,
        "a1",
        expected_epoch=_rec(state).state_epoch,
        mem_epoch=generation,
        disk_epoch=generation,
        cgroup_empty=True,
        actual_sleep_bytes=actual_bytes,
        now_ms=clock.now_ms,
    )


def _abort_capture(state: ControllerState, clock: FakeClock, how: str) -> ControllerState:
    """Abandon the capture while the same attempt incarnation stays alive."""
    if how == "wake":
        res = request_wake(state, "a1", now_ms=clock.now_ms)
        assert res.reason == "wake_cancelled_pre_pause"
    else:
        res = fail_hibernation_precommit(
            _pause(state, clock) if how == "safe_fail_paused" else state,
            "a1",
            expected_epoch=_rec(state).state_epoch + (1 if how == "safe_fail_paused" else 0),
            safe_resume=True,
            cgroup_empty=False,
            reason="safe_abort",
            now_ms=clock.now_ms,
        )
    assert res.accepted, res.reason
    assert _rec(res.state).state == HibernationState.ACTIVE_EXEC
    assert check_controller_invariants(res.state) == []
    return res.state


@pytest.mark.parametrize("how", ["wake", "safe_fail", "safe_fail_paused"])
@pytest.mark.parametrize("explicit", [None, 7])
def test_r4_p1_aborted_generation_is_never_reissued(how: str, explicit: int | None) -> None:
    clock = FakeClock()
    state = _think(_boot_active(make_controller(), clock), clock)
    begun = _begin_capture(state, clock, capture_generation=explicit)
    assert begun.accepted, begun.reason
    aborted = _rec(begun.state).pending_capture_generation
    assert aborted == (explicit or 1)
    state = _abort_capture(begun.state, clock, how)
    assert _rec(state).latest_generation == 0
    assert _rec(state).highest_reserved_generation == aborted

    clock.advance(10)
    state = _think(state, clock, turn_seq=2)
    for stale in {1, aborted}:
        res = _begin_capture(state, clock, capture_generation=stale)
        assert not res.accepted and res.reason == "stale_capture_generation"
        assert res.state == state
    above = _begin_capture(state, clock, capture_generation=aborted + 3)
    assert above.accepted and _rec(above.state).pending_capture_generation == aborted + 3

    retry = _begin_capture(state, clock)
    assert retry.accepted and _rec(retry.state).pending_capture_generation == aborted + 1
    done = _commit_capture(_pause(retry.state, clock), clock, 128)
    assert done.accepted and done.reason == "hibernation_committed"
    assert _rec(done.state).latest_generation == aborted + 1
    assert check_controller_invariants(done.state) == []


def test_r4_p1_invariant_catches_generation_above_reservation_mark() -> None:
    clock = FakeClock()
    paused = _paused_capture(_boot_active(make_controller(), clock), clock)
    assert check_controller_invariants(paused) == []
    violations = check_controller_invariants(_with_rec(paused, highest_reserved_generation=0))
    assert any("above its reservation mark" in v for v in violations)


@pytest.mark.parametrize("debit_every_tick", [False, True])
@pytest.mark.parametrize("demotion", [False, True])
def test_r4_p2_100ms_cadence_leaves_no_float_residue(
    demotion: bool, debit_every_tick: bool
) -> None:
    clock = FakeClock()
    state = make_controller()

    def sample(s: ControllerState) -> ControllerState:
        s, _ = ingest_pressure_sample(s, _healthy_sample(clock.now_ms, measured_io_bw_mibs=2_000.0))
        return s

    state = _boot_active(sample(state), clock)
    size = 512 * _MIB
    if demotion:
        state = _hibernate_to_ram(state, clock, sleep_bytes=size)
        begun = begin_demote(
            state, "a1", expected_epoch=_rec(state).state_epoch, now_ms=clock.now_ms
        )
        assert begun.accepted, begun.reason
        state = begun.state
        assert _rec(state).demote_remaining_mib == 256.0
    else:
        begun = _begin_capture(
            _think(state, clock), clock, tier=SnapshotTier.NVME, sleep_bytes=size
        )
        assert begun.accepted, begun.reason
        state = _pause(begun.state, clock)
        assert _rec(state).capture_remaining_mib == 256.0
    debit = debit_demote_chunk if demotion else debit_capture_chunk

    for tick in range(10):
        clock.advance(100)
        state = sample(state)
        if debit_every_tick or tick == 9:
            res = debit(state, "a1", expected_epoch=_rec(state).state_epoch, now_ms=clock.now_ms)
            assert res.accepted, res.reason
            state = res.state
    assert _rec(state).capture_remaining_mib == 0.0
    assert _rec(state).demote_remaining_mib == 0.0
    assert 0.0 <= state.pressure.write_bucket_tokens_mib < 1e-9

    if demotion:
        done = complete_demote(
            state,
            "a1",
            expected_epoch=_rec(state).state_epoch,
            verified_mem_epoch=1,
            verified_disk_epoch=1,
            now_ms=clock.now_ms,
        )
    else:
        done = _commit_capture(state, clock, size)
    assert done.accepted, done.reason
    assert _rec(done.state).state == HibernationState.HIBERNATED_NVME
    assert check_controller_invariants(done.state) == []


def test_r4_p2_direct_chunk_debit_requires_known_bandwidth() -> None:
    cfg = PressurePolicyConfig()
    ps, _ = update_pressure(PressureControllerState(), _healthy_sample(1_000), cfg)
    lease = acquire_disk_writer(ps, 300.0, cfg, now_ms=1_000)
    assert lease.acquired and lease.lease_token is not None
    for unknown in (
        replace(lease.state, measured_io_bw_known=False),
        replace(lease.state, write_rate_limit_mibs=0.0),
    ):
        res = debit_disk_writer_chunk(
            unknown, lease.lease_token, lease.remaining_mib, cfg, now_ms=1_000
        )
        assert not res.acquired and res.reason == "unknown_io_bw"
        assert res.state == unknown


@pytest.mark.parametrize("estimate_mib", [0, 100, 300])
def test_r4_p2_nvme_commit_requires_actual_bytes_debited(estimate_mib: int) -> None:
    clock = FakeClock()
    events: list[TransitionEvent] = []
    state = _think(_boot_active(make_controller(), clock), clock)
    begun = _begin_capture(state, clock, tier=SnapshotTier.NVME, sleep_bytes=estimate_mib * _MIB)
    assert begun.accepted, begun.reason
    events.extend(begun.events)
    state = _pause(begun.state, clock)
    granted = 200.0 - state.pressure.write_bucket_tokens_mib
    assert math.isclose(granted, min(estimate_mib, 200))

    actual = 1024 * _MIB

    def extend(s: ControllerState, total: Any, epoch: int | None = None) -> Any:
        return extend_capture_budget(
            s,
            "a1",
            expected_epoch=_rec(s).state_epoch if epoch is None else epoch,
            required_total_bytes=total,
            now_ms=clock.now_ms,
        )

    def drain(s: ControllerState) -> tuple[ControllerState, float]:
        spent = 0.0
        while _rec(s).capture_remaining_mib > 0.0:
            assert _commit_capture(s, clock, actual).reason == "capture_chunks_remaining"
            clock.advance(1_000)
            s, _ = ingest_pressure_sample(s, _healthy_sample(clock.now_ms))
            before = s.pressure.write_bucket_tokens_mib
            res = debit_capture_chunk(
                s, "a1", expected_epoch=_rec(s).state_epoch, now_ms=clock.now_ms
            )
            assert res.accepted, res.reason
            s = res.state
            spent += before - s.pressure.write_bucket_tokens_mib
            assert check_controller_invariants(s) == []
        return s, spent

    # The estimate alone, even fully debited, cannot cover the larger snapshot.
    state, spent = drain(state)
    granted += spent
    under = _commit_capture(state, clock, actual)
    assert not under.accepted and under.reason == "capture_underdebited"
    assert under.state == state

    epoch = _rec(state).state_epoch
    grown = extend(state, actual)
    assert grown.accepted and grown.reason == "capture_budget_extended"
    events.extend(grown.events)
    assert extend(grown.state, actual + 1, epoch).reason == "stale_epoch"
    assert extend(grown.state, actual).reason == "capture_budget_not_increased"
    assert extend(grown.state, actual - 1).reason == "capture_budget_not_increased"
    for bad in (-1, True, 1.0):
        assert extend(grown.state, bad).reason == "invalid_sleep_bytes"
    # Extending charges nothing by itself.
    assert grown.state.pressure == state.pressure
    assert check_controller_invariants(grown.state) == []

    state, spent = drain(grown.state)
    granted += spent
    assert math.isclose(granted, 1024.0)
    one_over = _commit_capture(state, clock, actual + 1)
    assert not one_over.accepted and one_over.reason == "capture_underdebited"
    done = _commit_capture(state, clock, actual)
    assert done.accepted, done.reason
    events.extend(done.events)
    assert _rec(done.state).state == HibernationState.HIBERNATED_NVME
    assert _rec(done.state).sleep_bytes == actual
    assert sum(ev.resource_delta.sleep_bytes_delta for ev in events) == actual
    assert done.state.pressure.writer_leases == ()
    assert check_controller_invariants(done.state) == []


def test_r4_p2_extended_budget_clears_on_abort_and_is_bounded() -> None:
    clock = FakeClock()
    state = _think(_boot_active(make_controller(), clock), clock)
    begun = _begin_capture(state, clock, tier=SnapshotTier.NVME, sleep_bytes=0).state
    grown = extend_capture_budget(
        begun,
        "a1",
        expected_epoch=_rec(begun).state_epoch,
        required_total_bytes=300 * _MIB,
        now_ms=clock.now_ms,
    ).state
    assert _rec(grown).capture_remaining_mib == 300.0
    for how in ("wake", "safe_fail", "safe_fail_paused"):
        aborted = _abort_capture(grown, clock, how)
        assert _rec(aborted).capture_remaining_mib == 0.0 and _rec(aborted).sleep_bytes == 0
        assert aborted.pressure.writer_leases == ()
    for bad in (301.0, -1.0):
        violations = check_controller_invariants(_with_rec(grown, capture_remaining_mib=bad))
        assert any("exceed capture budget" in v for v in violations)


def test_r4_p2_ram_capture_needs_no_write_budget() -> None:
    clock = FakeClock()
    state = _think(_boot_active(make_controller(), clock), clock)
    begun = _begin_capture(state, clock, sleep_bytes=0)
    assert begun.accepted, begun.reason
    state = _pause(begun.state, clock)
    res = extend_capture_budget(
        state,
        "a1",
        expected_epoch=_rec(state).state_epoch,
        required_total_bytes=1024 * _MIB,
        now_ms=clock.now_ms,
    )
    assert not res.accepted and res.reason == "invalid_target_tier"
    done = _commit_capture(state, clock, 1024 * _MIB)
    assert done.accepted and _rec(done.state).state == HibernationState.HIBERNATED_RAM
    assert done.state.pressure == state.pressure
    assert check_controller_invariants(done.state) == []


@pytest.mark.parametrize("remaining", [None, 0, 1])
def test_r4_p2_completion_without_running_op_is_rejected(remaining: int | None) -> None:
    clock = FakeClock()
    state = _boot_active(make_controller(), clock)
    res = record_completed_op(
        state,
        "a1",
        expected_epoch=_rec(state).state_epoch,
        now_ms=clock.now_ms,
        remaining_in_flight_ops=remaining,
    )
    assert not res.accepted and res.reason == "no_in_flight_ops"
    assert res.state == state
    assert _rec(res.state).unhinted_turn_id == _rec(state).unhinted_turn_id


def test_r4_p2_unformattable_sink_error_keeps_committed_state() -> None:
    class BadError(Exception):
        def __str__(self) -> str:
            raise RuntimeError("format failed")

    def hostile(_: TransitionEvent) -> None:
        raise BadError

    clock = FakeClock()
    state = _boot_active(make_controller(), clock)
    epoch = _rec(state).state_epoch
    res = begin_op(state, "a1", expected_epoch=epoch, now_ms=clock.now_ms, sink=hostile)
    assert res.accepted and not res.events_dispatched
    assert res.sink_error == "BadError: <unformattable>"
    assert _rec(res.state).in_flight_ops == 1 and _rec(res.state).state_epoch == epoch + 1
    assert len(res.events) == 1 and res.last_dispatched_seq == 0


# ---------------------------------------------------------------------------
# 8. Randomized multi-attempt stress / property test checking all Quint invariants
# ---------------------------------------------------------------------------


def test_randomized_multi_attempt_stress_preserves_all_quint_invariants() -> None:
    rng = random.Random(20261223)
    seen_states: set[HibernationState] = set()
    req_counter = 0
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

        for step in range(200):
            total_steps += 1
            clock.advance(rng.randint(10, 350))
            # Keep PSI fresh periodically while still injecting adverse pressure samples
            if step % 15 == 0:
                state, _ = ingest_pressure_sample(
                    state,
                    _healthy_sample(clock.now_ms, admission_backlog=1, measured_io_bw_mibs=1_000.0),
                )

            aid = rng.choice(attempt_ids)
            rec = state.get_attempt(aid)
            assert rec is not None
            seen_states.add(rec.state)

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
                        "begin_op",
                        "end_op",
                    ]
                )
            elif rec.state == HibernationState.COLD:
                action = "stage"
            elif rec.state == HibernationState.WARM_READY:
                action = "activate"
            elif rec.state == HibernationState.ACTIVE_EXEC:
                action = (
                    "end_op"
                    if rec.in_flight_ops > 0
                    else rng.choice(["think_start", "think_start", "fallback_idle", "begin_op"])
                )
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
            elif action == "begin_op":
                state = begin_op(
                    state, aid, expected_epoch=rec.state_epoch, now_ms=clock.now_ms
                ).state
            elif action == "end_op":
                state = end_op(
                    state, aid, expected_epoch=rec.state_epoch, now_ms=clock.now_ms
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
                gen = max(1, rec.pending_capture_generation)
                mismatch = rng.random() < 0.05
                state = commit_hibernation(
                    state,
                    aid,
                    expected_epoch=rec.state_epoch,
                    mem_epoch=gen,
                    disk_epoch=gen - 1 if mismatch else gen,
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
                    cgroup_empty=False,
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
                    cgroup_empty=rng.random() > 0.5,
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
                f"Invariant violation at ep={episode} step={step} ({action}): {violations}"
            )

    assert total_steps == 5_000
    # Ensure stress walk covered ALL 10 lifecycle states (strictly non-vacuous!)
    assert set(HibernationState) == seen_states
