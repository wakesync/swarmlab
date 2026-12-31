"""Imperative think-time hibernation controller. Off unless a worker opts in.

Policy and accounting live in the pure ``swarmlab.core.hibernation`` state machine. This
module supplies clocks, host pressure and IO around it:

- ``_lock`` guards only in-memory state. No capture, restore, demotion, teardown, host
  callback or event sink runs while it is held.
- ``_sample_lock`` orders host pressure samples. It is taken before ``_lock``, never inside.
- Each session has one ``owner`` lock. Its holder is the only thread allowed to do
  transition IO, and every step is re-checked by CAS.
- Missing evidence fails closed. A live jail whose cgroup is not confirmed empty keeps its
  capacity, checkpoint leases and quota until a later sweep confirms it.

``CheckpointEngine.capture`` publishes to volatile RAM only, so a session for which policy
picks another capture tier stays resident. Copies reach NVMe later, by paced demotion.
"""

from __future__ import annotations

import hashlib
import itertools
import logging
import os
import re
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

from swarmlab.core.hibernation import (
    HIBERNATED_STATES,
    RESIDENT_STATES,
    TERMINAL_STATES,
    AttemptRecord,
    ControllerState,
    DwellPolicyConfig,
    EligibilityDenial,
    EventDispatchError,
    EventSink,
    HibernationState,
    HostPressureSample,
    PressureMode,
    PressurePolicyConfig,
    SessionCapabilities,
    SnapshotTier,
    ThinkHint,
    ThinkPhase,
    TransitionEvent,
    TransitionResult,
    abort_demote,
    activate_exec,
    admit_attempt,
    apply_fallback_idle,
    apply_think_hint,
    begin_demote,
    begin_hibernation,
    begin_thaw,
    check_hibernation_eligibility,
    commit_hibernation,
    commit_thaw,
    complete_demote,
    debit_demote_chunk,
    dispatch_events,
    end_op,
    evaluate_hibernation_policy,
    fail_hibernation_precommit,
    fail_thaw,
    ingest_pressure_sample,
    logical_session_count,
    make_controller,
    mark_hibernation_paused,
    pressure_decision,
    prune_terminal_attempts,
    record_rtt_sample,
    request_delete_or_expire,
    request_wake,
    stage_warm_ready,
    sweep_quarantined_cgroup,
)
from swarmlab.sandbox.checkpoint import (
    CheckpointEngine,
    FencedCapture,
    GenerationHandle,
    Image,
    LocalCheckpointEngine,
    RestoredCheckpoint,
)
from swarmlab.sandbox.snapshot_tiers import IntegrityError, PinInUseError, Tier

from .host_pressure import sample_memory_io_psi

logger = logging.getLogger(__name__)

HIBERNATION_WIRE_VERSION = 1
MAX_RETRY_AFTER_S = 30
_MAX_CACHED_HINTS = 128
_MAX_OUTBOX_EVENTS = 4096
_BACKLOG_WINDOW_MS = 10_000
_WAIT_SLICE_S = 0.05
# Pause between tries to reserve host resources for one queued wake.
_THAW_RETRY_S = 0.05
# Wire codes that tell a busy session (resend the same request) from a fenced epoch (do not).
SESSION_BUSY = "session_busy"
STALE_EPOCH = "stale_epoch"

type HostHold = Literal["none", "reserved", "attached"]
type PressureSampler = Callable[[int], HostPressureSample]


class HibernationRejected(Exception):
    """A request the controller refused before any guest side effect."""

    def __init__(
        self,
        code: int,
        reason: str,
        *,
        retry_after_s: int | None = None,
        error_code: str | None = None,
    ) -> None:
        super().__init__(reason)
        self.code = code
        self.reason = reason
        self.error_code = error_code
        self.retry_after_s = (
            None if retry_after_s is None else max(1, min(MAX_RETRY_AFTER_S, retry_after_s))
        )


@dataclass(frozen=True)
class GuestReadiness:
    clock_ok: bool
    reseeded: bool
    fresh_bridge: bool


class GuestAdapter[V](Protocol):
    """Trusted jail operations. ``V`` is one VM handle, valid before its jail starts."""

    def idle_barrier(self, vm: V) -> bool:
        """Drain guest work and sync filesystems. True only with positive confirmation."""
        ...

    def pause(self, vm: V) -> None: ...
    def seal(self, vm: V, epoch: int) -> Image:
        """Return matching memory and disk of a paused VM, both stamped ``epoch``."""
        ...

    def resume(self, vm: V) -> None:
        """Resume the original VM. Returning means it is known to be runnable."""
        ...

    def new_jail(self, template: V) -> V:
        """Allocate a handle with the template's shape. Must not start a process."""
        ...

    def load_paused(self, vm: V, image: Image) -> None: ...
    def resume_ready(self, vm: V) -> GuestReadiness: ...
    def teardown(self, vm: V) -> bool:
        """Idempotently destroy the jail. True only if its cgroup is confirmed empty."""
        ...


class ResidentHost[V](Protocol):
    """Worker-side physical reservations. Never called under the controller lock."""

    def reserve_capture(self, sid: str, capture_bytes: int) -> None: ...
    def release_capture(self, sid: str) -> None: ...
    def capture_hard_frozen(self) -> bool: ...
    def reserve(self, sid: str, template: V) -> None:
        """Reserve a slot and memory for a thaw, or raise ``HibernationRejected``."""
        ...

    def attach(self, sid: str, vm: V) -> None: ...
    def cancel(self, sid: str) -> None:
        """Drop a reservation that was never attached."""
        ...

    def release(self, sid: str) -> None:
        """Release an attached VM whose teardown is confirmed."""
        ...


@runtime_checkable
class _FencedStore(Protocol):
    def discard_fenced(self, h: GenerationHandle, *, cgroup_empty: bool) -> None: ...


@dataclass(frozen=True)
class HibernationConfig:
    max_hibernated_session_slots: int = 8
    max_logical_sessions: int | None = None
    session_ttl_ms: int = 3_600_000
    idle_ttl_ms: int = 600_000
    wake_headroom_slots: int = 1
    wake_wait_s: float = 5.0
    delete_wait_s: float = 10.0
    retry_after_s: int = 1
    max_hints_per_minute: int = 240
    max_thaw_attempts: int = 3
    fallback_predicted_wait_ms: int = 15_000
    sweep_interval_s: float = 1.0
    io_workers: int = 2
    # Set only when the engine's L2 root is attested local NVMe.
    nvme_tier: Tier | None = None
    demote_after_ms: int = 60_000
    demote_max_wait_ms: int = 60_000
    demote_pace_s: float = 1.0
    max_tombstones: int = 256
    dwell: DwellPolicyConfig = field(default_factory=DwellPolicyConfig)
    pressure: PressurePolicyConfig = field(default_factory=PressurePolicyConfig)

    def __post_init__(self) -> None:
        if self.max_logical_sessions is not None and (
            type(self.max_logical_sessions) is not int or self.max_logical_sessions < 1
        ):
            raise ValueError("max_logical_sessions must be an integer >= 1")
        for name, minimum in (
            ("max_hibernated_session_slots", 0),
            ("session_ttl_ms", 1),
            ("idle_ttl_ms", 1),
            ("wake_headroom_slots", 0),
            ("retry_after_s", 1),
            ("max_hints_per_minute", 1),
            ("max_thaw_attempts", 1),
            ("fallback_predicted_wait_ms", 0),
            ("io_workers", 1),
            ("demote_after_ms", 0),
            ("demote_max_wait_ms", 1),
            ("max_tombstones", 1),
        ):
            value: object = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if (
            min(self.wake_wait_s, self.delete_wait_s) < 0
            or min(self.sweep_interval_s, self.demote_pace_s) <= 0
        ):
            raise ValueError("invalid hibernation wait or interval")
        if self.nvme_tier not in (None, Tier.L2):
            raise ValueError("nvme_tier must be L2 when set")


@dataclass
class _Session[V]:
    sid: str
    tenant: str
    # Current jail, and the last one whose shape a thaw copies.
    vm: V | None = None
    template: V | None = None
    capture_bytes: int = 0
    owner: threading.Lock = field(default_factory=threading.Lock)
    host: HostHold = "none"
    op_active: bool = False
    op_waiting: bool = False
    deleting: bool = False
    delete_reason: str = "delete"
    job_queued: bool = False
    thaw_failures: int = 0
    # Real monotonic time before which a wake refused by the host is not tried again.
    thaw_retry_at: float = 0.0
    wake_seq: int | None = None
    capture_ms: int = 0
    # Sleeping checkpoint, and the consumed one whose mapping may still back the live VM.
    # ``backing`` holds only the lease release, never the checkpoint buffers.
    handle: GenerationHandle | None = None
    backing: tuple[GenerationHandle, Callable[[], None]] | None = None
    fenced: GenerationHandle | None = None
    stale: list[GenerationHandle] = field(default_factory=list[GenerationHandle])
    replies: OrderedDict[str, tuple[tuple[object, ...], dict[str, object]]] = field(
        default_factory=OrderedDict[str, tuple[tuple[object, ...], dict[str, object]]]
    )
    hint_times: deque[int] = field(default_factory=deque[int])


@dataclass(frozen=True)
class _CheckpointStats:
    entries: int = 0
    fenced_entries: int = 0
    bytes_used: int = 0
    bytes_capacity: int = 0
    stale: bool = False
    revision: int = 0


@dataclass(frozen=True)
class CheckpointAccounting:
    """Store usage as of one ledger revision. Unreadable stores count as full."""

    bytes_used: int
    revision: int


def _handle_token(handle: GenerationHandle) -> str:
    return f"{handle.id}:{handle.manifest}"


def missing_sample(now_ms: int) -> HostPressureSample:
    return HostPressureSample(
        timestamp_ms=now_ms,
        mem_available_pct=0.0,
        mem_psi_some_avg10=100.0,
        io_psi_some_avg10=100.0,
        io_psi_full_avg10=100.0,
        ramdisk_free_pct=0.0,
        stale_or_missing_psi=True,
    )


def projected_used_pct(total_bytes: int, avail_bytes: int, committed_bytes: int) -> float:
    """Mount usage once every outstanding disk commitment is written. Unknown size is full."""
    if total_bytes <= 0:
        return 100.0
    used_bytes = max(0, total_bytes - avail_bytes)
    return 100.0 * (used_bytes + max(0, committed_bytes)) / total_bytes


def make_host_sampler(
    ramdisk: Path,
    *,
    proc_root: Path = Path("/proc"),
    measured_io_bw_mibs: float | None = None,
    reserved_disk_bytes: Callable[[], int] | None = None,
) -> PressureSampler:
    """Build the production sampler. Unreadable inputs report as missing telemetry."""
    last_oom: list[int | None] = [None]

    def sample(now_ms: int) -> HostPressureSample:
        psi = sample_memory_io_psi(proc_root)
        meminfo = (proc_root / "meminfo").read_text(encoding="utf-8")
        total = re.search(r"^MemTotal:\s+(\d+) kB", meminfo, re.MULTILINE)
        avail = re.search(r"^MemAvailable:\s+(\d+) kB", meminfo, re.MULTILINE)
        vmstat = (proc_root / "vmstat").read_text(encoding="utf-8")
        oom = re.search(r"^oom_kill (\d+)$", vmstat, re.MULTILINE)
        # Read before usage: a reservation written in between counts twice, never zero times.
        reserved = reserved_disk_bytes() if reserved_disk_bytes is not None else 0
        fs = os.statvfs(ramdisk)
        if psi is None or not total or not avail or not oom or not int(total[1]) or not fs.f_blocks:
            return missing_sample(now_ms)
        count, previous = int(oom[1]), last_oom[0]
        last_oom[0] = count
        return HostPressureSample(
            timestamp_ms=now_ms,
            mem_available_pct=min(100.0, 100.0 * int(avail[1]) / int(total[1])),
            mem_psi_some_avg10=psi[0],
            io_psi_some_avg10=psi[1],
            io_psi_full_avg10=psi[2],
            ramdisk_free_pct=min(100.0, 100.0 * fs.f_bavail / fs.f_blocks),
            oom_event=previous is not None and count > previous,
            measured_io_bw_mibs=measured_io_bw_mibs,
            ramdisk_projected_used_pct=projected_used_pct(
                fs.f_blocks * fs.f_frsize, fs.f_bavail * fs.f_frsize, reserved
            ),
        )

    return sample


def monotonic_ms() -> int:
    return time.monotonic_ns() // 1_000_000


class HibernationController[V]:
    """Own every session of one worker incarnation while hibernation is enabled.

    ``now_ms`` drives all policy. Bounded waits for another thread's transition use real
    time, so a frozen test clock cannot hang a caller.
    """

    def __init__(
        self,
        config: HibernationConfig,
        *,
        active_capacity: int,
        adapter: GuestAdapter[V],
        host: ResidentHost[V],
        sampler: PressureSampler,
        engine: CheckpointEngine | None = None,
        now_ms: Callable[[], int] = monotonic_ms,
        sleep: Callable[[float], None] = time.sleep,
        sink: EventSink | None = None,
        worker_epoch: int | None = None,
        foreign_slots: Callable[[], int] = lambda: 0,
        recover_private_store: bool = False,
    ) -> None:
        """``foreign_slots`` counts physical slots held by work this controller does not own.

        It is called under the controller lock, so it must not block or take a lock.
        Only the exclusive worker namespace owner may set ``recover_private_store``.
        """
        self.config = config
        self._foreign_slots = foreign_slots
        self._recover_private_store = recover_private_store
        self.engine = engine
        self.adapter = adapter
        self.host = host
        self.sampler = sampler
        self._now = now_ms
        self._sleep = sleep
        self._sink = sink
        # Wall-clock milliseconds, so a restarted worker normally gets a greater epoch.
        self.worker_epoch = time.time_ns() // 1_000_000 if worker_epoch is None else worker_epoch
        self.active_capacity = active_capacity
        # Without an engine nothing can sleep, so nothing may be oversubscribed either.
        self.sleep_capacity = config.max_hibernated_session_slots if engine is not None else 0
        upper_logical = active_capacity + self.sleep_capacity
        if config.max_logical_sessions is not None:
            if config.max_logical_sessions < active_capacity:
                raise ValueError("max_logical_sessions is below active capacity")
            if config.max_logical_sessions > upper_logical:
                raise ValueError("max_logical_sessions exceeds active plus hibernated capacity")
            self.max_logical = config.max_logical_sessions
        else:
            self.max_logical = upper_logical
        self._lock = threading.Lock()
        self._changed = threading.Condition(self._lock)
        self._state = make_controller(
            active_capacity=active_capacity,
            sleep_capacity=self.sleep_capacity,
            logical_capacity=self.max_logical,
            dwell_config=config.dwell,
            pressure_config=config.pressure,
        )
        self._sessions: dict[str, _Session[V]] = {}
        self._wake_ids = itertools.count(1)
        self._backlog: deque[int] = deque(maxlen=1024)
        self._garbage: deque[Callable[[], None]] = deque()
        self._garbage_lock = threading.Lock()
        self._sample_lock = threading.Lock()
        self._oom_pending = False
        self._outbox: deque[TransitionEvent] = deque()
        self._sink_lock = threading.Lock()
        self._dispatched_seq = 0
        self.dropped_events = 0
        self._jobs = 0
        self._started = False
        self._private_store_owned = False
        self._close_lock = threading.Lock()
        self._close_done = False
        self._closed = False
        self._stats_lock = threading.Lock()
        self._storage_stats = _CheckpointStats(
            bytes_capacity=(
                engine.store.limits.capacity if isinstance(engine, LocalCheckpointEngine) else 0
            )
        )
        self._kick = threading.Event()
        # Counts resident releases, so a refusal that raced one is not made to cool down.
        self._releases = 0
        self._thread: threading.Thread | None = None
        self._executor = ThreadPoolExecutor(config.io_workers, thread_name_prefix="hibernation-io")

    # -- helpers -----------------------------------------------------------------------

    @property
    def state(self) -> ControllerState:
        with self._lock:
            return self._state

    def _rec(self, s: _Session[V]) -> AttemptRecord:
        rec = self._state.get_attempt(s.sid)
        if rec is None:
            raise RuntimeError("session missing from controller state")
        return rec

    def _apply(self, result: TransitionResult) -> TransitionResult:
        """Publish a transition. Caller holds ``_lock``; events are delivered later."""
        self._state = result.state
        if self._sink is not None:
            self._outbox.extend(result.events)
            while len(self._outbox) > _MAX_OUTBOX_EVENTS:
                self._outbox.popleft()
                self.dropped_events += 1
        self._changed.notify_all()
        return result

    def _require(self, result: TransitionResult) -> None:
        if not result.accepted:
            raise RuntimeError(f"hibernation transition rejected: {result.reason}")
        self._apply(result)

    def flush_events(self) -> None:
        """Deliver committed events in order. A failing sink is retried on later calls."""
        while self._outbox and self._sink_lock.acquire(blocking=False):
            failed = False
            try:
                with self._lock:
                    batch = tuple(self._outbox)
                try:
                    self._dispatched_seq = dispatch_events(
                        batch, self._sink, last_dispatched_seq=self._dispatched_seq
                    )
                except EventDispatchError as exc:
                    self._dispatched_seq = exc.last_dispatched_seq
                    failed = True
                    logger.warning("hibernation event sink failed at seq=%d", exc.failed_seq)
                with self._lock:
                    while self._outbox and self._outbox[0].seq <= self._dispatched_seq:
                        self._outbox.popleft()
            finally:
                self._sink_lock.release()
            if failed:
                return

    def _retry(
        self, code: int, reason: str, *, error_code: str | None = None
    ) -> HibernationRejected:
        return HibernationRejected(
            code, reason, retry_after_s=self.config.retry_after_s, error_code=error_code
        )

    def _busy(self) -> HibernationRejected:
        return self._retry(409, "session busy", error_code=SESSION_BUSY)

    def _live(self, sid: str) -> _Session[V]:
        s = self._sessions.get(sid)
        if s is None:
            raise HibernationRejected(404, "unknown session")
        rec = self._rec(s)
        if rec.state in TERMINAL_STATES or s.deleting or self._now() >= rec.expires_at_ms:
            raise HibernationRejected(410, "session expired or lost")
        return s

    def _view(self, s: _Session[V]) -> dict[str, object]:
        rec = self._rec(s)
        return {
            "worker_epoch": self.worker_epoch,
            "lease_epoch": rec.lease_epoch,
            "state": rec.state.value,
        }

    def session_view(self, sid: str) -> dict[str, object] | None:
        with self._lock:
            s = self._sessions.get(sid)
            return None if s is None else self._view(s)

    def is_vm_idle(self, vm: V) -> bool:
        """Return True only when ``vm`` belongs to a live, non-executing session."""
        with self._lock:
            for s in self._sessions.values():
                if s.vm is vm:
                    if s.op_active or s.op_waiting or s.deleting:
                        return False
                    rec = self._state.get_attempt(s.sid)
                    if rec is None or rec.in_flight_ops != 0:
                        return False
                    return rec.state in (
                        HibernationState.ACTIVE_EXEC,
                        HibernationState.THINK_IDLE,
                        HibernationState.HIBERNATING,
                    )
            return False

    def _sleepers(self) -> list[_Session[V]]:
        return [s for s in self._sessions.values() if self._rec(s).state in HIBERNATED_STATES]

    def _queued_wakes(self, now: int) -> list[_Session[V]]:
        """Sleeping sessions with a queued wake, oldest demand first."""
        queued = [
            s
            for s in self._sleepers()
            if s.wake_seq is not None and not s.deleting and now < self._rec(s).expires_at_ms
        ]
        return sorted(queued, key=lambda s: s.wake_seq or 0)

    def _recent_backlog(self, now: int) -> int:
        while self._backlog and now - self._backlog[0] > _BACKLOG_WINDOW_MS:
            self._backlog.popleft()
        return len(self._backlog)

    def _logical(self) -> int:
        return logical_session_count(self._state)

    def _free_slots(self) -> int:
        """Active tokens that also have a physical slot behind them."""
        return max(0, self._state.active_tokens_free - self._foreign_slots())

    def _admissible(self, now: int) -> int:
        """New sessions admissible now, after queued wakes and reserved wake headroom."""
        decision = pressure_decision(self._state.pressure, now_ms=now, config=self.config.pressure)
        if self._closed or not decision.allow_new_admissions:
            return 0
        # Keep at least one slot usable for starts, or a one-slot worker could never share.
        headroom = min(
            self.config.wake_headroom_slots, len(self._sleepers()), self.active_capacity - 1
        )
        held_back = max(headroom, len(self._queued_wakes(now)))
        return max(0, min(self._free_slots() - held_back, self.max_logical - self._logical()))

    # -- admission ---------------------------------------------------------------------

    def note_backlog(self) -> None:
        """Record a start refused for capacity. Backlog counts as pressure to hibernate."""
        with self._lock:
            self._backlog.append(self._now())
        self._kick.set()

    def register(
        self,
        sid: str,
        *,
        tenant: str,
        capabilities: SessionCapabilities,
        resident_bytes: int,
        capture_bytes: int | None = None,
    ) -> None:
        """Reserve a physical token before staging a new session."""
        if capture_bytes is not None and (type(capture_bytes) is not int or capture_bytes < 0):
            raise ValueError("capture_bytes must be a non-negative integer")
        with self._lock:
            now = self._now()
            if sid in self._sessions:
                raise ValueError("duplicate session")
            if self._logical() >= self.max_logical:
                raise self._retry(429, "logical session limit reached")
            if self._admissible(now) < 1:
                self._backlog.append(now)
                self._kick.set()
                raise self._retry(429, "worker at capacity")
            pseudonym = hashlib.sha256(f"{self.worker_epoch}:{sid}".encode()).hexdigest()[:16]
            admitted = admit_attempt(
                self._state,
                attempt_id=sid,
                attempt_pseudonym=pseudonym,
                tenant_id=tenant,
                capabilities=capabilities,
                now_ms=now,
                ttl_ms=self.config.session_ttl_ms,
                resident_bytes=resident_bytes,
            )
            rec = admitted.state.get_attempt(sid)
            if not admitted.accepted or rec is None:
                raise self._retry(429, admitted.reason)
            staged = stage_warm_ready(
                admitted.state, sid, expected_epoch=rec.state_epoch, now_ms=now
            )
            if not staged.accepted:
                raise self._retry(429, staged.reason)
            self._apply(admitted)
            self._apply(staged)
            self._sessions[sid] = _Session(
                sid,
                tenant,
                capture_bytes=resident_bytes if capture_bytes is None else capture_bytes,
            )
            if self._backlog:
                self._backlog.popleft()
        self.flush_events()

    def activate(self, sid: str, vm: V) -> dict[str, object]:
        """Publish a booted VM that the host has already attached."""
        with self._lock:
            s = self._live(sid)
            self._require(
                activate_exec(
                    self._state,
                    sid,
                    expected_epoch=self._rec(s).state_epoch,
                    now_ms=self._now(),
                    in_flight_ops=0,
                    reason="session_ready",
                )
            )
            s.vm = s.template = vm
            s.host = "attached"
            view = self._view(s)
        self.flush_events()
        return view

    def abort_boot(self, sid: str, vm: V | None) -> None:
        """Settle a failed boot.

        With a VM, the host must already have attached it. This call then owns the teardown
        and releases the host reservation once, now or in the sweep that confirms the jail is
        gone. Without a VM, the caller releases its own boot-time reservations.
        """
        with self._lock:
            s = self._sessions[sid]
            s.vm, s.deleting, s.delete_reason = vm, True, "boot_failed"
            s.host = "none" if vm is None else "attached"
        with s.owner:
            self._destroy(s)
        self.flush_events()

    # -- guest operations --------------------------------------------------------------

    def begin_op(self, sid: str) -> V:
        """Wake the session if needed, mark one guest operation running, return its VM.

        Every rejection happens before the guest sees the operation, so it is retryable.
        """
        deadline = time.monotonic() + self.config.wake_wait_s
        with self._lock:
            s = self._live(sid)
            if s.op_active or s.op_waiting:
                raise self._busy()
            s.op_waiting = True
        try:
            while True:
                with self._lock:
                    if self._closed:
                        raise HibernationRejected(503, "worker stopping")
                    self._live(sid)
                    rec = self._rec(s)
                    runnable = rec.state in (
                        HibernationState.ACTIVE_EXEC,
                        HibernationState.THINK_IDLE,
                    ) or (rec.state == HibernationState.HIBERNATING and not rec.paused)
                    if runnable or not rec.wake_pending:
                        self._require(
                            request_wake(self._state, sid, now_ms=self._now(), start_op=runnable)
                        )
                    if runnable:
                        if s.vm is None:
                            raise RuntimeError("runnable session has no VM")
                        s.op_active = True
                        vm = s.vm
                        break
                    if s.wake_seq is None:
                        s.wake_seq = next(self._wake_ids)
                self._schedule_wakes()
                with self._lock:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        # The wake stays queued, so a retry of the same operation finds it.
                        raise self._retry(429, "wake queued")
                    if self._rec(s).state != HibernationState.ACTIVE_EXEC:
                        self._changed.wait(min(remaining, _WAIT_SLICE_S))
            # Wait for any pre-pause idle_barrier to leave the guest before running the op.
            with s.owner:
                pass
            return vm
        finally:
            with self._lock:
                s.op_waiting = False
            self.flush_events()

    def end_op(self, sid: str, *, lost: bool = False) -> None:
        """Finish the running operation. ``lost`` means the VM must not be used again."""
        with self._lock:
            s = self._sessions[sid]
            s.op_active = False
            result = end_op(
                self._state, sid, expected_epoch=self._rec(s).state_epoch, now_ms=self._now()
            )
            if result.accepted:
                self._apply(result)
            if lost or not result.accepted:
                s.deleting = True
                s.delete_reason = "guest_lost" if lost else result.reason
            destroy = s.deleting
        if destroy:
            with s.owner:
                self._destroy(s)
            self._schedule_wakes()
        self.flush_events()

    def think(
        self,
        sid: str,
        *,
        tenant: str,
        phase: ThinkPhase,
        turn_seq: int,
        lease_epoch: int,
        request_id: str,
        expected_wait_ms: int,
    ) -> dict[str, object]:
        """Apply one advisory hint. Ignored hints answer ``accepted: false``, not an error."""
        fingerprint = (phase, turn_seq, lease_epoch, expected_wait_ms)
        with self._lock:
            s = self._live(sid)
            if tenant != s.tenant:
                raise HibernationRejected(404, "unknown session")
            now = self._now()
            cached = s.replies.get(request_id)
            if cached is not None:
                if cached[0] != fingerprint:
                    raise HibernationRejected(409, "request_id reused")
                return cached[1]
            while s.hint_times and now - s.hint_times[0] >= 60_000:
                s.hint_times.popleft()
            if len(s.hint_times) >= self.config.max_hints_per_minute:
                raise self._retry(429, "too many hints")
            s.hint_times.append(now)
            if lease_epoch != self._rec(s).lease_epoch:
                raise HibernationRejected(409, "stale epoch", error_code=STALE_EPOCH)
            if phase is ThinkPhase.START and (s.op_active or s.op_waiting):
                raise self._busy()
            result = apply_think_hint(
                self._state,
                ThinkHint(
                    tenant_id=tenant,
                    attempt_id=sid,
                    phase=phase,
                    turn_seq=turn_seq,
                    lease_epoch=lease_epoch,
                    request_id=request_id,
                    expected_wait_ms=expected_wait_ms,
                    received_at_ms=now,
                ),
            )
            # Ignored hints still update dedupe and turn watermarks.
            self._apply(result)
            rec = self._rec(s)
            if rec.wake_pending and s.wake_seq is None:
                s.wake_seq = next(self._wake_ids)
            reply = {**self._view(s), "accepted": result.accepted, "reason": result.reason}
            s.replies[request_id] = (fingerprint, reply)
            while len(s.replies) > _MAX_CACHED_HINTS:
                s.replies.popitem(last=False)
        self._schedule_wakes()
        self._kick.set()
        self.flush_events()
        return reply

    # -- termination -------------------------------------------------------------------

    def delete(self, sid: str) -> None:
        """Cancel and reap from any nonterminal state, waiting for the transition owner."""
        with self._lock:
            s = self._sessions.get(sid)
            if s is None:
                raise HibernationRejected(404, "unknown session")
            if self._rec(s).state in TERMINAL_STATES:
                raise HibernationRejected(410, "session expired or lost")
            if s.op_active:
                raise self._busy()
            self._mark_deleting(s, "delete")
        if not s.owner.acquire(timeout=self.config.delete_wait_s):
            # Cancellation is recorded: the owner settles it, or a sweep does.
            raise self._retry(409, "delete pending")
        try:
            self._destroy(s)
        finally:
            s.owner.release()
        self._schedule_wakes()
        self.flush_events()

    def _mark_deleting(self, s: _Session[V], reason: str) -> None:
        """Fence new work and tell an in-flight transaction to settle terminally."""
        if not s.deleting:
            s.deleting, s.delete_reason = True, reason
        rec = self._rec(s)
        if (
            (rec.state == HibernationState.HIBERNATING and rec.paused)
            or rec.state == HibernationState.THAWING
            or rec.demoting
        ):
            self._apply(request_delete_or_expire(self._state, s.sid, now_ms=self._now()))
        self._changed.notify_all()

    def _teardown(self, vm: V) -> bool:
        try:
            return self.adapter.teardown(vm) is True
        except Exception:
            logger.exception("hibernation teardown failed")
            return False

    def _destroy(self, s: _Session[V]) -> None:
        """Tear down and settle. Caller holds ``owner`` with no transaction in flight."""
        with self._lock:
            rec = self._state.get_attempt(s.sid)
            if rec is None or rec.state in TERMINAL_STATES:
                return
        empty = s.vm is None or self._teardown(s.vm)
        if empty:
            self._drop_host(s)
        with self._lock:
            self._require(
                request_delete_or_expire(
                    self._state,
                    s.sid,
                    now_ms=self._now(),
                    cgroup_empty=empty,
                    reason=s.delete_reason,
                )
            )
        if empty:
            self._dispose(s)

    def _drop_host(self, s: _Session[V]) -> None:
        """Release physical reservations. Only after the jail is confirmed gone."""
        held, s.host, s.vm = s.host, "none", None
        if held == "attached":
            self.host.release(s.sid)
            # Room opened up, so wakes the host refused may try again at once.
            with self._lock:
                self._releases += 1
                for other in self._sessions.values():
                    other.thaw_retry_at = 0.0
                self._changed.notify_all()
        elif held == "reserved":
            self.host.cancel(s.sid)

    def _unmap(self, s: _Session[V]) -> None:
        """Release the mapping lease behind a jail that is confirmed gone."""
        if s.backing is not None:
            handle, release = s.backing
            s.backing = None
            s.stale.append(handle)
            self._collect(release)

    def _collect(self, action: Callable[[], None]) -> None:
        """Run one cleanup, or queue it for ``_drain_garbage`` if it fails."""
        try:
            action()
        except Exception:
            with self._garbage_lock:
                self._garbage.append(action)

    def _drain_garbage(self) -> None:
        """Retry failed cleanups, newest first, until a pass completes none of them.

        One cleanup can unblock another: a delta pins its parent, and a lease pins its bytes.
        """
        progressed = True
        while progressed:
            with self._garbage_lock:
                batch = list(self._garbage)
                self._garbage.clear()
            failed: list[Callable[[], None]] = []
            for action in reversed(batch):
                try:
                    action()
                except Exception:
                    failed.append(action)
            with self._garbage_lock:
                self._garbage.extendleft(failed)
            progressed = bool(failed) and len(failed) < len(batch)

    def _reap_stale(self, s: _Session[V], *, final: bool = False) -> None:
        """Reap consumed checkpoints, newest first because a delta pins its parent.

        A parent of a live delta stays with its session until the chain changes, so sweeps
        do not keep retrying it. ``final`` queues every failure for the sweeps instead.
        """
        engine = self.engine
        stale, s.stale = s.stale, []
        if engine is None:
            return
        for handle in reversed(stale):
            try:
                engine.reap(handle)
            except Exception as exc:
                if isinstance(exc, PinInUseError) and not final:
                    s.stale.insert(0, handle)
                else:
                    with self._garbage_lock:
                        self._garbage.append(lambda h=handle: engine.reap(h))
        if stale:
            self._refresh_storage_stats()

    def _dispose(self, s: _Session[V]) -> None:
        """Drop every checkpoint of a terminal session with no surviving jail."""
        self._unmap(s)
        if s.handle is not None:
            s.stale.append(s.handle)
            s.handle = None
        fenced, s.fenced = s.fenced, None
        if fenced is not None and isinstance(self.engine, _FencedStore):
            store = self.engine
            self._collect(lambda: store.discard_fenced(fenced, cgroup_empty=True))
        self._reap_stale(s, final=True)
        s.template = None

    def _settle(self, s: _Session[V]) -> bool:
        """After a transaction: clean up a pending-delete or terminal session."""
        settled = False
        with self._lock:
            rec = self._state.get_attempt(s.sid)
            if rec is None:
                return False
            deleting = s.deleting and not s.op_active and rec.state not in TERMINAL_STATES
        if deleting:
            self._destroy(s)
            settled = True
            with self._lock:
                rec = self._state.get_attempt(s.sid)
                if rec is None:
                    return True
        if rec.state not in TERMINAL_STATES:
            return settled
        if rec.unsafe_debt:
            if s.vm is not None and not self._teardown(s.vm):
                return settled
            self._drop_host(s)
            with self._lock:
                self._require(
                    sweep_quarantined_cgroup(
                        self._state, s.sid, cgroup_empty=True, now_ms=self._now()
                    )
                )
            settled = True
        self._dispose(s)
        return settled

    # -- background jobs ---------------------------------------------------------------

    def _submit(self, s: _Session[V], job: Callable[[_Session[V]], bool]) -> None:
        """Queue one job per session. Caller holds ``_lock``."""
        if not s.job_queued and not self._closed:
            s.job_queued = True
            self._jobs += 1
            self._executor.submit(self._run_job, s, job)

    def _run_job(self, s: _Session[V], job: Callable[[_Session[V]], bool]) -> None:
        progressed = False
        try:
            if s.owner.acquire(blocking=False):
                try:
                    progressed = job(s)
                    progressed = self._settle(s) or progressed
                except Exception:
                    logger.exception("hibernation transition failed; fencing session")
                    self._fence(s)
                finally:
                    s.owner.release()
        except Exception:
            logger.exception("hibernation fencing failed")
        finally:
            with self._lock:
                s.job_queued = False
            if progressed:
                self._schedule_wakes()
            self.flush_events()
            with self._lock:
                self._jobs -= 1
                self._changed.notify_all()

    def _fence(self, s: _Session[V]) -> None:
        """Quarantine after an unexpected error. Ownership of the guest is uncertain."""
        empty = s.vm is None or self._teardown(s.vm)
        if empty:
            self._drop_host(s)
        with self._lock:
            s.deleting, s.delete_reason = True, "internal_error"
            rec, now = self._rec(s), self._now()
            if rec.state == HibernationState.HIBERNATING:
                self._require(
                    fail_hibernation_precommit(
                        self._state,
                        s.sid,
                        expected_epoch=rec.state_epoch,
                        safe_resume=False,
                        cgroup_empty=empty,
                        reason="internal_error",
                        now_ms=now,
                    )
                )
            elif rec.state == HibernationState.THAWING:
                self._require(
                    fail_thaw(
                        self._state,
                        s.sid,
                        expected_epoch=rec.state_epoch,
                        pre_resume_retryable=False,
                        cgroup_empty=empty,
                        reason="internal_error",
                        now_ms=now,
                    )
                )
            elif rec.demoting:
                self._require(
                    abort_demote(
                        self._state,
                        s.sid,
                        expected_epoch=rec.state_epoch,
                        reason="internal_error",
                        now_ms=now,
                    )
                )
        self._destroy(s)
        self._settle(s)

    def _schedule_wakes(self) -> None:
        with self._lock:
            queued = self._queued_wakes(self._now())
            free = self._free_slots()
            # A wake the host refused holds no slot while it cools, so younger ones may pass.
            # It keeps its sequence, so it goes first again once the cooldown ends. A wake whose
            # job is still reserving is not cooling and keeps counting against ``free``.
            now = time.monotonic()
            ready = [s for s in queued if now >= s.thaw_retry_at][:free]
            for s in ready:
                self._submit(s, self._thaw)
            if len(queued) > len(ready):
                self._kick.set()

    def _expire(self, s: _Session[V]) -> bool:
        self._destroy(s)
        return True

    def _fallback(self, s: _Session[V]) -> bool:
        """Lost-hint path: idle only with a guest-confirmed barrier, never from silence."""
        with self._lock:
            rec, vm = self._rec(s), s.vm
            if rec.state != HibernationState.ACTIVE_EXEC or vm is None or s.deleting:
                return False
        confirmed = self.adapter.idle_barrier(vm) is True
        with self._lock:
            result = apply_fallback_idle(
                self._state,
                s.sid,
                expected_epoch=rec.state_epoch,
                now_ms=self._now(),
                idle_barrier_confirmed=confirmed,
            )
            if result.accepted:
                self._apply(result)
        return result.accepted

    def _should_capture(self, s: _Session[V], now: int) -> bool:
        decision = evaluate_hibernation_policy(
            self._state,
            s.sid,
            now_ms=now,
            fallback_predicted_wait_ms=self.config.fallback_predicted_wait_ms,
        )
        return (
            decision.should_hibernate
            and decision.recommended_tier == SnapshotTier.RAM_TMPFS
            and not (s.op_active or s.op_waiting or s.deleting)
        )

    def checkpoint_accounting(self) -> CheckpointAccounting:
        """Read store usage. May block on the ledger lock, so never call it under another lock."""
        stats = self._refresh_storage_stats()
        return CheckpointAccounting(
            stats.bytes_capacity if stats.stale else stats.bytes_used, stats.revision
        )

    def accounting_is_current(self, accounting: CheckpointAccounting) -> bool:
        """True if the ledger has not changed since. Never blocks."""
        engine = self.engine
        return (
            not isinstance(engine, LocalCheckpointEngine)
            or engine.store.revision == accounting.revision
        )

    def _hibernate(self, s: _Session[V]) -> bool:
        engine = self.engine
        with self._lock:
            started = self._now()
            vm = s.vm
            if engine is None or vm is None or not self._should_capture(s, started):
                return False
            capture_bytes = max(s.capture_bytes, self._rec(s).resident_bytes)

        try:
            self.host.reserve_capture(s.sid, capture_bytes)
        except (HibernationRejected, OSError):
            return False
        try:
            with self._lock:
                started = self._now()
                if self._closed or s.vm is not vm or not self._should_capture(s, started):
                    return False
                begun = begin_hibernation(
                    self._state,
                    s.sid,
                    expected_epoch=self._rec(s).state_epoch,
                    target_tier=SnapshotTier.RAM_TMPFS,
                    estimated_sleep_bytes=capture_bytes,
                    now_ms=started,
                )
                if not begun.accepted:
                    return False
                self._apply(begun)
                rec = self._rec(s)
                generation = rec.pending_capture_generation
                # The private runtime budgets one retained generation, not a delta chain.
                parent = None
                if not self._recover_private_store and s.backing and rec.dirty_baseline_valid:
                    parent = s.backing[0]

            # Until the pause is published by CAS, a wake simply cancels this capture.
            try:
                quiet = self.adapter.idle_barrier(vm) is True
            except Exception:
                quiet = False
            self.sample_pressure()
            host_hard_frozen = self.host.capture_hard_frozen() is True
            with self._lock:
                now = self._now()
                p_dec = pressure_decision(
                    self._state.pressure, now_ms=now, config=self.config.pressure
                )
                hard_frozen = host_hard_frozen or p_dec.mode == PressureMode.HARD_FREEZE
                if not quiet or s.deleting or hard_frozen or self._closed:
                    failed = fail_hibernation_precommit(
                        self._state,
                        s.sid,
                        expected_epoch=rec.state_epoch,
                        safe_resume=True,
                        cgroup_empty=False,
                        reason=(
                            "ramdisk_hard_freeze_watermark"
                            if hard_frozen
                            else "idle_barrier_failed"
                        ),
                        now_ms=now,
                    )
                    if failed.accepted:
                        self._apply(failed)
                    return False
                paused = mark_hibernation_paused(
                    self._state, s.sid, expected_epoch=rec.state_epoch, now_ms=now
                )
                if not paused.accepted:
                    return False
                self._apply(paused)

            torn_down: list[bool] = []

            def teardown() -> bool:
                torn_down.append(self._teardown(vm))
                return torn_down[-1]

            try:
                self.adapter.pause(vm)
                image = self.adapter.seal(vm, generation)
                if self.host.capture_hard_frozen() is True:
                    raise RuntimeError("mount hard freeze before publication")
                handle = engine.capture(s.tenant, s.sid, image, teardown=teardown, parent=parent)
            except Exception as exc:
                logger.warning("checkpoint capture failed: %s", type(exc).__name__)
                if isinstance(exc, FencedCapture):
                    s.fenced = exc.handle
                self._refresh_storage_stats()
                self._fail_capture(s, vm, torn_down)
                return False

            self._refresh_storage_stats()
            empty = torn_down == [True]
            s.handle = handle
            if empty:
                self._drop_host(s)
                self._unmap(s)
            with self._lock:
                now = self._now()
                self._require(
                    commit_hibernation(
                        self._state,
                        s.sid,
                        expected_epoch=self._rec(s).state_epoch,
                        mem_epoch=image.epoch,
                        disk_epoch=image.disk_epoch,
                        cgroup_empty=empty,
                        actual_sleep_bytes=len(image.memory) + len(image.vmstate) + len(image.work),
                        now_ms=now,
                        generation_handle=_handle_token(handle),
                    )
                )
                s.capture_ms = max(0, now - started)
                rec = self._rec(s)
                if rec.wake_pending and s.wake_seq is None:
                    s.wake_seq = next(self._wake_ids)
            if rec.state in HIBERNATED_STATES:
                self._reap_stale(s)
            return True
        finally:
            self.host.release_capture(s.sid)

    def _fail_capture(self, s: _Session[V], vm: V, torn_down: list[bool]) -> None:
        """Resume the original only if its jail was never torn down and resume succeeds."""
        safe = False
        with self._lock:
            fenced = s.deleting or self._now() >= self._rec(s).expires_at_ms
        if not torn_down and not fenced:
            try:
                self.adapter.resume(vm)
                safe = True
            except Exception:
                logger.exception("resume after failed capture is uncertain")
        empty = False
        if not safe:
            empty = torn_down == [True] or self._teardown(vm)
            if empty:
                self._drop_host(s)
        with self._lock:
            self._require(
                fail_hibernation_precommit(
                    self._state,
                    s.sid,
                    expected_epoch=self._rec(s).state_epoch,
                    safe_resume=safe,
                    cgroup_empty=empty,
                    reason="capture_failed_resumed" if safe else "capture_failed_uncertain",
                    now_ms=self._now(),
                )
            )

    def _thaw(self, s: _Session[V]) -> bool:
        """Try one queued wake. True also after a deferral, so the next wake gets the slot."""
        engine, handle, template = self.engine, s.handle, s.template
        with self._lock:
            started = self._now()
            releases = self._releases
            if (
                engine is None
                or handle is None
                or template is None
                or self._rec(s).state not in HIBERNATED_STATES
                or s.wake_seq is None
                or s.deleting
            ):
                return False
        # Reserve before the transition. A full host is ordinary contention: the wake stays
        # queued and the session never leaves its sleeping state.
        try:
            self.host.reserve(s.sid, template)
        except Exception as exc:
            if not isinstance(exc, HibernationRejected):
                logger.warning("thaw reservation failed: %s", type(exc).__name__)
            self._defer_thaw(s, releases)
            return True
        s.host = "reserved"
        with self._lock:
            if not s.deleting:
                begun = begin_thaw(
                    self._state,
                    s.sid,
                    expected_epoch=self._rec(s).state_epoch,
                    now_ms=self._now(),
                    expected_generation_handle=_handle_token(handle),
                )
                if begun.accepted:
                    self._apply(begun)
            generation = self._rec(s).thaw_target_generation
            thawing = self._rec(s).state == HibernationState.THAWING
        if not thawing:
            self._drop_host(s)
            self._defer_thaw(s, releases)
            return True

        restored: RestoredCheckpoint | None = None
        resumed = False
        try:
            restored = engine.restore(handle, tenant=s.tenant, attempt=s.sid)
            if (
                restored.image.epoch != generation
                or restored.image.disk_epoch != restored.image.epoch
            ):
                raise IntegrityError("stale checkpoint generation")
            vm = self.adapter.new_jail(template)
            s.vm = vm
            self.adapter.load_paused(vm, restored.image)
            # The jail has its own copies now, so free these before the guest runs.
            restored.drop_image()
            with self._lock:
                if s.deleting or self._now() >= self._rec(s).expires_at_ms:
                    raise HibernationRejected(410, "session expired or lost")
            resumed = True
            ready = self.adapter.resume_ready(vm)
            restored.require_ready(
                clock_ok=ready.clock_ok,
                reseeded=ready.reseeded,
                fresh_bridge=ready.fresh_bridge,
            )
            self.host.attach(s.sid, vm)
            s.host = "attached"
        except Exception as exc:
            self._fail_thaw(s, handle, restored, resumed, exc)
            return False

        s.backing, s.handle = (handle, restored.release), None
        with self._lock:
            now = self._now()
            self._require(
                commit_thaw(
                    self._state,
                    s.sid,
                    expected_epoch=self._rec(s).state_epoch,
                    loaded_mem_epoch=restored.image.epoch,
                    loaded_disk_epoch=restored.image.disk_epoch,
                    now_ms=now,
                    loaded_generation_handle=_handle_token(handle),
                )
            )
            s.template = vm
            s.wake_seq = None
            s.thaw_failures = 0
            self._state = record_rtt_sample(self._state, s.capture_ms + max(0, now - started))
        return True

    def _defer_thaw(self, s: _Session[V], releases: int) -> None:
        """Pace the next try, unless a resident left since this one read ``releases``."""
        with self._lock:
            if self._releases == releases:
                s.thaw_retry_at = time.monotonic() + _THAW_RETRY_S

    def _fail_thaw(
        self,
        s: _Session[V],
        handle: GenerationHandle,
        restored: RestoredCheckpoint | None,
        resumed: bool,
        exc: Exception,
    ) -> None:
        """Retry only failures known to precede resume. Anything later loses the session."""
        logger.warning("thaw failed: %s", type(exc).__name__)
        if restored is not None:
            restored.drop_image()
        # A delete or expiry noticed mid-thaw is not evidence against the checkpoint.
        s.thaw_failures += not isinstance(exc, HibernationRejected)
        empty = s.vm is None or self._teardown(s.vm)
        if empty:
            self._drop_host(s)
            if restored is not None:
                self._collect(restored.release)
        elif restored is not None:
            # The surviving jail may still map these bytes: hold the lease with the debt.
            s.backing, s.handle = (handle, restored.release), None
        with self._lock:
            self._require(
                fail_thaw(
                    self._state,
                    s.sid,
                    expected_epoch=self._rec(s).state_epoch,
                    pre_resume_retryable=not resumed
                    and not isinstance(exc, IntegrityError)
                    and s.thaw_failures < self.config.max_thaw_attempts,
                    cgroup_empty=empty,
                    reason="thaw_failed",
                    now_ms=self._now(),
                )
            )

    def _demote(self, s: _Session[V]) -> bool:
        """Move one cold checkpoint to NVMe after paying for it from the write budget."""
        engine, handle, tier = self.engine, s.handle, self.config.nvme_tier
        with self._lock:
            started = self._now()
            if engine is None or handle is None or tier is None or s.deleting:
                return False
            begun = begin_demote(
                self._state, s.sid, expected_epoch=self._rec(s).state_epoch, now_ms=started
            )
            if not begun.accepted:
                return False
            self._apply(begun)

        failure = ""
        while not failure:
            with self._lock:
                rec, now = self._rec(s), self._now()
                if rec.wake_pending or s.deleting or self._closed:
                    failure = "demote_cancelled"
                    break
                if rec.demote_remaining_mib <= 0.0:
                    break
                debit = debit_demote_chunk(
                    self._state, s.sid, expected_epoch=rec.state_epoch, now_ms=now
                )
                if debit.accepted:
                    self._apply(debit)
                elif debit.reason != "write_rate_limited":
                    failure = f"demote_{debit.reason}"
                elif now - started >= self.config.demote_max_wait_ms:
                    failure = "demote_pacing_timeout"
            if not failure:
                self._sleep(self.config.demote_pace_s)
                self.sample_pressure()
        if not failure:
            try:
                # The engine verifies the copy before it swaps the tier pointer.
                engine.demote(handle, tier)
            except Exception as exc:
                logger.warning("checkpoint demotion failed: %s", type(exc).__name__)
                failure = "demote_failed"
            self._refresh_storage_stats()
        with self._lock:
            rec, now = self._rec(s), self._now()
            if failure:
                result = abort_demote(
                    self._state,
                    s.sid,
                    expected_epoch=rec.state_epoch,
                    reason=failure,
                    now_ms=now,
                )
            else:
                result = complete_demote(
                    self._state,
                    s.sid,
                    expected_epoch=rec.state_epoch,
                    verified_mem_epoch=rec.checkpoint_mem_epoch,
                    verified_disk_epoch=rec.checkpoint_disk_epoch,
                    now_ms=now,
                    verified_generation_handle=_handle_token(handle),
                )
            self._require(result)
        return True

    # -- periodic sweep ----------------------------------------------------------------

    def sample_pressure(self) -> None:
        """Take and ingest one sample. The sampler reports each OOM kill only once."""
        # Serialized, or a newer sample could be ingested first and discard an older OOM edge.
        with self._sample_lock:
            now = self._now()
            try:
                sample = self.sampler(now)
            except Exception as exc:
                logger.warning("hibernation pressure sampling failed: %s", type(exc).__name__)
                sample = missing_sample(now)
            # Two samples in one millisecond share a timestamp, and the second is ignored.
            # Carry its OOM edge into the next sample that is ingested.
            self._oom_pending = self._oom_pending or sample.oom_event is not False
            with self._lock:
                current = self._now()
                sample = replace(
                    sample,
                    queued_wakes=len(self._queued_wakes(current)),
                    admission_backlog=self._recent_backlog(current),
                    oom_event=self._oom_pending,
                )
                previous_ms = self._state.pressure.last_sample_ms
                self._state, _ = ingest_pressure_sample(self._state, sample)
                if self._state.pressure.last_sample_ms != previous_ms:
                    self._oom_pending = False

    def _discard_private_generations(self) -> None:
        """Exclusive, quiescent namespace only. No old route survives restart."""
        engine = self.engine
        if not isinstance(engine, LocalCheckpointEngine):
            raise RuntimeError("private checkpoint store required")
        store = engine.store
        with store.transaction():
            pending = {k: e for k, e in store.entries.items() if e.tier != Tier.L3}
            if any(e.mappings or not e.tenant or not e.attempt for e in pending.values()):
                raise RuntimeError("checkpoint ownership unresolved")
        while pending:
            leaves = pending.keys() - {e.parent for e in pending.values()}
            if not leaves:
                raise RuntimeError("checkpoint dependency cycle")
            for key in leaves:
                entry = pending.pop(key)
                handle = GenerationHandle(key, entry.tenant, entry.attempt, entry.digest)
                if entry.fenced:
                    engine.discard_fenced(handle, cgroup_empty=True)
                else:
                    engine.reap(handle)
        self._refresh_storage_stats()

    def request_sweep(self) -> None:
        # Do not block the UID/pin reaper behind sampling or storage IO.
        if self._thread is None:
            self.sweep()
        else:
            self._kick.set()

    def sweep(self) -> None:
        """Run one policy pass. Slow work is queued on the IO executor."""
        self.sample_pressure()
        self._drain_garbage()
        with self._lock:
            now = self._now()
            for s in self._sessions.values():
                rec = self._rec(s)
                if rec.state in TERMINAL_STATES:
                    if rec.unsafe_debt:
                        self._submit(s, lambda _: True)  # The job wrapper retries settlement.
                    continue
                if s.op_active or rec.state == HibernationState.WARM_READY:
                    continue
                if now >= rec.expires_at_ms:
                    self._mark_deleting(s, "ttl_expired")
                elif not s.op_waiting and now - rec.last_activity_at_ms >= self.config.idle_ttl_ms:
                    self._mark_deleting(s, "idle_expired")
                if s.deleting:
                    self._submit(s, self._expire)
                elif (
                    self.engine is not None
                    and rec.state == HibernationState.ACTIVE_EXEC
                    and not s.op_waiting
                    and now - rec.last_completed_op_at_ms >= self.config.dwell.fallback_idle_ms
                    and check_hibernation_eligibility(rec.capabilities)
                    == EligibilityDenial.ELIGIBLE
                ):
                    self._submit(s, self._fallback)
            self._plan_captures(now)
            self._plan_demotion(now)
            self._state, pruned = prune_terminal_attempts(
                self._state,
                max_retained_reaped=self.config.max_tombstones,
                include_swept_quarantined=True,
            )
            for sid in pruned:
                self._sessions.pop(sid, None)
        self._schedule_wakes()
        self.flush_events()

    def _plan_captures(self, now: int) -> None:
        """Queue only as many captures as current demand needs, longest idle first."""
        idle: list[tuple[int, str, _Session[V]]] = []
        capturing = 0
        for s in self._sessions.values():
            rec = self._rec(s)
            capturing += rec.state == HibernationState.HIBERNATING
            if rec.state == HibernationState.THINK_IDLE:
                idle.append((rec.idle_since_ms or 0, s.sid, s))
        headroom = min(self.config.wake_headroom_slots, len(self._sleepers()))
        demand = max(
            self.config.dwell.plentiful_free_active_tokens,
            len(self._queued_wakes(now)) + self._recent_backlog(now) + headroom,
        )
        wanted = demand - self._free_slots() - capturing
        for _, _, s in sorted(idle, key=lambda item: item[:2]):
            if wanted <= 0:
                break
            if self._should_capture(s, now):
                self._submit(s, self._hibernate)
                wanted -= 1

    def _plan_demotion(self, now: int) -> None:
        if self.config.nvme_tier is None or self._state.pressure.writer_leases:
            return
        for s in self._sleepers():
            rec = self._rec(s)
            if (
                rec.state == HibernationState.HIBERNATED_RAM
                and not rec.wake_pending
                and now - (rec.hibernated_at_ms or 0) >= self.config.demote_after_ms
            ):
                self._submit(s, self._demote)
                return

    def wait_idle(self, timeout_s: float = 10.0) -> bool:
        """Wait until no background job is queued or running."""
        with self._lock:
            return self._changed.wait_for(lambda: self._jobs == 0, timeout_s)

    # -- worker lifecycle --------------------------------------------------------------

    def start(self) -> None:
        """Start sweeping. Call after the worker has fenced its predecessor's jails."""
        if not self._close_lock.acquire(blocking=False):
            raise RuntimeError("hibernation controller already started or closed")
        try:
            with self._lock:
                if self._started or self._closed or self._sessions:
                    raise RuntimeError("hibernation controller already started or closed")
                self._started = True
            self._start_sweeper()
        finally:
            self._close_lock.release()

    def _start_sweeper(self) -> None:
        if self.engine is not None:
            if not self._recover_private_store:
                self.engine.reconcile()
            else:
                self._discard_private_generations()
                self._private_store_owned = True
        self.sample_pressure()
        self._thread = threading.Thread(target=self._loop, name="hibernation-sweep", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._closed:
            try:
                self.sweep()
            except Exception:
                logger.exception("hibernation sweep failed")
            # A kick only shortens the wait; the floor stops demand from spinning the loop.
            time.sleep(min(0.1, self.config.sweep_interval_s))
            self._kick.wait(self.config.sweep_interval_s)
            self._kick.clear()

    def stop_admission(self) -> None:
        """Refuse new work and release waiting requests. Safe to call before ``close``."""
        with self._lock:
            self._closed = True
            self._changed.notify_all()
        self._kick.set()

    def close(self) -> None:
        """Reap every session. Call once no request handler is running. Idempotent."""
        self.stop_admission()
        with self._close_lock:
            if self._close_done:
                return
            self._close_done = True
            if self._thread is not None and self._thread.ident is not None:
                self._thread.join()
            self._executor.shutdown(wait=True)
            for s in list(self._sessions.values()):
                with s.owner:
                    try:
                        s.deleting = True
                        self._destroy(s)
                        self._settle(s)
                    except Exception:
                        logger.exception("hibernation shutdown cleanup failed")
            self._drain_garbage()
            self.flush_events()
            if self._recover_private_store and self._private_store_owned:
                try:
                    if self._logical() or self._garbage:
                        raise RuntimeError("unresolved hibernation teardown")
                    self._discard_private_generations()
                finally:
                    self._private_store_owned = False

    # -- health ------------------------------------------------------------------------

    def _refresh_storage_stats(self, *, wait: bool = True) -> _CheckpointStats:
        """Read the ledger. ``wait=False`` returns the last stats as stale if it is busy."""
        engine = self.engine
        if not isinstance(engine, LocalCheckpointEngine):
            return _CheckpointStats()
        store = engine.store
        if not self._stats_lock.acquire(blocking=wait):
            return replace(self._storage_stats, stale=True)
        try:
            revision = store.revision
            if self._closed:
                return replace(self._storage_stats, stale=True, revision=revision)
            try:
                with store.transaction(wait=wait):
                    entries = store.entries.values()
                    live = [e for e in entries if not e.staging and not e.deleting]
                    snapshot = _CheckpointStats(
                        entries=len(live),
                        fenced_entries=sum(1 for e in live if e.fenced),
                        bytes_used=sum(e.charge * (1 + int(e.moving)) for e in entries),
                        bytes_capacity=store.limits.capacity,
                        revision=store.revision,
                    )
            except Exception:
                return replace(self._storage_stats, stale=True, revision=revision)
            self._storage_stats = snapshot
            return snapshot
        finally:
            self._stats_lock.release()

    def health(self, tier_free_bytes: dict[str, int]) -> dict[str, object]:
        """Versioned ``hibernation_v1`` wire object. Unsafe debt counts as active."""
        storage_stats = self._refresh_storage_stats(wait=False)
        with self._lock:
            now = self._now()
            state = self._state
            recs = state.attempt_records()
            decision = pressure_decision(state.pressure, now_ms=now, config=self.config.pressure)
            resident_sessions = sum(1 for r in recs if r.state in RESIDENT_STATES)
            executing_sessions = sum(
                1 for s in self._sessions.values() if s.op_active or self._rec(s).in_flight_ops > 0
            )
            hibernating_sessions = sum(1 for r in recs if r.state == HibernationState.HIBERNATING)
            hibernated_sessions = sum(1 for r in recs if r.state in HIBERNATED_STATES)
            waking_sessions = sum(1 for r in recs if r.state == HibernationState.THAWING)
            quarantined_sessions = sum(
                1 for r in recs if r.state == HibernationState.QUARANTINED and r.unsafe_debt
            )
            sample_age_ms = (
                None
                if state.pressure.last_sample_ms is None
                else max(0, now - state.pressure.last_sample_ms)
            )
            return {
                "version": HIBERNATION_WIRE_VERSION,
                "hibernation_enabled": True,
                "checkpoint_enabled": self.engine is not None,
                "worker_epoch": self.worker_epoch,
                "max_active_exec_slots": self.active_capacity,
                "active_exec_slots": self.active_capacity - state.active_tokens_free,
                "max_hibernated_session_slots": self.sleep_capacity,
                "hibernated_session_slots": self.sleep_capacity - state.sleep_tokens_free,
                "max_logical_sessions": self.max_logical,
                "logical_sessions": self._logical(),
                "resident_sessions": resident_sessions,
                "executing_sessions": executing_sessions,
                "hibernating_sessions": hibernating_sessions,
                "hibernated_sessions": hibernated_sessions,
                "waking_sessions": waking_sessions,
                "quarantined_sessions": quarantined_sessions,
                "unsafe_active_debt": state.unsafe_active_debt,
                "wake_queue_depth": len(self._queued_wakes(now)),
                "admissible_new": self._admissible(now),
                "pressure_mode": decision.mode.value,
                "pressure": {
                    "mode": decision.mode.value,
                    "hard_freeze_reasons": list(decision.hard_freeze_reasons),
                    "reasons": list(decision.reasons),
                    "ramdisk_free_pct": round(state.pressure.last_ramdisk_free_pct, 2),
                    "ramdisk_projected_used_pct": (
                        None
                        if state.pressure.last_ramdisk_projected_used_pct is None
                        else round(state.pressure.last_ramdisk_projected_used_pct, 2)
                    ),
                    "oom_latched": bool(state.pressure.oom_latched),
                    "active_writers": state.pressure.active_writers,
                    "sample_age_ms": sample_age_ms,
                },
                "checkpoint_entries": storage_stats.entries,
                "checkpoint_fenced_entries": storage_stats.fenced_entries,
                "checkpoint_bytes_used": storage_stats.bytes_used,
                "checkpoint_bytes_capacity": storage_stats.bytes_capacity,
                "checkpoint_stats_stale": storage_stats.stale,
                "tier_free_bytes": dict(tier_free_bytes),
            }
