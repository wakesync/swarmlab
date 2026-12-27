"""S5-B runtime wiring: controller, worker HTTP, health parsing, allocation and think hints."""

from __future__ import annotations

import io
import itertools
import json
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from http.client import HTTPMessage
from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock

import pytest

from swarmlab.cluster import hibernation as hib
from swarmlab.cluster import worker_daemon as wd
from swarmlab.cluster.hibernation import (
    GuestReadiness,
    HibernationConfig,
    HibernationController,
    HibernationRejected,
    make_host_sampler,
)
from swarmlab.cluster.live_gate import PatchGuardGate
from swarmlab.cluster.portfolio_daemon import WorkerHealthPoller
from swarmlab.cluster.registry import (
    SessionAffinity,
    SessionAffinityLost,
    SessionAffinityStore,
    WorkerRecord,
    WorkerRegistry,
    parse_hibernation_v1,
)
from swarmlab.contracts import MetricDirection, ProblemSpec, VerifierSpec
from swarmlab.core.hibernation import (
    HibernationState,
    HostPressureSample,
    SessionCapabilities,
    ThinkPhase,
    TransitionEvent,
    check_controller_invariants,
)
from swarmlab.core.portfolio import (
    HibernationCapacity,
    HillSpec,
    PoolHeadroom,
    WorkerCapability,
    allocate_portfolio,
)
from swarmlab.harness import live_agent
from swarmlab.harness.live_agent import (
    AgentLimits,
    DiffResult,
    LiveMicroVMAgent,
    LLMClientError,
    RemoteWorkerClient,
    SessionInfo,
    ThinkHinter,
    WorkerError,
)
from swarmlab.sandbox.checkpoint import (
    CheckpointEngine,
    FencedCapture,
    GenerationHandle,
    Image,
    PagerFactory,
    RestoredCheckpoint,
)
from swarmlab.sandbox.firecracker import (
    CommandResult,
    FirecrackerBackend,
    FirecrackerInteractiveSession,
    FirecrackerSnapshotPool,
    GuestTimeoutError,
    RunReceipt,
)
from swarmlab.sandbox.gpu_slot_pool import GpuSlotPool, parse_gpu_device_specs
from swarmlab.sandbox.snapshot_tiers import IntegrityError, StorageSpaceError, Tier
from test_s5_engine import engine as local_engine

TOKEN = "t" * 32
S = HibernationState
CONFIG = HibernationConfig(
    max_hibernated_session_slots=4, wake_wait_s=0.3, delete_wait_s=0.2, demote_pace_s=0.001
)


class Clock:
    def __init__(self) -> None:
        self.now = 10_000

    def __call__(self) -> int:
        return self.now


@dataclass
class FakeVM:
    """Guest whose whole state is ``log``, so a lost or replayed command is visible."""

    vm_id: str
    log: list[str] = field(default_factory=list[str])
    running: bool = True
    closed: bool = False
    mem_mib: int = 128
    work_mib: int = 32
    boot_ms: float = 1.0
    guest_cid: int = 3
    restored_from_snapshot: bool = False
    teardown_clean: bool = True

    def resident_mem_mib(self) -> int:
        return self.mem_mib

    def work_disk_allocated_mib(self) -> int:
        return self.work_mib

    def exec(self, cmd: str, cwd: str = "", timeout_s: int = 1) -> CommandResult:
        assert self.running and not self.closed
        if cmd == "timeout":
            raise GuestTimeoutError("guest timed out")
        self.log.append(cmd)
        return CommandResult(exit_code=0, stdout=",".join(self.log), stderr="", elapsed_ms=1.0)

    def git_diff(self) -> dict[str, object]:
        assert self.running and not self.closed
        return {"diff": ",".join(self.log), "changed_files": [], "base_sha": None}

    def close(self) -> None:
        self.closed = True


@dataclass
class FakeAdapter:
    """Counts jails that could still run, and lets tests fail any single step."""

    ids: Iterator[int] = field(default_factory=lambda: itertools.count(1))
    calls: list[str] = field(default_factory=list[str])
    quiet: bool = True
    cgroup_empties: bool = True
    resume_fails: bool = False
    load_error: Exception | None = None
    ready: GuestReadiness = field(default_factory=lambda: GuestReadiness(True, True, True))

    def idle_barrier(self, vm: FakeVM) -> bool:
        self.calls.append("barrier")
        return self.quiet

    def pause(self, vm: FakeVM) -> None:
        self.calls.append("pause")
        vm.running = False

    def seal(self, vm: FakeVM, epoch: int) -> Image:
        # Guest RAM has a fixed size, and the engine rejects a delta that changes it.
        memory = json.dumps(vm.log).encode().ljust(8192)
        return Image(memory, b"state", b"disk", epoch, epoch, "layout")

    def resume(self, vm: FakeVM) -> None:
        self.calls.append("resume")
        if self.resume_fails:
            raise RuntimeError("resume outcome unknown")
        vm.running = True

    def new_jail(self, template: FakeVM) -> FakeVM:
        return FakeVM(f"thaw-{next(self.ids)}", running=False)

    def load_paused(self, vm: FakeVM, image: Image) -> None:
        self.calls.append("load")
        if self.load_error is not None:
            raise self.load_error
        vm.log = json.loads(image.memory)

    def resume_ready(self, vm: FakeVM) -> GuestReadiness:
        vm.running = True
        return self.ready

    def teardown(self, vm: FakeVM) -> bool:
        self.calls.append("teardown")
        vm.running = False
        vm.closed = self.cgroup_empties
        return self.cgroup_empties


@dataclass
class FakeEngine:
    images: dict[str, Image] = field(default_factory=dict[str, Image])
    leases: dict[str, int] = field(default_factory=dict[str, int])
    demoted: list[str] = field(default_factory=list[str])
    captures: int = 0
    capture_error: Exception | None = None
    gate: threading.Event | None = None
    entered: threading.Event = field(default_factory=threading.Event)
    ids: Iterator[int] = field(default_factory=lambda: itertools.count(1))

    def capture(
        self,
        tenant: str,
        attempt: str,
        image: Image,
        *,
        teardown: Callable[[], bool],
        parent: GenerationHandle | None = None,
    ) -> GenerationHandle:
        self.captures += 1
        self.entered.set()
        if self.gate is not None:
            assert self.gate.wait(10)
        if self.capture_error is not None:
            raise self.capture_error
        handle = GenerationHandle(f"g{next(self.ids)}", tenant, attempt, "manifest")
        if teardown() is not True:
            raise FencedCapture(handle)
        self.images[handle.id] = image
        return handle

    def restore(
        self,
        handle: GenerationHandle,
        *,
        tenant: str,
        attempt: str,
        pager_factory: PagerFactory | None = None,
    ) -> RestoredCheckpoint:
        assert (tenant, attempt) == (handle.tenant, handle.attempt)
        self.leases[handle.id] = self.leases.get(handle.id, 0) + 1

        def release() -> None:
            self.leases[handle.id] -= 1

        return RestoredCheckpoint(self.images[handle.id], release)

    def demote(self, handle: GenerationHandle, target_tier: Tier) -> None:
        self.demoted.append(handle.id)

    def reap(self, handle: GenerationHandle) -> None:
        assert not self.leases.get(handle.id), "reaped a mapped checkpoint"
        self.images.pop(handle.id, None)

    def reconcile(self) -> None: ...


GOOD = HostPressureSample(
    timestamp_ms=0,
    mem_available_pct=80.0,
    mem_psi_some_avg10=0.0,
    io_psi_some_avg10=0.0,
    io_psi_full_avg10=0.0,
    ramdisk_free_pct=80.0,
    measured_io_bw_mibs=1000.0,
)


@dataclass
class Reply:
    status: int
    body: dict[str, Any]
    retry_after: str | None


class Rig:
    """A real worker daemon and HTTP server over fake VMs. Tests call ``sweep`` themselves."""

    def __init__(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        *,
        slots: int = 1,
        config: HibernationConfig | None = CONFIG,
        engine: CheckpointEngine | None = None,
        gpu_pool: GpuSlotPool | None = None,
    ) -> None:
        self.clock = Clock()
        self.verify_gate = threading.Event()
        self.verify_gate.set()
        self.adapter = FakeAdapter()
        self.fake = FakeEngine()
        self.events: list[TransitionEvent] = []
        self.sample = GOOD
        self.vms: list[FakeVM] = []
        self.turns = itertools.count(1)
        pool = FirecrackerSnapshotPool(ramdisk=tmp_path)

        def create(*_args: object, **_kwargs: object) -> FakeVM:
            self.vms.append(FakeVM(f"boot-{len(self.vms)}"))
            return self.vms[-1]

        monkeypatch.setattr(pool, "create", create)
        monkeypatch.setattr(pool, "pending_artifact_stage_mib", lambda: 0)

        def run_verify(*_args: object) -> tuple[RunReceipt, str]:
            assert self.verify_gate.wait(10)
            receipt = RunReceipt(
                run_id="r",
                node="n",
                exit_code=0,
                stdout="",
                stderr="",
                vm_wall_ms=1.0,
                total_ms=1.0,
                timed_out=False,
                network_mode="none",
                rootfs_read_only=True,
                guest_uid=1000,
                network_interfaces=0,
                firecracker_rc=0,
            )
            return receipt, "0" * 64

        monkeypatch.setattr(FirecrackerBackend, "run_verified_receipt", run_verify)
        monkeypatch.setattr(FirecrackerBackend, "pending_artifact_stage_mib", Mock(return_value=0))
        deps = None
        if config is not None:
            deps = wd.HibernationDeps(
                engine=engine or self.fake,
                adapter=cast(Any, self.adapter),
                sampler=lambda now: replace(self.sample, timestamp_ms=now),
                sink=self.events.append,
                now_ms=self.clock,
            )
        self.daemon = wd.ClusterWorkerDaemon(
            port=0,
            token=TOKEN,
            pool=pool,
            repo_root=tmp_path,
            max_sessions=slots,
            min_host_free_mem_mib=0,
            min_ramdisk_free_mib=0,
            mem_overhead_mib=0,
            hibernation_config=config,
            hibernation_deps=deps,
            gpu_pool=gpu_pool,
            hardware="cpu_firecracker" if gpu_pool is None else "gpu_h100",
        )
        # start() needs Firecracker assets. The handler and controller do not.
        self.daemon.thread.start()
        self.url = f"http://127.0.0.1:{self.daemon.port}"
        if self.daemon.hibernation is not None:
            self.daemon.hibernation.sample_pressure()

    @property
    def ctl(self) -> HibernationController[FirecrackerInteractiveSession]:
        assert self.daemon.hibernation is not None
        return self.daemon.hibernation

    def call(
        self, method: str, path: str, body: dict[str, object] | None = None, token: str = TOKEN
    ) -> Reply:
        request = urllib.request.Request(
            self.url + path,
            data=None if body is None else json.dumps(body).encode(),
            method=method,
            headers={"X-Swarmlab-Worker-Token": token},
        )
        try:
            with urllib.request.urlopen(request, timeout=15) as response:
                return Reply(response.status, json.load(response), None)
        except urllib.error.HTTPError as exc:
            return Reply(exc.code, json.load(exc), exc.headers.get("Retry-After"))

    def try_create(self, **extra: object) -> Reply:
        return self.call("POST", "/v1/sessions", {"mem_mib": 128, "work_mib": 32, **extra})

    def create(self, **extra: object) -> str:
        reply = self.try_create(**extra)
        assert reply.status == 200, reply
        return reply.body["session_id"]

    def exec(self, sid: str, cmd: str) -> Reply:
        return self.call("POST", f"/v1/sessions/{sid}/exec", {"cmd": cmd})

    def verify(self) -> Reply:
        return self.call("POST", "/v1/verify", {"verify_cmd": "true", "mem_mib": 128})

    def hold_verify(self) -> threading.Thread:
        """Occupy one physical slot with a verify until ``verify_gate`` is set."""
        self.verify_gate.clear()
        thread = threading.Thread(target=self.verify)
        thread.start()
        deadline = time.monotonic() + 5
        while self.daemon.active_verifies != 1:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        return thread

    def think(self, sid: str, phase: str, turn: int, **extra: object) -> Reply:
        view = self.ctl.session_view(sid)
        body: dict[str, object] = {
            "phase": phase,
            "turn_seq": turn,
            "lease_epoch": view["lease_epoch"] if view else 0,
            "request_id": f"{phase}-{turn}",
            "expected_wait_ms": 60_000,
            **extra,
        }
        return self.call("POST", f"/v1/sessions/{sid}/think", body)

    def state(self, sid: str) -> HibernationState:
        rec = self.ctl.state.get_attempt(sid)
        assert rec is not None
        return rec.state

    def sweep(self, advance_ms: int = 0) -> None:
        self.clock.now += advance_ms
        self.ctl.sweep()
        assert self.ctl.wait_idle()
        self.check()

    def idle(self, sid: str) -> None:
        """Hint a long think and let its grace window pass, without sweeping."""
        self.clock.now += 10
        reply = self.think(sid, "start", next(self.turns))
        assert reply.body.get("accepted") is True, reply
        rec = self.ctl.state.get_attempt(sid)
        assert rec is not None
        # An early wake doubles the grace window, so read it instead of assuming it.
        self.clock.now += rec.current_grace_ms + 500

    def hibernate(self, sid: str) -> None:
        self.idle(sid)
        self.sweep()
        assert self.state(sid) == S.HIBERNATED_RAM

    def check(self) -> None:
        assert check_controller_invariants(self.ctl.state) == []

    def close(self) -> None:
        self.adapter.cgroup_empties = True
        self.verify_gate.set()
        if self.fake.gate is not None:
            self.fake.gate.set()
        self.daemon.close()
        assert self.daemon.wait_closed(10)
        if self.daemon.hibernation is not None:
            self.check()
            assert self.ctl.state.unsafe_active_debt == 0
            assert self.ctl.state.active_tokens_free == self.ctl.active_capacity
            assert not self.fake.images and not any(self.fake.leases.values())
        assert self.daemon._admitted_sessions == 0
        assert not self.daemon.sessions
        assert self.daemon._reserved_mem_mib == self.daemon._reserved_ramdisk_mib == 0


type MakeRig = Callable[..., Rig]


@pytest.fixture
def make_rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[MakeRig]:
    rigs: list[Rig] = []

    def make(**kwargs: Any) -> Rig:
        rigs.append(Rig(tmp_path, monkeypatch, **kwargs))
        return rigs[-1]

    yield make
    # close() also asserts that every token, lease, checkpoint and reservation came back.
    for rig in rigs:
        rig.close()


# -- lifecycle over HTTP ---------------------------------------------------------------


def test_full_round_trip_through_ram_and_nvme(make_rig: MakeRig) -> None:
    rig = make_rig(config=replace(CONFIG, nvme_tier=Tier.L2, demote_after_ms=1_000))
    sid = rig.create()
    assert rig.exec(sid, "one").body["stdout"] == "one"
    first_lease = rig.ctl.session_view(sid)
    rig.hibernate(sid)
    assert not rig.daemon.sessions and rig.vms[0].closed

    rig.sweep(2_000)
    assert rig.state(sid) == S.HIBERNATED_NVME and rig.fake.demoted == ["g1"]

    reply = rig.exec(sid, "two")
    assert reply.status == 200 and reply.body["stdout"] == "one,two"
    assert first_lease is not None
    assert reply.body["hibernation"]["lease_epoch"] > cast(int, first_lease["lease_epoch"])
    assert rig.call("DELETE", f"/v1/sessions/{sid}").status == 200
    assert rig.state(sid) == S.REAPED
    assert rig.exec(sid, "three").status == 410

    path = [e.to_state for e in rig.events]
    assert [s for s, _ in itertools.groupby(path)] == [
        S.COLD,
        S.WARM_READY,
        S.ACTIVE_EXEC,
        S.THINK_IDLE,
        S.HIBERNATING,
        S.HIBERNATED_RAM,
        S.HIBERNATED_NVME,
        S.THAWING,
        S.ACTIVE_EXEC,
        S.REAPED,
    ]
    assert [e.seq for e in rig.events] == list(range(1, len(rig.events) + 1))


def test_round_trip_with_the_real_checkpoint_engine(make_rig: MakeRig, tmp_path: Path) -> None:
    engine = local_engine(tmp_path)
    rig = make_rig(engine=engine)
    sid = rig.create()
    for cmd in ("one", "two", "three"):
        assert rig.exec(sid, cmd).status == 200
        rig.hibernate(sid)
    assert rig.exec(sid, "four").body["stdout"] == "one,two,three,four"
    assert rig.call("DELETE", f"/v1/sessions/{sid}").status == 200
    rig.sweep()
    rig.sweep()
    assert engine.store.entries == {}


@pytest.mark.parametrize("flaky", [False, True])
def test_close_reaps_a_whole_delta_chain(
    make_rig: MakeRig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flaky: bool
) -> None:
    engine = local_engine(tmp_path)
    rig = make_rig(engine=engine)
    sid = rig.create()
    for cmd in ("one", "two", "three", "four"):
        assert rig.exec(sid, cmd).status == 200
        rig.hibernate(sid)
        # Parents of the live delta wait with their session. Sweeps do not retry them.
        rig.sweep(1_000)
        assert not rig.ctl._garbage
    assert len(engine.store.entries) == 4

    if flaky:
        # Every first reap fails, so close() has to finish the chain from the garbage queue.
        seen: set[str] = set()
        real_reap = engine.reap

        def reap(handle: GenerationHandle) -> None:
            if handle.id not in seen:
                seen.add(handle.id)
                raise OSError("transient")
            real_reap(handle)

        monkeypatch.setattr(engine, "reap", reap)
    rig.close()
    assert len(rig.ctl._garbage) == 0
    assert local_engine(tmp_path, init=False).store.entries == {}
    assert not list((tmp_path / "store" / "hot").iterdir())


def test_oversubscribed_sessions_share_one_slot(make_rig: MakeRig) -> None:
    rig = make_rig()
    a = rig.create()
    assert rig.exec(a, "a1").status == 200
    rig.hibernate(a)
    b = rig.create()
    assert rig.exec(b, "b1").status == 200

    # The slot is taken, so the wake is queued and the guest never sees the command.
    busy = rig.exec(a, "a2")
    assert busy.status == 429 and busy.retry_after == "1"
    health = rig.call("GET", "/v1/health").body
    assert health["hibernation_v1"]["wake_queue_depth"] == 1
    assert health["max_slots"] - health["active_slots"] == 0

    rig.idle(b)
    rig.sweep()
    assert (rig.state(a), rig.state(b)) == (S.ACTIVE_EXEC, S.HIBERNATED_RAM)
    assert rig.exec(a, "a2").body["stdout"] == "a1,a2"


def test_queued_wake_blocks_new_sessions(make_rig: MakeRig) -> None:
    rig = make_rig(slots=2)
    a, b = rig.create(), rig.create()
    rig.idle(a)
    rig.sweep()
    assert rig.state(a) == S.HIBERNATED_RAM
    # One slot is free, but it is the last wake headroom.
    refused = rig.try_create()
    assert refused.status == 429 and refused.retry_after == "1"
    assert rig.exec(a, "a1").status == 200
    assert rig.exec(b, "b1").status == 200


def test_diff_wakes_a_sleeping_session(make_rig: MakeRig) -> None:
    rig = make_rig()
    sid = rig.create()
    rig.exec(sid, "one")
    rig.hibernate(sid)
    assert rig.call("POST", f"/v1/sessions/{sid}/diff", {}).body["diff"] == "one"


def test_wakes_during_capture_coalesce(make_rig: MakeRig) -> None:
    rig = make_rig(config=replace(CONFIG, wake_wait_s=10.0))
    sid = rig.create()
    rig.exec(sid, "one")
    rig.fake.gate = threading.Event()
    rig.idle(sid)
    rig.ctl.sweep()
    assert rig.fake.entered.wait(5)
    assert rig.state(sid) == S.HIBERNATING

    replies: list[Reply] = []
    waiter = threading.Thread(target=lambda: replies.append(rig.exec(sid, "two")))
    waiter.start()
    deadline = time.monotonic() + 5
    while not cast(Any, rig.ctl.state.get_attempt(sid)).wake_pending:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    # A second operation is refused at once, and an end hint only joins the queued wake.
    busy = rig.exec(sid, "three")
    assert (busy.status, busy.body["error_code"]) == (409, "session_busy")
    assert busy.retry_after == "1"
    assert rig.think(sid, "end", 1).status == 200
    rig.fake.gate.set()
    waiter.join(10)
    assert replies[0].status == 200 and replies[0].body["stdout"] == "one,two"
    assert rig.fake.captures == 1 and rig.adapter.calls.count("load") == 1


def test_no_lock_is_held_across_capture(make_rig: MakeRig) -> None:
    rig = make_rig(slots=2, config=replace(CONFIG, wake_headroom_slots=0))
    a, b = rig.create(), rig.create()
    rig.fake.gate = threading.Event()
    rig.idle(a)
    rig.ctl.sweep()
    assert rig.fake.entered.wait(5)
    assert rig.exec(b, "b1").status == 200
    assert rig.call("GET", "/v1/health").status == 200


# -- think endpoint --------------------------------------------------------------------


def test_think_validates_authenticates_and_fences(make_rig: MakeRig) -> None:
    rig = make_rig()
    sid = rig.create()
    path = f"/v1/sessions/{sid}/think"
    assert rig.call("POST", path, {}, token="x" * 32).status == 401
    good: dict[str, object] = {
        "phase": "start",
        "turn_seq": 1,
        "lease_epoch": 0,
        "request_id": "r",
        "expected_wait_ms": 1,
    }
    for bad in (
        {"phase": "pause"},
        {"turn_seq": 0},
        {"turn_seq": "1"},
        {"turn_seq": True},
        {"expected_wait_ms": -1},
        {"request_id": "a b"},
        {"tenant": "other"},
    ):
        assert rig.call("POST", path, {**good, **bad}).status == 400, bad
    stale = rig.think(sid, "start", 1, lease_epoch=99)
    assert (stale.status, stale.body["error_code"]) == (409, "stale_epoch")
    assert stale.retry_after is None
    assert rig.call("POST", f"/v1/sessions/{'0' * 32}/think", good).status == 404
    assert rig.state(sid) == S.ACTIVE_EXEC


def test_think_is_bound_to_the_tenant(make_rig: MakeRig) -> None:
    rig = make_rig()
    sid = rig.create()
    with pytest.raises(HibernationRejected) as exc:
        rig.ctl.think(
            sid,
            tenant="other",
            phase=ThinkPhase.START,
            turn_seq=1,
            lease_epoch=0,
            request_id="r",
            expected_wait_ms=1,
        )
    assert exc.value.code == 404


def test_duplicate_and_delayed_hints(make_rig: MakeRig) -> None:
    rig = make_rig()
    sid = rig.create()
    rig.clock.now += 10
    first = rig.think(sid, "start", 5, request_id="same")
    events = len(rig.events)
    assert rig.think(sid, "start", 5, request_id="same") == first
    assert len(rig.events) == events
    assert rig.think(sid, "end", 5, request_id="same").status == 409

    rig.clock.now += 10
    assert rig.think(sid, "end", 5).body["accepted"] is True
    rig.clock.now += 10
    late = rig.think(sid, "start", 5, request_id="late")
    assert late.status == 200 and late.body["accepted"] is False
    assert rig.state(sid) == S.ACTIVE_EXEC


def test_hint_rate_limit(make_rig: MakeRig) -> None:
    rig = make_rig(config=replace(CONFIG, max_hints_per_minute=2))
    sid = rig.create()
    for turn in (1, 2):
        rig.clock.now += 10
        assert rig.think(sid, "end", turn).status == 200
    limited = rig.think(sid, "end", 3)
    assert limited.status == 429 and limited.retry_after == "1"
    rig.clock.now += 60_000
    rig.ctl.sample_pressure()
    assert rig.think(sid, "end", 3).status == 200


def test_end_hint_prewakes(make_rig: MakeRig) -> None:
    rig = make_rig()
    sid = rig.create()
    rig.hibernate(sid)
    assert rig.think(sid, "end", 1).status == 200
    assert rig.ctl.wait_idle()
    assert rig.state(sid) == S.ACTIVE_EXEC


# -- fallback, expiry and deletion -----------------------------------------------------


def test_lost_hint_fallback_needs_a_confirmed_barrier(make_rig: MakeRig) -> None:
    rig = make_rig()
    sid = rig.create()
    rig.adapter.quiet = False
    rig.sweep(6_000)
    assert rig.state(sid) == S.ACTIVE_EXEC
    rig.adapter.quiet = True
    rig.sweep(1_000)
    rig.sweep(1_000)
    assert rig.state(sid) == S.HIBERNATED_RAM


def test_ttl_reaps_a_sleeping_session(make_rig: MakeRig) -> None:
    rig = make_rig(config=replace(CONFIG, session_ttl_ms=5_000))
    sid = rig.create()
    rig.hibernate(sid)
    rig.clock.now += 5_000
    assert rig.exec(sid, "late").status == 410
    assert rig.think(sid, "end", 1).status == 410
    rig.sweep()
    assert rig.state(sid) == S.REAPED and not rig.fake.images


def test_delete_during_capture_waits_for_the_owner(make_rig: MakeRig) -> None:
    rig = make_rig()
    sid = rig.create()
    rig.fake.gate = threading.Event()
    rig.idle(sid)
    rig.ctl.sweep()
    assert rig.fake.entered.wait(5)
    pending = rig.call("DELETE", f"/v1/sessions/{sid}")
    assert pending.status == 409 and pending.retry_after == "1"
    assert rig.state(sid) == S.HIBERNATING
    rig.fake.gate.set()
    assert rig.ctl.wait_idle()
    assert rig.state(sid) == S.REAPED and not rig.fake.images
    assert rig.call("DELETE", f"/v1/sessions/{sid}").status == 410


def test_guest_timeout_loses_the_session(make_rig: MakeRig) -> None:
    rig = make_rig()
    sid = rig.create()
    assert rig.exec(sid, "timeout").status == 504
    assert rig.exec(sid, "next").status == 410
    assert rig.create()


# -- failures --------------------------------------------------------------------------


def test_stuck_sweeps_leave_io_workers_available(
    make_rig: MakeRig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rig = make_rig(slots=3, config=replace(CONFIG, io_workers=2))
    stuck = [rig.create(), rig.create()]
    healthy = rig.create()
    rig.ctl.adapter = wd.ResidentOnlyAdapter()
    drained = threading.Event()
    sweeping = threading.Event()
    retries: list[str] = []

    def reclaim(root: Path, parent: str, vm_id: str, *, timeout: float = 60.0) -> bool:
        if not sweeping.is_set():
            return False
        retries.append(vm_id)
        return drained.wait(timeout)

    monkeypatch.setattr(wd, "reclaim_vm", reclaim)
    for sid, vm in zip(stuck, rig.vms[:2], strict=True):
        vm.teardown_clean = False
        monkeypatch.setattr(vm, "cgroup_dir", tmp_path / vm.vm_id, raising=False)
        monkeypatch.setattr(vm, "cgroup_root", tmp_path, raising=False)
        monkeypatch.setattr(vm, "parent_cgroup", "test", raising=False)
        rig.ctl.delete(sid)
    assert rig.ctl.state.unsafe_active_debt == 2
    sweeping.set()
    rig.clock.now += CONFIG.idle_ttl_ms
    try:
        rig.ctl.sweep()  # Two debt retries are queued ahead of the healthy expiry.
        assert rig.ctl.wait_idle(timeout_s=2)
        assert sorted(retries) == [vm.vm_id for vm in rig.vms[:2]]
        assert rig.vms[2].closed and healthy not in rig.daemon.sessions
        assert rig.ctl.state.unsafe_active_debt == 2
    finally:
        drained.set()
    rig.sweep(1_000)
    assert rig.ctl.state.unsafe_active_debt == 0


def test_capture_failure_before_teardown_resumes_the_original(make_rig: MakeRig) -> None:
    rig = make_rig()
    sid = rig.create()
    rig.exec(sid, "one")
    rig.fake.capture_error = StorageSpaceError("pool full")
    rig.idle(sid)
    rig.sweep()
    assert rig.state(sid) == S.ACTIVE_EXEC and "resume" in rig.adapter.calls
    assert rig.exec(sid, "two").body["stdout"] == "one,two"


@pytest.mark.parametrize("failure", ["fenced", "resume"])
def test_uncertain_capture_keeps_debt_until_the_cgroup_is_empty(
    make_rig: MakeRig, failure: str
) -> None:
    rig = make_rig()
    sid = rig.create()
    rig.adapter.cgroup_empties = False
    if failure == "resume":
        rig.fake.capture_error = StorageSpaceError("pool full")
        rig.adapter.resume_fails = True
    rig.idle(sid)
    rig.sweep()
    assert rig.state(sid) == S.QUARANTINED and rig.ctl.state.unsafe_active_debt == 1
    assert rig.exec(sid, "x").status == 410
    assert rig.try_create().status == 429
    rig.sweep(1_000)
    assert rig.ctl.state.unsafe_active_debt == 1

    rig.adapter.cgroup_empties = True
    rig.sweep(1_000)
    assert rig.ctl.state.unsafe_active_debt == 0
    assert rig.create()


@pytest.mark.parametrize("published", [False, True])
def test_failed_boot_keeps_its_slot_until_the_jail_is_gone(
    make_rig: MakeRig, monkeypatch: pytest.MonkeyPatch, published: bool
) -> None:
    rig = make_rig()
    released: list[str] = []
    real_release = rig.daemon.release_resident

    def release(sid: str) -> None:
        released.append(sid)
        real_release(sid)

    def fail(*_args: object) -> None:
        raise RuntimeError("boot failed")

    monkeypatch.setattr(rig.daemon, "release_resident", release)
    rig.adapter.cgroup_empties = False
    with monkeypatch.context() as patch:
        if published:
            patch.setattr(rig.ctl, "activate", fail)
            assert rig.try_create().status == 503
        else:
            patch.setattr(rig.daemon, "_seed_guest", fail)
            patch.setattr(rig.daemon, "patch_paths", ("*",))
            seed = "diff --git a/a b/a\n--- a/a\n+++ b/a\n@@ -1 +1 @@\n-a\n+b\n"
            request = wd._Create.model_construct(mem_mib=128, work_mib=32, seed_patch=seed)
            with pytest.raises(RuntimeError, match="boot failed"):
                rig.daemon._create(request)
    # One teardown was tried, by the controller. close() was not called on the side.
    assert rig.adapter.calls == ["teardown"] and not rig.vms[0].closed
    assert rig.ctl.state.unsafe_active_debt == 1
    assert rig.verify().status == 429 and rig.try_create().status == 429
    rig.sweep(1_000)
    assert rig.verify().status == 429 and not released

    rig.adapter.cgroup_empties = True
    rig.sweep(1_000)
    rig.sweep(1_000)
    assert len(released) == 1 and rig.ctl.state.unsafe_active_debt == 0
    assert rig.daemon._admitted_sessions == 0
    assert rig.verify().status == 200
    assert rig.create()


@pytest.mark.parametrize("clean", [False, True])
def test_unclean_teardown_quarantines_the_gpu(make_rig: MakeRig, clean: bool) -> None:
    gpus = GpuSlotPool(parse_gpu_device_specs(["0"]))
    rig = make_rig(gpu_pool=gpus)
    sid = rig.create()
    rig.vms[0].teardown_clean = clean
    rig.adapter.cgroup_empties = clean
    assert rig.call("DELETE", f"/v1/sessions/{sid}").status == 200
    assert gpus.health_snapshot()["active_gpu_slots"] == int(not clean)
    # The sweep proves the cgroup is empty. That does not make the GPU clean.
    rig.adapter.cgroup_empties = True
    rig.sweep(1_000)
    health = gpus.health_snapshot()
    assert health["active_gpu_slots"] == 0
    assert health["quarantined_gpus"] == ({} if clean else {0: "VM teardown failed"})
    assert rig.try_create().status == (200 if clean else 503)


def test_verify_slots_count_against_wake_headroom(make_rig: MakeRig) -> None:
    rig = make_rig(slots=2)
    a, b = rig.create(), rig.create()
    rig.hibernate(a)
    assert rig.call("DELETE", f"/v1/sessions/{b}").status == 200

    def admissible() -> object:
        return rig.call("GET", "/v1/health").body["hibernation_v1"]["admissible_new"]

    assert admissible() == 1
    held = rig.hold_verify()
    assert admissible() == 0
    refused = rig.try_create()
    assert refused.status == 429 and refused.retry_after == "1"
    # The slot that was held back is there for the sleeper.
    assert rig.exec(a, "a1").status == 200
    rig.verify_gate.set()
    held.join(10)


def test_wake_waits_quietly_while_a_verify_holds_the_slot(
    make_rig: MakeRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = make_rig()
    sid = rig.create()
    rig.hibernate(sid)
    held = rig.hold_verify()
    before = rig.ctl.state.get_attempt(sid)
    events = len(rig.events)
    assert before is not None
    assert rig.exec(sid, "one").status == 429
    # Even if a thaw loses the race for the slot, it must not leave the sleeping state.
    with monkeypatch.context() as patch:
        patch.setattr(rig.ctl, "_foreign_slots", lambda: 0)
        assert rig.exec(sid, "one").status == 429
        assert rig.ctl.wait_idle()
    after = rig.ctl.state.get_attempt(sid)
    assert after is not None and after.wake_pending
    assert after.state_epoch == before.state_epoch
    assert S.THAWING not in [e.to_state for e in rig.events[events:]]

    rig.verify_gate.set()
    held.join(10)
    assert rig.exec(sid, "one").body["stdout"] == "one"


def _reject_reservations(
    rig: Rig, monkeypatch: pytest.MonkeyPatch, rejecting: Callable[[int], bool]
) -> list[float]:
    """Refuse host resources while ``rejecting(attempt)``. Returns the time of each attempt."""
    attempts: list[float] = []
    reserve = rig.daemon._reserve_resources

    def fake(*args: Any, **kwargs: Any) -> tuple[int, int]:
        attempts.append(time.monotonic())
        if rejecting(len(attempts)):
            raise wd._HTTPError(429, "insufficient host memory")
        return reserve(*args, **kwargs)

    monkeypatch.setattr(rig.daemon, "_reserve_resources", fake)
    return attempts


def test_refused_thaw_reservations_are_paced(
    make_rig: MakeRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = make_rig()
    sid = rig.create()
    rig.exec(sid, "one")
    rig.hibernate(sid)
    # The slot is free, but memory or ramdisk is not.
    rejecting = True
    attempts = _reject_reservations(rig, monkeypatch, lambda _n: rejecting)
    refused = rig.exec(sid, "two")
    assert refused.status == 429 and refused.retry_after == "1"
    assert rig.ctl.wait_idle()
    assert 2 <= len(attempts) <= 10
    assert rig.state(sid) == S.HIBERNATED_RAM

    rejecting = False
    assert rig.exec(sid, "two").body["stdout"] == "one,two"


def test_wake_is_fast_after_a_brief_refusal(
    make_rig: MakeRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = make_rig(config=replace(CONFIG, wake_wait_s=10.0))
    sid = rig.create()
    rig.exec(sid, "one")
    rig.hibernate(sid)
    attempts = _reject_reservations(rig, monkeypatch, lambda n: n <= 2)
    started = time.monotonic()
    assert rig.exec(sid, "two").body["stdout"] == "one,two"
    assert len(attempts) == 3
    assert time.monotonic() - started < 2


def test_a_released_session_ends_the_thaw_cooldown(
    make_rig: MakeRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Only the release can end a cooldown this long.
    monkeypatch.setattr(hib, "_THAW_RETRY_S", 60.0)
    rig = make_rig(slots=2, config=replace(CONFIG, wake_wait_s=10.0))
    a, b = rig.create(), rig.create()
    rig.exec(a, "one")
    rig.hibernate(a)
    rejecting = True
    attempts = _reject_reservations(rig, monkeypatch, lambda _n: rejecting)
    replies: list[Reply] = []
    waiter = threading.Thread(target=lambda: replies.append(rig.exec(a, "two")))
    waiter.start()
    deadline = time.monotonic() + 5
    while not attempts:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    assert rig.ctl.wait_idle()
    rejecting = False
    assert rig.call("DELETE", f"/v1/sessions/{b}").status == 200
    waiter.join(5)
    assert not waiter.is_alive()
    assert replies[0].body["stdout"] == "one,two" and len(attempts) == 2


def test_thaw_retries_only_before_resume(make_rig: MakeRig) -> None:
    rig = make_rig()
    sid = rig.create()
    rig.exec(sid, "one")
    rig.hibernate(sid)
    rig.adapter.load_error = OSError("transient")
    rig.think(sid, "end", 1)
    assert rig.ctl.wait_idle()
    assert rig.state(sid) == S.HIBERNATED_RAM
    rig.adapter.load_error = None
    assert rig.exec(sid, "two").body["stdout"] == "one,two"


@pytest.mark.parametrize("survives", [False, True])
def test_failed_readiness_never_exposes_the_guest(make_rig: MakeRig, survives: bool) -> None:
    rig = make_rig()
    sid = rig.create()
    rig.hibernate(sid)
    rig.adapter.ready = GuestReadiness(clock_ok=True, reseeded=False, fresh_bridge=True)
    rig.adapter.cgroup_empties = not survives
    assert rig.exec(sid, "x").status == 410
    assert rig.ctl.wait_idle()
    assert rig.state(sid) == S.QUARANTINED
    assert rig.ctl.state.unsafe_active_debt == int(survives)
    # A surviving jail may still map the checkpoint, so its lease must outlive it.
    assert sum(rig.fake.leases.values()) == int(survives)


def test_corrupt_checkpoint_is_not_retried(make_rig: MakeRig) -> None:
    rig = make_rig()
    sid = rig.create()
    rig.hibernate(sid)
    rig.adapter.load_error = IntegrityError("corrupt")
    assert rig.exec(sid, "x").status == 410
    assert rig.adapter.calls.count("load") == 1


def test_failing_event_sink_does_not_affect_transitions(make_rig: MakeRig) -> None:
    rig = make_rig()
    seen: list[int] = []
    broken = [True]

    def sink(event: TransitionEvent) -> None:
        if broken[0]:
            raise RuntimeError("telemetry down")
        seen.append(event.seq)

    rig.ctl._sink = sink
    sid = rig.create()
    assert rig.exec(sid, "one").status == 200
    broken[0] = False
    rig.sweep()
    assert seen and seen == list(range(seen[0], seen[0] + len(seen)))


# -- exclusions and pressure -----------------------------------------------------------


@pytest.mark.parametrize(
    "caps",
    [
        SessionCapabilities(is_witness=True),
        SessionCapabilities(has_gpu=True),
        SessionCapabilities(has_network=True),
        SessionCapabilities(has_external_drive=True),
        SessionCapabilities(quiesceable=False),
    ],
)
def test_excluded_sessions_never_sleep(caps: SessionCapabilities) -> None:
    clock, adapter, engine = Clock(), FakeAdapter(), FakeEngine()
    ctl: HibernationController[FakeVM] = HibernationController(
        CONFIG,
        active_capacity=1,
        adapter=adapter,
        host=Mock(),
        sampler=lambda now: replace(GOOD, timestamp_ms=now, admission_backlog=1),
        engine=engine,
        now_ms=clock,
    )
    ctl.sample_pressure()
    ctl.register("s", tenant="t", capabilities=caps, resident_bytes=1)
    view = ctl.activate("s", FakeVM("vm"))
    clock.now += 10
    reply = ctl.think(
        "s",
        tenant="t",
        phase=ThinkPhase.START,
        turn_seq=1,
        lease_epoch=cast(int, view["lease_epoch"]),
        request_id="r",
        expected_wait_ms=60_000,
    )
    assert reply["accepted"] is False
    for _ in range(4):
        clock.now += 6_000
        ctl.note_backlog()
        ctl.sweep()
        assert ctl.wait_idle()
    assert ctl.session_view("s") == view
    assert engine.captures == 0 and "barrier" not in adapter.calls
    ctl.close()


def test_networked_session_is_excluded_over_http(make_rig: MakeRig) -> None:
    rig = make_rig()
    sid = rig.create(bridge_gateway=True)
    rig.clock.now += 10
    assert rig.think(sid, "start", 1).body["accepted"] is False
    rig.sweep(6_000)
    assert rig.state(sid) == S.ACTIVE_EXEC and rig.fake.captures == 0


def test_witness_worker_cannot_enable_hibernation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(ValueError, match="witness"):
        wd.ClusterWorkerDaemon(
            port=0,
            token=TOKEN,
            pool=FirecrackerSnapshotPool(ramdisk=tmp_path),
            exclusive_verify=True,
            hibernation_config=CONFIG,
        )
    with pytest.raises(SystemExit):
        wd.main(["--enable-hibernation", "--exclusive-verify"])
    assert "witness" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("change", "samples", "mode", "sleeps"),
    [
        ({"io_psi_some_avg10": 6.0}, 1, "io_throttle", True),
        ({"io_psi_some_avg10": 12.0}, 1, "io_freeze", True),
        # Capture only publishes to RAM, so memory pressure must not start one.
        ({"mem_available_pct": 15.0, "mem_psi_some_avg10": 5.0}, 3, "mem_pressure", False),
        ({"stale_or_missing_psi": True}, 1, "hard_freeze", False),
        ({"oom_event": True}, 1, "hard_freeze", False),
    ],
)
def test_pressure_modes(
    make_rig: MakeRig, change: dict[str, Any], samples: int, mode: str, sleeps: bool
) -> None:
    rig = make_rig()
    sid = rig.create()
    rig.sample = replace(GOOD, **change)
    for _ in range(samples):
        rig.clock.now += 1_000
        rig.ctl.sample_pressure()
    rig.idle(sid)
    rig.sweep()
    assert (rig.state(sid) == S.HIBERNATED_RAM) is sleeps
    capacity = rig.call("GET", "/v1/health").body["hibernation_v1"]
    assert capacity["pressure_mode"] == mode
    if mode == "hard_freeze":
        assert capacity["admissible_new"] == 0
    # An existing session can always be used, whatever the pressure.
    assert rig.exec(sid, "x").status == 200


def test_pressure_recovery_has_hysteresis(make_rig: MakeRig) -> None:
    rig = make_rig()

    def mode() -> object:
        return rig.ctl.health({})["pressure_mode"]

    rig.sample = replace(GOOD, io_psi_some_avg10=12.0)
    rig.sweep(1_000)
    assert mode() == "io_freeze"
    rig.sample = GOOD
    for _ in range(5):
        rig.sweep(4_000)
    assert mode() == "io_freeze"
    for _ in range(12):
        rig.sweep(4_000)
    assert mode() == "normal"


def test_io_freeze_blocks_demotion(make_rig: MakeRig) -> None:
    rig = make_rig(config=replace(CONFIG, nvme_tier=Tier.L2, demote_after_ms=0))
    rig.sample = replace(GOOD, io_psi_some_avg10=12.0)
    sid = rig.create()
    rig.idle(sid)
    rig.sweep()
    rig.sweep(1_000)
    assert rig.state(sid) == S.HIBERNATED_RAM and not rig.fake.demoted


def test_host_sampler_reports_missing_psi(tmp_path: Path) -> None:
    (tmp_path / "meminfo").write_text("MemTotal: 1000 kB\nMemAvailable: 500 kB\n")
    (tmp_path / "vmstat").write_text("oom_kill 1\n")
    sample = make_host_sampler(tmp_path, proc_root=tmp_path)
    assert sample(1).stale_or_missing_psi
    (tmp_path / "pressure").mkdir()
    line = "some avg10=1.50 avg60=0.00 avg300=0.00 total=0\n"
    for name in ("memory", "io"):
        (tmp_path / "pressure" / name).write_text(line + line.replace("some", "full"))
    fresh = sample(2)
    assert not fresh.stale_or_missing_psi and not fresh.oom_event
    assert (fresh.mem_available_pct, fresh.io_psi_full_avg10) == (50.0, 1.5)
    (tmp_path / "vmstat").write_text("oom_kill 2\n")
    assert sample(3).oom_event


def _sampled(
    clock: Clock, sampler: Callable[[int], HostPressureSample]
) -> HibernationController[FakeVM]:
    return HibernationController(
        CONFIG,
        active_capacity=1,
        adapter=FakeAdapter(),
        host=Mock(),
        sampler=sampler,
        now_ms=clock,
    )


def test_concurrent_samples_keep_an_oom_edge() -> None:
    clock, entered, release = Clock(), threading.Event(), threading.Event()

    def sampler(now: int) -> HostPressureSample:
        first = not entered.is_set()
        entered.set()
        if first:
            assert release.wait(10)
        return replace(GOOD, timestamp_ms=now, oom_event=first)

    ctl = _sampled(clock, sampler)
    slow = threading.Thread(target=ctl.sample_pressure)
    slow.start()
    assert entered.wait(5)
    clock.now += 100
    # Unserialized, this later sample would be ingested first and the OOM one discarded.
    fast = threading.Thread(target=ctl.sample_pressure)
    fast.start()
    fast.join(0.3)
    release.set()
    slow.join(5)
    fast.join(5)
    assert ctl.state.pressure.oom_latched
    assert ctl.state.pressure.last_sample_ms == clock.now
    ctl.close()


def test_oom_edge_survives_a_shared_timestamp() -> None:
    clock, edges = Clock(), iter([False, True, False])
    ctl = _sampled(clock, lambda now: replace(GOOD, timestamp_ms=now, oom_event=next(edges)))
    ctl.sample_pressure()
    ctl.sample_pressure()  # Same millisecond, so the state machine ignores this sample.
    assert not ctl.state.pressure.oom_latched
    clock.now += 1
    ctl.sample_pressure()
    assert ctl.state.pressure.oom_latched and not ctl._oom_pending
    ctl.close()


# -- disabled by default ---------------------------------------------------------------


def test_disabled_worker_keeps_the_existing_contract(make_rig: MakeRig) -> None:
    rig = make_rig(config=None)
    assert rig.daemon.hibernation is None
    created = rig.try_create()
    assert set(created.body) == {
        "session_id",
        "node",
        "daemon_id",
        "boot_ms",
        "guest_cid",
        "restored_from_snapshot",
    }
    sid = created.body["session_id"]
    assert set(rig.exec(sid, "one").body) == {
        "exit_code",
        "stdout",
        "stderr",
        "elapsed_ms",
        "guest_uid",
    }
    assert rig.call("POST", f"/v1/sessions/{sid}/think", {}).status == 404
    health = rig.call("GET", "/v1/health").body
    assert "hibernation_v1" not in health
    assert (health["max_slots"], health["active_slots"]) == (1, 1)
    full = rig.try_create()
    assert full.status == 429 and full.retry_after is None
    assert rig.call("DELETE", f"/v1/sessions/{sid}").status == 200
    assert rig.exec(sid, "two").status == 404


def test_enabled_without_an_engine_never_oversubscribes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    daemon = wd.ClusterWorkerDaemon(
        port=0,
        token=TOKEN,
        pool=FirecrackerSnapshotPool(ramdisk=tmp_path),
        max_sessions=2,
        hibernation_config=HibernationConfig(),
    )
    try:
        assert daemon.hibernation is not None
        health = daemon.hibernation.health({})
        assert health["max_hibernated_session_slots"] == 0
        assert health["max_logical_sessions"] == 2
    finally:
        daemon.close()
        daemon.wait_closed()


# -- health parsing, registry and allocation -------------------------------------------


WIRE: dict[str, Any] = {
    "version": 1,
    "worker_epoch": 7,
    "max_active_exec_slots": 4,
    "active_exec_slots": 1,
    "max_hibernated_session_slots": 8,
    "hibernated_session_slots": 3,
    "max_logical_sessions": 12,
    "logical_sessions": 4,
    "wake_queue_depth": 0,
    "admissible_new": 3,
    "pressure_mode": "normal",
    "tier_free_bytes": {"ram_tmpfs": 1},
}


def capacity(**changes: Any) -> HibernationCapacity:
    parsed = parse_hibernation_v1({"hibernation_v1": {**WIRE, **changes}})
    assert parsed is not None
    return parsed


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [],
        {**WIRE, "version": 2},
        {**WIRE, "version": True},
        {**WIRE, "active_exec_slots": -1},
        {**WIRE, "active_exec_slots": 5},
        {**WIRE, "active_exec_slots": True},
        {**WIRE, "logical_sessions": 1.0},
        {**WIRE, "max_logical_sessions": 13},
        {**WIRE, "wake_queue_depth": 4},
        {**WIRE, "admissible_new": 1 << 40},
        {**WIRE, "pressure_mode": "fine"},
        {**WIRE, "tier_free_bytes": {"ram_tmpfs": -1}},
        {k: v for k, v in WIRE.items() if k != "admissible_new"},
    ],
)
def test_malformed_capacity_falls_back_to_legacy_slots(bad: object) -> None:
    with pytest.raises(ValueError):
        parse_hibernation_v1({"hibernation_v1": bad})
    registry = WorkerRegistry()
    registry.register(
        WorkerRecord("w", "http://w:1", "cpu", max_slots=4, hibernation=capacity()), now=0.0
    )
    poller = WorkerHealthPoller(
        registry, lambda _: {"max_slots": 4, "active_slots": 1, "hibernation_v1": bad}
    )
    assert poller.poll(now=1.0) == 1
    record = registry.get("w")
    assert record is not None and record.hibernation is None and record.free_slots == 3


def test_mixed_version_health(make_rig: MakeRig, tmp_path: Path) -> None:
    rig = make_rig(slots=2)
    registry = WorkerRegistry()
    registry.register(WorkerRecord("new", rig.url, "cpu", max_slots=2))
    poller = WorkerHealthPoller(registry, worker_token=TOKEN)
    assert poller.poll() == 1
    record = registry.get("new")
    assert record is not None and record.hibernation is not None
    assert record.hibernation.worker_epoch == rig.ctl.worker_epoch
    assert record.free_slots == 2

    saved = registry.save_snapshot(tmp_path / "registry.json")
    assert WorkerRegistry.from_snapshot(saved).get("new") == record
    # A replacement daemon must not inherit its predecessor's capacity.
    assert registry.heartbeat("new", daemon_id="other")
    replaced = registry.get("new")
    assert replaced is not None and replaced.hibernation is None


@pytest.mark.parametrize(
    ("changes", "free"),
    [
        ({}, 2),  # Three open slots, one held back for wakes.
        ({"hibernated_session_slots": 0}, 3),
        ({"wake_queue_depth": 2}, 1),
        ({"wake_queue_depth": 3}, 0),
        ({"logical_sessions": 11}, 1),
        ({"logical_sessions": 12}, 0),
        ({"admissible_new": 0}, 0),
        ({"pressure_mode": "hard_freeze"}, 0),
    ],
)
def test_allocation_checks_active_and_logical_room(changes: dict[str, Any], free: int) -> None:
    worker = WorkerCapability("w", "cpu", frozenset(), 4, 1, hibernation=capacity(**changes))
    hill = HillSpec("h", "p", "cpu", max_slots=8)
    plan = allocate_portfolio([hill], [worker], PoolHeadroom(8, 8))
    assert plan.total_allocated == worker.free_slots == free


def test_tracked_rollouts_are_not_double_counted() -> None:
    legacy = WorkerCapability("w", "cpu", frozenset(), 4, 1)
    assert legacy.with_tracked(3).active_slots == 3
    assert legacy.with_tracked(9).active_slots == 4
    worker = replace(legacy, hibernation=capacity())
    # All four are already in the worker's logical count, three of them asleep.
    assert worker.with_tracked(4) == worker
    # The fifth was dispatched after the last poll and takes a slot of its own.
    assert worker.with_tracked(5).free_slots == worker.free_slots - 1


# -- session affinity ------------------------------------------------------------------


def _affinity(**changes: Any) -> SessionAffinity:
    base = SessionAffinity("attempt", "session", "w", 7, 1, 100.0, "op-1")
    return replace(base, **changes)


def _registry(epoch: int = 7) -> WorkerRegistry:
    registry = WorkerRegistry()
    registry.register(
        WorkerRecord("w", "http://w:1", "cpu", hibernation=capacity(worker_epoch=epoch)), now=0.0
    )
    return registry


def test_affinity_survives_restart_and_resolves_registered_urls(tmp_path: Path) -> None:
    path = tmp_path / "affinity.json"
    registry = _registry()
    SessionAffinityStore(registry, path).bind(_affinity(), now=1.0)
    store = SessionAffinityStore(registry, path)
    assert store.resolve("attempt", "session", now=2.0) == (_affinity(), "http://w:1")

    store.bind(_affinity(lease_epoch=2), now=3.0)
    with pytest.raises(ValueError, match="stale lease_epoch"):
        store.bind(_affinity(), now=4.0)
    with pytest.raises(ValueError, match="stale worker_epoch"):
        store.bind(_affinity(worker_epoch=6), now=4.0)
    with pytest.raises(SessionAffinityLost):
        store.resolve("attempt", "session", now=100.0)
    with pytest.raises(SessionAffinityLost):
        SessionAffinityStore(_registry(epoch=8), path).resolve("attempt", "session", now=4.0)
    with pytest.raises(SessionAffinityLost):
        SessionAffinityStore(WorkerRegistry(), path).resolve("attempt", "session", now=4.0)
    assert store.release("attempt", "session") and not store.release("attempt", "session")


def test_affinity_update_cannot_open_an_early_takeover(tmp_path: Path) -> None:
    registry = _registry()
    registry.register(
        WorkerRecord("b", "http://b:1", "cpu", hibernation=capacity(worker_epoch=9)), now=0.0
    )
    store = SessionAffinityStore(registry, tmp_path / "affinity.json")
    other = _affinity(worker_id="b", worker_epoch=9, expires_at_s=200.0)
    store.bind(_affinity(), now=1.0)
    with pytest.raises(ValueError, match="already expired"):
        store.bind(_affinity(expires_at_s=2.0), now=3.0)
    for lease_epoch in (1, 2):
        with pytest.raises(ValueError, match="shorten"):
            store.bind(_affinity(expires_at_s=4.5, lease_epoch=lease_epoch), now=3.0)
    for now in (4.0, 5.0, 99.0):
        with pytest.raises(ValueError, match="still owned"):
            store.bind(other, now=now)
        assert store.resolve("attempt", "session", now=now)[0] == _affinity()
    store.bind(other, now=100.0)
    assert store.resolve("attempt", "session", now=101.0)[0] == other


def test_affinity_never_rolls_back_a_committed_op(tmp_path: Path) -> None:
    store = SessionAffinityStore(_registry(), tmp_path / "affinity.json")
    store.bind(_affinity(last_committed_op=None), now=1.0)
    latest = _affinity(last_committed_op="op-2", op_seq=2)
    store.bind(latest, now=2.0)
    store.bind(latest, now=2.0)
    for stale in (
        {"last_committed_op": "op-1", "op_seq": 1},
        {"last_committed_op": "op-x", "op_seq": 2},
        {"last_committed_op": None, "op_seq": 0},
        {"last_committed_op": "op-1", "op_seq": 1, "expires_at_s": 150.0},
    ):
        with pytest.raises(ValueError, match="roll back"):
            store.bind(_affinity(**stale), now=3.0)
    renewed = _affinity(last_committed_op="op-3", op_seq=3, expires_at_s=150.0)
    store.bind(renewed, now=3.0)
    assert store.resolve("attempt", "session", now=4.0)[0] == renewed


def test_affinity_never_accepts_a_url(tmp_path: Path) -> None:
    path = tmp_path / "affinity.json"
    store = SessionAffinityStore(_registry(), path)
    with pytest.raises(ValueError, match="not registered"):
        store.bind(_affinity(worker_id="http://evil:1"), now=1.0)
    store.bind(_affinity(), now=1.0)
    data = json.loads(path.read_text())
    data["affinities"][0]["url"] = "http://evil:1"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="unknown fields"):
        SessionAffinityStore(_registry(), path)


# -- live agent hints ------------------------------------------------------------------


def _episode(tmp_path: Path, worker: Mock, llm: Mock) -> live_agent.LiveRunOutcome:
    worker.create_session.return_value = SessionInfo("s", "n", "d", 3, 1.0, False)
    worker.diff.return_value = DiffResult("", (), None)
    problem = ProblemSpec(
        problem_id="toy",
        title="toy",
        description="toy",
        repo_url="/srv/toy",
        base_sha="a" * 40,
        allowed_paths=("a.txt",),
        verifier=VerifierSpec(
            command=("true",), metric_key="score", direction=MetricDirection.MAXIMIZE
        ),
    )
    return LiveMicroVMAgent(
        problem=problem,
        llm=llm,
        worker=worker,
        witness=Mock(spec=RemoteWorkerClient),
        gate=PatchGuardGate(),
        ledger_root=tmp_path / "ledger",
        limits=AgentLimits(max_turns=2),
    ).run()


@pytest.mark.parametrize("error", [None, WorkerError("busy", 429), RuntimeError("bug")])
def test_agent_hints_around_the_model_call(tmp_path: Path, error: Exception | None) -> None:
    sent: list[tuple[str, int]] = []
    drained = threading.Event()

    def think(_sid: str, *, phase: str, turn_seq: int, expected_wait_ms: int) -> None:
        sent.append((phase, turn_seq))
        if phase == "end":
            drained.set()
        if error is not None:
            raise error

    worker, llm = Mock(spec=RemoteWorkerClient), Mock()
    worker.supports_think_hints.return_value = True
    worker.think.side_effect = think

    def fail(*_args: object, **_kwargs: object) -> None:
        deadline = time.monotonic() + 5
        while not sent and time.monotonic() < deadline:
            time.sleep(0.005)
        raise LLMClientError("model down")

    llm.complete.side_effect = fail
    outcome = _episode(tmp_path, worker, llm)
    assert (outcome.status, outcome.error) == ("llm_error", "model down")
    assert sent[0] == ("start", 1)
    assert set(sent) <= {("start", 1), ("end", 1)}
    worker.delete_session.assert_called_once_with("s")


@pytest.mark.parametrize("supports", [False, Mock(), RuntimeError("probe failed")])
def test_agent_sends_no_hints_without_opt_in(tmp_path: Path, supports: object) -> None:
    worker, llm = Mock(spec=RemoteWorkerClient), Mock()
    worker.supports_think_hints.side_effect = [supports]
    llm.complete.side_effect = LLMClientError("model down")
    assert _episode(tmp_path, worker, llm).status == "llm_error"
    worker.think.assert_not_called()


def test_slow_hints_never_block_the_agent() -> None:
    release = threading.Event()
    hinter = ThinkHinter(lambda *_a, **_k: release.wait(10), "s")
    started = time.monotonic()
    for turn in range(1, 50):
        hinter.start(turn)
        hinter.end(turn)
    hinter.close()
    assert time.monotonic() - started < 1.0
    release.set()
    hinter._thread.join(5)
    assert not hinter._thread.is_alive()


@pytest.mark.parametrize("fails", [False, True])
def test_close_still_sends_a_queued_end_hint(fails: bool) -> None:
    entered, release = threading.Event(), threading.Event()
    sent: list[tuple[str, int]] = []

    def send(_sid: str, *, phase: str, turn_seq: int, expected_wait_ms: int) -> None:
        sent.append((phase, turn_seq))
        entered.set()
        assert release.wait(10)
        if fails:
            raise RuntimeError("worker down")

    hinter = ThinkHinter(send, "s")
    hinter.start(1)
    assert entered.wait(5)
    hinter.end(1)
    started = time.monotonic()
    hinter.close()
    assert time.monotonic() - started < 1.0
    hinter.start(2)  # Refused after close.
    release.set()
    hinter._thread.join(5)
    assert not hinter._thread.is_alive()
    assert sent == [("start", 1), ("end", 1)]


def test_the_latest_end_hint_outlives_stale_starts() -> None:
    entered, release = threading.Event(), threading.Event()
    sent: list[tuple[str, int]] = []

    def send(_sid: str, *, phase: str, turn_seq: int, expected_wait_ms: int) -> None:
        sent.append((phase, turn_seq))
        entered.set()
        assert release.wait(10)

    hinter = ThinkHinter(send, "s")
    hinter.start(1)
    assert entered.wait(5)
    for turn in range(1, 20):
        hinter.end(turn)
        hinter.start(turn + 1)
        assert len(hinter._pending) <= 2
    hinter.end(20)
    hinter.close()
    release.set()
    hinter._thread.join(5)
    assert sent == [("start", 1), ("end", 20)]


class FakeTransport:
    """Answers client requests in order. Each reply is ``(status, body, retry_after)``."""

    def __init__(self, *replies: tuple[int, dict[str, object], str | None]) -> None:
        self.replies = list(replies)
        self.bodies: list[bytes] = []

    def open(self, request: urllib.request.Request, timeout: float) -> io.BytesIO:
        self.bodies.append(cast(bytes, request.data))
        status, body, retry_after = self.replies.pop(0)
        raw = io.BytesIO(json.dumps(body).encode())
        if status == 200:
            return raw
        headers = HTTPMessage()
        if retry_after is not None:
            headers["Retry-After"] = retry_after
        raise urllib.error.HTTPError(request.full_url, status, "", headers, raw)


EXEC_OK: dict[str, object] = {"exit_code": 0, "stdout": "ok", "stderr": "", "elapsed_ms": 1.0}


def _client(transport: FakeTransport) -> RemoteWorkerClient:
    client = RemoteWorkerClient("http://w:1")
    cast(Any, client)._opener = transport
    return client


def test_client_retries_a_busy_session(monkeypatch: pytest.MonkeyPatch) -> None:
    delays: list[float] = []
    monkeypatch.setattr(live_agent.time, "sleep", delays.append)
    busy: dict[str, object] = {"error": "session busy", "error_code": "session_busy"}
    transport = FakeTransport((409, busy, "2"), (200, EXEC_OK, None))
    assert _client(transport).exec("s", "cmd").stdout == "ok"
    assert delays == [2]
    assert len(transport.bodies) == 2 and transport.bodies[0] == transport.bodies[1]


@pytest.mark.parametrize(
    ("body", "retry_after"),
    [
        ({"error": "stale epoch", "error_code": "stale_epoch"}, None),
        ({"error": "stale epoch", "error_code": "stale_epoch"}, "1"),
        ({"error": "session busy", "error_code": "session_busy"}, None),
        ({"error": "session busy"}, "1"),
    ],
)
def test_client_never_retries_other_conflicts(
    monkeypatch: pytest.MonkeyPatch, body: dict[str, object], retry_after: str | None
) -> None:
    monkeypatch.setattr(live_agent.time, "sleep", Mock(side_effect=AssertionError("slept")))
    transport = FakeTransport((409, body, retry_after))
    with pytest.raises(WorkerError) as exc:
        _client(transport).exec("s", "cmd")
    assert exc.value.status == 409 and exc.value.error_code == body.get("error_code")
    assert len(transport.bodies) == 1


def test_late_replies_cannot_rewind_or_revive_a_lease(monkeypatch: pytest.MonkeyPatch) -> None:
    client = RemoteWorkerClient("http://w:1")
    client._note_lease("s", {"lease_epoch": 1}, created=True)
    in_think, release = threading.Event(), threading.Event()
    sent: list[object] = []

    def request(
        method: str, path: str, payload: dict[str, object] | None = None, **_kwargs: object
    ) -> dict[str, object]:
        if path.endswith("/think"):
            assert payload is not None
            sent.append(payload["lease_epoch"])
            in_think.set()
            assert release.wait(10)
            return {"lease_epoch": 1}
        if path.endswith("/exec"):
            return {**EXEC_OK, "hibernation": {"lease_epoch": 5}}
        return {"ok": True}

    monkeypatch.setattr(client, "_request", request)

    def think_during(action: Callable[[], object]) -> None:
        in_think.clear()
        release.clear()
        hint = threading.Thread(target=lambda: client.think("s", phase="end", turn_seq=1))
        hint.start()
        assert in_think.wait(5)
        action()
        release.set()
        hint.join(5)
        assert not hint.is_alive()

    think_during(lambda: client.exec("s", "cmd"))
    assert client._leases == {"s": 5}
    think_during(lambda: client.delete_session("s"))
    assert sent == [1, 5]
    assert not client.supports_think_hints("s") and client._leases == {}


def test_client_hints_and_wake_retry_against_a_worker(
    make_rig: MakeRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = make_rig()
    client = RemoteWorkerClient(rig.url, token=TOKEN)
    shape = live_agent.VMShape(mem_mib=128, work_mib=32)
    a = client.create_session(None, None, shape).session_id
    assert client.supports_think_hints(a) and not client.supports_think_hints("other")
    client.exec(a, "a1")
    rig.clock.now += 10
    client.think(a, phase="start", turn_seq=1, expected_wait_ms=60_000)
    rig.sweep(1_500)
    assert rig.state(a) == S.HIBERNATED_RAM
    b = client.create_session(None, None, shape).session_id

    def free_the_slot(_delay: float) -> None:
        client.delete_session(b)

    monkeypatch.setattr(live_agent.time, "sleep", free_the_slot)
    # The first try is queued with 429. The retry runs the command exactly once.
    assert client.exec(a, "a2").stdout == "a1,a2"
    monkeypatch.undo()


def test_client_ignores_workers_without_hibernation(make_rig: MakeRig) -> None:
    rig = make_rig(config=None)
    client = RemoteWorkerClient(rig.url, token=TOKEN)
    shape = live_agent.VMShape(mem_mib=128, work_mib=32)
    sid = client.create_session(None, None, shape).session_id
    assert not client.supports_think_hints(sid)
    with pytest.raises(WorkerError) as exc:
        client.create_session(None, None, shape)
    assert exc.value.status == 429 and exc.value.retry_after_s is None
