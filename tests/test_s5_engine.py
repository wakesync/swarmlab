import asyncio
import contextlib
import errno
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from swarmlab.sandbox.checkpoint import (
    CheckpointEngine,
    FencedCapture,
    GenerationHandle,
    Image,
    LocalCheckpointEngine,
    PristineKey,
    _alive,
    _charge,
    _owner,
)
from swarmlab.sandbox.snapshot_tiers import (
    CheckpointError,
    CrossTenantAccessError,
    Entry,
    IntegrityError,
    Limits,
    PinInUseError,
    QuotaExceededError,
    SnapshotStore,
    StorageSpaceError,
    Tier,
    noop,
)

LIMIT = Limits(10**7, 10**6, 2 * 10**6, 16384, 4096)
KEY = b"k" * 32
BASE = PristineKey("kernel", "root", "repo", "sha", "boot", "agent", "fc", "cpu", "block", "shape")


def image(i: int) -> Image:
    return Image(
        bytes([i % 2]) * 4096 + b"same" * 1024,
        b"state" + str(i).encode(),
        b"disk" + i.to_bytes(4),
        i,
        i,
        "layout",
    )


def gone() -> bool:
    return True


def engine(path: Path, init: bool = True, limits: Limits = LIMIT) -> LocalCheckpointEngine:
    root = path / "store"
    cold = path / "zram"
    if init:
        root.mkdir(0o700)
        cold.mkdir(0o700)
    return LocalCheckpointEngine(
        SnapshotStore(
            root,
            limits,
            KEY,
            verify_volatile=lambda p: p == root,
            initialize=init,
            zram=cold,
            verify_zram=lambda p: p == cold,
        )
    )


def capture(
    e: CheckpointEngine, i: int = 1, parent: GenerationHandle | None = None
) -> GenerationHandle:
    return e.capture("a", "b", image(i), teardown=gone, parent=parent)


def check(e: CheckpointEngine, h: GenerationHandle, i: int = 1) -> None:
    r = e.restore(h, tenant="a", attempt="b")
    assert r.image == image(i)
    r.release()
    r.release()


def test_cycles(tmp_path: Path) -> None:
    e = engine(tmp_path)
    for start in range(1, 1001, 5):
        chain: list[GenerationHandle] = []
        for i in range(start, start + 5):
            h = capture(e, i, chain[-1] if chain else None)
            chain.append(h)
            if len(chain) == 5:
                e.demote(h, Tier.L2)
            check(e, h, i)
        assert all(not p.stat().st_mode & 0o077 for p in tmp_path.rglob("*"))
        for h in reversed(chain):
            e.reap(h)
    assert not e.store.entries


def test_owners_pins(tmp_path: Path) -> None:
    e = engine(tmp_path)
    h = capture(e)
    d = capture(e, 2, h)
    for tenant, attempt in [("a", "c"), ("b", "b")]:
        with pytest.raises(CrossTenantAccessError):
            e.restore(d, tenant=tenant, attempt=attempt)
        with pytest.raises(CrossTenantAccessError):
            e.restore(replace(d, tenant=tenant, attempt=attempt), tenant=tenant, attempt=attempt)
        with pytest.raises(CrossTenantAccessError):
            e.capture(tenant, attempt, image(3), parent=d, teardown=gone)
    r = e.restore(d, tenant="a", attempt="b", pager_factory=lambda x: x.epoch)
    assert r.pager == 2
    other = engine(tmp_path, False)
    for handle in [h, d]:
        with pytest.raises(PinInUseError):
            other.reap(handle)
    r.release()
    other.reap(d)
    other.reap(d)
    other.reap(h)


@pytest.mark.parametrize("name", ["mem", "vmstate", "work", "manifest"])
@pytest.mark.parametrize("link", [True, False])
def test_parent_integrity(tmp_path: Path, name: str, link: bool) -> None:
    e = engine(tmp_path)
    h = capture(e)
    d = capture(e, 2, h)
    path = e.store.path(h.id) / name
    if link:
        path.unlink()
        path.symlink_to(e.store.path(d.id) / name)
    else:
        data = path.read_bytes()
        path.write_bytes(bytes([data[0] ^ 1]) + data[1:])
    with pytest.raises(IntegrityError):
        check(e, d, 2)
    e.reconcile()
    assert d in e.quarantined
    assert e.store.entries[h.id].fenced


@pytest.mark.parametrize(
    "edge", ["pre-write", "mid-write", "pre-rename", "pre-commit", "post-rename"]
)
@pytest.mark.parametrize("move", [False, True])
def test_crash(tmp_path: Path, edge: str, move: bool) -> None:
    e = engine(tmp_path)
    h = capture(e)

    def crash(point: str) -> None:
        if point == edge:
            os._exit(53)

    pid = os.fork()
    if not pid:
        e.store.fault = crash
        try:
            if move:
                e.demote(h, Tier.L2)
            else:
                capture(e, 2, h)
        finally:
            os._exit(54)
    assert os.waitpid(pid, 0)[1] == 53 << 8
    e = engine(tmp_path, False)
    check(e, h)
    assert not list(tmp_path.rglob("stage-*"))
    assert sum(len(list(p.iterdir())) for p in e.store.roots.values()) == len(e.store.entries)
    committed = edge == "post-rename"
    assert (e.store.entries[h.id].tier == Tier.L2) == (move and committed)
    assert sum(x.fenced for x in e.store.entries.values()) == int(not move and committed)


def test_space_and_teardown(tmp_path: Path) -> None:
    e = engine(tmp_path)
    h = capture(e)

    def full(edge: str) -> None:
        if edge == "pre-commit":
            raise OSError(errno.ENOSPC, "full")

    e.store.fault = full
    with pytest.raises(StorageSpaceError):
        capture(e, 2, h)
    with pytest.raises(StorageSpaceError):
        e.demote(h, Tier.L2)
    e.store.fault = noop
    check(e, h)
    with pytest.raises(IntegrityError):
        e.capture("a", "b", replace(image(2), disk_epoch=1), teardown=gone)
    with pytest.raises(CheckpointError):
        e.capture("a", "b", image(2), teardown=lambda: False)
    check(e, h)
    assert sum(x.fenced for x in e.store.entries.values()) == 1
    e.store.ledger.write_bytes(b"bad")
    with pytest.raises(IntegrityError):
        engine(tmp_path, False)


@pytest.mark.parametrize(
    "limits",
    [
        replace(LIMIT, capacity=40000, scratch=100),
        replace(LIMIT, capacity=50000, scratch=12000),
        replace(LIMIT, attempt=20000),
        replace(LIMIT, tenant=20000),
        replace(LIMIT, memory=4096),
        replace(LIMIT, disk=1),
    ],
)
def test_preflight(tmp_path: Path, limits: Limits) -> None:
    e = engine(tmp_path, limits=limits)
    events: list[str] = []
    e.store.fault = events.append
    with pytest.raises(QuotaExceededError):
        capture(e)
    assert not events


def test_cache(tmp_path: Path) -> None:
    e = engine(tmp_path, limits=replace(LIMIT, capacity=125000, scratch=4096))
    base = e.publish_pristine(BASE, image(0))
    assert e.publish_pristine(BASE, image(0)) == base
    h = capture(e, 1, base)
    d = e.capture("other", "attempt", image(2), parent=base, teardown=gone)
    assert len(e.store.entries) == 3 and e.store.pins(base.id) == 2
    with pytest.raises(QuotaExceededError):
        capture(e, 3)
    check(e, h)
    e.reap(h)
    e.reap(d)
    live = capture(e)
    second = capture(e, 2)
    assert base.id in e.store.entries
    third = capture(e, 3, second)
    assert base.id not in e.store.entries
    check(e, live)
    check(e, third, 3)


def test_ready_barrier(tmp_path: Path) -> None:
    e = engine(tmp_path)
    h = capture(e)
    d = capture(e, 2, h)
    r = e.restore(d, tenant="a", attempt="b")
    for i in range(3):
        with pytest.raises(IntegrityError):
            r.require_ready(clock_ok=i != 0, reseeded=i != 1, fresh_bridge=i != 2)
    with pytest.raises(PinInUseError):
        e.demote(h, Tier.L2)
    r.release()
    e.demote(h, Tier.L2)
    check(e, d, 2)


def test_explicit_tiers(tmp_path: Path) -> None:
    with pytest.raises(IntegrityError):
        SnapshotStore(tmp_path, LIMIT, KEY, verify_volatile=lambda _: False)
    with pytest.raises(IntegrityError):
        SnapshotStore(tmp_path, LIMIT, KEY, verify_volatile=lambda _: True, zram=tmp_path)
    e = LocalCheckpointEngine(
        SnapshotStore(tmp_path, LIMIT, KEY, verify_volatile=lambda _: True, initialize=True)
    )
    h = capture(e)
    with pytest.raises(StorageSpaceError):
        e.demote(h, Tier.L2)
    check(e, h)


def test_private_load() -> None:
    from unittest.mock import Mock

    from swarmlab.sandbox.firecracker import FirecrackerInteractiveSession

    vm = object.__new__(FirecrackerInteractiveSession)
    vm.pinned_cpu = None
    api = Mock()
    vm.api = api
    vm.load_private_paused(track_dirty_pages=True)
    api.assert_called_once_with(
        "PUT",
        "/snapshot/load",
        {
            "snapshot_path": "vmstate",
            "mem_backend": {"backend_type": "File", "backend_path": "mem"},
            "vsock_override": {"uds_path": "vsock.sock"},
            "resume_vm": False,
            "track_dirty_pages": True,
        },
    )
    assert vm.restored_from_snapshot
    vm._is_alive = Mock(return_value=True)
    vm._rpc = Mock(return_value=b'{"exit_code":0,"stdout":"","stderr":"","elapsed_ms":1}')
    reseed = Mock()
    vm.reseed_entropy = reseed
    vm.ready()
    reseed.assert_called_once_with()
    vm.pinned_cpu = 0
    with pytest.raises(RuntimeError):
        vm.load_private_paused()


def test_dead_worker(tmp_path: Path) -> None:
    e = engine(tmp_path)
    h = capture(e)
    pid = os.fork()
    if not pid:
        try:
            e.restore(h, tenant="a", attempt="b")
            os._exit(0)
        finally:
            os._exit(1)
    assert os.waitpid(pid, 0)[1] == 0
    with e.store.transaction():
        assert e.store.pins(h.id) == 1
    e = engine(tmp_path, False)
    e.demote(h, Tier.L2)
    e.reap(h)


@pytest.mark.parametrize("committed", [False, True])
def test_release_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, committed: bool) -> None:
    e = engine(tmp_path)
    h = capture(e)
    r = e.restore(h, tenant="a", attempt="b")
    other = e.restore(h, tenant="a", attempt="b")
    save = e.store.save

    def fail() -> None:
        if committed:
            save()
        raise OSError(errno.ENOSPC, "full")

    with monkeypatch.context() as m:
        m.setattr(e.store, "save", fail)
        with pytest.raises(StorageSpaceError):
            r.release()
    r.release()
    assert e.store.pins(h.id) == 1
    other.release()
    e.reap(h)


def test_quarantine_restart(tmp_path: Path) -> None:
    e = engine(tmp_path)
    h = capture(e)
    d = capture(e, 2, h)
    good = e.capture("other", "b", image(1), teardown=gone)
    (e.store.path(h.id) / "mem").write_bytes(b"bad")
    for _ in range(2):
        e = engine(tmp_path, False)
        assert set(e.quarantined) == {h, d}
        e.restore(good, tenant="other", attempt="b").release()
        with pytest.raises(IntegrityError):
            check(e, d, 2)
    for item in [d, h]:
        e.discard_fenced(item, cgroup_empty=True)


def test_handoff(tmp_path: Path) -> None:
    e = engine(tmp_path, limits=replace(LIMIT, attempt=60000))
    h = capture(e)

    def corrupt() -> bool:
        k = next(k for k, v in e.store.entries.items() if v.fenced)
        (e.store.path(k) / "work").write_bytes(b"bad")
        return True

    for callback in [lambda: False, corrupt]:
        with pytest.raises(FencedCapture) as error:
            e.capture("a", "b", image(2), teardown=callback, parent=h)
        d = error.value.handle
        with pytest.raises(IntegrityError):
            check(e, d, 2)
        with pytest.raises(PinInUseError):
            e.discard_fenced(d, cgroup_empty=False)
        e.discard_fenced(d, cgroup_empty=True)

    def fail(edge: str) -> None:
        if edge == "post-rename":
            raise OSError(errno.ENOSPC, "full")

    e.store.fault = fail
    with pytest.raises(StorageSpaceError):
        capture(e, 2, h)
    e.reap(h)
    assert not e.store.entries


def test_private_limits(tmp_path: Path) -> None:
    e = engine(tmp_path, limits=replace(LIMIT, attempt=32000, tenant=32000))
    for i in range(3):
        base = e.publish_pristine(replace(BASE, commit=str(i)), image(0))
        if i < 2:
            e.capture(str(i), "b", image(1), parent=base, teardown=gone)
    h = capture(e)
    with pytest.raises(QuotaExceededError):
        capture(e, 2)
    assert sum(v.tier == Tier.L3 for v in e.store.entries.values()) == 3
    e.demote(h, Tier.L2)
    check(e, h)


def test_large_extent(tmp_path: Path) -> None:
    size = 4 << 20
    e = engine(tmp_path, limits=Limits(64 << 20, 6 << 20, 6 << 20, size, 4096))
    large = replace(image(1), memory=os.urandom(size))
    h = e.capture("a", "b", large, teardown=gone)
    for tier in (Tier.L1, Tier.L2):
        if tier == Tier.L2:
            e.demote(h, tier)
        assert (
            sum(p.stat().st_blocks * 512 for p in e.store.path(h.id).iterdir())
            <= e.store.entries[h.id].charge
        )
        r = e.restore(h, tenant="a", attempt="b")
        assert r.image == large
        r.release()


def test_parallel_io(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    e = engine(tmp_path)
    h = capture(e)
    started, finish = Event(), Event()

    def pause(edge: str) -> None:
        if edge == "mid-write":
            started.set()
            assert finish.wait(10)

    e.store.fault = pause
    with ThreadPoolExecutor(2) as pool:
        job = pool.submit(e.capture, "other", "b", image(1), teardown=gone)
        try:
            assert started.wait(5)
            pool.submit(check, e, h).result(5)
        finally:
            finish.set()
        job.result()


def test_reap_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import shutil

    e = engine(tmp_path)
    h = capture(e)
    path = e.store.path(h.id)
    e = engine(tmp_path, False, replace(LIMIT, attempt=1, memory=1))
    with pytest.raises(QuotaExceededError):
        capture(e)

    def fail(_: Path) -> None:
        raise OSError("busy")

    with monkeypatch.context() as m:
        m.setattr(shutil, "rmtree", fail)
        with pytest.raises(IntegrityError):
            e.reap(h)
    assert (path / "mem").exists()
    with pytest.raises(IntegrityError):
        check(e, h)
    e.reap(h)
    assert not path.exists()


def test_small_zram(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import shutil
    from types import SimpleNamespace

    e = engine(tmp_path)
    h = capture(e)

    def usage(_: Path) -> SimpleNamespace:
        return SimpleNamespace(total=1000000, free=400000)

    monkeypatch.setattr(shutil, "disk_usage", usage)
    e.demote(h, Tier.L2)
    check(e, h)


def test_rebase(tmp_path: Path) -> None:
    e = engine(tmp_path)
    chain = [capture(e)]
    for i in range(2, 7):
        chain.append(capture(e, i, chain[-1]))
    for h in reversed(chain[:-1]):
        e.reap(h)
    check(e, chain[-1], 6)


def test_parent_fenced_during_teardown(tmp_path: Path) -> None:
    e = engine(tmp_path)
    h = capture(e)

    def fence() -> bool:
        with e.store.transaction():
            e.store.entries[h.id].fenced = True
            e.store.save()
        return True

    with pytest.raises(FencedCapture) as error:
        e.capture("a", "b", image(2), parent=h, teardown=fence)
    assert e.store.entries[error.value.handle.id].fenced


def test_separate_filesystem(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import shutil
    from types import SimpleNamespace

    e = engine(tmp_path)
    base = e.publish_pristine(BASE, image(0))
    h = capture(e)
    root = e.store.roots[Tier.L2]
    original = Path.stat

    def stat(path: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        result = original(path, follow_symlinks=follow_symlinks)
        if path == root:
            return os.stat_result((*result[:2], result.st_dev + 1, *result[3:]))
        return result

    def usage(_: Path) -> SimpleNamespace:
        return SimpleNamespace(total=1000000, free=0)

    monkeypatch.setattr(Path, "stat", stat)
    monkeypatch.setattr(shutil, "disk_usage", usage)
    with pytest.raises(QuotaExceededError):
        e.demote(h, Tier.L2)
    assert base.id in e.store.entries


def test_p1_capture_post_teardown_blocks_concurrent_demote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    e = engine(tmp_path)
    parent = capture(e, 1)
    entered, release_gate = Event(), Event()
    original_load = e._load
    target_id = ""

    def wrapped_load(k: str, entries: dict[str, Entry], depth: int = 0) -> tuple[Image, int]:
        if target_id and k == target_id and depth == 0:
            entered.set()
            assert release_gate.wait(10)
        return original_load(k, entries, depth)

    def teardown_and_record() -> bool:
        nonlocal target_id
        with e.store.transaction():
            target_id = next(k for k, v in e.store.entries.items() if v.fenced)
        return True

    monkeypatch.setattr(e, "_load", wrapped_load)
    with ThreadPoolExecutor(2) as pool:
        cap_fut = pool.submit(
            e.capture, "a", "b", image(2), teardown=teardown_and_record, parent=parent
        )
        try:
            assert entered.wait(5)
            # Parent is pinned by post-teardown verification lease on child.
            with pytest.raises(PinInUseError):
                e.demote(parent, Tier.L2)
        finally:
            release_gate.set()
        child = cap_fut.result(10)
    check(e, child, 2)
    e.demote(parent, Tier.L2)
    check(e, child, 2)


def test_p1_concurrent_capture_demote_stress_16mib(tmp_path: Path) -> None:
    # Real two-thread race without hooks on 16 MiB images: capture(parent) vs demote(parent).
    size = 16 << 20
    e = engine(
        tmp_path,
        limits=Limits(256 << 20, 64 << 20, 64 << 20, size, 4096),
    )
    base_mem = b"\x11" * size
    delta_mem = b"\x22" * 4096 + base_mem[4096:]
    for i in range(1, 26):
        img1 = Image(base_mem, b"s1", b"d1", i * 2 - 1, i * 2 - 1, "layout")
        img2 = Image(delta_mem, b"s2", b"d2", i * 2, i * 2, "layout")
        parent = e.capture("a", "b", img1, teardown=gone)
        start = Event()

        def run_demote(h: GenerationHandle = parent, ev: Event = start) -> str:
            ev.wait(5)
            try:
                e.demote(h, Tier.L2)
                return "demoted"
            except PinInUseError:
                return "pinned"

        def run_capture(
            h: GenerationHandle = parent, img: Image = img2, ev: Event = start
        ) -> GenerationHandle:
            ev.wait(5)
            return e.capture("a", "b", img, teardown=gone, parent=h)

        with ThreadPoolExecutor(2) as pool:
            f_cap = pool.submit(run_capture)
            f_dem = pool.submit(run_demote)
            start.set()
            child = f_cap.result(30)
            outcome = f_dem.result(30)
        assert outcome in ("demoted", "pinned")
        restored = e.restore(child, tenant="a", attempt="b")
        assert restored.image == img2
        restored.release()
        e.reap(child)
        e.reap(parent)
    assert not e.store.entries


def test_p1_reconcile_survives_concurrent_parent_demote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    e = engine(tmp_path)
    parent = capture(e, 1)
    child = capture(e, 2, parent)
    # Deterministic interleaving: demote parent AFTER reconcile takes snapshot,
    # BEFORE reconcile calls _load(child, snapshot).
    demoted = False
    original_load = e._load

    def racing_load(k: str, entries: dict[str, Entry], depth: int = 0) -> tuple[Image, int]:
        nonlocal demoted
        if k == child.id and not demoted:
            demoted = True
            e.demote(parent, Tier.L2)
        return original_load(k, entries, depth)

    monkeypatch.setattr(e, "_load", racing_load)
    e.reconcile()
    assert demoted
    assert e.quarantined == ()
    assert not e.store.entries[child.id].fenced
    assert e.store.entries[parent.id].tier == Tier.L2
    check(e, child, 2)


def test_p1_reconcile_concurrent_demote_multithreaded(tmp_path: Path) -> None:
    e = engine(tmp_path)
    for i in range(1, 15):
        parent = capture(e, i * 2 - 1)
        child = capture(e, i * 2, parent)
        start = Event()

        def do_reconcile(ev: Event = start) -> None:
            ev.wait(5)
            e.reconcile()

        def do_demote(h: GenerationHandle = parent, ev: Event = start) -> None:
            ev.wait(5)
            with contextlib.suppress(PinInUseError):
                e.demote(h, Tier.L2)

        with ThreadPoolExecutor(2) as pool:
            f1 = pool.submit(do_reconcile)
            f2 = pool.submit(do_demote)
            start.set()
            f1.result(10)
            f2.result(10)
        assert e.quarantined == ()
        check(e, child, i * 2)
        e.reap(child)
        e.reap(parent)


def test_p1_capture_pins_l3_parent_against_cross_tenant_eviction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Capacity fits base + 1 capture, NOT base + 2 captures.
    e = engine(tmp_path, limits=replace(LIMIT, capacity=90000, scratch=4096))
    base = e.publish_pristine(BASE, image(0))
    entered, release_gate = Event(), Event()
    original_load = e._load

    def pause_on_base(k: str, entries: dict[str, Entry], depth: int = 0) -> tuple[Image, int]:
        if k == base.id and not entered.is_set():
            entered.set()
            assert release_gate.wait(10)
        return original_load(k, entries, depth)

    monkeypatch.setattr(e, "_load", pause_on_base)
    with ThreadPoolExecutor(2) as pool:
        cap_a = pool.submit(e.capture, "tenant_a", "att1", image(1), teardown=gone, parent=base)
        try:
            assert entered.wait(5)
            # Tenant B tries to capture a standalone generation that would evict unpinned base.
            # Because tenant A holds a read lease on base, eviction must NOT happen!
            other = e.capture("tenant_b", "att1", image(2), teardown=gone)
            assert base.id in e.store.entries
            with pytest.raises(QuotaExceededError):
                e.capture("tenant_b", "att2", image(3), teardown=gone)
            assert base.id in e.store.entries
            e.reap(other)
        finally:
            release_gate.set()
        child = cap_a.result(10)
    assert base.id in e.store.entries
    r = e.restore(child, tenant="tenant_a", attempt="att1")
    assert r.image == image(1)
    r.release()


def test_p1_demote_pins_ancestor_chain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    e = engine(tmp_path)
    parent = capture(e, 1)
    child = capture(e, 2, parent)
    entered, release_gate = Event(), Event()
    original_load = e._load

    def pause_on_child(k: str, entries: dict[str, Entry], depth: int = 0) -> tuple[Image, int]:
        if k == child.id and depth == 0 and not entered.is_set():
            entered.set()
            assert release_gate.wait(10)
        return original_load(k, entries, depth)

    monkeypatch.setattr(e, "_load", pause_on_child)
    with ThreadPoolExecutor(2) as pool:
        f_child = pool.submit(e.demote, child, Tier.L2)
        try:
            assert entered.wait(5)
            with pytest.raises(PinInUseError):
                e.demote(parent, Tier.L2)
        finally:
            release_gate.set()
        f_child.result(10)
    assert e.store.entries[child.id].tier == Tier.L2
    check(e, child, 2)


def test_p1_reconcile_completes_interrupted_l3_eviction(tmp_path: Path) -> None:
    # Crash mid-delete during automatic L3 eviction in reserve(), then restart and republish.
    limits = replace(LIMIT, capacity=90000, scratch=4096)
    e = engine(tmp_path, limits=limits)
    base = e.publish_pristine(BASE, image(0))
    live = capture(e, 1)

    def crash_on_delete(edge: str) -> None:
        if edge == "mid-delete":
            os._exit(53)

    pid = os.fork()
    if not pid:
        e.store.fault = crash_on_delete
        try:
            # This capture requires evicting unpinned `base` via reserve() -> remove().
            capture(e, 2)
        finally:
            os._exit(54)
    assert os.waitpid(pid, 0)[1] == 53 << 8
    # Before restart, base is stuck with deleting=True and directory still exists.
    with e.store.transaction():
        assert e.store.entries[base.id].deleting is True
    assert (e.store.roots[Tier.L3] / base.id).exists()
    # Restart runs reconcile(), which must complete the deletion cleanly.
    restarted = engine(tmp_path, False, limits=limits)
    assert base.id not in restarted.store.entries
    assert not (restarted.store.roots[Tier.L3] / base.id).exists()
    assert restarted.quarantined == ()
    restarted.reap(live)
    # Now PristineKey is unbricked and host capacity is fully reclaimed.
    republished = restarted.publish_pristine(BASE, image(0))
    assert republished == base
    child = capture(restarted, 1, republished)
    check(restarted, child, 1)


def test_p1_hopeless_eviction_preserves_l3_bases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Same-fs impossible capture must NOT wipe healthy unpinned L3 bases before failing.
    limits = replace(LIMIT, capacity=100000, scratch=4096, memory=131072)
    e = engine(tmp_path, limits=limits)
    b1 = e.publish_pristine(replace(BASE, commit="c1"), image(0))
    b2 = e.publish_pristine(replace(BASE, commit="c2"), image(0))
    # Impossible by host capacity (charge > 70% of 100000 even if all L3 bases evicted).
    huge = replace(image(1), memory=b"\x00" * 81920)
    with pytest.raises(QuotaExceededError):
        e.capture("a", "b", huge, teardown=gone)
    assert b1.id in e.store.entries and b2.id in e.store.entries
    assert (e.store.roots[Tier.L3] / b1.id).exists()
    assert (e.store.roots[Tier.L3] / b2.id).exists()

    # Impossible by filesystem free space even if all L3 bases evicted:
    # needed_free = charge(huge=94208? use normal capture with larger capacity=200000)
    # Here capture(e, 1) has charge=28672, scratch=4096, 20% reserve=20000 -> needed_free=52768.
    # Use a 64 KiB image (charge=86016 -> needed_free=110112 > free(0) + evictable(57344)).
    e2_root = tmp_path / "fs_short"
    e2_root.mkdir()
    e2 = engine(e2_root, limits=replace(LIMIT, capacity=200000, scratch=4096, memory=131072))
    fb1 = e2.publish_pristine(replace(BASE, commit="f1"), image(0))
    fb2 = e2.publish_pristine(replace(BASE, commit="f2"), image(0))

    # capacity=200000 -> 70%=140000 fits capture(e2, 1) (28672), but free=0 needs
    # 28672 + 4096 + 40000 = 72768 > evictable(57344)!
    def full_usage(_: Path) -> SimpleNamespace:
        return SimpleNamespace(total=200000, free=0)

    monkeypatch.setattr(shutil, "disk_usage", full_usage)
    with pytest.raises(QuotaExceededError):
        capture(e2, 1)
    assert fb1.id in e2.store.entries and fb2.id in e2.store.entries


def test_p1_separate_fs_l2_demotion_evicts_l3_only_when_feasible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Capacity=110000 -> move cap_limit = (110000 * 4 // 5) - 4096 = 83904.
    # Each small entry charges 28672.
    # With 1 L3 base (28672) + 1 L1 entry h (28672):
    # Moving h adds +28672 -> total = 86016 > 83904.
    # Evicting base reduces total to 57344 <= 83904 -> MUST SUCCEED on separate fs when L2 has space!
    limits = replace(LIMIT, capacity=110000, scratch=4096)
    e = engine(tmp_path, limits=limits)
    base = e.publish_pristine(BASE, image(0))
    h = capture(e, 1)
    l2_root = e.store.roots[Tier.L2]
    orig_stat = Path.stat

    def fake_stat(path: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        res = orig_stat(path, follow_symlinks=follow_symlinks)
        if path == l2_root:
            return os.stat_result((*res[:2], res.st_dev + 1, *res[3:]))
        return res

    def plenty_usage(_: Path) -> SimpleNamespace:
        return SimpleNamespace(total=10**8, free=10**8)

    monkeypatch.setattr(Path, "stat", fake_stat)
    monkeypatch.setattr(shutil, "disk_usage", plenty_usage)
    e.demote(h, Tier.L2)
    assert e.store.entries[h.id].tier == Tier.L2
    assert base.id not in e.store.entries
    check(e, h, 1)

    # Now test infeasible separate-fs demotion: 2 L1 entries + 1 unpinned L3 base
    # where even evicting the L3 base cannot make move fit -> base must NOT be evicted!
    # base2=28672, h1(32KiB mem)=53248, h2(16KiB mem)=36864 -> sum=118784 <= 70%*180000 (126000).
    # move cap_limit = 80%*180000 - 4096 = 139904.
    # Moving h1 needs h1+h2+moving_h1 = 53248+36864+53248 = 143360 > 139904 even without base2!
    case2_dir = tmp_path / "case2"
    case2_dir.mkdir()
    e2 = engine(case2_dir, limits=replace(LIMIT, capacity=180000, scratch=4096, memory=65536))
    l2_root2 = e2.store.roots[Tier.L2]
    base2 = e2.publish_pristine(BASE, image(0))
    h1 = e2.capture("t1", "a1", replace(image(1), memory=b"\x01" * 32768), teardown=gone)
    h2 = e2.capture("t2", "a2", replace(image(2), memory=b"\x02" * 16384), teardown=gone)
    assert base2.id in e2.store.entries

    def fake_stat2(path: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        res = orig_stat(path, follow_symlinks=follow_symlinks)
        if path == l2_root2:
            return os.stat_result((*res[:2], res.st_dev + 1, *res[3:]))
        return res

    monkeypatch.setattr(Path, "stat", fake_stat2)
    with pytest.raises(QuotaExceededError):
        e2.demote(h1, Tier.L2)
    assert base2.id in e2.store.entries
    assert h2.id in e2.store.entries


def test_p2_transient_io_errors_do_not_quarantine_and_reverify_fenced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    e = engine(tmp_path)
    h = capture(e, 1)
    d = capture(e, 2, h)

    # 1. EMFILE during reconcile() must propagate without fencing healthy generations.
    def fail_emfile(_k: str, _e: Entry) -> dict[str, bytes]:
        raise OSError(errno.EMFILE, "fds")

    with monkeypatch.context() as m:
        m.setattr(e, "_files", fail_emfile)
        with pytest.raises(OSError) as err:
            e.reconcile()
        assert err.value.errno == errno.EMFILE
    e.reconcile()
    assert e.quarantined == ()
    assert not e.store.entries[h.id].fenced and not e.store.entries[d.id].fenced
    check(e, d, 2)

    # 2. ENOSPC during reconcile() _load must raise StorageSpaceError without fencing.
    def fail_enospc(_k: str, _e: Entry) -> dict[str, bytes]:
        raise OSError(errno.ENOSPC, "full")

    with monkeypatch.context() as m:
        m.setattr(e, "_files", fail_enospc)
        with pytest.raises(StorageSpaceError):
            e.reconcile()
    e.reconcile()
    assert e.quarantined == ()
    check(e, d, 2)

    # 3. Post-teardown unfence save hitting transient ENOSPC propagates StorageSpaceError
    # (not FencedCapture/IntegrityError), and reverify_fenced recovers it once space returns.
    orig_save = e.store.save
    teardown_ran = False
    unfence_failed = False

    def flaky_save() -> None:
        nonlocal unfence_failed
        if (
            teardown_ran
            and not unfence_failed
            and any(
                not entry.fenced and k not in (h.id, d.id) for k, entry in e.store.entries.items()
            )
        ):
            unfence_failed = True
            raise OSError(errno.ENOSPC, "full")
        orig_save()

    def mark_teardown() -> bool:
        nonlocal teardown_ran
        teardown_ran = True
        return True

    with monkeypatch.context() as m:
        m.setattr(e.store, "save", flaky_save)
        with pytest.raises(StorageSpaceError) as sp_err:
            e.capture("a", "b", image(3), teardown=mark_teardown, parent=d)
        assert not isinstance(sp_err.value, IntegrityError)
    assert unfence_failed
    fenced_handles = e.fenced()
    assert len(fenced_handles) == 1
    recovered_h = fenced_handles[0]
    with pytest.raises(PinInUseError):
        e.reverify_fenced(recovered_h, cgroup_empty=False)
    assert e.reverify_fenced(recovered_h, cgroup_empty=True) == recovered_h
    # Idempotent retry
    assert e.reverify_fenced(recovered_h, cgroup_empty=True) == recovered_h
    assert e.fenced() == ()
    check(e, recovered_h, 3)

    # 4. Genuinely corrupted fenced generation cannot be unfenced via reverify_fenced.
    def corrupt_after_teardown() -> bool:
        k = next(k for k, v in e.store.entries.items() if v.fenced)
        (e.store.path(k) / "work").write_bytes(b"corrupt")
        return True

    with pytest.raises(FencedCapture) as fc_err:
        e.capture("a", "b", image(4), teardown=corrupt_after_teardown, parent=recovered_h)
    bad_h = fc_err.value.handle
    with pytest.raises(IntegrityError):
        e.reverify_fenced(bad_h, cgroup_empty=True)
    assert e.store.entries[bad_h.id].fenced is True
    e.discard_fenced(bad_h, cgroup_empty=True)


def test_p2_demote_retry_cleans_leaked_hot_copy(tmp_path: Path) -> None:
    e = engine(tmp_path)
    h = capture(e, 1)

    def fail_post_rename(edge: str) -> None:
        if edge == "post-rename":
            raise OSError(errno.ENOSPC, "full")

    e.store.fault = fail_post_rename
    with pytest.raises(StorageSpaceError):
        e.demote(h, Tier.L2)
    e.store.fault = noop
    # Tier is already L2, but stale hot/<id> was leaked before removal.
    assert e.store.entries[h.id].tier == Tier.L2
    assert (e.store.roots[Tier.L1] / h.id).exists()
    assert (e.store.roots[Tier.L2] / h.id).exists()
    # Retrying demote(h, Tier.L2) must clean up the stale hot/<id> copy.
    e.demote(h, Tier.L2)
    assert not (e.store.roots[Tier.L1] / h.id).exists()
    assert (e.store.roots[Tier.L2] / h.id).exists()
    check(e, h, 1)


def test_p2_size_scaled_ext4_slack() -> None:
    small_files = {"mem": b"x" * 8192, "vmstate": b"s", "work": b"w", "manifest": b"m"}
    small_data = 8192 + 4096 * 3
    assert _charge(small_files) == small_data + 8192

    files_4m = {"mem": b"\x00" * (4 << 20), "vmstate": b"s", "work": b"w", "manifest": b"m"}
    data_4m = (4 << 20) + 4096 * 3
    assert _charge(files_4m) - data_4m == 8192 + 4096

    files_160m = {"mem": b"\x00" * (160 << 20), "vmstate": b"s", "work": b"w", "manifest": b"m"}
    data_160m = (160 << 20) + 4096 * 3
    slack_160m = _charge(files_160m) - data_160m
    assert slack_160m >= 160 * 1024  # Easily covers 20 KiB ext4 extent-tree overhead.

    files_256m = {"mem": b"\x00" * (256 << 20), "vmstate": b"s", "work": b"w", "manifest": b"m"}
    data_256m = (256 << 20) + 4096 * 3
    slack_256m = _charge(files_256m) - data_256m
    assert slack_256m > slack_160m
    assert slack_256m >= 256 * 1024


def test_p2_failed_restore_lease_cleanup_under_enospc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    e = engine(tmp_path)
    h = capture(e, 1)
    orig_save = e.store.save
    fail_release = False

    def fail_on_release() -> None:
        if fail_release:
            raise OSError(errno.ENOSPC, "full")
        orig_save()

    def broken_pager(_: Image) -> object:
        nonlocal fail_release
        fail_release = True
        raise RuntimeError("pager init failed")

    with monkeypatch.context() as m:
        m.setattr(e.store, "save", fail_on_release)
        with pytest.raises(RuntimeError, match="pager init failed") as exc_info:
            e.restore(h, tenant="a", attempt="b", pager_factory=broken_pager)
        assert any(
            "deferred lease release" in note for note in getattr(exc_info.value, "__notes__", ())
        )
    # While ENOSPC persisted, lease stayed in ledger; now space recovered.
    with e.store.transaction():
        assert e.store.pins(h.id) == 1
    # Subsequent operations automatically drain the deferred lease without process exit!
    e.demote(h, Tier.L2)
    e.reap(h)
    assert not e.store.entries


def test_p2_zombie_pid_and_permission_error_lease_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Real unreaped zombie child process: reconcile() must release its lease!
    e = engine(tmp_path)
    h = capture(e, 1)
    r_fd, w_fd = os.pipe()
    pid = os.fork()
    if not pid:
        os.close(r_fd)
        try:
            e.restore(h, tenant="a", attempt="b")
            os.write(w_fd, b"ok")
            os.close(w_fd)
            os._exit(0)
        finally:
            os._exit(1)
    os.close(w_fd)
    try:
        assert os.read(r_fd, 2) == b"ok"
        os.close(r_fd)
        deadline = time.monotonic() + 5.0
        state = ""
        while time.monotonic() < deadline:
            state = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()[0]
            if state == "Z":
                break
            time.sleep(0.01)
        assert state == "Z"
        # Child is still unreaped (zombie); reconcile() must drop its lease.
        e2 = engine(tmp_path, False)
        e2.demote(h, Tier.L2)
        e2.reap(h)
        assert not e2.store.entries
    finally:
        os.waitpid(pid, 0)

    # 2. _alive() PermissionError handling (hidepid=1 cross-UID reuse vs conservative same-UID).
    own = _owner(os.getpid())
    orig_read_text = Path.read_text
    orig_stat = Path.stat
    my_proc = Path(f"/proc/{os.getpid()}")

    def deny_stat_read(path: Path, *args: object, **kwargs: object) -> str:
        if path == my_proc / "stat":
            raise PermissionError("hidepid")
        return orig_read_text(path, *args, **kwargs)  # type: ignore[arg-type]

    def other_uid_stat(path: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        res = orig_stat(path, follow_symlinks=follow_symlinks)
        if path == my_proc:
            return os.stat_result((*res[:4], os.geteuid() + 1, *res[5:]))
        return res

    with monkeypatch.context() as m:
        m.setattr(Path, "read_text", deny_stat_read)
        # Same UID -> fail closed (True)
        assert _alive(own) is True
        # Different UID (hidepid=1 PID reuse across UIDs) -> False
        m.setattr(Path, "stat", other_uid_stat)
        assert _alive(own) is False


def test_p2_stage_base_exception_and_post_rename_enospc_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    e = engine(tmp_path)
    h = capture(e, 1)

    # 1. KeyboardInterrupt during capture staging cleans up staging entry and stage-* dir.
    def interrupt_write(edge: str) -> None:
        if edge == "mid-write":
            raise KeyboardInterrupt("ctrl-c")

    e.store.fault = interrupt_write
    with pytest.raises(KeyboardInterrupt):
        capture(e, 2, h)
    e.store.fault = noop
    assert list(e.store.entries) == [h.id]
    assert not list(tmp_path.rglob("stage-*"))

    # 2. asyncio.CancelledError during demote cleans up moving state and cold/<id>.
    def cancel_commit(edge: str) -> None:
        if edge == "pre-commit":
            raise asyncio.CancelledError("cancelled")

    e.store.fault = cancel_commit
    with pytest.raises(asyncio.CancelledError):
        e.demote(h, Tier.L2)
    e.store.fault = noop
    assert e.store.entries[h.id].tier == Tier.L1
    assert not e.store.entries[h.id].moving
    assert not (e.store.roots[Tier.L2] / h.id).exists()

    # 3. Post-rename ENOSPC rollback under real full-fs semantics: save() fails with
    # ENOSPC until dest hot/<new_id> is freed first.
    orig_save = e.store.save
    post_rename_hit = False

    def fail_post_rename(edge: str) -> None:
        nonlocal post_rename_hit
        if edge == "post-rename":
            post_rename_hit = True
            raise OSError(errno.ENOSPC, "full")

    def full_until_dest_freed() -> None:
        if post_rename_hit:
            # Fail save() if any newly placed hot/<k> (other than h) still exists!
            for p in e.store.roots[Tier.L1].iterdir():
                if p.name != h.id:
                    raise OSError(errno.ENOSPC, "still full until dest removed")
        orig_save()

    e.store.fault = fail_post_rename
    with monkeypatch.context() as m:
        m.setattr(e.store, "save", full_until_dest_freed)
        with pytest.raises(StorageSpaceError):
            capture(e, 2, h)
    e.store.fault = noop
    assert post_rename_hit
    assert list(e.store.entries) == [h.id]
    assert [p.name for p in e.store.roots[Tier.L1].iterdir()] == [h.id]
    check(e, h, 1)
