import errno
import os
from dataclasses import replace
from pathlib import Path

import pytest

from swarmlab.sandbox.checkpoint import (
    CheckpointEngine,
    FencedCapture,
    GenerationHandle,
    Image,
    LocalCheckpointEngine,
    PristineKey,
)
from swarmlab.sandbox.snapshot_tiers import (
    CheckpointError,
    CrossTenantAccessError,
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
