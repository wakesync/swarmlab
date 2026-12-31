"""T1-04: offline worker boundary, real ledger, forced crash and capacity guards."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from swarmlab.cluster import hibernation as hib
from swarmlab.cluster import worker_daemon as wd
from swarmlab.cluster.registry import parse_hibernation_v1
from swarmlab.core import hibernation as core
from swarmlab.core.witness_pool import Pool
from swarmlab.sandbox.checkpoint import (
    GenerationHandle,
    LocalCheckpointEngine,
    RestoredCheckpoint,
)
from swarmlab.sandbox.firecracker import FirecrackerSnapshotPool
from swarmlab.sandbox.hibernation_adapter import FirecrackerHibernationAdapter, Manifest
from test_s5_engine import image
from test_s5_runtime_wiring import CONFIG, GOOD, TOKEN, FakeVM, Rig


@pytest.fixture
def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Rig]:
    worker = Rig(
        tmp_path,
        monkeypatch,
        slots=2,
        config=replace(CONFIG, max_logical_sessions=2, wake_headroom_slots=0),
    )
    try:
        yield worker
    finally:
        worker.close()


def health(rig: Rig) -> dict[str, Any]:
    body = rig.call("GET", "/v1/health").body
    assert body["hibernation_enabled"] and parse_hibernation_v1(body)
    return body["hibernation_v1"]


def test_sleep_does_not_free_logical_admission(rig: Rig) -> None:
    first, second = rig.create(), rig.create()
    assert health(rig)["resident_sessions"] == 2
    rig.hibernate(first)
    h = health(rig)
    assert h["hibernated_sessions"] == 1 and h["active_exec_slots"] == 1
    assert h["logical_sessions"] == h["max_logical_sessions"] == 2 and not h["admissible_new"]
    assert rig.try_create().status == 429 and len(rig.vms) == 2
    rig.ctl.delete(second)
    assert rig.create()


def test_lost_cgroup_holds_logical_and_active_until_sweep(rig: Rig) -> None:
    sid, other = rig.create(), rig.create()
    rig.hibernate(other)
    rig.adapter.cgroup_empties = False
    rig.ctl.delete(sid)
    rig.daemon._reap_once()
    assert rig.ctl.wait_idle()
    h = health(rig)
    assert h["logical_sessions"] == 2 and h["quarantined_sessions"] == h["active_exec_slots"] == 1
    assert rig.try_create().status == 429 and rig.daemon._admitted_sessions == 1
    rig.adapter.cgroup_empties = True
    rig.daemon._reap_once()
    assert rig.ctl.wait_idle() and not rig.daemon._admitted_sessions
    assert health(rig)["logical_sessions"] == 1 and rig.create()


def test_delete_during_capture_never_releases_early(rig: Rig) -> None:
    sid = rig.create()
    rig.create()
    rig.fake.gate = threading.Event()
    rig.idle(sid)
    rig.daemon._reap_once()
    assert rig.fake.entered.wait(5)
    h = health(rig)
    assert h["hibernating_sessions"] == 1 and h["active_exec_slots"] == 2
    assert rig.daemon._admitted_sessions == 2
    assert rig.call("DELETE", f"/v1/sessions/{sid}").status == 409
    rig.fake.gate.set()
    assert rig.ctl.wait_idle() and not rig.fake.images
    assert rig.exec(sid, "never").status == 410 and health(rig)["logical_sessions"] == 1


def test_duplicate_wake_and_stale_lease_cannot_allocate(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = rig.create()
    rig.create()
    rig.hibernate(sid)
    entered, release = threading.Event(), threading.Event()

    def ready(vm: object) -> wd.GuestReadiness:
        entered.set()
        assert release.wait(5)
        return wd.GuestReadiness(True, True, True)

    monkeypatch.setattr(rig.adapter, "resume_ready", ready)
    try:
        assert rig.think(sid, "end", 1).status == 200 and entered.wait(5)
        assert rig.think(sid, "end", 1).status == 200
        h = health(rig)
        assert h["waking_sessions"] == 1 and h["logical_sessions"] == 2 and h["admissible_new"] == 0
        assert rig.adapter.calls.count("load") == 1 and len(rig.daemon._thaws) == 1
    finally:
        release.set()
    assert rig.ctl.wait_idle()
    assert rig.think(sid, "start", 2, lease_epoch=1).status == 409
    assert health(rig)["resident_sessions"] == 2


def test_stale_generation_never_launches(rig: Rig) -> None:
    sid = rig.create()
    rig.create()
    rig.hibernate(sid)
    key = next(iter(rig.fake.images))
    rig.fake.images[key] = replace(rig.fake.images[key], epoch=42, disk_epoch=42)
    assert rig.exec(sid, "never").status == 410
    assert "load" not in rig.adapter.calls


@pytest.mark.parametrize(
    "flags",
    [
        ["--checkpoint-required"],
        ["--checkpoint-root", "/no"],
        ["--sleep-slots", "1"],
        ["--exclusive-verify"],
        ["--logical-limit", "5"],
        ["--logical-limit", "3"],
    ],
)
def test_cli_no_implicit_checkpoint_fallback(flags: list[str]) -> None:
    with pytest.raises(SystemExit) as err:
        wd.main(["--enable-hibernation", *flags])
    assert err.value.code == 2


def runtime(root: Path) -> wd.HibernationRuntimeConfig:
    artifact = root / "build"
    artifact.write_bytes(b"build")
    artifact.chmod(0o755)
    digest = hashlib.sha256(b"build").hexdigest()
    manifest = Manifest(digest, digest, digest, "1.18", "agent", "a" * 64)
    path = root / "manifest"
    path.write_text(json.dumps(asdict(manifest)))
    path.chmod(0o600)
    store = root / "checkpoints"
    store.mkdir(0o700)
    return wd.HibernationRuntimeConfig(
        store,
        wd.load_hibernation_manifest(path),
        2,
        logical_limit=2,
        sampler=lambda now: replace(GOOD, timestamp_ms=now),
        guest_capability_check=lambda _pool, _manifest: True,
    )


def worker(
    cfg: wd.HibernationRuntimeConfig, *, token: str = TOKEN, **kwargs: Any
) -> wd.ClusterWorkerDaemon:
    root = cfg.checkpoint_root.parent
    artifact = root / "build"
    pool = FirecrackerSnapshotPool(
        ramdisk=root,
        kernel_path=artifact,
        rootfs_path=artifact,
        firecracker_bin=artifact,
        jailer_bin=artifact,
        cgroup_root=root / "cg",
        lock_dir=root / "locks",
    )
    parent = pool.cgroup_root / pool.parent_cgroup
    parent.mkdir(parents=True, exist_ok=True)
    (parent / "cgroup.events").write_text("populated 0\n")
    kwargs.setdefault("max_sessions", 2)
    return wd.ClusterWorkerDaemon(port=0, token=token, pool=pool, hibernation_runtime=cfg, **kwargs)


@pytest.mark.parametrize(
    "fault", ["helper", "layout", "tmpfs", "pressure", "permissions", "launcher", "cgroup"]
)
def test_factory_fails_before_serving(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    cfg = runtime(tmp_path)
    monkeypatch.setattr(wd, "is_memory_backed_fs", Mock(return_value=fault != "tmpfs"))
    if fault == "helper":
        cfg = replace(cfg, manifest=replace(cfg.manifest, privileged_reseed_helper=None))
    if fault == "layout":
        cfg = replace(cfg, manifest=replace(cfg.manifest, kernel="0" * 64))
    if fault == "pressure":
        cfg = replace(cfg, sampler=Mock(side_effect=OSError))
    if fault == "permissions":
        cfg.checkpoint_root.chmod(0o755)
    daemon = worker(cfg)
    if fault == "launcher":
        daemon.pool.jailer = None
    if fault == "cgroup":
        (daemon.pool.cgroup_root / daemon.pool.parent_cgroup / "cgroup.events").unlink()
    try:
        with pytest.raises((ValueError, RuntimeError)):
            daemon.start()
        assert not daemon.thread.is_alive()
    finally:
        daemon.close()


def test_thin_and_witness_refused(tmp_path: Path) -> None:
    cfg = runtime(tmp_path)
    with pytest.raises(ValueError, match="thin"):
        worker(cfg, thin_config=(Mock(), 1))
    with pytest.raises(ValueError, match="witness"):
        worker(cfg, exclusive_verify=True)


@pytest.mark.parametrize("edge", ["capture", "restore"])
def test_killed_worker_reaps_private_generations_after_fencing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, edge: str
) -> None:
    cfg = runtime(tmp_path)
    monkeypatch.setattr(wd, "is_memory_backed_fs", Mock(return_value=True))
    pid = os.fork()
    if not pid:
        try:
            daemon = worker(cfg)
            daemon.start()
            assert daemon.hibernation
            engine = daemon.hibernation.engine
            assert isinstance(engine, LocalCheckpointEngine)

            def crash() -> bool:
                os.kill(os.getpid(), signal.SIGKILL)
                return False

            handle = engine.capture(
                "tenant", "session", image(1), teardown=crash if edge == "capture" else lambda: True
            )
            engine.restore(handle, tenant="tenant", attempt="session")
            crash()
        finally:
            os._exit(3)
    assert os.waitpid(pid, 0)[1] == signal.SIGKILL
    assert list((cfg.checkpoint_root / "hot").iterdir())
    # A token rotated while store files persist must not lock out recovery.
    replacement = worker(cfg, token="r" * 40)
    try:
        replacement.start()
        ctl = replacement.hibernation
        assert ctl and isinstance(ctl.adapter, FirecrackerHibernationAdapter)
        assert isinstance(ctl.engine, LocalCheckpointEngine) and not ctl.engine.store.entries
        assert not list((cfg.checkpoint_root / "hot").iterdir())
        ctl.engine.capture("tenant", "new", image(2), teardown=lambda: True)
        h = replacement._health()["hibernation_v1"]
        assert isinstance(h, dict) and h["checkpoint_bytes_used"] > 0
        assert str(tmp_path) not in json.dumps(h) and TOKEN not in json.dumps(h)
    finally:
        replacement.close()
        assert replacement.wait_closed(5)
    assert not list((cfg.checkpoint_root / "hot").iterdir())


def test_logical_cap_never_below_active(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="logical"):
        core.make_controller(active_capacity=2, sleep_capacity=2, logical_capacity=1)
    state = core.make_controller(active_capacity=2, sleep_capacity=2, logical_capacity=2)
    assert not core.check_controller_invariants(state)
    assert core.check_controller_invariants(replace(state, logical_capacity=1))
    cfg = runtime(tmp_path)
    with pytest.raises(ValueError, match="logical_limit"):
        worker(cfg, max_sessions=3)
    base = wd.HibernationConfig(max_logical_sessions=2)
    with pytest.raises(ValueError, match="logical_limit"):
        worker(replace(cfg, logical_limit=None, base_config=base), max_sessions=3)
    with pytest.raises(ValueError, match="below active"):
        wd.ClusterWorkerDaemon(
            port=0,
            token=TOKEN,
            pool=FirecrackerSnapshotPool(ramdisk=tmp_path),
            max_sessions=3,
            hibernation_config=base,
        )


def test_store_key_is_random_private_and_outside_the_store(tmp_path: Path) -> None:
    root = tmp_path / "checkpoints"
    root.mkdir(0o700)
    key = wd._checkpoint_store_key(root, store_empty=True)
    path = tmp_path / ".checkpoints.key"
    assert len(key) == 32 and path.read_bytes() == key and path.stat().st_mode & 0o777 == 0o600
    assert not list(root.iterdir())
    assert wd._checkpoint_store_key(root, store_empty=False) == key
    path.unlink()
    assert wd._checkpoint_store_key(root, store_empty=True) != key


@pytest.mark.parametrize("fault", ["missing", "mode", "size", "symlink", "hardlink"])
def test_store_key_fails_closed(tmp_path: Path, fault: str) -> None:
    root = tmp_path / "checkpoints"
    root.mkdir(0o700)
    wd._checkpoint_store_key(root, store_empty=True)
    path = tmp_path / ".checkpoints.key"
    if fault == "missing":
        path.unlink()
    if fault == "mode":
        path.chmod(0o644)
    if fault == "size":
        path.write_bytes(b"short")
    if fault == "symlink":
        path.rename(tmp_path / "real")
        path.symlink_to(tmp_path / "real")
    if fault == "hardlink":
        os.link(path, tmp_path / "copy")
    with pytest.raises(ValueError, match="store key"):
        wd._checkpoint_store_key(root, store_empty=False)


@pytest.fixture
def private_mount(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    free = [9000 << 20]
    monkeypatch.setattr(wd, "is_memory_backed_fs", Mock(return_value=True))

    def usage(_: Path) -> tuple[int, int]:
        return 10000 << 20, free[0]

    monkeypatch.setattr(wd, "_statvfs_bytes", usage)
    return free


def fake_boot(daemon: wd.ClusterWorkerDaemon, monkeypatch: pytest.MonkeyPatch) -> Mock:
    ctl = daemon.hibernation
    assert ctl
    vm = Mock(
        snapshot_memory=True,
        thin_work=False,
        pinned_cpu=None,
        has_gateway=False,
        teardown_clean=True,
        resident_mem_mib=Mock(return_value=128),
        work_disk_allocated_mib=Mock(return_value=32),
    )
    boot = Mock(return_value=vm)
    monkeypatch.setattr(daemon.pool, "create", boot)
    monkeypatch.setattr(daemon.pool, "pending_artifact_stage_mib", lambda: 0)
    monkeypatch.setattr(ctl.adapter, "teardown", Mock(return_value=True))
    return boot


@pytest.mark.usefixtures("private_mount")
def test_duplicate_starts_preserve_sleep_and_namespace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = replace(runtime(tmp_path), base_config=replace(CONFIG, sweep_interval_s=60))
    daemon = worker(cfg, max_sessions=1)
    other = worker(cfg)
    try:
        daemon.start()
        ctl = daemon.hibernation
        assert ctl and isinstance(ctl.engine, LocalCheckpointEngine)
        fake_boot(daemon, monkeypatch)
        monkeypatch.setattr(ctl.adapter, "idle_barrier", Mock(return_value=True))
        monkeypatch.setattr(ctl.adapter, "pause", Mock())
        monkeypatch.setattr(ctl.adapter, "seal", Mock(return_value=image(1)))
        sid = str(daemon._create(wd._Create(mem_mib=128, work_mib=32))["session_id"])
        rec = ctl.state.get_attempt(sid)
        assert rec
        ctl.think(
            sid,
            tenant=daemon._tenant,
            phase=core.ThinkPhase.START,
            turn_seq=1,
            lease_epoch=rec.lease_epoch,
            request_id="sleep",
            expected_wait_ms=60000,
        )
        now = wd.monotonic_ms() + 2000
        monkeypatch.setattr(ctl, "_now", lambda: now)
        ctl.sweep()
        assert ctl.wait_idle()
        sleeping = ctl.state.get_attempt(sid)
        assert sleeping and sleeping.state == core.HibernationState.HIBERNATED_RAM
        keys = set(ctl.engine.store.entries)
        assert keys
        with pytest.raises(RuntimeError, match="already started"):
            daemon.start()
        with ThreadPoolExecutor(4) as executor:
            jobs = [executor.submit(start) for start in (daemon.start, ctl.start) * 2]
            for job in jobs:
                with pytest.raises(RuntimeError, match="already started"):
                    job.result(timeout=5)
        with pytest.raises(RuntimeError, match="locked"):
            other.pool.acquire_namespace_lock()
        assert daemon.hibernation is ctl and ctl.state.get_attempt(sid) == sleeping
        assert set(ctl.engine.store.entries) == keys
        assert all((cfg.checkpoint_root / "hot" / key).exists() for key in keys)
    finally:
        daemon.close()
        other.close()


@pytest.mark.usefixtures("private_mount")
def test_rollback_close_once_even_if_cleanup_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = runtime(tmp_path)
    daemon = worker(cfg)
    other = worker(cfg)
    calls: list[bool] = []

    def discard(_: object) -> None:
        with pytest.raises(RuntimeError, match="locked"):
            other.pool.acquire_namespace_lock()
        calls.append(True)
        if len(calls) == 2:
            raise RuntimeError("cleanup failed")

    monkeypatch.setattr(wd.HibernationController, "_discard_private_generations", discard)
    monkeypatch.setattr(daemon.thread, "start", Mock(side_effect=RuntimeError("start failed")))
    try:
        with pytest.raises(RuntimeError, match="cleanup failed"):
            daemon.start()
        other.pool.acquire_namespace_lock()
        daemon.close()
        daemon.close()
        assert daemon.wait_closed(5) and daemon.hibernation
        daemon.hibernation.close()
        assert len(calls) == 2
    finally:
        other.close()


@pytest.mark.usefixtures("private_mount")
@pytest.mark.parametrize("evidence", [False, None, 1, "true"])
def test_required_guest_evidence(tmp_path: Path, evidence: object) -> None:
    cfg = replace(runtime(tmp_path), guest_capability_check=Mock(return_value=evidence))
    daemon = worker(cfg)
    try:
        with pytest.raises(ValueError, match="capability unverified"):
            daemon.start()
        assert not daemon.thread.is_alive() and not daemon.hibernation
    finally:
        daemon.close()


@pytest.mark.usefixtures("private_mount")
def test_missing_guest_control(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    daemon = worker(replace(runtime(tmp_path), guest_capability_check=None))
    vm = Mock(teardown_clean=True)
    monkeypatch.setattr(daemon.pool, "create", Mock(return_value=vm))
    monkeypatch.setattr(FirecrackerHibernationAdapter, "idle_barrier", Mock(return_value=False))
    try:
        with pytest.raises(ValueError, match="capability unverified"):
            daemon.start()
        vm.close.assert_called_once()
        assert not daemon.thread.is_alive()
    finally:
        daemon.close()


@pytest.mark.usefixtures("private_mount")
@pytest.mark.parametrize("required", [True, False])
@pytest.mark.parametrize(("mem", "disk"), [(256, 512), (257, 512), (256, 513)])
def test_image_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, required: bool, mem: int, disk: int
) -> None:
    limits = wd._default_checkpoint_limits(
        sleep_slots=1, max_mem_mib=256, checkpoint_capacity_mib=None
    )
    cfg = replace(
        runtime(tmp_path), sleep_slots=1, checkpoint_required=required, store_limits=limits
    )
    daemon = worker(cfg, max_mem_mib=512)
    try:
        daemon.start()
        boot = fake_boot(daemon, monkeypatch)
        request = wd._Create(mem_mib=mem, work_mib=disk)
        fits = mem <= 256 and disk <= 512
        if required and not fits:
            with pytest.raises(wd._HTTPError, match="checkpoint size"):
                daemon._create(request)
            boot.assert_not_called()
        else:
            sid = str(daemon._create(request)["session_id"])
            assert daemon.hibernation
            rec = daemon.hibernation.state.get_attempt(sid)
            assert rec and rec.capabilities.quiesceable is fits
    finally:
        daemon.close()


@pytest.mark.usefixtures("private_mount")
def test_full_image_and_retained_generation(tmp_path: Path) -> None:
    limits = wd._default_checkpoint_limits(
        sleep_slots=1, max_mem_mib=512, checkpoint_capacity_mib=None
    )
    charge = wd._projected_capture_bytes(512, 512)
    assert charge > 1032 << 20
    assert 2 * charge <= min(limits.attempt, limits.capacity * 7 // 10)
    daemon = worker(replace(runtime(tmp_path), checkpoint_capacity_mib=200))
    try:
        with pytest.raises(ValueError, match="infeasible"):
            daemon.start()
        assert not daemon.thread.is_alive()
    finally:
        daemon.close()


def test_projected_watermarks(rig: Rig, private_mount: list[int]) -> None:
    d = rig.daemon
    d._checkpoint_root = d.pool.ramdisk
    private_mount[0] = 3100 << 20
    with pytest.raises(wd.HibernationRejected):
        d.reserve_capture("over", (100 << 20) + 1)
    d.reserve_capture("exact", 100 << 20)
    try:
        private_mount[0] = 2900 << 20
        assert health(rig)["admissible_new"] == 0 and not d.capture_hard_frozen()
        assert rig.try_create().status == 429
        private_mount[0] = 2600 << 20
        assert d.capture_hard_frozen() and health(rig)["pressure_mode"] == "hard_freeze"
    finally:
        d.release_capture("exact")
    assert not d.capture_hard_frozen() and not d.reserved_disk_bytes()


def test_admission_counts_incoming_and_reserved_disk(rig: Rig, private_mount: list[int]) -> None:
    d = rig.daemon
    d._checkpoint_root = d.pool.ramdisk
    private_mount[0] = 3200 << 20  # 68% used, so the 72% cap leaves less than 400 MiB.
    for size in (600, 400):
        with pytest.raises(wd._HTTPError, match="admission watermark"):
            d._reserve_resources(0, size, include_snapshot_cache=False)
    assert not d.reserved_disk_bytes()
    held = d._reserve_resources(0, 399, include_snapshot_cache=False)
    try:
        assert health(rig)["admissible_new"] > 0
        with pytest.raises(wd._HTTPError, match="admission watermark"):
            d._reserve_resources(0, 1, include_snapshot_cache=False)
    finally:
        d._release_resources(*held)
    d._release_resources(*d._reserve_resources(0, 1, include_snapshot_cache=False))


def test_boot_reservation_counts_once_at_every_watermark(
    rig: Rig, private_mount: list[int], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    d = rig.daemon
    d._checkpoint_root = d.pool.ramdisk
    monkeypatch.setattr(hib, "sample_memory_io_psi", Mock(return_value=(0.0, 0.0, 0.0)))
    (tmp_path / "meminfo").write_text("MemTotal: 1000 kB\nMemAvailable: 500 kB\n")
    (tmp_path / "vmstat").write_text("oom_kill 1\n")
    sampler = hib.make_host_sampler(
        tmp_path, proc_root=tmp_path, reserved_disk_bytes=d.reserved_disk_bytes
    )

    def projected() -> float:
        mount = SimpleNamespace(f_blocks=10000, f_bavail=private_mount[0] >> 20, f_frsize=1 << 20)
        with monkeypatch.context() as patch:
            patch.setattr(os, "statvfs", Mock(return_value=mount))
            sampled = sampler(1).ramdisk_projected_used_pct
        with d.lock:
            direct = d._projected_mount_used_pct_locked()
        assert direct is not None and sampled == direct
        assert abs(health(rig)["pressure"]["ramdisk_projected_used_pct"] - direct) < 1e-9
        return direct

    boot = d._reserve_resources(0, 400, include_snapshot_cache=False)
    try:
        private_mount[0] = 3200 << 20
        assert projected() == 72.0
        with pytest.raises(wd.HibernationRejected, match="sleep watermark"):
            d.reserve_capture("over", 100 << 20)
        assert health(rig)["admissible_new"] == 0 and not d.capture_hard_frozen()
        private_mount[0] = 2900 << 20
        assert projected() == 75.0 and d.capture_hard_frozen()
        assert health(rig)["pressure_mode"] == "hard_freeze"
    finally:
        d._release_resources(*boot)
    private_mount[0] = 3200 << 20
    boot = d._reserve_resources(0, 100, include_snapshot_cache=False)
    try:
        # Exactly 68 + 1 + 1. Counting the capture twice would report 71.
        d.reserve_capture("exact", 100 << 20)
        assert projected() == 70.0
        d.release_capture("exact")
        assert projected() == 69.0
    finally:
        d._release_resources(*boot)
    assert projected() == 68.0


@pytest.mark.usefixtures("private_mount")
def test_blocked_store_never_holds_daemon_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    d = worker(replace(runtime(tmp_path), base_config=replace(CONFIG, sweep_interval_s=60)))
    try:
        d.start()
        ctl = d.hibernation
        assert ctl and isinstance(ctl.engine, LocalCheckpointEngine)
        held = d._reserve_resources(0, 1, include_snapshot_cache=False)
        d.reserve_capture("old", 1 << 20)
        d._acquire(verify=False)
        waiting = threading.Semaphore(0)
        read = ctl.checkpoint_accounting

        def accounting() -> hib.CheckpointAccounting:
            waiting.release()
            return read()

        monkeypatch.setattr(ctl, "checkpoint_accounting", accounting)
        with ThreadPoolExecutor(3) as pool:
            with ctl.engine.store.transaction():
                capture = pool.submit(d.reserve_capture, "new", 1 << 20)
                boot = pool.submit(d._reserve_resources, 0, 1, include_snapshot_cache=False)
                assert waiting.acquire(timeout=5) and waiting.acquire(timeout=5)
                pool.submit(d._release_resources, *held).result(timeout=5)
                pool.submit(d.release_capture, "old").result(timeout=5)
                pool.submit(d._release_session).result(timeout=5)
                body = pool.submit(d._health).result(timeout=5)
                view = body["hibernation_v1"]
                assert isinstance(view, dict) and view["checkpoint_stats_stale"] is True
                assert not d.reserved_disk_bytes() and not d._admitted_sessions
                assert not capture.done() and not boot.done()
            capture.result(timeout=5)
            booted = boot.result(timeout=5)
            assert d.reserved_disk_bytes() == 2 << 20
            d._release_resources(*booted)
        d.release_capture("new")
        assert not d.reserved_disk_bytes() and not d._reserved_mem_mib
    finally:
        d.close()


@pytest.mark.usefixtures("private_mount")
def test_changed_accounting_retries_then_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    d = worker(replace(runtime(tmp_path), base_config=replace(CONFIG, sweep_interval_s=60)))
    try:
        d.start()
        ctl = d.hibernation
        assert ctl and isinstance(ctl.engine, LocalCheckpointEngine)
        engine, read, charge = ctl.engine, ctl.checkpoint_accounting, d._charge_locked
        reads: list[int] = []
        charged: list[int] = []
        races = 1

        def racing() -> hib.CheckpointAccounting:
            seen = read()
            reads.append(seen.bytes_used)
            if len(reads) <= races:
                engine.capture("t", f"s{len(reads)}", image(1), teardown=lambda: True)
            return seen

        def record(mem: int, disk: int, usage: int) -> None:
            charged.append(usage)
            charge(mem, disk, usage)

        monkeypatch.setattr(ctl, "checkpoint_accounting", racing)
        monkeypatch.setattr(d, "_charge_locked", record)
        d.reserve_capture("once", 1 << 20)
        d.release_capture("once")
        # The reservation was charged against the capture that landed mid-flight.
        assert len(reads) == 2 and reads[1] > reads[0] == 0
        assert charged == [wd._ceil_mib(reads[1])]

        races = 1000
        reads.clear()
        with pytest.raises(wd.HibernationRejected) as capture_error:
            d.reserve_capture("never", 1 << 20)
        assert capture_error.value.code == 429 and len(reads) == wd._ACCOUNTING_ATTEMPTS
        reads.clear()
        with pytest.raises(wd._HTTPError, match="accounting is busy"):
            d._reserve_resources(0, 1, include_snapshot_cache=False)
        assert len(reads) == wd._ACCOUNTING_ATTEMPTS and len(charged) == 1
        assert not d._captures and not d.reserved_disk_bytes() and not d._reserved_mem_mib
    finally:
        d.close()


def test_dual_capture_reservation(
    rig: Rig, private_mount: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    rejected = threading.Event()
    reserve = rig.daemon.reserve_capture

    def contend(sid: str, size: int) -> None:
        try:
            reserve(sid, size)
        except wd.HibernationRejected:
            rejected.set()
            raise

    monkeypatch.setattr(rig.daemon, "reserve_capture", contend)
    a, b = rig.create(), rig.create()
    rig.idle(a)
    rig.idle(b)
    rig.ctl.note_backlog()
    rig.ctl.note_backlog()
    rig.daemon._checkpoint_root = rig.daemon.pool.ramdisk
    private_mount[0] = 3200 << 20
    rig.fake.gate = threading.Event()
    rig.ctl.sweep()
    try:
        assert rig.fake.entered.wait(5) and rejected.wait(5)
        one_capture = wd._ceil_mib(wd._projected_capture_bytes(128, 32)) << 20
        assert rig.daemon.reserved_disk_bytes() == one_capture
        assert rig.adapter.calls.count("pause") == 1
    finally:
        rig.fake.gate.set()
    assert rig.ctl.wait_idle() and not rig.daemon.reserved_disk_bytes()
    assert rig.fake.captures == 1


def test_abort_after_seal(
    rig: Rig, private_mount: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = rig.create()
    rig.create()
    rig.idle(sid)
    rig.daemon._checkpoint_root = rig.daemon.pool.ramdisk

    def seal(_: object, epoch: int) -> wd.Image:
        private_mount[0] = 2600 << 20
        return image(epoch)

    monkeypatch.setattr(rig.adapter, "seal", seal)
    rig.sweep()
    assert not rig.fake.captures and "resume" in rig.adapter.calls
    assert not rig.daemon.reserved_disk_bytes()


@pytest.mark.usefixtures("private_mount")
def test_ledger_unavailable_retains_stats(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    daemon = worker(runtime(tmp_path))
    try:
        daemon.start()
        ctl = daemon.hibernation
        assert ctl and isinstance(ctl.engine, LocalCheckpointEngine)
        ctl.engine.capture("t", "s", image(1), teardown=lambda: True)
        before = ctl.health({})
        assert before["checkpoint_bytes_used"] and ctl.checkpoint_accounting().bytes_used > 0
        with monkeypatch.context() as patch:
            patch.setattr(ctl.engine.store, "transaction", Mock(side_effect=RuntimeError))
            after = ctl.health({})
            assert after["checkpoint_stats_stale"]
            assert after["checkpoint_bytes_used"] == before["checkpoint_bytes_used"]
            capacity = ctl.engine.store.limits.capacity
            assert ctl.checkpoint_accounting().bytes_used == capacity
    finally:
        daemon.close()


def thaw_vm() -> Mock:
    return Mock(
        mem_mib=128,
        work_mib=32,
        snapshot_memory=True,
        thin_work=False,
        pinned_cpu=None,
        has_gateway=False,
        teardown_clean=True,
        resident_mem_mib=Mock(return_value=128),
        work_disk_allocated_mib=Mock(return_value=32),
    )


def buffers(restored: RestoredCheckpoint) -> int:
    held = restored.image
    return len(held.memory) + len(held.vmstate) + len(held.work)


@pytest.mark.usefixtures("private_mount")
def test_thaw_keeps_only_the_lease(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base = replace(CONFIG, sweep_interval_s=60, wake_wait_s=10.0)
    d = worker(replace(runtime(tmp_path), base_config=base), max_sessions=1)
    try:
        d.start()
        ctl = d.hibernation
        assert ctl and isinstance(ctl.engine, LocalCheckpointEngine)
        engine = ctl.engine
        fake_boot(d, monkeypatch).return_value = thaw_vm()
        clock = [wd.monotonic_ms()]
        monkeypatch.setattr(ctl, "_now", lambda: clock[0])
        restored: list[RestoredCheckpoint] = []
        restore = engine.restore

        def record(handle: GenerationHandle, *, tenant: str, attempt: str) -> RestoredCheckpoint:
            restored.append(restore(handle, tenant=tenant, attempt=attempt))
            return restored[-1]

        def load(_vm: object, loaded: wd.Image) -> None:
            assert loaded.memory and loaded.vmstate and loaded.work

        def ready(_vm: object) -> wd.GuestReadiness:
            assert not buffers(restored[-1])  # Gone before the guest can run.
            return wd.GuestReadiness(True, True, True)

        def seal(_vm: object, epoch: int) -> wd.Image:
            return image(epoch)

        def new_jail(_template: object) -> Mock:
            return thaw_vm()

        monkeypatch.setattr(engine, "restore", record)
        monkeypatch.setattr(ctl.adapter, "idle_barrier", Mock(return_value=True))
        monkeypatch.setattr(ctl.adapter, "pause", Mock())
        monkeypatch.setattr(ctl.adapter, "seal", seal)
        monkeypatch.setattr(ctl.adapter, "new_jail", new_jail)
        monkeypatch.setattr(ctl.adapter, "load_paused", load)
        monkeypatch.setattr(ctl.adapter, "resume_ready", ready)
        sid = str(d._create(wd._Create(mem_mib=128, work_mib=32))["session_id"])

        def sleep(turn: int) -> None:
            clock[0] += 10
            rec = ctl.state.get_attempt(sid)
            assert rec
            ctl.think(
                sid,
                tenant=d._tenant,
                phase=core.ThinkPhase.START,
                turn_seq=turn,
                lease_epoch=rec.lease_epoch,
                request_id=f"sleep-{turn}",
                expected_wait_ms=60000,
            )
            rec = ctl.state.get_attempt(sid)
            assert rec
            clock[0] += rec.current_grace_ms + 500
            ctl.sweep()
            assert ctl.wait_idle()
            rec = ctl.state.get_attempt(sid)
            assert rec and rec.state == core.HibernationState.HIBERNATED_RAM

        def wake() -> str:
            ctl.begin_op(sid)
            ctl.end_op(sid)
            assert ctl.wait_idle()
            backing = ctl._sessions[sid].backing
            assert backing is not None and not buffers(restored[-1])
            handle, release = backing
            assert release is restored[-1].release
            assert engine.store.entries[handle.id].mappings == 1
            slot = d.sessions[sid]
            assert (slot.mem_mib, slot.work_mib, slot.private_mib) == (128, 32, 136)
            assert not d._reserved_mem_mib and not d.reserved_disk_bytes()
            return handle.id

        sleep(1)
        first = wake()
        sleep(2)
        # Hibernating again released the first lease, so its generation could be reaped.
        assert first not in engine.store.entries and not d.sessions
        second = wake()
        assert second != first and len(restored) == 2

        # A release that fails at teardown is queued, and a later sweep retries it.
        with monkeypatch.context() as patch:
            patch.setattr(engine, "_release_lease", Mock(side_effect=OSError("transient")))
            ctl.delete(sid)
            assert not d.sessions and engine.store.entries[second].mappings == 1
        deadline = time.monotonic() + 5
        while engine.store.entries:
            assert time.monotonic() < deadline
            ctl.sweep()
            time.sleep(0.01)
    finally:
        d.close()


def test_failed_thaw_with_surviving_jail_drops_buffers(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = rig.create()
    rig.create()
    rig.hibernate(sid)
    restored: list[RestoredCheckpoint] = []
    restore = rig.fake.restore

    def record(handle: GenerationHandle, *, tenant: str, attempt: str) -> RestoredCheckpoint:
        restored.append(restore(handle, tenant=tenant, attempt=attempt))
        return restored[-1]

    monkeypatch.setattr(rig.fake, "restore", record)
    rig.adapter.load_error = RuntimeError("load failed")
    rig.adapter.cgroup_empties = False
    assert rig.exec(sid, "never").status == 410
    assert rig.ctl.wait_idle()
    # The surviving jail may still map the checkpoint, so the lease stays with the debt.
    assert len(restored) == 1 and not buffers(restored[0])
    assert rig.ctl._sessions[sid].backing and any(rig.fake.leases.values())
    assert rig.daemon._reserved_mem_mib
    rig.adapter.cgroup_empties = True
    rig.sweep()
    assert not any(rig.fake.leases.values()) and not rig.daemon._reserved_mem_mib


@pytest.mark.usefixtures("private_mount")
@pytest.mark.parametrize("limit", ["memory", "ramdisk"])
def test_thawed_residents_stay_charged_until_teardown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: str
) -> None:
    cfg = replace(
        runtime(tmp_path),
        sleep_slots=5,
        logical_limit=None,
        base_config=replace(CONFIG, sweep_interval_s=60),
    )
    # One resident holds 128 MiB of guest memory and 32 + 136 MiB of ramdisk files.
    # Three fit either budget. A fourth thaw or a new session does not.
    d = worker(
        cfg,
        max_sessions=5,
        mem_overhead_mib=0,
        min_host_free_mem_mib=0,
        min_ramdisk_free_mib=0,
        max_mem_budget_mib=1100 if limit == "memory" else None,
    )
    # Free space always reads as the total, so only the recorded charges can refuse.
    ramdisk = 100_000 if limit == "memory" else 600

    def statvfs(_: Path) -> tuple[int, int]:
        return ramdisk, ramdisk

    monkeypatch.setattr(wd, "_statvfs_mib", statvfs)
    monkeypatch.setattr(wd, "_is_memory_backed_fs", Mock(return_value=True))
    monkeypatch.setattr(wd, "_read_meminfo_mib", lambda: (100_000, 100_000))
    monkeypatch.setattr(wd, "_read_cgroup_mem_mib", Mock(return_value=(None, None)))
    refusal = "memory budget" if limit == "memory" else "ramdisk commitment"
    request = wd._Create(mem_mib=128, work_mib=32)
    try:
        d.start()
        fake_boot(d, monkeypatch)

        def thaw(sid: str) -> None:
            d.reserve_thaw(sid, thaw_vm())
            # While loading, the image is in worker memory as well as on the ramdisk.
            assert d._reserved_mem_mib == 128 + 168 and d.reserved_disk_bytes() == 168 << 20
            d.attach_thaw(sid, thaw_vm())

        def refused() -> None:
            with pytest.raises(wd.HibernationRejected, match=refusal):
                d.reserve_thaw("over", thaw_vm())
            with pytest.raises(wd._HTTPError, match=refusal):
                d._create(request)
            assert set(d.sessions) == {"a", "b", "c"} and d._admitted_sessions == 3
            assert not d._thaws and not d._reserved_mem_mib and not d.reserved_disk_bytes()

        for sid in ("a", "b", "c"):
            thaw(sid)
        refused()
        d.release_resident("b")
        thaw("b")
        refused()
        d.release_resident("b")
        created = str(d._create(request)["session_id"])
        assert d.sessions[created].private_mib == 0
        d.release_resident("a")
        d.release_resident("c")
        assert set(d.sessions) == {created}
    finally:
        d.close()
    assert not d.sessions and not d._reserved_mem_mib and not d.reserved_disk_bytes()


@pytest.fixture
def mixed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Rig]:
    """Two slots, and thawed jails that keep the size of the guest they replace."""
    monkeypatch.setattr(wd, "_statvfs_mib", Mock(return_value=(100_000, 100_000)))
    monkeypatch.setattr(wd, "_is_memory_backed_fs", Mock(return_value=False))
    monkeypatch.setattr(wd, "_read_meminfo_mib", Mock(return_value=(100_000, 100_000)))
    monkeypatch.setattr(wd, "_read_cgroup_mem_mib", Mock(return_value=(None, None)))
    # Wanting both slots free lets a lone idle session hibernate.
    dwell = core.DwellPolicyConfig(plentiful_free_active_tokens=2)
    config = replace(CONFIG, max_logical_sessions=4, wake_headroom_slots=0, dwell=dwell)
    worker = Rig(tmp_path, monkeypatch, slots=2, config=config)
    new_jail = worker.adapter.new_jail

    def sized_jail(template: FakeVM) -> FakeVM:
        return replace(new_jail(template), mem_mib=template.mem_mib)

    monkeypatch.setattr(worker.adapter, "new_jail", sized_jail)
    try:
        yield worker
    finally:
        worker.close()


def sized(rig: Rig, mem_mib: int, *, sleep: bool = True) -> str:
    sid = rig.create(mem_mib=mem_mib)
    rig.vms[-1].mem_mib = mem_mib
    assert rig.exec(sid, "before").status == 200
    if sleep:
        rig.hibernate(sid)
    return sid


@pytest.mark.parametrize("cooldown", [0.05, 60.0])
def test_refused_large_wake_does_not_block_a_smaller_one(
    mixed: Rig, monkeypatch: pytest.MonkeyPatch, cooldown: float
) -> None:
    monkeypatch.setattr(hib, "_THAW_RETRY_S", cooldown)
    rig, d = mixed, mixed.daemon
    large, small, last = sized(rig, 512), sized(rig, 128), sized(rig, 128)
    resident = sized(rig, 512, sleep=False)
    # Set after the captures, which need more. 512 MiB fits beside 128, not beside 512.
    d.max_mem_budget_mib = 700
    attempts: list[str] = []
    admitted: list[str] = []
    reserve = d.reserve_thaw

    def record(sid: str, template: Any) -> None:
        attempts.append(sid)
        reserve(sid, template)
        admitted.append(sid)

    monkeypatch.setattr(d, "reserve_thaw", record)
    # Both wakes outlive their requests while a verify holds the only free slot.
    held = rig.hold_verify()
    assert [rig.exec(sid, "early").status for sid in (large, small)] == [429, 429]
    assert not attempts
    rig.verify_gate.set()
    held.join(10)
    # One pass is enough: the refusal itself hands the slot to the younger wake.
    rig.sweep()
    assert attempts[:2] == [large, small] and admitted == [small]
    assert set(d.sessions) == {resident, small}
    assert rig.state(large) == core.HibernationState.HIBERNATED_RAM
    assert rig.exec(small, "after").body["stdout"] == "before,after"

    # Both slots are taken, so nothing is tried, even with a third wake waiting.
    tried = len(attempts)
    assert rig.exec(last, "early").status == 429
    assert len(attempts) == tried

    # The oldest wake goes first once a resident leaves, however long its cooldown was.
    assert rig.call("DELETE", f"/v1/sessions/{resident}").status == 200
    assert rig.ctl.wait_idle()
    assert attempts[tried:] == [large] and admitted == [small, large]
    assert set(d.sessions) == {small, large}
    assert rig.exec(large, "after").body["stdout"] == "before,after"
    assert rig.state(last) == core.HibernationState.HIBERNATED_RAM
    rig.check()


def test_release_during_a_refusal_skips_the_cooldown(
    mixed: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hib, "_THAW_RETRY_S", 60.0)
    rig, d = mixed, mixed.daemon
    large = sized(rig, 512)
    resident = sized(rig, 512, sleep=False)
    d.max_mem_budget_mib = 700
    attempts: list[str] = []
    reserve = d.reserve_thaw

    def race(sid: str, template: Any) -> None:
        attempts.append(sid)
        try:
            reserve(sid, template)
        except wd.HibernationRejected:
            rig.ctl.delete(resident)
            raise

    monkeypatch.setattr(d, "reserve_thaw", race)
    assert rig.exec(large, "after").body["stdout"] == "before,after"
    assert attempts == [large, large] and set(d.sessions) == {large}


def test_stale_reason(rig: Rig) -> None:
    rig.clock.now += CONFIG.pressure.max_psi_age_ms + 1
    h = health(rig)
    assert h["pressure_mode"] == "hard_freeze"
    assert "stale_psi_telemetry" in h["pressure"]["hard_freeze_reasons"]


def _quint_bin() -> str:
    quint = shutil.which("quint") or shutil.which(str(Path.home() / ".npm-global/bin/quint"))
    assert quint, "Quint not installed"
    return quint


def test_logical_guard_itf(tmp_path: Path) -> None:
    out = tmp_path / "cap.json"
    subprocess.run(
        [
            _quint_bin(),
            "run",
            "specs/quint/vm_hibernation_lifecycle.qnt",
            "--backend=rust",
            "--n-threads=1",
            "--seed=35",
            "--max-samples=1",
            "--max-steps=5",
            "--step=capReplay",
            f"--out-itf={out}",
            "--verbosity=0",
        ],
        check=True,
        timeout=90,
    )
    state, _ = core.ingest_pressure_sample(core.make_controller(logical_capacity=2), GOOD)

    def admit(s: core.ControllerState, key: str) -> core.TransitionResult:
        return core.admit_attempt(
            s,
            attempt_id=key,
            attempt_pseudonym=key,
            tenant_id=key,
            capabilities=core.SessionCapabilities(is_witness=key == "b"),
            now_ms=0,
            ttl_ms=5000,
        )

    state = admit(admit(state, "a").state, "b").state
    for row in json.loads(out.read_text())["states"]:
        s = row["s"]
        match s["event"]:
            case "warm_ready":
                state = core.stage_warm_ready(state, "a", expected_epoch=0, now_ms=0).state
            case "dirty":
                state = core.request_delete_or_expire(state, "a", now_ms=0).state
            case "refused":
                assert admit(state, "c").reason == "logical_capacity_exceeded"
            case "quarantine_swept":
                state = core.sweep_quarantined_cgroup(state, "a", cgroup_empty=True, now_ms=0).state
            case "admit_cold":
                state = admit(state, "c").state
            case _:
                assert s["event"] == "init"
        rec = state.get_attempt("a")
        assert (
            rec
            and rec.state.value == s["a1"]["phase"]
            and rec.unsafe_debt == s["a1"]["unsafe_debt"]
        )
        assert (state.get_attempt("c") is not None) == s["contender"]
        assert not core.check_controller_invariants(state)
    assert state.get_attempt("c")


def test_logical_cap_strictly_below_active_plus_sleep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = Rig(
        tmp_path,
        monkeypatch,
        slots=2,
        config=replace(
            CONFIG,
            max_hibernated_session_slots=4,
            max_logical_sessions=3,
            wake_headroom_slots=0,
        ),
    )
    try:
        s1, s2 = worker.create(), worker.create()
        worker.hibernate(s1)
        s3 = worker.create()
        worker.hibernate(s2)
        h = health(worker)
        # 1 physical slot and 2 sleep slots remain free, yet logical cap (3 < 2+4) is saturated.
        assert h["active_exec_slots"] == 1 and h["max_active_exec_slots"] == 2
        assert h["hibernated_sessions"] == 2 and h["max_hibernated_session_slots"] == 4
        assert h["logical_sessions"] == 3 and h["max_logical_sessions"] == 3
        assert h["admissible_new"] == 0
        rejected = worker.try_create()
        assert rejected.status == 429 and rejected.retry_after is not None
        assert not worker.ctl._backlog
        assert worker.call("DELETE", f"/v1/sessions/{s3}").status == 200
        assert worker.create()
    finally:
        worker.close()


def test_reap_once_preserves_witness_pin_reclamation_and_lock_order(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = rig.create()
    assert rig.verify().status == 200
    assert rig.ctl.state.get_attempt(sid) is not None
    assert len(rig.ctl.state.attempt_records()) == 1

    rig.daemon.pins = Pool((1, 2), quarantine=frozenset({1}))
    reclaimed = Mock(return_value=1)
    swept = Mock(return_value={1})
    monkeypatch.setattr(rig.daemon.pool, "reclaim_quarantined_uids", reclaimed)
    monkeypatch.setattr(rig.daemon.pool, "take_swept_pins", swept)

    rig.daemon._reap_once()
    assert rig.ctl.wait_idle()
    reclaimed.assert_called_once()
    swept.assert_called_once_with(frozenset({1}))
    assert not rig.daemon.pins.quarantine and 1 in rig.daemon.pins.free


def test_quint_buggy_logical_step_killed() -> None:
    proc = subprocess.run(
        [
            _quint_bin(),
            "run",
            "specs/quint/vm_hibernation_lifecycle.qnt",
            "--backend=rust",
            "--n-threads=1",
            "--seed=35",
            "--max-samples=2000",
            "--max-steps=40",
            "--step=buggyLogicalStep",
            "--invariants",
            "inv_unique_runnable_owner",
            "inv_no_stale_thaw",
            "inv_bounded_tokens_and_debt",
            "inv_no_unpinned_dependency",
            "inv_matched_disk_mem_epoch",
            "inv_terminal_monotonic",
            "inv_no_witness_sleep",
        ],
        text=True,
        capture_output=True,
        check=False,
        timeout=90,
    )
    assert proc.returncode == 1
    assert re.findall(r"^\s*\N{CROSS MARK} (\w+)$", proc.stdout, re.MULTILINE) == [
        "inv_bounded_tokens_and_debt"
    ]


def test_guard_removal_mutants_fail_invariants() -> None:
    base, _ = core.ingest_pressure_sample(
        core.make_controller(active_capacity=1, sleep_capacity=2, logical_capacity=2), GOOD
    )
    a1 = core.admit_attempt(
        base,
        attempt_id="a1",
        attempt_pseudonym="p1",
        tenant_id="t1",
        capabilities=core.SessionCapabilities(),
        now_ms=10,
        ttl_ms=60_000,
    ).state
    a2 = core.admit_attempt(
        a1,
        attempt_id="a2",
        attempt_pseudonym="p2",
        tenant_id="t2",
        capabilities=core.SessionCapabilities(is_witness=True),
        now_ms=10,
        ttl_ms=60_000,
    ).state
    assert not core.check_controller_invariants(a2)

    # Mutant 1: bypass logical cap guard -> invariant violation.
    rec1 = a2.get_attempt("a1")
    assert rec1 is not None
    overbooked = replace(
        a2,
        attempts=(*a2.attempts, ("a3", replace(rec1, attempt_id="a3", incarnation_id=3))),
        next_incarnation_id=4,
    )
    assert any(
        "logical sessions exceed logical_capacity" in v
        for v in core.check_controller_invariants(overbooked)
    )

    # Mutant 2: bypass witness sleep exclusion -> inv_no_witness_sleep violation.
    rec2 = a2.get_attempt("a2")
    assert rec2 is not None
    sleeping_witness = replace(
        a2,
        attempts=(
            a2.attempts[0],
            ("a2", replace(rec2, state=core.HibernationState.THINK_IDLE)),
        ),
    )
    assert any(
        "inv_no_witness_sleep" in v for v in core.check_controller_invariants(sleeping_witness)
    )

    # Mutant 3: premature active release without sweeping unsafe debt -> conservation violation.
    staged = core.stage_warm_ready(a1, "a1", expected_epoch=0, now_ms=10).state
    quarantined = core.request_delete_or_expire(staged, "a1", now_ms=20, cgroup_empty=False).state
    assert quarantined.unsafe_active_debt == 1 and quarantined.active_tokens_free == 0
    premature_release = replace(quarantined, active_tokens_free=1)
    assert any(
        "active token conservation failed" in v
        for v in core.check_controller_invariants(premature_release)
    )
