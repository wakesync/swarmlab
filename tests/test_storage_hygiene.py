"""Storage watermarks, the stale scratch collector, POST /v1/gc and ``swarmlab gc``."""

from __future__ import annotations

import contextlib
import http.client
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest

from swarmlab.cli import main
from swarmlab.cluster.worker_daemon import ClusterWorkerDaemon
from swarmlab.sandbox import storage_hygiene as hygiene
from swarmlab.sandbox.firecracker import FirecrackerSnapshotPool
from swarmlab.sandbox.storage_hygiene import (
    HOST_SCRATCH_RULES,
    ScratchRule,
    SweepReport,
    ThinPoolUsage,
    Watermarks,
    probe_lvm_thin_pool,
    probe_storage,
    sweep_stale_artifacts,
    thin_usage_from_blocks,
)
from test_firecracker_cluster import pool

TOKEN = "0123456789abcdef0123456789abcdef"
RULES = (ScratchRule(re.compile(r"job-[a-z0-9]+")),)
AGE = 3600.0
# Directory ctime cannot be backdated, so tests move the sweep's clock forward instead.
LATER = 2 * AGE


@pytest.fixture
def root() -> Iterator[Path]:
    with tempfile.TemporaryDirectory(prefix="gc-") as tmp:
        yield Path(tmp).resolve()


def make(path: Path, size: int = 8192) -> Path:
    path.mkdir(parents=True)
    (path / "data").write_bytes(b"x" * size)
    return path


def sweep(
    root: Path,
    *,
    rules: tuple[ScratchRule, ...] = RULES,
    min_age_s: float = AGE,
    now: float | None = None,
    is_active: Callable[[Path], bool] | None = None,
    protected: tuple[Path, ...] = (),
) -> SweepReport:
    return sweep_stale_artifacts(
        root,
        rules,
        min_age_s=min_age_s,
        dry_run=False,
        is_active=is_active,
        protected=protected,
        now=time.time() + LATER if now is None else now,
    )


@pytest.mark.parametrize(
    ("pct", "state"),
    [
        (0, "ok"),
        (84.99, "ok"),
        (85, "warning"),
        (91.99, "warning"),
        (92, "critical"),
        (100, "critical"),
        (None, "unknown"),
        (float("nan"), "unknown"),
    ],
)
def test_watermark_classification(pct: float | None, state: str) -> None:
    assert Watermarks().classify(pct) == state


def test_watermarks_are_configurable_and_validated() -> None:
    assert Watermarks(10, 20).classify(15) == "warning"
    for bad in ((0, 50), (50, 50), (60, 50), (50, 101)):
        with pytest.raises(ValueError, match="watermarks"):
            Watermarks(*bad)


def test_probe_uses_df_denominator_and_worst_state(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 100 blocks, 10 free of which 5 are root-reserved: 90 used of 95 usable.
    monkeypatch.setattr(
        hygiene.os,
        "statvfs",
        Mock(return_value=SimpleNamespace(f_blocks=100, f_bfree=10, f_bavail=5, f_frsize=4096)),
    )
    health = probe_storage({"disk": root})
    volume = health.volumes[0]
    assert (volume.free_bytes, volume.used_bytes) == (5 * 4096, 90 * 4096)
    assert volume.used_pct == 94.74
    assert health.state == volume.state == "critical"


@pytest.mark.parametrize(
    ("free", "pct", "state"),
    [(15004, 85.0, "warning"), (15006, 84.99, "ok"), (8004, 92.0, "critical")],
)
def test_probe_classifies_the_published_percentage(
    root: Path, monkeypatch: pytest.MonkeyPatch, free: int, pct: float, state: str
) -> None:
    vfs = SimpleNamespace(f_blocks=100_000, f_bfree=free, f_bavail=free, f_frsize=4096)
    monkeypatch.setattr(hygiene.os, "statvfs", Mock(return_value=vfs))
    health = probe_storage({"disk": root})
    assert (health.volumes[0].used_pct, health.volumes[0].state) == (pct, state)
    assert health.state == state


def test_probe_missing_path_is_unknown_and_thin_pool_raises_state(root: Path) -> None:
    missing = probe_storage({"gone": root / "missing"})
    assert missing.state == "unknown" and missing.volumes[0].free_bytes is None
    assert missing.thin_pool is None
    assert probe_storage({}, thin_pool=ThinPoolUsage(10, 93)).state == "critical"


def test_lvm_probe_degrades_to_none(monkeypatch: pytest.MonkeyPatch) -> None:
    for bad in ("pool", "--help/x", "vg/lv/extra", "vg/-x"):
        with pytest.raises(ValueError, match="VG/LV"):
            probe_lvm_thin_pool(bad)
    which = Mock(return_value=None)
    monkeypatch.setattr(hygiene.shutil, "which", which)
    assert probe_lvm_thin_pool("vg/pool") is None

    which.return_value = "/sbin/lvs"
    run = Mock(side_effect=subprocess.CalledProcessError(5, "lvs"))
    monkeypatch.setattr(hygiene.subprocess, "run", run)
    assert probe_lvm_thin_pool("vg/pool") is None

    def reply(data: str, meta: str) -> SimpleNamespace:
        row = {"data_percent": data, "metadata_percent": meta}
        return SimpleNamespace(stdout=json.dumps({"report": [{"lv": [row]}]}).encode())

    run.side_effect = None
    run.return_value = reply("", "")  # A plain volume has no thin percentages.
    assert probe_lvm_thin_pool("vg/pool") is None
    run.return_value = reply("86.50", "12.25")
    assert probe_lvm_thin_pool("vg/pool") == ThinPoolUsage(86.5, 12.25)


def test_thin_usage_from_blocks() -> None:
    assert thin_usage_from_blocks("1/4", "1/8") == ThinPoolUsage(25, 12.5)
    for bad in (None, "1/0", "5/4", "x/y", 3):
        assert thin_usage_from_blocks(bad, "1/8") is None


def test_dry_run_is_default_and_deletes_nothing(root: Path) -> None:
    job = make(root / "job-a")
    report = sweep_stale_artifacts(root, RULES, min_age_s=AGE, now=time.time() + LATER)
    assert report.dry_run and report.eligible == 1 and report.eligible_bytes >= 8192
    assert report.removed == report.reclaimed_bytes == 0
    assert (job / "data").exists()


def test_apply_removes_only_allowlisted_names(root: Path) -> None:
    make(root / "job-a")
    for keep in ("other", "job-A", "job-a.bak", "xjob-a"):
        make(root / keep)
    report = sweep(root)
    assert (report.scanned, report.removed) == (1, 1) and report.reclaimed_bytes >= 8192
    assert sorted(p.name for p in root.iterdir()) == ["job-A", "job-a.bak", "other", "xjob-a"]


def test_recent_directories_and_nested_recent_files_survive(root: Path) -> None:
    make(root / "job-new")
    assert sweep(root, now=time.time()).skipped_recent == 1

    nested = make(root / "job-nested" / "deep")
    future = time.time() + LATER - 10
    os.utime(nested / "data", (future, future))
    report = sweep(root)
    assert report.skipped_recent == 1 and nested.exists()
    assert not (root / "job-new").exists()


def test_backdated_directory_mtime_does_not_defeat_min_age(root: Path) -> None:
    job = make(root / "job-a")
    for path in (job / "data", job):
        os.utime(path, (0, 0))
    assert sweep(root, now=time.time()).skipped_recent == 1 and job.exists()


def test_owner_claims_are_rechecked_before_removal(root: Path) -> None:
    job = make(root / "job-a")
    assert sweep(root, is_active=lambda path: path == job).skipped_active == 1
    claims = Mock(side_effect=[False, True])
    assert sweep(root, is_active=claims).skipped_active == 1
    assert claims.call_count == 2 and job.exists()


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="needs procfs")
def test_directory_used_by_a_process_survives(root: Path) -> None:
    job = make(root / "job-a")
    with (job / "data").open("rb"):
        assert sweep(root).skipped_active == 1
    with subprocess.Popen([sys.executable, "-c", "input()"], cwd=job, stdin=subprocess.PIPE) as p:
        assert sweep(root).skipped_active == 1
        p.communicate(b"\n")
    assert job.exists() and sweep(root).removed == 1


def test_symlinks_are_never_followed(root: Path) -> None:
    outside = make(root / "outside")
    (root / "job-link").symlink_to(outside)
    job = make(root / "job-a")
    (job / "escape").symlink_to(outside)
    report = sweep(root)
    assert report.skipped_unsafe == 1 and report.removed == 1
    assert (root / "job-link").is_symlink() and (outside / "data").exists()

    make(outside / "job-b")
    (root / "sub").symlink_to(outside)
    report = sweep(root, rules=(ScratchRule(re.compile("job-b"), "sub"),))
    assert report.scanned == 0 and report.skipped_unsafe == 1
    assert (outside / "job-b").exists()
    with pytest.raises(ValueError, match="symlink"):
        sweep(root / "sub")


def test_traversal_and_bad_arguments_are_rejected(root: Path) -> None:
    for subdir in ("..", "../x", "/etc", "a/../b", "a//b", "."):
        with pytest.raises(ValueError, match="subdir"):
            ScratchRule(re.compile("x"), subdir)
    for bad in (Path("relative"), root / ".." / "x", Path("/")):
        with pytest.raises(ValueError, match="root"):
            sweep(bad)
    for age in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="min_age_s"):
            sweep(root, min_age_s=age)


def test_repositories_ledgers_and_protected_paths_survive(root: Path) -> None:
    make(root / "job-git" / ".git")
    make(root / "job-nestedgit" / "work" / ".git")
    bare = make(root / "job-bare")
    for name in ("objects", "refs"):
        (bare / name).mkdir()
    (bare / "HEAD").touch()
    make(root / "job-ledger" / "ledger")
    (make(root / "job-sqlite") / "ledger.sqlite3").touch()
    pinned = make(root / "job-pinned") / "data"
    report = sweep(root, protected=(pinned,))
    assert report.scanned == report.skipped_unsafe == 6 and report.removed == 0

    disposable = ScratchRule(re.compile("job-(?:nested)?git"), disposable_checkouts=True)
    assert sweep(root, rules=(disposable,)).removed == 1
    assert (root / "job-git").exists() and not (root / "job-nestedgit").exists()


def test_mounts_block_devices_and_foreign_owners_survive(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = make(root / "job-a")
    with monkeypatch.context() as patch:
        patch.setattr(hygiene, "_mount_points", lambda: [job / "tree"])
        assert sweep(root).skipped_unsafe == 1
    with monkeypatch.context() as patch:
        patch.setattr(hygiene.stat, "S_ISBLK", Mock(return_value=True))
        assert sweep(root).skipped_unsafe == 1
    with monkeypatch.context() as patch:
        patch.setattr(hygiene.os, "geteuid", lambda: os.getuid() + 1)
        assert sweep(root).skipped_unsafe == 1
    assert job.exists()


def test_mounts_are_checked_before_the_walk_and_before_removal(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = make(root / "job-a")
    mounts = Mock(return_value=[job / "tree"])
    monkeypatch.setattr(hygiene, "_mount_points", mounts)
    with monkeypatch.context() as patch:
        # What walking into an unreadable same-device bind mount would raise.
        walk = Mock(side_effect=PermissionError)
        patch.setattr(hygiene, "_inspect_tree", walk)
        report = sweep(root)
        assert report.skipped_unsafe == 1 and not report.errors
        walk.assert_not_called()

    mounts.reset_mock()
    mounts.side_effect = [[], [job / "tree"]]  # Mounted while the tree was being sized.
    report = sweep(root)
    assert (report.skipped_unsafe, report.removed) == (1, 0)
    assert mounts.call_count == 2 and (job / "data").exists()


def test_protected_symlink_keeps_its_own_location(root: Path) -> None:
    outside = make(root / "outside")
    job = make(root / "job-a")
    (job / "link").symlink_to(outside)
    report = sweep(root, protected=(job / "link",))
    assert report.skipped_unsafe == 1 and job.exists()


def test_protected_symlink_is_pinned_through_a_symlinked_ancestor(root: Path) -> None:
    outside = make(root / "outside")
    scratch = make(root / "swarmlab-openswarm-abcdefgh")
    (scratch / "link").symlink_to(outside)
    (root / "alias").symlink_to(root)
    report = sweep_stale_artifacts(
        root,
        HOST_SCRATCH_RULES,
        min_age_s=0,
        protected=[root / "alias" / scratch.name / "link"],
        now=time.time() + LATER,
    )
    assert (report.eligible, report.skipped_unsafe) == (0, 1)


def test_hardlinked_rootfs_survives_and_is_not_counted(root: Path) -> None:
    rootfs = root / "rootfs.ext4"
    rootfs.write_bytes(b"r" * (1 << 20))
    job = make(root / "job-a", size=1)
    os.link(rootfs, job / "rootfs.ext4")
    report = sweep(root)
    assert report.removed == 1 and report.reclaimed_bytes < 1 << 20
    assert rootfs.stat().st_size == 1 << 20


def test_removal_failure_is_reported(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    make(root / "job-a")
    monkeypatch.setattr(hygiene.shutil, "rmtree", Mock(side_effect=PermissionError))
    report = sweep(root)
    assert report.errors == ["job-a: PermissionError"] and report.reclaimed_bytes == 0


# Worker daemon


@pytest.fixture
def daemon(root: Path) -> Iterator[ClusterWorkerDaemon]:
    ramdisk = root / "ramdisk"
    ramdisk.mkdir()
    for name in ("firecracker", "vmlinux", "rootfs.ext4"):
        (ramdisk / name).write_text(name)
    (root / "repos").mkdir()
    vms = FirecrackerSnapshotPool(
        ramdisk,
        ramdisk / "firecracker",
        ramdisk / "vmlinux",
        ramdisk / "rootfs.ext4",
        jailer_bin=None,
        cgroup_root=root / "cgroup",
        lock_dir=root / "locks",
        launcher=Mock(),
    )
    worker = ClusterWorkerDaemon(port=0, token=TOKEN, pool=vms, repo_root=root / "repos")
    worker.start()
    try:
        yield worker
    finally:
        worker.close()
        worker.wait_closed()


def call(
    worker: ClusterWorkerDaemon,
    method: str,
    path: str,
    payload: object = None,
    token: str = TOKEN,
) -> tuple[int, dict[str, object]]:
    with contextlib.closing(
        http.client.HTTPConnection("127.0.0.1", worker.port, timeout=15)
    ) as conn:
        body = None if payload is None else json.dumps(payload)
        conn.request(method, path, body, {"X-Swarmlab-Worker-Token": token})
        reply = conn.getresponse()
        return reply.status, cast(dict[str, object], json.loads(reply.read()))


def advance_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    now = time.time() + LATER
    monkeypatch.setattr(hygiene, "time", SimpleNamespace(time=lambda: now))


def counts(reply: dict[str, object]) -> dict[str, int]:
    return cast(dict[str, int], reply["report"])


def test_health_reports_bounded_storage_summary(daemon: ClusterWorkerDaemon, root: Path) -> None:
    code, health = call(daemon, "GET", "/v1/health")
    storage = cast(dict[str, object], health["storage_health"])
    assert code == 200 and storage["thin_pool"] is None
    assert storage["state"] in ("ok", "warning", "critical")
    volumes = cast(list[dict[str, object]], storage["volumes"])
    assert [volume["label"] for volume in volumes] == ["root", "persist", "ramdisk"]
    assert all(cast(int, volume["free_bytes"]) >= 0 for volume in volumes)
    assert str(root) not in json.dumps(storage)


def test_health_survives_a_missing_or_unreadable_ramdisk(
    daemon: ClusterWorkerDaemon, monkeypatch: pytest.MonkeyPatch
) -> None:
    ramdisk = daemon.pool.ramdisk
    moved = ramdisk.with_name("moved")
    ramdisk.rename(moved)
    try:
        code, health = call(daemon, "GET", "/v1/health")
    finally:
        moved.rename(ramdisk)
    assert code == 200, health
    assert health["ramdisk_free_mib"] == 0 and health["snapshots_cached"] == []
    storage = cast(dict[str, object], health["storage_health"])
    volumes = cast(list[dict[str, object]], storage["volumes"])
    assert [v["state"] for v in volumes if v["label"] == "ramdisk"] == ["unknown"]

    monkeypatch.setattr(daemon.pool, "cached", Mock(side_effect=PermissionError))
    code, health = call(daemon, "GET", "/v1/health")
    assert code == 200 and health["snapshots_cached"] == []


def test_offline_thin_pool_publishes_no_stale_usage(
    daemon: ClusterWorkerDaemon, monkeypatch: pytest.MonkeyPatch
) -> None:
    status: dict[str, object] = {
        "thin_pool_data_blocks": "1/4",
        "thin_pool_metadata_blocks": "1/8",
        "thin_pool_offline": False,
    }
    monkeypatch.setattr(daemon, "_thin_health", lambda: status)
    assert daemon._storage_health()["thin_pool"] == {"data_pct": 25.0, "metadata_pct": 12.5}
    status["thin_pool_offline"] = True
    assert daemon._storage_health()["thin_pool"] is None


def test_gc_drops_vm_records_beyond_the_report_limit(
    daemon: ClusterWorkerDaemon, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hygiene, "MAX_REPORT_ITEMS", 1)
    vms = daemon.pool
    vms.records.mkdir(mode=0o700, exist_ok=True)
    for index in range(3):
        name = f"vm-{index:016x}"
        make(vms.ramdisk / "run" / name)
        (vms.records / f"{name}.json").write_text("{}")
    advance_clock(monkeypatch)
    report = vms.sweep_scratch(dry_run=False, min_age_s=AGE)
    assert report.truncated and len(report.items) == 1 and report.removed == 3
    assert not list(vms.records.glob("vm-*.json"))


def test_gc_requires_token_and_strict_arguments(
    daemon: ClusterWorkerDaemon, monkeypatch: pytest.MonkeyPatch
) -> None:
    stale = make(daemon.pool.ramdisk / "checkout-abcd1234")
    advance_clock(monkeypatch)
    assert call(daemon, "POST", "/v1/gc", {"dry_run": False}, token="no")[0] == 401
    for bad in ({"dry_run": "false"}, {"dry_run": 0}, {"min_age_s": 5}, {"root": "/"}):
        assert call(daemon, "POST", "/v1/gc", bad)[0] == 400
    assert call(daemon, "GET", "/v1/gc")[0] == 404
    assert stale.exists()


def test_gc_dry_run_then_apply(
    daemon: ClusterWorkerDaemon, monkeypatch: pytest.MonkeyPatch
) -> None:
    ramdisk = daemon.pool.ramdisk
    vm = "vm-0123456789abcdef"
    stale = [
        make(ramdisk / "checkout-abcd1234" / "root" / "repo" / ".git").parents[2],
        make(ramdisk / "thin-pack-abcd1234"),
        make(ramdisk / "run" / "workpack-abcd1234"),
        make(ramdisk / "run" / vm),
        make(ramdisk / "run" / "firecracker" / "vm-fedcba9876543210"),
    ]
    keep = [
        make(ramdisk / "snapshots" / ("a" * 64)),
        make(ramdisk / "artifacts" / ("b" * 64)),
        make(ramdisk / "checkout-notours"),
    ]
    daemon.pool.records.mkdir(mode=0o700, exist_ok=True)
    record = daemon.pool.records / f"{vm}.json"
    record.write_text("{}")

    code, reply = call(daemon, "POST", "/v1/gc", {"dry_run": False})
    assert code == 200 and counts(reply)["skipped_recent"] == len(stale)

    advance_clock(monkeypatch)
    code, reply = call(daemon, "POST", "/v1/gc")
    assert code == 200 and counts(reply)["dry_run"] is True
    assert counts(reply)["eligible"] == len(stale) and all(p.exists() for p in stale)

    code, reply = call(daemon, "POST", "/v1/gc", {"dry_run": False})
    assert code == 200 and reply["ok"] is True and counts(reply)["removed"] == len(stale)
    assert not any(p.exists() for p in stale) and not record.exists()
    assert all(p.exists() for p in keep) and daemon.pool.rootfs.exists()


def test_gc_never_touches_live_vms_or_staging(
    daemon: ClusterWorkerDaemon, monkeypatch: pytest.MonkeyPatch, root: Path
) -> None:
    vms = daemon.pool
    runs = vms.ramdisk / "run"
    staging = vms.claim_staging("checkout-")
    registered = make(runs / "vm-0000000000000001")
    populated = make(runs / "vm-0000000000000002")
    recorded = make(runs / "vm-0000000000000003")
    unreadable = make(runs / "vm-0000000000000004")
    packing = make(runs / "workpack-abcd1234")

    vms._live_vms.add(registered.name)
    cgroup = make(root / "cgroup" / vms.parent_cgroup / populated.name)
    (cgroup / "cgroup.events").write_text("populated 1\n")
    vms.records.mkdir(mode=0o700, exist_ok=True)
    started = int(Path("/proc/self/stat").read_text().rpartition(")")[2].split()[19])
    (vms.records / f"{recorded.name}.json").write_text(
        json.dumps({"vmm_pid": os.getpid(), "vmm_starttime": started})
    )
    (vms.records / f"{unreadable.name}.json").write_text("not json")
    vms._creating = 1

    advance_clock(monkeypatch)
    code, reply = call(daemon, "POST", "/v1/gc", {"dry_run": False})
    assert code == 200 and counts(reply)["skipped_active"] == 6 and counts(reply)["removed"] == 0
    live = (staging, registered, populated, recorded, unreadable, packing)
    assert all(path.exists() for path in live)

    vms.release_staging(staging)
    vms._creating = 0
    assert counts(call(daemon, "POST", "/v1/gc", {"dry_run": False})[1])["removed"] == 2
    assert not staging.exists() and not packing.exists() and registered.exists()


def test_gc_spares_a_booted_session_until_it_is_deleted(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vms = pool(root, monkeypatch)
    worker = ClusterWorkerDaemon(port=0, token=TOKEN, pool=vms, repo_root=root / "repos")
    worker.start()
    try:
        code, session = call(worker, "POST", "/v1/sessions", {"use_snapshot": False})
        assert code == 200, session
        (jail,) = (vms.ramdisk / "run").glob("vm-*")
        # Prove the registry alone is enough, without the open-file or VMM evidence.
        monkeypatch.setattr(hygiene, "_process_references", Mock(return_value=([], [])))
        (vms.records / f"{jail.name}.json").unlink()
        advance_clock(monkeypatch)
        report = counts(call(worker, "POST", "/v1/gc", {"dry_run": False})[1])
        assert (report["skipped_active"], report["removed"]) == (1, 0) and jail.exists()
        address = f"/v1/sessions/{session['session_id']}"
        assert call(worker, "POST", address + "/exec", {"cmd": "a"})[0] == 200
        assert call(worker, "DELETE", address)[0] == 200
        assert not jail.exists() and not vms._live_vms and vms._creating == 0
    finally:
        worker.close()
        worker.wait_closed()


def test_gc_is_single_flight_and_stops_with_the_worker(daemon: ClusterWorkerDaemon) -> None:
    with daemon._gc_lock:
        assert call(daemon, "POST", "/v1/gc")[0] == 409
    daemon.stop_event.set()
    assert call(daemon, "POST", "/v1/gc")[0] == 503


# CLI


def output(capsys: pytest.CaptureFixture[str]) -> dict[str, object]:
    return cast(dict[str, object], json.loads(capsys.readouterr().out))


def test_cli_local_gc(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    stale = make(root / "swarmlab-openswarm-abcd1234")
    export = make(root / ".site.staging.abcd1234")
    ledger = make(root / "swarmlab-ledger-abcd1234")
    advance_clock(monkeypatch)
    args = ["gc", "--root", str(root), "--min-age-s", "3600", "--path", str(root / "missing")]
    assert main(args) == 0
    assert output(capsys)["dry_run"] is True and stale.exists()
    assert main([*args, "--apply"]) == 0
    sweeps = cast(dict[str, dict[str, int]], output(capsys)["sweeps"])
    assert sweeps[str(root)]["removed"] == 2
    assert not stale.exists() and not export.exists() and ledger.exists()


def test_cli_rejects_bad_input_before_sweeping(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    stale = make(root / "swarmlab-openswarm-abcd1234")
    advance_clock(monkeypatch)
    base = ["gc", "--apply", "--min-age-s", "3600", "--root", str(root)]
    assert main([*base, "--root", str(root / "missing")]) == 1
    assert main([*base, "--warning-pct", "95"]) == 1
    assert main([*base, "--thin-pool", "bad"]) == 1
    assert main([*base, "--dry-run"]) != 0
    assert main([*base, "--worker", "http://127.0.0.1:1"]) == 1
    monkeypatch.delenv("SWARMLAB_WORKER_TOKEN", raising=False)
    assert main(["gc", "--worker", "http://127.0.0.1:1"]) == 1
    assert "SWARMLAB_WORKER_TOKEN" in capsys.readouterr().err
    assert stale.exists()


def test_cli_never_sweeps_a_measured_path(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run = make(root / ".site.staging.abcd1234" / "run")
    other = make(root / ".site.staging.abcd5678")
    advance_clock(monkeypatch)
    args = ["gc", "--root", str(root), "--path", str(run), "--min-age-s", "0"]
    for extra in ([], ["--apply"]):
        assert main([*args, *extra]) == 0
        sweeps = cast(dict[str, dict[str, int]], output(capsys)["sweeps"])
        assert sweeps[str(root)]["eligible"] == sweeps[str(root)]["skipped_unsafe"] == 1
    assert (run / "data").exists() and not other.exists()


def test_cli_validates_every_root_and_age_before_sweeping(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    first = root / "first"
    stale = make(first / "swarmlab-openswarm-abcd1234")
    (root / "link").symlink_to(first)
    (root / "file").touch()
    advance_clock(monkeypatch)
    base = ["gc", "--apply", "--root", str(first)]
    for bad in ("/", f"{first}/../first", f"{root}/a\0b", str(root / "link"), str(root / "file")):
        assert main([*base, "--min-age-s", "3600", "--root", bad]) == 1, bad
        assert stale.exists(), bad
    for age in ("-1", "nan", "inf"):
        assert main([*base, f"--min-age-s={age}"]) == 1
    assert stale.exists() and "min_age_s" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("wire", "error"),
    [
        (b"garbage\r\n\r\n", "BadStatusLine"),
        (b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nff\r\n{", "IncompleteRead"),
        (b"HTTP/1.1 500 No\r\nTransfer-Encoding: chunked\r\n\r\nff\r\n{", "HTTP 500"),
    ],
)
def test_cli_worker_gc_continues_past_malformed_http(
    daemon: ClusterWorkerDaemon,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    wire: bytes,
    error: str,
) -> None:
    monkeypatch.setenv("SWARMLAB_WORKER_TOKEN", TOKEN)
    with socket.create_server(("127.0.0.1", 0)) as server:
        server.settimeout(10)

        def misbehave() -> None:
            conn, _ = server.accept()
            with conn, conn.makefile("rb") as request:
                size = 0
                while (line := request.readline()) not in (b"\r\n", b""):
                    name, _, value = line.partition(b":")
                    if name.lower() == b"content-length":
                        size = int(value)
                request.read(size)  # Unread input would turn the close into a reset.
                conn.sendall(wire)

        thread = threading.Thread(target=misbehave, daemon=True)
        thread.start()
        bad = f"http://127.0.0.1:{server.getsockname()[1]}"
        good = f"http://127.0.0.1:{daemon.port}"
        assert main(["gc", "--worker", bad, "--worker", good]) == 1
        thread.join(timeout=10)
    broken, live = cast(list[dict[str, object]], output(capsys)["workers"])
    assert broken["ok"] is False and error in cast(str, broken["error"])
    assert live["ok"] is True


def test_cli_worker_gc_continues_past_an_unreachable_worker(
    daemon: ClusterWorkerDaemon,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    stale = make(daemon.pool.ramdisk / "checkout-abcd1234")
    advance_clock(monkeypatch)
    monkeypatch.setenv("SWARMLAB_WORKER_TOKEN", TOKEN)
    url = f"http://127.0.0.1:{daemon.port}"
    assert main(["gc", "--worker", url]) == 0
    assert output(capsys)["dry_run"] is True and stale.exists()
    assert main(["gc", "--apply", "--worker", "http://127.0.0.1:1", "--worker", url]) == 1
    text = capsys.readouterr().out
    dead, live = cast(list[dict[str, object]], json.loads(text)["workers"])
    assert dead["ok"] is False and counts(live)["removed"] == 1
    assert not stale.exists() and TOKEN not in text


def test_host_rules_cover_real_tempfile_names(root: Path) -> None:
    for prefix in ("swarmlab-openswarm-", ".site.staging."):
        name = Path(tempfile.mkdtemp(prefix=prefix, dir=root)).name
        assert any(rule.pattern.fullmatch(name) for rule in HOST_SCRATCH_RULES)


@pytest.mark.parametrize("extra", [0, 1, 1000])
def test_tree_depth_is_bounded(root: Path, extra: int) -> None:
    top = root / "job-deep"
    top.mkdir()
    fd = os.open(top, os.O_RDONLY | os.O_DIRECTORY)
    for _ in range(hygiene.MAX_TREE_DEPTH + extra):
        os.mkdir("d", dir_fd=fd)
        child = os.open("d", os.O_RDONLY | os.O_DIRECTORY, dir_fd=fd)
        os.close(fd)
        fd = child
    os.close(fd)
    try:
        report = sweep(root)
        assert (report.removed, report.skipped_unsafe) == ((1, 0) if not extra else (0, 1))
        assert top.exists() is bool(extra)
        if extra:
            assert report.items[0].reason == "nested too deeply"
    finally:
        subprocess.run(["rm", "-rf", str(top)], check=True)
