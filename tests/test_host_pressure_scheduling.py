"""Tests for Lane S4-B: Host PSI pressure sampling and pressure-aware spread scheduling."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import cast

import pytest

from swarmlab.cluster import host_pressure as host_pressure_mod
from swarmlab.cluster import worker_daemon as worker_daemon_mod
from swarmlab.cluster.host_pressure import (
    HostPressureSnapshot,
    compute_host_pressure,
    parse_host_pressure,
    sample_host_pressure,
)
from swarmlab.cluster.portfolio_cli import (
    HillConfig,
    PortfolioDaemonApp,
    PortfolioManifest,
    WorkerBootstrap,
)
from swarmlab.cluster.portfolio_daemon import PortfolioSupervisor, WorkerHealthPoller
from swarmlab.cluster.registry import WorkerRecord, WorkerRegistry
from swarmlab.cluster.worker_daemon import ClusterWorkerDaemon
from swarmlab.core.portfolio import (
    HillSpec,
    PoolHeadroom,
    WorkerCapability,
    allocate_portfolio,
)
from swarmlab.sandbox.firecracker import FirecrackerSnapshotPool

EXPECTED_WIRE_KEYS = {
    "available",
    "cpu_some_avg10",
    "cpu_some_avg60",
    "mem_some_avg10",
    "mem_full_avg10",
    "io_some_avg10",
    "io_full_avg10",
    "load1",
    "vcpus",
    "pressure_bps",
    "saturated",
}


def _write_proc_fixture(
    root: Path,
    *,
    cpu: str | None = None,
    memory: str | None = None,
    io: str | None = None,
    loadavg: str | None = None,
) -> Path:
    pressure_dir = root / "pressure"
    if cpu is not None or memory is not None or io is not None:
        pressure_dir.mkdir(parents=True, exist_ok=True)
    if cpu is not None:
        (pressure_dir / "cpu").write_text(cpu, encoding="utf-8")
    if memory is not None:
        (pressure_dir / "memory").write_text(memory, encoding="utf-8")
    if io is not None:
        (pressure_dir / "io").write_text(io, encoding="utf-8")
    if loadavg is not None:
        (root / "loadavg").write_text(loadavg, encoding="utf-8")
    return root


# ---------------------------------------------------------------------------
# 1. Host PSI + /proc/loadavg + optional cgroup v2 sampling and parsing
# ---------------------------------------------------------------------------


def test_sample_host_pressure_idle_host(tmp_path: Path) -> None:
    proc = _write_proc_fixture(
        tmp_path,
        cpu="some avg10=0.00 avg60=0.05 avg300=0.10 total=100\n",
        memory=(
            "some avg10=0.00 avg60=0.00 avg300=0.00 total=0\n"
            "full avg10=0.00 avg60=0.00 avg300=0.00 total=0\n"
        ),
        io=(
            "some avg10=0.00 avg60=0.00 avg300=0.00 total=0\n"
            "full avg10=0.00 avg60=0.00 avg300=0.00 total=0\n"
        ),
        loadavg="0.50 0.40 0.30 1/200 1234\n",
    )
    snap = sample_host_pressure(proc_root=proc, vcpus=12)
    assert snap.available is True
    assert snap.cpu_some_avg10 == 0.0
    assert snap.cpu_some_avg60 == 0.05
    assert snap.load1 == 0.5
    assert snap.vcpus == 12
    assert snap.pressure_bps == 0
    assert snap.saturated is False

    wire = snap.to_dict()
    assert set(wire) == EXPECTED_WIRE_KEYS
    assert parse_host_pressure(wire) == (0, False)


def test_sample_host_pressure_high_cpu_cargo_compile_saturation(tmp_path: Path) -> None:
    proc = _write_proc_fixture(
        tmp_path,
        cpu="some avg10=84.50 avg60=61.20 avg300=40.00 total=999999\n",
        memory="some avg10=2.00 avg60=1.00 avg300=0.50 total=10\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=0\n",
        io="some avg10=1.00 avg60=1.00 avg300=1.00 total=5\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=0\n",
        loadavg="14.00 10.00 6.00 12/500 2222\n",
    )
    snap = sample_host_pressure(proc_root=proc, vcpus=8)
    assert snap.available is True
    assert snap.pressure_bps == 8450
    assert snap.saturated is True
    assert parse_host_pressure(snap.to_dict()) == (8450, True)


def test_sample_host_pressure_memory_oom_thrash_and_io_thresholds(tmp_path: Path) -> None:
    # 25% full memory stall sets saturated=True even though mem_full_bps=5000 < 8000.
    proc_mem = _write_proc_fixture(
        tmp_path / "mem25",
        cpu="some avg10=5.00 avg60=2.00 avg300=1.00 total=10\n",
        memory=(
            "some avg10=30.00 avg60=20.00 avg300=10.00 total=500\n"
            "full avg10=25.00 avg60=15.00 avg300=5.00 total=300\n"
        ),
        loadavg="2.00 1.00 1.00 1/100 1\n",
    )
    snap_mem25 = sample_host_pressure(proc_root=proc_mem, vcpus=8)
    assert snap_mem25.pressure_bps == 5000
    assert snap_mem25.saturated is True

    # 50% full memory stall hits 10000 bps cap.
    snap_mem50 = compute_host_pressure(available=True, mem_full_avg10=50.0, vcpus=8)
    assert snap_mem50.pressure_bps == 10000
    assert snap_mem50.saturated is True

    # 50% full I/O stall hits io_full_bps=7500 and sets saturated=True via io_full >= 50.0.
    snap_io50 = compute_host_pressure(available=True, io_full_avg10=50.0, vcpus=8)
    assert snap_io50.pressure_bps == 7500
    assert snap_io50.saturated is True

    # mem_some_avg10=40.0 -> 5000 bps (unsaturated), io_some_avg10=60.0 -> 4500 bps.
    snap_some = compute_host_pressure(
        available=True, mem_some_avg10=40.0, io_some_avg10=60.0, vcpus=8
    )
    assert snap_some.pressure_bps == 5000
    assert snap_some.saturated is False

    # Load average only contributes above 0.85 * vcpus.
    snap_load_under = compute_host_pressure(available=True, load1=6.8, vcpus=8)
    assert snap_load_under.pressure_bps == 0
    assert snap_load_under.saturated is False

    snap_load_high = compute_host_pressure(available=True, load1=14.8, vcpus=8)
    # (14.8 / 8) - 0.85 = 1.0 -> 4000 bps
    assert snap_load_high.pressure_bps == 4000
    assert snap_load_high.saturated is False

    snap_load_sat = compute_host_pressure(available=True, load1=24.0, vcpus=8)
    # (24.0 / 8) - 0.85 = 2.15 -> 8600 bps -> saturated
    assert snap_load_sat.pressure_bps == 8600
    assert snap_load_sat.saturated is True


def test_sample_host_pressure_optional_cgroup_dir_merges_max(tmp_path: Path) -> None:
    proc = _write_proc_fixture(
        tmp_path / "proc",
        cpu="some avg10=10.00 avg60=5.00 avg300=1.00 total=1\n",
        loadavg="1.00 1.00 1.00 1/100 1\n",
    )
    cg = tmp_path / "cgroup"
    cg.mkdir()
    (cg / "memory.pressure").write_text(
        "some avg10=40.00 avg60=20.00 avg300=10.00 total=100\n"
        "full avg10=30.00 avg60=10.00 avg300=5.00 total=50\n",
        encoding="utf-8",
    )
    snap = sample_host_pressure(proc_root=proc, cgroup_dir=cg, vcpus=4)
    assert snap.available is True
    assert snap.cpu_some_avg10 == 10.0
    assert snap.mem_full_avg10 == 30.0
    assert snap.pressure_bps == 6000
    assert snap.saturated is True


def test_sample_host_pressure_degrades_gracefully_when_missing_or_corrupt(tmp_path: Path) -> None:
    # Completely missing /proc/pressure directory.
    empty_proc = tmp_path / "missing"
    empty_proc.mkdir()
    (empty_proc / "loadavg").write_text("99.00 88.00 77.00 50/500 1\n", encoding="utf-8")
    snap_missing = sample_host_pressure(proc_root=empty_proc, vcpus=4)
    assert snap_missing.available is False
    assert snap_missing.pressure_bps == 0
    assert snap_missing.saturated is False

    # Corrupt PSI files (NaN, Inf, negative, garbage, non-UTF8, symlink).
    corrupt_proc = _write_proc_fixture(
        tmp_path / "corrupt",
        cpu="some avg10=nan avg60=0.00 avg300=0.00 total=0\n",
        memory="some avg10=inf avg60=0.00 avg300=0.00 total=0\n",
        io="not a valid psi line\n",
        loadavg="nan 0.0 0.0 1/1 1\n",
    )
    snap_corrupt = sample_host_pressure(proc_root=corrupt_proc, vcpus=4)
    assert snap_corrupt.available is False
    assert snap_corrupt.pressure_bps == 0
    assert snap_corrupt.saturated is False
    assert snap_corrupt.load1 == 0.0

    # Symlinked PSI file is refused via O_NOFOLLOW and degrades cleanly.
    sym_proc = tmp_path / "symlink_proc"
    (sym_proc / "pressure").mkdir(parents=True)
    real_file = tmp_path / "real_cpu"
    real_file.write_text("some avg10=95.00 avg60=95.00 avg300=95.00 total=1\n", encoding="utf-8")
    (sym_proc / "pressure" / "cpu").symlink_to(real_file)
    snap_sym = sample_host_pressure(proc_root=sym_proc, vcpus=4)
    assert snap_sym.available is False
    assert snap_sym.pressure_bps == 0
    assert snap_sym.saturated is False


def test_parse_host_pressure_strict_validation() -> None:
    assert parse_host_pressure({"available": False}) == (0, False)
    assert parse_host_pressure({"available": False, "pressure_bps": 0}) == (0, False)
    assert parse_host_pressure({"available": False, "saturated": False}) == (0, False)
    assert parse_host_pressure({"available": False, "pressure_bps": 0, "saturated": False}) == (
        0,
        False,
    )
    assert parse_host_pressure({"available": True, "pressure_bps": 4200, "saturated": False}) == (
        4200,
        False,
    )
    assert parse_host_pressure({"pressure_bps": 9000, "saturated": True}) == (9000, True)

    bad_payloads: list[object] = [
        None,
        "not-a-dict",
        123,
        True,
        [],
        {"available": False, "pressure_bps": 9000, "saturated": True},
        {"available": False, "pressure_bps": 1, "saturated": False},
        {"available": False, "pressure_bps": 1},
        {"available": False, "pressure_bps": 0, "saturated": True},
        {"available": False, "saturated": True},
        {"available": "yes", "pressure_bps": 0, "saturated": False},
        {"available": True, "saturated": False},
        {"available": True, "pressure_bps": 0},
        {"available": True, "pressure_bps": True, "saturated": False},
        {"available": True, "pressure_bps": False, "saturated": False},
        {"available": True, "pressure_bps": -1, "saturated": False},
        {"available": True, "pressure_bps": 10001, "saturated": False},
        {"available": True, "pressure_bps": 12.5, "saturated": False},
        {"available": True, "pressure_bps": float("nan"), "saturated": False},
        {"available": True, "pressure_bps": float("inf"), "saturated": False},
        {"available": True, "pressure_bps": 0, "saturated": 1},
        {"available": True, "pressure_bps": 0, "saturated": "false"},
        {
            "available": True,
            "cpu_some_avg10": float("nan"),
            "pressure_bps": 0,
            "saturated": False,
        },
        {
            "available": True,
            "mem_full_avg10": float("inf"),
            "pressure_bps": 0,
            "saturated": False,
        },
        {
            "available": True,
            "io_full_avg10": -0.1,
            "pressure_bps": 0,
            "saturated": False,
        },
        {
            "available": True,
            "cpu_some_avg10": 100.1,
            "pressure_bps": 0,
            "saturated": False,
        },
        {
            "available": True,
            "cpu_some_avg10": True,
            "pressure_bps": 0,
            "saturated": False,
        },
        {
            "available": True,
            "cpu_some_avg10": 10**400,
            "pressure_bps": 0,
            "saturated": False,
        },
        {
            "available": True,
            "load1": float("inf"),
            "pressure_bps": 0,
            "saturated": False,
        },
        {
            "available": True,
            "load1": 10**400,
            "pressure_bps": 0,
            "saturated": False,
        },
        {
            "available": True,
            "load1": -1.0,
            "pressure_bps": 0,
            "saturated": False,
        },
        {
            "available": True,
            "vcpus": True,
            "pressure_bps": 0,
            "saturated": False,
        },
        {
            "available": True,
            "vcpus": 0,
            "pressure_bps": 0,
            "saturated": False,
        },
    ]
    for bad in bad_payloads:
        with pytest.raises(ValueError):
            parse_host_pressure(bad)

    with pytest.raises(ValueError):
        HostPressureSnapshot(available=True, pressure_bps=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        HostPressureSnapshot(available=True, pressure_bps=10001)
    with pytest.raises(ValueError):
        HostPressureSnapshot(available=True, cpu_some_avg10=math.nan)
    with pytest.raises(ValueError):
        HostPressureSnapshot(available=False, pressure_bps=1)
    with pytest.raises(ValueError):
        HostPressureSnapshot(available=False, saturated=True)


def test_compute_host_pressure_huge_load1_and_int_overflow_safety() -> None:
    snap_max = compute_host_pressure(available=True, load1=1e308)
    assert snap_max.pressure_bps == 10000
    assert snap_max.saturated is True
    assert parse_host_pressure(snap_max.to_dict()) == (10000, True)

    snap_1e305 = compute_host_pressure(available=True, load1=1e305, vcpus=1)
    assert snap_1e305.pressure_bps == 10000
    assert snap_1e305.saturated is True

    snap_multi_vcpu = compute_host_pressure(available=True, load1=1e308, vcpus=8)
    assert snap_multi_vcpu.pressure_bps == 10000
    assert snap_multi_vcpu.saturated is True

    with pytest.raises(ValueError, match="overflow"):
        compute_host_pressure(available=True, load1=10**400)
    with pytest.raises(ValueError, match="overflow"):
        parse_host_pressure(
            {
                "available": True,
                "load1": 10**400,
                "pressure_bps": 0,
                "saturated": False,
            }
        )


def test_sample_host_pressure_live_linux_smoke() -> None:
    snap = sample_host_pressure()
    wire = snap.to_dict()
    assert set(wire) == EXPECTED_WIRE_KEYS
    parsed_bps, parsed_sat = parse_host_pressure(wire)
    assert 0 <= parsed_bps <= 10000
    assert isinstance(parsed_sat, bool)
    if Path("/proc/pressure/cpu").is_file():
        assert snap.available is True


# ---------------------------------------------------------------------------
# 2. Layer-0 allocate_portfolio pressure-aware spread scheduling
# ---------------------------------------------------------------------------


def test_worker_capability_validates_pressure_fields() -> None:
    with pytest.raises(ValueError, match="pressure_bps"):
        WorkerCapability("w1", "cpu", frozenset(), 4, 0, pressure_bps=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="pressure_bps"):
        WorkerCapability("w1", "cpu", frozenset(), 4, 0, pressure_bps=-1)
    with pytest.raises(ValueError, match="pressure_bps"):
        WorkerCapability("w1", "cpu", frozenset(), 4, 0, pressure_bps=10001)
    with pytest.raises(ValueError, match="pressure_saturated"):
        WorkerCapability("w1", "cpu", frozenset(), 4, 0, pressure_saturated=1)  # type: ignore[arg-type]


def test_spread_routes_around_noisy_neighbor_and_saturated_workers() -> None:
    hill = HillSpec("h1", "p1", "cpu", min_slots=0, max_slots=3)

    # Even though w-noisy has 0/4 slots and w-busy has 3/4 slots (75%),
    # w-noisy is saturated so w-busy MUST take the new slot first.
    w_noisy = WorkerCapability(
        "w-noisy", "cpu", frozenset(), 4, 0, pressure_bps=8500, pressure_saturated=True
    )
    w_busy = WorkerCapability(
        "w-busy", "cpu", frozenset(), 4, 3, pressure_bps=500, pressure_saturated=False
    )
    plan_one = allocate_portfolio(
        [HillSpec("h1", "p1", "cpu", min_slots=0, max_slots=1)],
        [w_noisy, w_busy],
        PoolHeadroom(10, 0),
        placement_strategy="spread",
    )
    assert dict(plan_one.assignments["h1"]) == {"w-busy": 1}

    # Unsaturated high-pressure worker (6000 bps, 0/4 slots) vs quiet worker (0 bps, 0/4 slots):
    # w-quiet gets 3 slots (0%, 25%, 50% < 60%) before w-warm (60%) gets anything.
    w_warm = WorkerCapability(
        "w-warm", "cpu", frozenset(), 4, 0, pressure_bps=6000, pressure_saturated=False
    )
    w_quiet = WorkerCapability(
        "w-quiet", "cpu", frozenset(), 4, 0, pressure_bps=0, pressure_saturated=False
    )
    plan_three = allocate_portfolio(
        [hill], [w_warm, w_quiet], PoolHeadroom(10, 0), placement_strategy="spread"
    )
    assert dict(plan_three.assignments["h1"]) == {"w-quiet": 3}

    # Asking for 4 slots: 4th slot sees w-quiet at 75% vs w-warm at eff 60% -> routes 4th to w-warm.
    plan_four = allocate_portfolio(
        [HillSpec("h1", "p1", "cpu", min_slots=0, max_slots=4)],
        [w_warm, w_quiet],
        PoolHeadroom(10, 0),
        placement_strategy="spread",
    )
    assert dict(plan_four.assignments["h1"]) == {"w-quiet": 3, "w-warm": 1}


def test_spread_exact_integer_tie_breaking() -> None:
    hill = HillSpec("h1", "p1", "cpu", min_slots=0, max_slots=1)

    # Tie on eff_num/cap (both 5000 bps): lower raw slot utilization wins (1/4 beats 2/4).
    w_a = WorkerCapability("w-a", "cpu", frozenset(), 4, 2, pressure_bps=5000)
    w_b = WorkerCapability("w-b", "cpu", frozenset(), 4, 1, pressure_bps=5000)
    plan = allocate_portfolio([hill], [w_a, w_b], PoolHeadroom(1, 0), placement_strategy="spread")
    assert dict(plan.assignments["h1"]) == {"w-b": 1}

    # Tie on eff_num/cap (both 5000 bps) AND raw slot utilization (both 2/4): lower pressure_bps wins.
    w_c = WorkerCapability("w-c", "cpu", frozenset(), 4, 2, pressure_bps=4000)
    w_d = WorkerCapability("w-d", "cpu", frozenset(), 4, 2, pressure_bps=1000)
    plan2 = allocate_portfolio([hill], [w_c, w_d], PoolHeadroom(1, 0), placement_strategy="spread")
    assert dict(plan2.assignments["h1"]) == {"w-d": 1}

    # Tie on eff_num/cap (both 5000 bps), raw slot utilization (1/2 == 2/4), and pressure_bps (0):
    # (used, -free, worker_id) -> w-small (used=1) beats w-big (used=2).
    w_big = WorkerCapability("w-a-big", "cpu", frozenset(), 4, 2, pressure_bps=0)
    w_small = WorkerCapability("w-z-small", "cpu", frozenset(), 2, 1, pressure_bps=0)
    plan3 = allocate_portfolio(
        [hill], [w_big, w_small], PoolHeadroom(1, 0), placement_strategy="spread"
    )
    assert dict(plan3.assignments["h1"]) == {"w-z-small": 1}


def test_spread_fallback_when_all_workers_saturated() -> None:
    hill = HillSpec("h1", "p1", "cpu", min_slots=0, max_slots=3)
    w1 = WorkerCapability(
        "w1", "cpu", frozenset(), 2, 0, pressure_bps=9500, pressure_saturated=True
    )
    w2 = WorkerCapability(
        "w2", "cpu", frozenset(), 2, 0, pressure_bps=8200, pressure_saturated=True
    )
    plan = allocate_portfolio([hill], [w1, w2], PoolHeadroom(10, 0), placement_strategy="spread")
    assert plan.total_allocated == 3
    # w2 has lower pressure_bps (8200 < 9500), so w2 fills its 2 slots before w1 takes 1.
    assert dict(plan.assignments["h1"]) == {"w1": 1, "w2": 2}


def test_spread_zero_pressure_matches_legacy_s2e_exact_math() -> None:
    hills = [
        HillSpec("h1", "p1", "cpu", min_slots=1, max_slots=4, priority=3),
        HillSpec("h2", "p2", "cpu", min_slots=1, max_slots=4, priority=2),
    ]
    workers = [
        WorkerCapability("w1", "cpu", frozenset(), 4, 1),
        WorkerCapability("w2", "cpu", frozenset(), 8, 2),
        WorkerCapability("w3", "cpu", frozenset(), 2, 0),
    ]
    plan = allocate_portfolio(hills, workers, PoolHeadroom(5, 0), placement_strategy="spread")
    # w3 starts at 0/2 (0%), w1 at 1/4 (25%, used=1), w2 at 2/8 (25%, used=2).
    # Slot 1 (h1 min): w3 -> 1/2 (50%).
    # Slot 2 (h2 min): w1 (25%, used=1) beats w2 (25%, used=2) -> w1 becomes 2/4 (50%).
    # Slot 3 (h1 water-fill, midpoint 3/3 < 3/2): w2 at 2/8 (25%) -> 3/8 (37.5%).
    # Slot 4 (h2 water-fill, midpoint 3/2 < 5/3): w2 at 3/8 (37.5%) -> 4/8 (50%).
    # Slot 5 (h1 water-fill, midpoint 5/3 < 5/2): all at 50%; (used, -free, wid): w3(1,-1) < w1(2,-2) < w2(4,-4) -> w3.
    assert plan.total_allocated == 5
    assert dict(plan.assignments["h1"]) == {"w2": 1, "w3": 2}
    assert dict(plan.assignments["h2"]) == {"w1": 1, "w2": 1}


# ---------------------------------------------------------------------------
# 3. WorkerRegistry snapshot backward compatibility and heartbeat wiring
# ---------------------------------------------------------------------------


def test_registry_snapshot_backward_compat_and_roundtrip(tmp_path: Path) -> None:
    legacy_worker: dict[str, object] = {
        "worker_id": "legacy-w1",
        "url": "http://10.0.0.1:18910",
        "hardware": "cpu_firecracker",
        "tags": ["nvme"],
        "max_slots": 4,
        "active_slots": 1,
        "witness_only": False,
        "draining": False,
        "last_heartbeat_s": 1000.0,
        "metadata": {"daemon_id": "d-legacy"},
    }
    legacy_snapshot: dict[str, object] = {
        "schema_version": 1,
        "workers": [legacy_worker],
    }
    legacy_path = tmp_path / "legacy_snapshot.json"
    legacy_path.write_text(json.dumps(legacy_snapshot), encoding="utf-8")

    reg = WorkerRegistry.from_snapshot(legacy_path)
    rec = reg.get("legacy-w1")
    assert rec is not None
    assert rec.pressure_bps == 0
    assert rec.pressure_saturated is False
    cap = rec.to_capability(healthy=True)
    assert cap.pressure_bps == 0
    assert cap.pressure_saturated is False

    # Update pressure via heartbeat, then omit on subsequent heartbeat (preserves existing).
    assert reg.heartbeat(
        "legacy-w1",
        pressure_bps=7200,
        pressure_saturated=False,
        now=1005.0,
    )
    rec2 = reg.get("legacy-w1")
    assert rec2 is not None
    assert rec2.pressure_bps == 7200
    assert rec2.pressure_saturated is False

    assert reg.heartbeat("legacy-w1", now=1010.0)
    rec3 = reg.get("legacy-w1")
    assert rec3 is not None
    assert rec3.pressure_bps == 7200
    assert rec3.pressure_saturated is False

    # Round-trip save + load preserves exact pressure values.
    rt_path = tmp_path / "roundtrip_snapshot.json"
    reg.save_snapshot(rt_path)
    reg2 = WorkerRegistry.from_snapshot(rt_path)
    rec_rt = reg2.get("legacy-w1")
    assert rec_rt is not None
    assert rec_rt.pressure_bps == 7200
    assert rec_rt.pressure_saturated is False
    assert rec_rt.to_capability(healthy=True).pressure_bps == 7200

    # Malformed pressure fields in snapshot are rejected.
    bad_worker = dict(legacy_worker)
    bad_worker["pressure_bps"] = True
    bad_snap: dict[str, object] = {
        "schema_version": 1,
        "workers": [bad_worker],
    }
    bad_path = tmp_path / "bad_snapshot.json"
    bad_path.write_text(json.dumps(bad_snap), encoding="utf-8")
    with pytest.raises(ValueError, match="pressure_bps"):
        WorkerRegistry.from_snapshot(bad_path)


# ---------------------------------------------------------------------------
# 4. WorkerHealthPoller + PortfolioSupervisor + PortfolioDaemonApp end-to-end
# ---------------------------------------------------------------------------


def test_poller_and_supervisor_route_away_from_high_psi_worker() -> None:
    reg = WorkerRegistry()
    reg.register(
        WorkerRecord("w-noisy", "http://10.0.0.1:18910", "cpu", max_slots=4),
        now=100.0,
    )
    reg.register(
        WorkerRecord("w-quiet", "http://10.0.0.2:18910", "cpu", max_slots=4),
        now=100.0,
    )
    reg.register(
        WorkerRecord("w-bad-psi", "http://10.0.0.3:18910", "cpu", max_slots=4),
        now=100.0,
    )

    health_by_worker: dict[str, dict[str, object]] = {
        "w-noisy": {
            "ok": True,
            "max_slots": 4,
            "active_slots": 0,
            "host_pressure": compute_host_pressure(
                available=True, cpu_some_avg10=88.0, vcpus=8
            ).to_dict(),
        },
        "w-quiet": {
            "ok": True,
            "max_slots": 4,
            "active_slots": 0,
            "host_pressure": compute_host_pressure(
                available=True, cpu_some_avg10=1.0, vcpus=8
            ).to_dict(),
        },
        "w-bad-psi": {
            "ok": True,
            "max_slots": 4,
            "active_slots": 0,
            "host_pressure": {"available": True, "pressure_bps": True, "saturated": False},
        },
    }

    poller = WorkerHealthPoller(reg, probe=lambda w: health_by_worker[w.worker_id], timeout_s=2.0)
    updated = poller.poll(now=110.0)
    # w-bad-psi is rejected and its TTL is NOT refreshed.
    assert updated == 2
    bad_rec = reg.get("w-bad-psi")
    assert bad_rec is not None
    assert bad_rec.last_heartbeat_s == 100.0

    noisy_rec = reg.get("w-noisy")
    quiet_rec = reg.get("w-quiet")
    assert noisy_rec is not None and quiet_rec is not None
    assert noisy_rec.pressure_bps == 8800 and noisy_rec.pressure_saturated is True
    assert quiet_rec.pressure_bps == 100 and quiet_rec.pressure_saturated is False

    dispatched: list[tuple[str, str, str]] = []
    sup = PortfolioSupervisor(
        reg,
        dispatcher=lambda h, w, u: dispatched.append((h, w, u)),
        worker_ttl_s=60.0,
    )
    sup.register_hill(HillSpec("h-main", "p-main", "cpu", min_slots=0, max_slots=2))

    # Advance clock to 165.0 so w-bad-psi (last_heartbeat_s=100.0) is stale while
    # w-noisy and w-quiet (last_heartbeat_s=110.0) are healthy with equal 0/4 slots.
    result = sup.tick(headroom=PoolHeadroom(2, 0), now=165.0)
    assert result.plan.total_allocated == 2
    assert [w for _, w, _ in dispatched] == ["w-quiet", "w-quiet"]


def test_portfolio_cli_status_surfaces_pressure_and_bootstrap_unchanged() -> None:
    manifest = PortfolioManifest(
        hills=(
            HillConfig(
                hill_id="h1",
                problem_id="p1",
                required_hardware="cpu",
                max_slots=2,
            ),
        ),
        workers=(
            WorkerBootstrap(
                worker_id="w1",
                url="http://127.0.0.1:18911",
                hardware="cpu",
                max_slots=4,
            ),
        ),
    )
    now_s = time.time()
    app = PortfolioDaemonApp(manifest, dry_run=True, clock=lambda: now_s)
    assert app.registry.heartbeat(
        "w1",
        pressure_bps=3500,
        pressure_saturated=False,
        now=now_s,
    )
    status = app.status_snapshot()
    workers = cast(list[dict[str, object]], status["workers"])
    assert len(workers) == 1
    assert workers[0]["worker_id"] == "w1"
    assert workers[0]["pressure_bps"] == 3500
    assert workers[0]["pressure_saturated"] is False


# ---------------------------------------------------------------------------
# 5. worker_daemon._health() includes valid host_pressure
# ---------------------------------------------------------------------------


def test_worker_daemon_health_includes_valid_host_pressure(tmp_path: Path) -> None:
    daemon = ClusterWorkerDaemon(
        port=0,
        token="t" * 32,
        pool=FirecrackerSnapshotPool(ramdisk=tmp_path),
        repo_root=tmp_path,
        max_sessions=2,
    )
    health = daemon._health()  # pyright: ignore[reportPrivateUsage]
    assert "host_pressure" in health
    raw_pressure = health["host_pressure"]
    assert isinstance(raw_pressure, dict)
    pressure_obj = cast(dict[str, object], raw_pressure)
    assert set(pressure_obj) == EXPECTED_WIRE_KEYS
    bps, sat = parse_host_pressure(pressure_obj)
    assert 0 <= bps <= 10000
    assert isinstance(sat, bool)


def test_poller_rejects_explicit_null_and_contradictory_unavailable_before_ttl_update() -> None:
    reg = WorkerRegistry()
    worker_ids = (
        "w-null",
        "w-contra-both",
        "w-contra-bps",
        "w-contra-sat",
        "w-legacy-omitted",
        "w-unavail-clean",
    )
    for idx, wid in enumerate(worker_ids, start=1):
        reg.register(
            WorkerRecord(wid, f"http://10.0.0.{idx}:18910", "cpu", max_slots=4),
            now=100.0,
        )
        assert reg.heartbeat(
            wid,
            pressure_bps=4200,
            pressure_saturated=True,
            now=100.0,
        )

    health_by_worker: dict[str, dict[str, object]] = {
        "w-null": {
            "ok": True,
            "max_slots": 4,
            "active_slots": 0,
            "host_pressure": None,
        },
        "w-contra-both": {
            "ok": True,
            "max_slots": 4,
            "active_slots": 0,
            "host_pressure": {
                "available": False,
                "pressure_bps": 9000,
                "saturated": True,
            },
        },
        "w-contra-bps": {
            "ok": True,
            "max_slots": 4,
            "active_slots": 0,
            "host_pressure": {
                "available": False,
                "pressure_bps": 500,
            },
        },
        "w-contra-sat": {
            "ok": True,
            "max_slots": 4,
            "active_slots": 0,
            "host_pressure": {
                "available": False,
                "saturated": True,
            },
        },
        "w-legacy-omitted": {
            "ok": True,
            "max_slots": 4,
            "active_slots": 0,
        },
        "w-unavail-clean": {
            "ok": True,
            "max_slots": 4,
            "active_slots": 0,
            "host_pressure": {
                "available": False,
                "pressure_bps": 0,
                "saturated": False,
            },
        },
    }

    poller = WorkerHealthPoller(reg, probe=lambda w: health_by_worker[w.worker_id], timeout_s=2.0)
    updated = poller.poll(now=110.0)
    assert updated == 2

    for bad_wid in ("w-null", "w-contra-both", "w-contra-bps", "w-contra-sat"):
        rec = reg.get(bad_wid)
        assert rec is not None
        assert rec.last_heartbeat_s == 100.0
        assert rec.pressure_bps == 4200
        assert rec.pressure_saturated is True

    for ok_wid in ("w-legacy-omitted", "w-unavail-clean"):
        rec = reg.get(ok_wid)
        assert rec is not None
        assert rec.last_heartbeat_s == 110.0
        assert rec.pressure_bps == 0
        assert rec.pressure_saturated is False

    # Direct _update calls must also raise ValueError before touching registry state.
    snapshots = {snap.record.worker_id: snap for snap in reg.snapshot()}
    with pytest.raises(ValueError, match="JSON object"):
        poller._update(  # pyright: ignore[reportPrivateUsage]
            snapshots["w-null"],
            health_by_worker["w-null"],
            now=120.0,
        )
    with pytest.raises(ValueError, match="available is false"):
        poller._update(  # pyright: ignore[reportPrivateUsage]
            snapshots["w-contra-both"],
            health_by_worker["w-contra-both"],
            now=120.0,
        )
    null_rec = reg.get("w-null")
    contra_rec = reg.get("w-contra-both")
    assert null_rec is not None and contra_rec is not None
    assert null_rec.last_heartbeat_s == 100.0 and null_rec.pressure_bps == 4200
    assert contra_rec.last_heartbeat_s == 100.0 and contra_rec.pressure_bps == 4200


def test_sample_host_pressure_and_worker_daemon_health_fallback_resilience(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _boom_compute(**_kwargs: object) -> HostPressureSnapshot:
        raise RuntimeError("unexpected host_pressure failure")

    monkeypatch.setattr(host_pressure_mod, "compute_host_pressure", _boom_compute)
    fallback_snap = sample_host_pressure(proc_root=tmp_path, vcpus=4)
    assert fallback_snap.available is False
    assert fallback_snap.pressure_bps == 0
    assert fallback_snap.saturated is False
    assert fallback_snap.vcpus == 4

    def _boom_sample() -> HostPressureSnapshot:
        raise OverflowError("simulated sampler crash")

    monkeypatch.setattr(worker_daemon_mod, "sample_host_pressure", _boom_sample)
    daemon = ClusterWorkerDaemon(
        port=0,
        token="t" * 32,
        pool=FirecrackerSnapshotPool(ramdisk=tmp_path),
        repo_root=tmp_path,
        max_sessions=2,
    )
    health = daemon._health()  # pyright: ignore[reportPrivateUsage]
    assert health["ok"] is True
    assert health["host_pressure"] == HostPressureSnapshot(available=False).to_dict()
    assert parse_host_pressure(health["host_pressure"]) == (0, False)
