"""Unit tests for Layer-0 portfolio allocator and dynamic worker registry."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import random
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from swarmlab.cluster import registry as registry_mod
from swarmlab.cluster.registry import WorkerRecord, WorkerRegistry
from swarmlab.core.portfolio import (
    CREDIT_UNIT,
    AllocationPlan,
    HillSpec,
    PoolHeadroom,
    WorkerCapability,
    allocate_portfolio,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Validation tests (bool-as-int, URLs, slot bounds, negative counts, etc.)
# ---------------------------------------------------------------------------


def test_portfolio_rejects_bool_as_int_and_invalid_bounds() -> None:
    with pytest.raises(ValueError, match="max_slots"):
        WorkerCapability("w1", "cpu_firecracker", frozenset(), True, 0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="active_slots"):
        WorkerCapability("w1", "cpu_firecracker", frozenset(), 4, False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_slots"):
        WorkerCapability("w1", "cpu_firecracker", frozenset(), -1, 0)
    with pytest.raises(ValueError, match="active_slots"):
        WorkerCapability("w1", "cpu_firecracker", frozenset(), 4, -2)
    with pytest.raises(ValueError, match="active_slots"):
        WorkerCapability("w1", "cpu_firecracker", frozenset(), 2, 5)
    with pytest.raises(ValueError, match="worker_id"):
        WorkerCapability("   ", "cpu_firecracker", frozenset(), 4, 0)
    with pytest.raises(ValueError, match="hardware"):
        WorkerCapability("w1", " cpu_firecracker ", frozenset(), 4, 0)
    with pytest.raises(ValueError, match="tags"):
        WorkerCapability("w1", "cpu_firecracker", frozenset({""}), 4, 0)
    with pytest.raises(ValueError, match="tags"):
        WorkerCapability("w1", "cpu_firecracker", frozenset({" avx512"}), 4, 0)

    with pytest.raises(ValueError, match="required_hardware"):
        HillSpec("h1", "p1", "cpu_firecracker ")
    with pytest.raises(ValueError, match="required_tags"):
        HillSpec("h1", "p1", "cpu_firecracker", required_tags=frozenset({"nvme "}))
    with pytest.raises(ValueError, match="max_slots"):
        HillSpec("h1", "p1", "cpu_firecracker", min_slots=5, max_slots=4)
    with pytest.raises(ValueError, match="min_slots"):
        HillSpec("h1", "p1", "cpu_firecracker", min_slots=True, max_slots=4)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_slots"):
        HillSpec("h1", "p1", "cpu_firecracker", min_slots=0, max_slots=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="active_slots"):
        HillSpec("h1", "p1", "cpu_firecracker", active_slots=-1)
    with pytest.raises(ValueError, match="active_slots"):
        HillSpec("h1", "p1", "cpu_firecracker", active_slots=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="inference_tier"):
        HillSpec("h1", "p1", "cpu_firecracker", inference_tier="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="priority"):
        HillSpec("h1", "p1", "cpu_firecracker", priority=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="priority"):
        HillSpec("h1", "p1", "cpu_firecracker", priority=0)
    with pytest.raises(ValueError, match="priority"):
        HillSpec("h1", "p1", "cpu_firecracker", priority=101)
    with pytest.raises(ValueError, match="consecutive_stalls"):
        HillSpec("h1", "p1", "cpu_firecracker", consecutive_stalls=-1)
    with pytest.raises(ValueError, match="consecutive_stalls"):
        HillSpec("h1", "p1", "cpu_firecracker", consecutive_stalls=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="recent_improvements"):
        HillSpec("h1", "p1", "cpu_firecracker", recent_improvements=-1)
    with pytest.raises(ValueError, match="recent_improvements"):
        HillSpec("h1", "p1", "cpu_firecracker", recent_improvements=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="stall_pause_threshold"):
        HillSpec("h1", "p1", "cpu_firecracker", stall_pause_threshold=0)
    with pytest.raises(ValueError, match="stall_pause_threshold"):
        HillSpec("h1", "p1", "cpu_firecracker", stall_pause_threshold=True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="frontier_slots"):
        PoolHeadroom(True, 10)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="oss_slots"):
        PoolHeadroom(10, False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="frontier_slots"):
        PoolHeadroom(-1, 5)
    with pytest.raises(ValueError, match="oss_slots"):
        PoolHeadroom(5, -1)


def test_allocate_portfolio_rejects_duplicate_ids() -> None:
    h = HillSpec("dup", "p1", "cpu_firecracker")
    w = WorkerCapability("w1", "cpu_firecracker", frozenset(), 4, 0)
    headroom = PoolHeadroom(10, 10)

    with pytest.raises(ValueError, match="duplicate hill_id"):
        allocate_portfolio([h, h], [w], headroom)
    with pytest.raises(ValueError, match="duplicate worker_id"):
        allocate_portfolio([h], [w, w], headroom)


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "   ",
        "ftp://10.0.0.1:8080",
        "file:///etc/passwd",
        "http://",
        "https:///path",
        "http://10.0.0.1:99999",
        "http://10.0.0.1:notaport",
        "http://user:pass@10.0.0.1:8080",
        "http://10.0.0.1:8080/bad path",
        "http://10.0.0.1:8080\n",
    ],
)
def test_worker_record_rejects_invalid_urls(bad_url: str) -> None:
    with pytest.raises(ValueError, match="url"):
        WorkerRecord(worker_id="w1", url=bad_url, hardware="cpu_firecracker")


def test_worker_record_and_registry_reject_bool_and_negative_fields() -> None:
    with pytest.raises(ValueError, match="worker_id"):
        WorkerRecord(worker_id="", url="http://10.0.0.1:8080", hardware="cpu_firecracker")
    with pytest.raises(ValueError, match="max_slots"):
        WorkerRecord(
            worker_id="w1",
            url="http://10.0.0.1:8080",
            hardware="cpu_firecracker",
            max_slots=True,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="active_slots"):
        WorkerRecord(
            worker_id="w1",
            url="http://10.0.0.1:8080",
            hardware="cpu_firecracker",
            active_slots=-1,
        )
    with pytest.raises(ValueError, match="active_slots"):
        WorkerRecord(
            worker_id="w1",
            url="http://10.0.0.1:8080",
            hardware="cpu_firecracker",
            max_slots=2,
            active_slots=3,
        )
    with pytest.raises(ValueError, match="hardware"):
        WorkerRecord(
            worker_id="w1",
            url="http://10.0.0.1:8080",
            hardware=" cpu_firecracker",
        )
    with pytest.raises(ValueError, match="tags"):
        WorkerRecord(
            worker_id="w1",
            url="http://10.0.0.1:8080",
            hardware="cpu_firecracker",
            tags=frozenset({"nvme "}),
        )
    with pytest.raises(ValueError, match="last_heartbeat_s"):
        WorkerRecord(
            worker_id="w1",
            url="http://10.0.0.1:8080",
            hardware="cpu_firecracker",
            last_heartbeat_s=True,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="last_heartbeat_s"):
        WorkerRecord(
            worker_id="w1",
            url="http://10.0.0.1:8080",
            hardware="cpu_firecracker",
            last_heartbeat_s=float("nan"),
        )
    with pytest.raises(ValueError, match="metadata"):
        WorkerRecord(
            worker_id="w1",
            url="http://10.0.0.1:8080",
            hardware="cpu_firecracker",
            metadata={"k": 123},  # type: ignore[dict-item]
        )

    reg = WorkerRegistry()
    reg.register(
        WorkerRecord(worker_id="w1", url="https://w1.internal:8443", hardware="cpu_firecracker"),
        now=100.0,
    )
    with pytest.raises(ValueError, match="active_slots"):
        reg.heartbeat("w1", active_slots=True, now=105.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_slots"):
        reg.heartbeat("w1", max_slots=-1, now=105.0)
    with pytest.raises(ValueError, match="active_slots"):
        reg.heartbeat("w1", active_slots=5, max_slots=2, now=105.0)
    with pytest.raises(ValueError, match="active_slots"):
        reg.heartbeat("w1", active_slots=2, now=105.0)
    with pytest.raises(ValueError, match="min_free_slots"):
        reg.match("cpu_firecracker", min_free_slots=True, now=105.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ttl_s"):
        reg.active_workers(now=105.0, ttl_s=False)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Portfolio allocator behavior tests
# ---------------------------------------------------------------------------


def test_spread_cluster_across_both_phases_and_pack_compatibility() -> None:
    workers = [
        WorkerCapability(f"robot-swarm-{i}", "cpu_firecracker", frozenset(), 60, 0)
        for i in range(1, 6)
    ]
    hills = [HillSpec("h", "fp2", "cpu_firecracker", min_slots=3, max_slots=10)]
    budget = PoolHeadroom(10, 0)
    plan = allocate_portfolio(hills, workers, budget)
    assert plan.assignments["h"] == {w.worker_id: 2 for w in workers}
    for order in ([3, 1, 4, 0, 2], [4, 3, 2, 1, 0], [0, 1, 2, 3, 4]):
        assert allocate_portfolio(hills, [workers[i] for i in order], budget) == plan
    packed = allocate_portfolio(hills, reversed(workers), budget, placement_strategy="pack")
    assert packed.assignments["h"] == {"robot-swarm-1": 10}
    workers[0] = replace(workers[0], active_slots=4)
    partial = allocate_portfolio(hills, reversed(workers), PoolHeadroom(5, 0))
    assert partial.assignments["h"] == {
        "robot-swarm-2": 2,
        "robot-swarm-3": 1,
        "robot-swarm-4": 1,
        "robot-swarm-5": 1,
    }


@pytest.mark.parametrize("bad", ["", "Spread", "pack ", None, False, []])
def test_invalid_placement_strategy(bad: Any) -> None:
    with pytest.raises(ValueError, match="placement_strategy"):
        allocate_portfolio([], [], PoolHeadroom(0, 0), placement_strategy=bad)


def test_spread_exact_utilization_and_ties() -> None:
    hills = [HillSpec("h", "p", "cpu", max_slots=14)]
    workers = [
        WorkerCapability("a", "cpu", frozenset(), 10, 0),
        WorkerCapability("b", "cpu", frozenset(), 60, 0),
    ]
    assert allocate_portfolio(hills, workers, PoolHeadroom(1, 0)).assignments["h"] == {"b": 1}
    assert allocate_portfolio(hills, workers, PoolHeadroom(14, 0)).assignments["h"] == {
        "a": 2,
        "b": 12,
    }
    # Equal nonzero ratios favor fewer occupied slots, even against worker ID.
    tied = [replace(workers[0], worker_id="z", active_slots=1), replace(workers[1], active_slots=6)]
    assert allocate_portfolio(hills, tied, PoolHeadroom(1, 0)).assignments["h"] == {"z": 1}
    # Both ratios round to 0.5 as floats; the busier large worker is less utilized.
    n = 2**60
    close = [
        replace(workers[0], max_slots=2 * n, active_slots=n + 1),
        replace(workers[1], max_slots=4 * n, active_slots=2 * n),
    ]
    assert allocate_portfolio(hills, close, PoolHeadroom(1, 0)).assignments["h"] == {"b": 1}


def test_spread_compares_sinks_across_shortest_augmenting_paths() -> None:
    workers = [
        WorkerCapability("a", "cpu", frozenset("xy"), 2, 0),
        WorkerCapability("b", "cpu", frozenset("xz"), 4, 3),
        WorkerCapability("c", "cpu", frozenset("yz"), 3, 2),
    ]
    hills = [
        HillSpec(name, "p", "cpu", frozenset(tags), min_slots=1, max_slots=1)
        for name, tags in [("first", "x"), ("second", "y"), ("third", "xy")]
    ]
    plan = allocate_portfolio(hills, workers, PoolHeadroom(3, 0), placement_strategy="spread")
    assert plan.total_allocated == 3
    assert plan.assignments == {"first": {"a": 1}, "second": {"c": 1}, "third": {"a": 1}}
    _assert_assignment_invariants(plan, hills, workers)


def test_heterogeneous_hardware_and_worker_exclusion() -> None:
    workers = [
        WorkerCapability("cpu-1", "cpu_firecracker", frozenset({"nvme"}), 10, 2),
        WorkerCapability("cpu-drain", "cpu_firecracker", frozenset({"nvme"}), 10, 0, draining=True),
        WorkerCapability("cpu-dead", "cpu_firecracker", frozenset({"nvme"}), 10, 0, healthy=False),
        WorkerCapability(
            "cpu-witness", "cpu_firecracker", frozenset({"nvme"}), 10, 0, witness_only=True
        ),
        WorkerCapability("gpu-1", "gpu_rtx6000", frozenset({"cuda12", "rtx6000"}), 4, 1),
        WorkerCapability("lean-1", "formal_lean", frozenset({"lean4"}), 6, 0),
        # Full worker (active_slots == max_slots) contributes 0 free slots safely.
        WorkerCapability("lean-full", "formal_lean", frozenset({"lean4"}), 2, 2),
    ]
    hills = [
        HillSpec("h-cpu", "fp2", "cpu_firecracker", required_tags=frozenset({"nvme"}), max_slots=8),
        HillSpec(
            "h-gpu", "kernel", "gpu_rtx6000", required_tags=frozenset({"cuda12"}), max_slots=4
        ),
        HillSpec("h-lean", "thm", "formal_lean", required_tags=frozenset({"lean4"}), max_slots=6),
    ]

    plan = allocate_portfolio(hills, workers, PoolHeadroom(frontier_slots=20, oss_slots=50))
    assert isinstance(plan, AllocationPlan)
    assert plan.available_compute_by_hardware == {
        "cpu_firecracker": 8,
        "formal_lean": 6,
        "gpu_rtx6000": 3,
    }
    assert plan.slots_by_hill == {"h-cpu": 8, "h-gpu": 3, "h-lean": 6}
    assert plan.total_allocated == 17
    assert plan.paused_hills == ()
    assert plan.capped_by_inference is False


def test_tag_filtering_preserves_specialized_workers() -> None:
    workers = [
        WorkerCapability("w-spec", "cpu_firecracker", frozenset({"avx512", "nvme"}), 4, 0),
        WorkerCapability("w-gen", "cpu_firecracker", frozenset({"nvme"}), 4, 0),
    ]
    hills = [
        HillSpec(
            "h-general",
            "fp2-gen",
            "cpu_firecracker",
            required_tags=frozenset({"nvme"}),
            priority=50,
            max_slots=4,
        ),
        HillSpec(
            "h-avx",
            "fp2-avx",
            "cpu_firecracker",
            required_tags=frozenset({"avx512"}),
            priority=10,
            max_slots=4,
        ),
        HillSpec(
            "h-unmatched",
            "fp2-arm",
            "cpu_firecracker",
            required_tags=frozenset({"arm64"}),
            priority=99,
            max_slots=4,
        ),
    ]

    plan = allocate_portfolio(hills, workers, PoolHeadroom(frontier_slots=20, oss_slots=20))
    assert plan.slots_by_hill == {"h-avx": 4, "h-general": 4, "h-unmatched": 0}
    assert plan.total_allocated == 8
    assert plan.capped_by_inference is False


def test_plateau_auto_pause_and_explicit_pause() -> None:
    workers = [WorkerCapability("cpu-1", "cpu_firecracker", frozenset(), 12, 0)]
    hills = [
        HillSpec(
            "h-active",
            "p1",
            "cpu_firecracker",
            consecutive_stalls=11,
            stall_pause_threshold=12,
            max_slots=6,
        ),
        HillSpec(
            "h-stalled",
            "p2",
            "cpu_firecracker",
            consecutive_stalls=12,
            stall_pause_threshold=12,
            min_slots=4,
            max_slots=8,
        ),
        HillSpec("h-manual", "p3", "cpu_firecracker", paused=True, min_slots=2, max_slots=6),
    ]

    plan = allocate_portfolio(hills, workers, PoolHeadroom(frontier_slots=20, oss_slots=20))
    assert plan.paused_hills == ("h-manual", "h-stalled")
    assert plan.slots_by_hill == {"h-active": 6, "h-manual": 0, "h-stalled": 0}
    assert plan.total_allocated == 6
    assert plan.capped_by_inference is False


def test_priority_improvements_stalls_and_min_slots_ordering() -> None:
    workers = [WorkerCapability("cpu-1", "cpu_firecracker", frozenset(), 12, 0)]
    # Effective scores:
    # h-hot:    10 * (1 + 3) / (1 + 0) = 40.0
    # h-steady: 20 * (1 + 0) / (1 + 0) = 20.0
    # h-cold:   20 * (1 + 0) / (1 + 3) =  5.0
    hills = [
        HillSpec(
            "h-cold",
            "p1",
            "cpu_firecracker",
            priority=20,
            consecutive_stalls=3,
            min_slots=1,
            max_slots=10,
        ),
        HillSpec(
            "h-hot",
            "p2",
            "cpu_firecracker",
            priority=10,
            recent_improvements=3,
            min_slots=2,
            max_slots=10,
        ),
        HillSpec("h-steady", "p3", "cpu_firecracker", priority=20, min_slots=1, max_slots=10),
    ]

    plan = allocate_portfolio(hills, workers, PoolHeadroom(frontier_slots=50, oss_slots=50))
    # Phase 1: min_slots -> hot=2, steady=1, cold=1 (4 used, 8 remaining).
    # Midpoints on all 12 slots: the fourth steady (3.5/4) precedes both
    # the eighth hot (7.5/8) and the second cold (1.5/1).
    assert plan.slots_by_hill == {"h-cold": 1, "h-hot": 7, "h-steady": 4}
    assert plan.total_allocated == 12
    assert plan.capped_by_inference is False

    # Determinism regardless of input ordering.
    plan_rev = allocate_portfolio(list(reversed(hills)), workers, PoolHeadroom(50, 50))
    assert plan_rev == plan


def test_tie_break_by_hill_id_when_scores_equal() -> None:
    workers = [WorkerCapability("cpu-1", "cpu_firecracker", frozenset(), 3, 0)]
    hills = [
        HillSpec("hill-c", "p3", "cpu_firecracker", priority=10, min_slots=2, max_slots=4),
        HillSpec("hill-a", "p1", "cpu_firecracker", priority=10, min_slots=2, max_slots=4),
        HillSpec("hill-b", "p2", "cpu_firecracker", priority=10, min_slots=2, max_slots=4),
    ]

    plan = allocate_portfolio(hills, workers, PoolHeadroom(frontier_slots=10, oss_slots=10))
    # hill-a gets min_slots=2 first, hill-b gets remaining 1, hill-c gets 0.
    assert plan.slots_by_hill == {"hill-a": 2, "hill-b": 1, "hill-c": 0}
    assert plan.total_allocated == 3
    assert plan.capped_by_inference is False


def test_inference_headroom_capping_phase1_and_phase2() -> None:
    workers = [
        WorkerCapability("cpu-1", "cpu_firecracker", frozenset(), 20, 0),
        WorkerCapability("gpu-1", "gpu_rtx6000", frozenset(), 8, 0),
    ]
    hills = [
        HillSpec("h-cpu", "p1", "cpu_firecracker", priority=30, min_slots=2, max_slots=12),
        HillSpec("h-gpu", "p2", "gpu_rtx6000", priority=10, min_slots=2, max_slots=8),
    ]

    # Phase 2 capped by inference headroom (total 8 < 20 demand and 28 compute).
    plan_p2 = allocate_portfolio(hills, workers, PoolHeadroom(frontier_slots=3, oss_slots=5))
    # Phase 1: h-cpu=2, h-gpu=2 (4 left). Phase 2 reaches 30:10 over all eight slots.
    assert plan_p2.slots_by_hill == {"h-cpu": 6, "h-gpu": 2}
    assert plan_p2.total_allocated == 8
    assert plan_p2.capped_by_inference is True

    # Phase 1 capped by inference headroom (only 3 slots total; h-cpu outscores h-gpu).
    plan_p1 = allocate_portfolio(hills, workers, PoolHeadroom(frontier_slots=2, oss_slots=1))
    assert plan_p1.slots_by_hill == {"h-cpu": 2, "h-gpu": 1}
    assert plan_p1.total_allocated == 3
    assert plan_p1.capped_by_inference is True

    # Exact fit where headroom equals total demand (20 == 12 + 8): inference did not cap.
    plan_exact = allocate_portfolio(hills, workers, PoolHeadroom(frontier_slots=10, oss_slots=10))
    assert plan_exact.slots_by_hill == {"h-cpu": 12, "h-gpu": 8}
    assert plan_exact.total_allocated == 20
    assert plan_exact.capped_by_inference is False

    # Zero headroom with available compute and demand -> capped.
    plan_zero = allocate_portfolio(hills, workers, PoolHeadroom(frontier_slots=0, oss_slots=0))
    assert plan_zero.total_allocated == 0
    assert plan_zero.capped_by_inference is True

    # Zero headroom with zero compute -> compute bound, not inference capped.
    plan_no_compute = allocate_portfolio(hills, [], PoolHeadroom(frontier_slots=0, oss_slots=0))
    assert plan_no_compute.total_allocated == 0
    assert plan_no_compute.capped_by_inference is False


def test_allocator_invariants_across_complex_waterfilling() -> None:
    workers = [
        WorkerCapability("cpu-a", "cpu_firecracker", frozenset({"avx512"}), 6, 1),
        WorkerCapability("cpu-b", "cpu_firecracker", frozenset(), 6, 0),
        WorkerCapability("gpu-a", "gpu_rtx6000", frozenset({"cuda12"}), 2, 0),
    ]
    hills = [
        HillSpec(
            "h-gpu",
            "g1",
            "gpu_rtx6000",
            required_tags=frozenset({"cuda12"}),
            priority=80,
            max_slots=8,
        ),
        HillSpec(
            "h-avx",
            "c1",
            "cpu_firecracker",
            required_tags=frozenset({"avx512"}),
            priority=30,
            max_slots=8,
        ),
        HillSpec("h-gen", "c2", "cpu_firecracker", priority=10, max_slots=8),
    ]
    headroom = PoolHeadroom(frontier_slots=4, oss_slots=6)  # 10 total

    plan = allocate_portfolio(hills, workers, headroom)
    # GPU hits hardware cap at 2; remaining 8 inference slots go to CPU hills 30:10 -> 6:2,
    # where h-avx is capped by w-avx free_slots (5), spilling remaining 1 to h-gen -> 5 and 3!
    assert plan.slots_by_hill == {"h-avx": 5, "h-gen": 3, "h-gpu": 2}
    assert plan.total_allocated == 10
    assert plan.capped_by_inference is True
    for hill in hills:
        assert 0 <= plan.slots_by_hill[hill.hill_id] <= hill.max_slots


# ---------------------------------------------------------------------------
# Dynamic WorkerRegistry tests
# ---------------------------------------------------------------------------


def test_registry_lifecycle_autojoin_heartbeat_ttl_drain_and_match() -> None:
    reg = WorkerRegistry()

    meta_in = {"region": "fsn1"}
    w1 = WorkerRecord(
        worker_id="robot-1",
        url="http://10.0.0.1:8080",
        hardware="cpu_firecracker",
        tags=frozenset({"avx512", "nvme"}),
        max_slots=16,
        active_slots=4,
        metadata=meta_in,
    )
    stored = reg.register(w1, now=1000.0)
    # Mutating caller's metadata dict must not affect registry state.
    meta_in["region"] = "mutated"
    assert stored.metadata == {"region": "fsn1"}
    assert reg.get("robot-1") is not None
    assert reg.get("robot-1") == stored

    # Idempotent upsert updates worker metadata cleanly.
    reg.register(
        WorkerRecord(
            worker_id="robot-2",
            url="https://10.0.0.2:8443",
            hardware="cpu_firecracker",
            tags=frozenset({"nvme"}),
            max_slots=16,
            active_slots=2,
        ),
        now=1000.0,
    )
    reg.register(
        WorkerRecord(
            worker_id="witness-1",
            url="http://10.0.0.3:8080",
            hardware="cpu_firecracker",
            tags=frozenset({"nvme"}),
            max_slots=8,
            active_slots=0,
            witness_only=True,
        ),
        now=1000.0,
    )

    # Match sorts by free_slots desc (robot-2 has 14, robot-1 has 12), excludes witness_only by default.
    matched = reg.match(
        "cpu_firecracker", required_tags=frozenset({"nvme"}), now=1020.0, ttl_s=60.0
    )
    assert [w.worker_id for w in matched] == ["robot-2", "robot-1"]

    # Opt-in include_witness_only=True includes witness-1.
    matched_with_witness = reg.match(
        "cpu_firecracker",
        required_tags=frozenset({"nvme"}),
        now=1020.0,
        ttl_s=60.0,
        include_witness_only=True,
    )
    assert [w.worker_id for w in matched_with_witness] == ["robot-2", "robot-1", "witness-1"]

    # Heartbeat refreshes timestamp and slot counts; unknown worker returns False.
    assert reg.heartbeat("missing", active_slots=1, now=1050.0) is False
    assert reg.heartbeat("robot-1", active_slots=1, max_slots=20, now=1050.0) is True

    # At now=1061.0 with ttl_s=60.0: robot-2 and witness-1 (last hb 1000.0) are stale (> 60s),
    # while robot-1 (last hb 1050.0) is healthy.
    active = reg.active_workers(now=1061.0, ttl_s=60.0)
    assert [w.worker_id for w in active] == ["robot-1"]
    assert active[0].active_slots == 1
    assert active[0].max_slots == 20

    caps = {c.worker_id: c for c in reg.capabilities(now=1061.0, ttl_s=60.0)}
    assert caps["robot-1"].healthy is True
    assert caps["robot-2"].healthy is False
    assert caps["witness-1"].healthy is False
    assert caps["witness-1"].witness_only is True

    # Exact TTL boundary: now=1060.0 -> 1060 - 1000 == 60.0 <= 60.0 -> still healthy.
    caps_boundary = {c.worker_id: c for c in reg.capabilities(now=1060.0, ttl_s=60.0)}
    assert caps_boundary["robot-2"].healthy is True

    # Preemption drain lifecycle: stops new assignments while preserving active_slots.
    assert reg.mark_draining("missing", reason="spot") is False
    assert reg.mark_draining("robot-1", reason="spot_preemption") is True
    draining_rec = reg.get("robot-1")
    assert draining_rec is not None
    assert draining_rec.draining is True
    assert draining_rec.active_slots == 1
    assert draining_rec.metadata["drain_reason"] == "spot_preemption"
    assert reg.active_workers(now=1055.0, ttl_s=60.0) == [
        reg.get("robot-2"),
        reg.get("witness-1"),
    ]
    assert reg.match("cpu_firecracker", now=1055.0, ttl_s=60.0) == [reg.get("robot-2")]

    # Draining worker finishes in-flight work via heartbeat, then deregisters.
    assert reg.heartbeat("robot-1", active_slots=0, now=1056.0) is True
    drained_rec = reg.get("robot-1")
    assert drained_rec is not None
    assert drained_rec.draining is True
    assert drained_rec.active_slots == 0
    assert reg.deregister("robot-1") is True
    assert reg.deregister("robot-1") is False
    assert reg.get("robot-1") is None


def test_registry_and_allocator_integration() -> None:
    reg = WorkerRegistry()
    reg.register(
        WorkerRecord(
            worker_id="gpu-spot-1",
            url="http://10.0.1.1:8080",
            hardware="gpu_rtx6000",
            tags=frozenset({"cuda12"}),
            max_slots=4,
            active_slots=0,
        ),
        now=500.0,
    )
    reg.register(
        WorkerRecord(
            worker_id="cpu-node-1",
            url="http://10.0.0.1:8080",
            hardware="cpu_firecracker",
            tags=frozenset({"nvme"}),
            max_slots=8,
            active_slots=2,
        ),
        now=500.0,
    )

    hills = [
        HillSpec(
            "h-gpu", "kernel", "gpu_rtx6000", required_tags=frozenset({"cuda12"}), max_slots=4
        ),
        HillSpec("h-cpu", "fp2", "cpu_firecracker", required_tags=frozenset({"nvme"}), max_slots=8),
    ]
    headroom = PoolHeadroom(frontier_slots=10, oss_slots=10)

    plan_before = allocate_portfolio(hills, reg.capabilities(now=510.0, ttl_s=60.0), headroom)
    assert plan_before.slots_by_hill == {"h-cpu": 6, "h-gpu": 4}

    # Spot preemption triggers drain on GPU node -> allocator immediately drops GPU hill to 0.
    reg.mark_draining("gpu-spot-1", reason="aws_spot_2min_notice")
    plan_after = allocate_portfolio(hills, reg.capabilities(now=511.0, ttl_s=60.0), headroom)
    assert plan_after.slots_by_hill == {"h-cpu": 6, "h-gpu": 0}
    assert plan_after.available_compute_by_hardware == {"cpu_firecracker": 6}


def test_registry_thread_safety_under_concurrent_heartbeats() -> None:
    reg = WorkerRegistry()
    worker_count = 8
    iterations = 150
    for idx in range(worker_count):
        reg.register(
            WorkerRecord(
                worker_id=f"w-{idx}",
                url=f"http://10.0.0.{idx + 1}:8080",
                hardware="cpu_firecracker",
                tags=frozenset({"nvme"}),
                max_slots=16,
                active_slots=0,
            ),
            now=1000.0,
        )

    errors: list[BaseException] = []
    barrier = threading.Barrier(worker_count + 2)

    def heartbeat_worker(worker_idx: int) -> None:
        try:
            barrier.wait()
            for step in range(iterations):
                ok = reg.heartbeat(
                    f"w-{worker_idx}",
                    active_slots=step % 16,
                    now=1000.0 + float(step),
                )
                assert ok
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    def reader_worker() -> None:
        try:
            barrier.wait()
            for _ in range(iterations):
                now = 1000.0 + float(iterations)
                caps = reg.capabilities(now=now, ttl_s=200.0)
                assert len(caps) == worker_count
                matched = reg.match("cpu_firecracker", min_free_slots=0, now=now, ttl_s=200.0)
                assert len(matched) == worker_count
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [
        threading.Thread(target=heartbeat_worker, args=(i,)) for i in range(worker_count)
    ] + [threading.Thread(target=reader_worker) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)
        assert not t.is_alive()

    assert errors == []
    for idx in range(worker_count):
        rec = reg.get(f"w-{idx}")
        assert rec is not None
        assert rec.last_heartbeat_s == 1000.0 + float(iterations - 1)


def test_registry_atomic_snapshot_roundtrip_and_safety(tmp_path: Path) -> None:
    snap_path = tmp_path / "state" / "workers.json"
    reg = WorkerRegistry()
    reg.register(
        WorkerRecord(
            worker_id="cpu-1",
            url="http://10.0.0.1:8080",
            hardware="cpu_firecracker",
            tags=frozenset({"avx512", "nvme"}),
            max_slots=32,
            active_slots=7,
            witness_only=False,
            draining=False,
            metadata={"host": "robot-swarm-1"},
        ),
        now=1700000000.5,
    )
    reg.register(
        WorkerRecord(
            worker_id="gpu-1",
            url="https://gpu1.internal:8443",
            hardware="gpu_rtx6000",
            tags=frozenset({"cuda12"}),
            max_slots=4,
            active_slots=2,
            witness_only=False,
            draining=True,
            metadata={"drain_reason": "preempt"},
        ),
        now=1700000001.25,
    )

    saved = reg.save_snapshot(snap_path)
    assert saved == snap_path
    assert snap_path.is_file()
    # No lingering temporary files in snapshot directory.
    assert [p.name for p in snap_path.parent.iterdir()] == ["workers.json"]

    restored = WorkerRegistry.from_snapshot(snap_path)
    assert restored.list_workers() == reg.list_workers()

    # Reject symlink on load and save.
    link_path = tmp_path / "state" / "workers-link.json"
    os.symlink(snap_path, link_path)
    with pytest.raises(ValueError, match="symlink"):
        restored.load_snapshot(link_path)
    with pytest.raises(ValueError, match="symlink"):
        reg.save_snapshot(link_path)

    # Corrupt JSON / schema / duplicate worker IDs raise ValueError without clobbering existing state.
    corrupt_cases: list[tuple[str, str]] = [
        ("bad_json.json", "{not valid json"),
        ("bad_root.json", "[]"),
        ("bad_version.json", json.dumps({"schema_version": 99, "workers": []})),
        ("bool_version.json", json.dumps({"schema_version": True, "workers": []})),
        ("bad_workers.json", json.dumps({"schema_version": 1, "workers": {}})),
        (
            "bad_url.json",
            json.dumps(
                {
                    "schema_version": 1,
                    "workers": [
                        {
                            "worker_id": "w1",
                            "url": "ftp://invalid",
                            "hardware": "cpu",
                            "tags": [],
                            "max_slots": 4,
                            "active_slots": 0,
                            "witness_only": False,
                            "draining": False,
                            "last_heartbeat_s": 1.0,
                            "metadata": {},
                        }
                    ],
                }
            ),
        ),
        (
            "dup_ids.json",
            json.dumps(
                {
                    "schema_version": 1,
                    "workers": [
                        {
                            "worker_id": "w1",
                            "url": "http://10.0.0.1:8080",
                            "hardware": "cpu",
                            "tags": [],
                            "max_slots": 4,
                            "active_slots": 0,
                            "witness_only": False,
                            "draining": False,
                            "last_heartbeat_s": 1.0,
                            "metadata": {},
                        },
                        {
                            "worker_id": "w1",
                            "url": "http://10.0.0.2:8080",
                            "hardware": "cpu",
                            "tags": [],
                            "max_slots": 4,
                            "active_slots": 0,
                            "witness_only": False,
                            "draining": False,
                            "last_heartbeat_s": 2.0,
                            "metadata": {},
                        },
                    ],
                }
            ),
        ),
    ]
    before_workers = restored.list_workers()
    for name, content in corrupt_cases:
        bad_file = tmp_path / name
        bad_file.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError):
            restored.load_snapshot(bad_file)
        assert restored.list_workers() == before_workers


# ---------------------------------------------------------------------------
# Round 2 regression tests (B1-B3, augmenting-path matching, clock/snapshot/FD)
# ---------------------------------------------------------------------------


def _assert_assignment_invariants(
    plan: AllocationPlan,
    hills: list[HillSpec],
    workers: list[WorkerCapability],
) -> None:
    hill_map = {h.hill_id: h for h in hills}
    worker_map = {w.worker_id: w for w in workers}
    used_by_worker: dict[str, int] = {}

    assert set(plan.assignments.keys()) == set(plan.slots_by_hill.keys())
    for hill_id, worker_slots in plan.assignments.items():
        assert sum(worker_slots.values()) == plan.slots_by_hill[hill_id]
        hill = hill_map[hill_id]
        for worker_id, count in worker_slots.items():
            assert count > 0
            worker = worker_map[worker_id]
            assert worker.is_rollout_eligible
            assert worker.hardware == hill.required_hardware
            assert hill.required_tags <= worker.tags
            used_by_worker[worker_id] = used_by_worker.get(worker_id, 0) + count

    for worker in workers:
        assert used_by_worker.get(worker.worker_id, 0) <= worker.free_slots


def test_overlapping_tags_augmenting_path_matching_satisfies_both_hills() -> None:
    """Astra B1: greedy fewer-tags selection fails; augmenting-path matching satisfies both."""
    workers = [
        WorkerCapability("w-xy", "cpu_firecracker", frozenset({"x", "y"}), 1, 0),
        WorkerCapability("w-xzw", "cpu_firecracker", frozenset({"x", "z", "w"}), 1, 0),
    ]
    hills = [
        HillSpec(
            "h-a",
            "p1",
            "cpu_firecracker",
            required_tags=frozenset({"x"}),
            priority=50,
            min_slots=1,
            max_slots=1,
        ),
        HillSpec(
            "h-b",
            "p2",
            "cpu_firecracker",
            required_tags=frozenset({"x", "y"}),
            priority=10,
            min_slots=1,
            max_slots=1,
        ),
    ]

    plan = allocate_portfolio(hills, workers, PoolHeadroom(frontier_slots=4, oss_slots=4))
    assert plan.slots_by_hill == {"h-a": 1, "h-b": 1}
    assert plan.assignments == {"h-a": {"w-xzw": 1}, "h-b": {"w-xy": 1}}
    assert plan.total_allocated == 2
    assert plan.capped_by_inference is False
    _assert_assignment_invariants(plan, hills, workers)

    # Identical deterministic result regardless of input order.
    plan_rev = allocate_portfolio(
        list(reversed(hills)),
        list(reversed(workers)),
        PoolHeadroom(frontier_slots=4, oss_slots=4),
    )
    assert plan_rev == plan

    # 3-hop augmenting chain across overlapping tag subsets.
    chain_workers = [
        WorkerCapability("w-ab", "cpu_firecracker", frozenset({"a", "b"}), 1, 0),
        WorkerCapability("w-ac", "cpu_firecracker", frozenset({"a", "c"}), 1, 0),
        WorkerCapability("w-cd", "cpu_firecracker", frozenset({"c", "d", "e"}), 1, 0),
    ]
    chain_hills = [
        HillSpec(
            "h-1",
            "p1",
            "cpu_firecracker",
            required_tags=frozenset({"c"}),
            priority=90,
            min_slots=1,
            max_slots=1,
        ),
        HillSpec(
            "h-2",
            "p2",
            "cpu_firecracker",
            required_tags=frozenset({"a"}),
            priority=50,
            min_slots=1,
            max_slots=1,
        ),
        HillSpec(
            "h-3",
            "p3",
            "cpu_firecracker",
            required_tags=frozenset({"a", "b"}),
            priority=10,
            min_slots=1,
            max_slots=1,
        ),
    ]
    chain_plan = allocate_portfolio(
        chain_hills, chain_workers, PoolHeadroom(frontier_slots=5, oss_slots=5)
    )
    assert chain_plan.slots_by_hill == {"h-1": 1, "h-2": 1, "h-3": 1}
    assert chain_plan.assignments == {
        "h-1": {"w-cd": 1},
        "h-2": {"w-ac": 1},
        "h-3": {"w-ab": 1},
    }
    _assert_assignment_invariants(chain_plan, chain_hills, chain_workers)


def test_concrete_assignments_avx512_probe_and_plan_immutability() -> None:
    """Opus B1: concrete per-worker placements + read-only AllocationPlan mappings."""
    workers = [
        WorkerCapability("w-avx", "cpu_firecracker", frozenset({"avx512"}), 4, 0),
        WorkerCapability("w-plain", "cpu_firecracker", frozenset(), 2, 0),
    ]
    hills = [
        HillSpec("h-gen", "p1", "cpu_firecracker", priority=50, max_slots=2),
        HillSpec(
            "h-avx",
            "p2",
            "cpu_firecracker",
            required_tags=frozenset({"avx512"}),
            priority=10,
            max_slots=4,
        ),
    ]

    plan = allocate_portfolio(hills, workers, PoolHeadroom(frontier_slots=10, oss_slots=10))
    assert plan.slots_by_hill == {"h-avx": 4, "h-gen": 2}
    assert plan.assignments == {"h-avx": {"w-avx": 4}, "h-gen": {"w-plain": 2}}
    _assert_assignment_invariants(plan, hills, workers)

    # Verify read-only immutability on all returned mappings.
    with pytest.raises(TypeError):
        plan.slots_by_hill["h-gen"] = 99  # type: ignore[index]
    with pytest.raises(TypeError):
        plan.assignments["h-gen"] = {}  # type: ignore[index]
    with pytest.raises(TypeError):
        plan.assignments["h-gen"]["w-plain"] = 99  # type: ignore[index]
    with pytest.raises(TypeError):
        plan.available_compute_by_hardware["cpu_firecracker"] = 99  # type: ignore[index]

    # When h-gen wants 4 slots, it fills w-plain (2) and spills 2 onto w-avx,
    # leaving 2 on w-avx for h-avx while preserving all capacity invariants.
    hills_spill = [
        HillSpec("h-gen", "p1", "cpu_firecracker", priority=50, max_slots=4),
        HillSpec(
            "h-avx",
            "p2",
            "cpu_firecracker",
            required_tags=frozenset({"avx512"}),
            priority=10,
            max_slots=4,
        ),
    ]
    plan_spill = allocate_portfolio(
        hills_spill, workers, PoolHeadroom(frontier_slots=10, oss_slots=10)
    )
    assert plan_spill.slots_by_hill == {"h-avx": 2, "h-gen": 4}
    assert plan_spill.assignments == {
        "h-avx": {"w-avx": 2},
        "h-gen": {"w-avx": 2, "w-plain": 2},
    }
    _assert_assignment_invariants(plan_spill, hills_spill, workers)


def test_multitick_hill_active_slots_and_remaining_bounds() -> None:
    """Opus B2: active_slots prevents re-granting min_slots or exceeding max_slots."""
    workers = [WorkerCapability("cpu-1", "cpu_firecracker", frozenset(), 10, 0)]

    # Hill already at or above max_slots receives 0 new slots.
    saturated = [
        HillSpec("h-at-max", "p1", "cpu_firecracker", min_slots=2, max_slots=4, active_slots=4),
        HillSpec("h-over-max", "p2", "cpu_firecracker", min_slots=1, max_slots=3, active_slots=5),
    ]
    plan_sat = allocate_portfolio(saturated, workers, PoolHeadroom(frontier_slots=5, oss_slots=5))
    assert plan_sat.slots_by_hill == {"h-at-max": 0, "h-over-max": 0}
    assert plan_sat.assignments == {"h-at-max": {}, "h-over-max": {}}
    assert plan_sat.total_allocated == 0
    assert plan_sat.capped_by_inference is False

    # Hill with active_slots >= min_slots needs 0 in Phase 1, letting a lower-priority
    # hill satisfy its unmet min_slots first, then still participates in Phase 2 up to max_need.
    phase_hills = [
        HillSpec(
            "h-high",
            "p1",
            "cpu_firecracker",
            priority=80,
            min_slots=2,
            max_slots=6,
            active_slots=2,
        ),
        HillSpec(
            "h-low",
            "p2",
            "cpu_firecracker",
            priority=10,
            min_slots=2,
            max_slots=6,
            active_slots=0,
        ),
    ]
    plan_phase = allocate_portfolio(
        phase_hills,
        [WorkerCapability("cpu-1", "cpu_firecracker", frozenset(), 3, 0)],
        PoolHeadroom(frontier_slots=10, oss_slots=10),
    )
    # Phase 1 grants 2 to h-low (h-high has min_need=0); Phase 2 grants remaining 1 to h-high.
    assert plan_phase.slots_by_hill == {"h-high": 1, "h-low": 2}
    _assert_assignment_invariants(
        plan_phase, phase_hills, [WorkerCapability("cpu-1", "cpu_firecracker", frozenset(), 3, 0)]
    )

    # Multi-tick simulation advancing active_slots never exceeds max_slots or re-grants min_slots.
    sim_hills = [
        HillSpec("h-a", "p1", "cpu_firecracker", priority=30, min_slots=2, max_slots=5),
        HillSpec("h-b", "p2", "cpu_firecracker", priority=10, min_slots=1, max_slots=3),
    ]
    worker_active = 0
    for _tick in range(6):
        sim_workers = [WorkerCapability("cpu-1", "cpu_firecracker", frozenset(), 10, worker_active)]
        tick_plan = allocate_portfolio(
            sim_hills, sim_workers, PoolHeadroom(frontier_slots=2, oss_slots=0)
        )
        _assert_assignment_invariants(tick_plan, sim_hills, sim_workers)
        sim_hills = [
            replace(h, active_slots=h.active_slots + tick_plan.slots_by_hill[h.hill_id])
            for h in sim_hills
        ]
        worker_active += tick_plan.total_allocated
        for h in sim_hills:
            assert h.active_slots <= h.max_slots

    assert {h.hill_id: h.active_slots for h in sim_hills} == {"h-a": 5, "h-b": 3}
    # Next tick dispatches 0 new slots and is not inference-capped.
    final_workers = [WorkerCapability("cpu-1", "cpu_firecracker", frozenset(), 10, worker_active)]
    final_plan = allocate_portfolio(
        sim_hills, final_workers, PoolHeadroom(frontier_slots=0, oss_slots=0)
    )
    assert final_plan.slots_by_hill == {"h-a": 0, "h-b": 0}
    assert final_plan.capped_by_inference is False


def test_inference_tier_isolation_and_oss_first_for_any() -> None:
    """Opus B3 & N5: separate frontier/oss budgets, any->oss-first, per-tier inference cap."""
    workers = [WorkerCapability("cpu-1", "cpu_firecracker", frozenset(), 20, 0)]
    headroom = PoolHeadroom(frontier_slots=1, oss_slots=9)

    # Frontier hill capped at 1 while OSS hill gets up to 9.
    hills_split = [
        HillSpec(
            "h-frontier",
            "p1",
            "cpu_firecracker",
            priority=50,
            max_slots=8,
            inference_tier="frontier",
        ),
        HillSpec(
            "h-oss",
            "p2",
            "cpu_firecracker",
            priority=10,
            max_slots=9,
            inference_tier="oss",
        ),
    ]
    plan_split = allocate_portfolio(hills_split, workers, headroom)
    assert plan_split.slots_by_hill == {"h-frontier": 1, "h-oss": 9}
    assert plan_split.capped_by_inference is True
    _assert_assignment_invariants(plan_split, hills_split, workers)

    # Even when OSS headroom still has leftover slots, frontier hill hitting 0 sets capped_by_inference.
    hills_partial_oss = [
        HillSpec(
            "h-frontier",
            "p1",
            "cpu_firecracker",
            priority=50,
            max_slots=4,
            inference_tier="frontier",
        ),
        HillSpec(
            "h-oss",
            "p2",
            "cpu_firecracker",
            priority=10,
            max_slots=3,
            inference_tier="oss",
        ),
    ]
    plan_partial = allocate_portfolio(hills_partial_oss, workers, headroom)
    assert plan_partial.slots_by_hill == {"h-frontier": 1, "h-oss": 3}
    assert plan_partial.capped_by_inference is True

    # "any" hill consumes OSS headroom first, preserving frontier headroom for frontier-only hills.
    hills_any_and_frontier = [
        HillSpec(
            "h-any",
            "p1",
            "cpu_firecracker",
            priority=80,
            min_slots=5,
            max_slots=5,
            inference_tier="any",
        ),
        HillSpec(
            "h-frontier",
            "p2",
            "cpu_firecracker",
            priority=10,
            max_slots=2,
            inference_tier="frontier",
        ),
    ]
    plan_any_preserve = allocate_portfolio(hills_any_and_frontier, workers, headroom)
    assert plan_any_preserve.slots_by_hill == {"h-any": 5, "h-frontier": 1}
    assert plan_any_preserve.capped_by_inference is True

    # "any" hill alone can draw all 9 OSS + 1 frontier = 10 slots.
    hills_any_only = [
        HillSpec("h-any", "p1", "cpu_firecracker", max_slots=10, inference_tier="any")
    ]
    plan_any_all = allocate_portfolio(hills_any_only, workers, headroom)
    assert plan_any_all.slots_by_hill == {"h-any": 10}
    assert plan_any_all.capped_by_inference is False

    # Opus R2 B3 regression #1 (Phase 1): high-priority "any" hill must not starve an "oss" hill
    # when frontier headroom is available (a->frontier, b->oss satisfies both minimums).
    w_small = [WorkerCapability("cpu-1", "cpu_firecracker", frozenset(), 4, 0)]
    hills_p1_no_starve = [
        HillSpec(
            "a",
            "p1",
            "cpu_firecracker",
            priority=10,
            min_slots=1,
            max_slots=1,
            inference_tier="any",
        ),
        HillSpec(
            "b",
            "p2",
            "cpu_firecracker",
            priority=1,
            min_slots=1,
            max_slots=1,
            inference_tier="oss",
        ),
    ]
    plan_p1 = allocate_portfolio(
        hills_p1_no_starve, w_small, PoolHeadroom(frontier_slots=1, oss_slots=1)
    )
    assert plan_p1.slots_by_hill == {"a": 1, "b": 1}
    assert plan_p1.capped_by_inference is False
    _assert_assignment_invariants(plan_p1, hills_p1_no_starve, w_small)

    # Opus R2 B3 regression #2 (Phase 2): equal-priority "any" and "oss" hills share 2+2 fairly (2, 2).
    w_eight = [WorkerCapability("cpu-1", "cpu_firecracker", frozenset(), 8, 0)]
    hills_p2_fair = [
        HillSpec("a", "p1", "cpu_firecracker", priority=10, max_slots=4, inference_tier="any"),
        HillSpec("b", "p2", "cpu_firecracker", priority=10, max_slots=4, inference_tier="oss"),
    ]
    plan_p2 = allocate_portfolio(
        hills_p2_fair, w_eight, PoolHeadroom(frontier_slots=2, oss_slots=2)
    )
    assert plan_p2.slots_by_hill == {"a": 2, "b": 2}
    assert plan_p2.capped_by_inference is True
    _assert_assignment_invariants(plan_p2, hills_p2_fair, w_eight)

    # Symmetric check: high-priority "any" + "frontier" in Phase 1 with frontier=1, oss=1.
    hills_p1_frontier = [
        HillSpec(
            "a",
            "p1",
            "cpu_firecracker",
            priority=10,
            min_slots=1,
            max_slots=1,
            inference_tier="any",
        ),
        HillSpec(
            "b",
            "p2",
            "cpu_firecracker",
            priority=1,
            min_slots=1,
            max_slots=1,
            inference_tier="frontier",
        ),
    ]
    plan_p1_f = allocate_portfolio(
        hills_p1_frontier, w_small, PoolHeadroom(frontier_slots=1, oss_slots=1)
    )
    assert plan_p1_f.slots_by_hill == {"a": 1, "b": 1}
    assert plan_p1_f.capped_by_inference is False
    _assert_assignment_invariants(plan_p1_f, hills_p1_frontier, w_small)


def test_registry_clock_skew_monotonic_heartbeat_and_snapshot_ttl(tmp_path: Path) -> None:
    """Astra B2 + Opus N1: future skew unhealthy, backwards heartbeat rejected, stale snapshot fails safe."""
    reg = WorkerRegistry()
    # Live register(now=None) stamps registry wall clock inside lock, ignoring spoofed 1e12.
    spoof_rec = WorkerRecord(
        worker_id="w-wall",
        url="http://10.0.0.1:8080",
        hardware="cpu_firecracker",
        max_slots=4,
        last_heartbeat_s=1e12,
    )
    registered_wall = reg.register(spoof_rec)
    assert registered_wall.last_heartbeat_s < 1e11

    # Explicit future timestamp (1e12) is treated as unhealthy across all query APIs.
    reg.register(
        WorkerRecord(
            worker_id="w-future",
            url="http://10.0.0.2:8080",
            hardware="cpu_firecracker",
            max_slots=4,
        ),
        now=1e12,
    )
    # Slight skew within default 5.0s tolerance remains healthy.
    reg.register(
        WorkerRecord(
            worker_id="w-slight-skew",
            url="http://10.0.0.3:8080",
            hardware="cpu_firecracker",
            max_slots=4,
        ),
        now=1004.0,
    )
    # Witness-only worker to verify active_workers(include_witness_only=False).
    reg.register(
        WorkerRecord(
            worker_id="w-witness",
            url="http://10.0.0.4:8080",
            hardware="cpu_firecracker",
            max_slots=4,
            witness_only=True,
        ),
        now=1000.0,
    )

    active_all = [w.worker_id for w in reg.active_workers(now=1000.0, ttl_s=60.0)]
    assert "w-future" not in active_all
    assert "w-slight-skew" in active_all
    assert "w-witness" in active_all

    active_no_witness = [
        w.worker_id for w in reg.active_workers(now=1000.0, ttl_s=60.0, include_witness_only=False)
    ]
    assert active_no_witness == ["w-slight-skew"]

    caps = {c.worker_id: c for c in reg.capabilities(now=1000.0, ttl_s=60.0)}
    assert caps["w-future"].healthy is False
    assert caps["w-slight-skew"].healthy is True

    matched = [w.worker_id for w in reg.match("cpu_firecracker", now=1000.0, ttl_s=60.0)]
    assert matched == ["w-slight-skew"]

    # Explicit backwards heartbeat timestamp is rejected without mutating state.
    with pytest.raises(ValueError, match="backwards"):
        reg.heartbeat("w-slight-skew", active_slots=1, now=1003.0)
    unchanged = reg.get("w-slight-skew")
    assert unchanged is not None
    assert unchanged.last_heartbeat_s == 1004.0
    assert unchanged.active_slots == 0

    # Snapshot reload older than ttl_s fails safe as unhealthy until a fresh heartbeat arrives.
    snap_path = tmp_path / "stale-workers.json"
    snap_reg = WorkerRegistry()
    snap_reg.register(
        WorkerRecord(
            worker_id="w-old",
            url="http://10.0.0.9:8080",
            hardware="cpu_firecracker",
            max_slots=4,
        ),
        now=100.0,
    )
    snap_reg.save_snapshot(snap_path)

    restored = WorkerRegistry.from_snapshot(snap_path)
    assert restored.active_workers(now=500.0, ttl_s=60.0) == []
    assert restored.match("cpu_firecracker", now=500.0, ttl_s=60.0) == []
    assert restored.capabilities(now=500.0, ttl_s=60.0)[0].healthy is False

    # Sending a fresh heartbeat revives the worker.
    assert restored.heartbeat("w-old", now=500.0) is True
    assert [w.worker_id for w in restored.active_workers(now=500.0, ttl_s=60.0)] == ["w-old"]
    assert restored.capabilities(now=500.0, ttl_s=60.0)[0].healthy is True


def test_registry_save_snapshot_size_cap_preserves_existing_file(tmp_path: Path) -> None:
    """Astra B3: save_snapshot exceeding MAX_SNAPSHOT_BYTES raises ValueError without clobbering."""
    snap_path = tmp_path / "workers.json"
    reg = WorkerRegistry()
    reg.register(
        WorkerRecord(
            worker_id="w-good",
            url="http://10.0.0.1:8080",
            hardware="cpu_firecracker",
            max_slots=4,
        ),
        now=1000.0,
    )
    reg.save_snapshot(snap_path)
    original_bytes = snap_path.read_bytes()

    # Add a worker whose metadata pushes serialized JSON over 16 MiB.
    reg.register(
        WorkerRecord(
            worker_id="w-huge",
            url="http://10.0.0.2:8080",
            hardware="cpu_firecracker",
            max_slots=4,
            metadata={"blob": "x" * (registry_mod.MAX_SNAPSHOT_BYTES + 1024)},
        ),
        now=1001.0,
    )

    with pytest.raises(ValueError, match="maximum size"):
        reg.save_snapshot(snap_path)

    # Prior valid snapshot on disk is untouched and no temp files remain.
    assert snap_path.read_bytes() == original_bytes
    assert [p.name for p in snap_path.parent.iterdir()] == ["workers.json"]


def test_registry_load_snapshot_no_fd_double_close_on_read_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Astra B4: if handle.read() raises after os.fdopen(), finally must not double-close fd."""
    snap_path = tmp_path / "workers.json"
    reg = WorkerRegistry()
    reg.register(
        WorkerRecord(
            worker_id="w1",
            url="http://10.0.0.1:8080",
            hardware="cpu_firecracker",
            max_slots=4,
        ),
        now=1000.0,
    )
    reg.save_snapshot(snap_path)

    real_fdopen = os.fdopen
    real_close = os.close
    opened_fds: list[int] = []
    closed_via_os_close: list[int] = []

    class _FailingReader:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def __enter__(self) -> _FailingReader:
            return self

        def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
            self._inner.close()

        def read(self, _size: int = -1) -> bytes:
            raise OSError("simulated read failure")

    def fake_fdopen(fd: int, mode: str = "r") -> Any:
        opened_fds.append(fd)
        return _FailingReader(real_fdopen(fd, mode))

    def spy_close(fd: int) -> None:
        closed_via_os_close.append(fd)
        real_close(fd)

    monkeypatch.setattr(registry_mod.os, "fdopen", fake_fdopen)
    monkeypatch.setattr(registry_mod.os, "close", spy_close)

    with pytest.raises(OSError, match="simulated read failure"):
        reg.load_snapshot(snap_path)

    assert len(opened_fds) == 1
    assert opened_fds[0] not in closed_via_os_close


def test_registry_atomic_heartbeat_flags_epochs_and_snapshot() -> None:
    """Atomic heartbeat flag updates, epoch bumps on restart/reregister, and consistent snapshot."""
    reg = WorkerRegistry()
    reg.register(
        WorkerRecord("w1", "http://10.0.0.1:8080", "cpu_firecracker", max_slots=4),
        now=100.0,
    )
    ep1 = reg.epoch("w1")
    assert ep1 is not None and ep1 >= 1

    # Omitting draining preserves mark_draining atomically while updating witness_only & daemon_id.
    assert reg.mark_draining("w1", reason="maint") is True
    assert (
        reg.heartbeat(
            "w1",
            active_slots=9,
            max_slots=3,
            witness_only=True,
            daemon_id="d1",
            expected_epoch=ep1,
            clamp_active=True,
            now=105.0,
        )
        is True
    )
    rec = reg.get("w1")
    assert rec is not None
    assert rec.draining is True
    assert rec.metadata["drain_reason"] == "maint"
    assert rec.metadata["daemon_id"] == "d1"
    assert rec.witness_only is True
    assert rec.active_slots == 3
    assert rec.max_slots == 3
    assert reg.epoch("w1") == ep1

    # Changing daemon_id bumps registration epoch.
    assert reg.heartbeat("w1", daemon_id="d2", expected_epoch=ep1, now=106.0) is True
    ep2 = reg.epoch("w1")
    assert ep2 is not None and ep2 > ep1

    # Stale expected_epoch is rejected without mutating state.
    assert reg.heartbeat("w1", active_slots=0, expected_epoch=ep1, now=107.0) is False
    rec2 = reg.get("w1")
    assert rec2 is not None and rec2.active_slots == 3

    # Atomic snapshot pairs record, capability, and epoch consistently.
    snaps = reg.snapshot(now=110.0, ttl_s=60.0)
    assert len(snaps) == 1
    assert snaps[0].record.worker_id == "w1"
    assert snaps[0].capability.healthy is True
    assert snaps[0].capability.witness_only is True
    assert snaps[0].epoch == ep2

    # Deregister clears epoch and heartbeat returns False without resurrection.
    assert reg.deregister("w1") is True
    assert reg.epoch("w1") is None
    assert reg.heartbeat("w1", daemon_id="d3", now=111.0) is False
    assert reg.get("w1") is None

    # Re-registering same worker_id yields a strictly higher epoch.
    reg.register(
        WorkerRecord("w1", "http://10.0.0.1:8080", "cpu_firecracker", max_slots=4),
        now=112.0,
    )
    ep3 = reg.epoch("w1")
    assert ep3 is not None and ep3 > ep2


# ---------------------------------------------------------------------------
# Layering and architecture lint verification
# ---------------------------------------------------------------------------


def test_core_portfolio_is_pure_stdlib_and_passes_arch_lint() -> None:
    portfolio_path = REPO_ROOT / "src" / "swarmlab" / "core" / "portfolio.py"
    tree = ast.parse(portfolio_path.read_text(encoding="utf-8"), filename=str(portfolio_path))
    allowed_pure_roots = {
        "__future__",
        "collections",
        "dataclasses",
        "enum",
        "functools",
        "itertools",
        "json",
        "math",
        "operator",
        "re",
        "typing",
    }
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.partition(".")[0])
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            assert node.module is not None
            imported_roots.add(node.module.partition(".")[0])

    assert imported_roots <= allowed_pure_roots

    # Run scripts/arch_lint.py checks directly.
    spec = importlib.util.spec_from_file_location(
        "arch_lint", REPO_ROOT / "scripts" / "arch_lint.py"
    )
    assert spec is not None and spec.loader is not None
    arch_lint: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(arch_lint)
    assert arch_lint.check_layer_imports(REPO_ROOT) == []
    assert arch_lint.check_public_hygiene(REPO_ROOT) == []


@pytest.mark.parametrize("tier_limited", [False, True])
@pytest.mark.parametrize(("slots", "a", "b"), [(2, 1, 1), (8, 51, 49)])
def test_disjoint_portfolio_shares(tier_limited: bool, slots: int, a: int, b: int) -> None:
    hills = [
        HillSpec(k, k, "x", max_slots=slots, priority=p, inference_tier="frontier")
        for k, p in [("a", a), ("b", b)]
    ]
    workers = [WorkerCapability("u", "x", frozenset(), 2 * slots if tier_limited else slots, 0)]
    room = PoolHeadroom(slots, slots) if tier_limited else PoolHeadroom(20, 0)
    before = allocate_portfolio(hills, workers, room)
    hills.append(
        HillSpec(
            "c",
            "c",
            "y",
            max_slots=1 if slots == 2 else slots,
            priority=1 if slots == 2 else 50,
            inference_tier="oss" if tier_limited else "frontier",
        )
    )
    workers.append(WorkerCapability("v", "y", frozenset(), slots, 0))
    after = allocate_portfolio(hills, workers, room)
    assert before.slots_by_hill == {"a": slots // 2, "b": slots // 2}
    assert after.slots_by_hill == {**before.slots_by_hill, "c": hills[-1].max_slots}
    assert (
        after.credit_groups
        == before.credit_groups
        == ({"a": CREDIT_UNIT * a // (a + b), "b": CREDIT_UNIT * b // (a + b)},)
    )


def test_held_slots_and_fixed_credit_move_the_midpoint() -> None:
    hills = [HillSpec("a", "a", "x", active_slots=1), HillSpec("b", "b", "x")]
    workers = [WorkerCapability("u", "x", frozenset(), 2, 1)]
    room = PoolHeadroom(1, 0)
    plan = allocate_portfolio(hills, workers, room)
    assert plan.slots_by_hill == {"a": 0, "b": 1}
    assert allocate_portfolio(hills, workers, room, credit={"a": 0}) == plan
    assert allocate_portfolio(hills, workers, room, credit={"a": CREDIT_UNIT}).slots_by_hill == {
        "a": 1,
        "b": 0,
    }


def test_fixed_tier_contest_without_shared_workers() -> None:
    hills = [HillSpec(k, k, k, inference_tier="oss") for k in "ab"]
    workers = [WorkerCapability(k, k, frozenset(), 1, 0) for k in "ab"]
    plan = allocate_portfolio(hills, workers, PoolHeadroom(10, 1), credit={"b": CREDIT_UNIT})
    assert plan.credit_grants == ("b",)
    assert plan.credit_until == {"a": 1, "b": 1}


def test_occupied_minimum_bridges_compute_and_flexible_minimum_links_tiers() -> None:
    workers = [WorkerCapability(k, "x", frozenset(k), 1, 0) for k in "uv"]
    hills = [
        HillSpec("a", "a", "x", frozenset("u")),
        HillSpec("b", "b", "x", frozenset("v")),
        HillSpec("m", "m", "x", min_slots=1, max_slots=1),
    ]
    plan = allocate_portfolio(hills, workers, PoolHeadroom(10, 10), credit={"b": CREDIT_UNIT})
    assert plan.credit_grants == ("b",)
    assert plan.credit_until == {"a": 1, "b": 1}
    workers.append(WorkerCapability("w", "y", frozenset(), 1, 0))
    tiers = [
        replace(hills[0], inference_tier="frontier"),
        replace(hills[1], inference_tier="oss"),
        replace(hills[2], required_hardware="y"),
    ]
    plan = allocate_portfolio(tiers, workers, PoolHeadroom(1, 1), credit={"b": CREDIT_UNIT})
    assert plan.credit_grants == ("b",)
    assert plan.credit_until == {"a": 1, "b": 1}


def test_incoming_credit_clips_to_current_held_load() -> None:
    workers = [WorkerCapability("u", "x", frozenset(), 1, 0)]
    hills = [HillSpec("a", "a", "x"), HillSpec("b", "b", "x")]
    credit = {"a": CREDIT_UNIT, "b": 5 * CREDIT_UNIT}
    assert allocate_portfolio(hills, workers, PoolHeadroom(1, 0), credit=credit).credit_grants == (
        "a",
    )
    hills[1] = replace(hills[1], active_slots=2)
    assert allocate_portfolio(
        hills, workers, PoolHeadroom(1, 0), credit={"b": 5 * CREDIT_UNIT}
    ).credit_grants == ("b",)


def test_positive_score_below_credit_resolution() -> None:
    hills = [HillSpec("a", "a", "x", recent_improvements=CREDIT_UNIT * 10), HillSpec("b", "b", "x")]
    plan = allocate_portfolio(
        hills, [WorkerCapability("u", "x", frozenset(), 1, 0)], PoolHeadroom(1, 0)
    )
    assert plan.credit_groups == ({"a": CREDIT_UNIT - 1, "b": 1},)


def test_credit_cutoffs_against_all_worker_subsets() -> None:
    """Brute-force Hall's condition for every possible extra grant, before every winner."""
    rng = random.Random(1831)
    checked = 0
    for case in range(800):
        # The first family forces a chain of moves: minimum i fits worker i
        # and i+1; a high priority hill needs worker zero. The sink has slack.
        n = rng.randint(2, 5)
        workers = [
            WorkerCapability(
                str(i),
                "x",
                frozenset(
                    {str(i), str(i - 1)}
                    if case % 2
                    else {str(j) for j in range(n) if rng.random() < 0.55}
                ),
                (1 if i < n - 1 else rng.randint(2, 4)) if case % 2 else rng.randint(1, 3),
                0,
            )
            for i in range(n)
        ]
        if case % 2:
            hills = [
                HillSpec(
                    f"m{i}",
                    "p",
                    "x",
                    frozenset({str(i)}),
                    min_slots=1,
                    max_slots=1,
                    priority=100 - i,
                )
                for i in range(n - 1)
            ]
            hills.append(HillSpec("y", "p", "x", frozenset({"-1"}), priority=99))
            hills.extend(
                HillSpec(k, "p", "x", frozenset({str(n - 1)}), priority=rng.randint(1, 9))
                for k in "xz"
            )
            room = PoolHeadroom(20, 0)
            limit = None
        else:
            hills = [
                HillSpec(
                    str(j),
                    "p",
                    "x",
                    frozenset({str(rng.randrange(n))}),
                    min_slots=rng.randrange(2),
                    max_slots=rng.randint(1, 4),
                    priority=rng.randint(1, 10),
                    inference_tier=rng.choice(("oss", "frontier", "any")),
                )
                for j in range(rng.randint(2, 7))
            ]
            room = PoolHeadroom(rng.randrange(7), rng.randrange(7))
            limit = rng.randint(1, 10)
        plan = allocate_portfolio(
            hills, workers, room, placement_strategy="pack", total_limit=limit
        )
        counts = {
            k: nslots - plan.credit_grants.count(k) for k, nslots in plan.slots_by_hill.items()
        }
        members = {k for group in plan.credit_groups for k in group}
        assert set(plan.credit_until) == members
        # Every subset of workers must fit the demand confined to that subset.
        cuts: list[tuple[set[str], int]] = []
        for mask in range(1 << n):
            inside = [w for i, w in enumerate(workers) if mask & (1 << i)]
            confined = {
                h.hill_id
                for h in hills
                if all(w in inside for w in workers if h.required_tags <= w.tags)
            }
            cuts.append((confined, sum(w.free_slots for w in inside)))
        for index, winner in enumerate(plan.credit_grants):
            for h in hills:
                k = h.hill_id
                if k not in members:
                    continue
                counts[k] += 1
                feasible = (
                    counts[k] <= h.remaining_max_slots
                    and sum(counts.values())
                    <= min(room.total_slots, limit if limit is not None else room.total_slots)
                    and sum(counts[g.hill_id] for g in hills if g.inference_tier == "frontier")
                    <= room.frontier_slots
                    and sum(counts[g.hill_id] for g in hills if g.inference_tier == "oss")
                    <= room.oss_slots
                    and all(
                        sum(counts[j] for j in confined) <= capacity for confined, capacity in cuts
                    )
                )
                counts[k] -= 1
                assert (index < plan.credit_until[k]) == feasible, (
                    case,
                    index,
                    k,
                    plan.credit_grants,
                )
                checked += 1
            counts[winner] += 1
    assert checked > 3000


@pytest.mark.parametrize("length", [1, 2, 3])
def test_credit_reaches_through_placed_minimums(length: int) -> None:
    # After x fills its worker, y still competes with z: each minimum can
    # shift from worker i to i + 1 even though its hill is at its maximum.
    workers = [
        WorkerCapability(f"w{i}", "x", frozenset({f"t{i - 1}", f"t{i}"}), 1, 0)
        for i in range(length + 1)
    ]
    workers.append(WorkerCapability("wx", "x", frozenset({f"t{length}", "x"}), 1, 0))
    hills = [
        HillSpec(
            f"m{i}", "p", "x", frozenset({f"t{i}"}), min_slots=1, max_slots=1, priority=100 - i
        )
        for i in range(length)
    ]
    hills += [
        HillSpec("x", "p", "x", frozenset({"x"}), priority=50),
        HillSpec("y", "p", "x", frozenset({"t-1"}), priority=5),
        HillSpec("z", "p", "x", frozenset({f"t{length}"})),
    ]
    plan = allocate_portfolio(hills, workers, PoolHeadroom(9, 0), placement_strategy="pack")
    assert plan.credit_grants == ("x", "y")
    assert plan.credit_until == {"x": 1, "y": 2, "z": 2}
