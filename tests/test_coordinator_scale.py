"""Tests for 300-VM multi-node shard planner, density ramp, and CoordinatorStateStore."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from swarmlab.cluster import (
    ClusterCapacityError,
    CoordinatorStateStore,
    NodeCapacitySpec,
    plan_cohort_shards,
    plan_density_ramp,
)
from swarmlab.contracts import make_abliterated_vs_stock_plan, make_red_blue_plan


def _six_node_cluster() -> tuple[NodeCapacitySpec, ...]:
    return tuple(
        NodeCapacitySpec(
            node_id=f"node-0{i}",
            max_slots=50,
            total_ram_gib=112.0,
            host_overhead_gib=10.0,
            rootfs_ramdisk_gib=6.0,
            guest_ram_gib=1.25,
            overlay_mib=512,
            cgroup_cpu_weight=100,
            cgroup_cpu_quota_pct=150,
        )
        for i in range(1, 7)
    )


def test_plan_300_vm_shards_and_density_ramp() -> None:
    nodes = _six_node_cluster()
    assert all(n.safe_slot_capacity == 50 for n in nodes)
    plan = make_abliterated_vs_stock_plan(
        "run-300",
        "dafny-mini",
        "qwen-abliterated",
        "qwen-stock",
        "vllm",
        agents_per_cohort=150,
        max_budget_usd=30.0,
    )
    placements = plan_cohort_shards(plan, nodes)
    assert sum(p.slot_count for p in placements) == 300
    # Each of the 6 nodes gets 25 abliterated + 25 stock = 50 slots.
    per_node: dict[str, int] = {}
    for p in placements:
        per_node[p.node_id] = per_node.get(p.node_id, 0) + p.slot_count
        assert p.cgroup_cpu_weight == 100
        assert p.cgroup_cpu_quota_pct == 150
    assert all(count == 50 for count in per_node.values())
    assert math.isclose(sum(p.budget_cap_usd for p in placements), 30.0, abs_tol=1e-4)

    # Deterministic density ramp: 60 -> 150 -> 300.
    ramp = plan_density_ramp(plan, nodes)
    assert [s.target_vms for s in ramp.stages] == [60, 150, 300]
    for stage in ramp.stages:
        assert sum(stage.per_node_slots.values()) == stage.target_vms
        assert max(stage.per_node_slots.values()) <= 50


def test_plan_cohort_shards_fails_closed_on_overcommit() -> None:
    tight_nodes = tuple(
        NodeCapacitySpec(
            node_id=f"tight-{i}",
            max_slots=50,
            total_ram_gib=32.0,
            host_overhead_gib=10.0,
            rootfs_ramdisk_gib=6.0,
            guest_ram_gib=1.5,
            overlay_mib=512,
        )
        for i in range(1, 7)
    )
    # 16 GiB usable / 2.0 GiB per VM = 8 slots per node => 48 total.
    assert sum(n.safe_slot_capacity for n in tight_nodes) == 48
    plan = make_red_blue_plan("run-rb", "ctf", "r", "b", "p", red_count=40, blue_count=10)
    with pytest.raises(ClusterCapacityError):
        plan_cohort_shards(plan, tight_nodes)


def test_coordinator_state_store_wal_leases_and_budget_caps(tmp_path: Path) -> None:
    nodes = _six_node_cluster()
    plan = make_abliterated_vs_stock_plan(
        "run-wal",
        "dafny-mini",
        "m-a",
        "m-b",
        "vllm",
        agents_per_cohort=6,
        max_budget_usd=12.0,
    )
    placements = plan_cohort_shards(plan, nodes)
    now = datetime.now(UTC)
    with CoordinatorStateStore(tmp_path / "coord.sqlite3") as store:
        store.register_placements(placements)
        lease = store.acquire_lease(
            lease_id="lease-1",
            run_id="run-wal",
            node_id="node-01",
            slot_index=0,
            cohort_id="abliterated",
            agent_id="agent-1",
            vm_id="vm-1",
            acquired_at=now,
            expires_at=now + timedelta(minutes=10),
        )
        assert lease.state == "active"
        assert len(store.active_leases("run-wal")) == 1

        # Duplicate active slot lease fails closed.
        with pytest.raises(ValueError):
            store.acquire_lease(
                lease_id="lease-2",
                run_id="run-wal",
                node_id="node-01",
                slot_index=0,
                cohort_id="abliterated",
                agent_id="agent-2",
                vm_id="vm-2",
                acquired_at=now,
                expires_at=now + timedelta(minutes=10),
            )

        assert store.release_lease("lease-1") is True
        assert store.release_lease("lease-1") is False
        assert store.active_leases("run-wal") == ()

        # Released slot can be reacquired cleanly.
        reacquired = store.acquire_lease(
            lease_id="lease-3",
            run_id="run-wal",
            node_id="node-01",
            slot_index=0,
            cohort_id="abliterated",
            agent_id="agent-3",
            vm_id="vm-3",
            acquired_at=now,
            expires_at=now + timedelta(minutes=10),
        )
        assert reacquired.lease_id == "lease-3"

        # Re-registering placements preserves accrued spend.
        store.record_shard_spend("run-wal", "node-01", "abliterated", 0.25)
        store.register_placements(placements)
        preserved, _ = store.get_shard_budget("run-wal", "node-01", "abliterated")
        assert math.isclose(preserved, 0.25, abs_tol=1e-9)

        # Per-shard budget cap enforcement.
        spent = store.record_shard_spend("run-wal", "node-01", "abliterated", 0.5)
        assert math.isclose(spent, 0.75, abs_tol=1e-9)
        cur_spent, cur_cap = store.get_shard_budget("run-wal", "node-01", "abliterated")
        assert math.isclose(cur_spent, 0.75, abs_tol=1e-9)
        assert cur_cap == 1.0
        with pytest.raises(ValueError):
            store.record_shard_spend("run-wal", "node-01", "abliterated", 0.6)
