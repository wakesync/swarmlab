"""Adversarial inputs at the model and durable shard admission boundaries."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from pydantic import ValidationError

from swarmlab.cluster import (
    ClusterCapacityError,
    CoordinatorStateStore,
    NodeCapacitySpec,
    ShardPlacement,
    plan_cohort_shards,
)
from swarmlab.contracts import CohortRunPlan, CohortSpec, make_mixed_board_plan
from swarmlab.contracts.cohort import MAX_BUDGET_MICROS


def _plan() -> CohortRunPlan:
    return make_mixed_board_plan("run", "proofs", "a", "b", "p", agents_per_cohort=3)


@pytest.mark.parametrize(
    "ref", ["../a", "prompts/../a", "/a", "x\\y", "a\nx", "x\x00", "x%2fa", "a//b"]
)
def test_prompt_path_is_a_safe_relative_reference(ref: str) -> None:
    with pytest.raises(ValidationError):
        CohortSpec.model_validate({**_plan().cohorts[0].model_dump(), "system_prompt_ref": ref})


@pytest.mark.parametrize("node", ["../a", "/a", "a.b", "a/b", "a b", "x\n", "x\x00"])
def test_node_requires_identifier(node: str) -> None:
    with pytest.raises(ValidationError):
        NodeCapacitySpec(node_id=node)


def test_counts_and_resources_do_not_coerce_booleans() -> None:
    plan = _plan()
    for field in ("agent_count", "seed_offset"):
        with pytest.raises(ValidationError):
            CohortSpec.model_validate({**plan.cohorts[0].model_dump(), field: True})
    for field in ("shared_seed", "total_agents", "max_budget_usd"):
        with pytest.raises(ValidationError):
            CohortRunPlan.model_validate({**plan.model_dump(), field: True})
    for field in (
        "total_ram_gib",
        "host_overhead_gib",
        "rootfs_ramdisk_gib",
        "guest_ram_gib",
        "max_slots",
        "overlay_mib",
        "cgroup_cpu_weight",
        "cgroup_cpu_quota_pct",
    ):
        with pytest.raises(ValidationError):
            NodeCapacitySpec.model_validate({"node_id": "node", field: True})


@pytest.mark.parametrize("invalid", [True, -1, float("inf"), float("nan"), 1e308, 1e-7])
def test_invalid_amount_rejected_at_each_boundary(tmp_path: Path, invalid: object) -> None:
    plan = _plan()
    with pytest.raises(ValidationError):
        CohortRunPlan.model_validate({**plan.model_dump(), "max_budget_usd": invalid})
    placement = plan_cohort_shards(plan, [NodeCapacitySpec(node_id="node")])[0]
    fields = placement.model_dump(exclude={"budget_cap_micros"})
    with pytest.raises(ValidationError):
        ShardPlacement.model_validate({**fields, "budget_cap_usd": invalid})
    with CoordinatorStateStore(tmp_path / "budget.db") as store:
        forged = placement.model_copy(update={"budget_cap_micros": invalid})
        with pytest.raises(ValidationError):
            store.register_placements([forged])


def test_exact_microdollar_allocation_and_sql_limits(tmp_path: Path) -> None:
    plan = CohortRunPlan.model_validate(
        {**_plan().model_dump(), "max_budget_usd": 999999999.999999}
    )
    shards = plan_cohort_shards(
        plan, [NodeCapacitySpec(node_id="a"), NodeCapacitySpec(node_id="b")]
    )
    assert sum(p.budget_cap_micros for p in shards) == MAX_BUDGET_MICROS - 1
    path = tmp_path / "money.db"
    with CoordinatorStateStore(path) as store:
        store.register_placements(shards)
        first = shards[0]
        for delta in (True, 1e308, float("inf"), -1, 1e-7):
            with pytest.raises(ValueError):
                store.record_shard_spend(plan.run_id, first.node_id, first.cohort_id, delta)
        store.record_shard_spend(plan.run_id, first.node_id, first.cohort_id, 0.000001)
    with sqlite3.connect(path) as conn:
        assert conn.execute(
            "SELECT sum(spent_micros), sum(budget_cap_micros) FROM shards"
        ).fetchone() == (1, MAX_BUDGET_MICROS - 1)
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE shards SET budget_cap_micros=?", (float("inf"),))


@pytest.mark.parametrize(
    "overrides",
    [
        {"slot_start": 512},
        {"slot_count": 513},
        {"slot_start": 511, "slot_count": 2},
        {"run_id": "../run"},
        {"cohort_id": "unsafe/cohort"},
        {"run_id": "run\n"},
    ],
)
def test_direct_shard_admission_revalidates_physical_range_and_ids(
    overrides: dict[str, object],
) -> None:
    placement = plan_cohort_shards(_plan(), [NodeCapacitySpec(node_id="node")])[0]
    with pytest.raises(ValidationError):
        ShardPlacement.model_validate({**placement.model_dump(), **overrides})
    with CoordinatorStateStore(":memory:") as store:
        with pytest.raises(ValidationError):
            store.register_placements([placement, placement.model_copy(update=overrides)])
        with pytest.raises(KeyError):
            store.get_shard_budget(placement.run_id, placement.node_id, placement.cohort_id)


def test_direct_shard_respects_configured_node_capacity() -> None:
    node = NodeCapacitySpec(node_id="node", max_slots=6)
    placement = plan_cohort_shards(_plan(), [node])[0]
    last = placement.model_copy(update={"slot_start": 5, "slot_count": 1})
    with CoordinatorStateStore(":memory:", nodes=[node]) as store:
        store.register_placements([last])
        with pytest.raises(ClusterCapacityError, match="capacity"):
            store.register_placements([last.model_copy(update={"slot_count": 2})])
        with pytest.raises(ClusterCapacityError, match="unknown node"):
            store.register_placements([last.model_copy(update={"node_id": "other"})])
    with CoordinatorStateStore(":memory:") as store:
        store.register_placements([last.model_copy(update={"slot_start": 511})])
