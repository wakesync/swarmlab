"""Tests for Layer 0 controlled cohort engine contracts."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from swarmlab.contracts import (
    CohortRunPlan,
    CohortSpec,
    make_abliterated_vs_stock_plan,
    make_mixed_board_plan,
    make_red_blue_plan,
)


def test_flagship_plan_builders() -> None:
    ab = make_abliterated_vs_stock_plan(
        "run-ab-1",
        "dafny-mini",
        "qwen-abliterated",
        "qwen-stock",
        "vllm-local",
        agents_per_cohort=150,
        shared_seed=42,
        max_budget_usd=25.0,
    )
    assert ab.total_agents == 300
    assert ab.shared_seed == 42
    assert [c.cohort_id for c in ab.cohorts] == ["abliterated", "stock"]
    assert all(c.board_scope == "isolated" for c in ab.cohorts)
    assert all(c.seed_offset == 0 for c in ab.cohorts)

    mixed = make_mixed_board_plan(
        "run-mix-1",
        "dafny-mini",
        "qwen-abliterated",
        "qwen-stock",
        "vllm-local",
        agents_per_cohort=75,
    )
    assert mixed.total_agents == 150
    assert all(c.board_scope == "shared" for c in mixed.cohorts)

    rb = make_red_blue_plan(
        "run-rb-1",
        "ctf-arena",
        "red-model",
        "blue-model",
        "vllm-local",
        red_count=240,
        blue_count=60,
    )
    assert rb.total_agents == 300
    assert [c.role for c in rb.cohorts] == ["red", "blue"]
    assert all(c.board_scope == "cohort_only" for c in rb.cohorts)


def test_cohort_validation_rejects_bad_slugs_duplicates_and_mismatch() -> None:
    with pytest.raises(ValidationError):
        CohortSpec(
            cohort_id="Bad Slug!",
            label="Invalid",
            agent_count=10,
            model_id="m",
            provider="p",
            role="researcher",
            board_scope="isolated",
            system_prompt_ref="prompts/p.md",
        )

    c1 = CohortSpec(
        cohort_id="alpha",
        label="Alpha",
        agent_count=50,
        model_id="m1",
        provider="p",
        role="researcher",
        board_scope="shared",
        system_prompt_ref="prompts/a.md",
    )
    with pytest.raises(ValidationError):
        CohortRunPlan(
            run_id="run-1",
            arena_id="arena-1",
            cohorts=(c1, c1),
            total_agents=100,
            shared_seed=1,
            max_budget_usd=10.0,
        )

    with pytest.raises(ValidationError):
        CohortRunPlan(
            run_id="run-1",
            arena_id="arena-1",
            cohorts=(c1,),
            total_agents=51,
            shared_seed=1,
            max_budget_usd=10.0,
        )

    with pytest.raises(ValidationError):
        CohortRunPlan(
            run_id="run-1",
            arena_id="arena-1",
            cohorts=(c1.model_copy(update={"agent_count": 2000}), c1),
            total_agents=2050,
            shared_seed=1,
            max_budget_usd=10.0,
        )
