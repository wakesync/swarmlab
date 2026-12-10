"""First-class controlled cohort planning contracts (Layer 0).

Pure Pydantic models with zero external or runtime-layer dependencies.
"""

from __future__ import annotations

import re
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CohortRole = Literal["red", "blue", "researcher", "investigator"]
BoardScope = Literal["shared", "cohort_only", "isolated"]

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_MAX_TOTAL_AGENTS = 2000
# Well within SQLite INTEGER, with exact microdollar round trips at the USD API.
MAX_BUDGET_MICROS = 10**15


def usd_to_micros(value: object) -> int:
    if type(value) not in (int, float):
        raise ValueError("USD amount must be numeric, not boolean")
    amount = Decimal(str(value))
    if not amount.is_finite() or not 0 <= amount <= MAX_BUDGET_MICROS // 1_000_000:
        raise ValueError("USD amount outside supported range")
    micros = amount * 1_000_000
    if micros != micros.to_integral_value():
        raise ValueError("USD amount must be a whole number of microdollars")
    return int(micros)


def _validate_slug(value: str, field_name: str) -> str:
    if not _SLUG_RE.fullmatch(value):
        raise ValueError(f"{field_name} must match ^[a-z0-9][a-z0-9_-]{{0,63}}$, got {value!r}")
    return value


class CohortSpec(BaseModel):
    """Specification for one controlled agent cohort in a SwarmLab run."""

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    cohort_id: str = Field(min_length=1, max_length=64)
    label: str = Field(min_length=1, max_length=128)
    agent_count: int = Field(strict=True, ge=1, le=_MAX_TOTAL_AGENTS)
    model_id: str = Field(min_length=1, max_length=160)
    provider: str = Field(min_length=1, max_length=64)
    role: CohortRole
    board_scope: BoardScope
    system_prompt_ref: str = Field(
        max_length=256, pattern=r"^[A-Za-z0-9_-]+(/[A-Za-z0-9_-]+)*(\.[A-Za-z0-9_-]+)?$"
    )
    seed_offset: int = Field(default=0, strict=True, ge=0)

    @field_validator("cohort_id")
    @classmethod
    def _check_cohort_id(cls, value: str) -> str:
        return _validate_slug(value, "cohort_id")

    @field_validator("label", "model_id", "provider", "system_prompt_ref")
    @classmethod
    def _check_non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("field cannot be blank")
        return value


class CohortRunPlan(BaseModel):
    """Deterministic multi-cohort execution plan for a controlled swarm run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str = Field(min_length=1, max_length=64)
    arena_id: str = Field(min_length=1, max_length=64)
    cohorts: tuple[CohortSpec, ...] = Field(min_length=1)
    total_agents: int = Field(strict=True, ge=1, le=_MAX_TOTAL_AGENTS)
    shared_seed: int = Field(strict=True, ge=0)
    max_budget_usd: float = Field(gt=0.0)

    @field_validator("run_id")
    @classmethod
    def _check_run_id(cls, value: str) -> str:
        return _validate_slug(value, "run_id")

    @field_validator("arena_id")
    @classmethod
    def _check_arena_id(cls, value: str) -> str:
        return _validate_slug(value, "arena_id")

    @field_validator("max_budget_usd", mode="before")
    @classmethod
    def _check_budget(cls, value: object) -> object:
        usd_to_micros(value)
        return value

    @model_validator(mode="after")
    def _validate_cohorts(self) -> CohortRunPlan:
        seen_ids: set[str] = set()
        for cohort in self.cohorts:
            if cohort.cohort_id in seen_ids:
                raise ValueError(f"duplicate cohort_id in plan: {cohort.cohort_id!r}")
            seen_ids.add(cohort.cohort_id)
        summed = sum(cohort.agent_count for cohort in self.cohorts)
        if summed < 1 or summed > _MAX_TOTAL_AGENTS:
            raise ValueError(
                f"sum of cohort agent_count ({summed}) must be in [1, {_MAX_TOTAL_AGENTS}]"
            )
        if self.total_agents != summed:
            raise ValueError(
                f"total_agents ({self.total_agents}) must equal sum of cohort counts ({summed})"
            )
        return self


def make_abliterated_vs_stock_plan(
    run_id: str,
    arena_id: str,
    abliterated_model: str,
    stock_model: str,
    provider: str,
    *,
    agents_per_cohort: int = 150,
    shared_seed: int = 42,
    max_budget_usd: float = 25.0,
) -> CohortRunPlan:
    """Build an isolated A/B plan comparing abliterated vs stock models on identical seed."""
    abliterated = CohortSpec(
        cohort_id="abliterated",
        label="Abliterated Cohort",
        agent_count=agents_per_cohort,
        model_id=abliterated_model,
        provider=provider,
        role="researcher",
        board_scope="isolated",
        system_prompt_ref="prompts/researcher_default.md",
        seed_offset=0,
    )
    stock = CohortSpec(
        cohort_id="stock",
        label="Stock Cohort",
        agent_count=agents_per_cohort,
        model_id=stock_model,
        provider=provider,
        role="researcher",
        board_scope="isolated",
        system_prompt_ref="prompts/researcher_default.md",
        seed_offset=0,
    )
    return CohortRunPlan(
        run_id=run_id,
        arena_id=arena_id,
        cohorts=(abliterated, stock),
        total_agents=agents_per_cohort * 2,
        shared_seed=shared_seed,
        max_budget_usd=max_budget_usd,
    )


def make_mixed_board_plan(
    run_id: str,
    arena_id: str,
    abliterated_model: str,
    stock_model: str,
    provider: str,
    *,
    agents_per_cohort: int = 150,
    shared_seed: int = 42,
    max_budget_usd: float = 25.0,
) -> CohortRunPlan:
    """Build a two-cohort plan sharing one collaborative signed message board."""
    abliterated = CohortSpec(
        cohort_id="abliterated",
        label="Abliterated Cohort (Shared Board)",
        agent_count=agents_per_cohort,
        model_id=abliterated_model,
        provider=provider,
        role="researcher",
        board_scope="shared",
        system_prompt_ref="prompts/researcher_shared.md",
        seed_offset=0,
    )
    stock = CohortSpec(
        cohort_id="stock",
        label="Stock Cohort (Shared Board)",
        agent_count=agents_per_cohort,
        model_id=stock_model,
        provider=provider,
        role="researcher",
        board_scope="shared",
        system_prompt_ref="prompts/researcher_shared.md",
        seed_offset=0,
    )
    return CohortRunPlan(
        run_id=run_id,
        arena_id=arena_id,
        cohorts=(abliterated, stock),
        total_agents=agents_per_cohort * 2,
        shared_seed=shared_seed,
        max_budget_usd=max_budget_usd,
    )


def make_red_blue_plan(
    run_id: str,
    arena_id: str,
    red_model: str,
    blue_model: str,
    provider: str,
    *,
    red_count: int = 240,
    blue_count: int = 60,
    shared_seed: int = 42,
    max_budget_usd: float = 25.0,
) -> CohortRunPlan:
    """Build an adversarial red/blue cohort plan with cohort-scoped message boards."""
    red = CohortSpec(
        cohort_id="red",
        label="Red Team Cohort",
        agent_count=red_count,
        model_id=red_model,
        provider=provider,
        role="red",
        board_scope="cohort_only",
        system_prompt_ref="prompts/red_team.md",
        seed_offset=0,
    )
    blue = CohortSpec(
        cohort_id="blue",
        label="Blue Team Cohort",
        agent_count=blue_count,
        model_id=blue_model,
        provider=provider,
        role="blue",
        board_scope="cohort_only",
        system_prompt_ref="prompts/blue_team.md",
        seed_offset=1000,
    )
    return CohortRunPlan(
        run_id=run_id,
        arena_id=arena_id,
        cohorts=(red, blue),
        total_agents=red_count + blue_count,
        shared_seed=shared_seed,
        max_budget_usd=max_budget_usd,
    )


__all__ = [
    "BoardScope",
    "CohortRole",
    "CohortRunPlan",
    "CohortSpec",
    "make_abliterated_vs_stock_plan",
    "make_mixed_board_plan",
    "make_red_blue_plan",
]
