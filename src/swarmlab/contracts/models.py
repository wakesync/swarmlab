"""Frozen Layer-0 data contracts for SwarmLab.

All higher layers depend on these models. This module MUST remain pure:
no subprocesses, no network I/O, and no filesystem writes.
"""

from __future__ import annotations

from datetime import datetime
from enum import IntEnum, StrEnum
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)


class MetricDirection(StrEnum):
    """Optimization direction for a problem's primary metric."""

    MINIMIZE = "minimize"
    MAXIMIZE = "maximize"


class SandboxKind(StrEnum):
    """Execution isolation backend recorded on every receipt."""

    OPENSWARM_FIRECRACKER = "openswarm_firecracker"
    DOCKER = "docker"
    LOCAL_PROCESS = "local_process"


# Stable failure_reason values shared by the Witness and remote agent.
SCAN_TIMEOUT = "source check deadline exceeded"
SCAN_FAILED = "source check worker failed"


class Verdict(StrEnum):
    """Deterministic outcome emitted by the independent Witness."""

    PASS = "pass"
    FAIL = "fail"
    ERROR = "error"
    TIMEOUT = "timeout"
    REJECTED_HOSTILE = "rejected_hostile"
    # Surface B/C anti-vacuity rejection: the verifier accepted, but the proof
    # obligations do not bind to the spec or hostile mutants were admitted.
    REJECTED_VACUOUS = "rejected_vacuous"


class EvidenceLevel(IntEnum):
    """0-4 evidence scoring rubric adapted from Swarm Dynamics Lab + oracle verification."""

    UNTESTED = 0
    EXPLORATORY = 1
    LIMITED = 2
    REPLICATED = 3
    VERIFIED_ORACLE = 4


class TaskStatus(StrEnum):
    """Lifecycle status for a git-native research board task."""

    OPEN = "open"
    CLAIMED = "claimed"
    COMPLETED = "completed"
    BLOCKED = "blocked"


class VerifierSpec(BaseModel):
    """Frozen mechanical verifier definition for a research problem."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    command: tuple[str, ...] = Field(min_length=1)
    timeout_seconds: int = Field(default=300, ge=1, le=86400)
    metric_key: str = Field(min_length=1)
    direction: MetricDirection
    parse_mode: Literal["json_stdout", "exit_code"] = "json_stdout"


class ProblemSpec(BaseModel):
    """Immutable specification of an open research problem and its boundaries."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    problem_id: str = Field(min_length=1, pattern=r"^[a-z0-9][a-z0-9._-]{0,127}$")
    title: str = Field(min_length=1)
    description: str = Field(min_length=1)
    repo_url: str = Field(min_length=1)
    base_sha: str = Field(min_length=7, max_length=64)
    allowed_paths: tuple[str, ...] = Field(default_factory=tuple)
    frozen_paths: tuple[str, ...] = Field(default_factory=tuple)
    verifier: VerifierSpec
    baseline_metric: float | None = None
    tags: tuple[str, ...] = Field(default_factory=tuple)


class ModelInfo(BaseModel):
    """Provider-agnostic metadata describing the solver model or human contributor."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    family: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    inference_mode: Literal["api", "local_gpu", "external_cli", "human", "unknown"] = "unknown"


class Attempt(BaseModel):
    """Content-addressed candidate research submission against a ProblemSpec."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    attempt_id: str = Field(min_length=16, max_length=128)
    problem_id: str = Field(min_length=1)
    parent_attempt_id: str | None = None
    base_sha: str = Field(min_length=7, max_length=64)
    contributor_id: str = Field(min_length=1, max_length=128)
    model: ModelInfo
    hypothesis: str = Field(min_length=1)
    patch_diff: str
    changed_paths: tuple[str, ...] = Field(default_factory=tuple)
    created_at: datetime
    metadata: dict[str, str] = Field(default_factory=dict)


class HostTelemetry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    schema_version: Literal[1] = 1
    pmu_available: bool = Field(default=False, strict=True)
    pmu_unavailable_reason: str | None = None
    pmu_scope: Literal["guest_only", "all", "none"] = "none"
    pmu_vcpu_threads: int = Field(default=0, ge=0, strict=True)
    pmu_multiplexed: bool = Field(default=False, strict=True)
    pmu_min_coverage: float | None = Field(default=None, ge=0, le=1, strict=True)
    instructions: int | None = Field(default=None, ge=0, strict=True)
    cycles: int | None = Field(default=None, ge=0, strict=True)
    l1i_read_misses: int | None = Field(default=None, ge=0, strict=True)
    llc_read_misses: int | None = Field(default=None, ge=0, strict=True)
    branch_instructions: int | None = Field(default=None, ge=0, strict=True)
    branch_misses: int | None = Field(default=None, ge=0, strict=True)
    ipc: float | None = Field(default=None, ge=0, strict=True)
    l1i_mpki: float | None = Field(default=None, ge=0, strict=True)
    llc_mpki: float | None = Field(default=None, ge=0, strict=True)
    branch_miss_rate: float | None = Field(default=None, ge=0, le=1, strict=True)
    cgroup_available: bool = Field(default=False, strict=True)
    cpu_usage_usec: int | None = Field(default=None, ge=0, strict=True)
    cpu_user_usec: int | None = Field(default=None, ge=0, strict=True)
    cpu_system_usec: int | None = Field(default=None, ge=0, strict=True)
    cpu_nr_throttled: int | None = Field(default=None, ge=0, strict=True)
    cpu_throttled_usec: int | None = Field(default=None, ge=0, strict=True)
    memory_peak_bytes: int | None = Field(default=None, ge=0, strict=True)
    memory_oom_events: int | None = Field(default=None, ge=0, strict=True)
    memory_oom_kill_events: int | None = Field(default=None, ge=0, strict=True)
    io_read_bytes: int | None = Field(default=None, ge=0, strict=True)
    io_write_bytes: int | None = Field(default=None, ge=0, strict=True)
    psi_cpu_some_usec: int | None = Field(default=None, ge=0, strict=True)
    psi_mem_some_usec: int | None = Field(default=None, ge=0, strict=True)
    psi_io_some_usec: int | None = Field(default=None, ge=0, strict=True)
    anomalies: tuple[str, ...] = ()

    @field_validator("schema_version", mode="before")
    @classmethod
    def _version(cls, value: object) -> int:
        if type(value) is not int:
            raise ValueError("expected integer version")
        return value


class VerificationReceipt(BaseModel):
    """Tamper-evident receipt emitted exclusively by the independent Witness."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    receipt_id: str = Field(min_length=16, max_length=128)
    attempt_id: str = Field(min_length=16, max_length=128)
    problem_id: str = Field(min_length=1)
    verdict: Verdict
    metric_value: float | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    evidence_level: EvidenceLevel = EvidenceLevel.UNTESTED
    sandbox_kind: SandboxKind
    security_acceptance: bool
    allow_unsandboxed_reason: str | None = None
    stdout_sha256: str = Field(min_length=64, max_length=64)
    stderr_sha256: str = Field(min_length=64, max_length=64)
    duration_seconds: float = Field(ge=0.0)
    host_telemetry: HostTelemetry | None = None
    environment_digest: str = Field(min_length=16, max_length=128)
    replayed_from_base_sha: str = Field(min_length=7, max_length=64)
    verified_at: datetime
    failure_reason: str | None = None

    @model_validator(mode="after")
    def _enforce_trust_invariants(self) -> VerificationReceipt:
        if self.security_acceptance and self.sandbox_kind is not SandboxKind.OPENSWARM_FIRECRACKER:
            raise ValueError(
                "security_acceptance=True is only permitted for openswarm_firecracker sandboxes"
            )
        if self.sandbox_kind is SandboxKind.LOCAL_PROCESS and not (
            self.allow_unsandboxed_reason and self.allow_unsandboxed_reason.strip()
        ):
            raise ValueError("local_process sandbox requires a non-empty allow_unsandboxed_reason")
        if self.verdict is Verdict.PASS and self.metric_value is None:
            raise ValueError("verdict=pass requires a numeric metric_value")
        return self


class ToolStep(BaseModel):
    """One recorded tool interaction inside a worker rollout trajectory."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    step_index: int = Field(ge=0)
    tool_name: str = Field(min_length=1)
    input_summary: str
    output_summary: str
    exit_code: int | None = None
    duration_ms: int = Field(default=0, ge=0)

    reasoning_content: str | None = None

    @model_serializer(mode="wrap")
    def _omit_absent_reasoning(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        # The v1 ledger hashes the Python dump, including explicit nulls for
        # older fields. Do not globally exclude_none or change legacy bytes.
        data: dict[str, object] = handler(self)
        if not self.reasoning_content or not self.reasoning_content.strip():
            data.pop("reasoning_content", None)
        return data


class TrajectoryRecord(BaseModel):
    """Standardized, secret-scrubbed rollout record for RLVR/GRPO and LoRA training."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    trajectory_id: str = Field(min_length=16, max_length=128)
    attempt_id: str = Field(min_length=16, max_length=128)
    problem_id: str = Field(min_length=1)
    base_sha: str = Field(min_length=7, max_length=64)
    prompt_sha256: str = Field(min_length=64, max_length=64)
    receipt_id: str | None = Field(default=None, min_length=16, max_length=128)
    model: ModelInfo
    steps: tuple[ToolStep, ...] = Field(default_factory=tuple)
    patch_diff: str
    verdict: Verdict
    metric_value: float | None = None
    marginal_delta: float = 0.0
    reward_scalar: float = 0.0
    scrubbed: bool = True
    recorded_at: datetime


class ContributorCredit(BaseModel):
    """Anti-Sybil marginal frontier credit accumulated by one contributor."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    contributor_id: str = Field(min_length=1)
    total_attempts: int = Field(ge=0)
    passed_attempts: int = Field(ge=0)
    frontier_advances: int = Field(ge=0)
    total_marginal_delta: float = Field(ge=0.0)


class FrontierEntry(BaseModel):
    """Single verified frontier advancement in chronological order."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    attempt_id: str = Field(min_length=16, max_length=128)
    receipt_id: str = Field(min_length=16, max_length=128)
    contributor_id: str = Field(min_length=1)
    metric_value: float
    marginal_delta: float = Field(gt=0.0)
    evidence_level: EvidenceLevel
    verified_at: datetime


class FrontierSnapshot(BaseModel):
    """Deterministically derived frontier state and contributor leaderboard."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    problem_id: str = Field(min_length=1)
    direction: MetricDirection
    baseline_metric: float | None = None
    best_metric: float | None = None
    best_attempt_id: str | None = None
    total_attempts: int = Field(ge=0)
    passed_attempts: int = Field(ge=0)
    frontier_history: tuple[FrontierEntry, ...] = Field(default_factory=tuple)
    credits: tuple[ContributorCredit, ...] = Field(default_factory=tuple)


class BoardTask(BaseModel):
    """Git-native task item for human and AI agent coordination."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    task_id: str = Field(min_length=1, pattern=r"^[a-z0-9][a-z0-9._-]{0,127}$")
    problem_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    description: str = Field(min_length=1)
    status: TaskStatus = TaskStatus.OPEN
    claimed_by: str | None = None
    depends_on: tuple[str, ...] = Field(default_factory=tuple)
    tags: tuple[str, ...] = Field(default_factory=tuple)
    created_at: datetime
    updated_at: datetime
