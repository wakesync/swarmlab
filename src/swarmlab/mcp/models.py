"""Bounty specs, limits and strict tool argument models."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from swarmlab.contracts import MetricDirection, ProblemSpec, canonical_sha256

# None of these alphabets contains "|", the commitment field separator. That keeps
# the commitment preimage unambiguous even when the patch itself contains "|".
ContributorId = Annotated[
    str, StringConstraints(strict=True, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{2,63}$")
]
BountyId = Annotated[str, StringConstraints(strict=True, pattern=r"^[a-z0-9][a-z0-9._-]{0,127}$")]
LeaseId = Annotated[str, StringConstraints(strict=True, pattern=r"^lease_[0-9a-f]{48}$")]
SubmissionId = Annotated[str, StringConstraints(strict=True, pattern=r"^sub_[0-9a-f]{48}$")]
Hex64 = Annotated[str, StringConstraints(strict=True, pattern=r"^[0-9a-f]{64}$")]
Nonce = Annotated[str, StringConstraints(strict=True, pattern=r"^[A-Za-z0-9_-]{32,128}$")]


SubmissionState = Literal[
    "revealed", "queued", "running", "pending", "verified", "rejected", "expired"
]


class McpError(Exception):
    """An expected refusal. ``code`` is stable; ``message`` never echoes patch text."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class Limits:
    """Anti-DoS limits. Apply principal and shared database caps together."""

    max_patch_bytes: int = 256 * 1024
    lease_seconds: int = 3600
    active_leases_per_contributor: int = 3
    active_leases_total: int = 500
    claims_per_hour: int = 20
    submissions_per_hour: int = 20
    reveal_seconds: int = 60
    retry_delay_ms: int = 500
    workers: int = 4
    max_queued: int = 100
    max_witness_attempts: int = 3
    running_lease_ttl_s: int = 120
    # Checks in progress plus Witness calls that outlived theirs, for each service. Four times
    # the default workers: 12 calls can hang before fewer than 4 checks run at once.
    max_witness_checks: int = 16
    # Accepted submissions of one bounty that have no receipt yet. Twice the default queue: a
    # full queue still fits while as many results wait for an earlier commitment.
    max_waiting_per_bounty: int = 200

    def __post_init__(self) -> None:
        if min(vars(self).values()) < 1:
            raise ValueError("limits must be >= 1")
        if self.max_witness_checks < self.workers:
            raise ValueError("max_witness_checks must be >= workers")


class BountySpec(BaseModel):
    """A SwarmLab ``ProblemSpec`` plus what an outside contributor needs to work on it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    executes_code: bool = True
    verification_seconds: int = Field(default=1800, ge=1, le=86400)
    timed: bool = False
    min_replicates: int = Field(default=3, ge=2, le=31)
    noise_floor_ratio: float = Field(default=0.02, ge=0, lt=1)
    problem: ProblemSpec
    domain: str = Field(min_length=1, max_length=64)
    base_files: dict[str, str] = Field(min_length=1)
    local_check_cmd: str = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self) -> BountySpec:
        baseline = self.problem.baseline_metric
        if baseline is None or not math.isfinite(baseline) or baseline <= 0.0:
            raise ValueError("log-improvement scoring needs a finite baseline_metric > 0")
        if not math.isfinite(self.noise_floor_ratio):
            raise ValueError("noise_floor_ratio must be finite")
        if self.problem.base_sha != canonical_sha256(self.base_files):
            raise ValueError("base_sha must be the canonical digest of base_files")
        return self

    @property
    def verification_problem(self) -> ProblemSpec:
        return self.problem.model_copy(
            update={
                "verifier": self.problem.verifier.model_copy(
                    update={"timeout_seconds": self.verification_seconds}
                )
            }
        )

    @property
    def bounty_id(self) -> str:
        return self.problem.problem_id

    @property
    def baseline(self) -> float:
        assert self.problem.baseline_metric is not None
        return self.problem.baseline_metric

    @property
    def direction(self) -> MetricDirection:
        return self.problem.verifier.direction


class ToolArgs(BaseModel):
    """Unknown arguments are errors, so a client cannot smuggle in a ``model_id``."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class ListBountiesArgs(ToolArgs):
    domain: str | None = Field(default=None, strict=True, min_length=1, max_length=64)


class ClaimLeaseArgs(ToolArgs):
    bounty_id: BountyId
    contributor_id: ContributorId


class CommitPatchArgs(ToolArgs):
    lease_id: LeaseId
    contributor_id: ContributorId
    commit_hash: Hex64


class SubmitPatchArgs(ToolArgs):
    lease_id: LeaseId
    contributor_id: ContributorId
    patch_diff: str = Field(strict=True, min_length=1)
    nonce: Nonce


class GetReceiptArgs(ToolArgs):
    """Give exactly one of ``submission_id`` and ``receipt_id``."""

    submission_id: SubmissionId | None = None
    receipt_id: Hex64 | None = None

    @model_validator(mode="after")
    def _one_key(self) -> GetReceiptArgs:
        if (self.submission_id is None) == (self.receipt_id is None):
            raise ValueError("give exactly one of submission_id and receipt_id")
        return self


class LeaderboardArgs(ToolArgs):
    track: Literal["open_arena", "attested_evals"]
    limit: int = Field(default=25, strict=True, ge=1, le=100)
