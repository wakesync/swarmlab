"""Paired finite experiments, not asymptotic proofs or untrusted-code isolation.

Guest jobs embed the trusted worker over the pinned repo base. Run each argv
in a fresh scratch directory with Python 3.12+ and the pack's isolation policy.
The first proposed job is the standalone pack probe; only all pairs count.
"""

import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from swarmlab.contracts.models import MetricDirection
from swarmlab.contracts.pack_spec import DeclarativePackSpec, PackRepoPin, PackVerifySpec
from swarmlab.sandbox.rep_isolation import isolated_rep_env
from swarmlab.science import benchmark_papers as workers


class Frozen(BaseModel):
    model_config = ConfigDict(
        strict=True, frozen=True, extra="forbid", revalidate_instances="always", allow_inf_nan=False
    )


class ClaimCheckSpec(Frozen):
    metric: Literal["products", "cells", "comparisons"]
    minimum_saving: int = Field(gt=0, le=10**9)
    tolerance: int = Field(default=0, ge=0)
    direction: Literal["lower", "higher"] = "lower"
    invariant: Literal["equal_results"] = "equal_results"

    @model_validator(mode="after")
    def nontrivial(self) -> Self:
        if self.tolerance >= self.minimum_saving:
            raise ValueError("tolerance erases improvement")
        return self


type Arm = Literal["reference", "optimized"]


class PaperClaim(Frozen):
    claim_id: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]{0,127}$")
    check: ClaimCheckSpec
    baseline: Arm = "reference"
    proposed: Arm = "optimized"
    backend: Literal["local_isolated", "firecracker_spec"] = "local_isolated"
    reps: int = Field(default=3, ge=2, le=16)

    @model_validator(mode="after")
    def distinct(self) -> Self:
        if self.baseline == self.proposed:
            raise ValueError("identical arms")
        return self


class PaperSpec(Frozen):
    title: str = Field(pattern=r"^[^\x00-\x1f\x7f]+$", max_length=256)
    doi: str = Field(pattern=r"^10\.[0-9]{4,9}/\S+$", max_length=256)
    claims: tuple[PaperClaim, ...] = Field(min_length=1, max_length=32)
    repo_pin: PackRepoPin = PackRepoPin(
        repo_url="https://github.com/dmarzzz/swarm-lab.git",
        base_sha="0f5c760ddaa67cc1a228107537c882ad8ef4752c",
        allowed_paths=("results/**",),
    )

    @model_validator(mode="after")
    def unique(self) -> Self:
        if not self.title.strip() or len({c.claim_id for c in self.claims}) != len(self.claims):
            raise ValueError("empty title or duplicate claims")
        return self


class ExecutionPlan(Frozen):
    claim: PaperClaim
    pack: DeclarativePackSpec
    commands: tuple[tuple[str, ...], ...]
    backend: Literal["local_isolated", "firecracker_spec"]


def compile_claim_to_pack_spec(paper: PaperSpec, claim: PaperClaim) -> ExecutionPlan:
    paper = PaperSpec.model_validate(paper)
    if claim not in paper.claims:
        raise ValueError("claim not registered")
    source = Path(workers.__file__).read_text(encoding="utf8")
    commands = tuple(
        ("python3", "-I", "-S", "-c", f"exec({source!r})", claim.check.metric, arm, str(seed))
        for seed in range(claim.reps)
        for arm in (claim.baseline, claim.proposed)
    )
    verify = PackVerifySpec(
        command=commands[1],
        metric_key="cost",
        direction=MetricDirection.MINIMIZE
        if claim.check.direction == "lower"
        else MetricDirection.MAXIMIZE,
        timeout_seconds=2,
        required_schema_keys=("case", "arm", "seed", "result"),
    )
    return ExecutionPlan(
        claim=claim,
        pack=DeclarativePackSpec(
            problem_id=claim.claim_id, title=paper.title, repo_pin=paper.repo_pin, verify=verify
        ),
        commands=commands,
        backend=claim.backend,
    )


class Evidence(Frozen):
    seed: int
    arm: Arm
    cost: int = Field(gt=0, le=10**9)
    case: str
    result: tuple[int, ...] = Field(min_length=1, max_length=256)


class ClaimVerificationReceipt(Frozen):
    claim_id: str
    input_sha256: str
    commands_sha256: str
    raw_sha256: tuple[str, ...]
    costs: tuple[int, ...]
    savings: tuple[int, ...]
    verdict: Literal["VERIFIED", "CONTRADICTED", "INCONCLUSIVE", "EXECUTION_ERROR"]
    error: str | None = None

    @property
    def receipt_id(self) -> str:
        return sha256(self.model_dump_json().encode()).hexdigest()


def verify_paper_claim(paper: PaperSpec, claim: PaperClaim) -> ClaimVerificationReceipt:
    plan = compile_claim_to_pack_spec(paper, claim)
    hashes: list[str] = []
    evidence: list[Evidence] = []
    savings: list[int] = []

    def receipt(
        verdict: Literal["VERIFIED", "CONTRADICTED", "INCONCLUSIVE", "EXECUTION_ERROR"],
        error: str | None = None,
    ) -> ClaimVerificationReceipt:
        return ClaimVerificationReceipt(
            claim_id=claim.claim_id,
            input_sha256=sha256(paper.model_dump_json().encode()).hexdigest(),
            commands_sha256=sha256(json.dumps(plan.commands).encode()).hexdigest(),
            raw_sha256=tuple(hashes),
            costs=tuple(e.cost for e in evidence),
            savings=tuple(savings),
            verdict=verdict,
            error=error,
        )

    if len(plan.commands) != 2 * claim.reps:
        return receipt("EXECUTION_ERROR", "incomplete experiment plan")
    if plan.backend == "firecracker_spec":
        return receipt("INCONCLUSIVE", "guest not executed")
    try:
        with TemporaryDirectory() as base:
            for index, argv in enumerate(plan.commands):
                with isolated_rep_env(base, base_env={}) as rep:
                    run = subprocess.run(
                        (sys.executable, *argv[1:]),
                        cwd=rep.root,
                        env=rep.env,
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        timeout=plan.pack.verify.timeout_seconds,
                        check=False,
                    )
                hashes.append(sha256(run.stdout).hexdigest())
                if run.returncode or run.stderr or len(run.stdout) > 8192:
                    return receipt("EXECUTION_ERROR", "worker failure")
                item = Evidence.model_validate_json(run.stdout)
                # Canonical trusted replay binds all fields, including seed and arm,
                # and rejects duplicate JSON keys and plausible but altered counts.
                arm = (claim.baseline, claim.proposed)[index % 2]
                if run.stdout != workers.artifact(claim.check.metric, arm, index // 2):
                    return receipt("EXECUTION_ERROR", "artifact mismatch")
                evidence.append(item)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return receipt("EXECUTION_ERROR", type(exc).__name__)
    for left, right in zip(evidence[::2], evidence[1::2], strict=True):
        if left.result != right.result:
            return receipt("CONTRADICTED", "result invariant failed")
        savings.append((left.cost - right.cost) * (1 if claim.check.direction == "lower" else -1))
    threshold = claim.check.minimum_saving - claim.check.tolerance
    if min(savings) >= threshold:
        return receipt("VERIFIED")
    return receipt("CONTRADICTED" if max(savings) < threshold else "INCONCLUSIVE")


def verify_paper(paper: PaperSpec) -> tuple[ClaimVerificationReceipt, ...]:
    return tuple(verify_paper_claim(paper, c) for c in paper.claims)


def adversarial_checks(paper: PaperSpec, claim: PaperClaim) -> tuple[ClaimVerificationReceipt, ...]:
    """Execute impossible and reversed controls rather than trusting positive results."""
    inflated = claim.check.model_copy(update={"minimum_saving": 10**9, "tolerance": 0})
    variants = (
        claim.model_copy(update={"check": inflated}),
        claim.model_copy(update={"baseline": claim.proposed, "proposed": claim.baseline}),
    )
    return tuple(verify_paper(paper.model_copy(update={"claims": (v,)}))[0] for v in variants)
