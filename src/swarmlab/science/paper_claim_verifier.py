"""Paired finite experiments, not asymptotic proofs or untrusted-code isolation.

A claim compiles to one ``PackSpec`` whose command embeds the trusted worker and the whole claim.
That command runs every baseline and proposed pair, so the pack alone decides the claim: exit
code 0 and ``"verdict": "VERIFIED"`` mean verified. It needs Python 3.12+ and nothing else.

``local_isolated`` runs each arm in its own process and scratch directory and applies the same
decision rule. Each output must name the case, arm and seed that were asked for, but the
operation counts are the worker's own. ``firecracker_spec`` also compiles a ``swarmlab.firecracker-manifest/v1`` manifest
from caller-supplied image digests. No VM is started, so its verdict is always ``INCONCLUSIVE``,
and its pack command exits non-zero with that verdict.

Claims may be stricter than the registered threshold, or swap the arms, but never weaker. The
adversarial controls therefore pass the same validation as every other claim.
"""

import json
import platform
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Annotated, Final, Literal, Self, cast

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from swarmlab.contracts._bounded import read_exact
from swarmlab.contracts.harness_policy import loads_strict_json
from swarmlab.contracts.hashing import canonical_sha256
from swarmlab.contracts.models import MetricDirection
from swarmlab.contracts.pack_spec import (
    DeclarativePackSpec,
    PackIsolationSpec,
    PackRepoPin,
    PackSpecError,
    PackVerifySpec,
)
from swarmlab.sandbox.openswarm import OpenSwarmJailedRunner, OpenSwarmRunnerConfig
from swarmlab.sandbox.rep_isolation import isolated_rep_env
from swarmlab.science import benchmark_worker as workers
from swarmlab.science._science_bounded import PACK_TIMEOUT_SECONDS as PACK_TIMEOUT_SECONDS
from swarmlab.science._science_bounded import check_tree, run_worker

RECEIPT_KIND: Final[Literal["swarmlab.paper_claim_receipt.v1"]] = "swarmlab.paper_claim_receipt.v1"
MANIFEST_SCHEMA: Final = "swarmlab.firecracker-manifest/v1"
CONFIG_FILE: Final = "vm-config.json"
INTERPRETER: Final = "python3"
RUN_TIMEOUT_SECONDS: Final = 10
MAX_STDOUT_BYTES: Final = workers.MAX_OUTPUT_BYTES
MAX_WORKER_SOURCE_BYTES: Final = 65536
MAX_GUEST_CONFIG_BYTES: Final = 16384
MAX_EXIT_CODE: Final = 1024
OVERFLOW_EXIT_CODE: Final = -9  # Normalize the SIGKILL race; None is reserved for timeout.
REPO_PIN: Final = PackRepoPin(
    repo_url="https://github.com/wakesync/swarmlab.git",
    base_sha="0f5c760ddaa67cc1a228107537c882ad8ef4752c",
    allowed_paths=("results/**",),
)

type Arm = Literal["reference", "optimized"]
type Backend = Literal["local_isolated", "firecracker_spec"]
type BenchmarkId = Literal["strassen-1969", "hirschberg-1975", "knuth-morris-pratt-1977"]
type Metric = Literal["products", "cells", "comparisons"]
type ThresholdBasis = Literal["bounded_fixture", "paper_quote"]
type Verdict = Literal["VERIFIED", "CONTRADICTED", "INCONCLUSIVE", "EXECUTION_ERROR"]


def digest(record: str, value: object) -> str:
    """Hash canonical JSON under a domain, so records of different kinds never share a digest."""
    # Up to 32 repeated worker commands including escaping.
    check_tree([record, value], nodes=8192, size=5 * 1024 * 1024)
    return canonical_sha256([f"swarmlab:paper_claim_{record}:v1", value])


class Frozen(BaseModel):
    model_config = ConfigDict(
        strict=True, frozen=True, extra="forbid", revalidate_instances="always", allow_inf_nan=False
    )


class RegisteredPaper(Frozen):
    """The only paper identity that may use a worker, and what that worker measures."""

    benchmark_id: BenchmarkId
    doi: str = Field(min_length=1, max_length=128)
    title: str = Field(min_length=1, max_length=256)
    metric: Metric
    minimum_saving: int = Field(gt=0, le=workers.MAX_SAVING)
    direction: Literal["lower", "higher"] = "lower"
    threshold_basis: ThresholdBasis
    fixture_scope: str = Field(min_length=1, max_length=1024)


REGISTRY: Final = (
    RegisteredPaper(
        benchmark_id="strassen-1969",
        doi="10.1007/BF02165411",
        title="Gaussian elimination is not optimal",
        metric="products",
        minimum_saving=370,
        threshold_basis="bounded_fixture",
        fixture_scope="Scalar products over two integer matrix pairs of each order 2, 4 and 8, "
        "recursing to scalars. Additions, wall time and larger orders are not measured.",
    ),
    RegisteredPaper(
        benchmark_id="hirschberg-1975",
        doi="10.1145/360825.360861",
        title="A linear space algorithm for computing maximal common subsequences",
        metric="cells",
        minimum_saving=16000,
        threshold_basis="bounded_fixture",
        fixture_scope="Peak live table cells while rebuilding a longest common subsequence of two "
        "random strings of length 128 (Algorithm C). String copies, the call stack and wall time "
        "are not measured.",
    ),
    RegisteredPaper(
        benchmark_id="knuth-morris-pratt-1977",
        doi="10.1137/0206024",
        title="Fast Pattern Matching in Strings",
        metric="comparisons",
        minimum_saving=34000,
        threshold_basis="bounded_fixture",
        fixture_scope="Character comparisons, table construction included, summed over one unary, "
        "one periodic, one Fibonacci and one random text. Wall time is not measured.",
    ),
)


class ClaimCheckSpec(Frozen):
    metric: Metric
    minimum_saving: int = Field(gt=0, le=workers.MAX_SAVING)
    tolerance: int = Field(default=0, ge=0, le=workers.MAX_SAVING - 1)
    direction: Literal["lower", "higher"] = "lower"
    invariant: Literal["equal_results"] = "equal_results"

    @model_validator(mode="after")
    def nontrivial(self) -> Self:
        if self.tolerance >= self.minimum_saving:
            raise ValueError("tolerance erases improvement")
        return self


class PaperClaim(Frozen):
    claim_id: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]{0,127}$")
    check: ClaimCheckSpec
    baseline: Arm = "reference"
    proposed: Arm = "optimized"
    backend: Backend = "local_isolated"
    reps: int = Field(default=3, ge=workers.MIN_REPS, le=workers.MAX_REPS)

    @model_validator(mode="after")
    def distinct(self) -> Self:
        if self.baseline == self.proposed:
            raise ValueError("identical arms")
        return self


class GuestArtifact(Frozen):
    file: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size_bytes: int = Field(gt=0, le=2**63 - 1)


class GuestRootfs(GuestArtifact):
    format: Literal["ext4", "squashfs"]


class GuestImage(Frozen):
    """Measured digests of the images to boot. There is no default: nobody can guess a digest."""

    firecracker_version: str = Field(pattern=r"^[0-9]{1,4}\.[0-9]{1,4}\.[0-9]{1,4}$")
    guest_uid: int = Field(default=1000, gt=0, le=2**32 - 2)
    guest_gid: int = Field(default=1000, gt=0, le=2**32 - 2)
    jailer_uid: int = Field(default=65532, gt=0, le=2**32 - 2)
    jailer_gid: int = Field(default=65532, gt=0, le=2**32 - 2)
    kernel: GuestArtifact
    rootfs: GuestRootfs
    firecracker: GuestArtifact
    jailer: GuestArtifact

    @model_validator(mode="after")
    def distinct_files(self) -> Self:
        artifacts = (self.kernel, self.rootfs, self.firecracker, self.jailer)
        if len({CONFIG_FILE, *(a.file for a in artifacts)}) != 5:
            raise ValueError("artifact file names must be distinct")
        return self


class PaperSpec(Frozen):
    benchmark_id: BenchmarkId
    title: str = Field(min_length=1, max_length=256)
    doi: str = Field(min_length=1, max_length=128)
    claims: tuple[PaperClaim, ...] = Field(min_length=1, max_length=32)
    repo_pin: PackRepoPin = REPO_PIN
    guest: GuestImage | None = None

    @model_validator(mode="after")
    def registered(self) -> Self:
        entry = self.registration()
        if (self.doi, self.title) != (entry.doi, entry.title):
            raise ValueError("title or DOI does not match the registered paper")
        if any(c.check.metric != entry.metric for c in self.claims):
            raise ValueError("metric is not registered for this paper")
        if any(c.check.direction != entry.direction for c in self.claims):
            raise ValueError("direction is not registered for this paper")
        # A tolerance lowers the bar too, so compare what the decision rule really requires.
        required = min(c.check.minimum_saving - c.check.tolerance for c in self.claims)
        if required < entry.minimum_saving:
            raise ValueError("threshold is weaker than the registered one")
        if self.repo_pin != REPO_PIN:
            raise ValueError("unknown repository pin")
        if len({c.claim_id for c in self.claims}) != len(self.claims):
            raise ValueError("duplicate claims")
        if self.guest is None and any(c.backend == "firecracker_spec" for c in self.claims):
            raise ValueError("firecracker_spec needs guest image digests")
        return self

    def registration(self) -> RegisteredPaper:
        for entry in REGISTRY:
            if entry.benchmark_id == self.benchmark_id:
                return entry
        raise ValueError(f"unknown benchmark_id: {self.benchmark_id!r}")


class GuestPlan(Frozen):
    """A manifest and the exact text of the VM configuration file that it pins."""

    manifest: dict[str, JsonValue]
    config_json: str = Field(min_length=2, max_length=MAX_GUEST_CONFIG_BYTES)

    @model_validator(mode="before")
    @classmethod
    def bounded(cls, data: object) -> object:
        check_tree(data, nodes=1024, size=2 * MAX_GUEST_CONFIG_BYTES)
        return data

    @model_validator(mode="after")
    def config_bytes(self) -> Self:
        if len(self.config_json.encode()) > MAX_GUEST_CONFIG_BYTES:
            raise ValueError("guest config too large")
        return self


class ExecutionPlan(Frozen):
    claim: PaperClaim
    pack: DeclarativePackSpec
    runs: tuple[PackVerifySpec, ...] = Field(max_length=2 * workers.MAX_REPS)
    guest: GuestPlan | None = None


def compile_guest_plan(guest: GuestImage, isolation: PackIsolationSpec) -> GuestPlan:
    guest = GuestImage.model_validate(guest)
    isolation = PackIsolationSpec.model_validate(isolation)
    config = OpenSwarmJailedRunner(
        OpenSwarmRunnerConfig(
            # File names, as seen from inside the jail.
            kernel_path=Path(guest.kernel.file),
            rootfs_path=Path(guest.rootfs.file),
            cpus=isolation.vcpus,
            memory_mib=isolation.mem_mib,
        )
    ).build_firecracker_vm_config()
    config_json = json.dumps(config, sort_keys=True, allow_nan=False)
    raw = config_json.encode("utf-8")
    if len(raw) > MAX_GUEST_CONFIG_BYTES:
        raise ValueError("guest config too large")
    return GuestPlan(
        manifest={
            "schema": MANIFEST_SCHEMA,
            "firecracker_version": guest.firecracker_version,
            "network_isolated": isolation.network_mode == "none",
            "guest_uid": guest.guest_uid,
            "guest_gid": guest.guest_gid,
            "jailer_enabled": True,
            "jailer_uid": guest.jailer_uid,
            "jailer_gid": guest.jailer_gid,
            "artifacts": {
                "config": {
                    "file": CONFIG_FILE,
                    "sha256": sha256(raw).hexdigest(),
                    "size_bytes": len(raw),
                },
                "kernel": guest.kernel.model_dump(),
                "rootfs": guest.rootfs.model_dump(),
                "firecracker": guest.firecracker.model_dump(),
                "jailer": guest.jailer.model_dump(),
            },
        },
        config_json=config_json,
    )


def compile_claim_to_pack_spec(paper: PaperSpec, claim: PaperClaim) -> ExecutionPlan:
    paper = PaperSpec.model_validate(paper)
    claim = PaperClaim.model_validate(claim)
    if claim not in paper.claims:
        raise ValueError("claim not registered")
    path = Path(workers.__file__)
    if path.name in ("", ".", ".."):
        raise ValueError("invalid worker path")
    source = (
        read_exact(path, MAX_WORKER_SOURCE_BYTES).decode().replace("\r\n", "\n").replace("\r", "\n")
    )
    if "\0" in source or not 0 < len(source.encode("utf8")) <= MAX_WORKER_SOURCE_BYTES:
        raise ValueError("worker source size out of bounds")
    worker = (INTERPRETER, "-I", "-S", "-c", f"exec({source!r})")
    runs = tuple(
        PackVerifySpec(
            command=(*worker, "run", claim.check.metric, arm, str(seed)),
            metric_key="cost",
            direction=MetricDirection.MINIMIZE
            if claim.check.direction == "lower"
            else MetricDirection.MAXIMIZE,
            timeout_seconds=RUN_TIMEOUT_SECONDS,
            required_schema_keys=("case", "arm", "seed", "result"),
        )
        for seed in range(claim.reps)
        for arm in (claim.baseline, claim.proposed)
    )
    paired_claim = {
        "benchmark_id": paper.benchmark_id,
        "doi": paper.doi,
        "claim_id": claim.claim_id,
        "backend": claim.backend,
        "case": claim.check.metric,
        "baseline": claim.baseline,
        "proposed": claim.proposed,
        "reps": claim.reps,
        "minimum_saving": claim.check.minimum_saving,
        "tolerance": claim.check.tolerance,
        "direction": claim.check.direction,
        "invariant": claim.check.invariant,
    }
    paired_claim_json = json.dumps(paired_claim, allow_nan=False)
    if len(paired_claim_json.encode("utf8")) > workers.MAX_CLAIM_JSON_BYTES:
        raise ValueError("claim JSON size out of bounds")
    pack = DeclarativePackSpec(
        problem_id=claim.claim_id,
        title=paper.title,
        description=paper.registration().fixture_scope,
        repo_pin=paper.repo_pin,
        verify=PackVerifySpec(
            command=(*worker, "verify", paired_claim_json),
            metric_key="worst_saving",
            # The sign of a saving already accounts for the claimed direction.
            direction=MetricDirection.MAXIMIZE,
            timeout_seconds=PACK_TIMEOUT_SECONDS,
            required_schema_keys=(
                *paired_claim,
                "costs",
                "result_sha256",
                "savings",
                "verdict",
                "error",
            ),
        ),
        tags=(f"doi:{paper.doi}",),
    )
    guest = None
    if claim.backend == "firecracker_spec" and paper.guest is not None:
        guest = compile_guest_plan(paper.guest, pack.isolation)
    return ExecutionPlan(claim=claim, pack=pack, runs=runs, guest=guest)


class Evidence(Frozen):
    seed: int = Field(ge=workers.MIN_SEED, le=workers.MAX_SEED)
    arm: Arm
    cost: int = Field(gt=0, le=workers.MAX_COST)
    case: Metric
    result: tuple[
        Annotated[int, Field(ge=-workers.MAX_RESULT_ABS, le=workers.MAX_RESULT_ABS)], ...
    ] = Field(min_length=1, max_length=workers.MAX_RESULT_LEN)


def parse_evidence(
    stdout: bytes, spec: PackVerifySpec, case: Metric, arm: Arm, seed: int
) -> Evidence:
    """Accept only strict JSON that names the requested case, arm and seed."""
    if len(stdout) > MAX_STDOUT_BYTES:
        raise ValueError("worker stdout too large")
    if type(seed) is not int or not workers.MIN_SEED <= seed <= workers.MAX_SEED:
        raise ValueError("seed out of bounds")
    if case not in workers.CASES or arm not in workers.ARMS:
        raise ValueError("unknown case or arm")
    text = stdout.decode()
    payload = loads_strict_json(text, finite=True)
    check_tree(payload, nodes=workers.MAX_RESULT_LEN + 16, size=MAX_STDOUT_BYTES)
    if not isinstance(payload, dict):
        raise PackSpecError("worker output must be a JSON object")
    spec.validate_output_payload(cast("dict[str, object]", payload))
    item = Evidence.model_validate_json(text)
    if (item.case, item.arm, item.seed) != (case, arm, seed):
        raise PackSpecError("worker output does not match the requested run")
    return item


class RunRecord(Frozen):
    """What one worker process did. The exit code is null when the run timed out."""

    exit_code: int | None = Field(ge=-MAX_EXIT_CODE, le=MAX_EXIT_CODE)
    stdout_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    stderr_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class ClaimVerificationReceipt(Frozen):
    kind: Literal["swarmlab.paper_claim_receipt.v1"] = RECEIPT_KIND
    benchmark_id: BenchmarkId
    doi: str = Field(min_length=1, max_length=128)
    claim_id: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]{0,127}$")
    backend: Backend
    threshold_basis: ThresholdBasis
    fixture_scope: str = Field(min_length=1, max_length=1024)
    python_version: str = Field(min_length=1, max_length=128)
    run_timeout_seconds: int = Field(ge=1, le=PACK_TIMEOUT_SECONDS)
    input_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    pack_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    runs_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    guest_manifest_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    runs: tuple[RunRecord, ...] = Field(max_length=2 * workers.MAX_REPS)
    costs: tuple[Annotated[int, Field(gt=0, le=workers.MAX_COST)], ...] = Field(
        max_length=2 * workers.MAX_REPS
    )
    savings: tuple[Annotated[int, Field(ge=-workers.MAX_COST, le=workers.MAX_COST)], ...] = Field(
        max_length=workers.MAX_REPS
    )
    verdict: Verdict
    error: str | None = Field(default=None, min_length=1, max_length=256)

    @property
    def receipt_id(self) -> str:
        return digest("receipt", self.model_dump(mode="json"))


def verify_paper_claim(paper: PaperSpec, claim: PaperClaim) -> ClaimVerificationReceipt:
    paper = PaperSpec.model_validate(paper)
    claim = PaperClaim.model_validate(claim)
    plan = compile_claim_to_pack_spec(paper, claim)
    entry = paper.registration()
    # Sibling claims cannot affect this verdict, so they stay out of its receipt.
    claim_input = paper.model_copy(update={"claims": (claim,)})
    records: list[RunRecord] = []
    evidence: list[Evidence] = []
    savings: list[int] = []

    def receipt(verdict: Verdict, error: str | None = None) -> ClaimVerificationReceipt:
        valid_timeouts = [
            spec.timeout_seconds
            for spec in plan.runs
            if type(spec.timeout_seconds) is int
            and 1 <= spec.timeout_seconds <= PACK_TIMEOUT_SECONDS
        ]
        return ClaimVerificationReceipt(
            benchmark_id=entry.benchmark_id,
            doi=entry.doi,
            claim_id=claim.claim_id,
            backend=claim.backend,
            threshold_basis=entry.threshold_basis,
            fixture_scope=entry.fixture_scope,
            # Workers run under sys.executable, so this is their interpreter too.
            python_version=f"{platform.python_implementation()} {platform.python_version()}",
            run_timeout_seconds=max(valid_timeouts, default=RUN_TIMEOUT_SECONDS),
            input_sha256=digest("input", claim_input.model_dump(mode="json")),
            pack_sha256=plan.pack.spec_sha256(),
            runs_sha256=digest("runs", [spec.model_dump(mode="json") for spec in plan.runs]),
            guest_manifest_sha256=digest("guest", plan.guest.manifest) if plan.guest else None,
            runs=tuple(records),
            costs=tuple(e.cost for e in evidence),
            savings=tuple(savings),
            verdict=verdict,
            error=error,
        )

    def record(exit_code: int | None, stdout: bytes | None, stderr: bytes | None) -> None:
        out, err = (sha256(raw or b"").hexdigest() for raw in (stdout, stderr))
        records.append(RunRecord(exit_code=exit_code, stdout_sha256=out, stderr_sha256=err))

    if len(plan.runs) != 2 * claim.reps:
        return receipt("EXECUTION_ERROR", "incomplete experiment plan")
    if any(len(spec.command) < 2 or spec.command[0] != INTERPRETER for spec in plan.runs):
        return receipt("EXECUTION_ERROR", "unexpected interpreter")
    if any(
        type(spec.timeout_seconds) is not int
        or not 1 <= spec.timeout_seconds <= PACK_TIMEOUT_SECONDS
        for spec in plan.runs
    ):
        return receipt("EXECUTION_ERROR", "invalid run timeout")
    if claim.backend == "firecracker_spec":
        if plan.guest is None:
            return receipt("EXECUTION_ERROR", "missing guest plan")
        return receipt("INCONCLUSIVE", workers.GUEST_ERROR)
    try:
        deadline = monotonic() + PACK_TIMEOUT_SECONDS
        with TemporaryDirectory() as tmp:
            base = Path(tmp).resolve(strict=True)
            for index, spec in enumerate(plan.runs):
                with isolated_rep_env(base, base_env={}) as rep:
                    run = run_worker(
                        (sys.executable, *spec.command[1:]),
                        rep.root,
                        dict(rep.env),
                        min(deadline, monotonic() + spec.timeout_seconds),
                        MAX_STDOUT_BYTES,
                    )
                if len(run.stdout) > MAX_STDOUT_BYTES:
                    record(OVERFLOW_EXIT_CODE, run.stdout, run.stderr)
                    return receipt("EXECUTION_ERROR", "worker stdout too large")
                if len(run.stderr) > MAX_STDOUT_BYTES:
                    record(OVERFLOW_EXIT_CODE, run.stdout, run.stderr)
                    return receipt("EXECUTION_ERROR", "worker stderr too large")
                record(run.returncode, run.stdout, run.stderr)
                if run.returncode:
                    return receipt("EXECUTION_ERROR", "worker exit code")
                if run.stderr:
                    return receipt("EXECUTION_ERROR", "worker stderr")
                arm = (claim.baseline, claim.proposed)[index % 2]
                evidence.append(
                    parse_evidence(run.stdout, spec, claim.check.metric, arm, index // 2)
                )
    except subprocess.TimeoutExpired as exc:
        record(None, exc.stdout, exc.stderr)
        return receipt("EXECUTION_ERROR", "TimeoutExpired")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return receipt("EXECUTION_ERROR", type(exc).__name__)
    if len(evidence) != 2 * claim.reps:
        return receipt("EXECUTION_ERROR", "incomplete evidence")
    savings, verdict, error = workers.judge(
        [(e.cost, e.result) for e in evidence],
        claim.check.direction,
        claim.check.minimum_saving,
        claim.check.tolerance,
    )
    return receipt(verdict, error)


def verify_paper(paper: PaperSpec) -> tuple[ClaimVerificationReceipt, ...]:
    paper = PaperSpec.model_validate(paper)
    return tuple(verify_paper_claim(paper, c) for c in paper.claims)


def adversarial_checks(paper: PaperSpec, claim: PaperClaim) -> tuple[ClaimVerificationReceipt, ...]:
    """Execute impossible and reversed controls rather than trusting positive results."""
    paper = PaperSpec.model_validate(paper)
    claim = PaperClaim.model_validate(claim)
    if claim not in paper.claims:
        raise ValueError("claim not registered")
    inflated = claim.check.model_copy(update={"minimum_saving": workers.MAX_SAVING, "tolerance": 0})
    variants = (
        claim.model_copy(update={"check": inflated}),
        claim.model_copy(update={"baseline": claim.proposed, "proposed": claim.baseline}),
    )
    return tuple(verify_paper(paper.model_copy(update={"claims": (v,)}))[0] for v in variants)
