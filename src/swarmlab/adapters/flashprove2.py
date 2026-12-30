"""FlashProve v0.20.0 contracts from docs/FP2_PACKS.json. No imported frontier."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import cast

from swarmlab.contracts.fp2 import BASE_SHA as BASE_SHA
from swarmlab.contracts.fp2 import TREES, fp2_bound, fp2_digest
from swarmlab.contracts.models import MetricDirection, ProblemSpec, VerifierSpec

from .flashprove import DEFAULT_REPO_URL, ImportedEvidence

MAX_FP2_PROBLEM_ID_CHARS = 128
MAX_FP2_PATHS = 256
MAX_FP2_PATH_CHARS = 256
MAX_FP2_REFERENCE_CHARS = 2_048
MAX_FP2_TIMEOUT_SECONDS = 86_400
MAX_FP2_CMD_ARGS = 64
MAX_FP2_CMD_ARG_CHARS = 4_096

_SHA_RE = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$", re.ASCII)


def _validate_glob_tuple(paths: object, label: str) -> None:
    if type(paths) is not tuple:
        raise ValueError(f"{label} must be a tuple of path patterns")
    items = cast(tuple[object, ...], paths)
    if not items or len(items) > MAX_FP2_PATHS:
        raise ValueError(f"{label} must contain 1 to {MAX_FP2_PATHS} patterns")
    for pattern in items:
        if (
            type(pattern) is not str
            or not pattern.strip()
            or len(pattern) > MAX_FP2_PATH_CHARS
            or "\\" in pattern
            or "\x00" in pattern
            or pattern.startswith("/")
            or any(part in ("", ".", "..") for part in pattern.split("/"))
        ):
            raise ValueError(f"unsafe {label} pattern: {pattern!r}")


@dataclass(frozen=True)
class Pack:
    mirror_profile: str
    hardware: str
    allowed: tuple[str, ...]
    frozen: tuple[str, ...]
    verifier: VerifierSpec
    reference: str
    evidence: ImportedEvidence = ImportedEvidence.CLAIMED_ONLY

    def __post_init__(self) -> None:
        if type(self.mirror_profile) is not str or self.mirror_profile not in TREES:
            raise ValueError(f"unknown mirror_profile: {self.mirror_profile!r}")
        if (
            type(self.hardware) is not str
            or not self.hardware.strip()
            or len(self.hardware) > MAX_FP2_PROBLEM_ID_CHARS
            or any(ch in self.hardware for ch in ("\x00", "\r", "\n"))
        ):
            raise ValueError("hardware must be a bounded non-empty string")
        _validate_glob_tuple(self.allowed, "allowed")
        _validate_glob_tuple(self.frozen, "frozen")
        if not isinstance(cast(object, self.verifier), VerifierSpec):
            raise ValueError("verifier must be a VerifierSpec")
        timeout = self.verifier.timeout_seconds
        if type(timeout) is not int or not 1 <= timeout <= MAX_FP2_TIMEOUT_SECONDS:
            raise ValueError(
                f"verifier timeout_seconds must be between 1 and {MAX_FP2_TIMEOUT_SECONDS}"
            )
        cmd = self.verifier.command
        if (
            not cmd
            or len(cmd) > MAX_FP2_CMD_ARGS
            or any(
                type(tok) is not str
                or not tok.strip()
                or "\x00" in tok
                or len(tok) > MAX_FP2_CMD_ARG_CHARS
                for tok in cmd
            )
        ):
            raise ValueError("verifier command tokens must be bounded non-empty strings")
        if (
            type(self.reference) is not str
            or not self.reference.strip()
            or len(self.reference) > MAX_FP2_REFERENCE_CHARS
            or "\x00" in self.reference
        ):
            raise ValueError("reference must be a bounded non-empty string")
        if self.evidence is not ImportedEvidence.CLAIMED_ONLY:
            raise ValueError("FP2 packs carry CLAIMED_ONLY reference evidence")


_FP2_PACKS_DATA: dict[str, Pack] = {
    "fp2-proved-fast-cpu": Pack(
        mirror_profile="fp2-cpu-mirror",
        hardware="cpu_firecracker",
        allowed=(
            "proved/fast/simd.rs",
            "proved/fast/simd_clmul.rs",
            "proved/fast/par.rs",
            "proved/fast/heap.rs",
        ),
        frozen=(
            "proved/src/**",
            "proved/FV/**",
            "proved/bin/**",
            "proved/tests/**",
            "proved/web/**",
            "proved/build.sh",
            "proved/check.sh",
            "proved/alike.sh",
            "proved/flags",
            "proved/pins",
            "proved/fast/cpu.rs",
            "proved/fast/*.flags",
            "examples/**",
            "scripts/**",
            "tests/**",
            "lean/**",
            "third_party/**",
        ),
        verifier=VerifierSpec(
            command=(
                "python3",
                "-B",
                "scripts/bench_fp2_verifier.py",
                "--profile",
                "proved-fast",
                "--reps",
                "5",
                "--warmup",
                "1",
                "--json",
            ),
            timeout_seconds=1200,
            metric_key="verify_j1_wall_s",
            direction=MetricDirection.MINIMIZE,
            parse_mode="json_stdout",
        ),
        reference="proved/README.md (Xeon 6975P-C, single-core v3/v4 median of 3): fastest 1K: 0.2-0.4s, fastest 256K: 2.2-2.7s, long-bf16 total: 1.7-2.8s; local Witness baseline must be measured on target hardware.",
    ),
    "fp2-verifier-indexer-cpu": Pack(
        mirror_profile="fp2-cpu-mirror",
        hardware="cpu_firecracker",
        allowed=("verifier/src/**",),
        frozen=(
            "verifier/Cargo.toml",
            "build.sh",
            "proved/**",
            "client/**",
            "examples/**",
            "scripts/**",
            "tests/**",
            "lean/**",
            "third_party/**",
        ),
        verifier=VerifierSpec(
            command=(
                "python3",
                "-B",
                "scripts/bench_fp2_verifier.py",
                "--profile",
                "verifier-indexer",
                "--reps",
                "5",
                "--warmup",
                "1",
                "--json",
            ),
            timeout_seconds=1200,
            metric_key="verifier_batch_wall_s",
            direction=MetricDirection.MINIMIZE,
            parse_mode="json_stdout",
        ),
        reference="upstream v0.20.0: Measure deterministic baseline on robot-swarm Firecracker hardware.",
    ),
    "fp2-proved-core-verified": Pack(
        mirror_profile="fp2-formal-mirror",
        hardware="formal_lean_host",
        allowed=(
            "proved/src/**",
            "proved/FV/Proof/**",
            "proved/FV/Op/**",
            "proved/FV/Sound/**",
            "proved/FV/Gen/**",
        ),
        frozen=(
            "proved/FV/Top.lean",
            "proved/FV/TopTwin.lean",
            "proved/FV/TopJudge.lean",
            "proved/FV/TopMain.lean",
            "proved/FV/Given.lean",
            "proved/Final.lean",
            "proved/flags",
            "proved/pins",
            "proved/names.txt",
            "proved/build.sh",
            "proved/check.sh",
            "proved/alike.sh",
            "proved/translate.sh",
            "lean/**",
            "examples/**",
            "scripts/**",
        ),
        verifier=VerifierSpec(
            command=("python3", "-B", "scripts/bench_fp2_formal_core.py"),
            timeout_seconds=3600,
            metric_key="fv_plain_wall_s",
            direction=MetricDirection.MINIMIZE,
            parse_mode="json_stdout",
        ),
        reference="proved/README.md (plain build single-core median): fastest 1K plain: 0.9s, fastest 256K plain: 7.3s, long-bf16 total plain: 5.7-9.2s.",
    ),
    "fp2-planner-protocol-opt": Pack(
        mirror_profile="fp2-formal-mirror",
        hardware="formal_lean_host",
        allowed=("plan/**",),
        frozen=(
            "plan/audit/**",
            "plan/unique.py",
            "plan/forced.py",
            "plan/bounds.py",
            "plan/__init__.py",
            "plan/binary.py",
            "plan/check.py",
            "plan/clear.py",
            "plan/codes.py",
            "plan/commitments.py",
            "plan/cuts.py",
            "plan/draws.py",
            "plan/early_rows.py",
            "plan/engine.py",
            "plan/equation.py",
            "plan/extra.py",
            "plan/filed.py",
            "plan/folds.py",
            "plan/indexed.py",
            "plan/indexer.py",
            "plan/limbs.py",
            "plan/matrices.py",
            "plan/memory.py",
            "plan/moves/__init__.py",
            "plan/moves/algebra.py",
            "plan/moves/extension.py",
            "plan/moves/folding.py",
            "plan/moves/laps.py",
            "plan/moves/later.py",
            "plan/moves/roots.py",
            "plan/moves/rules.py",
            "plan/moves/schedule.py",
            "plan/moves/syntax.py",
            "plan/named.py",
            "plan/onefold.py",
            "plan/places.py",
            "plan/program.py",
            "plan/progress.py",
            "plan/rationals.py",
            "plan/remake.py",
            "plan/rooms.py",
            "plan/running.py",
            "plan/short.py",
            "plan/size.py",
            "plan/slopes.py",
            "plan/tape.py",
            "plan/tensors.py",
            "plan/tie.py",
            "plan/tiles.py",
            "plan/unwritten.py",
            "plan/wholes.py",
            "plan/words.py",
            "plan/zeros.py",
            "lean/**",
            "proved/**",
            "statement/**",
            "examples/**",
            "scripts/**",
            "tests/**",
        ),
        verifier=VerifierSpec(
            command=("python3", "-B", "scripts/bench_fp2_planner.py"),
            timeout_seconds=3600,
            metric_key="proof_bytes",
            direction=MetricDirection.MINIMIZE,
            parse_mode="json_stdout",
        ),
        reference="RESULTS.md (format IV listed keys): fastest 1K: 23.2 MB (121.0 Lean bits), hidden 1K: 23.6 MB (120.5 bits), bf16 1K: 23.9 MB (120.2 bits), fastest 256K: 101 MB.",
    ),
    "fp2-gpu-prover-h100": Pack(
        mirror_profile="fp2-cpu-mirror",
        hardware="gpu_h100",
        allowed=("prover/**",),
        frozen=(
            "cpu/**",
            "proved/**",
            "verifier/**",
            "plan/**",
            "lean/**",
            "tests/**",
            "examples/**",
            "scripts/**",
        ),
        verifier=VerifierSpec(
            command=("python3", "-B", "scripts/bench_fp2_gpu_prover.py"),
            timeout_seconds=3600,
            metric_key="prover_tok_per_s_per_h100",
            direction=MetricDirection.MAXIMIZE,
            parse_mode="json_stdout",
        ),
        reference="README.md (8x H100 Maverick full batches): fastest 1K: 3680 tok/s/H100, fastest 8K: 1630, hidden 1K: 2900, bf16 1K: 852, fastest 128K: 430.",
    ),
}

FP2_PACKS: Mapping[str, Pack] = MappingProxyType(_FP2_PACKS_DATA)


def build_fp2_problem(problem_id: str, *, base_sha: str = BASE_SHA) -> ProblemSpec:
    problem_id_obj = cast(object, problem_id)
    if (
        type(problem_id_obj) is not str
        or not problem_id_obj
        or len(problem_id_obj) > MAX_FP2_PROBLEM_ID_CHARS
        or problem_id_obj not in FP2_PACKS
    ):
        raise ValueError(f"unknown FP2 problem_id: {problem_id_obj!r}")
    base_sha_obj = cast(object, base_sha)
    if type(base_sha_obj) is not str or not _SHA_RE.fullmatch(base_sha_obj):
        raise ValueError("base_sha must be a 40 or 64 character lowercase hex SHA")
    pack = FP2_PACKS[problem_id_obj]
    if pack.mirror_profile not in TREES:
        raise ValueError(f"unknown FP2 mirror profile: {pack.mirror_profile!r}")
    return ProblemSpec(
        problem_id=problem_id_obj,
        title=f"FlashProve 2: {problem_id_obj}",
        description=f"{pack.verifier.direction.value} {pack.verifier.metric_key} without weakening verification.",
        repo_url=DEFAULT_REPO_URL,
        base_sha=base_sha_obj,
        allowed_paths=pack.allowed,
        frozen_paths=pack.frozen,
        verifier=pack.verifier,
        tags=("flashprove2", pack.hardware, pack.mirror_profile, TREES[pack.mirror_profile]),
    )


def fp2_lock(problem: ProblemSpec) -> dict[str, str]:
    if not isinstance(cast(object, problem), ProblemSpec):
        raise ValueError("unreviewed FP2 spec or mirror")
    if problem.problem_id not in FP2_PACKS or len(problem.tags) < 2:
        raise ValueError("unreviewed FP2 spec or mirror")
    if not fp2_bound(problem) or problem != build_fp2_problem(problem.problem_id):
        raise ValueError("unreviewed FP2 spec or mirror")
    return dict(
        kind="swarmlab.fp2_lock.v2",
        problem_id=problem.problem_id,
        base_sha=problem.base_sha,
        mirror_profile=problem.tags[-2],
        mirror_tree_sha256=problem.tags[-1],
        spec_sha256=fp2_digest(problem),
    )
