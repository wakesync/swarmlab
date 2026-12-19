"""FlashProve v0.20.0 contracts from docs/FP2_PACKS.json. No imported frontier."""

from dataclasses import dataclass

from swarmlab.contracts.fp2 import BASE_SHA as BASE_SHA
from swarmlab.contracts.fp2 import TREES, fp2_bound, fp2_digest
from swarmlab.contracts.models import MetricDirection, ProblemSpec, VerifierSpec

from .flashprove import DEFAULT_REPO_URL, ImportedEvidence


@dataclass(frozen=True)
class Pack:
    mirror_profile: str
    hardware: str
    allowed: tuple[str, ...]
    frozen: tuple[str, ...]
    verifier: VerifierSpec
    reference: str
    evidence: ImportedEvidence = ImportedEvidence.CLAIMED_ONLY


FP2_PACKS = {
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
        reference="upstream v0.20.0: Measure deterministic baseline on robot-swarm Firecracker hardware once scripts/bench_fp2_verifier.py lands.",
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


def build_fp2_problem(problem_id: str, *, base_sha: str = BASE_SHA) -> ProblemSpec:
    pack = FP2_PACKS[problem_id]
    return ProblemSpec(
        problem_id=problem_id,
        title=f"FlashProve 2: {problem_id}",
        description=f"{pack.verifier.direction.value} {pack.verifier.metric_key} without weakening verification.",
        repo_url=DEFAULT_REPO_URL,
        base_sha=base_sha,
        allowed_paths=pack.allowed,
        frozen_paths=pack.frozen,
        verifier=pack.verifier,
        tags=("flashprove2", pack.hardware, pack.mirror_profile, TREES[pack.mirror_profile]),
    )


def fp2_lock(problem: ProblemSpec) -> dict[str, str]:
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
