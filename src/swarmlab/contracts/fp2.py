"""Shared FP2 Witness output contract for local and remote replay."""

import hashlib
import json
import math
from typing import cast

from .models import ProblemSpec


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


FP2_FAST = "fp2-proved-fast-cpu"
FP2_INDEX = "fp2-verifier-indexer-cpu"
FP2_CORE = "fp2-proved-core-verified"
FP2_PLAN = "fp2-planner-protocol-opt"
FP2_GPU = "fp2-gpu-prover-h100"
FP2_IDS = frozenset((FP2_FAST, FP2_INDEX, FP2_CORE, FP2_PLAN, FP2_GPU))

FP2_SCHEMA_VERSION = 1
FP2_COMMON_INT_KEYS: frozenset[str] = frozenset(
    (
        "fp2_schema",
        "bench_reps",
        "pinned",
        "j1_cpus",
        "j8_cpus",
        "alike_ok",
        "corpus_cases",
        "honest_verified",
        "differential_identical",
        "altered_rejected",
        "peak_rss_kib",
    )
)
FP2_COMMON_FLOAT_KEYS: frozenset[str] = frozenset(
    (
        "build_wall_s",
        "verify_wall_s",
        "verify_wall_min_s",
        "verify_wall_max_s",
    )
)
FP2_FAST_INT_KEYS: frozenset[str] = frozenset(("same_simd_ok",))
FP2_FAST_FLOAT_KEYS: frozenset[str] = frozenset(
    (
        "verify_j1_wall_s",
        "verify_j8_wall_s",
        "fv_verify_j1_wall_s",
        "fv_verify_j8_wall_s",
    )
)
FP2_INDEX_FLOAT_KEYS: frozenset[str] = frozenset(
    (
        "verifier_batch_wall_s",
        "compile_circuit_wall_s",
    )
)


BASE_SHA = "57fd869ca0baf25d27178803d92d42e98c15c803"
CPU = "fp2-cpu-mirror"
FORMAL = "fp2-formal-mirror"
TREES = {
    CPU: "e44762055b9c9700ff1968bc5c5fc475b80f8b02b4313b766ce69283a42601c2",
    FORMAL: "36f7e2f43a54308a3cd86ef9eeb022468ad5f86823798ac3b02584d526fafe8a",
}
SPEC_PINS: dict[str, str] = {
    "fp2-proved-fast-cpu": "ec4364c9d45db9b92f13d870e26636c2322799ef27b90036670a226d17c67d9b",
    "fp2-verifier-indexer-cpu": "bde96ebdca37c2ab52e04b7ea2be64b271be8043f0befe39e9fe73f9cec9e767",
    "fp2-proved-core-verified": "040af887fa61919c62b161d8d2f3fb2f1e00dd6ba00667f748438c72c2061908",
    "fp2-planner-protocol-opt": "cdbb4107e7506c92d3776c257b255d328090ff9ae38aa6291557a78642205597",
    "fp2-gpu-prover-h100": "fdfdfc3470cb738f51f956119efa9d3b3a69a0f86010d13a1a936ec4e501b615",
}


def fp2_digest(problem: ProblemSpec) -> str:
    data = dict(
        spec=problem.model_dump(mode="json"),
        mirror_profile=problem.tags[-2],
        mirror_tree_sha256=problem.tags[-1],
    )
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def fp2_bound(problem: ProblemSpec) -> bool:
    return problem.problem_id not in FP2_IDS or (
        problem.base_sha == BASE_SHA
        and len(problem.tags) >= 2
        and TREES.get(problem.tags[-2]) == problem.tags[-1]
        and SPEC_PINS.get(problem.problem_id) == fp2_digest(problem)
    )


def fp2_rejection_reason(problem: str) -> str:
    # Verdict is a frozen Layer-0 enum shared across RLVR/arena/dashboard metrics,
    # so harness-uncertified packs stay on Verdict.REJECTED_VACUOUS with this
    # dedicated rejection reason until a dedicated verdict is introduced.
    if problem in (FP2_CORE, FP2_PLAN, FP2_GPU):
        return "fp2_pack_harness_uncertified"
    return "invalid FP2 result or adversarial false accept"


def fp2_invalid_output(problem: str, stdout: str) -> bool:
    if problem not in (FP2_FAST, FP2_INDEX):
        return problem in FP2_IDS  # fp2_pack_harness_uncertified
    try:
        if len(stdout) > 4096 or len(stdout.splitlines()) != 1:
            return True
        raw: object = json.loads(stdout, object_pairs_hook=_unique_pairs)
        if not isinstance(raw, dict):
            return True
        obj = cast(dict[str, object], raw)
        empty_keys: frozenset[str] = frozenset()
        int_keys = FP2_COMMON_INT_KEYS | (FP2_FAST_INT_KEYS if problem == FP2_FAST else empty_keys)
        float_keys = FP2_COMMON_FLOAT_KEYS | (
            FP2_FAST_FLOAT_KEYS if problem == FP2_FAST else FP2_INDEX_FLOAT_KEYS
        )
        if obj.keys() != int_keys | float_keys:
            return True
        ints: dict[str, int] = {}
        for key in int_keys:
            val = obj[key]
            if type(val) is not int:
                return True
            ints[key] = val
        floats: dict[str, float] = {}
        for key in float_keys:
            fval = obj[key]
            if type(fval) is not float or not math.isfinite(fval) or fval <= 0.0:
                return True
            floats[key] = fval
        if (
            ints["fp2_schema"] != FP2_SCHEMA_VERSION
            or ints["pinned"] != 1
            or ints["j1_cpus"] != 1
            or ints["j8_cpus"] < 1
            or ints["alike_ok"] not in (0, 1)
            or ints["bench_reps"] < 1
            or ints["corpus_cases"] < 1
            or ints["honest_verified"] < 1
            or ints["differential_identical"] < 1
            or ints["altered_rejected"] < 9
            or ints["peak_rss_kib"] < 1
        ):
            return True
        if not (
            floats["verify_wall_min_s"] <= floats["verify_wall_s"] <= floats["verify_wall_max_s"]
        ):
            return True
        if problem == FP2_FAST:
            if (
                ints["same_simd_ok"] != 1
                or floats["verify_wall_s"] != floats["verify_j1_wall_s"]
                or floats["fv_verify_j1_wall_s"] != floats["verify_j1_wall_s"]
                or floats["fv_verify_j8_wall_s"] != floats["verify_j8_wall_s"]
            ):
                return True
        elif floats["verify_wall_s"] != floats["verifier_batch_wall_s"]:
            return True
    except (ValueError, RecursionError, OverflowError):
        return True
    return False
