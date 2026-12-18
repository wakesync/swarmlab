"""Shared FP2 Witness output contract for local and remote replay."""

import json
import math
from typing import cast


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


def fp2_invalid_output(problem: str, stdout: str) -> bool:
    if problem not in (FP2_FAST, FP2_INDEX):
        return False
    try:
        raw: object = json.loads(stdout, object_pairs_hook=_unique_pairs)
        if not isinstance(raw, dict):
            return True
        obj = cast(dict[str, object], raw)
        fast = problem == FP2_FAST
        if obj.get("profile") != ("proved-fast" if fast else "verifier-indexer"):
            return True
        checks = (
            ("same_simd_ok", "diff_ok", "flags_digest_ok")
            if fast
            else ("diff_fv_ok", "suite_tests_ok")
        )
        if any(obj.get(k) is not True for k in ("ok", "adversarial_refusal_ok", *checks)):
            return True
        if fast and (
            "alike_ok" not in obj or (obj["alike_ok"] is not None and obj["alike_ok"] is not True)
        ):
            return True
        timings = (
            ("verify_j1_wall_s", "verify_j8_wall_s", "verify_wall_min_s", "verify_wall_max_s")
            if fast
            else ("verifier_batch_wall_s", "compile_circuit_wall_s")
        )
        for key in (*timings, "build_wall_s"):
            value = obj.get(key)
            if not isinstance(value, float) or not math.isfinite(value) or value <= 0:
                return True
    except (ValueError, RecursionError, OverflowError):
        return True
    return False
