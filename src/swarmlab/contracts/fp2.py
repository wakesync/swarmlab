"""Shared FP2 Witness output contract for local and remote replay."""

import hashlib
import json
import math
import shlex
from collections.abc import Sequence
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
# Problems whose Rust sources carry protected inline tests.
FP2_INLINE_TEST_IDS = frozenset((FP2_INDEX, FP2_CORE))
_FP2_INLINE_TEST_RULES = """\
Rust source rules (checked on your diff before any benchmark runs; a violation rejects the attempt):
- Inline tests are protected. Never edit, move, wrap, remove or disable a #[test] item, a #[cfg(test)] item or an existing `mod name;` declaration, and do not add tests.
- Macros are protected too. Never edit, gate, move or wrap a macro definition, `#[macro_use]` item or macro import, and never add one. Do not change the header (signature, attributes, loop or block opener) of anything that encloses a test, a macro definition, a macro import or a `mod name;` declaration.
- Do not add #[ignore], #[should_panic], #[cfg_attr(...)] or #[cfg(...)] attributes. The only exception is a plain platform gate, #[cfg(target_os = "...")], #[cfg(target_arch = "...")], or either one inside a single not(...), on code that neither contains nor supplies anything protected above.
- No added line may contain `unsafe`, the process, fs or net modules of std or core, exit(0), a macro definition, include!/include_str!/include_bytes!, a path attribute, or a cfg test condition. A line you move, re-indent or rewrite counts as added, even if the base already had it."""


def fp2_inline_test_rules(problem_id: str) -> str | None:
    """Agent-facing source rules for packs with protected inline tests, else ``None``."""
    return _FP2_INLINE_TEST_RULES if problem_id in FP2_INLINE_TEST_IDS else None


FP2_SCREEN_PROFILES: dict[str, str] = {
    FP2_FAST: "proved-fast",
    FP2_INDEX: "verifier-indexer",
}


def fp2_screen_command_allowed(problem_id: str, command: Sequence[str] | str) -> bool:
    """Return True iff *command* is an allowlisted FP2 Tier 1 Witness screen command.

    Only certified CPU packs (`fp2-proved-fast-cpu`, `fp2-verifier-indexer-cpu`)
    support Tier 1 screening, and only via the frozen `scripts/bench_fp2_verifier.py`
    entry point with `--reps` in 1..5 and `--warmup` in 0..1 so the worker stages
    the identical narrow FP2 mirror and emits the identical `fp2_schema=1` scale.
    """
    profile = FP2_SCREEN_PROFILES.get(problem_id)
    if profile is None:
        return False
    if isinstance(command, str):
        try:
            argv = tuple(shlex.split(command))
        except ValueError:
            return False
        if shlex.join(argv) != command:
            return False
    else:
        argv = tuple(command)
    if len(argv) != 10:
        return False
    return (
        argv[:5] == ("python3", "-B", "scripts/bench_fp2_verifier.py", "--profile", profile)
        and argv[5] == "--reps"
        and argv[6] in ("1", "2", "3", "4", "5")
        and argv[7] == "--warmup"
        and argv[8] in ("0", "1")
        and argv[9] == "--json"
    )


# Named Surface C negative controls per certified pack (first entry is the default).
FP2_HOSTILE_MUTANTS: dict[str, tuple[str, ...]] = {
    FP2_FAST: ("panic-rc4", "panic-rc5"),
    FP2_INDEX: ("merkle", "pow"),
}

# Digests of the reviewed Surface C commands per certified pack, as printed by
# scripts/make_fp2_hostile_command.py. Each command carries the checker source, so a
# change to the checker, its interpreter flags, profile or mutant changes the digest.
FP2_HOSTILE_COMMAND_SHA256: dict[str, frozenset[str]] = {
    FP2_FAST: frozenset(
        (
            "97279adbe7fe7186a7c279617985fa1587a30de6e0ceb09ba34ba91acd97a30a",
            "51d8f470f2648af06b3bbd614e84b3186258484a689936c760fed7deb8bb0075",
        )
    ),
    FP2_INDEX: frozenset(
        (
            "111ad8095a698d5f53b25ccfd8fa48801284181cdf62382b95b2a7eb373ced5c",
            "9ab0eb35771ab3c680753aa9fe5b2807528e7e1f0523deb963103a317b048d00",
        )
    ),
}


def fp2_hostile_command_allowed(problem_id: str | None, command: Sequence[str] | str) -> bool:
    """Return True iff *command* is a reviewed Surface C command of *problem_id*.

    Accepts the exact canonical command text, a direct argv sequence for it, or that
    text wrapped in the one canonical ``bash -c`` that the fleet adds. The protocol
    flag alone never qualifies a command.
    """
    expected = FP2_HOSTILE_COMMAND_SHA256.get(problem_id) if problem_id is not None else None
    if expected is None:
        return False
    try:
        text = command if isinstance(command, str) else shlex.join(command)
        argv = shlex.split(text)
        if len(argv) == 3 and argv[:2] == ["bash", "-c"] and shlex.join(argv) == text:
            text = argv[2]
        return hashlib.sha256(text.encode("utf-8")).hexdigest() in expected
    except (TypeError, ValueError):
        return False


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
FP2_OPTIONAL_SAMPLE_KEYS: frozenset[str] = frozenset(
    (
        "verify_wall_samples_s",
        "verify_warmup_samples_s",
    )
)
_FP2_MAX_STDOUT_BYTES = 16384
_FP2_MAX_WARMUP_SAMPLES = 64


def _extract_cli_nonneg_int_flag(
    command: Sequence[str] | str,
    flag: str,
    *,
    min_value: int,
) -> tuple[bool, int | None]:
    """Parse ``flag`` (``--reps N`` / ``--reps=N``) from ``command``.

    Returns ``(ok, value)`` where ``ok=False`` indicates malformed syntax,
    a missing/non-integer value, out-of-range value, or duplicate flag.
    """
    if isinstance(command, str):
        try:
            argv = tuple(shlex.split(command))
        except ValueError:
            return False, None
    else:
        argv = tuple(command)
    found: int | None = None
    idx = 0
    prefix = flag + "="
    while idx < len(argv):
        token = argv[idx]
        raw_val: str | None = None
        if token == flag:
            if idx + 1 >= len(argv):
                return False, None
            raw_val = argv[idx + 1]
            idx += 2
        elif token.startswith(prefix):
            raw_val = token[len(prefix) :]
            idx += 1
        else:
            idx += 1
            continue
        if not (raw_val.isascii() and raw_val.isdigit()):
            return False, None
        parsed = int(raw_val)
        if parsed < min_value:
            return False, None
        if found is not None:
            return False, None
        found = parsed
    return True, found


def fp2_expected_reps(command: Sequence[str] | str) -> int | None:
    """Return the requested ``--reps`` integer from *command*, or ``None`` if absent.

    Raises ``ValueError`` if ``--reps`` is malformed, non-positive, or duplicated.
    """
    ok, value = _extract_cli_nonneg_int_flag(command, "--reps", min_value=1)
    if not ok:
        raise ValueError("malformed or duplicate --reps argument in FP2 command")
    return value


def fp2_expected_warmup(command: Sequence[str] | str) -> int | None:
    """Return the requested ``--warmup`` integer from *command*, or ``None`` if absent.

    Raises ``ValueError`` if ``--warmup`` is malformed, negative, or duplicated.
    """
    ok, value = _extract_cli_nonneg_int_flag(command, "--warmup", min_value=0)
    if not ok:
        raise ValueError("malformed or duplicate --warmup argument in FP2 command")
    return value


def _parse_positive_float_list(raw: object) -> tuple[float, ...] | None:
    if not isinstance(raw, list):
        return None
    items = cast(list[object], raw)
    out: list[float] = []
    for item in items:
        if type(item) is not float or not math.isfinite(item) or item <= 0.0:
            return None
        out.append(item)
    return tuple(out)


def _samples_median(samples: tuple[float, ...]) -> float:
    ordered = sorted(samples)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def fp2_extract_timing_samples(
    stdout: str,
) -> tuple[tuple[float, ...] | None, tuple[float, ...] | None]:
    """Extract ordered ``(verify_wall_samples_s, verify_warmup_samples_s)`` from JSON stdout.

    Preserves execution order (unsorted). Returns ``(None, None)`` if absent or invalid.
    """
    try:
        if len(stdout) > _FP2_MAX_STDOUT_BYTES:
            return None, None
        raw: object = json.loads(stdout, object_pairs_hook=_unique_pairs)
        if not isinstance(raw, dict):
            return None, None
        obj = cast(dict[str, object], raw)
    except (ValueError, RecursionError, OverflowError):
        return None, None
    timing = (
        _parse_positive_float_list(obj["verify_wall_samples_s"])
        if "verify_wall_samples_s" in obj
        else None
    )
    warmup = (
        _parse_positive_float_list(obj["verify_warmup_samples_s"])
        if "verify_warmup_samples_s" in obj
        else None
    )
    if timing is not None and len(timing) < 1:
        timing = None
    return timing, warmup


BASE_SHA = "12e02cc2c09834385fe202cb0fd27a4ec8ac4adf"
CPU = "fp2-cpu-mirror"
FORMAL = "fp2-formal-mirror"
TREES = {
    CPU: "5d716d7a59e76651cfa4c9307e8718ecfee34b7706e7948c3ffa89cdb8d274a4",
    FORMAL: "19d8735e36e0f310b42d3ed2206b4745a5c00ea8fc8e62e2d81016f6d5b8f961",
}
SPEC_PINS: dict[str, str] = {
    "fp2-proved-fast-cpu": "ba41caeceb2a6ebf32197dbb0820df2155215a168ad9c4e6278555667b8bd5ad",
    "fp2-verifier-indexer-cpu": "6e6eefd4fd9c21b3b6afac5a3d1fe95d3864a5f97229ad7204a8dce992947bdb",
    "fp2-proved-core-verified": "78de235b7bf1aa126d9071225860f0883a24560922e1f75ab988e9c7fed7e5d5",
    "fp2-planner-protocol-opt": "a5129893d09505722d62e9932a29c64207c55fd6757b46f3ab1679bbcda258cc",
    "fp2-gpu-prover-h100": "10ab76b8f3ef5360ebeae55bbec6ae429ebc7c72a7c47fd67ba348c0787c53b6",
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


def fp2_invalid_output(
    problem: str,
    stdout: str,
    *,
    command: Sequence[str] | str | None = None,
    expected_reps: int | None = None,
    expected_warmup: int | None = None,
) -> bool:
    if problem not in (FP2_FAST, FP2_INDEX):
        return problem in FP2_IDS  # fp2_pack_harness_uncertified
    try:
        if len(stdout) > _FP2_MAX_STDOUT_BYTES or len(stdout.splitlines()) != 1:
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
        required_keys = int_keys | float_keys
        if not (required_keys <= obj.keys() <= required_keys | FP2_OPTIONAL_SAMPLE_KEYS):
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
        # P2-7: verify bench_reps matches requested --reps from the command.
        cmd_reps: int | None = None
        cmd_warmup: int | None = None
        if command is not None:
            cmd_reps = fp2_expected_reps(command)
            cmd_warmup = fp2_expected_warmup(command)
        if expected_reps is not None:
            if type(expected_reps) is not int or expected_reps < 1:
                return True
            if cmd_reps is not None and cmd_reps != expected_reps:
                return True
            req_reps: int | None = expected_reps
        else:
            req_reps = cmd_reps
        if req_reps is not None and ints["bench_reps"] != req_reps:
            return True
        if expected_warmup is not None:
            if type(expected_warmup) is not int or expected_warmup < 0:
                return True
            if cmd_warmup is not None and cmd_warmup != expected_warmup:
                return True
            req_warmup: int | None = expected_warmup
        else:
            req_warmup = cmd_warmup
        if not (
            floats["verify_wall_min_s"] <= floats["verify_wall_s"] <= floats["verify_wall_max_s"]
        ):
            return True
        # P2-8: validate optional ordered raw timing and warmup samples when present.
        if "verify_wall_samples_s" in obj:
            samples = _parse_positive_float_list(obj["verify_wall_samples_s"])
            if samples is None or len(samples) != ints["bench_reps"]:
                return True
            if not (
                math.isclose(floats["verify_wall_min_s"], min(samples), rel_tol=1e-9, abs_tol=1e-12)
                and math.isclose(
                    floats["verify_wall_max_s"], max(samples), rel_tol=1e-9, abs_tol=1e-12
                )
                and math.isclose(
                    floats["verify_wall_s"],
                    _samples_median(samples),
                    rel_tol=1e-9,
                    abs_tol=1e-12,
                )
            ):
                return True
        if "verify_warmup_samples_s" in obj:
            warmups = _parse_positive_float_list(obj["verify_warmup_samples_s"])
            if warmups is None or len(warmups) > _FP2_MAX_WARMUP_SAMPLES:
                return True
            if req_warmup is not None and len(warmups) != req_warmup:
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
