"""Public FlashProve mirror API. Witness and adapters use the same raw Git exporter."""

from collections.abc import Mapping

from swarmlab.sandbox.flashprove_mirror import (
    CPU,
    CPU_EXCLUDE,
    CPU_FILES,
    CPU_INCLUDE,
    CPU_TREES,
    EXCLUDE,
    FIXTURES,
    FORMAL,
    INCLUDE,
    REF,
    REQUIRED,
    SCRIPT,
    TREES,
    FlashProveMirrorError,
    MirrorBudget,
    MirrorManifest,
    build_narrow_mirror,
    fp2_budget,
    verify_narrow_mirror,
)

from ._flashprove_verifier import parse_verifier_stdout

__all__ = [
    "CPU",
    "CPU_EXCLUDE",
    "CPU_FILES",
    "CPU_INCLUDE",
    "CPU_TREES",
    "EXCLUDE",
    "FIXTURES",
    "FORMAL",
    "INCLUDE",
    "REF",
    "REQUIRED",
    "SCRIPT",
    "TREES",
    "FlashProveMirrorError",
    "MirrorBudget",
    "MirrorManifest",
    "build_narrow_mirror",
    "fp2_budget",
    "normalize_metrics",
    "verify_narrow_mirror",
]


def normalize_metrics(stdout: bytes, counters: Mapping[str, int]) -> dict[str, int | float]:
    """Validate upstream stdout first. Sidecar counts are diagnostics, not evidence."""
    result = {"verify_wall_s": parse_verifier_stdout(stdout)["verify_wall_s"]}
    for key, value in sorted(counters.items()):
        if key not in ("instructions", "ops") or type(value) is not int or value < 0:
            raise FlashProveMirrorError("invalid proxy counter")
        result["proxy_" + key] = value
    return result
