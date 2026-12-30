"""Public FlashProve mirror API. Witness and adapters use the same raw Git exporter."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import cast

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

from ._flashprove_verifier import MAX_STDOUT, parse_verifier_stdout

ALLOWED_PROXY_COUNTERS: frozenset[str] = frozenset(("instructions", "ops"))
MAX_MIRROR_STDOUT_BYTES = MAX_STDOUT
MAX_MIRROR_JSON_DEPTH = 16
MAX_PROXY_COUNTERS = len(ALLOWED_PROXY_COUNTERS)
MAX_PROXY_COUNTER_VALUE = (1 << 63) - 1
MAX_VERIFY_WALL_SECONDS = 86_400.0

__all__ = [
    "ALLOWED_PROXY_COUNTERS",
    "CPU",
    "CPU_EXCLUDE",
    "CPU_FILES",
    "CPU_INCLUDE",
    "CPU_TREES",
    "EXCLUDE",
    "FIXTURES",
    "FORMAL",
    "INCLUDE",
    "MAX_MIRROR_JSON_DEPTH",
    "MAX_MIRROR_STDOUT_BYTES",
    "MAX_PROXY_COUNTERS",
    "MAX_PROXY_COUNTER_VALUE",
    "MAX_VERIFY_WALL_SECONDS",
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


def _check_json_depth(raw: bytes, max_depth: int) -> None:
    depth = 0
    quoted = False
    escape = False
    for byte in raw:
        if escape:
            escape = False
        elif quoted and byte == 0x5C:  # backslash
            escape = True
        elif byte == 0x22:  # double quote
            quoted = not quoted
        elif not quoted:
            if byte in (0x5B, 0x7B):  # [ or {
                depth += 1
                if depth > max_depth:
                    raise FlashProveMirrorError("verifier stdout JSON depth exceeded")
            elif byte in (0x5D, 0x7D):  # ] or }
                depth = max(0, depth - 1)


def normalize_metrics(stdout: bytes, counters: Mapping[str, int]) -> dict[str, int | float]:
    """Validate upstream stdout first. Sidecar counts are diagnostics, not evidence."""
    stdout_obj = cast(object, stdout)
    if type(stdout_obj) is not bytes or len(stdout_obj) > MAX_MIRROR_STDOUT_BYTES:
        raise FlashProveMirrorError("invalid or oversized verifier stdout")
    _check_json_depth(stdout_obj, MAX_MIRROR_JSON_DEPTH)
    counters_obj = cast(object, counters)
    if not isinstance(counters_obj, Mapping):
        raise FlashProveMirrorError("invalid proxy counters mapping")
    counters_map = cast(Mapping[object, object], counters_obj)
    if len(counters_map) > MAX_PROXY_COUNTERS:
        raise FlashProveMirrorError("invalid proxy counter")
    try:
        parsed = parse_verifier_stdout(stdout_obj)
    except (ValueError, OverflowError, RecursionError) as exc:
        raise FlashProveMirrorError(f"invalid verifier stdout: {exc}") from exc
    wall = parsed["verify_wall_s"]
    if (
        type(wall) not in (int, float)
        or not math.isfinite(wall)
        or not 0.0 < float(wall) <= MAX_VERIFY_WALL_SECONDS
    ):
        raise FlashProveMirrorError("invalid verify_wall_s metric")
    result: dict[str, int | float] = {"verify_wall_s": wall}
    validated_items: list[tuple[str, int]] = []
    for key, value in counters_map.items():
        if (
            type(key) is not str
            or key not in ALLOWED_PROXY_COUNTERS
            or type(value) is not int
            or not 0 <= value <= MAX_PROXY_COUNTER_VALUE
        ):
            raise FlashProveMirrorError("invalid proxy counter")
        validated_items.append((key, value))
    for key, value in sorted(validated_items):
        result["proxy_" + key] = value
    return result
