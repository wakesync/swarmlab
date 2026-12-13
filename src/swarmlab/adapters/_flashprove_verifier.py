"""Locked, stdlib-only stdout gate run inside the FlashProve checkout via python -c."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from typing import cast

MAX_STDOUT = 4096
_COUNTS = {
    "altered_rejected": 10,
    "differential_identical": 9,
    "stored_proofs_verified": 4,
    "pinned": 1,
}
_TIMES = {"verify_wall_s", "verify_wall_min_s", "verify_wall_max_s", "verify_cpu_s", "build_wall_s"}
_INTEGERS = {*_COUNTS, "bench_reps", "heldout_used", "heldout_pool_size"}


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def parse_verifier_stdout(raw: bytes) -> dict[str, int | float]:
    """Accept exactly the flat numeric success record from FlashProve 55c9c0dd."""
    if len(raw) > MAX_STDOUT or len(raw.splitlines()) != 1:
        raise ValueError("expected one bounded line")
    data: object = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    if not isinstance(data, dict) or data.keys() != _TIMES | _INTEGERS:
        raise ValueError("unexpected verifier fields")
    metrics: dict[str, int | float] = {}
    for key, value in cast(dict[str, object], data).items():
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError("expected numeric fields")
        if key in _INTEGERS and not isinstance(value, int):
            raise ValueError("expected integer counts")
        if not math.isfinite(value) or value < 0:
            raise ValueError("invalid numeric field")
        metrics[key] = value
    if any(metrics[key] != expected for key, expected in _COUNTS.items()):
        raise ValueError("incorrect proof counts or unpinned run")
    wall = metrics["verify_wall_s"]
    if wall <= 0 or not metrics["verify_wall_min_s"] <= wall <= metrics["verify_wall_max_s"]:
        raise ValueError("invalid median wall time")
    if not 1 <= metrics["bench_reps"] <= 100:
        raise ValueError("invalid repetition count")
    if metrics["heldout_used"] != int(metrics["heldout_pool_size"] > 0):
        raise ValueError("inconsistent held-out metadata")
    return metrics


def main() -> int:
    # The Witness owns the whole-command deadline. Never forward partial stdout,
    # even if the child emits valid metrics before exiting unsuccessfully.
    with subprocess.Popen(sys.argv[1:], stdout=subprocess.PIPE) as child:
        assert child.stdout is not None
        raw = child.stdout.read(MAX_STDOUT + 1)
        if len(raw) > MAX_STDOUT:
            child.kill()
            return 1
        if child.wait() != 0:
            return 1
    try:
        metrics = parse_verifier_stdout(raw)
    except (ValueError, OverflowError, RecursionError):
        sys.stderr.write("invalid FlashProve verifier output\n")
        return 1
    sys.stdout.write(json.dumps(metrics, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
