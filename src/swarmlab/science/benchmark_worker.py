"""Standalone stdlib benchmark worker and paired verifier.

This file imports nothing from swarmlab, so its source can be embedded in one argv:

- ``run CASE ARM SEED`` prints the canonical artifact of one arm.
- ``verify CLAIM_JSON`` runs both arms for every seed, checks equal results and the claimed
  saving, prints one JSON verdict, and exits 0 only when the verdict is ``VERIFIED``. A claim
  for the guest backend runs nothing and is ``INCONCLUSIVE``, because no VM is started here.

Costs count scalar products, peak table cells or character comparisons, never wall time.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Sequence
from hashlib import sha256
from random import Random
from typing import Any, Literal, cast

type Matrix = list[list[int]]
type Equal = Callable[[str, str], bool]
type Multiply = Callable[[int, int], int]
type Decision = Literal["VERIFIED", "CONTRADICTED", "INCONCLUSIVE"]

MATRIX_SIZES = (2, 4, 8)
MATRIX_PAIRS = 2
MIN_REPS = 2
MAX_REPS = 16
MIN_SEED = 0
MAX_SEED = MAX_REPS - 1
MAX_SAVING = 10**9
MAX_COST = 10**9
MAX_RESULT_LEN = 256
MAX_RESULT_ABS = 10**9
MAX_MATRIX_ORDER = 64
MAX_LCS_LEN = 256
MAX_METER_CELLS = (MAX_LCS_LEN + 1) ** 2
MAX_SEARCH_TEXT_LEN = 4096
MAX_SEARCH_PATTERN_LEN = 256
MAX_CLAIM_JSON_BYTES = 4096
MAX_OUTPUT_BYTES = 8192
MAX_METADATA_LEN = 256
INVARIANT_ERROR = "result invariant failed"
GUEST_ERROR = "guest not executed"
ARMS = {"reference": False, "optimized": True}
BACKENDS = frozenset({"local_isolated", "firecracker_spec"})
DIRECTIONS = {"lower": 1, "higher": -1}
REQUIRED_CLAIM_KEYS = frozenset(
    {
        "backend",
        "case",
        "baseline",
        "proposed",
        "reps",
        "minimum_saving",
        "tolerance",
        "direction",
        "invariant",
    }
)
OPTIONAL_CLAIM_KEYS = frozenset({"benchmark_id", "doi", "claim_id"})


def _check_int(value: object, name: str, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} out of bounds")
    return value


def _check_seed(seed: object) -> int:
    return _check_int(seed, "seed", MIN_SEED, MAX_SEED)


def _parse_seed_arg(raw: str) -> int:
    max_digits = len(str(MAX_SEED))
    if not raw or len(raw) > max_digits or not raw.isascii() or not raw.isdigit():
        raise ValueError("invalid seed")
    seed = int(raw)
    if str(seed) != raw:
        raise ValueError("non-canonical seed")
    return _check_seed(seed)


def _reject_float(token: str) -> object:
    raise ValueError(f"JSON floats are not allowed: {token}")


def _reject_constant(token: str) -> object:
    raise ValueError(f"non-finite JSON constant: {token}")


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key}")
        out[key] = value
    return out


def _loads_strict_json(raw: str) -> object:
    if type(raw) is not str:
        raise ValueError("JSON input must be a string")
    if len(raw) > MAX_CLAIM_JSON_BYTES:
        raise ValueError("claim JSON too large")
    if len(raw.encode("utf-8")) > MAX_CLAIM_JSON_BYTES:
        raise ValueError("claim JSON too large")
    try:
        payload: object = json.loads(
            raw,
            parse_float=_reject_float,
            parse_constant=_reject_constant,
            object_pairs_hook=_unique_pairs,
        )
        # Flat scalar fields only: one root plus at most twelve key/value pairs.
        if (
            isinstance(payload, dict)
            and len(cast(dict[str, object], payload)) <= 12
            and all(type(v) in (int, str) for v in cast(dict[str, object], payload).values())
        ):
            claim = cast(dict[str, object], payload)
            for key, value in claim.items():
                key.encode("utf-8")
                if isinstance(value, str):
                    value.encode("utf-8")
            return claim
        raise ValueError("expected flat claim")
    except RecursionError as exc:
        raise ValueError("JSON nesting depth exceeded") from exc


def _add(x: Matrix, y: Matrix, sign: int = 1) -> Matrix:
    if type(sign) is not int or sign not in (-1, 1):
        raise ValueError("sign must be -1 or 1")
    return [[a + sign * b for a, b in zip(p, q, strict=True)] for p, q in zip(x, y, strict=True)]


def _quarters(m: Matrix) -> tuple[Matrix, Matrix, Matrix, Matrix]:
    if len(m) < 2 or len(m) % 2:
        raise ValueError("matrix order must be even and >= 2")
    h = len(m) // 2
    top, low = m[:h], m[h:]
    return [r[:h] for r in top], [r[h:] for r in top], [r[:h] for r in low], [r[h:] for r in low]


def _check_matrix(m: Matrix, name: str) -> tuple[int, int]:
    rows = len(m)
    if not 1 <= rows <= MAX_MATRIX_ORDER:
        raise ValueError(f"{name} rows out of bounds")
    cols = len(m[0])
    if not 1 <= cols <= MAX_MATRIX_ORDER or any(len(row) != cols for row in m):
        raise ValueError(f"{name} columns out of bounds")
    if any(type(cell) is not int or cell.bit_length() > 64 for row in m for cell in row):
        raise ValueError(f"{name} entries must be integers with at most 64 magnitude bits")
    return rows, cols


def classical(x: Matrix, y: Matrix, mul: Multiply) -> Matrix:
    _, x_cols = _check_matrix(x, "x")
    y_rows, _ = _check_matrix(y, "y")
    if x_cols != y_rows:
        raise ValueError("incompatible matrix dimensions")
    columns = list(zip(*y, strict=True))
    return [[sum(mul(a, b) for a, b in zip(row, col, strict=True)) for col in columns] for row in x]


def _strassen(x: Matrix, y: Matrix, mul: Multiply) -> Matrix:
    if len(x) == 1:
        return [[mul(x[0][0], y[0][0])]]
    a, b, c, d = _quarters(x)
    e, f, g, h = _quarters(y)
    p = _strassen(_add(a, d), _add(e, h), mul)
    q = _strassen(_add(c, d), e, mul)
    r = _strassen(a, _add(f, h, -1), mul)
    s = _strassen(d, _add(g, e, -1), mul)
    t = _strassen(_add(a, b), h, mul)
    u = _strassen(_add(c, a, -1), _add(e, f), mul)
    v = _strassen(_add(b, d, -1), _add(g, h), mul)
    left = _add(_add(_add(p, s), t, -1), v) + _add(q, s)
    right = _add(r, t) + _add(_add(_add(p, q, -1), r), u)
    return [m + n for m, n in zip(left, right, strict=True)]


def strassen(x: Matrix, y: Matrix, mul: Multiply) -> Matrix:
    """Recurse to scalars: 7**k products for a square matrix of order 2**k."""
    x_rows, x_cols = _check_matrix(x, "x")
    y_rows, y_cols = _check_matrix(y, "y")
    if x_rows != x_cols or (x_rows, x_cols) != (y_rows, y_cols) or x_rows & (x_rows - 1):
        raise ValueError("strassen requires equal square power-of-two matrices")
    return _strassen(x, y, mul)


def _products(fast: bool, seed: int) -> tuple[int, list[int]]:
    if type(fast) is not bool:
        raise ValueError("fast flag must be bool")
    seed = _check_seed(seed)
    rng = Random(seed)
    products = 0
    result: list[int] = []

    def mul(x: int, y: int) -> int:
        nonlocal products
        products += 1
        return x * y

    for n in MATRIX_SIZES * MATRIX_PAIRS:
        x, y = ([[rng.randrange(-20, 21) for _ in range(n)] for _ in range(n)] for _ in range(2))
        for row in (strassen if fast else classical)(x, y, mul):
            result.extend(row)
    if products <= 0:
        raise ValueError("invalid product count")
    return products, result


class CellMeter:
    """Count live table cells, so the cost is peak table space and not total work."""

    def __init__(self) -> None:
        self.live = 0
        self.peak = 0

    def table(self, rows: int, columns: int) -> Matrix:
        rows = _check_int(rows, "rows", 1, MAX_LCS_LEN + 1)
        columns = _check_int(columns, "columns", 1, MAX_LCS_LEN + 1)
        cells = rows * columns
        if self.live + cells > MAX_METER_CELLS:
            raise ValueError("cell budget exceeded")
        self.live += cells
        self.peak = max(self.peak, self.live)
        return [[0] * columns for _ in range(rows)]

    def free(self, *rows: list[int]) -> None:
        freed = sum(len(row) for row in rows)
        if freed > self.live:
            raise ValueError("cell meter underflow")
        self.live -= freed


def _fill(prev: list[int], row: list[int], a: str, y: str) -> None:
    for j, b in enumerate(y, 1):
        row[j] = prev[j - 1] + 1 if a == b else max(prev[j], row[j - 1])


def _check_lcs_inputs(x: str, y: str) -> None:
    if type(x) is not str or type(y) is not str:
        raise ValueError("LCS inputs must be strings")
    if len(x) > MAX_LCS_LEN or len(y) > MAX_LCS_LEN:
        raise ValueError("LCS input length out of bounds")


def lcs_table(x: str, y: str, meter: CellMeter) -> str:
    """Quadratic-space baseline: keep the whole table and trace one subsequence back."""
    _check_lcs_inputs(x, y)
    table = meter.table(len(x) + 1, len(y) + 1)
    for i, a in enumerate(x, 1):
        _fill(table[i - 1], table[i], a, y)
    out: list[str] = []
    i, j = len(x), len(y)
    while i and j:
        if x[i - 1] == y[j - 1]:
            i, j = i - 1, j - 1
            out.append(x[i])
        elif table[i - 1][j] >= table[i][j - 1]:
            i -= 1
        else:
            j -= 1
    meter.free(*table)
    return "".join(reversed(out))


def lcs_row(x: str, y: str, meter: CellMeter) -> list[int]:
    """Hirschberg Algorithm B: the last table row from two rows. The caller frees the result."""
    _check_lcs_inputs(x, y)
    rows = meter.table(2, len(y) + 1)
    for i, a in enumerate(x, 1):
        _fill(rows[(i - 1) % 2], rows[i % 2], a, y)
    meter.free(rows[(len(x) + 1) % 2])
    return rows[len(x) % 2]


def hirschberg(x: str, y: str, meter: CellMeter) -> str:
    """Hirschberg Algorithm C: rebuild a longest common subsequence in linear table space."""
    _check_lcs_inputs(x, y)
    if len(x) <= 1:
        return x if x in y else ""
    half = len(x) // 2
    head = lcs_row(x[:half], y, meter)
    tail = lcs_row(x[half:][::-1], y[::-1], meter)
    # The first best split: the longest total, then the smallest index.
    pairs = enumerate(zip(head, reversed(tail), strict=True))
    split = -max((a + b, -k) for k, (a, b) in pairs)[1]
    meter.free(head, tail)
    # Drop the rows for real: this frame outlives both recursive calls.
    del head, tail, pairs
    return hirschberg(x[:half], y[:split], meter) + hirschberg(x[half:], y[split:], meter)


def is_subsequence(part: str, text: str) -> bool:
    if type(part) is not str or type(text) is not str:
        raise ValueError("subsequence inputs must be strings")
    if len(part) > MAX_LCS_LEN or len(text) > MAX_LCS_LEN:
        raise ValueError("subsequence input length out of bounds")
    rest = iter(text)
    return all(ch in rest for ch in part)


def _cells(linear: bool, seed: int) -> tuple[int, list[int]]:
    if type(linear) is not bool:
        raise ValueError("linear flag must be bool")
    seed = _check_seed(seed)
    rng = Random(seed)
    x, y = ("".join(rng.choices("ACGT", k=128)) for _ in range(2))
    meter = CellMeter()
    common = (hirschberg if linear else lcs_table)(x, y, meter)
    if meter.live != 0 or meter.peak <= 0:
        raise ValueError("cell meter accounting mismatch")
    # The arms may pick different subsequences of equal length, so compare length and validity.
    return meter.peak, [len(common), *(int(is_subsequence(common, text)) for text in (x, y))]


def _check_pattern(pattern: str) -> None:
    if type(pattern) is not str or not 1 <= len(pattern) <= MAX_SEARCH_PATTERN_LEN:
        raise ValueError("search pattern length out of bounds")


def _check_search_inputs(text: str, pattern: str) -> None:
    _check_pattern(pattern)
    if type(text) is not str or len(text) > MAX_SEARCH_TEXT_LEN:
        raise ValueError("search text length out of bounds")


def kmp_next(pattern: str, equal: Equal) -> list[int]:
    """Optimized KMP table, 0-based. The extra last entry is the border of the whole pattern."""
    _check_pattern(pattern)
    table = [-1] * (len(pattern) + 1)
    border = -1
    for j, ch in enumerate(pattern):
        while border >= 0 and not equal(ch, pattern[border]):
            border = table[border]
        border += 1
        # Falling back to an equal character would repeat the mismatch, so skip it.
        repeats = j + 1 < len(pattern) and equal(pattern[j + 1], pattern[border])
        table[j + 1] = table[border] if repeats else border
    return table


def kmp_search(text: str, pattern: str, equal: Equal) -> list[int]:
    _check_search_inputs(text, pattern)
    table = kmp_next(pattern, equal)
    hits: list[int] = []
    j = 0
    for i, ch in enumerate(text, 1):
        while j >= 0 and not equal(pattern[j], ch):
            j = table[j]
        j += 1
        if j == len(pattern):
            hits.append(i - j)
            j = table[j]
    return hits


def naive_search(text: str, pattern: str, equal: Equal) -> list[int]:
    _check_search_inputs(text, pattern)
    return [
        start
        for start in range(len(text) - len(pattern) + 1)
        if all(equal(text[start + j], ch) for j, ch in enumerate(pattern))
    ]


def search_fixtures(seed: int) -> tuple[tuple[str, str], ...]:
    """Unary, periodic, Fibonacci and random texts, including ones where KMP gains little."""
    seed = _check_seed(seed)
    rng = Random(seed)
    unit = "".join(rng.sample("abcd", k=3))
    runs = "".join(unit * rng.randrange(4, 12) + rng.choice("abcd") for _ in range(24))
    short, fib = "b", "a"
    while len(fib) < 600:
        short, fib = fib, fib + short
    needle = "".join(rng.choices("ACGT", k=12))
    noise = ["".join(rng.choices("ACGT", k=rng.randrange(80, 160))) for _ in range(4)]
    return (
        ("a" * (1024 + seed) + "b", "a" * 31 + "b"),
        (runs + unit * 6 + "e", unit * 6 + "e"),
        # Consecutive offsets, because random ones repeat between seeds.
        (fib[seed % 34 :], fib[:55]),
        (needle.join(noise), needle),
    )


def _comparisons(kmp: bool, seed: int) -> tuple[int, list[int]]:
    if type(kmp) is not bool:
        raise ValueError("kmp flag must be bool")
    seed = _check_seed(seed)
    comparisons = 0
    result: list[int] = []

    def equal(a: str, b: str) -> bool:
        nonlocal comparisons
        comparisons += 1
        return a == b

    for text, pattern in search_fixtures(seed):
        hits = (kmp_search if kmp else naive_search)(text, pattern, equal)
        if not hits:
            raise ValueError("fixture match missing")
        result.extend((len(hits), *hits))
    if comparisons <= 0:
        raise ValueError("invalid comparison count")
    return comparisons, result


CASES = {"products": _products, "cells": _cells, "comparisons": _comparisons}


def _check_result(result: Sequence[int]) -> None:
    if not 1 <= len(result) <= MAX_RESULT_LEN:
        raise ValueError("result length out of bounds")
    for item in result:
        _check_int(item, "result item", -MAX_RESULT_ABS, MAX_RESULT_ABS)


def measure(case: str, arm: str, seed: int) -> tuple[int, list[int]]:
    if type(case) is not str or case not in CASES or type(arm) is not str or arm not in ARMS:
        raise ValueError("unknown case or arm")
    seed = _check_seed(seed)
    cost, result = CASES[case](ARMS[arm], seed)
    _check_int(cost, "cost", 1, MAX_COST)
    _check_result(result)
    return cost, result


def artifact(case: str, arm: str, seed: int) -> bytes:
    cost, result = measure(case, arm, seed)
    return _line(dict(case=case, arm=arm, seed=seed, cost=cost, result=result))


def _line(payload: dict[str, Any]) -> bytes:
    raw = (json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
    if len(raw) > MAX_OUTPUT_BYTES:
        raise ValueError("output line too large")
    return raw


def judge(
    runs: Sequence[tuple[int, Sequence[int]]], direction: str, minimum_saving: int, tolerance: int
) -> tuple[list[int], Decision, str | None]:
    """Decide from (cost, result) runs ordered baseline, proposed for each seed."""
    if not 2 <= len(runs) <= 2 * MAX_REPS or len(runs) % 2:
        raise ValueError("incomplete or excessive pairs")
    if type(direction) is not str or direction not in DIRECTIONS:
        raise ValueError("unknown direction")
    minimum_saving = _check_int(minimum_saving, "minimum_saving", 1, MAX_SAVING)
    tolerance = _check_int(tolerance, "tolerance", 0, minimum_saving - 1)
    for cost, result in runs:
        _check_int(cost, "cost", 1, MAX_COST)
        _check_result(result)
    sign = DIRECTIONS[direction]
    savings: list[int] = []
    for (base_cost, base), (cost, result) in zip(runs[::2], runs[1::2], strict=True):
        if list(base) != list(result):
            return savings, "CONTRADICTED", INVARIANT_ERROR
        savings.append(sign * (base_cost - cost))
    threshold = minimum_saving - tolerance
    if min(savings) >= threshold:
        return savings, "VERIFIED", None
    return savings, "CONTRADICTED" if max(savings) < threshold else "INCONCLUSIVE", None


def _check_claim(claim: object) -> dict[str, Any]:
    """Repeat the claim model's rules, because this file also accepts hand-written JSON."""
    if not isinstance(claim, dict):
        raise ValueError("claim must be a JSON object")
    raw = cast("dict[object, object]", claim)
    if len(raw) > len(REQUIRED_CLAIM_KEYS) + len(OPTIONAL_CLAIM_KEYS):
        raise ValueError("unknown claim keys")
    if any(type(key) is not str or len(key) > MAX_METADATA_LEN for key in raw):
        raise ValueError("claim keys must be strings")
    checked = cast("dict[str, Any]", raw)
    keys = set(checked)
    if not keys >= REQUIRED_CLAIM_KEYS:
        raise ValueError("missing required claim keys")
    if not keys <= REQUIRED_CLAIM_KEYS | OPTIONAL_CLAIM_KEYS:
        raise ValueError("unknown claim keys")
    for key in OPTIONAL_CLAIM_KEYS & keys:
        val = checked[key]
        if (
            type(val) is not str
            or not 1 <= len(val) <= MAX_METADATA_LEN
            or any(ord(ch) < 32 or ord(ch) == 127 or 0xD800 <= ord(ch) <= 0xDFFF for ch in val)
        ):
            raise ValueError(f"invalid metadata field: {key}")
    if type(checked["invariant"]) is not str or checked["invariant"] != "equal_results":
        raise ValueError("unknown invariant")
    if type(checked["backend"]) is not str or checked["backend"] not in BACKENDS:
        raise ValueError("unknown backend")
    if type(checked["case"]) is not str or checked["case"] not in CASES:
        raise ValueError("unknown case")
    if type(checked["direction"]) is not str or checked["direction"] not in DIRECTIONS:
        raise ValueError("unknown direction")
    baseline, proposed = checked["baseline"], checked["proposed"]
    if type(baseline) is not str or baseline not in ARMS:
        raise ValueError("unknown baseline arm")
    if type(proposed) is not str or proposed not in ARMS:
        raise ValueError("unknown proposed arm")
    if baseline == proposed:
        raise ValueError("identical arms")
    reps, minimum_saving, tolerance = (checked[k] for k in ("reps", "minimum_saving", "tolerance"))
    if any(type(value) is not int for value in (reps, minimum_saving, tolerance)):
        raise ValueError("claim numbers must be integers")
    if not MIN_REPS <= reps <= MAX_REPS:
        raise ValueError("repetitions out of bounds")
    if not 0 < minimum_saving <= MAX_SAVING or not 0 <= tolerance < minimum_saving:
        raise ValueError("threshold out of bounds")
    return checked


def verify(claim: object) -> dict[str, Any]:
    """Run every pair of a claim in this process and return the full verdict payload."""
    checked = _check_claim(claim)
    runs: list[tuple[int, list[int]]] = []
    savings: list[int] = []
    verdict: Decision = "INCONCLUSIVE"
    error: str | None = GUEST_ERROR
    if checked["backend"] == "local_isolated":
        runs = [
            measure(checked["case"], arm, seed)
            for seed in range(checked["reps"])
            for arm in (checked["baseline"], checked["proposed"])
        ]
        if len(runs) != 2 * checked["reps"]:
            raise ValueError("incomplete measurement runs")
        savings, verdict, error = judge(
            runs, checked["direction"], checked["minimum_saving"], checked["tolerance"]
        )
        if error is None and len(savings) != checked["reps"]:
            raise ValueError("incomplete savings")
    return {
        **checked,
        "costs": [cost for cost, _ in runs],
        "result_sha256": [
            sha256(json.dumps(result, allow_nan=False).encode()).hexdigest() for _, result in runs
        ],
        "savings": savings,
        # Null after a broken invariant or an unexecuted guest, so no consumer reads a metric.
        "worst_saving": None if error else min(savings),
        "verdict": verdict,
        "error": error,
    }


def main(argv: Sequence[str]) -> int:
    match argv:
        case ["run", case, arm, seed]:
            sys.stdout.buffer.write(artifact(case, arm, _parse_seed_arg(seed)))
            return 0
        case ["verify", claim]:
            payload = verify(_loads_strict_json(claim))
            sys.stdout.buffer.write(_line(payload))
            return 0 if payload["verdict"] == "VERIFIED" else 1
        case _:
            raise SystemExit("usage: run CASE ARM SEED | verify CLAIM_JSON")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
