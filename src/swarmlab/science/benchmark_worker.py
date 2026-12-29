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
from typing import Any, Literal

type Matrix = list[list[int]]
type Equal = Callable[[str, str], bool]
type Multiply = Callable[[int, int], int]
type Decision = Literal["VERIFIED", "CONTRADICTED", "INCONCLUSIVE"]

MATRIX_SIZES = (2, 4, 8)
MATRIX_PAIRS = 2
INVARIANT_ERROR = "result invariant failed"
GUEST_ERROR = "guest not executed"
ARMS = {"reference": False, "optimized": True}


def _add(x: Matrix, y: Matrix, sign: int = 1) -> Matrix:
    return [[a + sign * b for a, b in zip(p, q, strict=True)] for p, q in zip(x, y, strict=True)]


def _quarters(m: Matrix) -> tuple[Matrix, Matrix, Matrix, Matrix]:
    h = len(m) // 2
    top, low = m[:h], m[h:]
    return [r[:h] for r in top], [r[h:] for r in top], [r[:h] for r in low], [r[h:] for r in low]


def classical(x: Matrix, y: Matrix, mul: Multiply) -> Matrix:
    columns = list(zip(*y, strict=True))
    return [[sum(mul(a, b) for a, b in zip(row, col, strict=True)) for col in columns] for row in x]


def strassen(x: Matrix, y: Matrix, mul: Multiply) -> Matrix:
    """Recurse to scalars: 7**k products for a square matrix of order 2**k."""
    if len(x) == 1:
        return [[mul(x[0][0], y[0][0])]]
    a, b, c, d = _quarters(x)
    e, f, g, h = _quarters(y)
    p = strassen(_add(a, d), _add(e, h), mul)
    q = strassen(_add(c, d), e, mul)
    r = strassen(a, _add(f, h, -1), mul)
    s = strassen(d, _add(g, e, -1), mul)
    t = strassen(_add(a, b), h, mul)
    u = strassen(_add(c, a, -1), _add(e, f), mul)
    v = strassen(_add(b, d, -1), _add(g, h), mul)
    left = _add(_add(_add(p, s), t, -1), v) + _add(q, s)
    right = _add(r, t) + _add(_add(_add(p, q, -1), r), u)
    return [m + n for m, n in zip(left, right, strict=True)]


def _products(fast: bool, seed: int) -> tuple[int, list[int]]:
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
    return products, result


class CellMeter:
    """Count live table cells, so the cost is peak table space and not total work."""

    def __init__(self) -> None:
        self.live = 0
        self.peak = 0

    def table(self, rows: int, columns: int) -> Matrix:
        self.live += rows * columns
        self.peak = max(self.peak, self.live)
        return [[0] * columns for _ in range(rows)]

    def free(self, *rows: list[int]) -> None:
        self.live -= sum(map(len, rows))


def _fill(prev: list[int], row: list[int], a: str, y: str) -> None:
    for j, b in enumerate(y, 1):
        row[j] = prev[j - 1] + 1 if a == b else max(prev[j], row[j - 1])


def lcs_table(x: str, y: str, meter: CellMeter) -> str:
    """Quadratic-space baseline: keep the whole table and trace one subsequence back."""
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
    rows = meter.table(2, len(y) + 1)
    for i, a in enumerate(x, 1):
        _fill(rows[(i - 1) % 2], rows[i % 2], a, y)
    meter.free(rows[(len(x) + 1) % 2])
    return rows[len(x) % 2]


def hirschberg(x: str, y: str, meter: CellMeter) -> str:
    """Hirschberg Algorithm C: rebuild a longest common subsequence in linear table space."""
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
    rest = iter(text)
    return all(ch in rest for ch in part)


def _cells(linear: bool, seed: int) -> tuple[int, list[int]]:
    rng = Random(seed)
    x, y = ("".join(rng.choices("ACGT", k=128)) for _ in range(2))
    meter = CellMeter()
    common = (hirschberg if linear else lcs_table)(x, y, meter)
    # The arms may pick different subsequences of equal length, so compare length and validity.
    return meter.peak, [len(common), *(int(is_subsequence(common, text)) for text in (x, y))]


def kmp_next(pattern: str, equal: Equal) -> list[int]:
    """Optimized KMP table, 0-based. The extra last entry is the border of the whole pattern."""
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
    return [
        start
        for start in range(len(text) - len(pattern) + 1)
        if all(equal(text[start + j], ch) for j, ch in enumerate(pattern))
    ]


def search_fixtures(seed: int) -> tuple[tuple[str, str], ...]:
    """Unary, periodic, Fibonacci and random texts, including ones where KMP gains little."""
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
    return comparisons, result


CASES = {"products": _products, "cells": _cells, "comparisons": _comparisons}


def measure(case: str, arm: str, seed: int) -> tuple[int, list[int]]:
    if case not in CASES or arm not in ARMS:
        raise ValueError("unknown case or arm")
    return CASES[case](ARMS[arm], seed)


def artifact(case: str, arm: str, seed: int) -> bytes:
    cost, result = measure(case, arm, seed)
    return _line(dict(case=case, arm=arm, seed=seed, cost=cost, result=result))


def _line(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, separators=(",", ":")) + "\n").encode()


def judge(
    runs: Sequence[tuple[int, Sequence[int]]], direction: str, minimum_saving: int, tolerance: int
) -> tuple[list[int], Decision, str | None]:
    """Decide from (cost, result) runs ordered baseline, proposed for each seed."""
    if not runs or len(runs) % 2:
        raise ValueError("incomplete pairs")
    sign = {"lower": 1, "higher": -1}[direction]
    savings: list[int] = []
    for (base_cost, base), (cost, result) in zip(runs[::2], runs[1::2], strict=True):
        if list(base) != list(result):
            return savings, "CONTRADICTED", INVARIANT_ERROR
        savings.append(sign * (base_cost - cost))
    threshold = minimum_saving - tolerance
    if min(savings) >= threshold:
        return savings, "VERIFIED", None
    return savings, "CONTRADICTED" if max(savings) < threshold else "INCONCLUSIVE", None


def _check_claim(claim: dict[str, Any]) -> None:
    """Repeat the claim model's rules, because this file also accepts hand-written JSON."""
    if claim["invariant"] != "equal_results":
        raise ValueError("unknown invariant")
    if claim["backend"] not in ("local_isolated", "firecracker_spec"):
        raise ValueError("unknown backend")
    reps, minimum_saving, tolerance = (claim[k] for k in ("reps", "minimum_saving", "tolerance"))
    if any(type(value) is not int for value in (reps, minimum_saving, tolerance)):
        raise ValueError("claim numbers must be integers")
    if reps < 2:
        raise ValueError("too few repetitions")
    if claim["baseline"] == claim["proposed"]:
        raise ValueError("identical arms")
    if minimum_saving <= 0 or not 0 <= tolerance < minimum_saving:
        raise ValueError("trivial threshold")


def verify(claim: dict[str, Any]) -> dict[str, Any]:
    """Run every pair of a claim in this process and return the full verdict payload."""
    _check_claim(claim)
    runs: list[tuple[int, list[int]]] = []
    savings: list[int] = []
    verdict: Decision = "INCONCLUSIVE"
    error: str | None = GUEST_ERROR
    if claim["backend"] == "local_isolated":
        runs = [
            measure(claim["case"], arm, seed)
            for seed in range(claim["reps"])
            for arm in (claim["baseline"], claim["proposed"])
        ]
        savings, verdict, error = judge(
            runs, claim["direction"], claim["minimum_saving"], claim["tolerance"]
        )
    return {
        **claim,
        "costs": [cost for cost, _ in runs],
        "result_sha256": [sha256(json.dumps(result).encode()).hexdigest() for _, result in runs],
        "savings": savings,
        # Null after a broken invariant or an unexecuted guest, so no consumer reads a metric.
        "worst_saving": None if error else min(savings),
        "verdict": verdict,
        "error": error,
    }


def main(argv: Sequence[str]) -> int:
    match argv:
        case ["run", case, arm, seed]:
            sys.stdout.buffer.write(artifact(case, arm, int(seed)))
            return 0
        case ["verify", claim]:
            payload = verify(json.loads(claim))
            sys.stdout.buffer.write(_line(payload))
            return 0 if payload["verdict"] == "VERIFIED" else 1
        case _:
            raise SystemExit("usage: run CASE ARM SEED | verify CLAIM_JSON")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
