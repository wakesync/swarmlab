"""Standalone stdlib worker. Thresholds are fixture hypotheses, not paper quotes."""

from __future__ import annotations

import json
import sys
from random import Random
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from swarmlab.science.paper_claim_verifier import PaperSpec


def _matrix(fast: bool, seed: int) -> tuple[int, list[int]]:
    rng = Random(seed)
    products = 0
    result: list[int] = []

    def mul(x: int, y: int) -> int:
        nonlocal products
        products += 1
        return x * y

    for _ in range(64):
        a, b, c, d, e, f, g, h = (rng.randrange(-20, 21) for _ in range(8))
        if fast:
            p, q, r, s = mul(a + d, e + h), mul(c + d, e), mul(a, f - h), mul(d, g - e)
            t, u, v = mul(a + b, h), mul(c - a, e + f), mul(b - d, g + h)
            result.extend((p + s - t + v, r + t, q + s, p - q + r + u))
        else:
            result.extend(
                (
                    mul(a, e) + mul(b, g),
                    mul(a, f) + mul(b, h),
                    mul(c, e) + mul(d, g),
                    mul(c, f) + mul(d, h),
                )
            )
    return products, result


def _lcs(rolling: bool, seed: int) -> tuple[int, list[int]]:
    # Hirschberg Algorithm B: last row only, not sequence reconstruction.
    rng = Random(seed)
    x, y = (rng.choices("ACGT", k=128) for _ in range(2))
    rows = [[0] * (len(y) + 1) for _ in range(2 if rolling else len(x) + 1)]
    for i, a in enumerate(x, 1):
        prev, row = rows[(i - 1) % len(rows)], rows[i % len(rows)]
        for j, b in enumerate(y, 1):
            row[j] = prev[j - 1] + 1 if a == b else max(prev[j], row[j - 1])
    return sum(map(len, rows)), rows[len(x) % len(rows)]


def _search(kmp: bool, seed: int) -> tuple[int, list[int]]:
    text = "a" * (1024 + seed) + "b"
    pattern = "a" * 31 + "b"
    comparisons = 0

    def equal(a: str, b: str) -> bool:
        nonlocal comparisons
        comparisons += 1
        return a == b

    if not kmp:
        for start in range(len(text) - len(pattern) + 1):
            if all(equal(text[start + j], b) for j, b in enumerate(pattern)):
                return comparisons, [start]
    else:
        border = [0] * len(pattern)

        def advance(j: int, ch: str) -> int:
            while not equal(pattern[j], ch):
                if not j:
                    return 0
                j = border[j - 1]
            return j + 1

        for i in range(1, len(pattern)):
            border[i] = advance(border[i - 1], pattern[i])
        j = 0
        for i, ch in enumerate(text, 1):
            j = advance(j, ch)
            if j == len(pattern):
                return comparisons, [i - j]
    raise ValueError("fixture match missing")


def artifact(case: str, arm: str, seed: int) -> bytes:
    cost, result = {"products": _matrix, "cells": _lcs, "comparisons": _search}[case](
        arm == "optimized", seed
    )
    return (
        json.dumps(
            dict(case=case, arm=arm, seed=seed, cost=cost, result=result), separators=(",", ":")
        )
        + "\n"
    ).encode()


def benchmark_papers() -> tuple[PaperSpec, ...]:
    from swarmlab.science.paper_claim_verifier import ClaimCheckSpec, PaperClaim, PaperSpec

    return tuple(
        PaperSpec(
            title=title,
            doi=doi,
            claims=(
                PaperClaim(
                    claim_id=case,
                    check=ClaimCheckSpec.model_validate({"metric": case, "minimum_saving": n}),
                ),
            ),
        )
        for title, doi, case, n in (
            ("Gaussian elimination is not optimal", "10.1007/BF02165411", "products", 64),
            (
                "A linear space algorithm for computing maximal common subsequences",
                "10.1145/360825.360861",
                "cells",
                16000,
            ),
            ("Fast Pattern Matching in Strings", "10.1137/0206024", "comparisons", 29000),
        )
    )


if __name__ == "__main__":
    sys.stdout.buffer.write(artifact(sys.argv[1], sys.argv[2], int(sys.argv[3])))
