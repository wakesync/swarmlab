def solve(
    left: tuple[tuple[int, int], ...],
    right: tuple[tuple[int, int], ...],
    delta: int,
) -> list[int]:
    """For each (t, w) in left, return w * sum(v for rt, v in right if abs(rt - t) <= delta). Inputs are immutable."""
    out: list[int] = []
    for t, w in left:
        total = 0
        for rt, v in right:
            if abs(rt - t) <= delta:
                total += v
        out.append(w * total)
    return out
