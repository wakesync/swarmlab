def solve(
    initial: tuple[int, ...],
    ops: tuple[tuple[int, int, int], ...],
) -> list[int]:
    """Process point-add ops (0, idx, delta) and range-sum queries (1, lo, hi) over [lo, hi). Inputs are immutable."""
    arr = list(initial)
    out: list[int] = []
    for kind, a, b in ops:
        if kind == 0:
            arr[a] += b
        else:
            out.append(sum(arr[a:b]))
    return out
