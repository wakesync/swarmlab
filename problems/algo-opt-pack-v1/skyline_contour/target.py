def solve(
    buildings: tuple[tuple[int, int, int], ...],
    xs: tuple[int, ...],
) -> list[int]:
    """For each x in xs, return max height among buildings (left, right, height) with left <= x < right, or 0. Inputs are immutable."""
    out: list[int] = []
    for x in xs:
        best = 0
        for left, right, height in buildings:
            if left <= x < right and height > best:
                best = height
        out.append(best)
    return out
