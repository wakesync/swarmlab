def solve(values: tuple[int, ...], queries: tuple[tuple[int, int], ...]) -> list[int]:
    """Return min(values[lo:hi]) for each half-open query [lo, hi) with 0 <= lo < hi <= len(values). Inputs are immutable."""
    return [min(values[lo:hi]) for lo, hi in queries]
