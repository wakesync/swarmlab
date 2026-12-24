def solve(values: tuple[int, ...], queries: tuple[tuple[int, int], ...]) -> list[int]:
    """Return number of distinct values in values[lo:hi] for each half-open query [lo, hi). Inputs are immutable."""
    return [len(set(values[lo:hi])) for lo, hi in queries]
