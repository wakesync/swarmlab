def solve(spans: tuple[tuple[int, int], ...], ticks: tuple[int, ...]) -> list[int]:
    """Count active leases [start,end) at each tick. End >= start. Inputs are immutable."""
    return [sum(a <= t < b for a, b in spans) for t in ticks]
