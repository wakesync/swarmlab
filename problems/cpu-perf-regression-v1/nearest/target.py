def solve(points: tuple[int, ...], queries: tuple[int, ...]) -> list[int]:
    """Nearest coordinate on a line for each query; ties favor smaller. No points yields []. Inputs are immutable."""
    if not points:
        return []
    return [min(points, key=lambda x, q=q: (abs(x - q), x)) for q in queries]
