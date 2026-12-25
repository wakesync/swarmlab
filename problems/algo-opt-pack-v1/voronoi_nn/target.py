def solve(
    sites: tuple[tuple[int, int], ...],
    queries: tuple[tuple[int, int], ...],
) -> list[int]:
    """For each 2D query (qx, qy), return index of nearest site in squared Euclidean distance, breaking ties by smallest index. Inputs are immutable."""
    if not queries:
        return []
    out: list[int] = []
    for qx, qy in queries:
        best_i = 0
        dx0 = sites[0][0] - qx
        dy0 = sites[0][1] - qy
        best_d = dx0 * dx0 + dy0 * dy0
        for i in range(1, len(sites)):
            dx = sites[i][0] - qx
            dy = sites[i][1] - qy
            d = dx * dx + dy * dy
            if d < best_d:
                best_d = d
                best_i = i
        out.append(best_i)
    return out
