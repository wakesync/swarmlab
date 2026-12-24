def solve(
    n: int,
    edges: tuple[tuple[int, int, int], ...],
    thresholds: tuple[int, ...],
) -> list[int]:
    """For each threshold T, return total weight of minimum spanning forest using undirected edges (u, v, w) with w <= T. Inputs are immutable."""
    out: list[int] = []
    for cap in thresholds:
        if n <= 1:
            out.append(0)
            continue
        usable = [(w, u, v) for u, v, w in edges if w <= cap and u != v]
        usable.sort()
        comp = list(range(n))
        total = 0
        for w, u, v in usable:
            cu = comp[u]
            cv = comp[v]
            if cu != cv:
                total += w
                for i in range(n):
                    if comp[i] == cv:
                        comp[i] = cu
        out.append(total)
    return out
