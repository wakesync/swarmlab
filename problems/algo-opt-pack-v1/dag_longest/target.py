def solve(
    n: int,
    edges: tuple[tuple[int, int, int], ...],
    sources: tuple[int, ...],
) -> list[int]:
    """In a weighted DAG on 0..n-1 with positive edge weights (u, v, w), return max path weight starting at each source s. Inputs are immutable."""
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
    out: list[int] = []
    for s in sources:
        dist = [-1] * n
        dist[s] = 0
        changed = True
        while changed:
            changed = False
            for u in range(n):
                du = dist[u]
                if du < 0:
                    continue
                for v, w in adj[u]:
                    cand = du + w
                    if cand > dist[v]:
                        dist[v] = cand
                        changed = True
        best = 0
        for d in dist:
            if d > best:
                best = d
        out.append(best)
    return out
