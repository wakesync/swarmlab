def solve(
    n: int,
    edges: tuple[tuple[int, int, int], ...],
    queries: tuple[tuple[int, int], ...],
) -> list[int]:
    """Return shortest directed path distance from src to dst with non-negative edge weights (u, v, w), or -1 if unreachable. Inputs are immutable."""
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
    inf = 10**18
    out: list[int] = []
    for src, dst in queries:
        if src == dst:
            out.append(0)
            continue
        dist = [inf] * n
        used = [False] * n
        dist[src] = 0
        for _ in range(n):
            u = -1
            best = inf
            for i in range(n):
                if not used[i] and dist[i] < best:
                    best = dist[i]
                    u = i
            if u == -1 or u == dst:
                break
            used[u] = True
            for v, w in adj[u]:
                nd = best + w
                if nd < dist[v]:
                    dist[v] = nd
        out.append(-1 if dist[dst] == inf else dist[dst])
    return out
