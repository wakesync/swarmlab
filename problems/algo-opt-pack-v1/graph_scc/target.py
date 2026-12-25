def solve(n: int, edges: tuple[tuple[int, int], ...]) -> list[int]:
    """Return the size of the strongly connected component containing each vertex 0..n-1. Inputs are immutable."""
    if n == 0:
        return []
    adj: list[list[int]] = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
    reach: list[set[int]] = []
    for start in range(n):
        seen = {start}
        stack = [start]
        while stack:
            cur = stack.pop()
            for nxt in adj[cur]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        reach.append(seen)
    out: list[int] = []
    for u in range(n):
        count = 0
        for v in reach[u]:
            if u in reach[v]:
                count += 1
        out.append(count)
    return out
