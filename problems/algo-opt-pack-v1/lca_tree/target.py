def solve(parent: tuple[int, ...], queries: tuple[tuple[int, int], ...]) -> list[int]:
    """Return lowest common ancestor of (u, v) in a tree rooted at 0 (parent[0] == -1). Inputs are immutable."""
    out: list[int] = []
    for u, v in queries:
        ancestors: set[int] = set()
        cur = u
        while cur != -1:
            ancestors.add(cur)
            cur = parent[cur]
        cur = v
        while cur not in ancestors:
            cur = parent[cur]
        out.append(cur)
    return out
