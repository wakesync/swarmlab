def solve(
    graphs: tuple[tuple[int, int, tuple[tuple[int, int], ...]], ...],
) -> list[int]:
    """For each bipartite graph (n_left, n_right, edges), return maximum cardinality matching size. Inputs are immutable."""
    out: list[int] = []
    for n_left, n_right, edges in graphs:
        if n_left == 0 or n_right == 0 or not edges:
            out.append(0)
            continue
        adj: list[list[int]] = [[] for _ in range(n_left)]
        for u, v in edges:
            if v not in adj[u]:
                adj[u].append(v)
        match_r = [-1] * n_right
        matched = 0
        for u in range(n_left):
            # Iterative DFS augmenting path search without greedy pre-matching.
            seen = [False] * n_right
            parent_l = [-1] * n_right
            stack: list[tuple[int, int]] = [(u, 0)]
            found_v = -1
            while stack and found_v == -1:
                cur_u, idx = stack[-1]
                if idx >= len(adj[cur_u]):
                    stack.pop()
                    continue
                stack[-1] = (cur_u, idx + 1)
                v = adj[cur_u][idx]
                if seen[v]:
                    continue
                seen[v] = True
                parent_l[v] = cur_u
                if match_r[v] == -1:
                    found_v = v
                else:
                    stack.append((match_r[v], 0))
            if found_v != -1:
                matched += 1
                # Reconstruct alternating path from u to found_v.
                # Re-run simple parent trace via BFS-free reverse map:
                match_l = [-1] * n_left
                for rv, lu in enumerate(match_r):
                    if lu != -1:
                        match_l[lu] = rv
                v = found_v
                while v != -1:
                    lu = parent_l[v]
                    nxt_v = match_l[lu]
                    match_r[v] = lu
                    v = nxt_v
        out.append(matched)
    return out
