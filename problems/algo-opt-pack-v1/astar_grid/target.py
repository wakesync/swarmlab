def solve(
    rows: int,
    cols: int,
    blocked: tuple[tuple[int, int], ...],
    queries: tuple[tuple[int, int, int, int], ...],
) -> list[int]:
    """Return shortest 4-directional grid path length from (sr, sc) to (tr, tc), or -1 if unreachable or endpoint blocked. Inputs are immutable."""
    walls = {(r, c) for r, c in blocked if 0 <= r < rows and 0 <= c < cols}
    out: list[int] = []
    for sr, sc, tr, tc in queries:
        if (sr, sc) in walls or (tr, tc) in walls:
            out.append(-1)
            continue
        if sr == tr and sc == tc:
            out.append(0)
            continue
        dist: dict[tuple[int, int], int] = {(sr, sc): 0}
        queue: list[tuple[int, int]] = [(sr, sc)]
        ans = -1
        while queue:
            r, c = queue.pop(0)
            d = dist[(r, c)]
            if r == tr and c == tc:
                ans = d
                break
            nd = d + 1
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr = r + dr
                nc = c + dc
                if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in walls:
                    nxt = (nr, nc)
                    if nxt not in dist:
                        dist[nxt] = nd
                        queue.append(nxt)
        out.append(ans)
    return out
