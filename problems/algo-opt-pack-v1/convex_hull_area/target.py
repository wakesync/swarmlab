def solve(batches: tuple[tuple[tuple[int, int], ...], ...]) -> list[int]:
    """For each 2D integer point batch, return 2 * Area of its convex hull (exact non-negative integer). Inputs are immutable."""
    out: list[int] = []
    for pts in batches:
        unique = list(dict.fromkeys(pts))
        n = len(unique)
        if n < 3:
            out.append(0)
            continue
        start = 0
        for i in range(1, n):
            if unique[i] < unique[start]:
                start = i
        hull: list[tuple[int, int]] = []
        p = start
        while True:
            hull.append(unique[p])
            q = (p + 1) % n
            px, py = unique[p]
            for r in range(n):
                if r in (p, q):
                    continue
                qx, qy = unique[q]
                rx, ry = unique[r]
                cross = (qx - px) * (ry - py) - (qy - py) * (rx - px)
                if cross < 0:
                    q = r
                elif cross == 0:
                    dq = (qx - px) * (qx - px) + (qy - py) * (qy - py)
                    dr = (rx - px) * (rx - px) + (ry - py) * (ry - py)
                    if dr > dq:
                        q = r
            p = q
            if p == start:
                break
        if len(hull) < 3:
            out.append(0)
            continue
        area2 = 0
        m = len(hull)
        for i in range(m):
            x1, y1 = hull[i]
            x2, y2 = hull[(i + 1) % m]
            area2 += x1 * y2 - x2 * y1
        out.append(abs(area2))
    return out
