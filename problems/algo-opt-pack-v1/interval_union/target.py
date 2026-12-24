def solve(
    intervals: tuple[tuple[int, int], ...],
    queries: tuple[tuple[int, int], ...],
) -> list[int]:
    """Return total length of [ql, qr) covered by the union of half-open [start, end) intervals. Inputs are immutable."""
    merged: list[list[int]] = []
    for a, b in intervals:
        if a >= b:
            continue
        merged.append([a, b])
    changed = True
    while changed:
        changed = False
        i = 0
        while i < len(merged):
            j = i + 1
            while j < len(merged):
                if merged[i][0] <= merged[j][1] and merged[j][0] <= merged[i][1]:
                    if merged[j][0] < merged[i][0]:
                        merged[i][0] = merged[j][0]
                    if merged[j][1] > merged[i][1]:
                        merged[i][1] = merged[j][1]
                    merged.pop(j)
                    changed = True
                else:
                    j += 1
            i += 1
    out: list[int] = []
    for ql, qr in queries:
        if ql >= qr:
            out.append(0)
            continue
        total = 0
        for a, b in merged:
            lo = ql if ql > a else a
            hi = qr if qr < b else b
            if hi > lo:
                total += hi - lo
        out.append(total)
    return out
