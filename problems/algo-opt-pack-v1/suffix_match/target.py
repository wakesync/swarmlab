def solve(
    text: tuple[int, ...],
    patterns: tuple[tuple[int, ...], ...],
) -> list[int]:
    """Count occurrences (including overlaps) of each non-empty pattern in text. Inputs are immutable."""
    n = len(text)
    out: list[int] = []
    for pat in patterns:
        m = len(pat)
        if m == 0 or m > n:
            out.append(0)
            continue
        hits = 0
        for i in range(n - m + 1):
            ok = True
            for j in range(m):
                if text[i + j] != pat[j]:
                    ok = False
                    break
            if ok:
                hits += 1
        out.append(hits)
    return out
