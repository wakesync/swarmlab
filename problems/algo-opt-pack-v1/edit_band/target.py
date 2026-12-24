def solve(pairs: tuple[tuple[str, str, int], ...]) -> list[int]:
    """Return exact Levenshtein edit distance between a and b if <= max_dist, else -1. Inputs are immutable."""
    out: list[int] = []
    for a, b, max_dist in pairs:
        na = len(a)
        nb = len(b)
        prev = list(range(nb + 1))
        for i in range(1, na + 1):
            ca = a[i - 1]
            curr = [i] + [0] * nb
            for j in range(1, nb + 1):
                cost = 0 if ca == b[j - 1] else 1
                sub = prev[j - 1] + cost
                ins = curr[j - 1] + 1
                dl = prev[j] + 1
                m = sub if sub < ins else ins
                curr[j] = dl if dl < m else m
            prev = curr
        d = prev[nb]
        out.append(d if d <= max_dist else -1)
    return out
