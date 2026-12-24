def solve(nums: tuple[int, ...], queries: tuple[int, ...]) -> list[int]:
    """For each non-negative integer q (< 2^30) in queries, return max(q ^ x for x in nums). nums is non-empty if queries is non-empty. Inputs are immutable."""
    if not queries:
        return []
    out: list[int] = []
    for q in queries:
        best = -1
        for x in nums:
            v = q ^ x
            if v > best:
                best = v
        out.append(best)
    return out
