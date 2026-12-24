def solve(
    items: tuple[tuple[int, int], ...],
    capacities: tuple[int, ...],
) -> list[int]:
    """For each query capacity c, return max 0/1 knapsack value of items (weight, value) with total weight <= c. Inputs are immutable."""
    out: list[int] = []
    for cap in capacities:
        if cap <= 0 or not items:
            out.append(0)
            continue
        dp = [0] * (cap + 1)
        for w, v in items:
            if w > cap or v <= 0:
                continue
            for c in range(cap, w - 1, -1):
                cand = dp[c - w] + v
                if cand > dp[c]:
                    dp[c] = cand
        out.append(dp[cap])
    return out
