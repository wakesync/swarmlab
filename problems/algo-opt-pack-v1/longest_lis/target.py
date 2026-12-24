def solve(seq: tuple[int, ...]) -> list[int]:
    """For each index i, return length of the longest strictly increasing subsequence ending at i. Inputs are immutable."""
    n = len(seq)
    dp = [1] * n
    for i in range(n):
        vi = seq[i]
        best = 0
        for j in range(i):
            if seq[j] < vi and dp[j] > best:
                best = dp[j]
        dp[i] = best + 1
    return dp
