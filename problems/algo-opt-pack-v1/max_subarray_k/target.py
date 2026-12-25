def solve(values: tuple[int, ...], min_len: int, max_len: int) -> list[int]:
    """For each end index i >= min_len - 1, return max sum of contiguous subarray ending at i with length in [min_len, max_len]. Inputs are immutable."""
    n = len(values)
    if n < min_len:
        return []
    out: list[int] = []
    for i in range(min_len - 1, n):
        hi = max_len if max_len <= i + 1 else i + 1
        running = 0
        for k in range(min_len):
            running += values[i - k]
        best = running
        for length in range(min_len + 1, hi + 1):
            running += values[i - length + 1]
            if running > best:
                best = running
        out.append(best)
    return out
