def solve(values: tuple[int, ...]) -> list[int]:
    """For each index i, count earlier indices j < i with values[j] > values[i]. Inputs are immutable."""
    n = len(values)
    out = [0] * n
    for i in range(n):
        vi = values[i]
        cnt = 0
        for j in range(i):
            if values[j] > vi:
                cnt += 1
        out[i] = cnt
    return out
