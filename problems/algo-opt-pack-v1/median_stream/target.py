def solve(values: tuple[int, ...], k: int) -> list[int]:
    """Return the lower median (sorted index (k - 1) // 2) for every contiguous window of length k. Inputs are immutable."""
    n = len(values)
    if k <= 0 or k > n:
        return []
    mid = (k - 1) // 2
    out: list[int] = []
    for i in range(n - k + 1):
        out.append(sorted(values[i : i + k])[mid])
    return out
