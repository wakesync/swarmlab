def solve(
    a_runs: tuple[tuple[int, int], ...],
    b_runs: tuple[tuple[int, int], ...],
    ranges: tuple[tuple[int, int], ...],
) -> list[int]:
    """Compute popcount of (A AND B) over each half-open [lo, hi) range from RLE (bit, length) bitmaps. Bits past end are 0. Inputs are immutable."""
    max_hi = 0
    for _lo, hi in ranges:
        if hi > max_hi:
            max_hi = hi
    if max_hi == 0:
        return [0] * len(ranges)
    bits_a = [0] * max_hi
    pos = 0
    for bit, length in a_runs:
        if pos >= max_hi:
            break
        end = pos + length
        if end > max_hi:
            end = max_hi
        if bit:
            for i in range(pos, end):
                bits_a[i] = 1
        pos = end
    bits_b = [0] * max_hi
    pos = 0
    for bit, length in b_runs:
        if pos >= max_hi:
            break
        end = pos + length
        if end > max_hi:
            end = max_hi
        if bit:
            for i in range(pos, end):
                bits_b[i] = 1
        pos = end
    both = [bits_a[i] & bits_b[i] for i in range(max_hi)]
    out: list[int] = []
    for lo, hi in ranges:
        if lo >= hi:
            out.append(0)
        else:
            out.append(sum(both[lo:hi]))
    return out
