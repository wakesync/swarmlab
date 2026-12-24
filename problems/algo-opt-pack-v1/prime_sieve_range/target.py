def solve(ranges: tuple[tuple[int, int], ...]) -> list[int]:
    """For each inclusive range [lo, hi] (0 <= lo <= hi), return sum of all prime numbers p with lo <= p <= hi. Inputs are immutable."""
    out: list[int] = []
    for lo, hi in ranges:
        total = 0
        start = 2 if lo < 2 else lo
        for x in range(start, hi + 1):
            if x == 2:
                total += 2
                continue
            if x % 2 == 0:
                continue
            is_prime = True
            d = 3
            while d * d <= x:
                if x % d == 0:
                    is_prime = False
                    break
                d += 2
            if is_prime:
                total += x
        out.append(total)
    return out
