def solve(
    events: tuple[tuple[int, int, int], ...],
    rules: tuple[tuple[int, int, int, int], ...],
) -> list[int]:
    """For each event (key, time, amount), return amount * sum(factor for rk, s, e, factor in rules if rk == key and s <= time < e). Inputs are immutable."""
    out: list[int] = []
    for key, t, amt in events:
        total = 0
        for rk, s, e, factor in rules:
            if rk == key and s <= t < e:
                total += factor
        out.append(amt * total)
    return out
