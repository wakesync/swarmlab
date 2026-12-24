def solve(words: tuple[str, ...], prefixes: tuple[str, ...]) -> list[int]:
    """Return for each prefix the count of words (counting duplicates) starting with that prefix. Inputs are immutable."""
    out: list[int] = []
    for pref in prefixes:
        count = 0
        for word in words:
            if word.startswith(pref):
                count += 1
        out.append(count)
    return out
