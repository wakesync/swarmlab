def solve(accesses: tuple[int, ...]) -> list[int]:
    """Emit hit bits for an initially empty 512-entry LRU cache. Inputs are immutable."""
    cache: list[int] = []
    hits: list[int] = []
    for key in accesses:
        hits.append(int(key in cache))
        if key in cache:
            cache.remove(key)
        cache.append(key)
        if len(cache) > 512:
            cache.pop(0)
    return hits
