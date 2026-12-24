from random import Random


def workload(seed: int, n: int = 4800, n_queries: int = 2600) -> tuple[object, ...]:
    rng = Random(seed)
    values = tuple(rng.randint(-400, 400) for _ in range(n))
    queries: list[tuple[int, int]] = []
    for _ in range(n_queries):
        lo = rng.randrange(n + 1)
        hi = rng.randrange(n + 1)
        if lo > hi:
            lo, hi = hi, lo
        queries.append((lo, hi))
    return values, tuple(queries)


def cases() -> list[tuple[object, ...]]:
    return [
        ((), ((0, 0),)),
        ((7,), ((0, 0), (0, 1), (1, 1))),
        ((4, 4, 4, 4), ((0, 4), (1, 3), (2, 2))),
        ((-1, 0, 1, -1, 2), ((0, 5), (0, 3), (2, 5), (3, 4))),
        workload(13, 200, 120),
        workload(61, 300, 150),
    ]
