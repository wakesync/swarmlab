from random import Random


def workload(seed: int, n: int = 8000, n_queries: int = 4000) -> tuple[object, ...]:
    rng = Random(seed)
    values = tuple(rng.randint(-1_000_000, 1_000_000) for _ in range(n))
    queries: list[tuple[int, int]] = []
    for _ in range(n_queries):
        a = rng.randrange(n)
        b = rng.randrange(n)
        if a > b:
            a, b = b, a
        queries.append((a, b + 1))
    return values, tuple(queries)


def cases() -> list[tuple[object, ...]]:
    return [
        ((42,), ((0, 1),)),
        ((-5, -5, -5), ((0, 1), (0, 3), (2, 3))),
        ((10, 9, 8, 7, 6, 5, 4), ((0, 7), (1, 4), (3, 6), (6, 7))),
        workload(11, 255, 100),
        workload(29, 257, 100),
    ]
