from random import Random


def workload(seed: int, n: int = 300, nnz: int = 2400, n_queries: int = 700) -> tuple[object, ...]:
    rng = Random(seed)
    a = tuple((rng.randrange(n), rng.randrange(n), rng.randint(-15, 15)) for _ in range(nnz))
    b = tuple((rng.randrange(n), rng.randrange(n), rng.randint(-15, 15)) for _ in range(nnz))
    queries = tuple((rng.randrange(n), rng.randrange(n)) for _ in range(n_queries))
    return n, a, b, queries


def cases() -> list[tuple[object, ...]]:
    return [
        (0, (), (), ()),
        (
            3,
            ((0, 0, 5), (0, 0, -5), (0, 2, 3)),
            ((0, 1, 7), (2, 1, -2), (2, 1, 4)),
            ((0, 1), (0, 1), (2, 2)),
        ),
        workload(17, 40, 200, 50),
        workload(53, 80, 400, 80),
    ]
