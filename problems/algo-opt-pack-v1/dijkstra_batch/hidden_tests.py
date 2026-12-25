from random import Random


def workload(
    seed: int,
    n: int = 240,
    n_edges: int = 900,
    n_sources: int = 10,
    n_queries: int = 120,
) -> tuple[object, ...]:
    rng = Random(seed)
    edges = tuple((rng.randrange(n), rng.randrange(n), rng.randint(0, 100)) for _ in range(n_edges))
    srcs = rng.sample(range(n), n_sources)
    queries = tuple((rng.choice(srcs), rng.randrange(n)) for _ in range(n_queries))
    return n, edges, queries


def cases() -> list[tuple[object, ...]]:
    return [
        (1, ((0, 0, 5),), ((0, 0),)),
        (4, ((0, 1, 0), (1, 0, 0), (0, 2, 10), (0, 2, 3), (2, 3, 0)), ((0, 3), (3, 0), (1, 3))),
        workload(7, 40, 120, 5, 30),
        workload(29, 60, 180, 6, 40),
    ]
