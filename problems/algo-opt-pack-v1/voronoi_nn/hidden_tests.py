from random import Random


def workload(seed: int, n_sites: int = 1000, n_queries: int = 800) -> tuple[object, ...]:
    rng = Random(seed)
    sites = tuple(
        (rng.randint(-10_000, 10_000), rng.randint(-10_000, 10_000)) for _ in range(n_sites)
    )
    queries = tuple(
        (rng.randint(-10_000, 10_000), rng.randint(-10_000, 10_000)) for _ in range(n_queries)
    )
    return sites, queries


def cases() -> list[tuple[object, ...]]:
    return [
        (((0, 0),), ((0, 0), (10, -10))),
        (((1, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)), ((0, 0), (1, 1), (-1, 1), (0, 1))),
        (((-50, 0), (0, 0), (50, 0)), ((-25, 0), (25, 0), (0, 100))),
        workload(13, 120, 100),
        workload(59, 200, 150),
    ]
