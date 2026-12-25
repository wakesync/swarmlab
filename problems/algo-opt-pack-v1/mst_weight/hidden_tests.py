from random import Random


def workload(
    seed: int,
    n: int = 400,
    n_edges: int = 1400,
    n_thresholds: int = 18,
) -> tuple[object, ...]:
    rng = Random(seed)
    edges = tuple(
        (rng.randrange(n), rng.randrange(n), rng.randint(-1000, 1000)) for _ in range(n_edges)
    )
    thresholds = tuple(rng.randint(-800, 1000) for _ in range(n_thresholds))
    return n, edges, thresholds


def cases() -> list[tuple[object, ...]]:
    return [
        (0, (), (0, 10)),
        (1, ((0, 0, -5),), (0,)),
        (4, ((0, 1, 5), (0, 1, 2), (1, 2, -3), (2, 0, 1), (3, 3, -9)), (-5, -3, 1, 2, 10)),
        workload(13, 60, 180, 10),
        workload(53, 100, 300, 12),
    ]
