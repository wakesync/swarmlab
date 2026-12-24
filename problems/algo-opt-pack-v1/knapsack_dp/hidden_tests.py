from random import Random


def workload(
    seed: int,
    n_items: int = 80,
    max_cap: int = 500,
    n_queries: int = 45,
) -> tuple[object, ...]:
    rng = Random(seed)
    items = tuple((rng.randint(1, 90), rng.randint(0, 500)) for _ in range(n_items))
    caps = tuple(rng.randint(max_cap // 2, max_cap) for _ in range(n_queries))
    return items, caps


def cases() -> list[tuple[object, ...]]:
    return [
        ((), (0, 5)),
        (((3, 10), (3, 10), (4, 0), (10, 50)), (0, 2, 3, 6, 9, 10)),
        (((1, 5), (1, 7), (2, 11)), (1, 2, 3, 4, 100)),
        workload(7, 25, 80, 10),
        workload(37, 35, 120, 12),
    ]
