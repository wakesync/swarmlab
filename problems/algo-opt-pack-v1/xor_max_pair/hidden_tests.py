from random import Random


def workload(seed: int, n_nums: int = 1600, n_queries: int = 1600) -> tuple[object, ...]:
    rng = Random(seed)
    mask = (1 << 30) - 1
    nums = tuple(rng.randint(0, mask) for _ in range(n_nums))
    queries = tuple(rng.randint(0, mask) for _ in range(n_queries))
    return nums, queries


def cases() -> list[tuple[object, ...]]:
    top = (1 << 30) - 1
    return [
        ((0,), (0, 1, top)),
        ((7, 7, 7), (7, 0, 15)),
        ((0, top, 1 << 29, 1), (0, top, 1 << 29, (1 << 29) - 1)),
        workload(11, 150, 150),
        workload(47, 250, 200),
    ]
