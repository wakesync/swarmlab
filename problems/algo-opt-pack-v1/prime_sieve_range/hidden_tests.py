from random import Random


def workload(seed: int, n_ranges: int = 10, max_n: int = 50_000) -> tuple[object, ...]:
    rng = Random(seed)
    ranges: list[tuple[int, int]] = []
    for _ in range(n_ranges):
        lo = rng.randint(0, max_n // 2)
        hi = rng.randint(lo, max_n)
        ranges.append((lo, hi))
    return (tuple(ranges),)


def cases() -> list[tuple[object, ...]]:
    return [
        ((),),
        (((0, 0), (0, 1), (1, 1), (1, 2), (2, 3), (4, 4), (9, 11)),),
        (((95, 105), (97, 97), (98, 100)),),
        workload(13, 6, 1500),
        workload(59, 6, 3000),
    ]
