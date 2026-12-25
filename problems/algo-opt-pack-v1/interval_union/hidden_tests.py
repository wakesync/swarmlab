from random import Random


def workload(seed: int, n_intervals: int = 900, n_queries: int = 1100) -> tuple[object, ...]:
    rng = Random(seed)
    intervals: list[tuple[int, int]] = []
    for _ in range(n_intervals):
        a = rng.randint(-50_000, 50_000)
        b = a + rng.randint(0, 60)
        intervals.append((a, b))
    queries: list[tuple[int, int]] = []
    for _ in range(n_queries):
        ql = rng.randint(-55_000, 55_000)
        qr = ql + rng.randint(0, 20_000)
        queries.append((ql, qr))
    return tuple(intervals), tuple(queries)


def cases() -> list[tuple[object, ...]]:
    return [
        ((), ()),
        (((5, 5), (2, 2)), ((0, 10), (5, 5))),
        (((-10, -5), (-5, 0), (-8, -2)), ((-12, -1), (-6, -4), (0, 5))),
        (((0, 10), (0, 10), (20, 30)), ((10, 20), (0, 30), (3, 7))),
        workload(7, 80, 60),
        workload(31, 150, 120),
    ]
