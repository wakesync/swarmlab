from random import Random


def workload(
    seed: int,
    n: int = 2800,
    min_len: int = 10,
    max_len: int = 360,
) -> tuple[object, ...]:
    rng = Random(seed)
    values = tuple(rng.randint(-1000, 1000) for _ in range(n))
    return values, min_len, max_len


def cases() -> list[tuple[object, ...]]:
    return [
        ((), 1, 3),
        ((5,), 2, 4),
        ((-9,), 1, 1),
        ((-3, -4, -1, -2, -5), 2, 4),
        ((1, 2, 3, 4, 5), 2, 2),
        ((4, -1, 2, -5, 6), 1, 10),
        workload(7, 200, 5, 40),
        workload(31, 300, 12, 80),
    ]
