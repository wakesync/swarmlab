from random import Random


def workload(seed: int, n_left: int = 1300, n_right: int = 1300) -> tuple[object, ...]:
    rng = Random(seed)
    left = tuple((rng.randint(-20_000, 20_000), rng.randint(-20, 20)) for _ in range(n_left))
    right = tuple((rng.randint(-20_000, 20_000), rng.randint(-50, 50)) for _ in range(n_right))
    delta = rng.randint(50, 500)
    return left, right, delta


def cases() -> list[tuple[object, ...]]:
    return [
        ((), ((1, 2),), 5),
        (((1, 2),), (), 5),
        (((-5, 2), (0, -3), (5, 4)), ((-10, 1), (-5, 3), (-5, -1), (0, 2), (10, 7)), 5),
        (((0, 1), (1, 1)), ((0, 10), (1, 20), (0, -3)), 0),
        workload(11, 120, 120),
        workload(43, 180, 180),
    ]
