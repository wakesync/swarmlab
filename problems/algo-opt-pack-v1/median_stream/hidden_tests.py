from random import Random


def workload(seed: int, n: int = 3200, k: int = 512) -> tuple[object, ...]:
    rng = Random(seed)
    return tuple(rng.randint(-5000, 5000) for _ in range(n)), k


def cases() -> list[tuple[object, ...]]:
    return [
        ((), 1),
        ((7,), 1),
        ((5, 5, 5, 5, 5), 4),
        ((10, 1, 10, 1, 10, 1), 4),
        ((-5, -1, -3, -2, -4), 3),
        workload(7, 200, 17),
        workload(19, 250, 32),
    ]
