from random import Random


def workload(seed: int, n: int = 1400) -> tuple[object, ...]:
    r = Random(seed)
    return (tuple(r.randrange(100) for _ in range(n)),)


def cases() -> list[tuple[object, ...]]:
    return [((0, -2, 0, -2, 0),), *(workload(i, i) for i in (1, 7, 63, 137))]
