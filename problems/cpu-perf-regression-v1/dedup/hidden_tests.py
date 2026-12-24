from random import Random


def workload(seed: int, n: int = 1900) -> tuple[object, ...]:
    r = Random(seed)
    return (tuple(r.randrange(n) for _ in range(n)),)


def cases() -> list[tuple[object, ...]]:
    return [((0, -1, -2, 0, -2),), *(workload(i, i) for i in (1, 7, 63, 137))]
