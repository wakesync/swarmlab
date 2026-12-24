from random import Random


def workload(seed: int, n: int = 700) -> tuple[object, ...]:
    r = Random(seed)
    return (tuple(r.choice((-1, *range(i + 1, n))) for i in range(n)),)


def cases() -> list[tuple[object, ...]]:
    return [((3, 0, 3, -1),), *(workload(i, i) for i in (1, 7, 63, 137))]
