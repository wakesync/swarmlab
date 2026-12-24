from random import Random


def workload(seed: int, n: int = 800) -> tuple[object, ...]:
    r = Random(seed)
    return (tuple(sorted(r.randrange(n) for _ in range(n))),)


def cases() -> list[tuple[object, ...]]:
    return [((-60, 0, 0, 1, 60, 61),), *(workload(i, i) for i in (1, 7, 63, 137))]
