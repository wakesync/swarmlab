from random import Random


def workload(seed: int, n: int = 3000) -> tuple[object, ...]:
    r = Random(seed)
    return (tuple(r.randrange(800) for _ in range(n)),)


def cases() -> list[tuple[object, ...]]:
    return [((*range(512), 0, 512, 1, 0),), *(workload(i, i) for i in (1, 7, 63, 137))]
