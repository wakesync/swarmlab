from random import Random


def workload(seed: int, n: int = 2000) -> tuple[object, ...]:
    r = Random(seed)
    return (tuple(r.randint(-100, 100) for _ in range(n)),)


def cases() -> list[tuple[object, ...]]:
    return [((0,) * 128 + (-1,) * 65,), *(workload(i, i) for i in (1, 7, 63, 137))]
