from random import Random


def workload(seed: int, n: int = 400) -> tuple[object, ...]:
    r = Random(seed)
    return tuple(r.randrange(n) for _ in range(n)), tuple(r.randrange(n) for _ in range(n))


def cases() -> list[tuple[object, ...]]:
    return [((5, -5, -5), (0, -100, 100)), ((), (1,)), *(workload(i, i) for i in (1, 7, 63, 137))]
