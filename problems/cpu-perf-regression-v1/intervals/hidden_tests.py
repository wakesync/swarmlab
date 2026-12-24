from random import Random


def workload(seed: int, n: int = 550) -> tuple[object, ...]:
    r = Random(seed)
    starts = [r.randrange(n) for _ in range(n)]
    return tuple((a, a + r.randrange(100)) for a in starts), tuple(r.randrange(n) for _ in starts)


def cases() -> list[tuple[object, ...]]:
    return [(((-2, 0), (0, 0), (0, 1)), (0, -2, 1, 0)), *(workload(i, i) for i in (1, 7, 63, 137))]
