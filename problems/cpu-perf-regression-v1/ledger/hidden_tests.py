from random import Random


def workload(seed: int, n: int = 900) -> tuple[object, ...]:
    r = Random(seed)
    return tuple((r.randrange(80), r.randint(-99, 99)) for _ in range(n)), tuple(
        r.randrange(100) for _ in range(n)
    )


def cases() -> list[tuple[object, ...]]:
    return [(((0, 2**70), (0, -4)), (0, -1, 0)), *(workload(i, i) for i in (1, 7, 63, 137))]
