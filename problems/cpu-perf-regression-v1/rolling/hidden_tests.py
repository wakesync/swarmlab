from random import Random


def workload(seed: int, n: int = 6000) -> tuple[object, ...]:
    r = Random(seed)
    return (tuple(r.randint(-999, 999) for _ in range(n)),)


def cases() -> list[tuple[object, ...]]:
    return [((2**64,) + (-1,) * 256,), *(workload(i, i) for i in (1, 7, 63, 137))]
