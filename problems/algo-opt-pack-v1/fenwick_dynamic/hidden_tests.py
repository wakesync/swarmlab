from random import Random


def workload(seed: int, n: int = 8000, n_ops: int = 4500) -> tuple[object, ...]:
    rng = Random(seed)
    initial = tuple(rng.randint(-1000, 1000) for _ in range(n))
    ops: list[tuple[int, int, int]] = []
    for _ in range(n_ops):
        if rng.randrange(3) == 0:
            ops.append((0, rng.randrange(n), rng.randint(-500, 500)))
        else:
            lo = rng.randrange(n + 1)
            hi = rng.randrange(n + 1)
            if lo > hi:
                lo, hi = hi, lo
            ops.append((1, lo, hi))
    return initial, tuple(ops)


def cases() -> list[tuple[object, ...]]:
    return [
        ((), ((1, 0, 0),)),
        ((5,), ((0, 0, -5), (1, 0, 1), (0, 0, 10), (1, 0, 0), (1, 0, 1))),
        ((1, -2, 3, -4), ((0, 1, 2), (0, 1, 3))),
        workload(11, 200, 150),
        workload(37, 300, 200),
    ]
