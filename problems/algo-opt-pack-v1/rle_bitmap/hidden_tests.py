from random import Random


def workload(seed: int, n_runs: int = 280, n_ranges: int = 450) -> tuple[object, ...]:
    rng = Random(seed)
    a_runs: list[tuple[int, int]] = []
    b_runs: list[tuple[int, int]] = []
    len_a = 0
    len_b = 0
    for _ in range(n_runs):
        la = rng.randint(0, 600)
        lb = rng.randint(0, 600)
        a_runs.append((rng.randrange(2), la))
        b_runs.append((rng.randrange(2), lb))
        len_a += la
        len_b += lb
    limit = max(len_a, len_b) + 50
    ranges: list[tuple[int, int]] = []
    for _ in range(n_ranges):
        lo = rng.randrange(limit)
        hi = rng.randint(lo, limit)
        ranges.append((lo, hi))
    return tuple(a_runs), tuple(b_runs), tuple(ranges)


def cases() -> list[tuple[object, ...]]:
    return [
        ((), (), ((0, 5), (0, 0))),
        (((1, 0), (1, 3), (1, 2), (0, 0)), ((1, 4), (0, 2)), ((0, 10), (2, 4), (4, 6))),
        (((1, 5),), ((1, 2), (1, 1)), ((0, 1), (1, 5), (3, 10))),
        workload(23, 40, 50),
        workload(89, 80, 80),
    ]
