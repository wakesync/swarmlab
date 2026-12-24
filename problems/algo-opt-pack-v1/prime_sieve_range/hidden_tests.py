from random import Random


def workload(
    seed: int,
    n_ranges: int = 7,
    span: int = 22_000,
    min_base: int = 40_000,
    max_base: int = 240_000,
) -> tuple[object, ...]:
    rng = Random(seed)
    base = rng.randint(min_base, max_base)
    ranges: list[tuple[int, int]] = []
    for _ in range(n_ranges):
        lo = rng.randint(base, base + span // 2)
        hi = rng.randint(lo, base + span)
        ranges.append((lo, hi))
    return (tuple(ranges),)


def cases() -> list[tuple[object, ...]]:
    return [
        ((),),
        (((0, 0), (0, 1), (1, 1), (1, 2), (2, 3), (4, 4), (9, 11)),),
        (((95, 105), (97, 97), (98, 100)),),
        # High-range correctness traps well above 50,000 to block static lookup tables.
        (((150_000, 150_400), (249_800, 250_200), (349_700, 350_100)),),
        (((199_999, 200_050), (314_159, 314_159), (349_999, 350_003)),),
        workload(13, 6, 1500, 0, 1500),
        workload(59, 6, 3000, 50_000, 80_000),
    ]
