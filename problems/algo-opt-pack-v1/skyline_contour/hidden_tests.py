from random import Random


def workload(seed: int, n_buildings: int = 1600, n_xs: int = 1800) -> tuple[object, ...]:
    rng = Random(seed)
    buildings: list[tuple[int, int, int]] = []
    for _ in range(n_buildings):
        left = rng.randint(-20_000, 20_000)
        right = left + rng.randint(1, 4000)
        height = rng.randint(1, 10_000)
        buildings.append((left, right, height))
    xs = tuple(rng.randint(-22_000, 25_000) for _ in range(n_xs))
    return tuple(buildings), xs


def cases() -> list[tuple[object, ...]]:
    return [
        ((), ()),
        (((0, 5, 10), (0, 5, 20), (5, 10, 15)), (0, 4, 5, 9, 10, 5, 0)),
        (((-10, -2, 8), (-5, 3, 12), (-2, 0, 20)), (-11, -10, -5, -2, 0, 3)),
        workload(17, 120, 150),
        workload(73, 180, 200),
    ]
