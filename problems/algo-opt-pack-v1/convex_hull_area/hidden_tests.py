import math
from random import Random


def workload(seed: int, n_batches: int = 3, n_pts: int = 380) -> tuple[object, ...]:
    rng = Random(seed)
    batches: list[tuple[tuple[int, int], ...]] = []
    for _ in range(n_batches):
        pts: list[tuple[int, int]] = []
        # Most points sit on a large circle so hull size h ~ n, making Jarvis march O(n^2).
        radius = 100_000
        for _ in range(n_pts - 80):
            ang = rng.random() * math.tau
            x = round(radius * math.cos(ang))
            y = round(radius * math.sin(ang))
            pts.append((x, y))
        for _ in range(80):
            pts.append((rng.randint(-50_000, 50_000), rng.randint(-50_000, 50_000)))
        batches.append(tuple(pts))
    return (tuple(batches),)


def cases() -> list[tuple[object, ...]]:
    return [
        (((), ((1, 2),), ((1, 2), (1, 2), (1, 2)), ((0, 0), (2, 4), (-1, -2), (5, 10))),),
        ((((0, 0), (10, 0), (5, 0), (10, 10), (10, 5), (0, 10), (0, 5), (0, 0)),),),
        ((((-(10**6), -(10**6)), (10**6, -(10**6)), (0, 10**6)),),),
        workload(11, 2, 120),
        workload(53, 2, 160),
    ]
