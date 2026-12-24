from random import Random


def workload(seed: int, rows: int = 85, cols: int = 85, n_queries: int = 32) -> tuple[object, ...]:
    rng = Random(seed)
    blocked: list[tuple[int, int]] = []
    for r in range(rows):
        for c in range(cols):
            if rng.randrange(5) == 0:
                blocked.append((r, c))
    queries: list[tuple[int, int, int, int]] = []
    for _ in range(n_queries):
        queries.append(
            (rng.randrange(rows), rng.randrange(cols), rng.randrange(rows), rng.randrange(cols))
        )
    return rows, cols, tuple(blocked), tuple(queries)


def cases() -> list[tuple[object, ...]]:
    return [
        (1, 1, (), ((0, 0, 0, 0),)),
        (1, 1, ((0, 0),), ((0, 0, 0, 0),)),
        (3, 3, ((0, 1), (1, 0), (1, 1), (5, 5), (-1, 0)), ((0, 0, 2, 2), (2, 0, 0, 2))),
        (5, 5, ((1, 0), (1, 1), (1, 2), (1, 3), (1, 4)), ((0, 0, 4, 4), (0, 0, 0, 4))),
        workload(13, 20, 20, 10),
        workload(41, 30, 30, 10),
    ]
