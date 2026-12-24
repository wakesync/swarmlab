from random import Random


def workload(
    seed: int,
    n: int = 280,
    n_edges: int = 700,
    n_sources: int = 28,
) -> tuple[object, ...]:
    rng = Random(seed)
    perm = list(range(n))
    rng.shuffle(perm)
    edges: list[tuple[int, int, int]] = []
    for i in range(n - 1):
        edges.append((perm[i], perm[i + 1], rng.randint(1, 50)))
    for _ in range(n_edges - (n - 1)):
        a = rng.randrange(n - 1)
        b = rng.randint(a + 1, min(n - 1, a + 40))
        edges.append((perm[a], perm[b], rng.randint(1, 100)))
    rng.shuffle(edges)
    sources = tuple(rng.randrange(n) for _ in range(n_sources))
    return n, tuple(edges), sources


def cases() -> list[tuple[object, ...]]:
    chain = tuple((i, i + 1, (i % 7) + 1) for i in range(1199))
    return [
        (1, (), (0,)),
        (4, ((2, 0, 5), (2, 0, 9), (0, 1, 4)), (2, 0, 1, 3, 2)),
        (1200, chain, (0, 600, 1199)),
        workload(17, 60, 140, 15),
        workload(71, 90, 220, 15),
    ]
