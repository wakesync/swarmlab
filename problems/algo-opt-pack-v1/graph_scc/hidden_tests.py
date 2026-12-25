from random import Random


def workload(seed: int, n: int = 1150) -> tuple[object, ...]:
    rng = Random(seed)
    edges: list[tuple[int, int]] = []
    # Build several medium SCCs linked in a DAG plus cross edges.
    block = 30
    for base in range(0, n, block):
        end = min(n, base + block)
        size = end - base
        if size > 1 and rng.randrange(3) != 0:
            for i in range(size):
                edges.append((base + i, base + ((i + 1) % size)))
        for _ in range(size):
            u = rng.randrange(base, end)
            v = rng.randrange(base, end)
            edges.append((u, v))
        if end < n:
            for _ in range(4):
                u = rng.randrange(base, end)
                v = rng.randrange(end, min(n, end + block * 3))
                edges.append((u, v))
    rng.shuffle(edges)
    return n, tuple(edges)


def cases() -> list[tuple[object, ...]]:
    # Deep chain of 1050 nodes to trap naive recursive Tarjan/Kosaraju.
    chain = tuple((i, i + 1) for i in range(1049))
    return [
        (0, ()),
        (1, ((0, 0),)),
        (5, ((0, 0), (1, 2), (2, 1), (1, 2), (3, 4))),
        (1050, chain),
        workload(13, 120),
    ]
