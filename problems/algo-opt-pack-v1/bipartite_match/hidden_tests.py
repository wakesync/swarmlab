from random import Random


def workload(seed: int, n_graphs: int = 6, n_side: int = 340) -> tuple[object, ...]:
    rng = Random(seed)
    graphs: list[tuple[int, int, tuple[tuple[int, int], ...]]] = []
    for _ in range(n_graphs):
        edges: list[tuple[int, int]] = []
        # Dense banded bipartite graph with many augmenting paths.
        for u in range(n_side):
            for offset in range(-8, 9):
                v = (u + offset) % n_side
                if rng.randrange(3) != 0:
                    edges.append((u, v))
            for _ in range(4):
                edges.append((u, rng.randrange(n_side)))
        rng.shuffle(edges)
        graphs.append((n_side, n_side, tuple(edges)))
    return (tuple(graphs),)


def cases() -> list[tuple[object, ...]]:
    return [
        (((0, 0, ()), (4, 2, ((0, 0), (1, 0), (2, 1), (3, 1), (0, 0))), (1, 5, ((0, 3),))),),
        (((4, 4, ((0, 0), (0, 1), (1, 0), (2, 1), (2, 2), (3, 2))),),),
        workload(13, 2, 40),
        workload(41, 2, 60),
    ]
