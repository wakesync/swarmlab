from random import Random


def workload(seed: int, n: int = 1800, n_queries: int = 1400) -> tuple[object, ...]:
    rng = Random(seed)
    # Tall backbone with short side branches so naive ancestor walk is O(n) per query.
    perm = list(range(1, n))
    rng.shuffle(perm)
    order = [0, *perm]
    parent = [-1] * n
    backbone = n // 2
    for i in range(1, backbone):
        parent[order[i]] = order[i - 1]
    for i in range(backbone, n):
        anchor = order[rng.randrange(max(1, i - 40), i)]
        parent[order[i]] = anchor
    queries: list[tuple[int, int]] = []
    deep = order[backbone // 2 :]
    for _ in range(n_queries):
        queries.append((rng.choice(deep), rng.choice(deep)))
    return tuple(parent), tuple(queries)


def cases() -> list[tuple[object, ...]]:
    # Deep chain of 1200 nodes to catch naive recursive DFS.
    chain = (-1, *range(1199))
    return [
        ((-1,), ((0, 0),)),
        (chain, ((1199, 600), (1199, 1198), (0, 1199), (500, 500))),
        workload(11, 200, 100),
        workload(59, 300, 120),
    ]
