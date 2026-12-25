from random import Random


def workload(seed: int, text_len: int = 24_000, n_queries: int = 750) -> tuple[object, ...]:
    rng = Random(seed)
    text = tuple(rng.randrange(200) for _ in range(text_len))
    queries: list[tuple[int, ...]] = []
    for k in range(n_queries):
        qlen = rng.randint(4, 14)
        if k % 2 == 0:
            idxs = sorted(rng.sample(range(text_len), qlen))
            queries.append(tuple(text[i] for i in idxs))
        else:
            queries.append(tuple(rng.randrange(205) for _ in range(qlen)))
    return text, tuple(queries)


def cases() -> list[tuple[object, ...]]:
    return [
        ((), ((), (0,))),
        ((5, 5), ((5,), (5, 5), (5, 5, 5))),
        ((-1, 0, -1, 2), ((-1, -1), (2, -1), (-1, 0, 2), ())),
        workload(7, 300, 40),
        workload(41, 500, 60),
    ]
