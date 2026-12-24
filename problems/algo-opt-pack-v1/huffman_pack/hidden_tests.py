from random import Random


def workload(seed: int, n_batches: int = 3, batch_size: int = 1000) -> tuple[object, ...]:
    rng = Random(seed)
    batches: list[tuple[int, ...]] = []
    for _ in range(n_batches):
        batches.append(tuple(rng.randint(0, 10_000) for _ in range(batch_size)))
    return (tuple(batches),)


def cases() -> list[tuple[object, ...]]:
    return [
        ((),),
        (((), (0,), (42,), (0, 0, 100), (1, 1), (3, 3, 3, 3)),),
        (((10**9, 10**9, 10**9, 2 * 10**9),),),
        workload(19, 3, 80),
        workload(61, 2, 160),
    ]
