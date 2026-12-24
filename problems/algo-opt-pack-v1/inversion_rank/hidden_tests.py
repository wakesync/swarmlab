from random import Random


def workload(seed: int, n: int = 2400) -> tuple[object, ...]:
    rng = Random(seed)
    return (tuple(rng.randint(-100_000, 100_000) for _ in range(n)),)


def cases() -> list[tuple[object, ...]]:
    return [
        ((),),
        ((42,),),
        ((5, 5, 5, 5),),
        ((10, 9, 8, 7, 6, 5),),
        ((-(10**9), 10**9, 0, -(10**9), 10**9, 0),),
        workload(5, 150),
        workload(29, 250),
    ]
