from random import Random


def workload(seed: int, n: int = 1900) -> tuple[object, ...]:
    rng = Random(seed)
    return (tuple(rng.randint(-50_000, 50_000) for _ in range(n)),)


def cases() -> list[tuple[object, ...]]:
    return [
        ((),),
        ((0,),),
        ((5, 5, 5, 5),),
        ((9, 7, 5, 3, 1),),
        ((-10, -5, -5, 0, -2, 3, 3, 4),),
        workload(11, 150),
        workload(47, 250),
    ]
