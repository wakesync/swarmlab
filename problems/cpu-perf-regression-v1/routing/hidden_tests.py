from random import Random


def workload(seed: int, n: int = 480) -> tuple[object, ...]:
    r = Random(seed)
    rules = tuple("/" + str(r.randrange(n)) for _ in range(n))
    return rules, tuple("/" + str(r.randrange(n)) + "/api" for _ in range(n))


def cases() -> list[tuple[object, ...]]:
    return [(("", "é", "é/a"), ("é/a", "e", "")), *(workload(i, i) for i in (1, 7, 63, 137))]
