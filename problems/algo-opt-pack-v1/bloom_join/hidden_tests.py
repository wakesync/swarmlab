from random import Random


def workload(seed: int, n_events: int = 1600, n_rules: int = 1600) -> tuple[object, ...]:
    rng = Random(seed)
    # Skewed keys: most rules and events land on 4 hot keys so dict-by-key alone stays O(E * R_hot).
    events: list[tuple[int, int, int]] = []
    for _ in range(n_events):
        key = rng.randrange(4) if rng.randrange(5) < 4 else rng.randrange(4, 40)
        events.append((key, rng.randint(-5000, 5000), rng.randint(-20, 20)))
    rules: list[tuple[int, int, int, int]] = []
    for _ in range(n_rules):
        key = rng.randrange(4) if rng.randrange(5) < 4 else rng.randrange(4, 40)
        s = rng.randint(-5000, 5000)
        e = s + rng.randint(0, 1500)
        rules.append((key, s, e, rng.randint(-15, 15)))
    return tuple(events), tuple(rules)


def cases() -> list[tuple[object, ...]]:
    return [
        ((), ((1, 0, 10, 2),)),
        (((1, 0, 5), (1, 5, 5), (1, 10, 5)), ((1, 5, 5, 9), (1, 8, 2, 9), (1, 0, 10, -2))),
        (((7, -3, -4), (7, -3, 2)), ((7, -10, 0, 3), (7, -3, -2, 5))),
        workload(19, 120, 120),
        workload(67, 180, 180),
    ]
