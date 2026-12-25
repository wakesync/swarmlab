from random import Random


def workload(seed: int, text_len: int = 6500, num_patterns: int = 50) -> tuple[object, ...]:
    rng = Random(seed)
    # Periodic low-entropy segments cause naive matcher to inspect many partial prefixes.
    text = [0] * text_len
    for i in range(text_len):
        text[i] = 1 if rng.randrange(12) == 0 else 0
    patterns: list[tuple[int, ...]] = []
    for k in range(num_patterns):
        if k % 3 == 0:
            pat_len = rng.randint(6, 18)
            pat = tuple([0] * (pat_len - 1) + [rng.choice((0, 1))])
        else:
            start = rng.randrange(max(1, text_len - 16))
            pat_len = rng.randint(5, 16)
            pat = tuple(text[start : start + pat_len])
        patterns.append(pat)
    return tuple(text), tuple(patterns)


def cases() -> list[tuple[object, ...]]:
    return [
        ((5, 5, 5, 5, 5), ((5, 5), (5, 5, 5), (5, 5, 5, 5, 5, 5), (5, 5))),
        ((-2, 0, -2, 0, -2), ((-2, 0, -2), (-2, -2), (0,))),
        ((7,), ((7,), (7, 7), (8,))),
        ((), ((1,), (2, 3))),
        workload(11, 300, 15),
        workload(47, 500, 20),
    ]
