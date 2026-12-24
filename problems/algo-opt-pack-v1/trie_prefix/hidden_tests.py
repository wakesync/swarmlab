from random import Random


def workload(seed: int, n_words: int = 4000, n_prefixes: int = 800) -> tuple[object, ...]:
    rng = Random(seed)
    alphabet = "abcdefghijz"
    stems = ["".join(rng.choice(alphabet) for _ in range(rng.randint(2, 5))) for _ in range(80)]
    words: list[str] = []
    for _ in range(n_words):
        stem = rng.choice(stems)
        tail = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 7)))
        words.append(stem + tail)
    prefixes: list[str] = []
    for k in range(n_prefixes):
        if k % 20 == 0:
            prefixes.append("")
        elif k % 7 == 0:
            prefixes.append(rng.choice(stems) + "z")
        else:
            w = rng.choice(words)
            prefixes.append(w[: rng.randint(1, max(1, len(w)))])
    return tuple(words), tuple(prefixes)


def cases() -> list[tuple[object, ...]]:
    return [
        (("", "", "a", "az", "azz", "b"), ("", "a", "az", "azz", "azzz", "z")),
        (("z", "zz", "z{", "za"), ("z", "zz", "za", "z{")),
        ((), ("", "abc")),
        workload(5, 200, 60),
        workload(29, 400, 100),
    ]
