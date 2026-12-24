from random import Random


def workload(seed: int, n_pairs: int = 16, length: int = 220) -> tuple[object, ...]:
    rng = Random(seed)
    alphabet = "abcdefgh"
    pairs: list[tuple[str, str, int]] = []
    for k in range(n_pairs):
        base = [rng.choice(alphabet) for _ in range(length)]
        other = list(base)
        edits = rng.randint(0, 7)
        for _ in range(edits):
            op = rng.randrange(3)
            pos = rng.randrange(max(1, len(other)))
            if op == 0 and other:
                other[pos] = rng.choice(alphabet)
            elif op == 1:
                other.insert(pos, rng.choice(alphabet))
            elif other:
                other.pop(pos)
        max_dist = 4 if k % 2 == 0 else 6
        pairs.append(("".join(base), "".join(other), max_dist))
    return (tuple(pairs),)


def cases() -> list[tuple[object, ...]]:
    return [
        ((("", "", 0), ("a", "", 0), ("a", "", 1), ("abc", "abd", 0), ("abc", "abd", 1)),),
        ((("abcdef", "abcf", 2), ("abcdef", "abcf", 1), ("aaaa", "bbbb", 3), ("aaaa", "bbbb", 4)),),
        workload(7, 8, 40),
        workload(37, 8, 60),
    ]
