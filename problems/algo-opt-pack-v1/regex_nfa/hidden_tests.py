from random import Random


def workload(seed: int, n_strings: int = 80) -> tuple[object, ...]:
    rng = Random(seed)
    # Ambiguous pattern with bounded length so backtracking takes ~100ms while NFA/DFA is <1ms.
    pattern = "a*a*a*a*b?a+c"
    strings: list[str] = []
    for k in range(n_strings):
        length = rng.randint(12, 16)
        if k % 3 == 0:
            strings.append("a" * length + "c")
        elif k % 3 == 1:
            strings.append("a" * length + "d")
        else:
            strings.append("a" * (length // 2) + "b" + "a" * (length // 2) + "c")
    return pattern, tuple(strings)


def cases() -> list[tuple[object, ...]]:
    return [
        ("", ("", "a")),
        ("a*b*c*", ("", "aaa", "bbb", "abc", "cba", "aabcc")),
        ("a+b?c+.", ("acx", "aaabccy", "bcx", "ac", "abccxy")),
        (".*a.?b+", ("ab", "xxaybbb", "xxab", "xxa")),
        ("a*a*a*b", ("aaaaaaaaaac", "aaaaaaaaaab", "b", "c")),
        workload(7, 10),
        workload(31, 12),
    ]
