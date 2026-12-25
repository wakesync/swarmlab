from random import Random


def workload(seed: int, n_strings: int = 81) -> tuple[object, ...]:
    rng = Random(seed)
    alpha = list("abcdefghijklmnopqrstuvwxyz")
    rng.shuffle(alpha)
    c0, c1, c2, c3 = alpha[:4]
    extras = alpha[4:16]

    template = rng.randrange(4)
    if template == 0:
        pattern = f"...{c0}*{c0}*{c0}*{c0}*{c1}?{c0}+{c2}"
    elif template == 1:
        pattern = f"..{c3}?{c0}*{c0}*{c0}*{c0}+{c1}?{c0}*{c2}."
    elif template == 2:
        pattern = f".{c3}.{c0}*{c0}*{c0}*{c0}+{c1}?{c0}*{c2}"
    else:
        pattern = f"...{c0}+{c0}*{c0}*{c0}*{c1}?{c0}*{c2}."

    strings: list[str] = []
    seen: set[str] = set()
    for k in range(n_strings):
        while True:
            if template in (0, 3):
                prefix = "".join(rng.choices(extras, k=3))
            elif template == 1:
                prefix = "".join(rng.choices(extras, k=2)) + (c3 if rng.randrange(2) else "")
            else:
                prefix = rng.choice(extras) + c3 + rng.choice(extras)
            length = rng.randint(12, 15)
            tail = rng.choice(extras) if template in (1, 3) else ""
            if k % 3 == 0:
                body = c0 * length + c2 + tail
            elif k % 3 == 1:
                bad_end = rng.choice(extras)
                body = c0 * length + bad_end + tail
            else:
                split = rng.randint(1, length - 1)
                body = c0 * split + c1 + c0 * (length - split) + c2 + tail
            candidate = prefix + body
            if candidate not in seen:
                seen.add(candidate)
                strings.append(candidate)
                break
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
