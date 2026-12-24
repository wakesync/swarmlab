def solve(
    text: tuple[int, ...],
    queries: tuple[tuple[int, ...], ...],
) -> list[int]:
    """Return 1 if query q is a (non-contiguous) subsequence of text, else 0. Inputs are immutable."""
    out: list[int] = []
    for q in queries:
        if not q:
            out.append(1)
            continue
        qi = 0
        qlen = len(q)
        target_tok = q[0]
        for tok in text:
            if tok == target_tok:
                qi += 1
                if qi == qlen:
                    break
                target_tok = q[qi]
        out.append(1 if qi == qlen else 0)
    return out
