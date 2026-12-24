def solve(
    vnodes: tuple[tuple[int, int], ...],
    keys: tuple[int, ...],
    replicas: int,
) -> list[int]:
    """Return up to `replicas` distinct server IDs clockwise from each key on the hash ring. Inputs are immutable."""
    if not vnodes or not keys or replicas <= 0:
        return []
    out: list[int] = []
    for key in keys:
        chosen: list[int] = []
        seen: set[int] = set()
        for _ in range(replicas):
            best_key: tuple[int, int, int] | None = None
            best_sid = -1
            for pos, sid in vnodes:
                if sid in seen:
                    continue
                cand = (0 if pos >= key else 1, pos, sid)
                if best_key is None or cand < best_key:
                    best_key = cand
                    best_sid = sid
            if best_key is None:
                break
            seen.add(best_sid)
            chosen.append(best_sid)
        out.extend(chosen)
    return out
