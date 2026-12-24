def solve(parents: tuple[int, ...]) -> list[int]:
    """Emit smallest-ready job IDs in order. Parent is -1 or another job ID in an acyclic forest. Inputs are immutable."""
    pending = set(range(len(parents)))
    result: list[int] = []
    while pending:
        job = min(i for i in pending if parents[i] not in pending)
        result.append(job)
        pending.remove(job)
    return result
