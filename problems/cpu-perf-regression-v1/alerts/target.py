def solve(times: tuple[int, ...]) -> list[int]:
    """For each sorted timestamp count prior events in the last 60 seconds inclusive. Inputs are immutable."""
    return [sum(t >= now - 60 for t in times[:i]) for i, now in enumerate(times)]
