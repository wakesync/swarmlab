def solve(events: tuple[int, ...]) -> list[int]:
    """Report total frequency of each event in input order. Inputs are immutable."""
    return [events.count(key) for key in events]
