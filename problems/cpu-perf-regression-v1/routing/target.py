def solve(rules: tuple[str, ...], paths: tuple[str, ...]) -> list[int]:
    """Longest matching string prefix length per path, -1 if none. Inputs are immutable."""
    return [max((len(x) for x in rules if path.startswith(x)), default=-1) for path in paths]
