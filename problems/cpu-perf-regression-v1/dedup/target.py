def solve(keys: tuple[int, ...]) -> list[int]:
    """Keep only the last occurrence of each message ID in original order. Inputs are immutable."""
    return [k for i, k in enumerate(keys) if k not in keys[i + 1 :]]
