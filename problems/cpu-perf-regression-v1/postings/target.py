def solve(left: tuple[int, ...], right: tuple[int, ...]) -> list[int]:
    """Filter left document IDs by right membership, preserving duplicates and order. Inputs are immutable."""
    return [x for x in left if x in right]
