def solve(rows: tuple[tuple[int, int], ...], accounts: tuple[int, ...]) -> list[int]:
    """Sum signed cents per requested account from (account,cents) rows. Inputs are immutable."""
    return [sum(v for k, v in rows if k == key) for key in accounts]
