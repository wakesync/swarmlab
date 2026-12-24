def solve(
    n: int,
    a_entries: tuple[tuple[int, int, int], ...],
    b_entries: tuple[tuple[int, int, int], ...],
    queries: tuple[tuple[int, int], ...],
) -> list[int]:
    """Compute (A @ B)[r, c] for each (r, c) query on n x n integer matrices; duplicate (row, col) entries sum. Inputs are immutable."""
    _ = n
    out: list[int] = []
    for qr, qc in queries:
        row_a: dict[int, int] = {}
        for r, k, v in a_entries:
            if r == qr:
                row_a[k] = row_a.get(k, 0) + v
        col_b: dict[int, int] = {}
        for k, c, v in b_entries:
            if c == qc:
                col_b[k] = col_b.get(k, 0) + v
        total = 0
        for k, va in row_a.items():
            vb = col_b.get(k, 0)
            if vb:
                total += va * vb
        out.append(total)
    return out
