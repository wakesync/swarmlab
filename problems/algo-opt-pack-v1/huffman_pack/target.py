def solve(batches: tuple[tuple[int, ...], ...]) -> list[int]:
    """For each frequency batch (ignoring zeros), return minimum Huffman total encoded bits (0 if <= 1 positive symbol). Inputs are immutable."""
    out: list[int] = []
    for batch in batches:
        weights = [w for w in batch if w > 0]
        if len(weights) <= 1:
            out.append(0)
            continue
        total_bits = 0
        while len(weights) > 1:
            min1_idx = 0
            for i in range(1, len(weights)):
                if weights[i] < weights[min1_idx]:
                    min1_idx = i
            w1 = weights.pop(min1_idx)
            min2_idx = 0
            for i in range(1, len(weights)):
                if weights[i] < weights[min2_idx]:
                    min2_idx = i
            w2 = weights.pop(min2_idx)
            merged = w1 + w2
            total_bits += merged
            weights.append(merged)
        out.append(total_bits)
    return out
