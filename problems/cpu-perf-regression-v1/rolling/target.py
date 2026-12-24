def solve(samples: tuple[int, ...]) -> list[int]:
    """Trailing 256-sample sums, including partial windows. Inputs are immutable."""
    return [sum(samples[max(0, i - 255) : i + 1]) for i in range(len(samples))]
