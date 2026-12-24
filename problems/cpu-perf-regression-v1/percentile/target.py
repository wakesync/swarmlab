def solve(samples: tuple[int, ...]) -> list[int]:
    """Trailing 128-sample upper medians, including partial windows. Inputs are immutable."""
    result: list[int] = []
    for i in range(len(samples)):
        window = sorted(samples[max(0, i - 127) : i + 1])
        result.append(window[len(window) // 2])
    return result
