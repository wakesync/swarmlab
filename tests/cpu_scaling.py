"""Growth checks on CPU time that tolerate a noisy shared runner."""

from __future__ import annotations

import gc
import time
from collections.abc import Callable

SAMPLES = 3
ROUNDS = 3


def best_cpu(check: Callable[[], object], samples: int = SAMPLES) -> float:
    """Fastest CPU time of this thread. Noise only ever adds time."""
    best = float("inf")
    # Only the large input may trigger a gen-2 sweep of unrelated prior-test objects.
    was_enabled = gc.isenabled()
    if was_enabled:
        gc.disable()
    try:
        for _ in range(samples):
            start = time.thread_time()
            check()
            best = min(best, time.thread_time() - start)
    finally:
        if was_enabled:
            gc.enable()
    return best


def assert_scales(
    small: Callable[[], object],
    large: Callable[[], object],
    *,
    ratio: float,
    floor: float = 0.0,
    label: object = "",
) -> float:
    """Require ``large`` to cost less than ``max(floor, ratio * small)``. Returns its CPU time.

    A near miss is sampled again. Both minima are kept across rounds, so more samples move
    the ratio towards the true one and a slow ``small`` sample cannot excuse a slow ``large``.
    A result over twice the limit is not jitter and fails at once.
    """
    best_small = best_large = limit = float("inf")
    for _ in range(ROUNDS):
        # Interleaved, so that a slow phase of the host hits both sizes.
        for _ in range(SAMPLES):
            best_small = min(best_small, best_cpu(small, 1))
            best_large = min(best_large, best_cpu(large, 1))
        limit = max(floor, ratio * best_small)
        if best_large < limit:
            return best_large
        if best_large > 2 * limit:
            break
    raise AssertionError(
        f"{label} grows too fast: {best_small:.4f}s -> {best_large:.4f}s, limit {limit:.4f}s"
    )
