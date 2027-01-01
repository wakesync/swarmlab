"""The growth check absorbs jitter but still rejects quadratic work."""

from __future__ import annotations

import gc
import math
import time
from collections.abc import Callable, Iterator

import pytest

from cpu_scaling import assert_scales, best_cpu


class Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.calls = 0

    def costing(self, *seconds: float) -> Callable[[], None]:
        """A check that takes each time in turn and then keeps the last one."""
        costs: Iterator[float] = iter(seconds)
        last = seconds[-1]

        def check() -> None:
            self.calls += 1
            self.now += next(costs, last)

        return check


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    fake = Clock()
    monkeypatch.setattr(time, "thread_time", lambda: fake.now)
    return fake


def test_clean_linear_run_takes_one_round(clock: Clock) -> None:
    assert math.isclose(assert_scales(clock.costing(1.0), clock.costing(5.0), ratio=12), 5.0)
    assert clock.calls == 6


def test_a_whole_noisy_round_is_sampled_again(clock: Clock) -> None:
    # The failure seen in CI: every sample of the large input was slow, 12.1x against 12x.
    large = clock.costing(12.1, 12.1, 12.1, 5.0)
    assert math.isclose(assert_scales(clock.costing(1.0), large, ratio=12), 5.0)


def test_quadratic_growth_fails_at_once(clock: Clock) -> None:
    with pytest.raises(AssertionError, match="grows too fast"):
        assert_scales(clock.costing(1.0), clock.costing(25.0), ratio=12)
    assert clock.calls == 6


def test_steady_near_miss_fails_after_every_round(clock: Clock) -> None:
    with pytest.raises(AssertionError, match="grows too fast"):
        assert_scales(clock.costing(1.0), clock.costing(12.1), ratio=12)
    assert clock.calls == 18


def test_slow_small_samples_do_not_excuse_growth(clock: Clock) -> None:
    small = clock.costing(9.0, 9.0, 1.0)
    with pytest.raises(AssertionError, match="grows too fast"):
        assert_scales(small, clock.costing(25.0), ratio=12)


def test_floor_ignores_timer_resolution(clock: Clock) -> None:
    assert_scales(clock.costing(0.0), clock.costing(0.01), ratio=12, floor=0.024)


def test_quadratic_work_is_rejected_and_linear_work_is_not(clock: Clock) -> None:
    # The clock counts visited items, so the result does not depend on the host.
    def scan(n: int) -> None:
        clock.now += n

    def rescan(n: int) -> None:
        for i in range(n):
            scan(i)

    assert_scales(lambda: scan(400), lambda: scan(3200), ratio=24)
    with pytest.raises(AssertionError, match="grows too fast"):
        assert_scales(lambda: rescan(400), lambda: rescan(3200), ratio=24)


def test_both_minima_survive_noisy_later_rounds(clock: Clock) -> None:
    # Resetting small would allow a pass; resetting large would fail early.
    small = clock.costing(1.0, 1.0, 1.0, 3.0)
    large = clock.costing(13.0, 13.0, 13.0, 25.0)
    with pytest.raises(AssertionError, match=r"1\.0000s -> 13\.0000s, limit 12\.0000s"):
        assert_scales(small, large, ratio=12)
    assert clock.calls == 18


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("raises", [True, False])
def test_best_cpu_restores_gc(enabled: bool, raises: bool) -> None:
    def check() -> None:
        assert not gc.isenabled()
        if raises:
            raise RuntimeError("check failed")

    original = gc.isenabled()
    try:
        (gc.enable if enabled else gc.disable)()
        if raises:
            with pytest.raises(RuntimeError, match="check failed"):
                best_cpu(check)
        else:
            best_cpu(check)
        assert gc.isenabled() is enabled
    finally:
        (gc.enable if original else gc.disable)()


def test_large_sample_avoids_automatic_collections(clock: Clock) -> None:
    def large() -> None:
        before = gc.get_stats()
        containers = [[i] for i in range(150_000)]
        assert gc.get_stats() == before
        assert len(containers) == 150_000
        clock.now += 5.0

    assert_scales(clock.costing(1.0), large, ratio=12)
