"""Offline pool concurrency audit. Every log here is synthetic: no real sample is in the repo."""

import json
import os
import random
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from runpy import run_path
from typing import Any, cast

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

import swarmlab.telemetry.pool_concurrency_audit as mod
from swarmlab.telemetry.pool_concurrency_audit import (
    LIMITS_JSON,
    REPORT_JSON,
    REPORT_MARKDOWN,
    Refused,
    Settings,
    audit,
    concurrency_steps,
    peak_levels,
    publish,
    render_json,
    render_markdown,
)

ROOT = Path(__file__).resolve().parents[1]
main = cast(
    Callable[[list[str]], int],
    run_path(str(ROOT / "scripts" / "analyze_pool_concurrency.py"))["main"],
)
type Row = dict[str, Any]
T0 = 1_700_000_000


# The sample rows supplied with the lane specification. They are synthetic.
SAMPLE = b"""\
{"ts": 1798150001.425, "backend": "pool-anthropic", "id": 101, "http": 200, "paid_nusd": 1, "latency_ms": 4820, "inflight": 14, "limit": 24, "reservation_nusd": 0, "served_model": "claude-opus-5-6", "provider_model": "claude-opus-5-6", "rights_class": "closed_frontier_quarantined", "provider_model_verified": true, "has_reasoning": false, "reasoning_chars": 0, "routed_target": "pool-anthropic", "prompt_tokens": 18240, "completion_tokens": 642, "cache_read": 15100, "cache_write": 3100, "equiv_cost_usd": 0.03152}
{"ts": 1798150004.112, "backend": "pool-openai", "id": 102, "http": 200, "paid_nusd": 1, "latency_ms": 3190, "inflight": 12, "limit": 16, "reservation_nusd": 0, "served_model": "gpt-6.3-astra", "provider_model": "gpt-6.3-astra", "rights_class": "closed_frontier_quarantined", "provider_model_verified": true, "has_reasoning": true, "reasoning_chars": 412, "routed_target": "pool-openai", "prompt_tokens": 12400, "completion_tokens": 890, "cache_read": 9600, "cache_write": 0, "equiv_cost_usd": 0.02984}
{"ts": 1798150006.889, "backend": "pool-anthropic", "id": 103, "http": 503, "paid_nusd": 0, "latency_ms": 1120, "inflight": 24, "limit": 24, "reservation_nusd": 0}
{"ts": 1798150008.004, "backend": "oss-qwen", "id": 104, "http": 200, "paid_nusd": 0, "latency_ms": 2410, "inflight": 8, "limit": 32, "reservation_nusd": 0, "served_model": "Qwen/Qwen3-235B-A22B-Instruct-2507", "provider_model": "Qwen/Qwen3-235B-A22B-Instruct-2507", "rights_class": "open_weight_oss", "provider_model_verified": true, "has_reasoning": false, "reasoning_chars": 0, "prompt_tokens": 9200, "completion_tokens": 510, "cache_read": 0, "cache_write": 0, "equiv_cost_usd": 0.0}
"""


def event(start: float = T0, **changes: object) -> Row:
    """A row of the sample shape that starts at ``start``. ``encode`` adds the ``id``."""
    latency = changes.get("latency_ms", 1000)
    row: Row = dict(
        ts=start + (latency / 1000 if isinstance(latency, int | float) else 0),
        latency_ms=latency,
        backend="pool-anthropic",
        http=200,
        paid_nusd=1,
        reservation_nusd=0,
        served_model="model-a",
        prompt_tokens=100,
        completion_tokens=20,
        cache_read=75,
        cache_write=0,
        equiv_cost_usd=0.01,
    )
    return {**row, **changes}


def encode(*rows: Row) -> bytes:
    return b"".join(json.dumps({"id": n, **r}).encode() + b"\n" for n, r in enumerate(rows))


def waves(level: int, count: int, bad: int = 0, at: int = T0, **changes: object) -> list[Row]:
    """``count`` waves of ``level`` requests that all start together. ``bad`` of them get 503."""
    changes = {"inflight": level, "limit": 1024, **changes}
    rows = [event(at + 2 * w, **changes) for w in range(count) for _ in range(level)]
    for row in rows[:bad]:
        row["http"] = 503
    return rows


def late(level: int, count: int, bad: int = 0, at: int = T0) -> list[Row]:
    """Waves in which the last ten requests run half a second longer than the others."""
    rows = waves(level, count, bad=bad, at=at)
    for n, row in enumerate(rows):
        if n % level >= level - 10:
            row.update(ts=row["ts"] + 0.5, latency_ms=1500, inflight=10)
    return rows


def settings(**changes: Any) -> Settings:
    return Settings(**changes)


def run(rows: list[Row], **changes: Any) -> Row:
    return audit(encode(*rows), settings(**changes))


def only(report: Row) -> Row:
    (provider,) = report["providers"]
    return provider


def cap(rows: list[Row], **changes: Any) -> int | None:
    return only(run(rows, **changes))["recommendation"]["cap"]


def sol_example() -> list[Row]:
    """0% at 16, 8% at 24 and 28% at 32: 0/400, 48/600 and 224/800."""
    return [
        *waves(16, 25),
        *waves(24, 25, bad=48, at=T0 + 1000),
        *waves(32, 25, bad=224, at=T0 + 2000),
    ]


# Knees and recommendations


@pytest.mark.parametrize(
    ("threshold", "expected"),
    [("0", 16), ("0.05", 16), ("0.0799", 16), ("0.08", 24), ("0.1", 24), ("0.28", 32)],
)
def test_sol_example_depends_on_the_threshold(threshold: str, expected: int) -> None:
    provider = only(run(sol_example(), threshold=Fraction(threshold)))
    assert [b["error_rate"] for b in provider["buckets"]] == [0, 0.08, 0.28]
    assert [b["http_503"] for b in provider["buckets"]] == [0, 48, 224]
    result = provider["recommendation"]
    assert result["cap"] == expected
    assert result["knee_levels"] == {16: [24, 24], 24: [32, 32], 32: None}[expected]
    if expected != 32:
        assert result["first_stop"]["padded_to_minimum"] is False


def test_sample_rows() -> None:
    report = audit(SAMPLE, settings(strict=True))
    assert report["input"]["unknown_fields"] == 0
    assert report["settings"]["ts_marks"] == "end"
    oss, anthropic, openai = report["providers"]
    assert [p["limit_key"] for p in (oss, anthropic, openai)] == ["oss-qwen", "anthropic", "openai"]
    assert anthropic["span_seconds"] == round(4.820 + 6.889 - 1.425, 3)
    assert anthropic["busy_seconds"] == 4.82 + 1.12
    assert anthropic["tokens"]["requests_used"] == 1  # The 503 has no token fields.
    assert anthropic["tokens"]["requests_without_counts"] == 0
    assert anthropic["tokens"]["cache_hit_ratio"] == round(15100 / 18240, 6)
    assert anthropic["tokens"]["cache_write_tokens"] == 3100
    count = anthropic["router_count"]
    assert (count["highest_inflight"], count["highest_limit"]) == (24, 24)
    # Each request is alone in this log, while the router counted 14 and 24.
    assert (count["difference_lowest"], count["difference_highest"]) == (13, 23)
    assert report["recommended_pool_limits"] == {}
    assert len(report["omitted_from_limits"]) == 3


def test_backends_are_measured_separately() -> None:
    rows = sol_example() + waves(8, 20, backend="pool-openai") + waves(4, 1, backend="oss-qwen3")
    report = run(rows)
    caps = {p["backend"]: p["recommendation"]["cap"] for p in report["providers"]}
    assert caps == {"pool-anthropic": 16, "pool-openai": 8, "oss-qwen3": None}
    assert report["recommended_pool_limits"] == {"anthropic": 16, "openai": 8}
    assert report["omitted_from_limits"] == [
        {
            "backend": "oss-qwen3",
            "limit_key": "oss-qwen3",
            "reason": "too few confirmed successes for a cap",
        },
    ]


def test_minimum_count_is_exact_and_sparse_high_levels_are_ignored() -> None:
    assert cap(waves(10, 10)) == 10
    assert cap(waves(10, 10)[1:]) is None
    # One wave of 64 is clean, but 64 requests do not support a cap of 64.
    assert cap(waves(10, 10) + waves(64, 1, at=T0 + 500)) == 10


def test_cap_is_the_supported_level_inside_a_wide_bucket() -> None:
    # Levels 17 and 24 share a bucket. One wave at 24 is not enough evidence for 24.
    rows = waves(17, 20) + waves(24, 1, at=T0 + 500)
    provider = only(run(rows))
    assert [(b["lowest"], b["highest"]) for b in provider["buckets"]] == [(17, 24)]
    assert provider["recommendation"]["cap"] == 17
    # With enough clean requests at 24, the higher level of the bucket is supported.
    assert cap(waves(17, 20) + waves(24, 5, at=T0 + 500)) == 24
    # Enough requests at 24, but all of them fail. The bucket average is only 3.4%.
    rows = waves(17, 200) + waves(24, 5, bad=120, at=T0 + 5000)
    bucket = only(run(rows))["buckets"][0]
    assert bucket["error_rate"] == round(120 / 3520, 6)
    assert bucket["worst_exact_level_verdict"] == "over_threshold"
    assert cap(rows) == 17


def test_the_minimum_is_exact_at_one_level_of_a_bucket() -> None:
    for judged, expected in ((3, 17), (4, 24)):
        mixed = waves(24, 1, at=T0 + 900)
        for row in mixed[judged:]:
            row["http"] = 400
        assert cap(waves(17, 20) + waves(24, 4, at=T0 + 500) + mixed) == expected


def test_clean_traffic_higher_up_never_clears_a_level() -> None:
    result = only(run(waves(20, 5, bad=100) + waves(24, 80, at=T0 + 500)))["recommendation"]
    assert (result["cap"], result["knee_levels"]) == (None, [20, 20])
    # 5 of 17 at the level itself, and 5 single failures far below a clean level.
    assert cap(waves(17, 1, bad=5) + waves(24, 4, at=T0 + 500)) is None
    assert cap(waves(1, 5, bad=5) + waves(8, 20, at=T0 + 500)) is None
    # Earlier good levels of the same bucket survive.
    assert cap(waves(18, 10) + waves(20, 5, bad=50, at=T0 + 500)) == 18


def test_a_sparse_failing_level_is_unresolved_and_not_a_knee() -> None:
    high = waves(32, 20, at=T0 + 900)
    knee = only(run(waves(8, 20) + waves(16, 3, bad=6, at=T0 + 500) + high))
    assert knee["recommendation"]["knee_levels"] == [16, 16]
    # 5 of 48 is over 5%, but 5 of 100 would not be.
    unresolved = only(run(waves(8, 20) + waves(16, 3, bad=5, at=T0 + 500) + high))
    result = unresolved["recommendation"]
    assert (result["cap"], result["knee_levels"], result["unresolved_level"]) == (8, None, 16)
    assert unresolved["buckets"][1]["worst_exact_level_verdict"] == "unresolved"
    assert "First unresolved level, not passed | 16" in render_markdown(
        run(waves(8, 20) + waves(16, 3, bad=5, at=T0 + 500) + high)
    )


def test_a_clean_level_above_the_knee_is_not_recommended() -> None:
    rows = waves(8, 20) + waves(16, 20, bad=200, at=T0 + 500) + waves(32, 20, at=T0 + 900)
    assert cap(rows) == 8
    first = only(run(rows[160:]))["recommendation"]
    assert (first["cap"], first["knee_observed"]) == (None, True)
    assert "below the first established knee" in first["reason"]


def test_evidence_and_buffer_are_shown() -> None:
    report = run(waves(16, 20, bad=2))
    result = only(report)["recommendation"]
    assert result["deciding_evidence"] == {
        "lowest_level": 16,
        "highest_level": 16,
        "supporting_successes": 318,
        "rate_requests": 320,
        "rate_errors": 2,
        "distinct_start_times": 20,
    }
    assert result["no_buffer"] is True
    assert "| Cap leaves no buffer | yes |" in render_markdown(report)
    assert only(run(sol_example()))["recommendation"]["no_buffer"] is False
    assert only(run(waves(16, 20), margin=1))["recommendation"]["no_buffer"] is False


@pytest.mark.parametrize(
    ("changes", "expected", "bounded"),
    [
        ({"margin": 3}, 13, None),
        ({"margin": 99}, 1, "min_cap"),
        ({"max_cap": 6}, 6, "max_cap"),
        ({"min_cap": 14, "margin": 3}, 14, "min_cap"),
        ({"min_cap": 17}, None, None),
    ],
)
def test_margin_and_bounds(changes: Row, expected: int | None, bounded: str | None) -> None:
    result = only(run(waves(16, 20), **changes))["recommendation"]
    assert (result["cap"], result["bounded_by"]) == (expected, bounded)


def test_caps_stay_in_the_range_of_the_limits_file() -> None:
    for backend, expected, bounded in (
        ("pool-openai", 256, "max_cap"),
        ("other", 256, "max_cap"),
        ("oss-qwen", 300, None),
    ):
        result = only(run(waves(300, 1, backend=backend)))["recommendation"]
        assert (result["cap"], result["bounded_by"]) == (expected, bounded)


def test_a_minimum_above_the_file_range_gives_no_cap() -> None:
    result = only(run(waves(400, 1), min_cap=300))["recommendation"]
    assert (result["cap"], result["highest_cap_allowed"]) == (None, 256)
    assert "configured minimum is above" in result["reason"]
    assert cap(waves(400, 1, backend="oss-x"), min_cap=300, margin=200) == 300
    assert "OSS backend logged under its bare name" in render_markdown(run([event()]))


def test_unconfirmed_levels_support_nothing() -> None:
    result = only(run(waves(40, 10, limit=24, inflight=24)))
    assert result["requests_with_unconfirmed_level"] == 400
    assert result["recommendation"]["cap"] is None
    assert "too few confirmed successes" in result["recommendation"]["reason"]
    assert cap(waves(16, 20, limit=0)) is None
    assert cap(waves(1, 200, limit=0)) is None
    assert cap(waves(16, 20, inflight=None)) is None
    assert cap(waves(16, 20, limit=None)) is None
    # One wave with a matching inflight does not confirm the other twenty.
    assert cap(waves(16, 20, inflight=3) + waves(16, 1, at=T0 + 500)) is None
    # inflight includes the finishing request, so even one less is a contradiction.
    assert cap(waves(16, 20, inflight=15)) is None
    assert cap(waves(1, 200, inflight=0)) is None
    # Requests outside the log raise inflight, but not the cap.
    assert cap(waves(16, 20, inflight=60)) == 16


def test_a_changed_limit_does_not_move_failures() -> None:
    low = waves(8, 250)
    failed = waves(24, 5, bad=100, at=T0 + 1000, limit=8, inflight=24)
    clean = waves(24, 5, at=T0 + 2000, limit=24)
    result = only(run(low + failed + clean))["recommendation"]
    # The limit says 8 and the log says 24, so they may have run anywhere between.
    stop = result["first_stop"]
    assert (result["cap"], stop["level"], stop["code"]) == (8, 9, "misplaced_failures")
    # The failures may have run at 8. With less traffic there, that would be over 5%.
    assert cap(waves(8, 100) + failed + clean) is None
    # The same when the router counted far fewer than the log suggests.
    failed = waves(24, 5, bad=100, at=T0 + 1000, inflight=8)
    assert cap(waves(8, 250) + failed) == 8
    assert cap(waves(8, 100) + failed) is None
    # Clean but unconfirmed traffic does not dilute 20 failures in 48 requests.
    unclear = waves(24, 40, at=T0 + 1000, limit=8)
    assert cap(low + unclear + waves(24, 2, bad=20, at=T0 + 2000)) == 8


def test_a_level_above_the_limit_at_the_start_is_unconfirmed() -> None:
    # The limit is raised while each wave runs, so the row itself shows the new limit.
    rows: list[Row] = []
    for n in range(20):
        # Two requests end together, and the lower of their limits counts.
        rows += waves(2, 1, at=T0 + 10 * n, limit=4)
        rows[-1]["limit"] = 8
        rows += waves(8, 1, at=T0 + 10 * n + 5, limit=8)
    assert only(run(rows))["requests_with_unconfirmed_level"] == 160
    assert cap(waves(8, 20, limit=8)) == 8


def test_peak_load_is_checked_too() -> None:
    """100 failures start alone, and seven successes join each one 0.1 s later."""
    rows = waves(1, 2000)
    for n in range(100):
        at = T0 + 10_000 + 2 * n
        rows.append(event(at, latency_ms=900, http=503, inflight=8, limit=99))
        rows += [event(at + 0.1, inflight=7, limit=99) for _ in range(7)]
    report = run(rows)
    result = only(report)["recommendation"]
    assert (result["cap"], result["peak_view_level"], result["peak_view_disagrees"]) == (7, 1, True)
    assert "| Peak view disagrees with the cap | yes |" in render_markdown(report)
    assert only(run(waves(8, 20)))["recommendation"]["peak_view_disagrees"] is False


def test_contradicted_successes_do_not_dilute_a_failing_level() -> None:
    """160 successes start at 8 and end at 16, while the router counted 8."""
    rows = waves(8, 33, bad=5)
    rows += [event(row["ts"] - 0.5, http=400, inflight=8, limit=1024) for row in rows[13 * 8 :]]
    rows += waves(8, 1, bad=8, at=T0 + 500)
    provider = only(run(rows))
    assert provider["requests_with_unconfirmed_level"] == 160
    result = provider["recommendation"]
    assert (result["cap"], result["knee_levels"]) == (None, [8, 8])
    stop = result["first_stop"]
    assert (stop["certain_successes"], stop["direct_failures"]) == (99, 13)


def test_successes_from_an_incomplete_log_do_not_dilute_a_failing_level() -> None:
    """The router counted 20 while the log shows 8, so these did not run at 8."""
    rows = waves(8, 14, bad=12)
    assert cap(rows) is None
    assert cap(rows + waves(8, 50, at=T0 + 500, inflight=20)) is None
    # Failures with missing neighbours may have run at any level up to the router's.
    rows = waves(8, 125) + waves(4, 3, bad=12, at=T0 + 500, inflight=20)
    result = only(run(rows))["recommendation"]
    assert (result["cap"], result["first_stop"]["level"]) == (None, 4)
    # 12 of 412 are acceptable at 4, but nothing shows that they did not run at 5 or above.
    rows = waves(4, 100) + waves(8, 40, at=T0 + 500)
    rows += waves(4, 3, bad=12, at=T0 + 900, inflight=20)
    result = only(run(rows))["recommendation"]
    assert (result["cap"], result["first_stop"]["level"]) == (4, 5)


@pytest.mark.parametrize("clean_at_4", [0, 1, 25])
def test_misplaced_failures_count_at_levels_without_other_requests(clean_at_4: int) -> None:
    rows = waves(4, clean_at_4) + waves(8, 40, at=T0 + 500)
    rows += waves(12, 1, bad=12, at=T0 + 900, inflight=4)
    result = only(run(rows))["recommendation"]
    assert (result["cap"], result["knee_levels"], result["unresolved_level"]) == (None, None, 4)
    stop = result["first_stop"]
    assert (stop["code"], stop["misplaced_failures"]) == ("misplaced_failures", 12)
    assert (stop["direct_failures"], stop["certain_successes"]) == (0, 4 * clean_at_4)
    # A figure of 0 cannot be a level, so the failures count from 1 upwards.
    rows = waves(8, 40) + waves(12, 1, bad=12, at=T0 + 900, inflight=0)
    assert only(run(rows))["recommendation"]["unresolved_level"] == 1


def test_requests_from_beyond_the_stop_support_nothing_below_it() -> None:
    rows = waves(4, 15) + waves(8, 1, bad=8, at=T0 + 500)
    beyond = waves(12, 15, at=T0 + 900)
    for n, row in enumerate(beyond):
        if n % 12 >= 8:
            row.update(ts=row["ts"] + 0.5, latency_ms=1500, inflight=4)
    assert cap(rows + beyond) is None


def test_failures_do_not_fill_the_minimum() -> None:
    assert cap(waves(5, 19) + waves(5, 1, bad=1, at=T0 + 500)) is None  # 99 successes
    assert cap(waves(5, 20) + waves(5, 1, bad=1, at=T0 + 500)) == 5
    # Nor do they lift the 1% rule: 2 of 199 lines are unusable, with or without a failure.
    lost = [event(latency_ms=None) for _ in range(2)]
    rows = waves(1, 197)
    assert (cap(rows + lost), cap(rows + lost + waves(1, 1, bad=1, at=T0 + 900))) == (None, None)
    assert cap(rows + waves(1, 1, at=T0 + 900) + lost) == 1


def test_a_failed_row_cannot_raise_the_known_limit() -> None:
    rows: list[Row] = []
    for n in range(20):
        rows += [*waves(1, 1, at=T0 + 10 * n, limit=4), *waves(8, 1, at=T0 + 10 * n + 6)]
    assert cap(rows) is None
    failed = [event(T0 + 10 * n + 3, http=503, inflight=1, limit=64) for n in range(20)]
    assert (
        only(run(rows + failed, threshold=Fraction(1, 2)))["requests_with_unconfirmed_level"] == 160
    )


def test_a_failed_row_can_lower_the_known_limit() -> None:
    rows: list[Row] = []
    for n in range(20):
        rows.append(event(T0 + 10 * n, http=503, inflight=1, limit=4))
        rows += waves(8, 1, at=T0 + 10 * n + 5, limit=8)
    assert only(run(rows))["requests_with_unconfirmed_level"] == 160


def test_the_known_limit_includes_a_completion_at_the_start_and_skips_missing_limits() -> None:
    # The solo request ends when the first wave starts. Its limit of 0 holds for that wave.
    solo = event(T0 - 1, inflight=1, limit=0)
    rows = waves(10, 10)
    assert (cap(rows), cap([solo, *rows])) == (10, None)
    # A completion without a limit does not end the bound, and one with a limit does.
    solo = event(T0 - 9, inflight=1, limit=0)
    for limit, expected in ((None, None), (64, 10)):
        assert cap([solo, event(T0 - 5, inflight=1, limit=limit), *rows]) == expected


def test_inflight_lowers_the_floor_only_below_the_level_at_the_end() -> None:
    """The failure starts at 20 and ends at 10. An inflight of 10 agrees, 9 does not."""
    for inflight, misplaced in ((10, None), (9, 9)):
        rows = late(20, 1)
        rows[-1].update(http=503, inflight=inflight)
        stop = only(run(rows, threshold=Fraction(1, 10)))["recommendation"]["first_stop"]
        assert (stop and stop["level"]) == misplaced


@pytest.mark.parametrize(("width", "damaged"), [(20, 5), (100, 1)])
def test_a_few_damaged_rows_can_remove_a_cap(width: int, damaged: int) -> None:
    """The figures that the docstring, the notes and the script give to operators."""
    lines = encode(*waves(width, 12_000 // width)).splitlines(keepends=True)
    for broken, expected in ((damaged - 1, width), (damaged, None)):
        for wave in range(broken):
            lines[wave * width] = b"?\n"
        result = only(audit(b"".join(lines), settings()))["recommendation"]
        assert result["cap"] == expected
    assert result["first_stop"]["level"] == width - 1


def test_an_overlapping_failure_is_part_of_the_load() -> None:
    """Sol's 8% at 24 with the failures spread out. Without them the same log shows 22.

    So a rule by which no failure ever raises a cap would have to give up one of the two.
    """
    rows = waves(24, 25)
    for n, row in enumerate(rows[:-24]):
        if n % 24 < 2:
            row["http"] = 503
    clean = [{**row, "inflight": 22} for row in waves(22, 25)]
    assert (cap(rows, threshold=Fraction(1, 10)), cap(clean)) == (24, 22)


def _span(row: Row) -> tuple[int, int]:
    """Start and end in microseconds. A request without a duration is the last one before ts."""
    end = round(row["ts"] * 10**6)
    return end - (row["latency_ms"] * 1000 or 1), end


def _reference(
    rows: list[Row], lost: int, minimum: int, threshold: Fraction
) -> tuple[int | None, int | None]:
    """The module docstring's definition, one level at a time, sharing no code with it."""
    calls = [(*_span(r), r["http"], r["limit"]) for r in rows]

    def failed(http: int) -> bool:
        return http not in (200, 404)

    def running(time: int) -> int:
        return sum(start <= time < end for start, end, *_ in calls)

    def known_limit(before: int) -> int | None:
        known: int | None = None
        for time in sorted({end for _, end, *_ in calls if end <= before}):
            here = [(http, limit) for _, end, http, limit in calls if end == time]
            given = [limit for _, limit in here if limit is not None]
            if not given:
                continue
            if known is None or any(not failed(h) for h, limit in here if limit is not None):
                known = min(given)
            else:
                known = min(known, *given)
        return known

    started: set[int] = set()
    successes: list[tuple[int, bool, bool, int]] = []  # level, confirmed, certain, supports
    failures: list[tuple[int, int, int]] = []  # level, lowest and highest possible level
    for row, (start, end, http, limit) in zip(rows, calls, strict=True):
        level, at_end, inflight = running(start), running(end - 1), row["inflight"]
        started.add(level)
        figures = [f for f in (limit, known_limit(start)) if f is not None]
        if inflight is not None and inflight < at_end:
            figures.append(inflight)
        gap = 0 if inflight is None else max(0, inflight - at_end)
        if failed(http):
            failures.append((level, max(1, min([level, *figures])), level + gap))
        elif http == 200:
            if limit is None or inflight is None:
                successes.append((level, False, False, 0))
                continue
            sure = bool(inflight >= at_end and level <= min(figures))
            successes.append((level, sure, sure and gap == 0, min(level, inflight)))

    def over(errors: int, total: int) -> bool:
        return errors > threshold * total

    def counts(level: int) -> tuple[int, int, int, int]:
        s = sum(at == level for at, *_ in successes)
        g = sum(at == level and certain for at, _, certain, _ in successes)
        d = sum(at == level for at, *_ in failures)
        m = sum(low <= level <= high for _, low, high in failures) - d
        return s, g, d, m

    stop: int | None = None
    for level in range(1, max([1, *started, *(high for *_, high in failures)]) + 1):
        s, g, d, m = counts(level)
        rule_1, rule_2 = over(d, g + d), over(d + m, g + d + m)
        rule_3 = s + d + m + lost >= minimum and over(d + m + lost, g + d + m + lost)
        if rule_1 or rule_2 or rule_3:
            stop = level
            break
    for candidate in range(max(started), 0, -1):
        origins = [
            level
            for level, sure, _, supports in successes
            if sure and supports >= candidate and (stop is None or level < stop)
        ]
        if len(origins) < minimum:
            continue
        for level in started & set(range(candidate, min(origins) + 1)):
            _, g, d, m = counts(level)
            if over(d + m + lost, g + d + m + lost):
                break
        else:
            return candidate, stop
    return None, stop


@st.composite
def _messy_logs(draw: st.DrawFn) -> list[Row]:
    """Waves with late joiners, contradicting inflight, changed limits and failures."""
    rows: list[Row] = []
    for n in range(draw(st.integers(1, 6))):
        for _ in range(draw(st.integers(1, 5))):
            rows.append(
                event(
                    T0 + 20 * n + draw(st.sampled_from([0, 0, 0, 0.5])),
                    latency_ms=draw(st.sampled_from([1000, 1000, 500, 2000, 0])),
                    http=draw(st.sampled_from([200, 200, 200, 200, 200, 503, 404])),
                    limit=draw(st.sampled_from([64] * 6 + [4, 3, 2, 1, 0, None])),
                )
            )
    spans = [_span(r) for r in rows]
    for row, (_, end) in zip(rows, spans, strict=True):
        true = sum(a < end <= b for a, b in spans)
        row["inflight"] = max(0, true + draw(st.sampled_from([0, 0, 0, 0, 0, 0, -2, -1, 1, 3])))
        if draw(st.integers(0, 19)) == 0:
            row["inflight"] = None
    return rows


@given(
    _messy_logs(),
    st.integers(0, 2),
    st.integers(1, 6),
    st.sampled_from([Fraction(0), Fraction(1, 5), Fraction(1, 3)]),
    st.data(),
)
def test_the_decision_matches_the_rule_and_lost_or_isolated_failures_never_raise_it(
    rows: list[Row], lost: int, minimum: int, threshold: Fraction, data: st.DataObject
) -> None:
    options: Row = {"min_requests": minimum, "threshold": threshold}

    def decide(log: list[Row], missing: int) -> tuple[int | None, int | None]:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(mod, "MAX_DAMAGED", Fraction(1))  # A few lost rows are more than 1%.
            lines = [event(http=503, latency_ms=None) for _ in range(missing)]
            result = only(run(log + lines, **options))["recommendation"]
        assert (result["cap"] or 0) == (result["supported_level"] or 0)
        return result["supported_level"], (result["first_stop"] or {"level": None})["level"]

    before = decide(rows, lost)
    assert before == _reference(rows, lost, minimum, threshold)
    more_lost = lost + data.draw(st.integers(1, 6))
    after = decide(rows, more_lost)
    assert after == _reference(rows, more_lost, minimum, threshold)
    assert (after[0] or 0) <= (before[0] or 0)
    # New failures between or after the waves, which overlap no request that was there before.
    at = T0 + 20 * data.draw(st.integers(0, 6)) + 10
    failure = st.builds(
        event,
        st.just(at),
        http=st.sampled_from([429, 503, 500]),
        inflight=st.integers(0, 8),
        limit=st.sampled_from([64, 6, 3, 2, 1, 0, None]),
    )
    more = rows + data.draw(st.lists(failure, min_size=1, max_size=4))
    after = decide(more, lost)
    assert after == _reference(more, lost, minimum, threshold)
    assert (after[0] or 0) <= (before[0] or 0)


def _pairs_that_end_at_two(level: int, count: int, at: int, successes: int = 2) -> list[Row]:
    """Waves of ``level`` in which two run on for a second. Only ``successes`` of them are 200."""
    rows = waves(level, count, at=at, http=400)
    for n, row in enumerate(rows):
        if n % level < 2:
            row.update(ts=row["ts"] + 0.9, latency_ms=1900, inflight=2)
            if n % level < successes:
                row["http"] = 200
    return rows


LOST = event(http=503, latency_ms=None)
ISOLATED = event(T0 + 400, http=503, inflight=1, limit=2)


def test_an_isolated_failure_cannot_move_the_lost_row_check() -> None:
    """The failure lowers the known limit to 2, so successes at 3 lose their confirmation."""
    rows = waves(1, 40)
    rows += _pairs_that_end_at_two(3, 1, T0 + 500) + _pairs_that_end_at_two(4, 50, T0 + 600)
    before = only(run([*rows, LOST]))["recommendation"]
    rejected = before["rejected_candidate"]
    assert (before["cap"], rejected["candidate_level"], rejected["tested_level"]) == (1, 2, 3)
    assert cap([*rows, ISOLATED, LOST]) == 1
    assert cap(rows) == 2


def test_an_isolated_failure_cannot_move_the_check_between_two_start_levels() -> None:
    """Level 3 has 40 clean successes that support 1 only. Level 4 has one that supports 2."""
    rows = waves(1, 40)
    three = waves(3, 40, at=T0 + 100, http=400)
    for row in three[::3]:
        row.update(http=200, ts=row["ts"] + 0.9, latency_ms=1900, inflight=1)
    rows += three + _pairs_that_end_at_two(4, 1, T0 + 500, successes=1)
    rows += _pairs_that_end_at_two(5, 50, T0 + 600)
    assert cap([*rows, LOST]) == 1
    assert cap([*rows, ISOLATED, LOST]) == 1


def test_an_isolated_failure_cannot_switch_off_the_full_sample_check() -> None:
    """Level 2 has 94 successes, so six lost rows complete the 100. Then one pair is unconfirmed."""
    rows = waves(1, 200) + waves(2, 47, at=T0 + 500) + waves(8, 100, at=T0 + 700)
    lost = [LOST] * 6
    isolated = event(T0 + 450, http=503, inflight=1, limit=1)
    for log in ([*rows, *lost], [*rows, isolated, *lost]):
        result = only(run(log))["recommendation"]
        assert result["cap"] == 1
        assert (result["first_stop"]["level"], result["first_stop"]["code"]) == (2, "lost_failures")


def test_lost_failures_are_tested_where_every_success_is_unconfirmed() -> None:
    rows = waves(2, 1, inflight=1) + _pairs_that_end_at_two(4, 50, T0 + 600)
    assert cap(rows) == 2
    result = only(run([*rows, LOST]))["recommendation"]
    assert result["cap"] is None
    assert (result["rejected_candidate"]["tested_level"], result["first_stop"]) == (2, None)
    assert result["rejected_candidate"]["observed_requests"] == 2
    assert result["rejected_candidate"]["certain_successes"] == 0


def test_lost_failures_are_tested_where_only_client_errors_started() -> None:
    rows = waves(3, 1, http=400) + _pairs_that_end_at_two(4, 50, T0 + 600)
    assert cap(rows) == 2
    result = only(run([*rows, LOST]))["recommendation"]
    assert (result["cap"], result["rejected_candidate"]["tested_level"]) == (None, 3)


def test_the_highest_rejected_candidate_is_reported() -> None:
    rows = waves(1, 1) + _pairs_that_end_at_two(3, 1, T0 + 500)
    rows += _pairs_that_end_at_two(4, 50, T0 + 600)
    result = only(run([*rows, LOST]))["recommendation"]
    assert (result["cap"], result["rejected_candidate"]["candidate_level"]) == (None, 2)


def test_misplaced_failures_count_towards_the_sample_of_the_lost_row_check() -> None:
    """95 successes at 5, four failures that may have run there and two lost rows make 101."""
    rows = waves(5, 19) + waves(8, 1, bad=4, at=T0 + 500, inflight=5)
    stop = only(run([*rows, LOST, LOST]))["recommendation"]["first_stop"]
    assert (stop["level"], stop["code"]) == (5, "lost_failures")
    assert (stop["failures_compared"], stop["compared_with"]) == (6, 101)


def test_no_level_above_the_log_is_tested() -> None:
    result = only(run(waves(1, 3000) + [LOST] * 100))["recommendation"]
    assert result["first_stop"] is None


@pytest.mark.parametrize(("lost", "expected"), [(99, 10), (100, None)])
def test_lost_failures_alone_can_fill_a_level_without_requests(
    lost: int, expected: int | None
) -> None:
    result = only(run(waves(10, 1000) + [LOST] * lost))["recommendation"]
    assert result["cap"] == expected
    if expected is None:
        stop = result["first_stop"]
        assert (stop["level"], stop["code"], stop["observed_requests"]) == (1, "lost_failures", 0)
        assert (stop["failures_compared"], stop["compared_with"]) == (100, 100)


def test_a_steady_clean_log_gives_a_cap() -> None:
    # One request starts every 125 ms and takes a second, so eight are running.
    rows = [event(T0 + n / 8, inflight=min(400 - n, 8), limit=24) for n in range(400)]
    assert cap(rows) == 8
    # A cut-off success at the end of a live log does not take it away.
    data = encode(*rows)
    assert only(audit(data[:-20], settings(threshold=Fraction(0))))["recommendation"]["cap"] == 8


def test_inflight_is_compared_just_before_the_end() -> None:
    # Three requests that end one second apart, so 3, 2 and 1 are running.
    ends = [(1000, 3), (2000, 2), (3000, 1)]
    for shift in (0, -1, 5):
        rows = [event(latency_ms=ms, inflight=n + shift, limit=2) for ms, n in ends]
        count = only(run([*rows, event(T0 + 3)]))["router_count"]
        assert (count["requests_compared"], count["difference_median"]) == (3, shift)
        assert count["fraction_different"] == (shift != 0)
        assert count["inflight_disagrees"] == (shift != 0)
        assert count["requests_with_inflight_above_limit"] == {0: 1, -1: 0, 5: 3}[shift]
    empty = only(run([event()]))["router_count"]
    assert (empty["requests_compared"], empty["difference_median"]) == (0, None)
    assert empty["inflight_disagrees"] is False
    skewed = [
        event(latency_ms=ms, inflight=n + d) for (ms, n), d in zip(ends, (0, 1, 9), strict=True)
    ]
    count = only(run(skewed))["router_count"]
    assert [count[f"difference_{k}"] for k in ("lowest", "median", "highest")] == [0, 1, 9]
    alone = [event(T0 + 5 * n, inflight=1 + d) for n, d in enumerate((0, 0, 4, 7, 9))]
    assert only(run(alone))["router_count"]["difference_median"] == 4


@pytest.mark.parametrize("inflight", [0, 3, 60, None])
def test_inflight_of_a_direct_paid_row_is_never_used(inflight: int | None) -> None:
    """Direct rows are written after the gate is released and show the pool's load."""
    direct: Row = {"backend": "anthropic", "inflight": inflight}
    report = run(waves(16, 20, **direct))
    provider = only(report)
    assert provider["recommendation"]["cap"] == 16
    assert provider["requests_with_unconfirmed_level"] == 0
    count = provider["router_count"]
    assert (count["inflight_applies"], count["inflight_disagrees"]) == (False, False)
    assert (count["requests_compared"], count["highest_inflight"]) == (0, None)
    # Failures at 24 are not blamed on level 8 because the pool was quiet, and they still count.
    rows = waves(8, 100, **direct) + waves(24, 5, bad=100, at=T0 + 1000, **direct)
    assert only(run(rows))["recommendation"]["knee_levels"] == [24, 24]
    assert cap(rows) == 8
    assert only(run(waves(16, 20, backend="oss-qwen", inflight=60)))["router_count"][
        "inflight_disagrees"
    ]


def test_status_classes() -> None:
    rows = waves(10, 20)
    for row, http in zip(
        rows, [429] * 3 + [503] * 2 + [529] + [500, 408, 0] + [400] * 10, strict=False
    ):
        row["http"] = http
    bucket = only(run(rows))["buckets"][0]
    assert [bucket[f"http_{c}"] for c in (429, 503, 529)] == [3, 2, 1]
    assert (bucket["other_failures"], bucket["client_errors"], bucket["judged"]) == (3, 10, 190)
    assert bucket["successes"] == 181
    assert bucket["throttle_rate"] == round(6 / 187, 6)
    assert bucket["error_rate"] == round(9 / 190, 6)
    # Client errors are no evidence of capacity, so they cannot fill the minimum count.
    assert cap(waves(10, 20, http=400)) is None


@given(
    st.lists(
        st.tuples(st.integers(0, 40), st.integers(0, 9), st.sampled_from([200, 429, 500, 404])),
        min_size=1,
        max_size=60,
    ),
    st.integers(1, 10),
    st.sampled_from([Fraction(0), Fraction(1, 10), Fraction(1, 2)]),
)
def test_cap_never_exceeds_supported_evidence(
    raw: list[tuple[int, int, int]], minimum: int, threshold: Fraction
) -> None:
    rows = [event(T0 + s, latency_ms=1000 * d, http=h, inflight=99, limit=99) for s, d, h in raw]
    result = cap(rows, min_requests=minimum, threshold=threshold)
    if result is not None:
        intervals = [_span(row) for row in rows]
        at_or_above = [
            h
            for (start, _), (_, _, h) in zip(intervals, raw, strict=True)
            if h != 404 and sum(a <= start < b for a, b in intervals) >= result
        ]
        assert len(at_or_above) >= minimum


# Concurrency


@given(st.lists(st.tuples(st.integers(0, 30), st.integers(1, 12)), min_size=1, max_size=40))
def test_sweep_matches_brute_force(raw: list[tuple[int, int]]) -> None:
    intervals = [(start, start + length) for start, length in raw]
    steps = concurrency_steps(intervals)
    assert [t for t, _ in steps] == sorted({t for t, _ in steps})
    assert steps[-1][1] == 0
    for time in range(45):
        expected = sum(a <= time < b for a, b in intervals)
        assert next((n for t, n in reversed(steps) if t <= time), 0) == expected


@given(st.lists(st.tuples(st.integers(0, 30), st.integers(1, 12)), min_size=1, max_size=40))
@example([(21, 1), (21, 1), (9, 12)])
def test_peaks_match_brute_force(raw: list[tuple[int, int]]) -> None:
    intervals = [(start, start + length) for start, length in raw]
    steps = concurrency_steps(intervals)
    levels = [sum(a <= t < b for a, b in intervals) for t in range(45)]
    expected = [max(levels[a:b]) for a, b in intervals]
    assert peak_levels(steps, intervals) == expected


def test_ts_is_the_end_of_a_request() -> None:
    # The ends coincide, the starts do not.
    rows = [event(ts=T0 + 10, latency_ms=1000 * n) for n in range(1, 5)]
    report = run(rows)
    buckets = only(report)["buckets"]
    assert [(b["lowest"], b["highest"]) for b in buckets] == [(1, 1), (2, 2), (3, 4)]
    assert report["settings"]["ts_marks"] == "end"


def test_back_to_back_requests_do_not_overlap() -> None:
    provider = only(run([event(T0 + n) for n in range(5)]))
    assert provider["peak_concurrency"] == 1
    assert provider["span_seconds"] == provider["busy_seconds"] == 5


@pytest.mark.parametrize("latency", [0, 0.0004, 0.001])
def test_a_request_without_a_duration_ends_at_its_completion(latency: float) -> None:
    """Each long request starts when a short one completes, so one is running at a time."""
    direct: Row = {"backend": "anthropic", "limit": 2}
    rows: list[Row] = []
    for i in range(50):
        rows.append(event(ts=T0 + 2 * i + 1, latency_ms=latency, **direct))
        rows.append(event(ts=T0 + 2 * i + 2, latency_ms=1000, **direct))
    provider = only(run(rows))
    assert provider["peak_concurrency"] == 1
    assert provider["recommendation"]["cap"] == 1
    # The report keeps the latency of the log, not the microsecond that the request occupies.
    assert provider["all_latency_ms"]["p50"] == round(latency, 3)


@pytest.mark.slow
def test_large_log() -> None:
    """60,000 overlapping requests. A pairwise comparison would need 3.6 billion steps."""
    rng = random.Random(1)
    rows = [event(T0 + rng.random() * 6000, latency_ms=rng.randrange(9000)) for _ in range(60_000)]
    provider = only(run(rows))
    assert sum(b["requests"] for b in provider["buckets"]) == 60_000
    assert 43 < provider["mean_concurrency_busy"] < 47


# Latency, cache and throughput


def test_latency_percentiles_and_failures_apart() -> None:
    rows = [event(T0 + 100 * n, latency_ms=n) for n in range(1, 101)]
    rows += [event(T0 + 20_000 + n, latency_ms=0, http=429) for n in range(100)]
    provider = only(run(rows))
    assert provider["success_latency_ms"] == {"requests": 100, "p50": 50, "p95": 95, "p99": 99}
    assert provider["all_latency_ms"] == {"requests": 200, "p50": 0, "p95": 90, "p99": 98}


def test_percentiles_round_the_rank_up() -> None:
    rows = [event(T0 + 10 * n, latency_ms=n) for n in (1, 2, 3)]
    assert only(run(rows))["all_latency_ms"] == {"requests": 3, "p50": 2, "p95": 3, "p99": 3}


def test_cache_ratio_matches_the_status_fixture() -> None:
    """/status in tests/test_portfolio_daemon.py: 900,000 of 1,200,000 prompt tokens is 0.75."""
    row = event(prompt_tokens=1_200_000, cache_read=900_000, completion_tokens=180_000)
    tokens = only(run([row]))["tokens"]
    assert tokens["cache_hit_ratio"] == 0.75
    assert tokens["tokens_per_minute_busy"] == 1_380_000 * 60


def test_throughput_uses_wall_time_and_flags_bad_counts() -> None:
    rows = [
        # Two parallel requests of 10 s, a 40 s gap, then one of 10 s: 60 s span, 20 s busy.
        event(T0, latency_ms=10_000),
        event(T0, latency_ms=10_000, cache_read=None),
        event(T0 + 50, latency_ms=10_000, cache_read=101),
        event(T0 + 50, latency_ms=10_000, prompt_tokens=None),
        event(T0 + 50, latency_ms=10_000, http=503),
    ]
    provider = only(run(rows))
    assert (provider["span_seconds"], provider["busy_seconds"]) == (60, 20)
    assert provider["tokens"] == {
        "requests_used": 2,
        "requests_without_counts": 1,
        "requests_with_more_cache_reads_than_prompt": 1,
        "prompt_tokens": 200,
        "completion_tokens": 40,
        "cache_read_tokens": 75,
        "cache_write_tokens": 0,
        "cache_hit_requests_used": 1,
        "cache_hit_ratio": 0.75,
        "tokens_per_minute_of_span": 240.0,
        "tokens_per_minute_busy": 720.0,
        "completion_tokens_per_minute_busy": 120.0,
    }


def test_cache_reads_are_checked_without_a_completion_count() -> None:
    row = event(prompt_tokens=5, cache_read=9, cache_write=3, completion_tokens=None)
    tokens = only(run([row]))["tokens"]
    assert tokens["requests_with_more_cache_reads_than_prompt"] == 1
    assert (tokens["requests_without_counts"], tokens["requests_used"]) == (0, 0)
    assert tokens["cache_write_tokens"] is None  # Only rows in use are summed.


def test_missing_cache_counts_are_not_a_zero_ratio() -> None:
    tokens = only(run([event(cache_read=None)]))["tokens"]
    assert tokens["cache_hit_ratio"] is None
    assert tokens["cache_read_tokens"] is None


# Damaged input


BAD_LINES = [
    b"{",
    b"",
    b"[]",
    b"\xff\xfe",
    b'{"ts": NaN}',
    b'{"ts": 1, "ts": 2}',
    b"[" * 5000,
    b'{"ts": ' + b"9" * 5000 + b"}",
    encode(event()).replace(b"1700000001.0", b"1e999").strip(),
    encode(event(extra=10**30)).strip(),
    encode(event(extra=12321)).replace(b"12321", b"1e999").strip(),
    encode(event(http="200")).strip(),
    encode(event(http=True)).strip(),
    encode(event(ts=-1)).strip(),
    encode(event(limit=-1)).strip(),
    encode(event(inflight=1.5)).strip(),
    encode(event(backend="pool-")).strip(),
    encode(event(ts=T0 * 1000)).strip(),
    encode(event(latency_ms=None)).strip(),
    encode(event(latency_ms=-1)).strip(),
    encode(event(prompt_tokens=1.5)).strip(),
    encode(event(completion_tokens=-1)).strip(),
    encode(event(backend=None)).strip(),
    encode(event(backend="a\x1b[31m|b")).strip(),
]


@pytest.mark.parametrize("line", BAD_LINES)
def test_bad_line_is_refused_when_strict_and_counted_otherwise(line: bytes) -> None:
    good, after = encode(event(), event()).splitlines(keepends=True)
    with pytest.raises(Refused, match=r"^line 2: malformed$"):
        audit(good + line + b"\n" + after, settings(strict=True))
    report = audit(good + line + b"\n" + after, settings())
    counts = report["input"]
    assert counts["corrupt_lines"] + counts["invalid_rows"] == 1
    assert (counts["requests_used"], counts["truncated_last_line"]) == (2, False)


def test_truncated_last_line_is_reported_apart() -> None:
    data = encode(event(), event())
    counts = audit(data[:-30], settings())["input"]
    assert (counts["truncated_last_line"], counts["corrupt_lines"]) == (True, 0)
    assert (counts["lines"], counts["requests_used"]) == (2, 1)
    # A complete last line without a newline is fine, also in strict mode.
    assert audit(data[:-1], settings(strict=True))["input"]["requests_used"] == 2
    with pytest.raises(Refused, match="line 2: malformed"):
        audit(data[:-30], settings(strict=True))
    # Complete JSON of the wrong shape is not a cut-off line.
    counts = audit(encode(event()) + b"[]", settings())["input"]
    assert (counts["truncated_last_line"], counts["invalid_rows"]) == (False, 1)


def test_a_cut_off_line_is_lost_unless_its_status_is_200_or_an_unjudged_4xx() -> None:
    rows = waves(10, 11, bad=5)  # 5 of 110, and one more would be over 5%.
    assert cap(rows) == 10
    for http, expected in ((200, 10), (404, 10), (408, None), (429, None), (503, None)):
        line = encode(event(http=http)).split(b'"paid_nusd"')[0]
        result = only(audit(encode(*rows) + line, settings()))["recommendation"]
        assert result["cap"] == expected
        assert result["possibly_lost_failures"] == (expected is None)
        # The same for a complete row that cannot be used.
        assert cap([*rows, event(http=http, latency_ms=None)]) == expected
    # Without a status it may be a failure, and without a backend it may be anyone's.
    for line in (b'{"id": 1, "backend": "pool-anthropic", "http": 20', b'{"ts"'):
        assert only(audit(encode(*rows) + line, settings()))["recommendation"]["cap"] is None
    other = b'{"id": 1, "backend": "pool-openai", "http": 503, "x'
    assert only(audit(encode(*rows) + other, settings()))["recommendation"]["cap"] == 10
    with pytest.raises(Refused, match="private field"):
        audit(encode(*rows) + b'{"prompt": "PRIVATE", "x', settings())


def test_a_cut_off_line_is_read_up_to_its_last_comma() -> None:
    """Both lines show a complete backend and a 200. Only the first prefix can be closed."""
    rows = waves(10, 11, bad=5)
    start = b'{"backend":"pool-anthropic","http":200,"tail":'
    for ending, expected, lost in ((b"", 10, 0), (b"[1,", None, 1)):
        report = audit(encode(*rows) + start + ending, settings())
        result = only(report)["recommendation"]
        assert (result["cap"], result["possibly_lost_failures"]) == (expected, lost)
        assert report["input"]["truncated_last_line"] is True
    # The second one is lost for every backend, also for one that it does not name.
    other = encode(*waves(10, 11, bad=5, backend="pool-openai"))
    assert only(audit(other + start + b"[1,", settings()))["recommendation"]["cap"] is None


def test_skipped_rows_can_block_a_recommendation() -> None:
    """Failures without a latency would otherwise vanish and leave a clean 100%."""
    lost = [event(http=503, latency_ms=None) for _ in range(3)]
    other = waves(10, 20, backend="pool-openai")
    report = run(waves(10, 20) + lost + other)
    caps = {p["backend"]: p["recommendation"]["cap"] for p in report["providers"]}
    assert caps == {"pool-anthropic": None, "pool-openai": 10}
    assert cap(waves(10, 20) + lost[:2]) == 10
    # Lines that name no backend may belong to any backend.
    damaged = audit(encode(*waves(10, 20)) + b"{\n" * 3, settings())
    assert only(damaged)["recommendation"]["cap"] is None


def test_lost_failures_are_not_diluted_by_other_levels() -> None:
    rows = waves(1, 1000) + waves(10, 10, at=T0 + 5000)
    lost = [event(http=503, latency_ms=None) for _ in range(10)]
    result = only(run(rows + lost))["recommendation"]
    assert (result["cap"], result["possibly_lost_failures"]) == (1, 10)
    # Known successes only count towards the 1%.
    assert cap(rows + [event(latency_ms=None) for _ in range(10)]) == 10
    # Five of 110 fail at 10, and a sixth is lost.
    result = only(run(waves(10, 11, bad=5) + lost[:1]))["recommendation"]
    assert result["cap"] is None
    assert result["reason"] == "lost rows may be failures that would change the result"
    # Level 8 has 5 of 104, so the lost row matters below a clean level 10 as well.
    rows = waves(8, 13, bad=5) + waves(10, 30, at=T0 + 500)
    assert cap(rows) == 10
    assert cap(rows + lost[:1]) is None
    # A line that cannot be read may also be a failure of this backend.
    rows = waves(10, 11, bad=5)
    assert only(audit(encode(*rows) + b"{\n", settings()))["recommendation"]["cap"] is None


def test_lost_failures_count_at_sparse_deciding_levels() -> None:
    lost = [event(http=503, latency_ms=None)]
    # 90 requests at 10 need the 20 at 4, where a second failure would be 2 of 21.
    rows = waves(4, 5, bad=1) + waves(10, 9, at=T0 + 500)
    assert (cap(rows), cap(rows + lost)) == (4, None)
    # Nothing starts at 10, but 50 requests that started at 20 or 40 end there. Three of 60 fail
    # at 20, so a lost failure matters at the lowest level that supports 10.
    rows = late(20, 3, bad=3) + late(40, 2, at=T0 + 500)
    assert (cap(rows), cap(rows + lost)) == (10, None)
    # Without those three, one lost failure does not matter there.
    assert cap(late(20, 3) + late(40, 2, at=T0 + 500) + lost) == 10
    # Three of 30 fail at 10 itself, while all that support 10 started at 20 and are clean.
    rows = waves(10, 3, at=T0 + 500)
    for n, row in enumerate(rows):
        if n % 10 == 0:
            row["http"] = 503
        else:
            row.update(ts=row["ts"] + 0.5, latency_ms=1500, inflight=9)
    rows += late(20, 5)
    tenth = Fraction(1, 10)
    assert (cap(rows, threshold=tenth), cap(rows + lost, threshold=tenth)) == (10, None)


@pytest.mark.parametrize(
    ("waves_of_7", "failures", "expected"), [(14, 4, None), (14, 3, 16), (13, 4, 16)]
)
def test_lost_failures_can_complete_the_minimum(
    waves_of_7: int, failures: int, expected: int | None
) -> None:
    """98 requests and two lost ones are exactly 100, of which 6 or 5 may have failed.

    With 91 the level stays sparse, and the report says what that can hide.
    """
    rows = waves(7, waves_of_7, bad=failures) + waves(16, 20, at=T0 + 500)
    lost = [event(http=503, latency_ms=None) for _ in range(2)]
    assert cap(rows) == 16
    result = only(run(rows + lost))["recommendation"]
    assert result["cap"] == expected
    if expected is None:
        assert result["first_stop"] == {
            "level": 7,
            "code": "lost_failures",
            "reason": "lost rows may be failures that ran here",
            "certain_successes": 94,
            "direct_failures": 4,
            "misplaced_failures": 0,
            "possibly_lost_failures": 2,
            "minimum_sample": 100,
            "padded_to_minimum": False,
            "observed_requests": 98,
            "failures_compared": 6,
            "compared_with": 100,
        }
    assert "At other levels they can hide a failing rate." in render_markdown(run(rows + lost))


def test_a_lost_failure_counts_at_a_full_level_below_the_deciding_one() -> None:
    lost = [event(http=503, latency_ms=None)]
    rows = waves(4, 25, bad=5) + waves(8, 40, at=T0 + 500)
    assert (cap(rows), cap(rows + lost)) == (8, None)


def test_a_backend_with_only_invalid_rows_is_listed() -> None:
    report = run([event(latency_ms=None)])
    assert report["providers"] == []
    assert report["omitted_from_limits"][0]["reason"] == "no usable requests in the log"


def test_copied_rows_are_dropped_only_when_they_have_an_id() -> None:
    for name, first, second in (("id", 1, 2), ("request_id", "swr-1", "swr-2")):
        same = json.dumps({**event(), name: first}).encode() + b"\n"
        other = json.dumps({**event(), name: second}).encode() + b"\n"
        bare = json.dumps(event()).encode() + b"\n"
        report = audit(same + same + other + bare + bare, settings())
        assert report["input"]["duplicate_rows"] == 1
        assert only(report)["requests"] == 4


def test_rewritten_copies_do_not_add_support() -> None:
    rows = waves(8, 7)
    once = encode(*rows)
    again = b"".join(
        json.dumps({**json.loads(line), "ts": int(json.loads(line)["ts"])}, sort_keys=True).encode()
        + b"\n"
        for line in once.splitlines()
    )
    report = audit(once + again, settings())
    assert report["input"]["duplicate_rows"] == 56
    assert only(report)["recommendation"]["cap"] is None
    # One request ID with two different attempts is two rows.
    attempts = [event(request_id="swr-1", id=7, http=h) for h in (503, 200)]
    assert only(run(attempts))["requests"] == 2


@pytest.mark.parametrize(
    ("meta", "rewritten"),
    [
        ({"n": 2}, {"n": 2.0}),
        ([2], [2.0]),
        ({"n": [2]}, {"n": [2.0]}),
        ([{"n": [0, {"m": 2}]}], [{"n": [-0.0, {"m": 2.0}]}]),
    ],
)
def test_copies_with_rewritten_nested_numbers_do_not_add_support(
    meta: object, rewritten: object
) -> None:
    """Each copy overlaps its original, so 50 sequential requests would support a cap of 2."""
    direct: Row = {"backend": "anthropic", "limit": 2, "latency_ms": 1000}
    rows = [event(ts=T0 + 2 * i + 1, meta=meta, **direct) for i in range(50)]
    copies = [{**row, "meta": rewritten} for row in rows]
    report = audit(encode(*rows) + encode(*copies), settings())
    assert report["input"]["duplicate_rows"] == 50
    provider = only(report)
    assert (provider["requests"], provider["peak_concurrency"]) == (50, 1)
    assert provider["recommendation"]["cap"] is None


def test_different_nested_values_are_not_copies() -> None:
    values: list[object] = [1, True, 1.5, "1", None, [1], {"n": 1}]
    report = run([event(id=1, meta={"n": value}) for value in values])
    assert report["input"]["duplicate_rows"] == 0
    assert only(report)["requests"] == len(values)


@pytest.mark.parametrize("depth", [900, 5000, 30_000])
def test_deep_nesting_does_not_crash(depth: int) -> None:
    """The parser may accept more nesting than Python allows in recursive calls."""
    line = json.dumps({"id": 1, **event(), "meta": 0}).encode()
    deep = line.replace(b'"meta": 0', b'"meta": ' + b"[" * depth + b"2.0" + b"]" * depth)
    report = audit(encode(event()) + deep + b"\n", settings())
    assert report["input"]["requests_used"] + report["input"]["corrupt_lines"] == 2


def test_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    data = encode(event(), event(backend="b"))
    for name, value, text in (
        ("MAX_LINES", 1, "too many lines"),
        ("MAX_LINE_BYTES", 20, "line 1: too long"),
        ("MAX_BACKENDS", 1, "too many backends"),
        ("MAX_BYTES", 20, "too large"),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(mod, name, value)
            with pytest.raises(Refused, match=text):
                audit(data, settings())


# Privacy


@pytest.mark.parametrize(
    "name",
    [
        "prompt",
        "messages",
        "body",
        "request_body",
        "response",
        "responseText",
        "headers",
        "api_key",
        "apiKey",
        "APIKey",
        "x-api-key",
        "Authorization",
        "token",
        "access_token",
        "content",
        "completion",
        "input",
        "secret",
        "password",
        "cookie",
        "system_prompt",
        "reasoning",
        "thinking",
        "key1",
        "payload",
        "request_payload",
        "raw_request",
        "upstream_request",
        "conversation",
        "chat_history",
        "tool_calls",
        "toolCalls",
        "arguments",
        "request_args",
        "request_params",
        "access_token_count",
        "raw",
        "request_data",
        "auth",
        "api_key_count",
        "has_secret",
        "access_tokens",
        "x" * 129,
        "\uff50\uff52\uff4f\uff4d\uff50\uff54",  # "prompt" in full-width letters.
    ],
)
def test_private_fields_refuse_the_log_without_echo(name: str) -> None:
    extras: list[Row] = [{name: "PRIVATE"}, {"meta": [{"deep": {name: ["PRIVATE"]}}]}]
    for extra in extras:
        with pytest.raises(Refused) as caught:
            audit(encode(event(), event(**extra)), settings())
        assert str(caught.value) == "line 2: carries a private field"


@pytest.mark.parametrize(
    "name",
    [
        "response_status",
        "response_size",
        "prompt_tokens_cached",
        "time_to_first_token",
        "time_to_first_token_ms",
        "output_tokens_per_second",
        "payload_bytes",
        "token_count",
        "promptTokenCount",
        "response_time",
        "response_time_seconds",
        "response_time_s",
        "input_tokens_per_sec",
        "input_tokens_per_min",
        "tokens_per_minute",
        "output_tokens_per_minute",
        "prompt_minutes",
        "response_time_ns",
        "time_to_first_token_ns",
        "time_to_first_token_us",
        "tool_calls",
    ],
)
def test_measurements_must_be_numbers(name: str) -> None:
    assert run([event(**{name: 5}), event(meta=[{name: 0.5}])])["input"]["unknown_fields"] == 2
    extras: list[Row] = [{name: "PRIVATE"}, {"meta": [{name: "PRIVATE"}]}]
    for extra in extras:
        with pytest.raises(Refused, match="private field"):
            audit(encode(event(**extra)), settings())


def test_key_like_fields_are_refused_even_as_numbers() -> None:
    for name in (
        "api_key",
        "token",
        "auth",
        "access_token",
        "access_token_count",
        "api_key_id",
        "api_key_per_minute",
    ):
        with pytest.raises(Refused, match="private field"):
            audit(encode(event(meta=[{name: 1}])), settings())


def test_private_content_wins_over_a_damaged_number() -> None:
    with pytest.raises(Refused, match="private"):
        audit(encode(event(ts=-1, extra=10**30, prompt="PRIVATE")), settings())


@pytest.mark.parametrize("value", ["PRIVATE", ["PRIVATE"], {"a": 1}, True])
def test_a_count_field_cannot_carry_text(value: object) -> None:
    for name in ("prompt_tokens", "reasoning_chars", "has_reasoning"):
        if name != "has_reasoning" or value is not True:
            row = {**event(), name: value}
            with pytest.raises(Refused, match="private field"):
                audit(encode(row), settings())


def test_harmless_fields_are_counted_and_not_named() -> None:
    row = event(request_id="swr-SENTINEL", oddity="SENTINEL", total_tokens=5, cache_write_tokens=0)
    report = run([row])
    assert report["input"]["unknown_fields"] == 3
    for text in (render_json(report), render_markdown(report)):
        assert "SENTINEL" not in text and "oddity" not in text


def test_long_text_and_secret_backend_are_refused() -> None:
    with pytest.raises(Refused, match="long text"):
        audit(encode(event(note="x" * 600)), settings())
    fake = "sk" + "-ant-" + "api03-" + "A" * 40
    cases: list[Row] = [{}, {"latency_ms": None}]
    for changes in cases:
        with pytest.raises(Refused, match="private data") as caught:
            audit(encode(event(backend=fake, **changes)), settings())
        assert "AAAA" not in str(caught.value)


# Settings and output


@pytest.mark.parametrize(
    "changes",
    [
        {"threshold": Fraction(1)},
        {"threshold": Fraction(-1)},
        {"min_requests": 0},
        {"margin": -1},
        {"min_cap": 0},
        {"min_cap": 5, "max_cap": 4},
        {"max_cap": 1025},
        {"edges": ()},
        {"edges": (0, 4)},
        {"edges": (4, 4)},
    ],
)
def test_invalid_settings(changes: Row) -> None:
    with pytest.raises(ValueError):
        settings(**changes)


def test_direct_and_pooled_backends_are_not_merged() -> None:
    rows = waves(16, 20) + waves(4, 40, backend="anthropic") + waves(8, 20, backend="pool-openai")
    report = run(rows)
    caps = {p["backend"]: p["recommendation"]["cap"] for p in report["providers"]}
    assert caps == {"anthropic": 4, "pool-anthropic": 16, "pool-openai": 8}
    assert report["recommended_pool_limits"] == {"openai": 8}
    assert [r["backend"] for r in report["omitted_from_limits"]] == ["anthropic", "pool-anthropic"]
    text = "is left out: another backend in the log has the same limit key."
    assert render_markdown(report).count(text) == 2


def test_output_is_deterministic_and_says_what_it_cannot_show() -> None:
    first, second = (run(sol_example()) for _ in range(2))
    assert render_json(first) == render_json(second)
    text = render_markdown(first)
    assert text == render_markdown(second)
    assert "cannot show the cause" in text
    assert "| 24 to 24 | 600 | 552 | 0 | 48 | 0 | 0 | 0 | 0.08 | 0.08 |" in text
    assert text.isascii() and "\x1b" not in text


def test_publish_never_overwrites(tmp_path: Path) -> None:
    report = run(sol_example())
    out = tmp_path / "new" / "out"
    assert publish(out, report) == [REPORT_JSON, REPORT_MARKDOWN, LIMITS_JSON]
    assert json.loads((out / LIMITS_JSON).read_text()) == {"anthropic": 16}
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    publish(out, report)  # The same bytes again are not an overwrite.
    with pytest.raises(ValueError):
        publish(out, run(sol_example(), margin=1))
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


@pytest.mark.parametrize("name", [REPORT_JSON, REPORT_MARKDOWN, LIMITS_JSON])
def test_a_conflict_is_found_before_anything_is_written(name: str, tmp_path: Path) -> None:
    (tmp_path / name).write_text('{"openai": 100}')
    with pytest.raises(ValueError):
        publish(tmp_path, run(waves(8, 20)))
    assert [p.name for p in tmp_path.iterdir()] == [name]


def test_no_limits_file_without_an_entry(tmp_path: Path) -> None:
    report = run([event()])
    assert publish(tmp_path / "a", report) == [REPORT_JSON, REPORT_MARKDOWN]
    (tmp_path / LIMITS_JSON).write_text("{}")
    with pytest.raises(ValueError):
        publish(tmp_path, report)
    assert [p.name for p in tmp_path.iterdir() if p.is_file()] == [LIMITS_JSON]


# Command line


def cli(events: Path, out: Path, *extra: str) -> int:
    return main(["--events", str(events), "--out-dir", str(out), *extra])


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    log = tmp_path / "events.jsonl"
    log.write_bytes(encode(*sol_example()))
    assert cli(log, tmp_path / "a", "--threshold", "0.1") == 0
    assert json.loads((tmp_path / "a" / LIMITS_JSON).read_text()) == {"anthropic": 24}
    printed = capsys.readouterr().out
    assert "pool-anthropic: 24\n  empirical: 552 confirmed successes support it;\n" in printed
    assert "error rate at their levels: 48 errors in 600 requests" in printed
    assert cli(log, tmp_path / "a") == 4  # A different report is already there.
    assert cli(log, tmp_path / "b", "--min-requests", "5000") == 1
    capsys.readouterr()
    log.write_bytes(encode(*waves(8, 20, inflight=20), *waves(8, 20, backend="anthropic")))
    assert cli(log, tmp_path / "c") == 1
    printed = capsys.readouterr().out
    assert "warning: inflight differs from the rebuilt concurrency in 100.0% of" in printed
    assert "requests, by 12 (median)" in printed
    assert "anthropic: not in the limits file, another backend" in printed
    assert cli(log, tmp_path / "d", "--margin", "-1") == 2
    assert cli(log, tmp_path / "d", "--max-cap", "1025") == 2
    capsys.readouterr()
    log.write_bytes(encode(event(prompt="PRIVATE")))
    assert cli(log, tmp_path / "d") == 3
    captured = capsys.readouterr()
    assert captured.err == "log refused: line 1: carries a private field\n"
    assert captured.out == ""
    assert not (tmp_path / "d").exists()


def test_cli_explains_a_sparse_stop(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    log = tmp_path / "events.jsonl"
    rows = waves(3, 1, bad=1) + waves(8, 20, at=T0 + 500)
    log.write_bytes(encode(*rows, event(http=503, latency_ms=None)))
    assert cli(log, tmp_path / "out") == 1
    printed = capsys.readouterr().out
    assert "scan stopped at level 3: the failures that started here" in printed
    assert (
        "(sparse_failures)\n  3 judged requests started there; 1 failure of 3 counted\n" in printed
    )
    assert "not proof of overload" in printed
    assert "confirmed successes below any stop: 0, needed for a cap: 100" in printed
    assert "1 lost row may hide a failing rate at levels with few requests" in printed
    text = (tmp_path / "out" / REPORT_MARKDOWN).read_text()
    for line in (
        "| First established knee | n/a |",
        "| First unresolved level, not passed | 3 |",
        "| Stop: reason code | sparse_failures |",
        "| Stop: certain successes | 2 |",
        "| Stop: failures that started there | 1 |",
        "| Stop: judged requests that started there | 3 |",
        "| Stop: comparison | 3 judged requests started there; 1 failure of 3 counted |",
        "| Confirmed successes needed for a cap | 100 |",
        "| Confirmed successes below the stop | 0 |",
    ):
        assert line in text
    assert "no cap is not proof of overload" in text
    assert "Worst verdict at one exact level" in text


def _outputs(
    rows: list[Row], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> tuple[Row, str, str]:
    log = tmp_path / "events.jsonl"
    log.write_bytes(encode(*rows))
    cli(log, tmp_path / "out")
    text = (tmp_path / "out" / REPORT_MARKDOWN).read_text()
    result = only(json.loads((tmp_path / "out" / REPORT_JSON).read_text()))["recommendation"]
    return result, text, capsys.readouterr().out


def test_one_success_short_is_not_called_too_few_requests(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = [*waves(1, 99), event(T0 + 900, http=503, inflight=1, limit=64)]
    result, text, printed = _outputs(rows, tmp_path, capsys)
    assert result["reason"] == "too few confirmed successes for a cap"
    assert "| Confirmed successes below the stop | 99 |" in text
    assert "confirmed successes below any stop: 99, needed for a cap: 100" in printed


def test_cli_uses_the_singular_for_one_supporting_success(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log = tmp_path / "events.jsonl"
    log.write_bytes(encode(*waves(1, 1)))
    assert cli(log, tmp_path / "out", "--min-requests", "1") == 0
    assert "empirical: 1 confirmed success supports it;" in capsys.readouterr().out


def test_a_padded_knee_shows_what_was_observed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    result, text, printed = _outputs(waves(6, 1, bad=6), tmp_path, capsys)
    stop = result["first_stop"]
    assert (stop["code"], stop["observed_requests"], stop["compared_with"]) == ("knee", 6, 100)
    assert stop["padded_to_minimum"] is True
    line = "6 judged requests started there; 6 failures are too many even for 100 requests"
    assert line in text and line in printed


def test_support_without_a_rate_is_not_shown_as_no_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    result, text, printed = _outputs(waves(1, 100, inflight=2), tmp_path, capsys)
    evidence = result["deciding_evidence"]
    assert (result["cap"], evidence["supporting_successes"]) == (1, 100)
    assert evidence["rate_requests"] == 0
    assert "| Confirmed successes that support the level | 100 |" in text
    assert "| Requests in the error rate at those levels | n/a |" in text
    assert "error rate at their levels: n/a" in printed


def test_a_rejected_candidate_is_explained_apart_from_a_stop(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = _pairs_that_end_at_two(3, 1, T0) + _pairs_that_end_at_two(4, 50, T0 + 600)
    result, text, printed = _outputs([*rows, LOST], tmp_path, capsys)
    assert (result["cap"], result["first_stop"]) == (None, None)
    assert result["rejected_candidate"] == {
        "candidate_level": 2,
        "supporting_successes": 102,
        "tested_level": 3,
        "code": "lost_failures_at_candidate",
        "reason": "lost rows may be failures at a level that decides this candidate",
        "observed_requests": 2,
        "certain_successes": 2,
        "direct_failures": 0,
        "misplaced_failures": 0,
        "possibly_lost_failures": 1,
        "failures_compared": 1,
        "compared_with": 3,
    }
    assert "| Rejected candidate: tested level | 3 |" in text
    line = "2 judged requests started there; 1 possible failure of 3 counted"
    assert line in text and f"tested at level 3: {line}" in printed
    assert "scan stopped" not in printed


def test_cli_mentions_rounding_when_the_median_agrees(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log = tmp_path / "events.jsonl"
    log.write_bytes(encode(*waves(8, 20), *waves(8, 5, at=T0 + 500, inflight=9)))
    assert cli(log, tmp_path / "out") == 0
    printed = capsys.readouterr().out
    assert "note: inflight differs from the rebuilt concurrency in 20.0% of" in printed
    assert "or it is rounded" in printed


@pytest.mark.parametrize("extra", [["--threshold", "x\x1b[31m"], ["--margin", "x"], ["--x"]])
def test_cli_usage_errors_do_not_echo(
    extra: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as caught:
        cli(tmp_path / "log", tmp_path / "out", *extra)
    assert caught.value.code == 2
    assert capsys.readouterr().err == "invalid arguments; see --help\n"


def test_cli_refuses_unsafe_paths(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    real = tmp_path / "real"
    real.mkdir()
    log = real / "events.jsonl"
    log.write_bytes(encode(*sol_example()))
    (tmp_path / "link.jsonl").symlink_to(log)
    (tmp_path / "linkdir").symlink_to(real)
    os.mkfifo(tmp_path / "fifo")
    for path in ("link.jsonl", "linkdir/events.jsonl", "fifo", "real", "absent"):
        assert cli(tmp_path / path, tmp_path / "out") == 4
    assert cli(log, tmp_path / "linkdir") == 4
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / REPORT_JSON).symlink_to(tmp_path / "target")
    assert cli(log, tmp_path / "out") == 4
    assert not (tmp_path / "target").exists()
    assert [p.name for p in real.iterdir()] == ["events.jsonl"]
    assert str(tmp_path) not in capsys.readouterr().err


def test_read_is_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log = tmp_path / "events.jsonl"
    log.write_bytes(encode(event()))
    monkeypatch.setattr(mod, "MAX_BYTES", 10)
    with pytest.raises(ValueError, match="budget"):
        mod.read_log(log)
