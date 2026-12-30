import tracemalloc
from dataclasses import replace
from decimal import ROUND_UP, Context, Decimal, DefaultContext, Inexact, Rounded, localcontext
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from swarmlab.adapters import kernel_bench as kb
from swarmlab.adapters import turn_endpoint as endpoint


def test_plain_float_subclass_predictor() -> None:
    class Score(float):
        pass

    rows, _ = endpoint.synthetic_examples()
    scores = {r.feature_digest_sha256: Score(r.label) for r in rows}
    report = endpoint.probe_predictor(
        rows, lambda batch: [scores[r.feature_digest_sha256] for r in batch]
    )
    assert report["verdict"] == "NO_SHORTCUT_FOUND"
    assert report["metrics"] is not None


def test_kernel_revalidates_copied_tasks_before_hashing(tmp_path: Path) -> None:
    task = kb.list_kernel_tasks()[0]
    for bad in (
        task.model_copy(update={"shapes": task.shapes * 12}),
        task.model_copy(update={"atol": True}),
        task.model_copy(update={"starter_source": "é" * (kb._LIMIT // 2 + 1)}),
        task.model_copy(update={"required_tags": ("cpu",) * 33}),
    ):
        with pytest.raises(ValueError):
            kb.build_kernel_pack_lock((bad,))
        assert kb.verify_kernel_submission(bad, tmp_path).audit_flags == ("invalid_configuration",)
    assert kb.build_kernel_pack_lock((task,)).task_digests[0][0] == task.task_id


def test_kernel_strict_dimensions_and_receipts() -> None:
    assert kb.KernelShapeSpec(rows=256, width=512).rows == 256
    with pytest.raises(ValueError):
        kb.KernelShapeSpec.model_validate({"rows": True, "width": 2})
    with pytest.raises(ValueError):
        kb.KernelBenchResult(verdict="fail", audit_flags=("",))
    with pytest.raises(ValueError):
        kb.KernelBenchResult(verdict="fail", audit_flags=("x",) * 17)


def test_probe_stops_at_first_surplus_score() -> None:
    rows, _ = endpoint.synthetic_examples()
    consumed: list[int] = []

    def surplus(batch: tuple[endpoint.Example, ...]) -> Any:
        for i in range(len(batch) + 10):
            consumed.append(i)
            yield i % 2

    report = endpoint.probe_predictor(rows, surplus)
    assert report["verdict"] == "REFUSED"
    assert len(consumed) == len(rows) + 1


@pytest.mark.parametrize(
    "value",
    [1e-6, 2.0**-1074, float.fromhex("0x1.fffffffffffffp-1022")],
)
def test_probe_accepts_exact_binary64_decimals(value: float) -> None:
    rows, _ = endpoint.synthetic_examples()
    scores = {r.feature_digest_sha256: Decimal(value if r.label else 0) for r in rows}
    report = endpoint.probe_predictor(
        rows, lambda batch: [scores[r.feature_digest_sha256] for r in batch]
    )
    assert report["verdict"] == "NO_SHORTCUT_FOUND"
    assert report["metrics"] is not None


@pytest.mark.parametrize(
    "bad",
    [
        Decimal("0." + "1" + "0" * 768),
        Decimal("0e-1075"),
        Decimal("0e65"),
        Decimal("1e-401"),
        Decimal("1e-999999"),
        Decimal("NaN"),
        Decimal("Infinity"),
        Fraction(1, 2**2048),
        True,
    ],
)
def test_probe_refuses_excessive_or_invalid_numbers(bad: object) -> None:
    rows, _ = endpoint.synthetic_examples()
    report = endpoint.probe_predictor(rows, lambda batch: [bad] * len(batch))
    assert report["findings"][0]["code"] == "invalid_output"
    assert report["metrics"] is None


@pytest.mark.parametrize(
    "digits",
    ["1" * 769, "5" + "0" * 768, "0" * 9 + "5" + "0" * 768],
    ids=["nonzero", "trailing_zeros", "leading_and_trailing_zeros"],
)
def test_decimal_digit_limit_counts_trailing_zeros(digits: str) -> None:
    with pytest.raises(ValueError, match="too many decimal digits"):
        endpoint._exact_score(Decimal("0." + digits))


def test_decimal_limits_that_still_pass() -> None:
    assert endpoint._exact_score(Decimal("0.5" + "0" * 767)) == Fraction(1, 2)
    assert endpoint._exact_score(Decimal("1." + "0" * 767)) == 1
    for zero in ("0e-1074", "0e64", "-0"):
        assert endpoint._exact_score(Decimal(zero)) == 0
    for value in (5e-324, float.fromhex("0x1.fffffffffffffp-1022"), 0.1, 1.0):
        assert endpoint._exact_score(Decimal(value)) == Fraction(value)


def test_long_decimal_is_refused_without_a_digit_tuple() -> None:
    value = Decimal("0." + "1" * 1_000_000)
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="too many decimal digits"):
            endpoint._exact_score(value)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 2_000_000  # a tuple of the digits alone takes 8 MB


def test_score_bit_limit_is_checked_per_score() -> None:
    top = 2**2048 - 1
    assert endpoint._exact_score(Fraction(1, top)) == Fraction(1, top)
    assert endpoint._exact_score(Fraction(top - 1, top)) == Fraction(top - 1, top)
    for bad in (
        Fraction(1, top + 1),
        Fraction(top + 1),
        top + 1,
        Decimal("0." + "1" * 768),  # within the digit limit, but 10**768 is not
    ):
        with pytest.raises(ValueError, match="too many bits"):
            endpoint._exact_score(bad)


@pytest.mark.parametrize(
    "bad",
    [Fraction(1, 2**2048), Fraction(2**2048), 2**2048, Decimal("0.5" + "0" * 768)],
    ids=["denominator", "numerator", "int", "decimal"],
)
def test_lazy_predictor_stops_at_first_oversized_score(bad: object) -> None:
    rows, _ = endpoint.synthetic_examples()
    consumed: list[int] = []

    def lazy(batch: tuple[endpoint.Example, ...]) -> Any:
        for i in range(len(batch)):
            consumed.append(i)
            yield bad if i == 2 else i % 2

    report = endpoint.probe_predictor(rows, lazy)
    assert report["verdict"] == "REFUSED"
    assert [f["code"] for f in report["findings"]] == ["invalid_output"]
    assert consumed == [0, 1, 2]


def test_exact_scores_ignore_the_ambient_context(monkeypatch: pytest.MonkeyPatch) -> None:
    good = Decimal(float.fromhex("0x1.fffffffffffffp-1022"))
    padded = Decimal("0.5" + "0" * 767)
    long = Decimal("0.5" + "0" * 768)
    strict = Context(prec=1, rounding=ROUND_UP, Emin=0, Emax=0, clamp=1, traps=[Inexact, Rounded])
    loose = Context(prec=5000, traps=[])
    for name in ("prec", "Emin", "Emax", "clamp"):
        monkeypatch.setattr(DefaultContext, name, getattr(strict, name))
    monkeypatch.setitem(DefaultContext.traps, Inexact, True)
    for ambient in (strict, loose):
        with localcontext(ambient) as active:
            assert endpoint._exact_score(good) == Fraction(good)
            assert endpoint._exact_score(padded) == Fraction(1, 2)
            with pytest.raises(ValueError, match="too many decimal digits"):
                endpoint._exact_score(long)
            assert not any(active.flags.values())


def test_metric_bounds_and_invalid_probe_rows() -> None:
    scores = [Fraction(1, 2**1500), Fraction(1, 3**950), Fraction(1, 5**650)]
    with pytest.raises(ValueError, match="scale"):
        endpoint.compute_metrics([0, 1, 1], scores)
    with pytest.raises(ValueError):
        endpoint.compute_metrics([False, 1], [Fraction(0), Fraction(1)])
    rows, _ = endpoint.synthetic_examples()
    with pytest.raises(ValueError):
        endpoint.probe_predictor([replace(rows[0], example_id="a" * 129)], endpoint.always_end)
