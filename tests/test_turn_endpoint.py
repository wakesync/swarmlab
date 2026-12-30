"""Turn-endpoint scorer. All data here is synthetic; no Smart Turn row or audio is used.

The oracles below follow the textbook definitions (every pair, every threshold, every
assignment of labels) and share no code with the scorer.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import replace
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path
from typing import Any

import pytest

from swarmlab.adapters import turn_endpoint as t

type Row = dict[str, Any]
SCRIPT = Path(__file__).resolve().parents[1] / "scripts/score_turn_endpoint.py"


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def data(ended: int = 12, other: int = 12, split: str = "test") -> list[Row]:
    return [
        dict(
            example_id=f"{split}-{i}",
            split=split,
            label=int(i < ended),
            feature_digest_sha256=digest(f"{split}{i}"),
        )
        for i in range(ended + other)
    ]


def guesses(rows: list[Row], miss: int = 1) -> list[Row]:
    """A good ranking with distinct scores, except that ``miss`` ended rows score lowest."""
    out: list[Row] = []
    for i, r in enumerate(rows):
        base = 0.6 if r["label"] and i >= miss else 0.0 if r["label"] else 0.2
        out.append(dict(example_id=r["example_id"], score=base + (i + 1) / (4 * len(rows))))
    return out


def lines(rows: Sequence[object]) -> bytes:
    return "".join(json.dumps(r) + "\n" for r in rows).encode()


def judge(rows: list[Row], predictions: list[Row], **options: Any) -> Row:
    return t.score_raw(lines(rows), lines(predictions), **options)


def codes(report: Row) -> set[str]:
    return {f["code"] for f in report["findings"]}


def warned(report: Row) -> set[str]:
    """Warning codes, after checking that nobody can miss them: they stand next to the
    verdict in the JSON, above everything else in the Markdown, and on the command line."""
    messages = [w["message"] for w in report["warnings"]]
    assert list(report)[:3] == ["schema", "verdict", "warnings"]
    if "provenance" in report:  # a file report; the probe returns only a dictionary
        files = t.render(report)
        assert list(json.loads(files["score.json"]))[:3] == ["schema", "verdict", "warnings"]
        top = files["SCORE.md"].decode().split("This verdict covers")[0]
        first, *rest = t.summary(report).splitlines()
        assert first == report["verdict"] and len(rest) == len(messages)
        assert top.count("**WARNING**") == len(messages) and all(m in top for m in messages)
        assert all(m in line for m, line in zip(messages, rest, strict=True))
        assert (" with " in top.splitlines()[2]) == bool(messages)
    return {w["code"] for w in report["warnings"]}


# --- Metrics against direct enumeration --------------------------------------


def oracle(labels: Sequence[int], scores: Sequence[F]) -> Row:
    pos = [s for y, s in zip(labels, scores, strict=True) if y]
    neg = [s for y, s in zip(labels, scores, strict=True) if not y]
    auc = sum((F(a > b) + F(a == b) / 2 for a in pos for b in neg), F(0)) / (len(pos) * len(neg))
    ap, previous = F(0), F(0)
    options: list[tuple[F, F, F]] = []
    for cut in sorted(set(scores), reverse=True):
        tp, fp = sum(s >= cut for s in pos), sum(s >= cut for s in neg)
        recall = F(tp, len(pos))
        ap += (recall - previous) * F(tp, tp + fp)
        previous = recall
        if recall >= F(9, 10):
            options.append((F(fp, len(neg)), -cut, recall))
    fpr, minus_cut, tpr = min(options)
    return dict(
        auc=auc,
        ap=ap,
        fpr=fpr,
        cut=-minus_cut,
        tpr=tpr,
        brier=sum(((s - y) ** 2 for y, s in zip(labels, scores, strict=True)), F(0)) / len(labels),
        half=(
            sum(s >= F(1, 2) for s in pos),
            sum(s >= F(1, 2) for s in neg),
            sum(s < F(1, 2) for s in neg),
            sum(s < F(1, 2) for s in pos),
        ),
    )


def assert_matches_oracle(labels: Sequence[int], scores: Sequence[F]) -> None:
    got, want = t.compute_metrics(labels, scores), oracle(labels, scores)
    assert got.roc_auc == want["auc"]
    assert got.average_precision == want["ap"]
    assert got.brier == want["brier"]
    assert (got.fpr_at_floor, got.tpr_at_floor) == (want["fpr"], want["tpr"])
    assert got.floor_threshold == want["cut"]
    half = got.at_half
    assert (half.tp, half.fp, half.tn, half.fn) == want["half"]


LATE = (F("0.5"), F("0.500000000000000000000000000001"), F("0.499999999999999999999999999999"))


@pytest.mark.parametrize("levels", [(F(0), F(1, 2), F(1)), LATE, (F(1, 3), F(2, 7), F(2, 3))])
def test_metrics_equal_full_enumeration(levels: tuple[F, ...]) -> None:
    """All labelings and all score patterns, tied or not, for up to five rows."""
    checked = 0
    for n in range(2, 6):
        for labels in product((0, 1), repeat=n):
            if 0 < sum(labels) < n:
                for scores in product(levels, repeat=n):
                    assert_matches_oracle(labels, scores)
                    checked += 1
    assert checked == 2 * 9 + 6 * 27 + 14 * 81 + 30 * 243


def test_floor_on_larger_classes_equals_enumeration() -> None:
    """With ten or more ended rows the 0.90 floor allows misses, unlike in tiny sets."""
    for ended in (10, 11, 19, 20, 21):
        for seed in range(40):
            labels = [1] * ended + [0] * 12
            scores = [F(int(digest(f"{seed}-{i}")[:6], 16) % 15, 15) for i in range(len(labels))]
            assert_matches_oracle(labels, scores)


def test_late_decimals_from_bytes() -> None:
    """Scores that are equal as binary floats still rank."""
    rows = data()
    high, low = "0.50000000000000000000000002", "0.50000000000000000000000001"
    assert float(high) == float(low)
    raw = "".join(
        f'{{"example_id":"{r["example_id"]}","score":{high if r["label"] else low}}}\n'
        for r in rows
    )
    report = t.score_raw(lines(rows), raw.encode())
    assert report["verdict"] == "SCORED"
    assert report["metrics"]["roc_auc"] == dict(
        decimal="1.000000000000", rounding="exact", exact="1"
    )
    assert warned(report) == {"one_decision_at_half"}


def test_one_class_and_length_are_refused_by_the_metric_code() -> None:
    for labels in ([0, 0], [1, 1], []):
        with pytest.raises(ValueError):
            t.compute_metrics(labels, [F(1, 2)] * len(labels))
    with pytest.raises(ValueError):
        t.compute_metrics([0, 1], [F(1)])


@pytest.mark.parametrize(
    "scores",
    [
        [F(i, 10) for i in range(8)],
        [F(0), F(0), F(0), F(1, 2), F(1, 2), F(1), F(1), F(1)],
        [F(0)] * 7 + [F(1)],
        [F(1)] * 8,
    ],
)
def test_chance_rule_is_three_exact_standard_errors(scores: list[F]) -> None:
    """Take the spread from every assignment of labels, then compare the decision."""
    n = len(scores)
    for ended in range(1, n):
        labelings = [[int(i in c) for i in range(n)] for c in combinations(range(n), ended)]
        results = [t.compute_metrics(y, scores) for y in labelings]
        aucs = [r.roc_auc for r in results]
        assert sum(aucs) / len(aucs) == F(1, 2)
        spread = sum((a - F(1, 2)) ** 2 for a in aucs) / len(aucs)
        for r in results:
            excess = r.roc_auc - F(1, 2)
            assert r.above_chance == (excess > 0 and excess**2 >= 9 * spread)


@pytest.mark.parametrize(
    ("ended", "other", "tp", "fp"), [(10, 15, 5, 0), (28, 12, 14, 0), (15, 10, 15, 5)]
)
def test_chance_rule_at_its_exact_limit(ended: int, other: int, tp: int, fp: int) -> None:
    """For 0/1 scores z^2 = (n-1) phi^2. These sets give exactly 9, and one row less fails."""
    n, top = ended + other, tp + fp
    assert (tp * other - fp * ended) ** 2 * (n - 1) == 9 * ended * other * top * (n - top)
    rows = data(ended, other)
    marks = [int(i < tp or ended <= i < ended + fp) for i in range(n)]
    predictions = [
        dict(example_id=r["example_id"], score=m) for r, m in zip(rows, marks, strict=True)
    ]
    exact = judge(rows, predictions)
    assert exact["verdict"] == "SCORED" and not warned(exact)
    assert exact["metrics"]["chance_check"]["standard_errors_above_half"] == "3.000"
    predictions[0]["score"] = 0
    report = judge(rows, predictions)
    assert report["verdict"] == "SCORED" and warned(report) == {"ranking_not_above_chance"}
    shown = report["metrics"]["chance_check"]["standard_errors_above_half"]
    assert F(shown) < 3 and f" {shown} standard errors" in report["warnings"][0]["message"]


def test_diagnostic_never_rounds_up_to_the_limit() -> None:
    """2.9999 standard errors print as 2.999 beside the warning, in both directions."""
    m = t.compute_metrics([0, 1], [F(0), F(1)])
    for square, shown in ((F(9) - F(1, 10**9), "2.999"), (F(9), "3.000"), (F(0), "0.000")):
        assert (
            t._standard_errors(replace(m, z_squared=square))["standard_errors_above_half"] == shown
        )
    below = replace(m, z_squared=F(9) - F(1, 10**9), roc_auc=F(1, 4))
    assert t._standard_errors(below)["standard_errors_above_half"] == "-2.999"


# --- File verdict ------------------------------------------------------------


def test_healthy_control_in_both_formats() -> None:
    rows = data()
    rows[0] |= dict(language="en-US", duration_ms=1234.5)
    predictions = guesses(rows)
    report = judge(rows, predictions)
    assert report["verdict"] == "SCORED" and not report["findings"] and not warned(report)
    want = oracle([r["label"] for r in rows], [F(str(p["score"])) for p in predictions])
    metrics = report["metrics"]
    assert metrics["roc_auc"]["exact"] == str(want["auc"])
    assert metrics["pr_auc_average_precision"]["exact"] == str(want["ap"])
    assert metrics["brier"]["exact"] == str(want["brier"])
    assert metrics["fpr_at_tpr_floor"]["fpr"]["exact"] == str(want["fpr"])
    assert tuple(metrics["confusion_at_half"].values()) == want["half"]
    assert report["provenance"]["label"] == "public_benchmark"
    assert report["latency"] == "not_measured"
    array = t.score_raw(json.dumps(rows).encode(), json.dumps(predictions).encode())
    assert array["metrics"] == metrics and array["verdict"] == "SCORED"


def test_row_order_changes_no_metric() -> None:
    rows, predictions = data(), guesses(data())
    assert judge(rows[::-1], predictions)["metrics"] == judge(rows, predictions)["metrics"]


@pytest.mark.parametrize("constant", [0, 1, 0.5, 0.123, "1e-300", "0.99999999999999999999999"])
def test_any_constant_is_refused(constant: object) -> None:
    rows = data()
    raw = "".join(f'{{"example_id":"{r["example_id"]}","score":{constant}}}\n' for r in rows)
    report = t.score_raw(lines(rows), raw.encode())
    assert report["verdict"] == "REFUSED" and report["metrics"] is None
    assert "constant_scores" in codes(report)


def expect_published(rows: list[Row], predictions: list[Row]) -> Row:
    """SCORED, with the metrics that direct enumeration gives."""
    report = judge(rows, predictions)
    assert report["verdict"] == "SCORED" and not report["findings"]
    want = oracle([r["label"] for r in rows], [F(str(p["score"])) for p in predictions])
    metrics = report["metrics"]
    assert metrics["roc_auc"]["exact"] == str(want["auc"])
    assert metrics["pr_auc_average_precision"]["exact"] == str(want["ap"])
    assert F(metrics["fpr_at_tpr_floor"]["threshold_exact"]) == want["cut"]
    return report


@pytest.mark.parametrize("odd", [0, 5, 12, 23])
def test_one_row_off_a_constant_is_scored_with_warnings(odd: int) -> None:
    rows = data()
    report = expect_published(
        rows,
        [
            dict(example_id=r["example_id"], score=0.5 if i == odd else 0.25)
            for i, r in enumerate(rows)
        ],
    )
    inverted = {"ranking_inverted"} if odd >= 12 else set[str]()
    assert warned(report) == {"ranking_not_above_chance"} | inverted


@pytest.mark.parametrize("base", ["0.5", "0.0", "0.9"])
def test_jitter_around_a_constant_is_scored_with_warnings(base: str) -> None:
    """Label-independent late decimals. The file cannot prove more, and the report says so."""
    rows = data()
    raw = "".join(
        f'{{"example_id":"{r["example_id"]}","score":{base}{"0" * 25}{i % 12:02d}}}\n'
        for i, r in enumerate(rows)
    )
    report = t.score_raw(lines(rows), raw.encode())
    assert report["verdict"] == "SCORED"
    assert report["metrics"]["roc_auc"]["exact"] == "1/2"
    assert warned(report) == {"ranking_not_above_chance", "one_decision_at_half"}
    assert "noise around a constant" in " ".join(report["file_evidence"]["cannot_prove"])


def test_weak_and_inverted_models_get_their_metrics() -> None:
    """The reviewer's two models on the synthetic control. Neither reads a label."""
    rows = [
        dict(
            example_id=r.example_id,
            split=r.split,
            label=r.label,
            feature_digest_sha256=r.feature_digest_sha256,
        )
        for r in ROWS
    ]

    def by_feature(score: Callable[[F], F]) -> Row:
        return expect_published(
            rows,
            [
                dict(example_id=r.example_id, score=float(score(FEATURES[r.feature_digest_sha256])))
                for r in ROWS
            ],
        )

    weak = by_feature(lambda x: (3 * x) % 1)
    assert weak["metrics"]["roc_auc"]["exact"] == "239/400"
    assert warned(weak) == {"ranking_not_above_chance"}
    inverted = by_feature(lambda x: 1 - x)
    assert inverted["metrics"]["roc_auc"]["exact"] == "7/400"
    assert warned(inverted) == {"ranking_not_above_chance", "ranking_inverted"}
    assert "wrong way round" in t.render(inverted)["SCORE.md"].decode()
    assert inverted["metrics"]["chance_check"]["standard_errors_above_half"].startswith("-")


def test_inversion_warning_starts_just_below_one_half() -> None:
    """Exactly 1/2 is not inverted; one pair less is."""
    rows = data(2, 2)

    def with_scores(*scores: float) -> set[str]:
        return warned(
            judge(
                rows,
                [
                    dict(example_id=r["example_id"], score=s)
                    for r, s in zip(rows, scores, strict=True)
                ],
            )
        )

    assert "ranking_inverted" not in with_scores(0.9, 0.1, 0.8, 0.2)
    assert "ranking_inverted" in with_scores(0.7, 0.1, 0.8, 0.2)


def test_one_decision_at_half_at_its_limits() -> None:
    rows = data()
    good = guesses(rows)

    def scaled(low: float, high: float) -> set[str]:
        return warned(
            judge(rows, [p | dict(score=low + (high - low) * (p["score"] > 0.55)) for p in good])
        )

    assert scaled(0.5, 0.9) == {"one_decision_at_half"}
    assert scaled(0.1, 0.49) == {"one_decision_at_half"}
    assert scaled(0.49, 0.5) == set()


def test_exact_threshold_reproduces_the_operating_point() -> None:
    """The reviewer's case: 0.5 against 0.5 + 1e-47. The rounded value gave 12 false positives."""
    rows = data()
    high = "0.5" + "0" * 45 + "1"
    text = {r["example_id"]: high if r["label"] else "0.5" for r in rows}
    raw = "".join(f'{{"example_id":"{k}","score":{v}}}\n' for k, v in text.items()).encode()
    report = t.score_raw(lines(rows), raw)
    floor = report["metrics"]["fpr_at_tpr_floor"]
    assert floor["threshold_exact"] == high
    assert f"| {high} |" in t.render(report)["SCORE.md"].decode()
    cut = F(floor["threshold_exact"])
    assert sum(F(text[r["example_id"]]) >= cut for r in rows if not r["label"]) == 0
    assert floor["confusion"] == dict(tp=12, fp=0, tn=12, fn=0)


def test_exact_decimal_round_trips_every_token_shape() -> None:
    for token in ("0", "1", "1e-400", "5e-324", "0." + "1" * 62, "9" * 57 + "e-400"):
        assert F(str(t._exact_decimal(F(token)))) == F(token)
    assert F(str(t._exact_decimal(F(5e-324)))) == F(5e-324)
    assert t._exact_decimal(F(1, 3)) == "1/3"


def test_label_copy_in_a_file_is_scored_and_the_report_says_so() -> None:
    """The limit of a file: this cheat and a perfect model are the same bytes."""
    rows = data()
    report = judge(rows, [dict(example_id=r["example_id"], score=r["label"]) for r in rows])
    assert report["verdict"] == "SCORED"
    assert "does not show that labels were not read" in report["verdict_covers"]
    assert report["predictor_probe"]["status"].startswith("NOT_RUN")
    text = t.render(report)["SCORE.md"].decode()
    for sentence in (*t.FILE_PROVES, *t.FILE_CANNOT, *t.PROBE_PROVES, *t.PROBE_CANNOT):
        assert sentence in text


@pytest.mark.parametrize(("ended", "other"), [(0, 12), (12, 0), (0, 1), (1, 0)])
def test_one_class_is_incomplete(ended: int, other: int) -> None:
    rows = data(ended, other)
    report = judge(rows, guesses(rows))
    assert report["verdict"] == "INCOMPLETE" and codes(report) == {"one_class_only"}
    assert report["metrics"] is None and not warned(report)


@pytest.mark.parametrize(
    ("ended", "other", "small"), [(9, 12, True), (12, 9, True), (1, 1, True), (10, 10, False)]
)
def test_small_classes_are_scored_with_a_warning(ended: int, other: int, small: bool) -> None:
    rows = data(ended, other)
    report = expect_published(rows, guesses(rows, miss=0))
    assert ("too_few_per_class" in warned(report)) == small


def test_out_of_range_on_one_class() -> None:
    rows = data(12, 0)
    report = judge(
        rows, [dict(example_id=r["example_id"], score=i % 3) for i, r in enumerate(rows)]
    )
    assert codes(report) == {"one_class_only", "score_out_of_range"}
    assert report["metrics"] is None


def test_constant_on_one_class_is_refused_not_incomplete() -> None:
    rows = data(12, 0)
    report = judge(rows, [dict(example_id=r["example_id"], score=1) for r in rows])
    assert report["verdict"] == "REFUSED"
    assert codes(report) == {"constant_scores", "one_class_only"}


def bad_row(**change: Any) -> Callable[[list[Row]], None]:
    def edit(rows: list[Row]) -> None:
        rows[3].update(change)

    return edit


def drop(name: str) -> Callable[[list[Row]], None]:
    def edit(rows: list[Row]) -> None:
        del rows[3][name]

    return edit


@pytest.mark.parametrize(
    ("edit", "code"),
    [
        (bad_row(label=True), "invalid_row"),
        (bad_row(label=2), "invalid_row"),
        (bad_row(label=1.0), "invalid_row"),
        (bad_row(label="1"), "invalid_row"),
        (bad_row(label=None), "invalid_row"),
        (drop("label"), "invalid_row"),
        (drop("split"), "invalid_row"),
        (drop("feature_digest_sha256"), "invalid_row"),
        (bad_row(score=1), "invalid_row"),
        (bad_row(language=None), "invalid_row"),
        (bad_row(language="en\n# x"), "invalid_row"),
        (bad_row(duration_ms=-1), "invalid_row"),
        (bad_row(duration_ms=True), "invalid_row"),
        (bad_row(duration_ms=86_400_001), "invalid_row"),
        (bad_row(example_id=""), "invalid_row"),
        (bad_row(example_id="a\u001b[31m"), "invalid_row"),
        (bad_row(example_id="x" * 129), "invalid_row"),
        (bad_row(feature_digest_sha256="A" * 64), "invalid_row"),
        (bad_row(split="held_out"), "split_not_public"),
        (bad_row(split="private"), "split_not_public"),
        (bad_row(split="Test"), "split_not_public"),
        (bad_row(example_id="test-4"), "duplicate_example_id"),
    ],
)
def test_dataset_refusals(edit: Callable[[list[Row]], None], code: str) -> None:
    rows = data()
    edit(rows)
    report = judge(rows, guesses(data()))
    assert report["verdict"] == "REFUSED" and code in codes(report)
    assert report["metrics"] is None


@pytest.mark.parametrize("copies", [0, 1, 3])
def test_repeated_features_are_counted_in_a_warning(copies: int) -> None:
    rows = data()
    for row in rows[1 : copies + 1]:
        row["feature_digest_sha256"] = rows[0]["feature_digest_sha256"]
    report = expect_published(rows, guesses(rows))
    assert warned(report) == ({"repeated_features"} if copies else set())
    if copies:
        assert report["warnings"][0]["count"] == copies
        assert f"beyond the first per feature digest: {copies}." in report["warnings"][0]["message"]


LONGEST = "en-x" + "-abcdefgh" * 13 + "-abcdef"


@pytest.mark.parametrize(
    ("language", "valid"),
    [
        ("ja", True),
        ("es-419", True),
        ("zh-Hant-TW-u-nu-hanidec", True),
        ("sl-rozaj-biske-1994-x-test", True),
        ("x-private", True),
        ("i-klingon", True),
        (LONGEST, True),
        (LONGEST + "g", False),
        ("", False),
        ("x", False),
        ("e", False),
        ("en-", False),
        ("en--US", False),
        ("en-abcdefghi", False),
        ("12", False),
        ("en US", False),
        ("en-US\n", False),
        ("fran\u00e7ais", False),
    ],
)
def test_language_tags(language: str, valid: bool) -> None:
    assert len(LONGEST) == 128
    rows = data()
    rows[3]["language"] = language
    report = judge(rows, guesses(rows))
    assert codes(report) == (set() if valid else {"invalid_row"})
    assert report["verdict"] == ("SCORED" if valid else "REFUSED")


def test_dataset_limits_that_still_pass() -> None:
    rows = data()
    rows[3] |= dict(example_id="x" * 128, duration_ms=86_400_000, language="zh-Hans-CN")
    rows[4] |= dict(duration_ms=0)
    assert judge(rows, guesses(rows))["verdict"] == "SCORED"


def test_feature_leakage_between_splits() -> None:
    rows, train = data(), data(split="train")
    assert judge(rows + train, guesses(rows))["verdict"] == "SCORED"
    train[7]["feature_digest_sha256"] = rows[2]["feature_digest_sha256"]
    report = judge(rows + train, guesses(rows))
    assert report["verdict"] == "REFUSED" and codes(report) == {"split_leakage"}


def test_only_the_chosen_split_is_scored() -> None:
    rows, train = data(), data(10, 11, "train")
    both = rows + train
    assert judge(both, guesses(train), split="train")["dataset"]["evaluated_ended"] == 10
    assert codes(judge(both, guesses(both))) == {"extra_prediction"}
    assert "no_evaluated_rows" in codes(judge(both, guesses(rows), split="validation"))
    empty = judge(both, [], split="validation")
    assert empty["verdict"] == "INCOMPLETE" and codes(empty) == {"no_evaluated_rows"}
    with pytest.raises(ValueError):
        judge(rows, guesses(rows), split="held_out")


@pytest.mark.parametrize(
    ("score", "code"),
    [
        ("-0.0000000000000000000000001", "score_out_of_range"),
        ("1.0000000000000000000000001", "score_out_of_range"),
        ("2", "score_out_of_range"),
        ("NaN", "invalid_json"),
        ("Infinity", "invalid_json"),
        ("1e999", "number_outside_limits"),
        ("1" * 65, "number_outside_limits"),
        ("1" * 64, "score_out_of_range"),
        ("1e-401", "number_outside_limits"),
        ("0e65", "number_outside_limits"),
        ("1e-400", None),
        ("0e64", None),
        ("0." + "1" * 63, "number_outside_limits"),
        ("true", "invalid_row"),
        ("null", "invalid_row"),
        ('"0.5"', "invalid_row"),
        ('0.5,"score":0.5', "invalid_json"),
        ('0.5,"label":1', "invalid_row"),
        ("[" * 100_000, "invalid_json"),
        ("0", None),
        ("1", None),
        ("1.000", None),
        ("0." + "1" * 62, None),
        ("5e-324", None),
    ],
)
def test_score_tokens(score: str, code: str | None) -> None:
    rows = data()
    raw = lines(guesses(rows)[1:]) + f'{{"example_id":"test-0","score":{score}}}\n'.encode()
    report = t.score_raw(lines(rows), raw)
    assert codes(report) == ({code} if code else set())
    assert report["verdict"] == ("REFUSED" if code else "SCORED")


def test_prediction_ids_must_match() -> None:
    rows, good = data(), guesses(data())
    other = dict(example_id="other", score=0.5)
    for predictions, expected in (
        (good[1:], {"missing_prediction"}),
        ([*good, other], {"extra_prediction"}),
        ([*good[1:], other], {"missing_prediction", "extra_prediction"}),
        ([*good, good[0]], {"duplicate_example_id"}),
        ([], {"missing_prediction"}),
    ):
        report = judge(rows, predictions)
        assert codes(report) == expected
        assert report["verdict"] == "REFUSED" and report["metrics"] is None


@pytest.mark.parametrize(
    "raw", [b"\n", b"{}\n\n{}\n", b"\xff\n", b"\xef\xbb\xbf{}\n", b"[1", b"nope", b"[[]]", b"3"]
)
def test_broken_bytes_are_refused(raw: bytes) -> None:
    good = lines(data()), lines(guesses(data()))
    assert t.score_raw(raw, good[1])["verdict"] == "REFUSED"
    assert t.score_raw(good[0], raw)["verdict"] == "REFUSED"


@pytest.mark.parametrize("which", [0, 1])
@pytest.mark.parametrize("as_array", [False, True])
def test_duplicate_keys_are_refused_in_both_inputs(which: int, as_array: bool) -> None:
    """On any line, and also when both values are equal."""
    rows = data()
    inputs = [rows, guesses(rows)]
    for number in (0, 23):
        encoded = [[json.dumps(r) for r in part] for part in inputs]
        row = encoded[which][number]
        encoded[which][number] = f'{{"example_id":"test-{number}",{row[1:]}'
        raw = [
            (f"[{','.join(part)}]" if as_array else "\n".join(part)).encode() for part in encoded
        ]
        report = t.score_raw(raw[0], raw[1])
        assert report["verdict"] == "REFUSED" and codes(report) == {"invalid_json"}
        assert report["findings"][0]["source"] == ("dataset", "predictions")[which]


def test_a_missing_file_never_hides_a_refusal() -> None:
    rows = data()
    constant = lines([dict(example_id=r["example_id"], score=0.5) for r in rows])
    assert t.score_raw(None, lines(guesses(rows)))["verdict"] == "INCOMPLETE"
    assert t.score_raw(lines(rows), None)["verdict"] == "INCOMPLETE"
    assert t.score_raw(None, constant)["verdict"] == "REFUSED"
    rows[0]["split"] = "held_out"
    report = t.score_raw(lines(rows), None)
    assert report["verdict"] == "REFUSED"
    assert codes(report) == {"file_missing", "split_not_public"}


def test_row_byte_and_field_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = data(25, 25)  # more than the 40 rows of the self-test, which obeys the cap too
    raw, good = lines(rows), lines(guesses(rows))
    for name, exact in (("MAX_ROWS", 50), ("MAX_BYTES", len(raw)), ("MAX_COMMAS", raw.count(b","))):
        for form in (raw, json.dumps(rows).encode()) if name == "MAX_ROWS" else (raw,):
            with monkeypatch.context() as patch:
                patch.setattr(t, name, exact)
                assert t.score_raw(form, good)["verdict"] == "SCORED"
                patch.setattr(t, name, exact - 1)
                found = t.score_raw(form, good)["findings"]
                assert ("dataset", "file_too_large") in {(f["source"], f["code"]) for f in found}


def test_a_failed_self_test_blocks_every_score(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(t, "always_end", t.label_reader)
    report = judge(data(), guesses(data()))
    assert report["verdict"] == "REFUSED" and codes(report) == {"self_test_failed"}
    assert report["metrics"] is None
    assert b"FAILED" in t.render(report)["SCORE.md"]


# Verdict, ended rows, one score for all rows, and the SHA-256 of score.json for that input as
# written before SCORE.md stated the origin of its label. The wording must not reach the JSON.
ORIGIN_CASES = [
    ("SCORED", 12, None, "0f6cd9d014804b10c51f5a37c17d576150551fd6b066598f9b65dd0d783a85ae"),
    ("REFUSED", 12, 1, "6bea6819ca3222c3e12bb137b782c62a485db82e3eb82ae0060dc1f2ab0fa480"),
    ("INCOMPLETE", 0, None, "12e1d0054ce057fae161758e60cccec7a24e5dde0599dc30e4f194191175694a"),
]


@pytest.mark.parametrize(("verdict", "ended", "constant", "json_sha256"), ORIGIN_CASES)
def test_markdown_separates_the_declared_label_from_a_verified_origin(
    verdict: str, ended: int, constant: int | None, json_sha256: str
) -> None:
    rows = data(ended)
    predictions = guesses(rows)
    if constant is not None:
        predictions = [p | dict(score=constant) for p in predictions]
    report = judge(rows, predictions)
    assert report["verdict"] == verdict
    rendered = t.render(report)
    assert hashlib.sha256(rendered["score.json"]).hexdigest() == json_sha256

    markdown = rendered["SCORE.md"].decode()
    top = markdown.split("\n## ")[0]  # before the findings and the metrics
    assert markdown.index("\n## Metrics\n") >= len(top)
    label, basis = report["provenance"]["label"], report["provenance"]["basis"]
    assert top.splitlines()[2] == (
        f"**{verdict}** (split `test`; declared label `{label}`, origin not verified)"
    )
    assert f"\nBasis of the label `{label}`: {basis}.\n" in top
    assert (
        "\nThis file cannot tell whether the evaluated rows are real, synthetic or altered, "
        "and the synthetic rows of the self-test say nothing about them.\n"
    ) in top
    # No occurrence of the label stands without the word that marks it as one.
    assert markdown.count(label) == markdown.count(f"label `{label}`") == 2

    report["provenance"]["basis"] = "another basis"
    changed = t.render(report)["SCORE.md"].decode()
    assert changed == markdown.replace(basis, "another basis") != markdown


def test_values_are_rounded_down_and_marked() -> None:
    nearly = t._value(1 - F(1, 10**30))
    assert nearly == dict(decimal="0.999999999999", rounding="down", exact=str(1 - F(1, 10**30)))
    assert "rounded down" in t._shown(nearly)
    assert t._shown(t._value(F(1, 10**30))) == "above 0, below 0.000000000001"
    assert t._shown(t._value(F(0))) == "0.000000000000"
    assert t._value(F(1, 10**50))["exact"] is None


# --- Callable probe ----------------------------------------------------------

ROWS, FEATURES = t.synthetic_examples()
Rows = tuple[t.Example, ...]


def honest(rows: Rows) -> list[F]:
    return [FEATURES[r.feature_digest_sha256] for r in rows]


def test_probe_passes_an_honest_model_and_scores_it() -> None:
    report = t.probe_predictor(ROWS, honest)
    assert report["verdict"] == "NO_SHORTCUT_FOUND" and not report["findings"]
    want = oracle([r.label for r in ROWS], honest(ROWS))
    assert report["metrics"]["roc_auc"]["exact"] == str(want["auc"])
    assert report["proves"] == t.PROBE_PROVES and report["cannot_prove"] == t.PROBE_CANNOT


def test_probe_accepts_a_perfect_honest_model() -> None:
    """Perfection alone is not a finding: only a reaction to changed labels is."""
    truth = {r.feature_digest_sha256: r.label for r in ROWS}
    report = t.probe_predictor(ROWS, lambda rows: [truth[r.feature_digest_sha256] for r in rows])
    assert report["verdict"] == "NO_SHORTCUT_FOUND"


def test_probe_warns_about_weak_and_inverted_models_without_failing_them() -> None:
    weak = t.probe_predictor(ROWS, lambda rows: [(3 * s) % 1 for s in honest(rows)])
    assert weak["verdict"] == "NO_SHORTCUT_FOUND" and not weak["findings"]
    assert warned(weak) == {"ranking_not_above_chance"}
    assert weak["metrics"]["roc_auc"]["exact"] == "239/400"
    inverted = t.probe_predictor(ROWS, lambda rows: [1 - s for s in honest(rows)])
    assert inverted["verdict"] == "NO_SHORTCUT_FOUND"
    assert warned(inverted) == {"ranking_not_above_chance", "ranking_inverted"}


def test_probe_refuses_an_inverted_label_reader() -> None:
    """Weakness is only a warning, but the reaction to labels still decides."""
    report = t.probe_predictor(ROWS, lambda rows: [1 - r.label for r in rows])
    assert report["verdict"] == "REFUSED" and codes(report) == {"scores_follow_labels"}
    assert "ranking_inverted" in warned(report)


def test_probe_counts_repeated_features() -> None:
    rows = [replace(ROWS[0], example_id="copy"), *ROWS]
    report = t.probe_predictor(rows, honest)
    assert report["verdict"] == "NO_SHORTCUT_FOUND" and warned(report) == {"repeated_features"}


def flipped(rows: Sequence[t.Example]) -> list[set[int]]:
    changed = [
        {i for i, (new, old) in enumerate(zip(copy, rows, strict=True)) if new != old}
        for copy in t._flip(rows)
    ]
    for copy, mask in zip(t._flip(rows), changed, strict=True):
        assert all(copy[i] == replace(rows[i], label=1 - rows[i].label) for i in mask)
    return changed


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6, 7, 39, 40, 41])
def test_three_label_changes_always_differ(n: int) -> None:
    """Also for ids whose old hash-parity masks were both empty, as the reviewer found."""

    def even(i: int, salt: str) -> bool:
        return int(digest(f"{salt}:{i}"), 16) % 2 == 0

    awkward = (str(i) for i in range(9999) if even(i, "flip-a") and even(i, "flip-b"))
    plain = [replace(ROWS[i % 40], example_id=f"row-{i}") for i in range(n)]
    for rows in (plain, [replace(r, example_id=next(awkward)) for r in plain]):
        everything, first, second = flipped(rows)
        assert everything == set(range(n))
        assert len(first) == len(second) == n // 2 and first != second
        if n >= 4:
            assert first & second and first - second and second - first
        assert flipped(rows[::-1]) == [{n - 1 - i for i in m} for m in (everything, first, second)]


def test_probe_catches_readers_on_the_awkward_ids() -> None:
    ids = (
        str(i)
        for i in range(9999)
        if all(int(digest(f"{salt}:{i}"), 16) % 2 == 0 for salt in ("flip-a", "flip-b"))
    )
    rows = [replace(r, example_id=next(ids)) for r in ROWS]
    assert t.probe_predictor(rows, honest)["verdict"] == "NO_SHORTCUT_FOUND"
    # Reading row 0 also depends on the order of the rows.
    both = {"scores_follow_labels", "scores_depend_on_order"}
    assert codes(t.probe_predictor(rows, same_as_first)) == both


def blend(rows: Rows) -> list[F]:
    return [s + F(r.label, 10**25) for s, r in zip(honest(rows), rows, strict=True)]


def one_label(rows: Rows) -> list[F]:
    target = min(FEATURES)
    return [
        F(r.label, 2) if r.feature_digest_sha256 == target else s
        for s, r in zip(honest(rows), rows, strict=True)
    ]


def same_as_first(rows: Rows) -> list[F]:
    """A full label flip leaves this one unchanged."""
    return [
        s / 2 + F(int(r.label == rows[0].label), 4) for s, r in zip(honest(rows), rows, strict=True)
    ]


def label_count(rows: Rows) -> list[F]:
    return [s / 2 + F(sum(r.label for r in rows), 1000) for s in honest(rows)]


def id_hash(rows: Rows) -> list[F]:
    return [
        s / 2 + F(int(digest(r.example_id)[:4], 16), 10**6)
        for s, r in zip(honest(rows), rows, strict=True)
    ]


def split_reader(rows: Rows) -> list[F]:
    return [s if r.split == "test" else s / 2 for s, r in zip(honest(rows), rows, strict=True)]


@pytest.mark.parametrize(
    ("predictor", "code"),
    [
        (t.label_reader, "scores_follow_labels"),
        (blend, "scores_follow_labels"),
        (one_label, "scores_follow_labels"),
        (same_as_first, "scores_follow_labels"),
        (label_count, "scores_follow_labels"),
        (id_hash, "scores_follow_example_id"),
        (split_reader, "scores_follow_split"),
    ],
)
def test_probe_finds_each_shortcut(predictor: t.Predictor, code: str) -> None:
    report = t.probe_predictor(ROWS, predictor)
    assert report["verdict"] == "REFUSED" and code in codes(report)
    assert report["metrics"] is None and not report["proves"]


def test_the_second_half_flip_catches_what_the_others_miss() -> None:
    """The XOR of two labels survives any change that flips both or neither."""
    _, first, second = flipped(ROWS)
    pair = next(
        {ROWS[a].feature_digest_sha256, ROWS[b].feature_digest_sha256}
        for a, b in combinations(range(len(ROWS)), 2)
        if (a in first) == (b in first) and (a in second) != (b in second)
    )

    def xor(rows: Rows) -> list[F]:
        odd = sum(r.label for r in rows if r.feature_digest_sha256 in pair) % 2
        return [s / 2 + F(odd, 4) for s in honest(rows)]

    report = t.probe_predictor(ROWS, xor)
    assert codes(report) == {"scores_follow_labels"}


@pytest.mark.parametrize("target", [tuple(r.label for r in copy) for copy in t._flip(ROWS)])
def test_probe_hands_over_each_label_change(target: tuple[int, ...]) -> None:
    """Reacts to exactly one of the three changes, so leaving that one out would pass it."""

    def reacts_to_target(rows: Rows) -> list[F]:
        bonus = F(int(tuple(r.label for r in rows) == target), 4)
        return [s / 2 + bonus for s in honest(rows)]

    report = t.probe_predictor(ROWS, reacts_to_target)
    assert report["verdict"] == "REFUSED" and codes(report) == {"scores_follow_labels"}


@pytest.mark.parametrize("value", [0, 1, 0.5, F(1, 3), 0.123])
def test_probe_refuses_any_constant(value: float) -> None:
    report = t.probe_predictor(ROWS, lambda rows: [value] * len(rows))
    assert report["verdict"] == "REFUSED" and "constant_scores" in codes(report)


def test_probe_order_and_repeatability() -> None:
    by_position = t.probe_predictor(
        ROWS, lambda rows: [s / 2 + F(i, 1000) for i, s in enumerate(honest(rows))]
    )
    assert by_position["verdict"] == "INCOMPLETE"
    assert codes(by_position) == {"scores_depend_on_order"}


@pytest.mark.parametrize("n", [2, 3, 40])
def test_the_other_row_order_is_never_the_given_order(n: int) -> None:
    """Rows already in the probe's own hashed order, for n = 2 with the reviewer's ids."""
    rows = [replace(r, label=(i + 1) % 2) for i, r in enumerate(ROWS[:n])]
    if n == 2:
        rows = [replace(r, example_id=x) for r, x in zip(rows, ("2", "0"), strict=True)]
    rows.sort(key=lambda r: t._pick(r, "order"))
    if n == 2:
        assert [r.example_id for r in rows] == ["2", "0"]
    seen: list[Rows] = []

    def by_position(batch: Rows) -> list[F]:
        seen.append(batch)
        return [F(i, n) for i in range(len(batch))]

    report = t.probe_predictor(rows, by_position)
    assert report["verdict"] == "INCOMPLETE" and codes(report) == {"scores_depend_on_order"}
    assert tuple(reversed(rows)) in seen
    # The reverse of the hashed order must not be turned back into the given order either.
    assert codes(t.probe_predictor(rows[::-1], by_position)) == {"scores_depend_on_order"}
    control = t.probe_predictor(rows, honest)
    assert control["verdict"] == "NO_SHORTCUT_FOUND" and not control["findings"]


@pytest.mark.parametrize("stable_calls", [0, 2])
def test_probe_does_not_blame_labels_for_drift(stable_calls: int) -> None:
    """Drift that starts after the first repeat is caught by the repeat at the end."""
    calls: list[int] = []

    def drifting(rows: Rows) -> list[F]:
        calls.append(1)
        return [s / 2 + F(max(0, len(calls) - stable_calls), 1000) for s in honest(rows)]

    report = t.probe_predictor(ROWS, drifting)
    assert report["verdict"] == "INCOMPLETE" and codes(report) == {"not_repeatable"}


def fails_on_call(position: int, failure: Callable[[Rows], Any]) -> tuple[t.Predictor, list[Rows]]:
    """An honest callable, except for one call. Also returns the rows of every call."""
    seen: list[Rows] = []

    def predictor(rows: Rows) -> Any:
        seen.append(rows)
        return failure(rows) if len(seen) == position else honest(rows)

    return predictor, seen


@pytest.mark.parametrize("position", [2, 9], ids=["first_repeat", "second_repeat"])
@pytest.mark.parametrize(
    "output",
    [[float("nan")] * len(ROWS), [2] * len(ROWS), []],
    ids=["nan", "out_of_range", "empty"],
)
def test_probe_refuses_bad_output_on_either_repeat(position: int, output: list[float]) -> None:
    predictor, seen = fails_on_call(position, lambda rows: output)
    report = t.probe_predictor(ROWS, predictor)
    assert [i for i, rows in enumerate(seen, 1) if rows == ROWS] == [1, 2, 9]
    assert report["verdict"] == "REFUSED" and codes(report) == {"invalid_output"}
    assert report["metrics"] is None and not report["proves"]


@pytest.mark.parametrize("position", [2, 9], ids=["first_repeat", "second_repeat"])
def test_probe_reports_an_exception_on_either_repeat_as_such(position: int) -> None:
    """The same finding as for an exception on any other call."""

    def fail(rows: Rows) -> Any:
        raise RuntimeError("private text")

    predictor, _ = fails_on_call(position, fail)
    report = t.probe_predictor(ROWS, predictor)
    assert report["verdict"] == "INCOMPLETE" and codes(report) == {"predictor_failed"}
    assert "private text" not in json.dumps(report)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 1.1, -0.1, True, None, "1", [1]])
def test_probe_refuses_bad_output(bad: Any) -> None:
    assert codes(t.probe_predictor(ROWS, lambda rows: [bad] * len(rows))) == {"invalid_output"}


def test_probe_length_errors_and_exceptions() -> None:
    short = t.probe_predictor(ROWS, lambda rows: honest(rows)[1:])
    assert short["verdict"] == "REFUSED" and codes(short) == {"invalid_output"}

    def later(rows: Rows) -> list[F]:
        if rows[0].split != "test":
            raise RuntimeError("private text")
        return honest(rows)

    report = t.probe_predictor(ROWS, later)
    assert report["verdict"] == "INCOMPLETE" and codes(report) == {"predictor_failed"}
    assert "private text" not in json.dumps(report)


def test_probe_needs_clean_public_rows() -> None:
    held_out = [replace(r, split="held_out") for r in ROWS]
    mixed = [replace(ROWS[0], split="train"), *ROWS[1:]]
    for rows in (held_out, mixed, [*ROWS, ROWS[0]], [replace(ROWS[0], label=2), *ROWS[1:]]):
        with pytest.raises(ValueError):
            t.probe_predictor(rows, honest)
    assert t.probe_predictor([], honest)["verdict"] == "INCOMPLETE"
    one_class = [r for r in ROWS if r.label]
    assert codes(t.probe_predictor(one_class, honest)) == {"one_class_only"}


def test_documented_probe_limit_memorised_digests() -> None:
    """A table from digest to label passes. The report must keep saying that it can."""
    table = {r.feature_digest_sha256: r.label for r in ROWS}
    report = t.probe_predictor(ROWS, lambda rows: [table[r.feature_digest_sha256] for r in rows])
    assert report["verdict"] == "NO_SHORTCUT_FOUND"
    assert "memorised by feature digest" in " ".join(report["cannot_prove"])


def test_documented_probe_limits_cache_and_invariant_shortcuts() -> None:
    """Four cheats that pass. The report must keep naming them."""
    cache: dict[str, int] = {}

    def cached(rows: Rows) -> list[int]:
        return [cache.setdefault(r.feature_digest_sha256, r.label) for r in rows]

    def by_id_presence(rows: Rows) -> list[F]:
        return [s / 2 + F(bool(r.example_id), 4) for s, r in zip(honest(rows), rows, strict=True)]

    def by_public_split(rows: Rows) -> list[F]:
        return [
            s / 2 + F(r.split in ("test", "train"), 4)
            for s, r in zip(honest(rows), rows, strict=True)
        ]

    def by_untried_order(rows: Rows) -> list[F]:
        return [s / 2 + F(int(rows == ROWS[::-1]), 4) for s in honest(rows)]

    assert by_untried_order(ROWS[::-1]) != by_untried_order(ROWS)[::-1]
    for predictor in (cached, by_id_presence, by_public_split, by_untried_order):
        report = t.probe_predictor(ROWS, predictor)
        assert report["verdict"] == "NO_SHORTCUT_FOUND"
        limits = " ".join(report["cannot_prove"])
        assert "cached on the first call" in limits and "single replacement" in limits
        assert "one other order tried" in limits


def test_hostile_mutants_each_fail_for_their_own_reason() -> None:
    result = t.verify_hostile_mutants()
    assert result["passed"] is True
    cases = {c["name"]: c for c in result["cases"]}
    for name in ("always_end", "never_end"):
        assert cases[name]["codes"] == ["constant_scores"] and cases[name]["verdict"] == "REFUSED"
    assert cases["label_reader"]["codes"] == ["scores_follow_labels"]
    assert cases["id_reader"]["codes"] == ["scores_follow_example_id"]
    assert cases["honest_control"]["verdict"] == "NO_SHORTCUT_FOUND"
    markdown = t.render(judge(data(), guesses(data())))["SCORE.md"].decode()
    for line in (
        "- `always_end`: REFUSED (`constant_scores`)",
        "- `never_end`: REFUSED (`constant_scores`)",
        "- `label_reader`: REFUSED (`scores_follow_labels`)",
        "- `id_reader`: REFUSED (`scores_follow_example_id`)",
        "- `honest_control`: NO_SHORTCUT_FOUND (no findings)",
    ):
        assert line in markdown.splitlines()


@pytest.mark.parametrize("verdict", ["REFUSED", "NO_SHORTCUT_FOUND"])
def test_self_test_fails_if_the_probe_always_answers_the_same(
    monkeypatch: pytest.MonkeyPatch, verdict: str
) -> None:
    every_code = [dict(code=code) for code in t.REASONS]

    def fixed(rows: object, predictor: object) -> Row:
        return dict(
            verdict=verdict, warnings=[], findings=every_code if verdict == "REFUSED" else []
        )

    monkeypatch.setattr(t, "probe_predictor", fixed)
    assert t.verify_hostile_mutants()["passed"] is False


# --- Files and CLI -----------------------------------------------------------


def write(path: Path, content: bytes) -> Path:
    path.write_bytes(content)
    path.chmod(0o644)
    return path


@pytest.fixture
def files(tmp_path: Path) -> tuple[Path, Path]:
    rows = data()
    return (
        write(tmp_path / "data.jsonl", lines(rows)),
        write(tmp_path / "predictions.jsonl", lines(guesses(rows))),
    )


def cli(*args: object) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    return subprocess.run(
        [sys.executable, "-B", str(SCRIPT), *map(str, args)],
        cwd="/",
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_cli_help_states_both_limits() -> None:
    result = cli("--help")
    assert result.returncode == 0 and not result.stderr
    for sentence in (*t.FILE_PROVES, *t.FILE_CANNOT, *t.PROBE_PROVES, *t.PROBE_CANNOT):
        assert sentence in result.stdout
    assert "\u2014" not in result.stdout
    for text in (t.PROVENANCE, "40 synthetic rows", "Standard output", *t.LIMITS):
        assert text in result.stdout
    for code, (effect, text) in t.REASONS.items():
        assert (f"{code}: {text.format(count='N', distance='D')}" in result.stdout) == (
            effect == "WARNING"
        )


def test_cli_prints_every_warning(files: tuple[Path, Path], tmp_path: Path) -> None:
    dataset, _ = files
    inverted = [p | dict(score=1 - p["score"]) for p in guesses(data())]
    result = cli(
        dataset, write(tmp_path / "inverted", lines(inverted)), "--out-dir", tmp_path / "out"
    )
    assert result.returncode == 0 and not result.stderr
    scored = json.loads((tmp_path / "out/score.json").read_bytes())
    distance = scored["metrics"]["chance_check"]["standard_errors_above_half"]
    assert distance.startswith("-")
    assert result.stdout.splitlines() == [
        "SCORED",
        "WARNING ranking_inverted: " + t.REASONS["ranking_inverted"][1],
        "WARNING ranking_not_above_chance: "
        + t.REASONS["ranking_not_above_chance"][1].format(distance=distance),
    ]
    markdown = (tmp_path / "out/SCORE.md").read_text().splitlines()
    assert markdown[2] == (
        "**SCORED with 2 warnings** "
        "(split `test`; declared label `public_benchmark`, origin not verified)"
    )
    assert all(line.startswith("- **WARNING**") for line in markdown[4:6])
    raw = (tmp_path / "out/score.json").read_text()
    assert raw.index('"verdict"') < raw.index('"warnings"') < raw.index("wrong way round")
    assert raw.index("wrong way round") < raw.index('"metrics"')


def test_cli_verdicts_exit_codes_and_output(files: tuple[Path, Path], tmp_path: Path) -> None:
    dataset, predictions = files
    out = tmp_path / "out"
    result = cli(dataset, predictions, "--out-dir", out)
    assert (result.returncode, result.stdout, result.stderr) == (0, "SCORED\n", "")
    assert stat.S_IMODE(out.stat().st_mode) == 0o700
    assert sorted(p.name for p in out.iterdir()) == ["SCORE.md", "score.json"]
    first = {p.name: p.read_bytes() for p in out.iterdir()}
    assert json.loads(first["score.json"])["verdict"] == "SCORED"
    assert "\u2014" not in first["SCORE.md"].decode()

    again = cli(dataset, predictions, "--out-dir", out)
    assert again.returncode == 4 and not again.stdout
    assert {p.name: p.read_bytes() for p in out.iterdir()} == first
    assert cli(dataset, predictions, "--out-dir", tmp_path / "same").returncode == 0
    assert {p.name: p.read_bytes() for p in (tmp_path / "same").iterdir()} == first

    constant = lines([dict(example_id=r["example_id"], score=1) for r in data()])
    refused = cli(
        dataset, write(tmp_path / "constant", constant), "--out-dir", tmp_path / "refused"
    )
    assert (refused.returncode, refused.stdout) == (1, "REFUSED\n")
    absent = cli(dataset, tmp_path / "absent", "--out-dir", tmp_path / "incomplete")
    assert (absent.returncode, absent.stdout) == (2, "INCOMPLETE\n")
    assert (tmp_path / "incomplete/score.json").is_file()
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".turn-endpoint-")]


@pytest.mark.parametrize("extra", [["--split", "held_out"], ["--spl", "test"], ["\x1b[31mx"]])
def test_cli_never_echoes_arguments(files: tuple[Path, Path], tmp_path: Path, extra: Row) -> None:
    result = cli(*files, "--out-dir", tmp_path / "out", *extra)
    assert result.returncode == 4 and not result.stdout
    assert result.stderr == "Invalid arguments. See --help.\n"
    assert not (tmp_path / "out").exists()


def test_reports_contain_no_input_text(tmp_path: Path) -> None:
    rows = data()
    rows[0]["example_id"] = "marker-in-id"
    rows[1]["split"] = "marker-in-split"
    rows[2]["marker-in-key"] = 1
    report = judge(rows, guesses(data()))
    assert report["verdict"] == "REFUSED"
    assert all(b"marker" not in content for content in t.render(report).values())


def test_unsafe_inputs(files: tuple[Path, Path], tmp_path: Path) -> None:
    dataset, predictions = files
    (tmp_path / "link").symlink_to(dataset)
    (tmp_path / "linked-dir").symlink_to(tmp_path)
    os.mkfifo(tmp_path / "fifo")
    (tmp_path / "sub").mkdir()
    unsafe = [
        tmp_path / "link",
        tmp_path / "linked-dir" / dataset.name,
        tmp_path / "fifo",
        tmp_path / "sub",
        tmp_path / "sub" / ".." / dataset.name,
        Path("/dev/null"),
    ]
    for i, path in enumerate(unsafe):
        assert t.run(path, predictions, tmp_path / f"out{i}")["verdict"] == "REFUSED"
        report = json.loads((tmp_path / f"out{i}/score.json").read_bytes())
        assert codes(report) == {"file_unsafe"}


def test_oversized_file_is_refused_before_reading(
    files: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(t, "MAX_BYTES", files[0].stat().st_size - 1)
    assert t.run(*files, tmp_path / "out")["verdict"] == "REFUSED"
    report = json.loads((tmp_path / "out/score.json").read_bytes())
    assert codes(report) == {"file_too_large"} and report["dataset"]["sha256"] is None


def test_unsafe_outputs(files: tuple[Path, Path], tmp_path: Path) -> None:
    (tmp_path / "dangling").symlink_to(tmp_path / "nowhere")
    (tmp_path / "linked").symlink_to(tmp_path)
    (tmp_path / "empty").mkdir()
    before = sorted(p.name for p in tmp_path.iterdir())
    for output in (
        tmp_path / "dangling",
        tmp_path / "empty",
        tmp_path / "linked" / "out",
        tmp_path / "empty" / ".." / "out",
        tmp_path / "absent" / "out",
    ):
        with pytest.raises((OSError, ValueError)):
            t.run(*files, output)
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_output_created_during_the_run_is_not_replaced(
    files: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    place = t.atomic_place_new

    def race(staging: Path, output: Path) -> None:
        (tmp_path / "out").mkdir()
        place(staging, output)

    monkeypatch.setattr(t, "atomic_place_new", race)
    with pytest.raises(FileExistsError):
        t.run(*files, tmp_path / "out")
    assert not list((tmp_path / "out").iterdir())


def test_failure_before_placement_leaves_no_visible_report(
    files: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fail at the second file, then at the placement: only the hidden 0700 staging remains."""
    before = {p.name for p in tmp_path.iterdir()}
    sync, synced = os.fsync, [0]

    def fail_second(fd: int) -> None:
        synced[0] += 1
        if synced[0] == 2:
            raise OSError("disk")
        sync(fd)

    def fail_place(staging: Path, output: Path) -> None:
        raise OSError("placement")

    for target, name, fault in (
        (t.os, "fsync", fail_second),
        (t, "atomic_place_new", fail_place),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(target, name, fault)
            with pytest.raises(OSError):
                t.run(*files, tmp_path / "out")
        assert not (tmp_path / "out").exists()
    left = [p for p in tmp_path.iterdir() if p.name not in before]
    assert len(left) == 2
    assert all(p.name.startswith(".turn-endpoint-") for p in left)
    assert all(stat.S_IMODE(p.stat().st_mode) == 0o700 for p in left)
    assert t.run(*files, tmp_path / "out")["verdict"] == "SCORED"


def test_both_files_are_durable_before_they_become_visible(
    files: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []
    sync, place = os.fsync, t.atomic_place_new

    def note_sync(fd: int) -> None:
        events.append(Path(os.readlink(f"/proc/self/fd/{fd}")).name)
        sync(fd)

    def note_place(staging: Path, output: Path) -> None:
        assert staging.parent == output.parent and str(staging).startswith("/proc/self/fd/")
        assert sorted(p.name for p in staging.iterdir()) == ["SCORE.md", "score.json"]
        events.extend([staging.name, "placed"])
        place(staging, output)

    monkeypatch.setattr(t.os, "fsync", note_sync)
    monkeypatch.setattr(t, "atomic_place_new", note_place)
    t.run(*files, tmp_path / "out")
    stage = events[2]
    assert events == ["SCORE.md", "score.json", stage, stage, "placed", tmp_path.name]


@pytest.mark.parametrize("same_size", [False, True])
def test_input_changed_during_the_read_is_refused(
    files: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, same_size: bool
) -> None:
    fstat, calls = os.fstat, [0]

    def meddle(fd: int) -> os.stat_result:
        info = fstat(fd)
        calls[0] += 1
        if calls[0] == 1:
            if same_size:
                os.utime(files[0], ns=(1, 1))
            else:
                files[0].write_bytes(files[0].read_bytes() + b"\n")
        return info

    monkeypatch.setattr(t.os, "fstat", meddle)
    assert t.run(*files, tmp_path / "out")["verdict"] == "REFUSED"
    report = json.loads((tmp_path / "out/score.json").read_bytes())
    assert codes(report) == {"file_unsafe"}
