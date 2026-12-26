"""Anti-slop grades: exact arithmetic against enumeration, grade limits and the SRPS export.

No writer of extractions exists in the repository, so all extractions here are synthetic.
"""

import hashlib
import json
import math
import os
import random
import re
import runpy
import subprocess
import sys
import time
from collections.abc import Callable
from decimal import (
    ROUND_CEILING,
    ROUND_FLOOR,
    ROUND_HALF_DOWN,
    ROUND_HALF_EVEN,
    ROUND_HALF_UP,
    Decimal,
)
from fractions import Fraction
from functools import cache
from itertools import combinations, product
from pathlib import Path
from typing import Any

import pytest

from swarmlab.telemetry import antislop_grader
from swarmlab.telemetry.antislop_grader import (
    MAX_BYTES,
    Catalog,
    SizeError,
    grade_corpus,
    identify,
    mean_fit,
    parse_reported,
    quote_status,
    render,
    run,
    share_fit,
    value_fit,
)
from swarmlab.telemetry.research_pub_verifier import LIMIT
from test_research_pub_verifier import build, check

type Obj = dict[str, Any]
CLI = Path(__file__).resolve().parents[1] / "scripts/grade_research_corpus.py"
HALVES = (ROUND_HALF_UP, ROUND_HALF_EVEN, ROUND_HALF_DOWN)
CUTS = (ROUND_FLOOR, ROUND_CEILING)
TEXT = "We observed that the coordinated swarm solved forty-one of the sixty tasks in time."
UNSPENT: Obj = dict(usd=None, tokens=None, compute_hours=None)
SETUP = dict(prompt="p", model="m", tools="t")


# Arithmetic against full enumeration --------------------------------------------------------


def printed(value: Fraction, decimals: int, rules: tuple[str, ...]) -> set[str]:
    """Independent of the module: round with the decimal library."""
    exact = Decimal(value.numerator) / Decimal(value.denominator)
    return {str(exact.quantize(Decimal(1).scaleb(-decimals), rounding=rule)) for rule in rules}


def expected(text: str, halves: set[str], cuts: set[str], edges: set[str]) -> str:
    if text in halves:
        return "rounded"
    return "cut" if text in cuts else "imprecise" if text in edges else "impossible"


def software(count: float, total: int, factor: int, decimals: int, orders: int = 4) -> set[str]:
    """What real binary64 code prints. Uses Python floats, the module uses exact fractions."""
    scale = 10**decimals

    def calculate(by: int) -> list[float]:
        ways = [count / total * by, count * by / total, 1 / total * count * by, by / total * count]
        return ways[:orders]

    shown = calculate(factor)
    results = set(shown)
    for y in [*(x * scale for x in shown), *calculate(factor * scale)]:
        results |= {end / scale for end in (math.floor(y), math.ceil(y), math.floor(y + 0.5))}
    unit = Decimal(1).scaleb(-decimals)
    return {str(Decimal(x).quantize(unit, rounding=rule)) for x in results for rule in HALVES}


@cache
def added(values: tuple[float, ...]) -> frozenset[float]:
    """The sums of some numbers in every order of adding."""
    if len(values) == 1:
        return frozenset(values)
    sums: set[float] = set()
    for i, j in combinations(range(len(values)), 2):
        rest = [v for k, v in enumerate(values) if k not in (i, j)]
        sums |= added(tuple(sorted([*rest, values[i] + values[j]])))
    return frozenset(sums)


def spreads(score: int, people: int, top: int) -> list[list[int]]:
    if people == 1:
        return [[score]] if score <= top else []
    return [
        [first, *rest]
        for first in range(min(score, top) + 1)
        for rest in spreads(score - first, people - 1, first)
    ]


def grid(decimals: int, top: int) -> list[str]:
    scale = 10**decimals
    return [str(Decimal(i).scaleb(-decimals)) for i in range(top * scale + 1)]


@pytest.mark.parametrize("decimals", [0, 1, 2])
def test_grim_equals_enumeration(decimals: int) -> None:
    seen: set[str] = set()
    for answers in [*range(1, 31), 40, 64, 99, 100, 101]:
        exact = [Fraction(total, answers) for total in range(4 * answers + 1)]
        halves = {s for x in exact for s in printed(x, decimals, HALVES)}
        cuts = {s for x in exact for s in printed(x, decimals, CUTS)}
        edges = {s for k in range(4 * answers + 1) for s in software(k, answers, 1, decimals)}
        for text in grid(decimals, 3):
            fit = mean_fit(parse_reported(text), answers)
            assert fit == expected(text, halves, cuts, edges), (text, answers)
            seen.add(fit)
            if answers >= 10**decimals:
                assert fit == "rounded"
    everything = {"rounded", "cut", "imprecise", "impossible"}
    assert seen == ({"rounded"} if decimals == 0 else everything)


@pytest.mark.parametrize("items", [2, 3, 4, 5, 6, 7])
def test_means_of_several_items_equal_enumeration(items: int) -> None:
    """Also average each person first, for every spread of the score and order of adding."""
    seen: set[str] = set()
    for n in range(1, 6):
        answers = n * items
        scores = range(2 * answers + 1)
        exact = [Fraction(score, answers) for score in scores]
        halves = {s for x in exact for s in printed(x, 2, HALVES)}
        cuts = {s for x in exact for s in printed(x, 2, CUTS)}
        edges = {s for score in scores for s in software(score, answers, 1, 2)}
        for score in scores:
            if Fraction(score * 100, answers).denominator != 1:
                continue  # only a mean without more digits can be printed one step off
            for spread in spreads(score, n, score):
                for total in added(tuple(sorted(x / items for x in spread))):
                    edges |= software(total, n, 1, 2)
        for text in grid(2, 1):
            fit = mean_fit(parse_reported(text), n, items)
            assert fit == expected(text, halves, cuts, edges), (text, n, items)
            seen.add(fit)
    assert {"rounded", "cut", "impossible"} <= seen


@pytest.mark.parametrize(("unit", "decimals"), [(100, 0), (100, 1), (1, 1), (1, 2), (1, 3)])
def test_percentage_equals_enumeration(unit: int, decimals: int) -> None:
    reported = [(text, parse_reported(text)) for text in grid(decimals, unit)]
    for total in (
        [*range(1, 17), 49, 50, 97, 100]
        if decimals < 3 and unit * 10**decimals < 1000
        else range(1, 17)
    ):
        for part in range(total + 1):
            exact = Fraction(unit * part, total)
            halves = printed(exact, decimals, HALVES)
            cuts = printed(exact, decimals, CUTS)
            edges = software(part, total, unit, decimals)
            for text, value in reported:
                fit = value_fit(value, part, total, unit)
                assert fit == expected(text, halves, cuts, edges), (text, part, total)


def share_edges(count: int, decimals: int, factor: int) -> set[tuple[str, ...]]:
    """Shares that real code prints one step off, all too low or all too high."""
    whole = factor * 10**decimals
    texts = [str(Decimal(i).scaleb(-decimals)) for i in range(whole + 2)]
    rows: set[tuple[str, ...]] = set()
    for way in (-1, 1):
        off = [
            i
            for i in range(1, whole + 1)
            if texts[i + way] in software(i, whole, factor, decimals, 2)
        ]
        some = [*off, 0] if way == 1 else off
        for row in product(some, repeat=count - 1):
            last = whole - sum(row)
            if last in some:
                choices = [[texts[i + way]] if i else [texts[0]] for i in (*row, last)]
                rows |= set(product(*choices))
    return rows


def test_shares_equal_enumeration() -> None:
    """Three shares of 1 with one decimal. Sixtieths hold a solution whenever one exists."""
    halves: set[tuple[str, ...]] = set()
    cuts: set[tuple[str, ...]] = set()
    half = [printed(Fraction(i, 60), 1, HALVES) for i in range(61)]
    cut = [printed(Fraction(i, 60), 1, CUTS) for i in range(61)]
    for a in range(61):
        for b in range(61 - a):
            halves.update(product(half[a], half[b], half[60 - a - b]))
            cuts.update(product(cut[a], cut[b], cut[60 - a - b]))
    texts = [str(Decimal(i).scaleb(-1)) for i in range(14)]
    counts = dict(rounded=0, cut=0, impossible=0)
    edges = share_edges(3, 1, 1)
    for row in product(texts, repeat=3):
        fit = share_fit([parse_reported(x) for x in row], 1)
        wanted = "rounded" if row in halves else "cut" if row in cuts else "impossible"
        if wanted == "impossible" and row in edges:
            wanted = "imprecise"
        assert fit == wanted, row
        counts[fit] += 1
    assert all(counts.values())


def test_two_shares_equal_enumeration() -> None:
    """Two shares can miss the whole by exactly their rounding, which is still possible."""
    halves: set[tuple[str, ...]] = set()
    cuts: set[tuple[str, ...]] = set()
    for i in range(61):
        a, b = Fraction(i, 60), Fraction(60 - i, 60)
        halves.update(product(printed(a, 1, HALVES), printed(b, 1, HALVES)))
        cuts.update(product(printed(a, 1, CUTS), printed(b, 1, CUTS)))
    assert {("0.4", "0.5"), ("0.5", "0.6")} <= halves
    for row in product([str(Decimal(i).scaleb(-1)) for i in range(14)], repeat=2):
        wanted = "rounded" if row in halves else "cut" if row in cuts else "impossible"
        if wanted == "impossible" and row in share_edges(2, 1, 1):
            wanted = "imprecise"
        assert share_fit([parse_reported(x) for x in row], 1) == wanted, row


def test_shares_one_step_off_need_software_that_prints_them() -> None:
    """All pairs in tenths of a percent whose true shares are exactly one step away."""
    edges = share_edges(2, 1, 100)
    fits: list[str] = []
    for way in (-1, 1):
        for i in range(1, 1000):
            row = tuple(str(Decimal(x + way).scaleb(-1)) for x in (i, 1000 - i))
            fits.append(share_fit([parse_reported(x) for x in row], 100))
            assert fits[-1] == ("imprecise" if row in edges else "impossible"), row
    assert 0 < fits.count("imprecise") < 100


def test_binary_float_software_is_never_accused() -> None:
    for n in range(1, 101):
        for total in range(2 * n + 1):
            for decimals in (1, 2, 3):
                for text in (
                    f"{total / n:.{decimals}f}",
                    f"{round(total / n, decimals):.{decimals}f}",
                    f"{int(total / n * 10**decimals + 0.5) / 10**decimals:.{decimals}f}",
                ):
                    assert mean_fit(parse_reported(text), n) == "rounded", (text, n)
                cut = f"{int(total / n * 10**decimals) / 10**decimals:.{decimals}f}"
                assert mean_fit(parse_reported(cut), n) != "impossible", (cut, n)
                if total <= n:
                    cut = f"{int(total / n * 100 * 10**decimals) / 10**decimals:.{decimals}f}"
                    assert value_fit(parse_reported(cut), total, n, 100) != "impossible"
                    for text in software(total, n, 100, decimals):
                        fit = value_fit(parse_reported(text), total, n, 100)
                        assert fit != "impossible", (text, total, n)


def test_large_binary_float_means_warn_and_small_ones_reject() -> None:
    """Sums and divisions in binary64, at sizes where nine decimals show the error."""
    seen: set[str] = set()
    for base in (10**6, 10**9, 10**11):
        for n in (3, 7, 11, 49, 97, 1000):
            for total in (base * n + 1, base * n + n // 2, base * n + n - 1):
                for negative in (False, True):
                    value = -total / n if negative else total / n
                    fit = mean_fit(parse_reported(f"{value:.9f}", signed=True), n)
                    assert fit != "impossible", (total, n)
                    seen.add(fit)
    assert seen == {"rounded", "imprecise"}
    # 1000000000.333333373 is what binary64 prints. Its neighbours are not.
    assert mean_fit(parse_reported("1000000000.333333373"), 3) == "imprecise"
    assert mean_fit(parse_reported("1000000000.333333375"), 3) == "impossible"
    assert mean_fit(parse_reported("1000000000.333334000"), 3) == "impossible"
    # Above 2**53 only the largest possible error decides: 5 answers, 13 * 2**-52 of the result.
    assert mean_fit(parse_reported("999999999999.500000000"), 2**15) == "rounded"
    assert mean_fit(parse_reported("999999999999.300010000"), 10**4 - 1) == "score_limit"
    assert mean_fit(parse_reported("5.190000000"), 28) == "impossible"
    assert mean_fit(parse_reported("0.333333343"), 3) == "impossible"  # binary32


def test_averages_of_people_can_be_one_step_off() -> None:
    """Three people with 3, 4 and 2 points on three items have a mean of 1, printed as 0.99."""
    total = 3 / 3 + 4 / 3 + 2 / 3
    assert total < 3 and int(total / 3 * 100) == 99
    assert mean_fit(parse_reported("0.99"), 3, 3) == "imprecise"
    assert "0.99" not in software(9, 9, 1, 2)
    assert mean_fit(parse_reported("0.99"), 9) == "impossible"
    assert mean_fit(parse_reported("0.99"), 3, 4) == "impossible"


@pytest.mark.parametrize("items", [3, 5, 6, 7])
def test_average_sums_equal_every_order_of_adding(items: int) -> None:
    for people in range(1, 6):
        for score in range(1, 11):
            wanted: set[float] = set()
            for spread in spreads(score, people, score):
                wanted |= added(tuple(sorted(x / items for x in spread)))
            sums = antislop_grader._average_sums(score, people, items)
            assert sums is not None
            assert {float(x) for x in sums} == wanted, (score, people)


def test_ways_are_counted() -> None:
    """54 points for 4 people have few pairs, but too many ways to add them."""
    assert antislop_grader.MAX_WAYS > 54 * 53 // 2
    assert antislop_grader._average_sums(54, 4, 3) is None
    assert antislop_grader._average_sums(20, 4, 3) is not None
    # Two people have exactly score * (score - 1) / 2 ways: 9870 and 10011.
    assert antislop_grader._average_sums(141, 2, 3) is not None
    assert antislop_grader._average_sums(142, 2, 3) is None


def test_means_beyond_the_simulation_name_the_limit() -> None:
    figure = parse_reported("0.19")
    assert mean_fit(figure, 5, 3) == "impossible"
    assert mean_fit(figure, 5, 3, frozenset({(3, 5, 3)})) == "impossible"
    assert mean_fit(figure, 5, 3, frozenset()) == "source_limit"
    assert mean_fit(parse_reported("4.49"), 4, 3) == "way_limit"  # 54 points
    assert mean_fit(parse_reported("100.99"), 3, 3) == "way_limit"  # 909 points
    # Zero and exact averages need no simulation.
    assert mean_fit(parse_reported("0.01"), 10, 3, frozenset()) == "impossible"
    assert mean_fit(figure, 5, 4, frozenset()) == "impossible"
    assert mean_fit(parse_reported("0.99"), 49, 1, frozenset()) == "imprecise"


def test_the_sign_of_a_mean_is_kept() -> None:
    """Adding 0.5 to -5000000333333333 gives an even number, not the mirror image."""
    scaled = (-5000000 - 5000000 - 5000001) / 3 * 10**9
    assert f"{math.floor(scaled + 0.5) / 10**9:.9f}" == "-5000000.333333332"
    for text, fit in (
        ("-5000000.333333332", "imprecise"),
        ("5000000.333333332", "impossible"),
        ("5000000.333333333", "rounded"),
        ("-5000000.333333333", "rounded"),
        ("-5000000.333333331", "impossible"),
    ):
        assert mean_fit(parse_reported(text, signed=True), 3) == fit, text
    for sign in (1, -1):
        for n in (3, 7, 11):
            for total in range(4500000 * n + 1, 4500000 * n + n):
                for text in software(sign * total, n, 1, 9):
                    fit = mean_fit(parse_reported(text, signed=True), n)
                    assert fit != "impossible", (text, n)


def test_fine_shares_depend_on_the_counts() -> None:
    counts = (3282438393, 1514561607)
    texts = [f"{math.ceil(float(x) * 10**11 / sum(counts)) / 10**9:.9f}" for x in counts]
    assert texts == ["68.426900001", "31.573100001"]
    assert share_fit([parse_reported(x) for x in texts], 100) == "share_limit"


@pytest.mark.parametrize(
    ("texts", "whole", "fit"),
    [
        (["49.999", "49.999"], 100, "impossible"),
        (["49.9999", "49.9999"], 100, "share_limit"),
        (["49.9", "49.999"], 100, "impossible"),
        (["49.9", "49.9999"], 100, "share_limit"),
        (["0.49999", "0.49999"], 1, "impossible"),
        (["0.499999", "0.499999"], 1, "share_limit"),
        # Only the shares that are one step off count, not an exact zero.
        (["51", "51", "0.0000"], 100, "impossible"),
        (["101", "0.0000"], 100, "impossible"),
        (["0.51", "0.51", "0.000000"], 1, "impossible"),
        (["1.01", "0.000000"], 1, "impossible"),
        (["50.0001", "50.0001", "0.0000"], 100, "share_limit"),
        (["0.499999", "0.4999"], 1, "share_limit"),
        # More than one step off is impossible at any precision.
        (["49.9998", "49.9999"], 100, "impossible"),
        (["40.000000000", "50.000000000"], 100, "impossible"),
        (["0.499999998", "0.499999999"], 1, "impossible"),
        (["33.333333333"] * 3, 100, "rounded"),
    ],
)
def test_share_limit_starts_at_a_fixed_precision(texts: list[str], whole: int, fit: str) -> None:
    assert share_fit([parse_reported(x) for x in texts], whole) == fit


def test_shares_below_the_limit_do_not_depend_on_the_counts() -> None:
    """At the finest simulated step, any total up to 10**10 prints what the fraction prints."""
    chooser = random.Random(39)
    for _ in range(3000):
        share = chooser.randint(1, 99_999)
        scale = 10**5 // math.gcd(share, 10**5)
        times = chooser.randint(1, 10**10 // scale)
        reduced = software(share * scale // 10**5, scale, 100, 3, 2)
        assert software(share * scale // 10**5 * times, scale * times, 100, 3, 2) == reduced


def test_rounding_ties_and_known_cases() -> None:
    # 1/8 = 0.125: half up gives 0.13, half even and half down 0.12.
    assert [mean_fit(parse_reported(x), 8) for x in ("0.12", "0.13", "0.14")] == [
        "rounded",
        "rounded",
        "impossible",
    ]
    # Brown and Heathers: a mean of 5.19 from 28 whole numbers is impossible.
    assert mean_fit(parse_reported("5.19"), 28) == "impossible"
    assert mean_fit(parse_reported("5.18"), 28) == "rounded"
    assert mean_fit(parse_reported("5.19"), 28 * 4) == "rounded"
    # The printed digits matter.
    assert mean_fit(parse_reported("2.5"), 11) == "rounded"
    assert mean_fit(parse_reported("2.50"), 11) == "impossible"
    assert mean_fit(parse_reported("-0.33", signed=True), 3) == "rounded"
    assert mean_fit(parse_reported("-0.35", signed=True), 3) == "impossible"
    # 2/3 cut off is 0.66.
    assert value_fit(parse_reported("0.66"), 2, 3, 1) == "cut"
    third = [parse_reported("33.3")] * 3
    assert share_fit(third, 100) == "rounded"
    assert share_fit([parse_reported("33.33")] * 3, 100) == "rounded"
    assert share_fit([*third[:2], parse_reported("33.0")], 100) == "impossible"
    assert share_fit([*third[:2], parse_reported("33.1")], 100) == "impossible"


@pytest.mark.parametrize(
    "bad",
    [
        "",
        ".",
        "1.",
        "01.5",
        "+1",
        "-1",
        "1e3",
        "NaN",
        "1,5",
        "1,234",
        "1 23",
        "12 34.5",
        "1 234\u2009567",
        "1234 567",
        "0 123",
        "\u22121",
        "50%",
        " 1",
        "1\n",
        "\u0661",
        "1/2",
        "0." + "1" * 10,
        1.5,
        2,
        None,
        True,
    ],
)
def test_reported_text_is_strict(bad: object) -> None:
    with pytest.raises(ValueError, match="invalid input"):
        parse_reported(bad)


def test_reported_text_keeps_every_digit() -> None:
    assert parse_reported("1.500000001").value == Fraction(1500000001, 10**9)
    assert parse_reported(".25") == parse_reported("0.25")
    assert parse_reported("2.50").step == Fraction(1, 100)


def test_typographic_minus_and_grouped_digits() -> None:
    assert parse_reported("\u22122.50", signed=True) == parse_reported("-2.50", signed=True)
    for space in " \u00a0\u2009\u202f":
        grouped = parse_reported(f"12{space}345{space}678.90")
        assert grouped == parse_reported("12345678.90")
        assert grouped.text == "12345678.90"


# Corpus fixtures ----------------------------------------------------------------------------


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def put(path: Path, raw: bytes) -> None:
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(raw)
    path.chmod(0o644)


def rigor(**changes: Any) -> Obj:
    base: Obj = dict(
        treatment=dict(SETUP),
        baseline=dict(SETUP, matched_budget=True),
        declared_differences=[],
        seeds=2,
        ablation_present=True,
        spend=dict(UNSPENT, usd="1.25"),
    )
    return base | changes


class Corpus:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.manifest: list[Obj] = []
        self.extractions: list[Obj] = []
        root.mkdir()

    def add(self, name: str, text: str = "", **changes: Any) -> Obj:
        raw = (text or f"text of {name}").encode()
        digest = sha(raw)
        self.manifest.append(
            dict(
                source_id=name,
                source_kind="paper",
                canonical_locator=f"doi:10.1000/{name}",
                content_sha256=digest,
                retrieved_at_utc="2026-12-24T00:00:00Z",
                evidence_tier="computational_benchmark",
            )
        )
        e: Obj = dict(
            schema="srps-extraction/v1",
            source_id=name,
            content_sha256=digest,
            text_format="plain",
            claim_type="computational",
            replication_status="replicated",
            citations=[],
            statistics=[],
            rigor=rigor(),
        )
        self.extractions.append(e | changes)
        put(self.root / "texts" / f"{digest}.txt", raw)
        return self.extractions[-1]

    def save(self) -> Path:
        put(self.root / "corpus_manifest.json", json.dumps(self.manifest).encode())
        for source, e in zip(self.manifest, self.extractions, strict=True):
            put(
                self.root / "extractions" / f"{source['content_sha256']}.json",
                json.dumps(e).encode(),
            )
        return self.root


@pytest.fixture
def corpus(tmp_path: Path) -> Corpus:
    return Corpus(tmp_path / "corpus")


def index_file(root: Path, coverage: str = "complete", *entries: str) -> tuple[Path, str]:
    raw = json.dumps(
        dict(schema="srps-bibliography/v1", coverage=coverage, entries=list(entries))
    ).encode()
    put(root / "index.json", raw)
    return root / "index.json", sha(raw)


def codes(row: Obj, level: str) -> list[str]:
    return [f["code"] for f in row[level]]


def one(corpus: Corpus, *index: Any) -> tuple[Obj, Obj | None]:
    report, audit = grade_corpus(corpus.save(), *index)
    return report["sources"][0], audit[0] if audit else None


def mean(value: Any = "2.50", n: Any = 2, items: Any = 1, applies: Any = True) -> Obj:
    return dict(kind="mean", mean=value, n=n, items=items, is_integer_scale=applies)


def percentage(
    part: Any, total: Any, reported: str, unit: str = "percent", applies: Any = True
) -> Obj:
    return dict(
        kind="percentage",
        numerator=part,
        denominator=total,
        reported=reported,
        unit=unit,
        is_unweighted=applies,
    )


def count_sum(parts: list[Any], total: Any, applies: Any = True) -> Obj:
    return dict(kind="count_sum", parts=parts, total=total, exclusive_and_complete=applies)


def share_sum(parts: list[Any], applies: Any = True, unit: str = "percent") -> Obj:
    return dict(kind="share_sum", parts=parts, unit=unit, exclusive_and_complete=applies)


# Grades -------------------------------------------------------------------------------------


def test_healthy_control_is_grade_a(corpus: Corpus) -> None:
    corpus.add(
        "a",
        statistics=[
            mean(),
            percentage(1, 3, "33.3"),
            count_sum([1, 2], 3),
            share_sum(["33.3", "33.3", "33.3"]),
        ],
        citations=[dict(citation_id="b", quote="the coordinated swarm solved forty-one")],
    )
    corpus.add("b", TEXT, claim_type="other", rigor=None)
    report, audit = grade_corpus(corpus.save())
    assert report["verdict"] == "NO_REJECTIONS"
    assert [r["grade"] for r in report["sources"]] == ["GRADE_A", "GRADE_A"]
    assert report["sources"][0]["checked"] == dict(
        citations=1, quotes=1, statistics=4, not_applicable=0, not_testable=0, not_simulated=0
    )
    assert audit[0] == dict(
        source_id="a",
        phantom_citations_found=0,
        stat_inconsistency_flags=[],
        ablation_present=True,
        replication_status="replicated",
        slop_verdict="pass",
    )
    assert audit[1]["ablation_present"] is False


@pytest.mark.parametrize(
    ("row", "code"),
    [
        (mean("5.19", 28), "impossible_mean"),
        (percentage(1, 3, "34.0"), "impossible_percentage"),
        (percentage(1, 3, "0.35", "proportion"), "impossible_percentage"),
        (percentage(4, 3, "133.3"), "part_exceeds_whole"),
        (percentage(None, 4, "150"), "percentage_exceeds_whole"),
        (percentage(None, 4, "100.1"), "percentage_exceeds_whole"),
        (percentage(None, 4, "1.01", "proportion"), "percentage_exceeds_whole"),
        (count_sum([1, 2], 4), "impossible_count_sum"),
        (count_sum([1, 2], 2), "impossible_count_sum"),
        (count_sum([5, None], 4), "impossible_count_sum"),
        (share_sum(["50.0", "49.0"]), "impossible_share_sum"),
        (share_sum(["60", "60", None]), "impossible_share_sum"),
        (share_sum(["0.5", "0.8"], unit="proportion"), "impossible_share_sum"),
    ],
)
def test_impossible_figures_reject(corpus: Corpus, row: Obj, code: str) -> None:
    corpus.add("a", statistics=[mean(), row])
    graded, audit = one(corpus)
    assert graded["grade"] == "GRADE_C_SLOP"
    assert codes(graded, "reject") == [code]
    assert audit is not None
    assert audit["stat_inconsistency_flags"] == [f"{code}:1"]
    assert graded["reject"][0]["target"] == "statistics[1]"
    assert audit["slop_verdict"] == "reject"
    # The same figure is no accusation when the condition is not met or not known.
    condition = next(
        k for k in row if k in ("is_integer_scale", "is_unweighted", "exclusive_and_complete")
    )
    for value, grade in ((False, "GRADE_A"), (None, "GRADE_B_RETEST")):
        corpus.extractions[0]["statistics"] = [dict(row, **{condition: value})]
        assert one(corpus)[0]["grade"] == grade


@pytest.mark.parametrize(
    ("row", "fit"),
    [
        # Real calculations, each cut off after a binary64 error.
        (percentage(29, 50, str(int(29 / 50 * 100))), "imprecise"),
        (percentage(97, 97, str(int(100 / 97 * 97))), "imprecise"),
        (percentage(49, 49, str(int(1 / 49 * 49 * 100))), "imprecise"),
        (mean(str(int(1 / 49 * 49 * 100) / 100), 49), "imprecise"),
        (mean(str(int(29 / 50 * 100) / 100), 50), "imprecise"),
        # One step away, but no supported calculation prints it.
        (percentage(1, 5, "19"), "impossible"),
        (percentage(1, 5, "21"), "impossible"),
        (percentage(1, 2, "49"), "impossible"),
        (percentage(3, 3, "99"), "impossible"),
        (percentage(29, 50, "59"), "impossible"),
        (percentage(29, 50, "56"), "impossible"),
        (percentage(0, 97, "1"), "impossible"),
        (mean("0.19", 5), "impossible"),
        (mean("0.49", 2), "impossible"),
        (mean("0.01", 10, 2), "impossible"),
        (mean("0.01", 10, 3), "impossible"),
        (mean("0.49", 10, 2), "impossible"),
        (mean("0.51", 10, 2), "impossible"),
        (share_sum(["19", "79"]), "impossible"),
        (share_sum(["49", "49"]), "impossible"),
        (share_sum(["28", "70"]), "impossible"),
        (share_sum(["17.2", "82.6"]), "imprecise"),
    ],
)
def test_one_step_away_needs_a_calculation_that_prints_it(
    corpus: Corpus, row: Obj, fit: str
) -> None:
    corpus.add("a", statistics=[row])
    graded, _ = one(corpus)
    warned = codes(graded, "warn") == ["float_precision_unclear"]
    assert (graded["grade"], warned) == (
        ("GRADE_B_RETEST", True) if fit == "imprecise" else ("GRADE_C_SLOP", False)
    )


@pytest.mark.parametrize(
    "row",
    [
        mean("5.19", None),
        mean("5.19", 28, None),
        mean("5.19", 0),
        percentage(None, 3, "34"),
        percentage(None, 4, "100"),
        percentage(None, 4, "100.00"),
        percentage(None, 4, "1", "proportion"),
        percentage(None, 4, "1.000", "proportion"),
        percentage(None, 0, "150"),
        percentage(None, None, "150"),
        percentage(4, None, "150"),
        percentage(0, 0, "0"),
        count_sum([1, None], 4),
        count_sum([4, None], 4),
        count_sum([1, 2], None),
        share_sum(["50", None]),
    ],
)
def test_unstated_figures_warn(corpus: Corpus, row: Obj) -> None:
    corpus.add("a", statistics=[row])
    graded, audit = one(corpus)
    assert codes(graded, "warn") == ["not_testable"]
    assert audit is not None and audit["slop_verdict"] == "warn"


def test_scale_with_several_items_is_not_accused(corpus: Corpus) -> None:
    corpus.add("a", statistics=[mean("5.19", 28, 4)])
    assert one(corpus)[0]["grade"] == "GRADE_A"
    corpus.extractions[0]["statistics"] = [mean("5.19", 28, 1)]
    assert one(corpus)[0]["grade"] == "GRADE_C_SLOP"


def test_rows_that_do_not_apply_use_no_budget(corpus: Corpus) -> None:
    corpus.add("a")
    target = mean("0.19", 5, 3)
    for applies in (False, None):
        padding = [mean(f"{j}.99", 3, 3, applies) for j in range(80)]
        for rows in ([target], [*padding, target], [target, *padding], [target, *padding, target]):
            corpus.extractions[0]["statistics"] = rows
            graded, audit = one(corpus)
            assert codes(graded, "reject") == ["impossible_mean"] * rows.count(target)
            assert audit is not None
            assert audit["stat_inconsistency_flags"] == [f"impossible_mean:{rows.count(target)}"]
            assert graded["checked"]["not_simulated"] == 0


def low_cases(applies: Any) -> list[Obj]:
    """Means one step below 1 point for n people and 5 items. Their cases come first."""
    people = sorted(2**a * 5**b for a in range(9) for b in range(8) if 1 < 2**a * 5**b < 10**6)
    return [mean(f"0.{10**9 // (5 * n) - 1:09d}", n, 5, applies) for n in people]


def test_only_applicable_rows_can_push_a_case_out(corpus: Corpus) -> None:
    corpus.add("a")
    target = mean("0.19", 5, 3)
    many_ways = mean("100.99", 3, 3)  # 909 points: the estimate alone rules it out
    assert len(low_cases(True)) > 50
    for applies in (False, None, True):
        for rows in (
            [*low_cases(applies), target, many_ways],
            [many_ways, target, *low_cases(applies)],
        ):
            corpus.extractions[0]["statistics"] = rows
            graded, _ = one(corpus)
            where = {f["target"]: f["code"] for f in graded["reject"] + graded["warn"]}
            found = where[f"statistics[{rows.index(target)}]"]
            assert found == ("not_simulated_source_limit" if applies else "impossible_mean")
            # That row never competes for a place, so its own limit stays the reason.
            assert where[f"statistics[{rows.index(many_ways)}]"] == "not_simulated_way_limit"


def test_exactly_fifty_cases_are_simulated(corpus: Corpus) -> None:
    """51 rows need one case each: one point for n people. The most people come last."""
    rows = low_cases(True)[:51]
    people = [row["n"] for row in rows]
    assert people == sorted(set(people))
    wanted = {(1, n, 5) for n in people[:50]}
    corpus.add("a")
    for chosen in (rows, rows[::-1], rows * 2, [rows[-1], *rows, rows[-1]]):
        assert antislop_grader._admit(chosen) == wanted
        corpus.extractions[0]["statistics"] = chosen
        graded, _ = one(corpus)
        skipped = [f["target"] for f in graded["warn"] if f["code"] == "not_simulated_source_limit"]
        assert skipped == [f"statistics[{i}]" for i, row in enumerate(chosen) if row == rows[-1]]
    corpus.extractions[0]["statistics"] = rows[:50] * 2
    assert "not_simulated_source_limit" not in codes(one(corpus)[0], "warn")


def test_the_case_limit_does_not_depend_on_the_order(corpus: Corpus) -> None:
    """Means one step below an exact mean of n people and 3 items need one case each."""
    cases = sorted(
        (score, n) for n in range(2, 17) for score in range(1, 40) if score * 100 % (3 * n) == 0
    )
    rows = [mean(str(Decimal(k * 100 // (3 * n) - 1).scaleb(-2)), n, 3) for k, n in cases]
    assert len(cases) > 60
    corpus.add("a")

    def grade(chosen: list[Obj]) -> dict[str, set[str]]:
        corpus.extractions[0]["statistics"] = chosen
        graded, _ = one(corpus)
        result: dict[str, set[str]] = {json.dumps(row): set() for row in chosen}
        for finding in graded["reject"] + graded["warn"]:
            number = int(finding["target"][len("statistics[") : -1])
            result[json.dumps(chosen[number])].add(finding["code"])
        return result

    limit = "not_simulated_source_limit"
    assert not any(limit in found for found in grade(rows[:50]).values())
    first = grade(rows)
    assert all(len(found) == 1 for found in first.values())
    assert [row for row in rows if first[json.dumps(row)] == {limit}]
    assert all(first[json.dumps(row)] != {limit} for row in rows[:40])
    assert {"impossible_mean"} in first.values()
    # Another order, and every row three times: the same answer for every row.
    mixed = random.Random(39).sample(rows, len(rows))
    for other in (rows[::-1], mixed, rows * 3, mixed + rows):
        assert grade(other) == first


@pytest.mark.parametrize(
    ("row", "code"),
    [
        (mean("999999999999.300010000", 9999), "not_simulated_score_limit"),
        (mean("4.49", 4, 3), "not_simulated_way_limit"),
        (share_sum(["49.9999", "49.9999"]), "not_simulated_share_limit"),
    ],
)
def test_figures_that_are_not_simulated_say_so(corpus: Corpus, row: Obj, code: str) -> None:
    corpus.add("a", statistics=[row, mean()])
    graded, audit = one(corpus)
    assert (graded["grade"], codes(graded, "warn")) == ("GRADE_B_RETEST", [code])
    assert graded["warn"][0]["detail"].startswith("Not simulated: ")
    assert (graded["checked"]["statistics"], graded["checked"]["not_simulated"]) == (1, 1)
    assert audit is not None and audit["stat_inconsistency_flags"] == []


def test_honest_float_mean_warns(corpus: Corpus) -> None:
    assert f"{3000000001 / 3:.9f}" == "1000000000.333333373"
    corpus.add("a", statistics=[mean("1000000000.333333373", 3), percentage(29, 50, "57")])
    graded, audit = one(corpus)
    assert codes(graded, "warn") == ["float_precision_unclear"] * 2
    assert audit is not None and audit["slop_verdict"] == "warn"


def test_audit_counts_figures_and_grades_list_them(corpus: Corpus) -> None:
    many = [mean("5.19", 28)] * 3000 + [count_sum([1], 2)] * 2
    corpus.add("a", statistics=many)
    report, audit = grade_corpus(corpus.save())
    assert audit[0]["stat_inconsistency_flags"] == [
        "impossible_count_sum:2",
        "impossible_mean:3000",
    ]
    assert len(report["sources"][0]["reject"]) == 3002
    assert len(render(report, audit)["anti_slop_audit.json"]) < 1000


def test_cut_off_figure_warns(corpus: Corpus) -> None:
    corpus.add("a", statistics=[percentage(2, 3, "66.6")])
    graded, _ = one(corpus)
    assert (graded["grade"], codes(graded, "warn")) == ("GRADE_B_RETEST", ["fits_only_if_cut_off"])


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        (dict(baseline=None), "no_baseline"),
        (dict(baseline=dict(SETUP, matched_budget=False)), "no_matched_budget"),
        (dict(seeds=1), "single_seed"),
        (dict(seeds=0), "single_seed"),
        (dict(seeds=None), "seeds_not_stated"),
        (dict(ablation_present=False), "no_ablation"),
        (dict(spend=UNSPENT), "no_spend"),
        *(
            (dict(treatment=dict(SETUP, **{name: "other"})), f"undeclared_{name}_difference")
            for name in SETUP
        ),
        (dict(treatment=dict(SETUP, model=None)), "model_not_stated"),
        (dict(baseline=dict(SETUP, tools=None, matched_budget=True)), "tools_not_stated"),
    ],
)
def test_missing_rigor_warns(corpus: Corpus, changes: Obj, code: str) -> None:
    corpus.add("a", rigor=rigor(**changes))
    graded, audit = one(corpus)
    assert (graded["grade"], codes(graded, "warn")) == ("GRADE_B_RETEST", [code])
    assert audit is not None and audit["slop_verdict"] == "warn"


def test_declared_difference_is_clean(corpus: Corpus) -> None:
    corpus.add("a", rigor=rigor(treatment=dict(SETUP, model="x"), declared_differences=["model"]))
    assert one(corpus)[0]["grade"] == "GRADE_A"


@pytest.mark.parametrize(
    ("spend", "found"),
    [
        (dict(usd="free"), ["nominal_spend", "no_spend"]),
        (dict(usd="0"), ["nominal_spend", "no_spend"]),
        (dict(usd="0.00"), ["nominal_spend", "no_spend"]),
        (dict(usd="0.0000001"), ["nominal_spend", "no_spend"]),
        (dict(usd="0.000000101"), []),
        (dict(usd="0", tokens=0, compute_hours="0.0"), ["nominal_spend", "no_spend"]),
        (dict(usd="free", tokens=1), ["nominal_spend"]),
        (dict(tokens=1), []),
        (dict(compute_hours="0.5"), []),
        (dict(tokens=0), ["no_spend"]),
        (dict(compute_hours="0"), ["no_spend"]),
    ],
)
def test_nominal_spend_is_no_disclosure(corpus: Corpus, spend: Obj, found: list[str]) -> None:
    corpus.add("a", rigor=rigor(spend=UNSPENT | spend))
    graded, _ = one(corpus)
    assert codes(graded, "warn") == found
    assert graded["grade"] == ("GRADE_B_RETEST" if found else "GRADE_A")


def test_severe_failure_needs_all_four(corpus: Corpus) -> None:
    worst: Obj = dict(baseline=None, seeds=1, ablation_present=False, spend=UNSPENT)
    corpus.add("a", rigor=rigor(**worst))
    graded, audit = one(corpus)
    assert codes(graded, "reject") == ["severe_methodological_failure"]
    assert audit is not None and audit["stat_inconsistency_flags"] == []
    assert audit["slop_verdict"] == "reject"
    corpus.extractions[0]["rigor"] = rigor(**worst | dict(seeds=None))
    assert one(corpus)[0]["grade"] == "GRADE_C_SLOP"
    for name in worst:
        good = {k: v for k, v in worst.items() if k != name}
        corpus.extractions[0]["rigor"] = rigor(**good)
        assert one(corpus)[0]["grade"] == "GRADE_B_RETEST", name


@pytest.mark.parametrize(
    ("status", "verdict"),
    [
        ("replicated", "pass"),
        ("not_applicable", "pass"),
        ("unverified", "warn"),
        ("failed_replication", "warn"),
    ],
)
def test_replication_status(corpus: Corpus, status: str, verdict: str) -> None:
    corpus.add("a", replication_status=status)
    _, audit = one(corpus)
    assert audit is not None
    assert (audit["replication_status"], audit["slop_verdict"]) == (status, verdict)


# Citations ----------------------------------------------------------------------------------


def test_phantom_needs_a_complete_pinned_index(corpus: Corpus, tmp_path: Path) -> None:
    corpus.add("a", citations=[dict(citation_id="doi:10.5555/ghost", quote=None)] * 2)
    graded, audit = one(corpus)
    assert (graded["grade"], codes(graded, "incomplete")) == (None, ["citation_unresolved"] * 2)
    assert audit is None
    graded, audit = one(corpus, *index_file(tmp_path, "partial", "doi:10.5555/real"))
    assert (graded["grade"], audit) == (None, None)
    graded, audit = one(corpus, *index_file(tmp_path, "complete", "doi:10.5555/real"))
    assert codes(graded, "reject") == ["phantom_citation"] * 2
    assert audit is not None and audit["phantom_citations_found"] == 2
    for coverage in ("partial", "complete"):
        graded, _ = one(corpus, *index_file(tmp_path, coverage, "https://doi.org/10.5555/GHOST"))
        assert graded["grade"] == "GRADE_A"
    # An index that does not match its pin decides nothing.
    path, _ = index_file(tmp_path, "complete", "doi:10.5555/real")
    report, _ = grade_corpus(corpus.save(), path, "0" * 64)
    assert report["verdict"] == "INCOMPLETE"
    assert report["corpus_problems"] == ["bibliography_digest_mismatch"]
    with pytest.raises(ValueError, match="invalid input"):
        grade_corpus(corpus.root, path)


def resolve(corpus: Corpus, tmp_path: Path, cited: str, known: str, place: str) -> str:
    """Grade a citation against one known ID, in the corpus or in a complete index."""
    corpus.manifest.clear()
    corpus.extractions.clear()
    corpus.add("citing-source", citations=[dict(citation_id=cited, quote=None)])
    if place == "corpus":
        corpus.add("other-source")
        corpus.manifest[1]["canonical_locator"] = known
    index = index_file(tmp_path, "complete", *([known] if place == "index" else []))
    row, _ = one(corpus, *index)
    found = codes(row, "reject") + codes(row, "incomplete")
    return found[0] if found else "resolved"


@pytest.mark.parametrize("place", ["corpus", "index"])
@pytest.mark.parametrize(
    ("group", "wanted"),
    [
        (
            [
                "2401.00001",
                "arXiv:2401.00001",
                "arxiv:2401.00001v3",
                "https://arxiv.org/abs/2401.00001v2",
                "https://www.arxiv.org/pdf/2401.00001v1.pdf",
                "10.48550/arXiv.2401.00001",
                "https://doi.org/10.48550/arXiv.2401.00001",
                "arXiv:2401.00001v2 [cs.AI]",
            ],
            "resolved",
        ),
        (["arxiv:math.GT/0309136", "https://arxiv.org/abs/math/0309136v1"], "resolved"),
        (
            [
                "10.1000/AbC",
                "doi:10.1000/abc",
                "https://doi.org/10.1000/abc",
                "http://dx.doi.org/10.1000/ABC",
                "doi: https://doi.org/10.1000/abc",
            ],
            "resolved",
        ),
        # Outside the known hosts only the same text is the same URL.
        (["HTTPS://Example.org:443/a", "https://example.org/a"], "citation_unclear"),
        (["https://example.org", "https://example.org/"], "citation_unclear"),
        # A DOI URL with escapes, empty or dot segments does not name the bare DOI.
        (["10.1000/a%41", "https://doi.org/10.1000/a%41"], "citation_unclear"),
        (["10.1000/a%2Fb", "https://doi.org/10.1000/a%2Fb"], "citation_unclear"),
        (["10.1000/a/b", "https://doi.org/10.1000/a%2Fb"], "citation_unclear"),
        (["10.1000/a/../b", "https://doi.org/10.1000/a/../b"], "citation_unclear"),
        (["10.1000/a/./b", "https://doi.org/10.1000/a/./b"], "citation_unclear"),
        (["10.1000/a//b", "https://doi.org/10.1000/a//b"], "citation_unclear"),
        (["10.1000/a/", "https://doi.org/10.1000/a/"], "citation_unclear"),
        (["10.1000/a\\b", "https://doi.org/10.1000/a\\b"], "citation_unclear"),
        (
            ["10.1000/a/../../10.2000/b", "https://doi.org/10.1000/a/../../10.2000/b"],
            "citation_unclear",
        ),
        (["10.2000/b", "https://doi.org/10.1000/a/../../10.2000/b"], "citation_unclear"),
        (["2401.00001", "https://arxiv.org/abs/x/../2401.00001"], "citation_unclear"),
        (["2401.00001", "https://arxiv.org/abs/2401%2E00001"], "citation_unclear"),
        (["10.1000/a.b", "https://doi.org:443/10.1000/A.b"], "resolved"),
        (["10.1000/a", "https://doi.org:8443/10.1000/a"], "citation_unclear"),
        # Other pages of arxiv.org, and a DOI there, name nothing exactly.
        (["2401.00001", "https://arxiv.org/list/2401.00001"], "citation_unclear"),
        (["10.1000/abc", "https://arxiv.org/abs/10.1000/abc"], "citation_unclear"),
        # Other file types, brackets, user names and a URL inside another one.
        (["10.1000/abc", "https://example.org/files/10.1000_abc.docx"], "citation_unclear"),
        (["10.1000/abc", "(https://example.org/doi/pdf/10.1000/abc.pdf)"], "citation_unclear"),
        (["https://example.org/a", "https://user@example.org/a"], "citation_unclear"),
        (
            ["https://example.org/a", "https://web.example/2020/https://example.org/a"],
            "citation_unclear",
        ),
        # A longer DOI is another work, and a DOI prefix is no arXiv number.
        (["10.1000/abc", "https://doi.org/10.1000/abc/def"], "phantom_citation"),
        (["10.1101_2020.01.02.123456.pdf", "10.1101_2020.01.02.123457.pdf"], "phantom_citation"),
        # Ports are numbers, and escapes are decoded inside their own segment.
        (["https://example.org:8443/a", "https://example.org:08443/a"], "citation_unclear"),
        (["https://example.org:8443/a", "https://example.org:08443/x/%2e./a"], "citation_unclear"),
        (["https://example.org/a", "https://example.org/x%2Fy/../a"], "citation_unclear"),
        (["https://example.org/a", "https://example.org/x%3Fy/../a"], "citation_unclear"),
        (["https://example.org/a", "https://example.org/x%23y/%2E%2e/a"], "citation_unclear"),
        (["https://example.org:8443/a", "https://example.org:8444/a"], "phantom_citation"),
        (["https://example.org:8443/a", "https://example.org/a"], "phantom_citation"),
        (["https://example.org/a", "https://example.org/x%2Fy/../b"], "phantom_citation"),
        (["https://example.org/study", "https://example.org/Study"], "citation_unclear"),
        (["https://example.org/a?v=x", "https://example.org/a?v=X"], "citation_unclear"),
        (["https://example.org/a", "http://example.org/a", "example.org/a"], "citation_unclear"),
        (["https://example.org/a", "https://www.example.org/a/"], "citation_unclear"),
        (
            ["https://example.org/a", "https://example.org/a#s", "https://example.org/a?x=1"],
            "citation_unclear",
        ),
        (
            [
                "10.1000/abc",
                "doi:10.1000/abc.",
                "https://doi.org/10.1000/abc?x=1",
                "doi:10.1000/%61bc",
            ],
            "citation_unclear",
        ),
        (["10.1000/abc", "https://pub.example/doi/10.1000/abc/full"], "citation_unclear"),
        (["2401.00001", "https://reader.example/arxiv/2401.00001"], "citation_unclear"),
        (["math/0309136", "arxiv:math/0309136"], "citation_unclear"),
        (["Smith2020", "smith2020", "Smith 2020"], "citation_unclear"),
        (["M\u00fcller 2020", "Muller 2020"], "citation_unclear"),
        # File names, dot segments and other spellings of a port.
        (["2401.00001", "https://example.org/papers/arxiv-2401.00001v2.pdf"], "citation_unclear"),
        (["2401.00001", "https://example.org/papers/paper.2401.00001.pdf"], "citation_unclear"),
        (["2401.00001", "https://example.org/a_2401.00001_v1.pdf"], "citation_unclear"),
        (["2401.00001", "https://example.org/2401_00001.pdf?x=1"], "citation_unclear"),
        (["arxiv:math/0309136", "https://example.org/arxiv-math-0309136.pdf"], "citation_unclear"),
        (["10.1000/abc", "https://example.org/files/10.1000_abc.pdf"], "citation_unclear"),
        (["https://example.org/a", "https://example.org/x/../a"], "citation_unclear"),
        (["https://example.org/a", "http://example.org:0080/x/%2e%2e/./A?q=1"], "citation_unclear"),
        (["https://example.org/Study", "https://example.org:0443/Study"], "citation_unclear"),
        (["https://example.org/Study", "https://example.org:/Study"], "citation_unclear"),
        (["2401.00001", "https://example.org/arxiv-2401.00002v2.pdf"], "phantom_citation"),
        (["2401.00001", "https://example.org/arxiv-12401.00001.pdf"], "phantom_citation"),
        (["2401.00001", "https://example.org/arxiv-2401.000011.pdf"], "phantom_citation"),
        (["https://example.org/x/a", "https://example.org/x/y/../a"], "citation_unclear"),
        (["https://example.org/a", "https://example.org/x/y/../a"], "phantom_citation"),
        (["https://example.org/x/a", "https://example.org/x/../a"], "phantom_citation"),
        (["https://example.org/a", "https://example.org/x/../b"], "phantom_citation"),
        (["https://example.org/Study", "https://example.org:0444/Study"], "phantom_citation"),
        # Hosts that are not known, spaces and look-alike letters.
        (["2401.00001", "https://dx.arxiv.org/abs/2401.00001"], "citation_unclear"),
        (["10.1000/abc", "https://export.doi.org/10.1000/abc"], "citation_unclear"),
        (["10.1000/abc", "https://doi.org.example/10.1000/abc"], "citation_unclear"),
        (["opaque", " opaque", "opaque ", " opaque "], "citation_unclear"),
        (["2401.00001", " 2401.00001", "2401.00001\u00a0"], "citation_unclear"),
        (["https://example.org/a", "https://example.org/a "], "citation_unclear"),
        (["doi.org/about", "https://doi.org/about"], "citation_unclear"),
        (["arxiv.org/list/x", "https://arxiv.org/list/x"], "citation_unclear"),
        (["arxiv.org/abs/2401.00001", "export.arxiv.org/abs/2401.00001"], "resolved"),
        (["www.doi.org/10.1000/abc", "dx.doi.org/10.1000/abc", "doi:10.1000/abc"], "resolved"),
        # Several differences at once.
        (["2401.00001", "https://doi.org/10.48550/arXiv.2401.00001?ref=abc"], "citation_unclear"),
        (
            ["2401.00001v2", "HTTP://www.arxiv.org:80/PDF/2401.00001.pdf?download=1#p"],
            "citation_unclear",
        ),
        (
            ["https://example.org/Study", "https://example.org:443/Study?utm_source=a"],
            "citation_unclear",
        ),
        (["https://example.org/Study", "http://www.example.org:80/study/#s"], "citation_unclear"),
        (["10.1000/abc", "http://dx.doi.org:80/10.1000/ABC?x=1"], "citation_unclear"),
        (
            ["https://doi.org/10.1000/a?t=ONE", "https://doi.org/10.1000/a?t=one"],
            "citation_unclear",
        ),
        (
            [
                "https://example.org/\u00e9",
                "https://example.org/e\u0301",
                "https://example.org/%C3%A9",
            ],
            "citation_unclear",
        ),
        (["http://doi.org/about", "https://doi.org/about"], "citation_unclear"),
        (["2401.00001", "https://doi.org/2401.00001"], "citation_unclear"),
        (["M\u00fcller", "Mu\u0308ller"], "citation_unclear"),
        (["2401.00001", "https://doi.org/10.48550/arXiv.2401.00002?ref=abc"], "phantom_citation"),
        (
            ["https://example.org/Study", "https://example.org:443/Other?utm_source=a"],
            "phantom_citation",
        ),
        (["10.1000/abc", "https://doi.org:443/10.1000/abd?x=1"], "phantom_citation"),
        (["2401.00001", "2401.00002", "2401.0001"], "phantom_citation"),
        (["10.1000/abc", "10.1000/abcd", "10.1001/abc"], "phantom_citation"),
        (["10.1000/journal/1", "10.1000/journal/2"], "phantom_citation"),
        (["https://example.org/a", "https://example.org/b"], "phantom_citation"),
        (["Smith2020", "Smith2020a", "PMID:12345"], "phantom_citation"),
    ],
)
def test_citation_spellings(
    corpus: Corpus, tmp_path: Path, group: list[str], wanted: str, place: str
) -> None:
    for known in group:
        for cited in group:
            if known != cited:
                assert resolve(corpus, tmp_path, cited, known, place) == wanted, (cited, known)
        assert resolve(corpus, tmp_path, known, known, place) == "resolved"


def doi_spellings(doi: str) -> dict[str, str]:
    """Spellings in reference lists, links and file names, and the answer for the bare DOI."""
    name, path = doi.replace("/", "_"), doi.replace("/", "%2F")
    return {
        doi: "resolved",
        f"doi:{doi}": "resolved",
        f"DOI: {doi}": "resolved",
        f"doi.org/{doi}": "resolved",
        f"dx.doi.org/{doi}": "resolved",
        f"https://doi.org/{doi}": "resolved",
        f"http://dx.doi.org/{doi}": "resolved",
        f"https://www.doi.org/{doi}": "resolved",
        f"https://doi.org/{doi.upper()}": "resolved",
        f"DOI {doi}": "citation_unclear",
        f"({doi})": "citation_unclear",
        f"<https://doi.org/{doi}>": "citation_unclear",
        f"https://doi.org/{doi}.": "citation_unclear",
        f"https://doi.org/{path}": "citation_unclear",
        f"https://doi.org/{doi}?ref=x": "citation_unclear",
        f"https://pub.example/doi/{doi}": "citation_unclear",
        f"https://pub.example/doi/full/{doi}": "citation_unclear",
        f"https://pub.example/article/{doi}/full": "citation_unclear",
        f"https://pub.example/doi/pdf/{doi}": "citation_unclear",
        f"https://pub.example/doi/pdf/{doi}.pdf": "citation_unclear",
        f"https://pub.example/doi/epdf/{doi}?needAccess=true": "citation_unclear",
        f"https://pub.example/content/{doi}v1": "citation_unclear",
        f"https://pub.example/content/{doi}v2.full.pdf+html": "citation_unclear",
        f"https://pub.example/id/{doi}/12345/title-words": "citation_unclear",
        f"https://pub.example/file?id={doi}&type=printable": "citation_unclear",
        f"https://pub.example/x?doi={path}": "citation_unclear",
        f"https://proxy.example/login?url=https://doi.org/{doi}": "citation_unclear",
        f"https://web.example/2020/https://doi.org/{doi}": "citation_unclear",
        f"{name}.pdf": "citation_unclear",
        f"{doi.replace('/', '-')}.pdf": "citation_unclear",
        f"paper_{name}_v2.pdf": "citation_unclear",
        f"https://pub.example/files/{name}-v2.pdf": "citation_unclear",
        f"Smith et al. 2020. Title. https://doi.org/{doi}": "citation_unclear",
        f"Smith (2020), doi:{doi}.": "citation_unclear",
    }


def arxiv_spellings(number: str) -> dict[str, str]:
    """The same for arXiv. Only a new-style number is an ID without its label."""
    name = number.replace("/", "-")
    bare = "citation_unclear" if "/" in number else "resolved"
    return {
        f"arXiv:{number}": "resolved",
        number: bare,
        f"{number}v2": bare,
        f"arXiv: {number}v2": "resolved",
        f"arXiv:{number}v1 [cs.CL]": "resolved",
        f"arxiv.org/abs/{number}": "resolved",
        f"https://arxiv.org/abs/{number}v3": "resolved",
        f"http://www.arxiv.org/pdf/{number}": "resolved",
        f"https://arxiv.org/pdf/{number}v1.pdf": "resolved",
        f"https://arxiv.org/html/{number}v1": "resolved",
        f"https://export.arxiv.org/abs/{number}": "resolved",
        f"10.48550/arXiv.{number}": "resolved",
        f"https://doi.org/10.48550/arXiv.{number}": "resolved",
        f"arXiv {number}": "citation_unclear",
        f"https://arxiv.org/abs/{number}?context=cs": "citation_unclear",
        f"https://arxiv.org/pdf/{number}.pdf#page=2": "citation_unclear",
        f"https://doi.org/10.48550/arXiv.{number}?x=1": "citation_unclear",
        f"https://reader.example/arxiv/{number}": "citation_unclear",
        f"https://reader.example/files/{number}v2.pdf": "citation_unclear",
        f"{name}.pdf": "citation_unclear",
        f"arxiv-{name}v1.pdf": "citation_unclear",
        f"arxiv_{name}_v2.pdf": "citation_unclear",
        f"CoRR abs/{number}": "citation_unclear",
        f"Smith (2020). Title. arXiv preprint arXiv:{number}.": "citation_unclear",
    }


def wrapped_spellings(work: str, prefix: str) -> list[str]:
    """A line break next to any separator of the ID, alone, in a link and in a reference."""
    breaks = [
        f"{work[:cut]}{space}{work[cut:]}"
        for found in re.finditer(r"[/._-]", work)
        for cut, space in ((found.end(), " "), (found.end(), "\u00a0"), (found.start(), " "))
    ]
    return [
        text
        for broken in breaks
        for text in (
            broken,
            f"{prefix}{broken}",
            f"https://pub.example/doi/{broken}",
            f"Smith 2020. Title. doi:{broken}.",
        )
    ]


def wrapped_last(work: str) -> str:
    cut = max(work.rfind(mark) for mark in "/._-") + 1
    return f"{work[:cut]} {work[cut:]}"


def all_spellings(spell: Callable[[str], dict[str, str]], work: str) -> list[str]:
    if spell is arxiv_spellings:
        return [*spell(work), *wrapped_spellings(work, "https://arxiv.org/abs/")]
    return [
        *spell(work),
        *wrapped_spellings(work, "https://doi.org/"),
        f"Smith 2020. doi:{work}. 2020 was a good year",
        f"See https://doi.org/{work}. The next sentence",
        # Links without a scheme, with a line break after the last separator.
        *(f"{host}/{wrapped_last(work)}" for host in ("doi.org", "dx.doi.org", "pub.example/doi")),
    ]


SPELLINGS = [
    (doi_spellings, "10.1000/abc", ["10.1000/abd", "10.1000/abcd", "10.1001/abc"]),
    (doi_spellings, "10.1000/abc.def", ["10.1000/abc.deg", "10.1000/abd.def"]),
    (doi_spellings, "10.1038/nature14539", ["10.1038/nature14540"]),
    (doi_spellings, "10.1126/science.abc1234", ["10.1126/science.abc1235"]),
    (doi_spellings, "10.1371/journal.pone.0123456", ["10.1371/journal.pone.0123457"]),
    (doi_spellings, "10.1016/j.cell.2020.01.001", ["10.1016/j.cell.2020.01.002"]),
    # The same journal, with a neighbouring number and with an unrelated one.
    (
        doi_spellings,
        "10.1093/bio/btaa123",
        ["10.1093/bio/btaa124", "10.1093/bio/completelymadeup", "10.1093/bib/btaa123"],
    ),
    # Chapters of one book.
    (
        doi_spellings,
        "10.1007/978-3-030-12345-6_12",
        ["10.1007/978-3-030-12345-6_13", "10.1007/978-3-030-12345-6_1"],
    ),
    # A year and a number that look like an arXiv number, in two journals.
    (doi_spellings, "10.3389/fpsyg.2012.00123", ["10.3389/fnhum.2012.00123"]),
    (doi_spellings, "10.1101/2020.01.02.123456", ["10.1101/2020.01.02.123457"]),
    (doi_spellings, "10.1002/(sici)1097-0258(1998)17:15", ["10.1002/(sici)1097-0258(1998)17:16"]),
    (arxiv_spellings, "2401.00001", ["2401.00002", "2402.00001"]),
    (arxiv_spellings, "0704.0001", ["0704.0002", "0705.0001"]),
    (arxiv_spellings, "math/0309136", ["math/0309137", "hep-th/0309136"]),
    (arxiv_spellings, "cond-mat.str-el/0309136", ["cond-mat.str-el/0309137"]),
]


@pytest.mark.parametrize("place", ["corpus", "index"])
@pytest.mark.parametrize(("spell", "work", "others"), SPELLINGS)
def test_ordinary_spellings_against_the_plain_id(
    corpus: Corpus,
    tmp_path: Path,
    spell: Callable[[str], dict[str, str]],
    work: str,
    others: list[str],
    place: str,
) -> None:
    known = next(iter(spell(work)))
    exact = spell(work)
    for cited in all_spellings(spell, work):
        wanted = exact.get(cited, "citation_unclear")
        assert resolve(corpus, tmp_path, cited, known, place) == wanted, cited
    for other in others:
        for cited in all_spellings(spell, other):
            assert resolve(corpus, tmp_path, cited, known, place) == "phantom_citation", cited


@pytest.mark.parametrize(("spell", "work", "others"), SPELLINGS)
def test_ordinary_spellings_against_each_other(
    monkeypatch: pytest.MonkeyPatch,
    spell: Callable[[str], dict[str, str]],
    work: str,
    others: list[str],
) -> None:
    """The known ID can be a link or a file name as well. A neighbour is always a phantom."""
    monkeypatch.setattr(antislop_grader, "identify", cache(identify))
    # Both go on after the DOI, so they share a shortened form only.
    open_end = {f"https://pub.example/id/{work}/12345/title-words"}
    open_end.add(f"Smith 2020. doi:{work}. 2020 was a good year")
    for known in all_spellings(spell, work):
        catalog = Catalog([], [antislop_grader.identify(known)], True)
        for cited in all_spellings(spell, work):
            state = catalog.resolve(cited)[0]
            if {known, cited} == open_end:
                assert state == "phantom"
            else:
                assert state in ("found", "similar"), (cited, known)
        for other in others:
            for cited in all_spellings(spell, other):
                assert catalog.resolve(cited)[0] == "phantom", (cited, known)


@pytest.mark.parametrize(
    ("known", "cited", "reason"),
    [
        ("10.1000/abc.2020", "doi:10.1000/abc. 2020 was a good year", "a broken ID or a sentence"),
        ("10.1000/abc", "https://pub.example/doi/10.1000/abc/def", "a link can go on after a DOI"),
        ("10.1093/bio", "https://pub.example/doi/10.1093/bio/btaa123", "the same, for a journal"),
        ("10.1000/abc", "10.1000/abcv2", "an ending that looks like a version"),
        ("10.1000/abc", "10.1000/ab-c", "punctuation is not compared"),
    ],
)
def test_different_works_that_stay_unclear(known: str, cited: str, reason: str) -> None:
    """All accepted exceptions, each with its reason."""
    assert Catalog([], [identify(known)], True).resolve(cited)[0] == "similar", reason


NAR = "https://academic.oup.com/doi/10.1093/nar/"


@pytest.mark.parametrize(
    ("known", "cited", "state"),
    [
        # A hyphen added at a line break, also in a link.
        ("10.1038/nature14539", "https://doi.org/10.1038/natu- re14539", "similar"),
        ("2401.00001", "arXiv:2401.00- 001", "similar"),
        ("2401.00001", "https://arxiv.org/abs/2401.00-\n001", "similar"),
        ("2401.00001", "https://arxiv.org/abs/2401.00- 002", "phantom"),
        # Several breaks, up to the limit.
        ("10.1016/j.cell.2020.01.001", "10.1016/ j. cell. 2020. 01. 001", "similar"),
        ("10.1000/a.b.c.d.e.f.g", "x 10.1000/ a. b. c. d. e. f.g", "similar"),
        ("10.1000/a.b.c.d.e.f.g", "x 10.1000/ a. b. c. d. e. f. g", "phantom"),
        ("10.1016/j.cell.2020.01.001", "https://doi.org/10.1016%2F j.cell.2020.01.001", "similar"),
        # A link without a scheme that is cut after the journal names no article.
        (NAR + "gkad123", "doi.org/10.1093/nar/ gkad124", "phantom"),
        (NAR + "gkad123", "dx.doi.org/10.1093/nar/ gkad124", "phantom"),
        (NAR + "gkad123", "doi.org/10.1093/nar/ gkad123", "similar"),
        (NAR + "gkad123", "dx.doi.org/10.1093/nar/ gkad123", "similar"),
        (NAR + "gkad123", "doi.org/10.1093/nar/gkad123. Accessed 2024", "similar"),
        ("https://example.org/a", "example.org/a. Accessed 2024", "similar"),
        # Neither does one before a plain word, but a whole DOI may end with a slash.
        (NAR + "gkad123", "https://pub.example/doi/10.1093/nar/ madeup. Accessed 2024", "phantom"),
        (NAR + "madeup", "https://pub.example/doi/10.1093/nar/ madeup. Accessed 2024", "similar"),
        ("10.1000/abc", "https://doi.org/10.1000/abc/ Accessed in 2024", "similar"),
        (NAR + "gkad123", "https://pub.example/doi/10.1093/nar/gkad123/ Read in 2024", "similar"),
        (
            "https://pub.example/id/10.1093/nar/gkad123/12345/title",
            "https://pub.example/doi/10.1093/nar/gkad123/ Read in 2024",
            "similar",
        ),
        # An abbreviation or a cut address at the start is not a page that two citations share.
        ("J.Cell 2020, 10.1000/abc", "J.Cell 2021, 10.1000/abd", "phantom"),
        ("arxiv.org/abs/ see 2401. 00001", "arxiv.org/abs/ see 2401. 00002", "phantom"),
        ("arxiv.org/abs/ see 2401. 00001", "arXiv:2401.00001", "similar"),
        # Hyphens at a line break count as joins as well.
        ("10.1016/j.cell.2020.01.001", "Smith, doi:10.- 1016/j.cell. 2020.01.001.", "similar"),
        ("10.1016/j.cell.2020.01.002", "Smith, doi:10.- 1016/j.cell. 2020.01.001.", "phantom"),
        ("10.1000/abcdefg", "https://doi.org/10.1000/a- b- c- d- e- f- g", "similar"),
        ("10.1000/abcdefgh", "https://doi.org/10.1000/a- b- c- d- e- f- g- h", "phantom"),
        ("10.1000/abcdefghi", "https://doi.org/10.1000/a- b- c- d- e- f- g- h- i", "phantom"),
        ("2401.00001", "arXiv:2- 4- 0- 1.0- 0- 0- 01", "similar"),
        ("2401.00001", "arXiv:2- 4- 0- 1.0- 0- 0- 0- 1", "phantom"),
        # The limit does not apply to the citation as a whole.
        ("10.1000/a.b.c.d.e.f.g", "10.1000/ a. b. c. d. e. f. g", "similar"),
        ("10.1000/a.b.c.d.e.f.h", "10.1000/ a. b. c. d. e. f. g", "phantom"),
        # A space without a separator is not repaired.
        ("10.1038/nature14539", "https://doi.org/10.1038/nature 14539", "phantom"),
        # The text after an ID is not part of it.
        ("https://example.org/a", "https://example.org/a. Accessed 2020", "similar"),
        ("https://example.org/b", "https://example.org/a. b", "phantom"),
        ("10.1000/abc", "doi:10.1000/abc. doi:10.1000/def", "similar"),
        ("10.1000/def", "doi:10.1000/abc. doi:10.1000/def", "similar"),
        ("2401.00001", "https://doi.org/10.1000/abc. arXiv:2401.00001", "similar"),
        ("10.1000/abd", "doi:10.1000/abc. 2020 was a good year", "phantom"),
        ("10.1000/2020", "doi:10.1000/abc. 2020 was a good year", "phantom"),
        ("10.1000/abc.2021", "doi:10.1000/abc. 2020 was a good year", "phantom"),
        # A page counts only together with the ID in its query or fragment.
        ("https://example.org/x?id=10.1000/abc", "https://example.org/x?id=10.1000/abd", "phantom"),
        ("https://example.org/x?id=10.1000/abc", "https://example.org/x", "similar"),
        ("https://example.org/x?id=1", "https://example.org/x?id=2", "similar"),
        (
            "https://example.org/x?q=1#10.1000/abc",
            "https://example.org/x?q=1#10.1000/abd",
            "phantom",
        ),
        ("10.1000/abc", "https://example.org/x#10.1000/abc", "similar"),
        # A link without an ID is not repaired, so both name the page before the space.
        ("https://example.org/a. 2020", "https://example.org/a. 2021", "similar"),
        ("https://example.org/a.2020", "https://example.org/a. 2020", "phantom"),
        # Endings before more text, other file types and a full stop after the ending.
        ("10.1000/abc", "https://pub.example/content/10.1000/abcv2/figures", "similar"),
        ("10.1000/abc", "10.1000_abc.rtf", "similar"),
        ("10.1000/abc", "https://example.org/files/10.1000_abc.rtf", "similar"),
        ("10.1000/abd", "10.1000_abc.rtf", "phantom"),
        ("10.1000/abc", "10.1000/abc.rtf", "phantom"),
        ("10.1000/abc", "see 10.1000/abc.pdf.", "similar"),
        # An arXiv DOI inside a text is read, a number after "10." is not an arXiv ID.
        ("2401.00001", "Smith 2024, doi:10.48550/arXiv.2401.00001.", "similar"),
        ("1101.2020", "10.1101.2020", "phantom"),
    ],
)
def test_line_breaks_and_the_text_around(known: str, cited: str, state: str) -> None:
    assert Catalog([], [identify(known)], True).resolve(cited)[0] == state


def test_repaired_ids_never_prove_a_work() -> None:
    for spell, work, _ in SPELLINGS:
        prefix = "https://arxiv.org/abs/" if spell is arxiv_spellings else "https://doi.org/"
        for cited in wrapped_spellings(work, prefix):
            assert identify(cited).exact == ("text", cited)


def test_source_ids_match_exactly(corpus: Corpus, tmp_path: Path) -> None:
    corpus.add("a", citations=[dict(citation_id="Beta", quote=None)])
    corpus.add("beta")
    assert codes(one(corpus, *index_file(tmp_path))[0], "incomplete") == ["citation_unclear"]
    corpus.extractions[0]["citations"][0]["citation_id"] = "beta"
    assert one(corpus, *index_file(tmp_path))[0]["grade"] == "GRADE_A"


def test_long_ids_are_cheap() -> None:
    for text in ("a" * 2000, "10.1111" + ".1" * 990, "10.1000/" + "a/" * 990, "%41" * 660):
        identity = identify("https://example.org/" + text)
        assert len(identity.full | identity.short) < 40


WORDS = "b. c. d. e. f. g. h"


@pytest.mark.parametrize(
    "run", ["-", ".", "_", "/", "(", "\u2010", "%2d", "%20", "a.", "- ", "10.1111."]
)
@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("https://x.org/10.1000/a", WORDS),
        ("https://x.org/10.1000/", ""),
        ("x.org/10.1000/a", WORDS),
        ("10.1000/a", WORDS),
        ("https://x.org/?q=10.1000/a", WORDS),
        ("a", "@"),
        ("", ""),
    ],
)
def test_cost_grows_with_the_length_only(before: str, after: str, run: str) -> None:
    """CPU time of a long and a short text, the best of several. Quadratic work gives about 64."""

    def cost(size: int) -> float:
        text = before + run * (size // len(run)) + after
        times: list[float] = []
        for _ in range(5):
            start = time.process_time()
            for _ in range(2000 // size):
                identify(text)
            times.append((time.process_time() - start) / (2000 // size))
        return min(times)

    assert cost(2000) < 30 * cost(250) + 0.01


@pytest.mark.parametrize(
    ("quote", "status"),
    [
        (TEXT, "verbatim"),
        ("the Coordinated  swarm solved forty\u2010one", "verbatim"),
        ("the coor-\ndinated swarm", "verbatim"),
        ("We observed ... solved forty-one", "verbatim"),
        ("We observed [...] solved [exactly] forty-one", "verbatim"),
        ("solved forty-one ... We observed", "inexact"),
        ("the coordinated swarm solved forty tasks", "inexact"),
        ("coordinated swarm solved forty of one", "absent"),
        ("four words not here", "inexact"),
        ("five words that are absent", "absent"),
        # Combining marks do not end a word: two words and one word.
        (
            "\u0935\u093f\u0936\u094d\u0935\u0935\u093f\u0926\u094d\u092f\u093e\u0932\u092f \u092e\u0947\u0902",
            "inexact",
        ),
        (
            "\u0905\u0928\u0941\u0938\u0902\u0927\u093e\u0928\u0915\u0930\u094d\u0924\u093e\u0913\u0902",
            "inexact",
        ),
        # Hyphens at a line end, single letters, numbers and scripts without spaces.
        ("inter-\nnational co-\noperation agree-\nment", "inexact"),
        ("inter\u00ad\nnational co\u00adoperation agreement", "inexact"),
        ("a b c d e f", "inexact"),
        ("10 20 30 40 50 60", "inexact"),
        ("\u732b\u306e\u624b\u3082\u501f\u308a\u305f\u3044", "inexact"),
        ("don't can't won't", "inexact"),
        # Compatibility forms and case folding must not add letters.
        ("patients enrolled in phase \u2162", "inexact"),
        ("four actual words here \u00df", "inexact"),
        ("four actual words here \ufb01", "inexact"),
        ("four actual words here e\u0301", "inexact"),
        ("four actual words here x2y", "inexact"),
        ("four actual words here gpt4", "inexact"),
        # A vowel sign between two letters does not separate them: five real words.
        (" ".join(["\u0915\u093f\u0924\u093e"] * 5), "absent"),
        ("patients enrolled in phase three", "absent"),
        ("four actual words here stra\u00dfe", "absent"),
        ("the coordinated swarm solved forty\u2010one", "verbatim"),
        # Zero-width joiners do not separate letters, but do not add any.
        (" ".join(["\u0915\u094d\u200d\u0937"] * 5), "absent"),
        (" ".join(["\u0915\u094d\u200d"] * 5), "inexact"),
    ],
)
def test_quote_status(quote: str, status: str) -> None:
    assert quote_status(quote, TEXT) == status


def test_marks_are_compared_but_not_held_against_a_quote() -> None:
    text = "Le mod\u00e8le propos\u00e9 a \u00e9t\u00e9 \u00e9valu\u00e9 deux fois."
    assert quote_status("mode\u0300le propose\u0301 a", text) == "verbatim"
    assert quote_status("Le modele propose a ete evalue deux fois", text) == "inexact"
    # Another vowel sign makes another word, so this is not verbatim.
    assert quote_status("\u092e\u0947\u0902", "\u092e\u0947\u0902") == "verbatim"
    assert quote_status("\u092e\u093e", "\u092e\u0947\u0902") == "inexact"


INDIC = "\u0935\u093f\u0936\u094d\u0935\u0935\u093f\u0926\u094d\u092f\u093e\u0932\u092f \u092e\u0947\u0902"


@pytest.mark.parametrize(
    ("quote", "grade", "count"),
    [
        ("\u0906\u091c " + INDIC, "GRADE_A", 0),
        ("\u0928\u092f\u093e " + INDIC, "GRADE_B_RETEST", 0),
        (" ".join(["\u0905\u0928\u0941\u0938\u0902\u0927\u093e\u0928"] * 5), "GRADE_C_SLOP", 1),
    ],
)
def test_indic_quotes(corpus: Corpus, quote: str, grade: str, count: int) -> None:
    corpus.add("a", citations=[dict(citation_id="b", quote=quote)])
    corpus.add("b", "\u0906\u091c " + INDIC + " \u0938\u092d\u093e \u0939\u0941\u0908\u0964")
    graded, audit = one(corpus)
    assert graded["grade"] == grade
    assert audit is not None and audit["phantom_citations_found"] == count


def test_absent_quote_from_another_arxiv_version_is_open(corpus: Corpus) -> None:
    quote = "this sentence was never written anywhere"
    corpus.add("a", citations=[dict(citation_id="2401.00001v1", quote=quote)])
    corpus.add("b", TEXT)
    corpus.manifest[1]["canonical_locator"] = "https://arxiv.org/abs/2401.00001v2"
    assert codes(one(corpus)[0], "incomplete") == ["quote_other_version"]
    corpus.extractions[0]["citations"][0]["citation_id"] = "arXiv:2401.00001v2"
    assert codes(one(corpus)[0], "reject") == ["quote_not_found"]


def test_work_limit_is_incomplete(corpus: Corpus, monkeypatch: pytest.MonkeyPatch) -> None:
    quotes = [f"this sentence was never written anywhere {c}{c}" for c in "abc"]
    corpus.add("a", citations=[dict(citation_id="b", quote=q) for q in quotes])
    corpus.add("b", TEXT)
    assert codes(one(corpus)[0], "reject") == ["quote_not_found"] * 3
    size = sum(c.isalnum() for c in TEXT)
    # One search for the whole quote and one for each of its three runs of five words.
    for searches, done in ((12, 3), (11, 2), (4, 1), (3, 0)):
        monkeypatch.setattr(antislop_grader, "MAX_SEARCH", searches * size)
        graded, _ = one(corpus)
        assert codes(graded, "reject") == ["quote_not_found"] * done
        assert codes(graded, "incomplete") == ["quote_work_limit"] * (3 - done)


@pytest.mark.parametrize(
    ("quote", "grade", "code"),
    [
        ("this sentence was never written anywhere", "GRADE_C_SLOP", "quote_not_found"),
        ("the coordinated swarm solved forty tasks", "GRADE_B_RETEST", "quote_inexact"),
    ],
)
def test_quotes(corpus: Corpus, quote: str, grade: str, code: str) -> None:
    corpus.add("a", citations=[dict(citation_id="b", quote=quote)])
    other = corpus.add("b", TEXT)
    graded, audit = one(corpus)
    assert graded["grade"] == grade
    assert code in codes(graded, "reject") + codes(graded, "warn")
    assert audit is not None
    assert audit["phantom_citations_found"] == (grade == "GRADE_C_SLOP")
    # Without a readable text with the right digest, nothing is claimed.
    other["text_format"] = "other"
    assert codes(one(corpus)[0], "incomplete") == ["quote_unchecked"]
    other["text_format"] = "plain"
    text = corpus.root / "texts" / f"{other['content_sha256']}.txt"
    put(text, b"changed")
    assert codes(one(corpus)[0], "incomplete") == ["quote_unchecked"]
    text.unlink()
    assert codes(one(corpus)[0], "incomplete") == ["quote_unchecked"]


def test_quote_is_absent_only_if_every_matching_source_was_read(corpus: Corpus) -> None:
    corpus.add("a", citations=[dict(citation_id="b", quote="this was never written anywhere")])
    corpus.add("b", TEXT)
    other = corpus.add("c")
    corpus.manifest[2]["canonical_locator"] = "b"
    assert codes(one(corpus)[0], "reject") == ["quote_not_found"]
    other["text_format"] = "other"
    graded, _ = one(corpus)
    assert (codes(graded, "reject"), codes(graded, "incomplete")) == ([], ["quote_unchecked"])


# Completeness and precedence ----------------------------------------------------------------


@pytest.mark.parametrize("name", ["citations", "statistics", "rigor"])
def test_missing_section_is_not_empty(corpus: Corpus, name: str) -> None:
    corpus.add("a")[name] = None
    graded, audit = one(corpus)
    assert (graded["grade"], codes(graded, "incomplete")) == (None, [f"{name}_not_extracted"])
    assert audit is None


def test_worst_finding_decides(corpus: Corpus) -> None:
    corpus.add("a", citations=None, statistics=[mean("5.19", 28)], rigor=rigor(seeds=1))
    corpus.add("b")
    corpus.add("c")
    root = corpus.save()
    (root / "extractions" / f"{corpus.manifest[1]['content_sha256']}.json").unlink()
    report, audit = grade_corpus(root)
    assert report["verdict"] == "REJECTED_SOURCES"
    assert [r["grade"] for r in report["sources"]] == ["GRADE_C_SLOP", None, "GRADE_A"]
    assert codes(report["sources"][1], "incomplete") == ["extraction_missing"]
    assert report["totals"] == dict(GRADE_A=1, GRADE_B_RETEST=0, GRADE_C_SLOP=1, INCOMPLETE=1)
    assert [a["source_id"] for a in audit] == ["a", "c"]
    for path in (root / "extractions").iterdir():
        path.unlink()
    (root / "extractions").rmdir()
    assert grade_corpus(root)[0]["verdict"] == "INCOMPLETE"


def test_unexpected_extraction_is_reported(corpus: Corpus) -> None:
    corpus.add("a")
    put(corpus.save() / "extractions" / "extra.json", b"{}")
    report, _ = grade_corpus(corpus.root)
    assert (report["verdict"], report["unexpected_extraction_files"]) == ("INCOMPLETE", 1)


@pytest.mark.parametrize(
    ("changes", "code", "place"),
    [
        (dict(schema="other"), "invalid_value", "schema"),
        (dict(source_id="b"), "invalid_value", "source_id"),
        (dict(content_sha256="0" * 64), "invalid_value", "content_sha256"),
        (dict(extra=1), "unknown_field", "extraction"),
        (dict(claim_type="other"), "invalid_value", "rigor"),
        (dict(replication_status="maybe"), "invalid_value", "replication_status"),
        (dict(replication_status=1), "wrong_type", "replication_status"),
        (dict(citations=[dict(citation_id="b")]), "missing_field", "citations[0].quote"),
        (
            dict(citations=[dict(citation_id=" ", quote=None)]),
            "invalid_value",
            "citations[0].citation_id",
        ),
        (
            dict(citations=[dict(citation_id="-", quote=None)]),
            "invalid_value",
            "citations[0].citation_id",
        ),
        (
            dict(citations=[dict(citation_id="b", quote="...")]),
            "invalid_value",
            "citations[0].quote",
        ),
        (dict(statistics="none"), "wrong_type", "statistics"),
        (dict(statistics=[mean(), 1]), "wrong_type", "statistics[1]"),
        (dict(statistics=[dict(kind="median")]), "invalid_value", "statistics[0].kind"),
        (dict(statistics=[mean(None)]), "wrong_type", "statistics[0].mean"),
        (
            dict(statistics=[mean(), mean("5.19", 28), mean("1,5")]),
            "invalid_value",
            "statistics[2].mean",
        ),
        (dict(statistics=[mean(n=True)]), "wrong_type", "statistics[0].n"),
        (dict(statistics=[mean(n=-1)]), "invalid_value", "statistics[0].n"),
        (dict(statistics=[mean(n=2.0)]), "unreadable_json", "extraction"),
        (dict(statistics=[mean(n=10**15 + 1)]), "invalid_value", "statistics[0].n"),
        (dict(statistics=[mean(applies=1)]), "wrong_type", "statistics[0].is_integer_scale"),
        (dict(statistics=[mean(value=2)]), "wrong_type", "statistics[0].mean"),
        (
            dict(statistics=[percentage(1, 2, "50", "permille")]),
            "invalid_value",
            "statistics[0].unit",
        ),
        (dict(statistics=[count_sum([], 0)]), "invalid_value", "statistics[0]"),
        (dict(statistics=[count_sum([1, "2"], 0)]), "wrong_type", "statistics[0].parts[1]"),
        (dict(statistics=[share_sum([])]), "invalid_value", "statistics[0]"),
        (dict(rigor=rigor(seeds="3")), "wrong_type", "rigor.seeds"),
        (dict(rigor=rigor(ablation_present=None)), "wrong_type", "rigor.ablation_present"),
        (dict(rigor=rigor(spend=True)), "wrong_type", "rigor.spend"),
        (dict(rigor=rigor(spend=dict(usd="1"))), "missing_field", "rigor.spend.tokens"),
        (dict(rigor=rigor(spend=dict(UNSPENT, usd=0))), "wrong_type", "rigor.spend.usd"),
        (dict(rigor=rigor(spend=dict(UNSPENT, usd="cheap"))), "invalid_value", "rigor.spend.usd"),
        (
            dict(rigor=rigor(declared_differences=["seed"])),
            "invalid_value",
            "rigor.declared_differences[0]",
        ),
        (dict(rigor=rigor(declared_differences=["model", "model"])), "invalid_value", "rigor"),
        (dict(rigor=rigor(baseline=dict(SETUP))), "missing_field", "rigor.baseline.matched_budget"),
    ],
)
def test_malformed_extraction_is_incomplete(
    corpus: Corpus, changes: Obj, code: str, place: str
) -> None:
    corpus.add("a").update(changes)
    graded, audit = one(corpus)
    assert (graded["grade"], codes(graded, "incomplete")) == (None, [f"extraction_{code}"])
    assert graded["incomplete"][0]["target"] == place
    assert graded["reject"] == [] and audit is None


@pytest.mark.parametrize(
    "raw",
    [
        b'{"a":1,"a":1}',
        b"NaN",
        b"Infinity",
        b"1e999",
        b"1.0",
        b"9" * 18,
        b"[" * 100_000,
        b'"\\ud800"',
        b"\xff",
        b" " * (MAX_BYTES + 1),
    ],
    ids=["duplicate", "nan", "inf", "1e999", "float", "long", "deep", "surrogate", "utf8", "size"],
)
def test_hostile_json(corpus: Corpus, raw: bytes) -> None:
    corpus.add("a")
    root = corpus.save()
    put(root / "extractions" / f"{corpus.manifest[0]['content_sha256']}.json", raw)
    code = "extraction_unreadable_file" if len(raw) > MAX_BYTES else "extraction_unreadable_json"
    assert codes(grade_corpus(root)[0]["sources"][0], "incomplete") == [code]
    put(root / "corpus_manifest.json", raw)
    with pytest.raises((ValueError, RecursionError)):
        grade_corpus(root)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("source_id", "a\nb"),
        ("source_id", " "),
        ("source_kind", "tweet"),
        ("evidence_tier", "strong"),
        ("content_sha256", "A" * 64),
        ("retrieved_at_utc", "2026-02-30T00:00:00Z"),
        ("retrieved_at_utc", "2026-12-24"),
        ("extra", 1),
    ],
)
def test_manifest_is_strict(corpus: Corpus, name: str, value: Any) -> None:
    corpus.add("a")
    root = corpus.save()
    put(root / "corpus_manifest.json", json.dumps([corpus.manifest[0] | {name: value}]).encode())
    with pytest.raises(ValueError, match=r"invalid input|day"):
        grade_corpus(root)


@pytest.mark.parametrize("name", ["source_id", "canonical_locator", "content_sha256"])
def test_manifest_values_are_unique(corpus: Corpus, name: str) -> None:
    corpus.add("a")
    corpus.add("b")
    corpus.manifest[1][name] = corpus.manifest[0][name]
    put(corpus.root / "corpus_manifest.json", json.dumps(corpus.manifest).encode())
    with pytest.raises(ValueError, match="invalid input"):
        grade_corpus(corpus.root)


def test_unsafe_files(corpus: Corpus, tmp_path: Path) -> None:
    corpus.add("a")
    root = corpus.save()
    path = root / "extractions" / f"{corpus.manifest[0]['content_sha256']}.json"
    copy = tmp_path / "copy.json"
    put(copy, path.read_bytes())
    path.unlink()
    path.symlink_to(copy)
    assert codes(grade_corpus(root)[0]["sources"][0], "incomplete") == [
        "extraction_unreadable_file"
    ]
    path.unlink()
    os.mkfifo(path)
    assert codes(grade_corpus(root)[0]["sources"][0], "incomplete") == [
        "extraction_unreadable_file"
    ]
    link = tmp_path / "link"
    link.symlink_to(root)
    with pytest.raises(OSError, match=r".*"):
        grade_corpus(link)
    with pytest.raises(ValueError, match="invalid input"):
        grade_corpus(root / ".." / root.name)


# Output -------------------------------------------------------------------------------------


def publication(corpus: Corpus, audit: list[Obj]) -> Obj:
    first = corpus.manifest[0]["source_id"]
    return {
        "corpus_manifest.json": corpus.manifest,
        "anti_slop_audit.json": audit,
        "claim_graph.json": [
            dict(
                claim_id="c",
                statement="Measured improvement",
                status="supported",
                highest_evidence_tier="computational_benchmark",
                supporting_source_ids=[first],
                contradicting_source_ids=[],
                confounders=[],
                boundary_conditions=[],
            )
        ],
        "dead_end_ledger.json": [],
        "report.md": "# Findings",
    }


def test_export_passes_the_real_srps_verifier(corpus: Corpus, tmp_path: Path) -> None:
    corpus.add("good")
    corpus.add("weak", rigor=rigor(seeds=1), replication_status="failed_replication")
    corpus.add("ghost", citations=[dict(citation_id="nowhere", quote=None)])
    corpus.add("math", statistics=[mean("5.19", 28), mean("5.19", 28)])
    corpus.add(
        "empty",
        rigor=rigor(baseline=None, seeds=1, ablation_present=False, spend=UNSPENT),
    )
    out = tmp_path / "out"
    assert run(corpus.save(), out, *index_file(tmp_path)) == "REJECTED_SOURCES"
    raw = (out / "anti_slop_audit.json").read_bytes()
    audit = json.loads(raw)
    assert [a["slop_verdict"] for a in audit] == ["pass", "warn", "reject", "reject", "reject"]
    site = tmp_path / "site"
    site.mkdir()
    data = publication(corpus, audit)
    build(site, data | {"anti_slop_audit.json": raw})
    assert check(site)["verdict"] == "VERIFIED_PUBLICATION"
    # A rejected source cannot support a claim, and an ungraded one stops the publication.
    data["claim_graph.json"][0]["supporting_source_ids"] = ["math"]
    build(site, data)
    assert check(site)["findings"][0]["code"] == "rejected_support"
    corpus.extractions[1]["statistics"] = None
    _, partial = grade_corpus(corpus.save(), *index_file(tmp_path))
    assert len(partial) == 4
    build(site, publication(corpus, partial))
    assert check(site)["findings"][0]["code"] == "audit_coverage"


def test_audit_size_limit_is_the_srps_limit(corpus: Corpus, tmp_path: Path) -> None:
    corpus.add("a")
    report, audit = grade_corpus(corpus.save())
    start = len(render(report, audit)["anti_slop_audit.json"])
    line = "word " * 200
    pad, rest = divmod(LIMIT - start, len(line))
    audit[0]["source_id"] += line * pad + "x" * rest
    raw = render(report, audit)["anti_slop_audit.json"]
    assert len(raw) == LIMIT
    site = tmp_path / "site"
    site.mkdir()
    data = publication(corpus, audit) | {"anti_slop_audit.json": raw}
    build(site, data)
    assert check(site)["findings"][0]["code"] == "audit_coverage"  # the size was accepted
    build(site, data | {"anti_slop_audit.json": raw + b" "})
    assert check(site)["findings"][0]["code"] == "invalid_layout"
    audit[0]["source_id"] += "x"
    with pytest.raises(SizeError):
        render(report, audit)


def test_oversized_audit_is_not_published(
    corpus: Corpus,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for number in range(180):
        corpus.add(f"{number}" + "\U0001f600" * 1990)
        corpus.manifest[-1]["canonical_locator"] = f"doi:10.1000/{number}"
    root = corpus.save()
    put(root / "corpus_manifest.json", json.dumps(corpus.manifest, ensure_ascii=False).encode())
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "argv", [str(CLI), str(root), "--out-dir", str(tmp_path / "out")])
    with pytest.raises(SystemExit) as info:
        runpy.run_path(str(CLI), run_name="__main__")
    assert info.value.code == 4
    assert "4 MiB limit" in capsys.readouterr().err
    assert [p.name for p in tmp_path.iterdir()] == ["corpus"]


def test_output_is_deterministic_and_never_overwritten(corpus: Corpus, tmp_path: Path) -> None:
    corpus.add("a")
    root = corpus.save()
    out = tmp_path / "out"
    run(root, out)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    assert sorted(before) == ["GRADES.md", "anti_slop_audit.json", "grades.json"]
    run(root, tmp_path / "again")
    assert before == {p.name: p.read_bytes() for p in (tmp_path / "again").iterdir()}
    names = sorted(p.name for p in tmp_path.iterdir())
    for target in (out, root / "corpus_manifest.json"):
        with pytest.raises(FileExistsError):
            run(root, target)
    dangling = tmp_path / "dangling"
    dangling.symlink_to(tmp_path / "nowhere")
    with pytest.raises(FileExistsError):
        run(root, dangling)
    dangling.unlink()
    assert before == {p.name: p.read_bytes() for p in out.iterdir()}
    assert names == sorted(p.name for p in tmp_path.iterdir())


def test_output_that_appears_late_is_kept(
    corpus: Corpus, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus.add("a")
    out = tmp_path / "out"
    real = antislop_grader.atomic_place_new

    def race(staging: Path, target: Path) -> None:
        assert staging.stat().st_mode & 0o777 == 0o700
        out.mkdir()
        real(staging, target)

    monkeypatch.setattr(antislop_grader, "atomic_place_new", race)
    with pytest.raises(OSError, match="exists"):
        run(corpus.save(), out)
    assert not list(out.iterdir())


@pytest.mark.parametrize("fault", ["fsync", "place"])
def test_failure_before_placement_shows_no_report(
    corpus: Corpus, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    corpus.add("a")
    root = corpus.save()
    out = tmp_path / "out"

    def fail(*_: object) -> None:
        assert not out.exists()
        raise OSError("injected")

    if fault == "fsync":
        monkeypatch.setattr(antislop_grader.os, "fsync", fail)
    else:
        monkeypatch.setattr(antislop_grader, "atomic_place_new", fail)
    with pytest.raises(OSError, match="injected"):
        run(root, out)
    assert not out.exists()
    (left,) = [p for p in tmp_path.iterdir() if p != root]
    assert left.name.startswith(".antislop-") and left.stat().st_mode & 0o777 == 0o700


def test_files_and_directories_are_synced_around_placement(
    corpus: Corpus, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus.add("a")
    events: list[str] = []
    sync, place = os.fsync, antislop_grader.atomic_place_new

    def note_sync(fd: int) -> None:
        events.append(Path(os.readlink(f"/proc/self/fd/{fd}")).name)
        sync(fd)

    def note_place(staging: Path, target: Path) -> None:
        assert str(staging).startswith("/proc/self/fd/") and staging.parent == target.parent
        events.append("place")
        place(staging, target)

    monkeypatch.setattr(antislop_grader.os, "fsync", note_sync)
    monkeypatch.setattr(antislop_grader, "atomic_place_new", note_place)
    run(corpus.save(), tmp_path / "out")
    assert sorted(events[:3]) == ["GRADES.md", "anti_slop_audit.json", "grades.json"]
    assert events[3].startswith(".antislop-")
    assert events[4:] == ["place", tmp_path.name]


def test_duplicate_keys_in_the_index_are_refused(corpus: Corpus, tmp_path: Path) -> None:
    corpus.add("a")
    raw = (
        b'{"schema":"srps-bibliography/v1","coverage":"partial","coverage":"complete","entries":[]}'
    )
    put(tmp_path / "index.json", raw)
    with pytest.raises(ValueError, match="invalid input"):
        grade_corpus(corpus.save(), tmp_path / "index.json", sha(raw))


def test_reports_state_limits_and_hide_input(corpus: Corpus, tmp_path: Path) -> None:
    canary = "Canary\u202e<script>"
    corpus.add(
        "a",
        citations=[dict(citation_id=canary, quote=canary)],
        rigor=rigor(treatment=dict(SETUP, model=canary)),
        statistics=[mean("5.19", 28)],
    )
    report, audit = grade_corpus(corpus.save(), *index_file(tmp_path))
    files = render(report, audit)
    for raw in files.values():
        assert b"anary" not in raw and b"\\u202e" not in raw and "\u2014".encode() not in raw
    markdown = files["GRADES.md"].decode()
    for phrase in (
        "extraction",
        "unsigned",
        "not evidence",
        "cannot be detected",
        "The caller supplies corpus_manifest.json",
        "all four together",
        "four calculation orders",
        "floor(y + 0.5)",
        "10,000 combinations",
        "50 different cases",
        "The 50 smallest absolute scores are admitted",
        "at least one of the shares that are one step off",
        "unknown counts cannot matter",
        "more than 3 decimals in percent or 5 in a proportion",
        "A word has two letters in a row and no digit",
        "No other order or number format is covered",
        "real work, and whether it supports the claim, is not checked",
    ):
        assert phrase in markdown
    assert "28 x 1 answers gives a mean of 5.19" in markdown


def test_credentials_are_refused(corpus: Corpus, tmp_path: Path) -> None:
    corpus.add("pass" + "word=SuperSecretExample123")
    with pytest.raises(ValueError, match="invalid input"):
        run(corpus.save(), tmp_path / "out")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["corpus"]


def test_cli(
    corpus: Corpus,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir("/")
    monkeypatch.setattr(sys, "path", sys.path.copy())

    def call(*args: object) -> int:
        monkeypatch.setattr(sys, "argv", [str(CLI), *map(str, args)])
        with pytest.raises(SystemExit) as info:
            runpy.run_path(str(CLI), run_name="__main__")
        return int(str(info.value.code))

    assert call("--help") == 0
    text = " ".join(capsys.readouterr().out.split())
    for phrase in (
        "cannot be detected",
        "10,000 combinations",
        "50 different cases",
        "3 decimals",
        "50 smallest absolute scores",
        "at least one of the shares",
        "10**10",
        "scale then divide",
    ):
        assert phrase in text
    assert call("--Canary") == 4
    corpus.add("a")
    root = corpus.save()
    assert call(root, "--out-dir", tmp_path / "ok") == 0
    assert call(root, "--out-dir", tmp_path / "ok") == 4
    assert call(tmp_path / "Canary", "--out-dir", tmp_path / "none") == 4
    assert not (tmp_path / "none").exists()
    corpus.extractions[0]["statistics"] = None
    assert call(corpus.save(), "--out-dir", tmp_path / "open") == 2
    corpus.extractions[0]["statistics"] = [count_sum([1], 2)]
    path, pin = index_file(tmp_path)
    assert call(corpus.save(), "--out-dir", tmp_path / "bad", "--bibliography", path) == 4
    args = ("--bibliography", path, "--bibliography-sha256", pin)
    assert call(corpus.root, "--out-dir", tmp_path / "bad", *args) == 1
    captured = capsys.readouterr()
    assert "Canary" not in captured.out + captured.err


def test_cli_as_a_program_from_the_root_directory(corpus: Corpus, tmp_path: Path) -> None:
    corpus.add("a")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    for args, text in (
        (["--help"], "usage: grade_research_corpus"),
        ([str(corpus.save()), "--out-dir", str(tmp_path / "out")], "NO_REJECTIONS"),
    ):
        done = subprocess.run(
            [sys.executable, "-B", str(CLI), *args],
            cwd="/",
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert (done.returncode, done.stderr) == (0, "")
        assert text in done.stdout


def test_look_alike_letters_are_not_the_prefix() -> None:
    for known, cited in (
        ("doi:10.1000/abc", "do\u0131:10.1000/abc"),
        ("arxiv:2401.00001", "arx\u0131v:2401.00001"),
        ("https://doi.org/10.1000/abc", "http\u017f://doi.org/10.1000/abc"),
        ("https://doi.org/10.1000/abc", "https://do\u0131.org/10.1000/abc"),
    ):
        assert identify(known).exact != identify(cited).exact, cited
