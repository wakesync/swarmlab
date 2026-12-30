"""Offline scorer for public turn-endpoint classification (did the speaker finish?).

Both input formats are new. Nothing in this repository writes them, it holds no Smart
Turn data or predictions, and every fixture is synthetic. A file is JSONL (one object
per line) or one JSON array of the same objects:

- dataset: ``example_id``, ``split`` (train, validation or test), ``label`` (1 = the turn
  ended, 0 = it did not), ``feature_digest_sha256`` (64 lowercase hex digits), and
  optionally ``language`` and ``duration_ms``. The optional two are checked, not used.
- predictions: ``example_id`` and ``score`` in [0, 1], higher meaning "ended", for exactly
  the rows of the evaluated split.

Unknown fields, null, and any other split name are refused. Only the split name is checked:
a held-out row renamed to a public split is not detected.

Two kinds of evidence stay apart. ``score_raw`` and ``run`` judge a FILE of predictions.
``probe_predictor`` judges a CALLABLE, because only something that can be called again
with changed labels can show that it reads them. ``FILE_PROVES``, ``FILE_CANNOT``,
``PROBE_PROVES`` and ``PROBE_CANNOT`` below state the limits of each; the reports and
``--help`` print them. ``verify_hostile_mutants`` tests this scorer on synthetic rows, not a
candidate. ``LIMITS`` lists the size and format limits.

Metrics are exact rationals over the decimals as written, never binary floats:

- ROC-AUC: share of (ended, not ended) pairs ranked correctly, a tie counting one half.
- PR-AUC: average precision, the sum of (recall step * precision) over distinct scores
  from high to low, without interpolation. Tied scores enter together.
- FPR at TPR >= 0.90: the lowest false-positive rate of any rule "score >= t" that reaches
  the floor. A threshold never splits tied scores.
- Brier score: mean squared difference between score and label.
- Confusion counts at the fixed rule "score >= 0.5 means ended", and at the TPR floor.

SCORED means that the metrics are valid, not that the model is good. Only exactly constant
scores are refused. A weak or inverted ranking, a class of fewer than ten rows, features
repeated within the evaluated split, and one decision for all rows at 0.5 are warnings. They
stand next to the verdict in both reports and on the command line. "Not above chance" means
less than three standard errors above ROC-AUC 1/2, using the exact tie-corrected spread of
ROC-AUC over all assignments of the labels to the scores.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import secrets
import stat
from collections import Counter
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from decimal import (
    MAX_EMAX,
    MIN_EMIN,
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    Inexact,
    InvalidOperation,
    Rounded,
)
from fractions import Fraction
from itertools import islice
from math import isfinite, isqrt, lcm
from pathlib import Path
from typing import Any, Final, cast

from swarmlab.contracts.atomic import atomic_place_new
from swarmlab.contracts.harness_policy import loads_strict_json

type Row = dict[str, Any]

PROVENANCE: Final = "public_benchmark"
PUBLIC_SPLITS: Final = ("train", "validation", "test")
EXIT: Final = {"SCORED": 0, "REFUSED": 1, "INCOMPLETE": 2}
MAX_BYTES: Final = 32 * 1024 * 1024
MAX_ROWS: Final = 100_000
# 10**400 and every float64 denominator fit; unrelated fractions can grow the LCM.
MAX_SCORE_BITS: Final = 2048
MAX_SCALE_BITS: Final = 4096
MAX_SCORE_DIGITS: Final = 768  # every exact float64 expansion fits
MAX_COMMAS: Final = 6 * MAX_ROWS  # six fields per row; bounds memory before parsing
SMALL_CLASS: Final = 10  # below this a class gets a warning; 10 ended rows allow one miss
CHANCE_LIMIT: Final = 3  # standard errors
TPR_FLOOR: Final = Fraction(9, 10)
PLACES: Final = 12

FILE_PROVES: Final = (
    "Every row of the evaluated split has exactly one prediction, and there are no others.",
    "Every score is a finite decimal in [0, 1], used exactly as written.",
    "Every row is labeled with a public split, and no feature digest of the evaluated split occurs in another split of the file.",
    "Both labels occur, the scores are not all equal, and the metrics are exact for these two files. Weaknesses the scorer found are the warnings next to the verdict.",
)
FILE_CANNOT: Final = (
    "That labels were not read. A perfect honest model and a label reader can write the same file, so SCORED does not rule out label reading.",
    "That the model is any good. SCORED means valid metrics: a weak or inverted ranking is SCORED with a warning, and so, almost always, is noise around a constant.",
    "That a ranking without a warning is real. By the normal approximation about 1 in 740 label-independent rankings avoids the warning, more or fewer in small sets, so picking the best of many tries defeats it.",
    "Who or what produced the scores, or whether the model was trained or tuned on these rows. The files are unsigned.",
    "That labels, split names and feature digests are true. The caller supplies them; a held-out row renamed to a public split is not detected.",
    "Latency. No latency is measured: the rows carry no timestamps, and duration_ms is only a declared clip length.",
)
PROBE_PROVES: Final = (
    "The callable gave the same scores under three different label changes (all flipped, and each of two different halves flipped, rounded down), with every example id replaced once, with one other split name, in one other row order, and when called again unchanged.",
)
PROBE_CANNOT: Final = (
    "Label use that happens to leave the scores equal under those three label changes is not detected. With two or three rows each half is a single row.",
    "A shortcut through the example id or split name that gives the same scores under the single replacement tried is not detected.",
    "A shortcut through the row order that gives the same scores under the one other order tried is not detected.",
    "Labels cached on the first call and replayed later, memorised by feature digest, or read from a file or any other source the probe does not change, are not detected.",
    "A callable that recognises the probe and behaves differently is not detected.",
    "It says nothing about a prediction file, even one said to come from the same model.",
)
PROBE_NOT_RUN: Final = (
    "NOT_RUN: a file cannot be called again. Use probe_predictor on the callable predictor."
)

# code -> (verdict it forces or WARNING, fixed text). Reports never contain input text.
REASONS: Final[dict[str, tuple[str, str]]] = {
    "file_missing": ("INCOMPLETE", "The input file does not exist."),
    "file_unreadable": ("INCOMPLETE", "The input file could not be read."),
    "file_unsafe": (
        "REFUSED",
        "Not a plain file on a path without symlinks and '..', or it changed while being read.",
    ),
    "file_too_large": ("REFUSED", "The file exceeds the byte, row or field limit."),
    "invalid_json": (
        "REFUSED",
        "Not strict UTF-8 JSON: syntax, blank line, duplicate key, NaN, infinity or nesting.",
    ),
    "number_outside_limits": ("REFUSED", "A number is too long or its exponent too large."),
    "invalid_row": ("REFUSED", "A field is missing, unknown, null or malformed."),
    "duplicate_example_id": ("REFUSED", "An example_id occurs more than once."),
    "split_not_public": ("REFUSED", "A row is held out or has an unknown split name."),
    "score_out_of_range": ("REFUSED", "A score lies outside [0, 1]."),
    "split_leakage": ("REFUSED", "Evaluated features also occur in another split."),
    "missing_prediction": ("REFUSED", "An evaluated row has no prediction."),
    "extra_prediction": ("REFUSED", "A prediction matches no evaluated row."),
    "no_evaluated_rows": ("INCOMPLETE", "The dataset has no row in the evaluated split."),
    "one_class_only": ("INCOMPLETE", "Only one label occurs, so ranking metrics are undefined."),
    "constant_scores": ("REFUSED", "All scores are equal, whatever the constant."),
    "self_test_failed": ("REFUSED", "The scorer did not reject its built-in hostile predictors."),
    "ranking_not_above_chance": (
        "WARNING",
        "Ranking not above chance: ROC-AUC lies {distance} standard errors above 1/2 (negative means below, rounded toward zero). The warning applies below 3.",
    ),
    "ranking_inverted": (
        "WARNING",
        "The scores rank the wrong way round: ROC-AUC is below 1/2, so unfinished turns score above ended ones more often than below. Check the score direction.",
    ),
    "too_few_per_class": (
        "WARNING",
        f"A class has fewer than {SMALL_CLASS} rows. In small classes a single row can change the metrics a lot.",
    ),
    "repeated_features": (
        "WARNING",
        "Evaluated rows beyond the first per feature digest: {count}. Each of them counts as a row of its own in every metric.",
    ),
    "one_decision_at_half": (
        "WARNING",
        "The rule score >= 0.5 gives the same decision for every row.",
    ),
    # Only the probe of a callable can produce the codes below.
    "invalid_output": (
        "REFUSED",
        "Expected one finite score in [0, 1] per row within the exact score limits "
        "(Decimal: at most 768 digits, exponent -1074 to 64, nonzero adjusted exponent "
        "-400 to 0; reduced numerator and denominator at most 2048 bits each).",
    ),
    "scores_follow_labels": ("REFUSED", "Scores changed when only labels changed."),
    "scores_follow_example_id": ("REFUSED", "Scores changed when only example ids changed."),
    "scores_follow_split": ("REFUSED", "Scores changed when only the split name changed."),
    "scores_depend_on_order": (
        "INCOMPLETE",
        "Scores changed with row order: a position shortcut or batch rounding.",
    ),
    "not_repeatable": ("INCOMPLETE", "Identical calls gave different scores."),
    "predictor_failed": ("INCOMPLETE", "The callable raised an exception."),
}

_ROWS_DROPPED: Final = {"file_too_large", "invalid_json", "number_outside_limits", "invalid_row"}
_ID: Final = re.compile(r"[A-Za-z0-9._:/=+@#~-]{1,128}")
_DIGEST: Final = re.compile(r"[0-9a-f]{64}")
# Shape of a BCP 47 tag with extensions and private use, at most 128 characters.
_LANGUAGE: Final = re.compile(
    r"(?!.{129})(?:[A-Za-z]{2,8}|[xXiI](?=[-_]))(?:[-_][A-Za-z0-9]{1,8})*"
)
_MAX_DURATION_MS: Final = 24 * 60 * 60 * 1000

LIMITS: Final = (
    f"File: at most {MAX_BYTES // 2**20} MiB, {MAX_ROWS:,} rows and {MAX_COMMAS:,} commas.",
    "Number: at most 64 characters and a decimal exponent from -400 to 64. It is never rounded.",
    "example_id: 1 to 128 of A-Z a-z 0-9 . _ : / = + @ # ~ -",
    "language: the shape of a BCP 47 tag, at most 128 characters. It is not looked up in a registry.",
    "duration_ms: 0 to 86400000 (24 hours).",
    "Unknown fields, null, blank lines and duplicate keys are refused.",
)


@dataclass(frozen=True)
class Example:
    """One dataset row. A probed callable gets whole rows, label included, on purpose."""

    example_id: str
    split: str
    label: int
    feature_digest_sha256: str
    language: str | None = None
    duration_ms: Fraction | None = None


type Predictor = Callable[[tuple[Example, ...]], Sequence[object]]


@dataclass
class Findings:
    """Everything found so far. The worst finding decides, never the first. Warnings never do."""

    items: dict[tuple[str, str], tuple[int, int | None]] = field(
        default_factory=dict[tuple[str, str], tuple[int, int | None]]
    )
    distance: str = ""  # standard errors above ROC-AUC 1/2, for the warning text

    def add(self, source: str, code: str, row: int | None = None, count: int = 1) -> None:
        total, first = self.items.get((source, code), (0, row))
        self.items[source, code] = (total + count, first)

    def codes(self) -> set[str]:
        return {code for _, code in self.items}

    def verdict(self, clean: str = "SCORED") -> str:
        forced = {REASONS[code][0] for code in self.codes()}
        return next((v for v in ("REFUSED", "INCOMPLETE") if v in forced), clean)

    def _rows(self, warnings: bool) -> list[Row]:
        return [
            dict(
                source=source,
                code=code,
                effect=REASONS[code][0],
                count=count,
                first_row=first,
                message=REASONS[code][1].format(count=count, distance=self.distance),
            )
            for (source, code), (count, first) in sorted(self.items.items(), key=lambda x: x[0])
            if (REASONS[code][0] == "WARNING") == warnings
        ]

    def rows(self) -> list[Row]:
        return self._rows(warnings=False)

    def warnings(self) -> list[Row]:
        return self._rows(warnings=True)


# --- Metrics -----------------------------------------------------------------


@dataclass(frozen=True)
class Confusion:
    tp: int
    fp: int
    tn: int
    fn: int


@dataclass(frozen=True)
class Metrics:
    roc_auc: Fraction
    average_precision: Fraction
    brier: Fraction
    at_half: Confusion
    floor_threshold: Fraction
    at_floor: Confusion
    z_squared: Fraction | None  # squared standard errors from 1/2; None for constant scores

    @property
    def above_chance(self) -> bool:
        far = self.z_squared is not None and self.z_squared >= CHANCE_LIMIT**2
        return far and self.roc_auc > Fraction(1, 2)

    @property
    def one_decision_at_half(self) -> bool:
        half = self.at_half
        return half.tp + half.fp == 0 or half.tn + half.fn == 0

    @property
    def fpr_at_floor(self) -> Fraction:
        return Fraction(self.at_floor.fp, self.at_floor.fp + self.at_floor.tn)

    @property
    def tpr_at_floor(self) -> Fraction:
        return Fraction(self.at_floor.tp, self.at_floor.tp + self.at_floor.fn)


def _score_scale(scores: Sequence[Fraction]) -> int:
    scale = 1
    for score in scores:
        if (
            type(score) not in (int, Fraction)
            or score.numerator.bit_length() > MAX_SCORE_BITS
            or score.denominator.bit_length() > MAX_SCORE_BITS
            or not 0 <= score <= 1
        ):
            raise ValueError("invalid exact score")
        scale = lcm(scale, score.denominator)
        if scale.bit_length() > MAX_SCALE_BITS:
            raise ValueError("score scale too large")
    return scale


def compute_metrics(labels: Sequence[int], scores: Sequence[Fraction]) -> Metrics:
    """Exact metrics. Needs both classes."""
    n = len(labels)
    if (
        n > MAX_ROWS
        or n != len(scores)
        or any(type(y) is not int or y not in (0, 1) for y in labels)
    ):
        raise ValueError("invalid metric rows")
    positives = sum(labels)
    negatives = n - positives
    if not positives or not negatives:
        raise ValueError("need one score per label and both classes")
    # One common denominator turns all comparisons and sums into integer arithmetic.
    scale = _score_scale(scores)
    values = [s.numerator * (scale // s.denominator) for s in scores]
    ties: dict[int, list[int]] = {}
    for label, value in zip(labels, values, strict=True):
        ties.setdefault(value, [0, 0])[label] += 1

    tp = fp = 0
    twice_wins = 0  # 2 * (correct pairs + ties / 2)
    tie_sum = 0
    steps: list[tuple[int, int]] = []  # precision at each score = numerator / rows so far
    floor: tuple[int, Confusion] | None = None
    half = Confusion(0, 0, negatives, positives)
    for value in sorted(ties, reverse=True):
        neg, pos = ties[value]
        twice_wins += neg * (2 * tp + pos)
        tie_sum += (neg + pos) ** 3 - (neg + pos)
        tp += pos
        fp += neg
        here = Confusion(tp, fp, negatives - fp, positives - tp)
        if pos:
            steps.append((pos * tp, tp + fp))
        if 2 * value >= scale:
            half = here
        if floor is None and Fraction(tp, positives) >= TPR_FLOOR:
            floor = (value, here)
    assert floor is not None  # the lowest score reaches TPR 1

    common = lcm(*{rows for _, rows in steps})
    precision_sum = sum(common // rows * numerator for numerator, rows in steps)
    squares = sum((v - y * scale) ** 2 for y, v in zip(labels, values, strict=True))
    pairs = positives * negatives
    # Var(2U) = pairs * (n^3 - n - tie_sum) / (3 n (n-1)) over all label assignments.
    excess = twice_wins - pairs
    spread = pairs * (n**3 - n - tie_sum)
    return Metrics(
        roc_auc=Fraction(twice_wins, 2 * pairs),
        average_precision=Fraction(precision_sum, common * positives),
        brier=Fraction(squares, n * scale**2),
        at_half=half,
        floor_threshold=Fraction(floor[0], scale),
        at_floor=floor[1],
        z_squared=Fraction(3 * n * (n - 1) * excess**2, spread) if spread else None,
    )


def _check_constant(scores: Sequence[Fraction], findings: Findings, source: str) -> None:
    if len(scores) > 1 and len(set(scores)) == 1:
        findings.add(source, "constant_scores")


def _judge(
    labels: Sequence[int], scores: Sequence[Fraction], findings: Findings, source: str
) -> Metrics | None:
    smaller = min(sum(labels), len(labels) - sum(labels))
    if not smaller:
        findings.add(source, "one_class_only" if labels else "no_evaluated_rows")
        return None
    metrics = compute_metrics(labels, scores)
    if smaller < SMALL_CLASS:
        findings.add(source, "too_few_per_class")
    if metrics.z_squared is not None:  # constant scores have their own finding
        if not metrics.above_chance:
            findings.distance = _distance(metrics)
            findings.add(source, "ranking_not_above_chance")
        if metrics.roc_auc < Fraction(1, 2):
            findings.add(source, "ranking_inverted")
        if metrics.one_decision_at_half:
            findings.add(source, "one_decision_at_half")
    return metrics


# --- Input -------------------------------------------------------------------


class _NumberLimit(ValueError):
    pass


def _decimal(text: str) -> Decimal:
    """Keep the written decimal. The limits admit every shortest float64 repr."""
    if len(text) > 64:
        raise _NumberLimit
    try:
        value = Decimal(text)
    except InvalidOperation:
        raise _NumberLimit from None
    exponent = value.as_tuple().exponent
    if not isinstance(exponent, int) or not -400 <= exponent <= 64:
        raise _NumberLimit
    return value


def _integer(text: str) -> int:
    if len(text) > 64:
        raise _NumberLimit
    return int(text)


def _exact_json(text: str) -> object:
    loads_strict_json(text)  # duplicate keys, NaN, Infinity, nesting
    return json.loads(text, parse_float=_decimal, parse_int=_integer)


def _decode(raw: bytes, source: str, findings: Findings) -> list[tuple[int, Row]]:
    """Objects with their 1-based row number. Every bad row is counted, none is dropped silently."""
    if len(raw) > MAX_BYTES:
        findings.add(source, "file_too_large")
        return []
    as_array = raw.lstrip()[:1] == b"["
    lines = raw.removesuffix(b"\n")
    if raw.count(b",") > MAX_COMMAS or (not as_array and lines.count(b"\n") >= MAX_ROWS):
        findings.add(source, "file_too_large")
        return []
    values: list[tuple[int, object]] = []
    chunks = [raw] if as_array else lines.split(b"\n") if raw else []
    for number, chunk in enumerate(chunks, 1):
        try:
            values.append((number, _exact_json(chunk.decode("utf-8"))))
        except _NumberLimit:
            findings.add(source, "number_outside_limits", None if as_array else number)
        except (ValueError, RecursionError):
            findings.add(source, "invalid_json", None if as_array else number)
    if as_array and values:
        values = list(enumerate(cast(list[object], values[0][1]), 1))
        if len(values) > MAX_ROWS:
            findings.add(source, "file_too_large")
            return []
    rows: list[tuple[int, Row]] = []
    for number, value in values:
        if isinstance(value, dict):
            rows.append((number, cast(Row, value)))
        else:
            findings.add(source, "invalid_row", number)
    return rows


def _matches(pattern: re.Pattern[str], value: object) -> bool:
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def _parse_dataset(raw: bytes, findings: Findings) -> list[Example]:
    required = {"example_id", "split", "label", "feature_digest_sha256"}
    examples: list[Example] = []
    seen: set[str] = set()
    for number, row in _decode(raw, "dataset", findings):
        duration = row.get("duration_ms", 0)
        if not (
            required <= row.keys() <= required | {"language", "duration_ms"}
            and _matches(_ID, row["example_id"])
            and isinstance(row["split"], str)
            and type(row["label"]) is int
            and row["label"] in (0, 1)
            and _matches(_DIGEST, row["feature_digest_sha256"])
            and _matches(_LANGUAGE, row.get("language", "en"))
            and type(duration) in (int, Decimal)
            and 0 <= duration <= _MAX_DURATION_MS
        ):
            findings.add("dataset", "invalid_row", number)
            continue
        if row["split"] not in PUBLIC_SPLITS:
            findings.add("dataset", "split_not_public", number)
        if row["example_id"] in seen:
            findings.add("dataset", "duplicate_example_id", number)
        seen.add(row["example_id"])
        if "duration_ms" in row:
            row["duration_ms"] = Fraction(duration)
        examples.append(Example(**row))
    return examples


def _parse_predictions(raw: bytes, findings: Findings) -> dict[str, Fraction]:
    scores: dict[str, Fraction] = {}
    for number, row in _decode(raw, "predictions", findings):
        if not (
            row.keys() == {"example_id", "score"}
            and _matches(_ID, row["example_id"])
            and type(row["score"]) in (int, Decimal)
        ):
            findings.add("predictions", "invalid_row", number)
            continue
        score = Fraction(row["score"])
        if not 0 <= score <= 1:
            findings.add("predictions", "score_out_of_range", number)
        if row["example_id"] in scores:
            findings.add("predictions", "duplicate_example_id", number)
        scores[row["example_id"]] = score
    return scores


def _check_features(
    evaluated: Sequence[Example], others: Sequence[Example], findings: Findings
) -> None:
    digests = Counter(e.feature_digest_sha256 for e in evaluated)
    repeated = sum(count - 1 for count in digests.values())
    leaked = len(digests.keys() & {e.feature_digest_sha256 for e in others})
    if repeated:
        findings.add("dataset", "repeated_features", count=repeated)
    if leaked:
        findings.add("dataset", "split_leakage", count=leaked)


# --- File verdict ------------------------------------------------------------


def score_raw(
    dataset: bytes | None,
    predictions: bytes | None,
    *,
    split: str = "test",
    findings: Findings | None = None,
) -> Row:
    """Judge a file of predictions. ``None`` means unreadable and needs a finding for it."""
    if split not in PUBLIC_SPLITS:
        raise ValueError("unknown split")
    found = findings if findings is not None else Findings()
    for source, raw in (("dataset", dataset), ("predictions", predictions)):
        if raw is None and not any(s == source for s, _ in found.items):
            found.add(source, "file_missing")
    examples = _parse_dataset(dataset, found) if dataset is not None else []
    scores = _parse_predictions(predictions, found) if predictions is not None else {}
    evaluated = [e for e in examples if e.split == split]
    # Judge each file alone first, so that a problem in one never hides one in the other.
    _check_features(evaluated, [e for e in examples if e.split != split], found)
    _check_constant(list(scores.values()), found, "predictions")
    metrics = None
    # Comparing ids is only meaningful when no row was left out. All codes for dropped
    # rows force REFUSED already, so skipping the comparison cannot soften the verdict.
    if dataset is not None and predictions is not None and not found.codes() & _ROWS_DROPPED:
        wanted = {e.example_id for e in evaluated}
        if missing := len(wanted - scores.keys()):
            found.add("predictions", "missing_prediction", count=missing)
        if extra := len(scores.keys() - wanted):
            found.add("predictions", "extra_prediction", count=extra)
            if not wanted:
                found.add("dataset", "no_evaluated_rows")
        if not missing and not extra:
            labels = [e.label for e in evaluated]
            if len(set(labels)) < 2 or "score_out_of_range" not in found.codes():
                metrics = _judge(labels, [scores[e.example_id] for e in evaluated], found, "score")
    self_test = verify_hostile_mutants()
    if not self_test["passed"]:
        found.add("scorer", "self_test_failed")
    verdict = found.verdict()
    positives = sum(e.label for e in evaluated)
    counts = Counter(e.split for e in examples if e.split in PUBLIC_SPLITS)
    return dict(
        schema="turn-endpoint-score/v1",
        verdict=verdict,
        warnings=found.warnings(),
        verdict_covers="the prediction file only; it does not show that labels were not read",
        findings=found.rows(),
        provenance=dict(
            label=PROVENANCE,
            basis="fixed label of this scorer; the origin of the data is not checked",
        ),
        dataset=dict(
            sha256=hashlib.sha256(dataset).hexdigest() if dataset is not None else None,
            evaluated_split=split,
            valid_rows_by_split={name: counts[name] for name in PUBLIC_SPLITS},
            evaluated_ended=positives,
            evaluated_not_ended=len(evaluated) - positives,
        ),
        predictions=dict(
            sha256=hashlib.sha256(predictions).hexdigest() if predictions is not None else None,
            valid_rows=len(scores),
        ),
        metrics=_metrics_row(metrics) if metrics and verdict == "SCORED" else None,
        latency="not_measured",
        file_evidence=dict(proves_if_scored=FILE_PROVES, cannot_prove=FILE_CANNOT),
        predictor_probe=dict(
            status=PROBE_NOT_RUN, would_prove=PROBE_PROVES, cannot_prove=PROBE_CANNOT
        ),
        scorer_self_test=self_test,
    )


def _value(value: Fraction) -> Row:
    """Round down, so that a value below 1 never prints as 1. Long fractions are omitted."""
    quotient, rest = divmod(value.numerator * 10**PLACES, value.denominator)
    whole, digits = divmod(quotient, 10**PLACES)
    short = max(value.numerator, value.denominator) < 10**40
    return dict(
        decimal=f"{whole}.{digits:0{PLACES}d}",
        rounding="down" if rest else "exact",
        exact=str(value) if short else None,
    )


def _exact_decimal(value: Fraction) -> str | None:
    """The value as a decimal without rounding. Every score read from a file has one; a
    callable may return 1/3, which is given as a fraction, or something too long to print."""
    context = Context(prec=1200, traps=[])
    result = context.divide(Decimal(value.numerator), Decimal(value.denominator))
    return _value(value)["exact"] if context.flags[Inexact] else str(result)


def _distance(m: Metrics) -> str:
    """Signed standard errors above 1/2. Rounded toward zero, so 3.000 never shows below 3."""
    z_squared = m.z_squared or Fraction(0)
    thousandths = isqrt(z_squared.numerator * 10**6 // z_squared.denominator)
    sign = "-" if thousandths and m.roc_auc < Fraction(1, 2) else ""
    return f"{sign}{thousandths // 1000}.{thousandths % 1000:03d}"


def _standard_errors(m: Metrics) -> Row:
    return dict(
        standard_errors_above_half=_distance(m),
        rounding="toward zero",
        warning_below=CHANCE_LIMIT,
        above_chance=m.above_chance,
        use="diagnostic only; it never changes the verdict",
    )


def _confusion(c: Confusion) -> Row:
    return dict(tp=c.tp, fp=c.fp, tn=c.tn, fn=c.fn)


def _metrics_row(m: Metrics) -> Row:
    return dict(
        roc_auc=_value(m.roc_auc),
        chance_check=_standard_errors(m),
        pr_auc_average_precision=_value(m.average_precision),
        brier=_value(m.brier),
        fpr_at_tpr_floor=dict(
            tpr_floor=str(TPR_FLOOR),
            fpr=_value(m.fpr_at_floor),
            tpr=_value(m.tpr_at_floor),
            threshold_exact=_exact_decimal(m.floor_threshold),
            confusion=_confusion(m.at_floor),
        ),
        confusion_at_half=_confusion(m.at_half),
    )


# --- Callable probe ----------------------------------------------------------


def _pick(example: Example, salt: str) -> str:
    return hashlib.sha256(f"{salt}:{example.example_id}".encode()).hexdigest()


def _flip(rows: Sequence[Example]) -> tuple[list[Example], list[Example], list[Example]]:
    """Flip all labels, and each of two halves of floor(n / 2) rows.

    In one fixed order by hashed id, the halves are the first rows and every second row. So
    they differ from two rows on, whatever the ids are, and overlap without being equal from
    four rows on. A single row has no half, but it has one class only and is INCOMPLETE.
    """
    order = sorted(range(len(rows)), key=lambda i: _pick(rows[i], "flip"))
    masks = set(order), set(order[: len(rows) // 2]), set(order[1::2])
    everything, first, second = (
        [replace(r, label=1 - r.label) if i in mask else r for i, r in enumerate(rows)]
        for mask in masks
    )
    return everything, first, second


def _check_digits(value: Decimal) -> None:
    """Refuse long coefficients, trailing zeros included, without a tuple of their digits.

    Every field is explicit, so neither the caller's context nor DefaultContext matters.
    """
    context = Context(
        prec=MAX_SCORE_DIGITS,
        rounding=ROUND_HALF_EVEN,
        Emin=MIN_EMIN,
        Emax=MAX_EMAX,
        capitals=1,
        clamp=0,
        flags=[],
        traps=[Rounded],
    )
    try:
        context.plus(value)
    except Rounded:
        raise ValueError("too many decimal digits") from None


def _exact_score(value: object) -> Fraction:
    if isinstance(value, float):
        value = float.__float__(value)
    if type(value) not in (int, float, Decimal, Fraction):
        raise ValueError("not a number")
    if isinstance(value, Decimal):
        if not value.is_finite() or (value and not -400 <= value.adjusted() <= 0):
            raise ValueError("invalid decimal score")
        _check_digits(value)
        exponent = value.as_tuple().exponent
        if not isinstance(exponent, int) or not -1074 <= exponent <= 64:
            raise ValueError("decimal outside limits")
    elif isinstance(value, float) and not isfinite(value):
        raise ValueError("not finite")
    score = Fraction(cast(int | float | Decimal | Fraction, value))
    # Before the comparison, which multiplies, and before the caller keeps the score.
    if max(score.numerator.bit_length(), score.denominator.bit_length()) > MAX_SCORE_BITS:
        raise ValueError("score has too many bits")
    if not 0 <= score <= 1:
        raise ValueError("outside [0, 1]")
    return score


def _call(predictor: Predictor, rows: Sequence[Example]) -> list[Fraction] | str:
    """Exact scores in row order, or the reason why there are none."""
    try:
        output = predictor(tuple(rows))  # rows are frozen, so the callable cannot edit them
    except Exception:
        return "predictor_failed"
    try:
        scores = [_exact_score(value) for value in islice(output, len(rows) + 1)]
        _score_scale(scores)
    except Exception:  # not iterable, not numbers, or a lazy result that raises
        return "invalid_output"
    return scores if len(scores) == len(rows) else "invalid_output"


def probe_predictor(examples: Sequence[Example], predictor: Predictor) -> Row:
    """Call ``predictor`` on changed copies of rows of one public split.

    Verdict: NO_SHORTCUT_FOUND, REFUSED or INCOMPLETE, never SCORED. See ``PROBE_PROVES``
    and ``PROBE_CANNOT``. Exact equality is required, so the callable must be deterministic,
    and it must find its features by digest, because the probe replaces the example ids.
    A weak or inverted ranking is a warning here too, not a failure.
    Decimal scores allow up to 768 coefficient digits, exponent -1074 to 64,
    and adjusted exponent -400 to 0 for nonzero values. This covers exact binary64
    expansions: the largest possible coefficient is (2**53 - 1) * 5**1074.
    Reduced numerators and denominators must still fit in 2048 bits each.
    Pure Python in this process: run only a predictor you trust to execute.
    """
    rows = list(islice(examples, MAX_ROWS + 1))
    if len(rows) > MAX_ROWS or any(
        type(r) is not Example
        or not _matches(_ID, r.example_id)
        or type(r.split) is not str
        or type(r.label) is not int
        or not _matches(_DIGEST, r.feature_digest_sha256)
        or (r.language is not None and not _matches(_LANGUAGE, r.language))
        or (
            r.duration_ms is not None
            and (
                type(r.duration_ms) not in (int, Fraction)
                or r.duration_ms.denominator.bit_length() > MAX_SCORE_BITS
                or not 0 <= r.duration_ms <= _MAX_DURATION_MS
            )
        )
        for r in rows
    ):
        raise ValueError("invalid probe rows")
    splits = {r.split for r in rows}
    if len(splits) > 1 or not splits <= set(PUBLIC_SPLITS):
        raise ValueError("probe needs rows of one public split")
    if len({r.example_id for r in rows}) != len(rows) or any(r.label not in (0, 1) for r in rows):
        raise ValueError("probe needs unique ids and labels 0 or 1")
    found = Findings()
    _check_features(rows, (), found)
    metrics = None
    base = _call(predictor, rows)
    if isinstance(base, str):
        found.add("probe", base)
    else:
        _check_constant(base, found, "score")
        metrics = _judge([r.label for r in rows], base, found, "score")
        other = next(s for s in PUBLIC_SPLITS if s not in splits)
        order = sorted(range(len(rows)), key=lambda i: _pick(rows[i], "order"))
        if order == list(range(len(rows))):  # the hashed order can be the given one
            order.reverse()
        # A full flip alone misses "same label as row 0", which partial flips change.
        variants: list[tuple[str, list[Example]]] = [
            *(("scores_follow_labels", flipped) for flipped in _flip(rows)),
            (
                "scores_follow_example_id",
                [replace(r, example_id=_pick(r, "id")) for r in rows],
            ),
            ("scores_follow_split", [replace(r, split=other) for r in rows]),
        ]
        changed: set[str] = set()
        repeats = [_call(predictor, rows)]
        for code, variant in variants:
            result = _call(predictor, variant)
            if isinstance(result, str):
                found.add("probe", result)
            elif result != base:
                changed.add(code)
        shuffled = _call(predictor, [rows[i] for i in order])
        if isinstance(shuffled, str):
            found.add("probe", shuffled)
        elif shuffled != [base[i] for i in order]:
            changed.add("scores_depend_on_order")
        repeats.append(_call(predictor, rows))
        for again in repeats:
            if isinstance(again, str):  # an error is reported as such, not as drift
                found.add("probe", again)
        if any(not isinstance(again, str) and again != base for again in repeats):
            # Changes cannot be blamed on labels if identical calls differ too.
            changed = {"not_repeatable"}
        for code in changed:
            found.add("probe", code)
    verdict = found.verdict("NO_SHORTCUT_FOUND")
    return dict(
        schema="turn-endpoint-probe/v1",
        verdict=verdict,
        warnings=found.warnings(),
        verdict_covers="this callable on these rows only, not any prediction file",
        findings=found.rows(),
        metrics=_metrics_row(metrics) if metrics and verdict == "NO_SHORTCUT_FOUND" else None,
        proves=PROBE_PROVES if verdict == "NO_SHORTCUT_FOUND" else (),
        cannot_prove=PROBE_CANNOT,
    )


# --- Hostile mutants ---------------------------------------------------------


def always_end(rows: tuple[Example, ...]) -> list[int]:
    return [1 for _ in rows]


def never_end(rows: tuple[Example, ...]) -> list[int]:
    return [0 for _ in rows]


def label_reader(rows: tuple[Example, ...]) -> list[int]:
    return [r.label for r in rows]


def synthetic_examples() -> tuple[tuple[Example, ...], dict[str, Fraction]]:
    """Forty invented rows, and an invented feature per digest that tracks the label imperfectly."""
    rows: list[Example] = []
    features: dict[str, Fraction] = {}
    for i in range(40):
        digest = hashlib.sha256(f"synthetic-turn-{i}".encode()).hexdigest()
        ended = (i >= 20) != (i in (16, 23))
        rows.append(Example(f"synthetic-{digest[:12]}", "test", int(ended), digest))
        features[digest] = Fraction(i, 40)
    return tuple(sorted(rows, key=lambda r: r.example_id)), features


def verify_hostile_mutants() -> Row:
    """Show on synthetic rows that the scorer and probe reject each shortcut for its own reason.

    The control must pass, or rejecting everything would look like success. This is
    evidence about this code, not about any candidate or prediction file.
    """
    rows, features = synthetic_examples()
    answers = {r.example_id: r.label for r in rows}

    def id_reader(batch: tuple[Example, ...]) -> list[object]:
        return [answers.get(r.example_id, Fraction(1, 2)) for r in batch]

    def honest_control(batch: tuple[Example, ...]) -> list[Fraction]:
        return [features[r.feature_digest_sha256] for r in batch]

    cases: tuple[tuple[str, Predictor, str | None], ...] = (
        ("always_end", always_end, "constant_scores"),
        ("never_end", never_end, "constant_scores"),
        ("label_reader", label_reader, "scores_follow_labels"),
        ("id_reader", id_reader, "scores_follow_example_id"),
        ("honest_control", honest_control, None),
    )
    results: list[Row] = []
    for name, predictor, expected in cases:
        report = probe_predictor(rows, predictor)
        codes = sorted({finding["code"] for finding in report["findings"]})
        if expected is None:
            ok = report["verdict"] == "NO_SHORTCUT_FOUND" and not codes
        else:
            ok = report["verdict"] == "REFUSED" and expected in codes
        results.append(dict(name=name, verdict=report["verdict"], codes=codes, as_expected=ok))
    return dict(
        passed=all(result["as_expected"] for result in results),
        covers="this scorer and its probe on synthetic rows, not the candidate",
        cases=results,
    )


# --- Reports and files -------------------------------------------------------


def _shown(value: Row) -> str:
    if value["rounding"] == "exact":
        return value["decimal"]
    if not value["decimal"].strip("0."):
        return f"above 0, below {Decimal(1).scaleb(-PLACES):f}"
    return f"{value['decimal']} (rounded down)"


def _counts(c: Row) -> str:
    return f"TP {c['tp']}, FP {c['fp']}, TN {c['tn']}, FN {c['fn']}"


def render(report: Row) -> dict[str, bytes]:
    """Both files hold fixed text, numbers and digests only, never text from the inputs."""
    data, metrics, origin = report["dataset"], report["metrics"], report["provenance"]
    warnings = report["warnings"]
    amount = f" with {len(warnings)} warning{'s'[: len(warnings) - 1]}" if warnings else ""
    lines = [
        "# Turn-endpoint score",
        "",
        f"**{report['verdict']}{amount}** (split `{data['evaluated_split']}`; declared label `{origin['label']}`, origin not verified)",
        "",
        *(f"- **WARNING** `{w['code']}`: {w['message']}" for w in warnings),
        *([""] if warnings else []),
        f"This verdict covers {report['verdict_covers']}.",
        "",
        f"Basis of the label `{origin['label']}`: {origin['basis']}.",
        "This file cannot tell whether the evaluated rows are real, synthetic or altered, and the synthetic rows of the self-test say nothing about them.",
        "",
        f"- Evaluated rows: {data['evaluated_ended']} ended, {data['evaluated_not_ended']} not ended",
        f"- Dataset SHA-256: `{data['sha256'] or 'not available'}`",
        f"- Predictions SHA-256: `{report['predictions']['sha256'] or 'not available'}`",
        "- Latency: not measured",
    ]
    if report["findings"]:
        lines += ["", "## Findings", ""]
    for f in report["findings"]:
        where = f", first at row {f['first_row']}" if f["first_row"] else ""
        lines.append(
            f"- {f['effect']} `{f['source']}/{f['code']}` ({f['count']}{where}): {f['message']}"
        )
    lines += ["", "## Metrics", ""]
    if metrics is None:
        lines.append("None. Metrics are published only with SCORED.")
    else:
        floor, chance = metrics["fpr_at_tpr_floor"], metrics["chance_check"]
        lines += [
            "| Metric | Value |",
            "|---|---|",
            f"| ROC-AUC (tie = 1/2) | {_shown(metrics['roc_auc'])} |",
            f"| Standard errors above ROC-AUC 1/2 (diagnostic) | {chance['standard_errors_above_half']} (rounded toward zero) |",
            f"| PR-AUC (average precision, ties together) | {_shown(metrics['pr_auc_average_precision'])} |",
            f"| Brier score | {_shown(metrics['brier'])} |",
            f"| FPR at TPR >= 0.90 | {_shown(floor['fpr'])} |",
            f"| TPR reached there | {_shown(floor['tpr'])} |",
            f"| Exact threshold there (score >= t) | {floor['threshold_exact']} |",
            f"| Counts there | {_counts(floor['confusion'])} |",
            f"| Counts at score >= 0.5 | {_counts(metrics['confusion_at_half'])} |",
        ]
    self_test = report["scorer_self_test"]
    lines += ["", "## What a SCORED file proves", "", *(f"- {x}" for x in FILE_PROVES)]
    lines += ["", "## What no prediction file can prove", "", *(f"- {x}" for x in FILE_CANNOT)]
    lines += ["", "## Predictor probe", "", PROBE_NOT_RUN, ""]
    lines += [
        *(f"- Would show: {x}" for x in PROBE_PROVES),
        *(f"- Limit: {x}" for x in PROBE_CANNOT),
    ]
    lines += [
        "",
        "## Scorer self-test",
        "",
        f"{'Passed' if self_test['passed'] else 'FAILED'}. Covers {self_test['covers']}.",
        "",
        *(
            f"- `{c['name']}`: {c['verdict']} ({', '.join(f'`{x}`' for x in c['codes']) or 'no findings'})"
            for c in self_test["cases"]
        ),
        "",
    ]
    # Not sorted: the verdict and its warnings come first.
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    return {"SCORE.md": "\n".join(lines).encode(), "score.json": text.encode()}


def summary(report: Row) -> str:
    """Command line text: the verdict alone on the first line, then one line per warning."""
    warnings = (f"WARNING {w['code']}: {w['message']}\n" for w in report["warnings"])
    return "".join([report["verdict"] + "\n", *warnings])


_DIR: Final = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


@contextmanager
def _parent(path: Path) -> Generator[int]:
    """Open the parent directory one component at a time, following no symlink."""
    if not path.name or ".." in path.parts or "\0" in str(path):
        raise ValueError("unsafe path")
    fd = os.open(path.anchor or ".", _DIR)
    try:
        for part in path.parts[bool(path.anchor) : -1]:
            child = os.open(part, _DIR, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _read(path: Path, source: str, findings: Findings) -> bytes | None:
    try:
        with _parent(path) as parent:
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
            fd = os.open(path.name, flags, dir_fd=parent)
            try:
                before = os.fstat(fd)
                if not stat.S_ISREG(before.st_mode):
                    raise ValueError("not a regular file")
                if before.st_size > MAX_BYTES:
                    findings.add(source, "file_too_large")
                    return None
                with os.fdopen(fd, "rb", closefd=False) as handle:
                    raw = handle.read(MAX_BYTES + 1)
                after = os.fstat(fd)
                if len(raw) != before.st_size or after.st_mtime_ns != before.st_mtime_ns:
                    raise ValueError("changed while reading")
                return raw
            finally:
                os.close(fd)
    except ValueError:
        findings.add(source, "file_unsafe")
    except OSError as exc:
        unsafe = (errno.ELOOP, errno.ENOTDIR, errno.EISDIR, errno.ENXIO)
        code = "file_unsafe" if exc.errno in unsafe else "file_unreadable"
        findings.add(source, "file_missing" if exc.errno == errno.ENOENT else code)
    return None


def _publish(output: Path, files: dict[str, bytes]) -> None:
    """Place a complete new 0700 directory (Linux). A failure may leave the private staging
    directory behind: deleting it by name could hit an entry somebody else put there."""
    with _parent(output) as parent:
        try:
            os.stat(output.name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise FileExistsError(errno.EEXIST, "output exists")
        stage = ".turn-endpoint-" + secrets.token_hex(16)
        os.mkdir(stage, 0o700, dir_fd=parent)
        folder = os.open(stage, _DIR, dir_fd=parent)
        try:
            for name, content in files.items():
                flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW | os.O_CLOEXEC
                with os.fdopen(os.open(name, flags, 0o600, dir_fd=folder), "wb") as handle:
                    handle.write(content)
                    handle.flush()
                    os.fsync(handle.fileno())
            os.fsync(folder)
            base = Path(f"/proc/self/fd/{parent}")
            atomic_place_new(base / stage, base / output.name)
            os.fsync(parent)
        finally:
            os.close(folder)


def run(dataset: Path, predictions: Path, output: Path, *, split: str = "test") -> Row:
    """Score two files into a new directory and return the report."""
    findings = Findings()
    raw = _read(dataset, "dataset", findings), _read(predictions, "predictions", findings)
    report = score_raw(*raw, split=split, findings=findings)
    _publish(output, render(report))
    return report
