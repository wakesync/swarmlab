"""Offline consistency grader for structured extractions of research sources.

It checks an extraction that somebody made from a source, never the source itself. Nothing in
this repository writes extractions: ``srps-extraction/v1`` and ``srps-bibliography/v1`` are
new formats that are defined here. Nothing in the input is signed. The caller has to know
where the bundle came from.

**Bundle.** A directory with

- ``corpus_manifest.json``: the SRPS v0.1 list, with exactly its fields.
- ``extractions/<content_sha256>.json``: one ``srps-extraction/v1`` object for each source.
- ``texts/<content_sha256>.txt``: optional. The retrieved bytes of a source, needed to check
  quotes from it. Used only if they have that digest.

**Extraction.** Every field is required and no other is allowed. All numbers in the JSON are
integers. A reported decimal is a string that keeps the printed digits, because ``"2.50"`` and
``"2.5"`` make different claims. Never pad digits that the source does not print. The decimal
sign is a point. A minus may be ``-`` or U+2212, and digits may be grouped by spaces (also
no-break, thin or narrow ones). Commas are refused, because ``1,234`` can mean two things. So
is a percent sign. A malformed field makes the whole extraction unusable and its source
INCOMPLETE. The report names the first such field.

- ``schema``, ``source_id``, ``content_sha256``: the last two must match the manifest.
- ``text_format``: ``plain`` if the retrieved bytes are the readable text itself. HTML, LaTeX
  and PDF are ``other``, because markup inside a sentence would hide a quote.
- ``claim_type``: ``computational`` (a claim about runs of a program, model or agent) or
  ``other``.
- ``replication_status``: the SRPS value. It is copied, not verified.
- ``citations``: list of ``citation_id`` and ``quote``. The quote is null unless the source
  quotes the cited work word for word in its own language: a translation would not be found.
- ``statistics``: list of the records below.
- ``rigor``: null for ``other``. For ``computational`` an object with ``treatment`` (``prompt``,
  ``model``, ``tools``), ``baseline`` (null, or the same with ``matched_budget``),
  ``declared_differences`` (which of prompt, model and tools the source says differ),
  ``seeds``, ``ablation_present`` and ``spend`` (``usd``, ``tokens``, ``compute_hours``). A null
  text, seed count or spend figure means that the source does not state it. ``usd`` is a
  decimal string or ``free``, ``compute_hours`` a decimal string, ``tokens`` an integer.

A null ``citations`` or ``statistics``, or a null ``rigor`` of a computational source, means
"not extracted" and gives INCOMPLETE. An empty list means that the source has none.

**Statistics.** In each record, false for the condition means that the check does not apply.
A null, or a count of zero to divide by, means that the source does not state enough, which is
a warning. Parts that already exceed the whole are impossible even if others are missing, and so
is more than 100 percent of a known positive denominator without a numerator. No other check is
made for a missing numerator.

- ``mean``: ``mean``, ``n``, ``items``, condition ``is_integer_scale``. True only for a plain
  unweighted mean of whole numbers. ``n`` is the number of people behind this very mean, not
  the size of the study: missing answers would otherwise look like an error. ``items`` is the
  number of answers averaged for each person, 1 for a single question or a sum score.
- ``percentage``: ``numerator``, ``denominator``, ``reported``, ``unit`` (``percent`` or
  ``proportion``), condition ``is_unweighted``. True only if the numerator counts a part of the
  denominator. Growth rates and ratios that can exceed 100 percent are false.
- ``count_sum``: ``parts``, ``total``, condition ``exclusive_and_complete``.
- ``share_sum``: ``parts``, ``unit``, condition ``exclusive_and_complete``. The whole is
  exactly 100 percent or 1.

**Arithmetic.** Everything is exact. A figure with step u (0.01 for ``2.50``) can be the
rounded form of any value within u/2, both ends included. That is the union of half up, half
even and half down. If only a value less than u away fits, the figure may have been cut off,
rounded up or rounded twice. That is a warning, since it is not impossible. If nothing fits, it
is a flag. A mean is a whole number divided by ``n * items``. From ``10 ** decimals`` answers
on, every mean is possible. Shares may miss the whole by the sum of their rounding, and no
share is below zero.

Honest software can print a figure that exact arithmetic cannot give: ``int(29 / 50 * 100)`` is
57. So before a figure is flagged, these calculations of ``count / total`` times a factor are
repeated with the rounding of binary64 (nearest, ties to even) after every operation:

1. divide, then scale: ``count / total * factor``
2. scale, then divide: ``count * factor / total``
3. reciprocal first: ``1 / total * count * factor``
4. scaled reciprocal first: ``factor / total * count``

The factor is 100 for percent and 1 otherwise. The result is printed to the nearest digit, or
multiplied by ``10 ** decimals``, turned into a whole number and divided again. That power can
also be part of the factor. The whole number is ``floor(y)``, ``ceil(y)`` or ``floor(y + 0.5)``,
where the addition is rounded as well. The last one is not the same as rounding to the nearest
number: it treats negative numbers differently and can be one off for large ones. If one of
these prints the figure, it is a warning, otherwise a flag. In detail:

- A mean is ``total score / answers``, with the sign of the figure. All scores have one sign. If
  ``items`` is not a power of two, the mean of the averages of all people (each divided by
  ``items``) is tried too, for every way to spread the score over them and every order of adding.
- Shares do not state their total, so only orders 1 and 2 are tried, on the reduced fractions.
  Every share has to be exactly one step off and printed that way.

A figure that only a simulation could clear is a warning that names the limit if there was none:

- ``score_limit``: the total score of the mean is above ``2 ** 53``.
- ``way_limit``: adding the averages takes more than 10,000 combinations (``MAX_WAYS``).
- ``source_limit``: the applicable means of one source need more than 50 different cases of
  score, people and items (``MAX_CASES``). The 50 smallest absolute scores are admitted, then by
  people and items, whatever the order of the rows, and serve every row that needs them.
- ``share_limit``: ``factor * 10 ** decimals`` is above 100,000 for at least one of the shares
  that are one step off, so it has more than 3 decimals in percent or 5 in a proportion. This is outside the guaranteed
  range: up to there every product in order 2 is exact for totals up to ``10 ** 10``
  (``MAX_SHARE_TOTAL``), beyond it the result may depend on the counts, which are not stated.
  Within the range, shares of a larger total are not covered and can be flagged wrongly.

Nothing else is covered: other orders, such as the mean of the averages of the items, binary32
(which prints 1/3 as ``0.333333343``) and other number formats. Their errors can be flagged.

**Citations.** An ID resolves if it equals a ``source_id``, or names the same work as a
``canonical_locator`` or an entry of the bibliography index. Only these spellings are the same:

- arXiv: with ``arXiv:``, as an arxiv.org URL, as a 10.48550 DOI, or a bare new-style number.
  Case, version and a subject class do not matter.
- DOI: bare, with ``doi:`` or as a doi.org URL. The case of ASCII letters does not matter.
- Such a URL counts only on arxiv.org, www.arxiv.org, export.arxiv.org, doi.org, dx.doi.org or
  www.doi.org, with the default port, and without a query, a fragment, a ``%``, a backslash, an
  empty path segment or a ``.`` or ``..`` segment.
- Everything else, all other URLs included, has to be equal character by character.

If an ID only resembles a known one, it is unresolved and the source INCOMPLETE. Differences of
this kind are http and https, ``www.``, the port of either scheme, leading zeros of a port, dot
segments, case, spaces, punctuation, Unicode form, accents, percent encoding, another query or
fragment, and words around a URL. The same holds for a DOI or arXiv number inside another URL, a
query or a file name, with or without endings such as ``/full``, ``.pdf`` or ``v2``. Several
differences at once are fine.

A line break can leave a space in a DOI or arXiv ID. Spaces next to ``/``, ``.``, ``-`` or ``_``
are removed as well, and a hyphen before the space is tried both ways. In a DOI, link or arXiv ID
that is found in the text, at most ``MAX_JOINS`` line breaks are repaired, hyphens included. A
space anywhere else in it is not repaired. The limit does not apply to the citation as a whole:
it is also compared by its letters and digits alone, however many spaces and punctuation marks it
has. ``10.1000/abc. 2020`` can be a broken ID or the end of a sentence, so it resembles both
``10.1000/abc`` and ``10.1000/abc.2020``.

A link can go on after the DOI, so its shortened forms are compared too, but only with complete
IDs. Two citations that share no more than a shortened form, such as the journal, do not resemble
each other. This also holds if both go on after the same DOI in different ways.

An ID that resembles nothing is phantom only if the caller
pinned an index by digest and that index declares ``coverage`` ``complete``. Otherwise it is
unresolved as well. A real work that a complete index leaves out, or lists only under another
kind of ID, is called phantom: this is the responsibility of whoever pins the index.

**Quotes.** Letters, digits and combining marks are compared, without spaces. So a very short
quote can also be found across the border of two words. Parts around an ellipsis or square
brackets must occur in order. If this fails, accents and other marks are ignored too, and the
quote is ungrounded only if it has a run of five words and no such run is in the text. Then it
counts with the phantom citations. Otherwise it is inexact, a warning. A word is what stands
between spaces, has two letters in a row as written (a ligature is one) and no digit. Combining
marks and zero-width joiners do not separate letters. A word that is hyphenated at the end of a
line is one word. In scripts without spaces a whole phrase is one word, so a false quote there
is only a warning.

A quote is unchecked and the source INCOMPLETE without a plain text with the right digest, if
the quote is absent and the arXiv version in the citation is not that of the corpus, or if all
quote searches together exceed ``MAX_SEARCH`` characters.

**Spend.** A cost of ``free``, zero or at most 1e-7 USD is a nominal price, not a disclosure
and not proof of a cheap run. It is always a warning. Zero tokens or hours disclose nothing
either. Spend counts as missing unless a usable cost, token count or number of hours is left.

**Setup.** The prompt, model and tools of both arms are compared as exact texts. Another
spelling of the same model is reported as a difference, which is a warning.

**Grades.** The worst finding decides.

- ``GRADE_C_SLOP`` (``reject``): a phantom or ungrounded citation, an impossible figure, or a
  severe methodological failure. The latter is a computational claim with no baseline, fewer
  than two stated seeds, no ablation and no spend, all four together.
- INCOMPLETE (no grade and no SRPS record): something above could not be checked.
- ``GRADE_B_RETEST`` (``warn``): any other missing rigor, an undeclared difference between the
  arms, an inexact quote, a figure that is not testable, not simulated or only fits when cut off
  or with a binary64 error, or a replication status of ``unverified`` or ``failed_replication``.
- ``GRADE_A`` (``pass``): none of these in what the extraction lists.

``anti_slop_audit.json`` has one flag for each kind of impossible figure in a source, with the
number of figures, such as ``impossible_mean:12``. ``grades.json`` lists every figure with a
finding. An audit above the 4 MiB limit of SRPS is an error, and nothing is published.

``verify_publication`` refuses an audit that lacks a source, so an incomplete corpus cannot
be published as if it were graded.

**Cannot be detected.** A wrong, invented or selective extraction, including one that leaves
out the bad figures or sets a condition to the wrong value. Whether a cited work supports the
claim. False figures that are arithmetically possible. Whether a disclosure is true.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import stat
import unicodedata
from collections import Counter
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from fractions import Fraction
from functools import lru_cache
from itertools import islice
from math import ceil, floor
from pathlib import Path
from typing import Any, Literal, NamedTuple, Never, cast

from swarmlab.contracts.atomic import atomic_place_new
from swarmlab.contracts.harness_policy import loads_strict_json
from swarmlab.contracts.secret_guard import detect_credential, detect_in_object
from swarmlab.telemetry.research_pub_verifier import LIMIT, TIERS

type Obj = dict[str, Any]
type Fit = Literal[
    "rounded",
    "cut",
    "imprecise",
    "score_limit",
    "way_limit",
    "source_limit",
    "share_limit",
    "impossible",
]
type Case = tuple[int, int, int]
type Quoted = Literal["verbatim", "inexact", "absent"]

EXTRACTION_SCHEMA = "srps-extraction/v1"
BIBLIOGRAPHY_SCHEMA = "srps-bibliography/v1"
REPORT_SCHEMA = "srps-antislop-grades/v1"
EXIT = {"NO_REJECTIONS": 0, "REJECTED_SOURCES": 1, "INCOMPLETE": 2}
SLOP_VERDICT = {"GRADE_A": "pass", "GRADE_B_RETEST": "warn", "GRADE_C_SLOP": "reject"}

MAX_BYTES = 4 * 1024 * 1024
MAX_SOURCES = 512
MAX_ROWS = 10_000
MAX_PARTS = 1_000
MAX_QUOTES = 500
MAX_COUNT = 10**15
MAX_SEARCH = 2 * 10**10
RUN_WORDS = 5
NOMINAL_USD = Fraction(1, 10**7)
EPSILON = Fraction(1, 2**52)
MAX_EXACT = 2**53
MAX_WAYS = 10_000
MAX_CASES = 50
MAX_SHARE_TOTAL = 10**10
MAX_JOINS = 6

_KINDS = ("paper", "preprint", "journal", "blog", "post", "dataset", "code_repo")
_REPLICATION = ("replicated", "failed_replication", "not_applicable", "unverified")
_WHOLE = {"percent": 100, "proportion": 1}
_SETUP = ("prompt", "model", "tools")
_DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK

NOTES = (
    "The caller supplies corpus_manifest.json, one extraction for each source, optional texts for quotes and an optional bibliography index with its digest. All of them are unsigned. The digests show which files were graded, not who made them.",
    "This grades an extraction that somebody made from each source. It does not read the source itself. A wrong, invented or selective extraction cannot be detected.",
    "GRADE_A means that nothing was found in what the extraction lists. It is not evidence that a claim is true.",
    "Impossible means that no value fits under half up, half even or half down, nor when the figure was cut off or rounded up. It relies on the counts, digits and conditions that the extraction states.",
    "Before a figure is flagged, four calculation orders are repeated with binary64 rounding: divide then scale, scale then divide, reciprocal first, and scaled reciprocal first. Each is printed to the nearest digit, or scaled by a power of ten, cut off, rounded up or put through floor(y + 0.5), and divided again. For means of several items the mean of the averages of all people is included, for scores of one sign. For shares only the first two orders are, because their total is not known. A figure that one of them prints is a warning.",
    f"Some figures are not simulated and only give a warning that names the limit: a mean with a total score above 2**53, one that needs more than {MAX_WAYS:,} combinations of averages, one beyond the {MAX_CASES} different cases that are simulated for each source, and share sums where at least one of the shares that are one step off has more than 3 decimals in percent or 5 in a proportion, which is outside the range where the unknown counts cannot matter. The 50 smallest absolute scores are admitted, whatever the order of the rows. Such a warning is not evidence that the figure is right.",
    "No other order or number format is covered, for example the mean of item averages, binary32, or shares of a total above 10**10. A figure that only such software prints is flagged wrongly.",
    "A phantom citation has an ID that neither equals nor resembles any ID in the corpus or in the pinned index, which declares itself complete. A real work that the index leaves out, or lists under another kind of ID, looks the same.",
    "A resolved citation has an ID that matches an entry of the corpus or of the pinned index. Whether that entry is a real work, and whether it supports the claim, is not checked.",
    "An ungrounded quote has a run of five words, and no such run is in the retrieved text. The source may have quoted another edition of that work.",
    "A word has two letters in a row and no digit, and words are what stands between spaces. In scripts without spaces, and in quotes with many one-letter words, a false quote is therefore only a warning.",
    "Severe methodological failure is a rule of this grader: a computational claim with no baseline, fewer than two stated seeds, no ablation and no usable spend, all four together. Each one alone is a warning.",
    "Replication status, budgets, ablations, seeds and spend are copied from the extraction, not verified. For claims that are not computational, ablation_present is false because none was asked for.",
    "A cost of free, zero or at most 1e-7 USD is a nominal price. It counts as a missing disclosure, not as a cheap run.",
    "An INCOMPLETE source has no record in anti_slop_audit.json, so an SRPS publication with it is refused.",
)

INVALID = {
    "missing_field": "This field is missing.",
    "unknown_field": "This object has a field that the format does not have.",
    "wrong_type": "This value has the wrong type.",
    "invalid_value": "This value is not allowed here.",
    "unreadable_json": "The file is not strict JSON with whole numbers only.",
    "unreadable_file": "The file is not a regular file within the size limit.",
}


class Malformed(ValueError):
    """A fixed code and a place made of field names of the format, never input text."""

    def __init__(self, code: str) -> None:
        super().__init__("invalid input")
        self.code = code
        self.where = ""


class SizeError(ValueError):
    """The SRPS verifier would refuse the audit because of its size."""


def _refuse(code: str = "invalid_value") -> Never:
    raise Malformed(code)


def _require(ok: object, code: str = "invalid_value") -> None:
    if not ok:
        _refuse(code)


# Exact arithmetic ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Reported:
    """A printed decimal: its value and the size of one unit in its last place."""

    value: Fraction
    step: Fraction
    text: str = field(default="", compare=False)


def parse_reported(text: object, *, signed: bool = False) -> Reported:
    if not isinstance(text, str):
        _refuse("wrong_type")
    plain = text.replace("\u2212", "-")
    if re.match(r"-?[1-9][0-9]{0,2}([ \u00a0\u2009\u202f])[0-9]{3}(?:\1[0-9]{3})*(?:\.|$)", plain):
        plain = re.sub("[ \u00a0\u2009\u202f]", "", plain)
    match = re.fullmatch(r"(-?)(?=\.?[0-9])(?:0|[1-9][0-9]{0,11})?(?:\.([0-9]{1,9}))?", plain)
    if match is None or (match[1] and not signed):
        _refuse()
    return Reported(Fraction(plain), Fraction(1, 10 ** len(match[2] or "")), plain)


def _double(value: Fraction) -> Fraction:
    """The nearest binary64 number, ties to even. No value here leaves the normal range."""
    if not value:
        return value
    exponent = abs(value.numerator).bit_length() - value.denominator.bit_length()
    if abs(value) < Fraction(2) ** exponent:
        exponent -= 1
    unit = Fraction(2) ** (exponent - 52)
    return round(value / unit) * unit


def _orders(count: Fraction, total: int, factor: int) -> tuple[Fraction, ...]:
    """The four calculations of the module text, each step rounded to binary64."""
    return (
        _double(_double(count / total) * factor),
        _double(_double(count * factor) / total),
        _double(_double(_double(Fraction(1, total)) * count) * factor),
        _double(_double(Fraction(factor, total)) * count),
    )


@lru_cache(maxsize=4096)
def _prints(
    reported: Reported, count: Fraction, total: int, whole: int = 1, orders: int = 4
) -> bool:
    """Does one of the first ``orders`` calculations print the figure?"""
    scale = reported.step.denominator
    shown = _orders(count, total, whole)[:orders]
    scaled = {_double(x * scale) for x in shown}
    scaled.update(_orders(count, total, whole * scale)[:orders])
    ends = {end for y in scaled for end in (floor(y), ceil(y), floor(_double(y + Fraction(1, 2))))}
    results = {*shown, *(_double(Fraction(end, scale)) for end in ends)}
    return any(2 * abs(x - reported.value) <= reported.step for x in results)


def _double_int(value: int) -> int:
    """``_double`` for a positive fixed-point number."""
    extra = value.bit_length() - 53
    return value if extra <= 0 else round(Fraction(value, 1 << extra)) << extra


def _too_many(score: int) -> bool:
    """Two people alone already have this many ways to share the scores up to ``score``."""
    return score * (score - 1) // 2 > MAX_WAYS


@lru_cache(maxsize=4096)
def _average_sums(score: int, people: int, items: int) -> frozenset[Fraction] | None:
    """Every binary64 sum of the averages of all people, or None if there are too many ways.

    ``table[p][s]`` holds the sums for a score ``s`` spread over at most ``p`` people. Any order
    of adding splits them into two groups. People without points add nothing.
    """
    people = min(people, score)
    if people > 1 and _too_many(score):
        return None
    unit = 2**128
    table: list[list[set[int]]] = [[]]
    first = [{int(_double(Fraction(s, items)) * unit)} for s in range(score + 1)]
    ways = 0
    for p in range(1, people + 1):
        row = [set(sums) for sums in (table[p - 1] if p > 1 else first)]
        table.append(row)
        for s in range(2, score + 1) if p > 1 else ():
            for left in range(1, p // 2 + 1):
                for part in range(1, s):
                    a_sums, b_sums = table[left][part], table[p - left][s - part]
                    ways += len(a_sums) * len(b_sums)
                    if ways > MAX_WAYS:
                        return None
                    row[s].update(_double_int(a + b) for a in a_sums for b in b_sums)
    return frozenset(Fraction(x, unit) for x in table[people][score])


def value_fit(reported: Reported, part: int, total: int, whole: int) -> Fit:
    """Can ``part`` of ``total``, as a share of ``whole``, be printed as ``reported``?"""
    exact = Fraction(whole * part, total)
    distance = abs(exact - reported.value)
    if 2 * distance <= reported.step:
        return "rounded"
    if distance < reported.step:
        return "cut"
    if distance > reported.step + exact * EPSILON * 8:
        return "impossible"
    return "imprecise" if _prints(reported, Fraction(part), total, whole) else "impossible"


def _mean_search(reported: Reported, n: int, items: int) -> tuple[Fit | None, list[Case]]:
    """The answer, or the cases of score, people and items that decide it."""
    answers = n * items
    value, step = abs(reported.value) * answers, reported.step * answers
    if ceil(value - step / 2) <= floor(value + step / 2):
        return "rounded", []
    # The next whole number above value - step, if still below value + step.
    if floor(value - step) + 1 < value + step:
        return "cut", []

    def scores(roundings: int) -> range:
        """Total scores that so many roundings could turn into the figure. Never zero."""
        slack = step + (value + 2 * step) * roundings * EPSILON
        return range(max(1, ceil(value - slack)), floor(value + slack) + 1)

    if value + step > MAX_EXACT:  # one rounding can already move the score by a whole point
        return "score_limit", []
    for sign in _signs(reported):
        if any(_prints(reported, Fraction(sign * score), answers) for score in scores(8)):
            return "imprecise", []
    if n == 1 or items & (items - 1) == 0:  # these averages are exact
        return "impossible", []
    wide = scores(n + 8)
    if wide and _too_many(wide[-1]):
        return "way_limit", []
    return None, [(score, n, items) for score in wide]


def _signs(reported: Reported) -> tuple[int, ...]:
    return (1, -1) if not reported.value else (1,) if reported.value > 0 else (-1,)


def mean_fit(
    reported: Reported, n: int, items: int = 1, admitted: frozenset[Case] | None = None
) -> Fit:
    """Can a whole number divided by ``n * items`` be printed as ``reported``? (GRIM)

    Only the cases in ``admitted`` are simulated, or all of them without it.
    """
    fit, cases = _mean_search(reported, n, items)
    if fit is not None:
        return fit
    limits: set[Fit] = set()
    for case in cases:
        if admitted is not None and case not in admitted:
            limits.add("source_limit")
            continue
        sums = _average_sums(*case)
        if sums is None:
            limits.add("way_limit")
        elif any(_prints(reported, sign * x, n) for sign in _signs(reported) for x in sums):
            return "imprecise"
    return "way_limit" if "way_limit" in limits else "source_limit" if limits else "impossible"


def share_range(parts: Sequence[Reported]) -> tuple[Fraction, Fraction]:
    """Smallest and largest exact sum of rounded, non-negative shares."""
    low = sum((max(Fraction(0), p.value - p.step / 2) for p in parts), Fraction(0))
    return low, sum((p.value + p.step / 2 for p in parts), Fraction(0))


def share_fit(parts: Sequence[Reported], whole: int, *, more: bool = False) -> Fit:
    """Can exclusive and complete shares of ``whole`` be printed as ``parts``?

    ``more`` says that further shares are not stated, so only too much is impossible.
    """
    low, high = share_range(parts)
    if low <= whole and (more or whole <= high):
        return "rounded"
    lows = [max(Fraction(0), p.value - p.step) for p in parts]
    highs = [p.value + p.step for p in parts]
    low, high = sum(lows, Fraction(0)), sum(highs, Fraction(0))
    if low < whole and (more or whole < high):
        return "cut"
    # Now every share has to be exactly one step off, or zero.
    ends = lows if low == whole else highs if high == whole else []
    off = [(p, end / whole) for p, end in zip(parts, ends, strict=False) if end != p.value]
    if not off:
        return "impossible"
    if all(_prints(p, Fraction(x.numerator), x.denominator, whole, 2) for p, x in off):
        return "imprecise"
    # Up to this limit all products of order 2 are exact, so the reduced fractions decide.
    # A total T cannot come close to a step without reaching it either: the distance is at least
    # 1 / T of a step, and the error at most 1.5 * 2**-52 * finest.
    finest = whole * max(p.step.denominator for p, _ in off)
    return "share_limit" if finest * MAX_SHARE_TOTAL > MAX_EXACT else "impossible"


def _plain(value: Fraction) -> str:
    """Exact text of a finite decimal. The size limits keep it within 28 digits."""
    return format(Decimal(value.numerator) / Decimal(value.denominator), "f")


# Untrusted input ----------------------------------------------------------------------------


def _integer(text: str) -> int:
    _require(len(text) <= 17)
    return int(text)


def _no_float(_: str) -> Never:
    _refuse()


def _decode(raw: bytes) -> Any:
    try:
        text = raw.decode("utf-8")
        loads_strict_json(text)  # duplicate keys, nonstandard constants and depth
        value = json.loads(text, parse_float=_no_float, parse_int=_integer)
        json.dumps(value, ensure_ascii=False).encode()  # lone surrogates
    except (ValueError, RecursionError):
        raise Malformed("unreadable_json") from None
    return value


def _fields(value: object, names: str) -> Obj:
    if not isinstance(value, dict):
        _refuse("wrong_type")
    row = cast(Obj, value)
    for name in names.split():
        if name not in row:
            error = Malformed("missing_field")
            error.where = f".{name}"
            raise error
    _require(len(row) == len(names.split()), "unknown_field")
    return row


def _get[T](row: Obj, name: str, read: Callable[[object], T]) -> T:
    """Read one field. An error gets the name of the field."""
    try:
        return read(row[name])
    except Malformed as error:
        error.where = f".{name}{error.where}"
        raise


def _each[T](read: Callable[[object], T], limit: int = MAX_ROWS) -> Callable[[object], list[T]]:
    """Read a list. An error gets the position in the list."""

    def rows(value: object) -> list[T]:
        if not isinstance(value, list):
            _refuse("wrong_type")
        items = cast(list[object], value)
        _require(len(items) <= limit)
        result: list[T] = []
        for number, item in enumerate(items):
            try:
                result.append(read(item))
            except Malformed as error:
                error.where = f"[{number}]{error.where}"
                raise
        return result

    return rows


def _maybe[T](read: Callable[[object], T]) -> Callable[[object], T | None]:
    return lambda value: None if value is None else read(value)


def _text(value: object) -> str:
    if not isinstance(value, str):
        _refuse("wrong_type")
    _require(value.strip() and len(value) <= 2_000 and "\x00" not in value)
    return value


def _one_of(*allowed: str) -> Callable[[object], str]:
    def choice(value: object) -> str:
        if not isinstance(value, str):
            _refuse("wrong_type")
        _require(value in allowed)
        return value

    return choice


def _flag(value: object) -> bool:
    if type(value) is not bool:
        _refuse("wrong_type")
    return value


def _count(value: object) -> int:
    if type(value) is not int:
        _refuse("wrong_type")
    _require(0 <= value <= MAX_COUNT)
    return value


def _digest(value: object) -> str:
    text = _text(value)
    _require(re.fullmatch("[0-9a-f]{64}", text))
    return text


def _source(value: object) -> Obj:
    row = _fields(
        value,
        "source_id source_kind canonical_locator content_sha256 retrieved_at_utc evidence_tier",
    )
    _require(_get(row, "source_id", _text).isprintable())
    _get(row, "canonical_locator", _text)
    _get(row, "content_sha256", _digest)
    _get(row, "source_kind", _one_of(*_KINDS))
    _get(row, "evidence_tier", _one_of(*TIERS))
    stamp = _get(row, "retrieved_at_utc", _text)
    _require(
        re.fullmatch(
            r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?(?:Z|\+00:00)",
            stamp,
        )
    )
    datetime.fromisoformat(stamp)
    return row


def _manifest(raw: bytes) -> list[Obj]:
    """The same rules as the SRPS v0.1 verifier, plus printable IDs."""
    rows = _each(_source, MAX_SOURCES)(_decode(raw))
    _require(rows)
    for name in ("source_id", "canonical_locator", "content_sha256"):
        _require(len({row[name] for row in rows}) == len(rows))
    return rows


# Findings -----------------------------------------------------------------------------------


@dataclass
class Findings:
    """What was found for one source. Texts are fixed or hold checked numbers only."""

    reject: list[Obj] = field(default_factory=list[Obj])
    incomplete: list[Obj] = field(default_factory=list[Obj])
    warn: list[Obj] = field(default_factory=list[Obj])
    flags: Counter[str] = field(default_factory=Counter[str])
    ungrounded: int = 0
    checked: dict[str, int] = field(
        default_factory=lambda: dict(
            citations=0,
            quotes=0,
            statistics=0,
            not_applicable=0,
            not_testable=0,
            not_simulated=0,
        )
    )

    @property
    def grade(self) -> str | None:
        if self.reject:
            return "GRADE_C_SLOP"
        if self.incomplete:
            return None
        return "GRADE_B_RETEST" if self.warn else "GRADE_A"


def _finding(code: str, target: str, detail: str) -> Obj:
    return dict(code=code, target=target, detail=detail)


_DOUBTS: dict[Fit, tuple[str, str]] = {
    "cut": (
        "fits_only_if_cut_off",
        "The figure fits only if it was cut off, rounded up or rounded twice.",
    ),
    "imprecise": ("float_precision_unclear", "The figure fits only with a binary64 error."),
    "score_limit": (
        "not_simulated_score_limit",
        "Not simulated: the total score is above 2**53. A binary64 error could explain the figure.",
    ),
    "way_limit": (
        "not_simulated_way_limit",
        f"Not simulated: the averages can be added in more than {MAX_WAYS:,} ways.",
    ),
    "source_limit": (
        "not_simulated_source_limit",
        f"Not simulated: this source needs more than {MAX_CASES} different cases.",
    ),
    "share_limit": (
        "not_simulated_share_limit",
        "Not simulated: outside the guaranteed range, so the result may depend on the counts, which are not stated.",
    ),
}


def _mean_row(row: Obj) -> tuple[bool | None, Reported, int | None, int | None]:
    r = _fields(row, "kind mean n items is_integer_scale")
    return (
        _get(r, "is_integer_scale", _maybe(_flag)),
        _get(r, "mean", lambda value: parse_reported(value, signed=True)),
        _get(r, "n", _maybe(_count)),
        _get(r, "items", _maybe(_count)),
    )


def _admit(rows: list[Obj]) -> frozenset[Case]:
    """Choose the cases to simulate for one source. The order of the rows does not matter."""
    cases: set[Case] = set()
    for row in rows:
        if row.get("kind") == "mean":
            try:
                applies, reported, n, items = _mean_row(row)
            except Malformed:
                continue  # reported when the row itself is checked
            if applies and n and items:
                cases.update(_mean_search(reported, n, items)[1])
    return frozenset(sorted(cases)[:MAX_CASES])


def _statistic(
    found: Findings, row: Obj, target: str, admitted: frozenset[Case] | None = None
) -> None:
    kind = row.get("kind")
    fit: Fit | None = None
    if kind == "mean":
        applies, reported, n, items = _mean_row(row)
        code = "impossible_mean"
        detail = f"No whole-number total of {n} x {items} answers gives a mean of {reported.text}."
        if applies and n and items:
            fit = mean_fit(reported, n, items, admitted)
    elif kind == "percentage":
        r = _fields(row, "kind numerator denominator reported unit is_unweighted")
        applies = _get(r, "is_unweighted", _maybe(_flag))
        reported = _get(r, "reported", parse_reported)
        unit = _get(r, "unit", _one_of(*_WHOLE))
        whole = _WHOLE[unit]
        part = _get(r, "numerator", _maybe(_count))
        total = _get(r, "denominator", _maybe(_count))
        code = "impossible_percentage"
        detail = f"{part} of {total} is not {reported.text} ({unit})."
        if part is not None and total is not None and part > total:
            fit, code = "impossible", "part_exceeds_whole"
            detail = f"The part {part} is larger than the whole {total}."
        elif applies and part is not None and total:
            fit = value_fit(reported, part, total, whole)
        elif part is None and total and reported.value > whole:
            fit, code = "impossible", "percentage_exceeds_whole"
            detail = f"No part of {total} is {reported.text} ({unit})."
    elif kind == "count_sum":
        r = _fields(row, "kind parts total exclusive_and_complete")
        applies = _get(r, "exclusive_and_complete", _maybe(_flag))
        counts = _get(r, "parts", _each(_maybe(_count), MAX_PARTS))
        _require(counts)
        total = _get(r, "total", _maybe(_count))
        known = [c for c in counts if c is not None]
        code = "impossible_count_sum"
        detail = f"The parts add up to {sum(known)}, not {total}."
        if total is not None and (len(known) == len(counts) or sum(known) > total):
            fit = "rounded" if sum(known) == total else "impossible"
    elif kind == "share_sum":
        r = _fields(row, "kind parts unit exclusive_and_complete")
        applies = _get(r, "exclusive_and_complete", _maybe(_flag))
        whole = _WHOLE[_get(r, "unit", _one_of(*_WHOLE))]
        shares = _get(r, "parts", _each(_maybe(parse_reported), MAX_PARTS))
        _require(shares)
        stated = [s for s in shares if s is not None]
        low, high = share_range(stated)
        code = "impossible_share_sum"
        detail = f"The rounded shares allow {_plain(low)} to {_plain(high)}, not {whole}."
        if applies:
            fit = share_fit(stated, whole, more=len(stated) < len(shares))
        if len(stated) < len(shares) and fit != "impossible":
            fit = None
    else:
        error = Malformed("invalid_value")
        error.where = ".kind"
        raise error

    if applies is False:
        found.checked["not_applicable"] += 1
    elif applies is None or fit is None:
        found.checked["not_testable"] += 1
        found.warn.append(
            _finding(
                "not_testable", target, "The source does not state enough to check this figure."
            )
        )
    else:
        found.checked["not_simulated" if fit.endswith("_limit") else "statistics"] += 1
        if fit == "impossible":
            found.reject.append(_finding(code, target, detail))
            found.flags[code] += 1
        elif fit in _DOUBTS:
            doubt, reason = _DOUBTS[fit]
            found.warn.append(_finding(doubt, target, reason))


def _setup(extra: str = "") -> Callable[[object], Obj]:
    def read(value: object) -> Obj:
        row = _fields(value, f"prompt model tools {extra}")
        for name in _SETUP:
            _get(row, name, _maybe(_text))
        if extra:
            _get(row, extra, _flag)
        return row

    return read


def _usd(value: object) -> Fraction:
    return Fraction(0) if value == "free" else parse_reported(value).value


def _spend(value: object) -> tuple[bool, bool]:
    """Return whether any usable figure is disclosed, and whether the cost is only nominal."""
    r = _fields(value, "usd tokens compute_hours")
    tokens = _get(r, "tokens", _maybe(_count))
    hours = _get(r, "compute_hours", _maybe(parse_reported))
    usd = _get(r, "usd", _maybe(_usd))
    nominal = usd is not None and usd <= NOMINAL_USD
    usable = bool(tokens) or (hours is not None and hours.value > 0)
    return usable or (usd is not None and not nominal), nominal


def _rigor(found: Findings, value: object) -> bool:
    """Add what is missing. Return whether an ablation is reported."""
    r = _fields(value, "treatment baseline declared_differences seeds ablation_present spend")
    treatment = _get(r, "treatment", _setup())
    baseline = _get(r, "baseline", _maybe(_setup("matched_budget")))
    declared = _get(r, "declared_differences", _each(_one_of(*_SETUP)))
    _require(len(set(declared)) == len(declared))
    seeds = _get(r, "seeds", _maybe(_count))
    ablation = _get(r, "ablation_present", _flag)
    spend, nominal = _get(r, "spend", _spend)

    def warn(code: str, detail: str) -> None:
        found.warn.append(_finding(code, "rigor", detail))

    if baseline is None:
        warn("no_baseline", "No baseline is reported.")
    else:
        if not baseline["matched_budget"]:
            warn("no_matched_budget", "The baseline is not reported to have the same budget.")
        for name in _SETUP:
            if treatment[name] is None or baseline[name] is None:
                warn(f"{name}_not_stated", f"The {name} is not stated for both arms.")
            elif treatment[name] != baseline[name] and name not in declared:
                warn(
                    f"undeclared_{name}_difference",
                    f"The texts for {name} differ between the arms and the source does not say so.",
                )
    if seeds is None:
        warn("seeds_not_stated", "The number of seeds is not stated.")
    elif seeds < 2:
        warn("single_seed", "The claim rests on fewer than two seeds.")
    if not ablation:
        warn("no_ablation", "No ablation is reported.")
    if nominal:
        warn("nominal_spend", "The stated cost is a nominal price, not a usable one.")
    if not spend:
        warn("no_spend", "No usable compute or token spend is reported.")
    if baseline is None and (seeds is None or seeds < 2) and not ablation and not spend:
        found.reject.append(
            _finding(
                "severe_methodological_failure",
                "rigor",
                "A computational claim without baseline, repeated seeds, ablation and spend.",
            )
        )
    return ablation


# Citations ----------------------------------------------------------------------------------

_HOSTS = {
    "arxiv.org": "arxiv",
    "www.arxiv.org": "arxiv",
    "export.arxiv.org": "arxiv",
    "doi.org": "doi",
    "dx.doi.org": "doi",
    "www.doi.org": "doi",
}
_ASCII = re.ASCII | re.IGNORECASE
_KNOWN_URL = re.compile(
    rf"(?:(?:https://)?({'|'.join(map(re.escape, _HOSTS))})(?::443)?"
    rf"|http://({'|'.join(map(re.escape, _HOSTS))})(?::80)?)/([^?#%\\\s]+)",
    _ASCII,
)
_ARCHIVE = r"((?:[a-z]-[a-z]{2,4}|[a-z]{2,8}(?:-[a-z]{2,4})?))(?:\.[a-z-]{2,9})?"
_ARXIV_ID = re.compile(
    rf"(?:([0-9]{{2}}(?:0[1-9]|1[0-2])\.[0-9]{{4,5}})|{_ARCHIVE}(/[0-9]{{7}}))"
    r"(v[1-9][0-9]*)?(?:\s*\[[a-z-]+(?:\.[a-z-]+)?\])?",
    _ASCII,
)
_ARXIV_LABEL = re.compile(r"arxiv:\s*", _ASCII)
_ARXIV_DOI = re.compile(r"10\.48550/arxiv\.", _ASCII)
_DOI_LABEL = re.compile(r"^doi:\s*(?=10\.|https?://|(?:(?:dx|www)\.)?doi\.org/)", _ASCII)
_DOI = re.compile(r"10\.[0-9]{4,9}(?:\.[0-9]+)*/[^\s?#]+")  # \s has to include U+00A0

# The patterns below are for hints only. They run on text in lower case.
_ADDRESS = re.compile(r"([^/?#]*)([^?#]*)(?:\?([^#]*))?(?:#(.*))?", re.DOTALL)
# Possessive quantifiers keep long runs of punctuation from being tried again and again.
_SITE = re.compile(
    r"(?!10\.[0-9])(?=[^\W_][^\s/?#:@]*\.)[^\s/?#:@]++(?<=[^\W_])(?::[0-9]*+)?(?:[/?#]\S*+)?(?!\S)"
)
_DOI_INSIDE = re.compile(r"(?<![0-9])10\.[0-9]{4,9}+(?:\.[0-9]++)*+[/_@:-]++(?=\S*[^\W_])\S++")
_ARXIV_INSIDE = re.compile(
    r"(?<![0-9])(?<!10\.)([0-9]{2}(?:0[1-9]|1[0-2])[._-][0-9]{4,5})(?![0-9])"
    rf"|(?<![a-z0-9])(?!arxiv){_ARCHIVE}[/._-]?([0-9]{{7}})(?![0-9])"
)
_VERSION = re.compile(r"[/._-]?v[0-9]+$")
_DOCUMENT = re.compile(
    r"[/.](?:e?pdf|x?html?|xml|epub|txt|docx?|ps|full|fulltext|full-text|abstract|abs|meta|summary)"
    r"(?:\+html)?$"
)
_EXTENSION = re.compile(r"\.[a-z]{1,5}$")
_BORDER = re.compile(r"[/_,;|)\]}>\"']")
_HYPHENS = ("-", "\u2010", "\u00ad")
_DOI_START = re.compile(
    r"(?<![0-9])10(?:[\u2010\u00ad-]?\s)?\.(?=(?:[\u2010\u00ad-]?\s)?[0-9](?:(?:[\u2010\u00ad-]\s)?[0-9]){3})"
)
# A DOI that ends with a slash and has no digit so far names a journal, not an article.
_JOURNAL = re.compile(r"(?<![0-9])10\.[0-9]{4,9}+(?:\.[0-9]++)*+/[^0-9]*/$")
_SPACE = re.compile(r"\s")
_NEXT_ID = re.compile(r"doi\b|arxiv\b|https?:|10\.[0-9]{4}")
# Where a line break can have left a space inside an ID.
_GAP = re.compile(r"(?:(?<=[/._\u2010\u00ad-])|(?<=%2f))\s++(?=\S)|(?<!\s)\s++(?=[/._\u2010-]\S)")


class Identity(NamedTuple):
    """``exact`` proves that two IDs name the same work. The other keys only hint at it.

    ``full`` holds complete IDs, also without a version or document ending. ``short`` holds what
    is left if a link goes on after the ID. A hint needs a full key on at least one side.
    """

    exact: tuple[str, str]
    version: str
    full: frozenset[str]
    short: frozenset[str]


def _skeleton(text: str) -> str:
    """Letters and digits only, without case, accents and other marks."""
    folded = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKD", folded))


def _unescape(text: str) -> str:
    raw = re.sub(rb"%([0-9a-fA-F]{2})", lambda m: bytes([int(m[1], 16)]), text.encode())
    return unicodedata.normalize("NFKC", raw.decode("utf-8", "replace")).casefold()


def _stages(text: str, start: int, unhyphen: bool) -> tuple[list[tuple[str, bool]], int]:
    """The token at ``start``, then with one, two and more line breaks repaired, and its end.

    True marks a complete token. One that is cut at a possible line break is not complete, unless
    a plain word and more text follow, which looks like the next sentence. ``unhyphen`` also
    removes a hyphen before the break.
    """
    found: list[tuple[str, bool]] = []
    token, end = "", start
    for joins in range(MAX_JOINS + 1):
        space = _SPACE.search(text, start)
        end = space.start() if space else len(text)
        token += text[start:end]
        gap = _GAP.match(text, end) if joins < MAX_JOINS else None
        if not gap or (_has_id(token) and _NEXT_ID.match(text, gap.end())):
            break
        following = _SPACE.search(text, gap.end())
        chunk = text[gap.end() : following.start() if following else len(text)]
        sentence = following is not None and not re.search("[0-9]", chunk)
        found.append((token, sentence and not _JOURNAL.search(token)))
        if unhyphen and token.endswith(_HYPHENS):
            token = token[:-1]
        start = gap.end()
    return [*found, (token, True)], end


def _joined(text: str, unhyphen: bool) -> tuple[str, list[int]]:
    """The text with all line breaks repaired, and where they were."""
    parts: list[str] = []
    breaks: list[int] = []
    size = end = 0
    for gap in _GAP.finditer(text):
        part = text[end : gap.start()]
        if unhyphen and part.endswith(_HYPHENS):
            part = part[:-1]
        parts.append(part)
        size += len(part)
        breaks.append(size)
        end = gap.end()
    return "".join(parts) + text[end:], breaks


def _trimmed(name: str) -> str:
    """Without punctuation at the end."""
    end = len(name)
    while end and not name[end - 1].isalnum():
        end -= 1
    return name[:end]


def _stripped(names: set[str], *endings: re.Pattern[str]) -> set[str]:
    """The DOIs among the names, also without any of the endings."""
    found: set[str] = set()
    for _ in range(5):
        names = set(map(_trimmed, names))
        names = {name for name in names if _DOI_INSIDE.fullmatch(name)} - found
        found |= names
        names = {ending.sub("", name) for name in names for ending in endings}
    return found


def _doi_names(doi: str) -> tuple[set[str], set[str]]:
    """Complete and shortened forms of a DOI in a longer text, URL or file name."""
    full = _stripped({doi, re.split("[?#&]", doi)[0]}, _VERSION, _DOCUMENT)
    borders = [m.start() for m in _BORDER.finditer(doi)]
    cut = {doi[:end] for end in borders[:12] + borders[-4:]}
    return full, _stripped(full | cut, _VERSION, _DOCUMENT, _EXTENSION)


def _has_id(text: str) -> bool:
    return bool(_DOI_INSIDE.search(text) or _ARXIV_INSIDE.search(text))


class Hints:
    """Collects the keys that similar IDs share."""

    def __init__(self) -> None:
        self.full: set[str] = set()
        self.short: set[str] = set()
        self.unhyphen = False

    def add(self, names: set[str], complete: bool) -> None:
        (self.full if complete else self.short).update(names)

    def whole(self, text: str, complete: bool) -> None:
        """``text`` can be an ID as it stands."""
        self.add({text}, complete)
        # Without a slash it is a file name, where any extension is possible.
        if "/" in text and _DOI_INSIDE.fullmatch(text):
            self.add(_stripped({text}, _VERSION, _DOCUMENT), complete)
            self.arxiv(text, complete)
        else:
            self.inside(text, complete)

    def inside(self, text: str, complete: bool) -> None:
        """``text`` can contain IDs."""
        others, end = "", 0
        for start in list(_DOI_START.finditer(text))[:8]:
            if start.start() < end:
                continue
            stages, stop = _stages(text, start.start(), self.unhyphen)
            tokens = [stage for stage in stages if _DOI_INSIDE.fullmatch(stage[0])]
            for doi, whole in tokens:
                full, short = _doi_names(doi)
                self.add(full, complete and whole)
                self.short |= short
            # A year in a DOI, as in 10.3389/fpsyg.2012.00123, is no arXiv number.
            if tokens and "arxiv" not in tokens[-1][0]:
                others += text[end : start.start()] + " "
                end = stop
        self.arxiv(others + text[end:], complete)

    def arxiv(self, text: str, complete: bool) -> None:
        if _DOI_INSIDE.fullmatch(text) and "arxiv" not in text:
            return
        joined, breaks = _joined(text, self.unhyphen)
        for spelling, where in ((text, []), (joined, breaks)):
            for found in islice(_ARXIV_INSIDE.finditer(spelling), 8):
                if sum(found.start() < place < found.end() for place in where) <= MAX_JOINS:
                    self.add({found[1] or found[2] + found[3]}, complete)

    def address(self, address: str, complete: bool) -> None:
        """A URL without its scheme.

        It is split before anything is decoded, so an encoded slash or question mark is no border.
        """
        parts = _ADDRESS.fullmatch(address)
        if not parts:
            self.add({address}, complete)
            return
        host, _, port = parts[1].rpartition("@")[2].partition(":")
        host = _unescape(host).removeprefix("www.")
        port = port.lstrip("0")
        site = host if port in ("", "80", "443") else f"{host}:{port}"
        steps = [_unescape(step) for step in parts[2].split("/")]
        kept: list[str] = []
        for step in steps[1:]:
            if step == "..":
                del kept[-1:]
            elif step != ".":
                kept.append(step)
        query, fragment = parts[3] or "", _unescape(parts[4] or "")
        values = [_unescape(value) for value in query.split("&")]
        page = f"{site}/{'/'.join(kept)}"
        # Without the ID in its query or fragment, the page is only a shortened form.
        self.add({f"{page}?{_unescape(query)}"}, complete and not _has_id(fragment))
        self.add({page}, complete and not any(map(_has_id, [*values, fragment])))
        for path in {"/".join(steps[1:]), "/".join(kept)}:
            if host in ("doi.org", "dx.doi.org"):
                self.whole(path, complete)
            else:
                self.inside(path, complete)
        for text in (*values, fragment):
            self.inside(text, complete)


def _hints(ident: str) -> tuple[frozenset[str], frozenset[str]]:
    """Complete and shortened keys that similar IDs share. They are never a proof."""
    text = " ".join(unicodedata.normalize("NFKC", ident).casefold().split())
    text = re.sub(r"^doi(?::\s*|\s+)", "", text)
    hints = Hints()
    # A hyphen at a line break can belong to the ID or not.
    _collect(hints, text)
    if re.search(r"[\u2010\u00ad-]\s", text):
        hints.unhyphen = True
        _collect(hints, text)
    full = _keys(hints.full)
    return full, _keys(hints.short) - full


def _collect(hints: Hints, text: str) -> None:
    # Also a URL inside another one, as in links to web archives.
    links = list(re.finditer(r"https?://", text))[:4]
    site = None if links else _SITE.match(text)
    if site and site[0] != text:
        broken = not _has_id(text) and _has_id(_GAP.sub("", text))
        if broken or "/" not in site[0]:
            site = None  # an ID with a line break, or an abbreviation such as "J.Cell"
    places = [(0, 0)] if site else [link.span() for link in links]
    others, end = "", 0
    for begin, start in places:
        stages, stop = _stages(text, start, hints.unhyphen)
        # Repair a link only if that completes an ID in it. Others can end a sentence.
        if len(stages) > 1 and not _has_id(_unescape(stages[-1][0])):
            stages, stop = [(stages[0][0], True)], start + len(stages[0][0])
        for address, complete in stages:
            hints.address(address, complete)
        others += text[end:begin] + " "
        end = max(end, stop)
    if places:
        # Without a scheme, a file name or an old arXiv ID looks like a host, so keep all of it.
        hints.inside(text if site else others + text[end:], True)
    if not links and (not site or site[0] != text):
        for spelling in {text, _unescape(text)}:
            hints.whole(spelling, True)


def _keys(names: set[str]) -> frozenset[str]:
    return frozenset(key for name in names if (key := _skeleton(name)))


def _ascii_lower(text: str) -> str:
    return re.sub("[A-Z]+", lambda m: m[0].lower(), text)


def _exact_key(text: str) -> tuple[str, str, str]:
    """Kind, value and arXiv version. Without a plain DOI or arXiv ID it is the text itself."""
    literal = ("text", text, "")
    name = _DOI_LABEL.sub("", text, count=1)
    space = ""
    if url := _KNOWN_URL.fullmatch(name):
        space, name = _HOSTS[_ascii_lower(url[1] or url[2])], url[3]
        if space == "arxiv":
            page, _, name = name.partition("/")
            if page not in ("abs", "pdf", "html"):
                return literal
            name = re.sub(r"(?i:\.pdf)$", "", name) if page == "pdf" else name
        if any(step in ("", ".", "..") for step in name.split("/")):
            return literal
    label = None
    if space != "arxiv":
        label = _ARXIV_DOI.match(name) or (None if space else _ARXIV_LABEL.match(name))
    number = _ARXIV_ID.fullmatch(name[label.end() :] if label else name)
    # A bare old-style number could be anything, and doi.org has only DOIs.
    if number and (label or space == "arxiv" or (number[1] and not space)):
        value = number[1] or _ascii_lower(number[2] + number[3])
        return "arxiv", value, _ascii_lower(number[4] or "")
    if space != "arxiv" and _DOI.fullmatch(name):
        return "doi", _ascii_lower(name), ""
    return literal


def identify(ident: str) -> Identity:
    kind, value, version = _exact_key(ident)
    return Identity((kind, value), version, *_hints(ident))


class Catalog:
    """All IDs that a citation can resolve to."""

    def __init__(self, sources: list[Obj], index: list[Identity] | None, complete: bool) -> None:
        self.names = {source["source_id"]: source["content_sha256"] for source in sources}
        self.works: dict[tuple[str, str], list[tuple[str, str]]] = {}
        self.index = {entry.exact for entry in index or ()}
        self.complete = index is not None and complete
        self.full: set[str] = set()
        self.short: set[str] = set()
        known = list(index or ())
        for source in sources:
            work = identify(source["canonical_locator"])
            self.works.setdefault(work.exact, []).append((source["content_sha256"], work.version))
            known += [work, identify(source["source_id"])]
        for entry in known:
            self.full |= entry.full
            self.short |= entry.short

    def resolve(
        self, ident: str
    ) -> tuple[Literal["found", "similar", "phantom", "unknown"], dict[str, bool]]:
        """Return the state and the matching sources, true if the version is the same too."""
        cited = identify(ident)
        hits = {
            digest: version == cited.version for digest, version in self.works.get(cited.exact, ())
        }
        if ident in self.names:
            hits[self.names[ident]] = True
        if hits or cited.exact in self.index:
            return "found", hits
        if cited.full & self.full or cited.full & self.short or cited.short & self.full:
            return "similar", {}
        return ("phantom" if self.complete else "unknown"), {}


# Quotes -------------------------------------------------------------------------------------


class WorkLimit(Exception):
    """The quotes need more searching than one run may do."""


@dataclass
class Work:
    left: int

    def take(self, amount: int) -> None:
        self.left -= amount
        if self.left < 0:
            raise WorkLimit


def _letters(text: str) -> str:
    """Letters, digits and combining marks, without case."""
    folded = unicodedata.normalize("NFKC", unicodedata.normalize("NFKC", text).casefold())
    drop = {
        ord(c): None
        for c in set(folded)
        if not c.isalnum() and not unicodedata.category(c).startswith("M")
    }
    return folded.translate(drop)


@lru_cache(maxsize=1)
def _prepare(text: str) -> tuple[str, str]:
    return _letters(text), _skeleton(text)


def _quote_parts(quote: str) -> list[str]:
    pieces = re.split(r"\[[^\]]*\]|[\u2026\u22ef]|\.(?:\s?\.){2,}", quote)
    return [piece for piece in pieces if _skeleton(piece)]


def _words(text: str) -> list[str]:
    """Split at spaces only, after joining words that a line end hyphenates."""
    return re.sub(r"\u00ad\s*|(?<=\S)[-\u2010\u2011]\s+", "", text).split()


def _is_word(text: str) -> bool:
    """Two letters in a row, as written, and no digit. Marks and joiners do not separate them."""
    plain = re.sub("[\u200c\u200d]", "", unicodedata.normalize("NFC", text))
    kinds = "".join(unicodedata.category(c)[0] for c in plain)
    return "LL" in kinds.replace("M", "") and "N" not in kinds


def _runs(part: str) -> set[str]:
    """Every stretch of the part that holds five words."""
    words = _words(part)
    real = [i for i, word in enumerate(words) if _is_word(word)]
    folded = [_skeleton(word) for word in words]
    return {
        "".join(folded[first : last + 1])
        for first, last in zip(real, real[RUN_WORDS - 1 :], strict=False)
    }


def quote_status(quote: str, text: str, work: Work | None = None) -> Quoted:
    work = work or Work(MAX_SEARCH)
    letters, skeleton = _prepare(text)
    position = 0
    for part in map(_letters, _quote_parts(quote)):
        work.take(len(letters))
        position = letters.find(part, position)
        if position < 0:
            break
        position += len(part)
    else:
        return "verbatim"
    runs: set[str] = set()
    for part in _quote_parts(quote):
        runs |= _runs(part)
    work.take(len(skeleton) * len(runs))
    return "absent" if runs and not any(run in skeleton for run in runs) else "inexact"


def _citations(
    found: Findings,
    rows: list[Obj],
    catalog: Catalog,
    quoted: dict[tuple[str, str], Quoted | None],
) -> None:
    def incomplete(code: str, detail: str) -> None:
        found.incomplete.append(_finding(code, target, detail))

    for number, row in enumerate(rows):
        target = f"citations[{number}]"
        state, hits = catalog.resolve(row["citation_id"])
        if state == "similar":
            incomplete("citation_unclear", "Only a similar ID is known. It may be the same work.")
            continue
        if state == "unknown":
            incomplete(
                "citation_unresolved",
                "Not in the corpus, and no complete pinned index can decide it.",
            )
            continue
        found.checked["citations"] += 1
        if state == "phantom":
            found.ungrounded += 1
            found.reject.append(
                _finding(
                    "phantom_citation",
                    target,
                    "Neither the corpus nor the pinned index has this ID or a similar one.",
                )
            )
            continue
        quote = row["quote"]
        if quote is None:
            continue
        keys = [(digest, quote) for digest in hits]
        states = {quoted[key] for key in keys if key in quoted}
        if "verbatim" in states:
            found.checked["quotes"] += 1
        elif None in states:
            incomplete("quote_work_limit", "The quotes of this corpus need too much searching.")
        elif not keys or not all(key in quoted for key in keys):
            incomplete("quote_unchecked", "The bundle has no matching plain text to check it.")
        elif "inexact" in states:
            found.checked["quotes"] += 1
            found.warn.append(
                _finding("quote_inexact", target, "The quote differs from the retrieved text.")
            )
        elif not any(hits.values()):
            incomplete("quote_other_version", "Not in the text, which is another arXiv version.")
        else:
            found.checked["quotes"] += 1
            found.ungrounded += 1
            found.reject.append(
                _finding(
                    "quote_not_found",
                    target,
                    "No run of five words of the quote is in the retrieved text.",
                )
            )


def _check_quotes(
    extractions: dict[str, Obj], catalog: Catalog, load: Callable[[str], str | None]
) -> dict[tuple[str, str], Quoted | None]:
    """Check all quotes of the corpus, one text at a time. None means beyond the work limit."""
    wanted: dict[str, set[str]] = {}
    for extraction in extractions.values():
        for row in extraction["citations"] or ():
            if row["quote"] is not None:
                for digest in catalog.resolve(row["citation_id"])[1]:
                    wanted.setdefault(digest, set()).add(row["quote"])
    work = Work(MAX_SEARCH)
    quoted: dict[tuple[str, str], Quoted | None] = {}
    for digest in sorted(wanted):
        text = load(digest)
        if text is None:
            continue
        for quote in sorted(wanted[digest]):
            try:
                quoted[digest, quote] = quote_status(quote, text, work)
            except WorkLimit:
                quoted[digest, quote] = None
    _prepare.cache_clear()
    return quoted


# Bundle -------------------------------------------------------------------------------------


@contextmanager
def _directory(path: Path) -> Generator[int]:
    _require(".." not in path.parts)
    fd = os.open(path.anchor or ".", _DIR)
    try:
        for part in path.parts[bool(path.anchor) :]:
            child = os.open(part, _DIR, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _read(folder: int, name: str) -> bytes:
    fd = os.open(name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=folder)
    try:
        info = os.fstat(fd)
        _require(stat.S_ISREG(info.st_mode) and info.st_size <= MAX_BYTES, "unreadable_file")
        with os.fdopen(fd, "rb", closefd=False) as handle:
            raw = handle.read(MAX_BYTES + 1)
        _require(len(raw) == info.st_size, "unreadable_file")
        return raw
    finally:
        os.close(fd)


def _object(value: object) -> Obj:
    if not isinstance(value, dict):
        _refuse("wrong_type")
    return cast(Obj, value)


def _quote(value: object) -> str:
    text = _text(value)
    _require(_quote_parts(text))
    return text


def _citation_id(value: object) -> str:
    text = _text(value)
    _require(_skeleton(text))
    return text


def _citation(value: object) -> Obj:
    row = _fields(value, "citation_id quote")
    _get(row, "citation_id", _citation_id)
    _get(row, "quote", _maybe(_quote))
    return row


def _null(value: object) -> None:
    _require(value is None)


def _extraction(raw: bytes, source: Obj) -> Obj:
    e = _fields(
        _decode(raw),
        "schema source_id content_sha256 text_format claim_type replication_status citations statistics rigor",
    )
    _get(e, "schema", _one_of(EXTRACTION_SCHEMA))
    _get(e, "source_id", _one_of(source["source_id"]))
    _get(e, "content_sha256", _one_of(source["content_sha256"]))
    _get(e, "text_format", _one_of("plain", "other"))
    _get(e, "replication_status", _one_of(*_REPLICATION))
    if _get(e, "claim_type", _one_of("computational", "other")) == "other":
        _get(e, "rigor", _null)
    citations = _get(e, "citations", _maybe(_each(_citation))) or []
    _require(sum(row["quote"] is not None for row in citations) <= MAX_QUOTES)
    _get(e, "statistics", _maybe(_each(_object)))
    return e


def _grade(
    e: Obj, catalog: Catalog, quoted: dict[tuple[str, str], Quoted | None]
) -> tuple[Findings, bool]:
    found = Findings()
    ablation = False

    def missing(name: str) -> None:
        found.incomplete.append(
            _finding(f"{name}_not_extracted", name, "This section was not extracted.")
        )

    if e["statistics"] is None:
        missing("statistics")
    else:
        admitted = _admit(e["statistics"])
        for number, row in enumerate(e["statistics"]):
            target = f"statistics[{number}]"
            try:
                _statistic(found, row, target, admitted)
            except Malformed as error:
                error.where = f".{target}{error.where}"
                raise
    if e["claim_type"] == "computational":
        if e["rigor"] is None:
            missing("rigor")
        else:
            ablation = _get(e, "rigor", lambda value: _rigor(found, value))
    if e["citations"] is None:
        missing("citations")
    else:
        _citations(found, e["citations"], catalog, quoted)
    if e["replication_status"] in ("unverified", "failed_replication"):
        found.warn.append(
            _finding(
                "failed_replication"
                if e["replication_status"] == "failed_replication"
                else "not_replicated",
                "replication_status",
                "The extraction does not report a successful replication.",
            )
        )
    return found, ablation


def _bibliography(path: Path | None, pin: str | None) -> tuple[list[Identity] | None, Obj]:
    """Load the index. A file that does not match the pin is not used."""
    _require((path is None) == (pin is None))
    if path is None or pin is None:
        return None, dict(status="not_supplied", sha256=None)
    _require(path.name and re.fullmatch("[0-9a-f]{64}", pin))
    with _directory(path.parent) as folder:
        raw = _read(folder, path.name)
    if hashlib.sha256(raw).hexdigest() != pin:
        return None, dict(status="digest_mismatch", sha256=pin)
    doc = _fields(_decode(raw), "schema coverage entries")
    _get(doc, "schema", _one_of(BIBLIOGRAPHY_SCHEMA))
    coverage = _get(doc, "coverage", _one_of("complete", "partial"))
    entries = _get(doc, "entries", _each(_text, MAX_BYTES))
    return [identify(entry) for entry in entries], dict(status=coverage, sha256=pin)


def _invalid(error: Malformed) -> Obj:
    place = error.where.removeprefix(".") or "extraction"
    return _finding(f"extraction_{error.code}", place, INVALID[error.code])


def grade_corpus(
    bundle: Path, bibliography: Path | None = None, bibliography_sha256: str | None = None
) -> tuple[Obj, list[Obj]]:
    """Return the report and the SRPS audit records of all graded sources."""
    index, index_info = _bibliography(bibliography, bibliography_sha256)
    with _directory(bundle) as root:
        raw = _read(root, "corpus_manifest.json")
        sources = _manifest(raw)
        catalog = Catalog(sources, index, index_info["status"] == "complete")
        extractions: dict[str, Obj] = {}
        digests: dict[str, str] = {}
        failures: dict[str, Obj] = {}
        unexpected = 0
        for source in sources:
            failures[source["content_sha256"]] = _finding(
                "extraction_missing", "extraction", "There is no extraction."
            )
        try:
            folder = os.open("extractions", _DIR, dir_fd=root)
        except FileNotFoundError:
            pass
        else:
            try:
                expected = {f"{digest}.json" for digest in failures}
                with os.scandir(folder) as entries:
                    unexpected = sum(entry.name not in expected for entry in entries)
                for source in sources:
                    digest = source["content_sha256"]
                    try:
                        content = _read(folder, f"{digest}.json")
                        digests[digest] = hashlib.sha256(content).hexdigest()
                        extractions[digest] = _extraction(content, source)
                    except FileNotFoundError:
                        continue
                    except Malformed as error:
                        failures[digest] = _invalid(error)
                    except OSError:
                        failures[digest] = _invalid(Malformed("unreadable_file"))
            finally:
                os.close(folder)

        def load(digest: str) -> str | None:
            """The plain text of a source, if the bundle has it with the right digest."""
            if digest not in extractions or extractions[digest]["text_format"] != "plain":
                return None
            try:
                texts = os.open("texts", _DIR, dir_fd=root)
                try:
                    content = _read(texts, f"{digest}.txt")
                finally:
                    os.close(texts)
                return content.decode() if hashlib.sha256(content).hexdigest() == digest else None
            except (ValueError, OSError):
                return None

        quoted = _check_quotes(extractions, catalog, load)
        rows: list[Obj] = []
        audit: list[Obj] = []
        for number, source in enumerate(sources):
            digest = source["content_sha256"]
            found, ablation = Findings(), False
            failure: Obj | None = failures[digest]
            if digest in extractions:
                try:
                    found, ablation = _grade(extractions[digest], catalog, quoted)
                    failure = None
                except Malformed as error:
                    failure = _invalid(error)
            if failure:
                found.incomplete.append(failure)
            grade = found.grade
            verdict = SLOP_VERDICT[grade] if grade else None
            rows.append(
                dict(
                    manifest_index=number,
                    content_sha256=digest,
                    extraction_sha256=digests.get(digest),
                    grade=grade,
                    slop_verdict=verdict,
                    reject=found.reject,
                    incomplete=found.incomplete,
                    warn=found.warn,
                    checked=found.checked,
                )
            )
            if grade:
                audit.append(
                    dict(
                        source_id=source["source_id"],
                        phantom_citations_found=found.ungrounded,
                        stat_inconsistency_flags=[
                            f"{code}:{count}" for code, count in sorted(found.flags.items())
                        ],
                        ablation_present=ablation,
                        replication_status=extractions[digest]["replication_status"],
                        slop_verdict=verdict,
                    )
                )

    totals = {name: sum(row["grade"] == name for row in rows) for name in SLOP_VERDICT}
    totals["INCOMPLETE"] = sum(row["grade"] is None for row in rows)
    problems = [
        name
        for name, hit in (
            ("bibliography_digest_mismatch", index_info["status"] == "digest_mismatch"),
            ("unexpected_extraction_files", unexpected),
        )
        if hit
    ]
    if totals["GRADE_C_SLOP"]:
        verdict = "REJECTED_SOURCES"
    elif problems or any(row["incomplete"] for row in rows):
        verdict = "INCOMPLETE"
    else:
        verdict = "NO_REJECTIONS"
    report: Obj = dict(
        schema=REPORT_SCHEMA,
        verdict=verdict,
        corpus_manifest_sha256=hashlib.sha256(raw).hexdigest(),
        bibliography=index_info,
        corpus_problems=problems,
        unexpected_extraction_files=unexpected,
        totals=totals,
        sources=rows,
        notes=list(NOTES),
    )
    return report, audit


# Output -------------------------------------------------------------------------------------


def _markdown(report: Obj) -> str:
    totals = report["totals"]
    lines = [
        "# Anti-slop grades",
        "",
        f"**{report['verdict']}**",
        "",
        "This grades extractions, not the sources themselves. See the limits below.",
        "",
        f"- Sources: {len(report['sources'])}",
        *(f"- {name}: {count}" for name, count in totals.items()),
        f"- Corpus manifest SHA-256: `{report['corpus_manifest_sha256']}`",
        f"- Bibliography index: {report['bibliography']['status']}",
        *(f"- Corpus problem: {name}" for name in report["corpus_problems"]),
        "",
        "Sources are listed by their position in the manifest, starting at 0.",
    ]
    for row in report["sources"]:
        done = row["checked"]
        lines += [
            "",
            f"## Source {row['manifest_index']}: {row['grade'] or 'INCOMPLETE'}",
            "",
            f"Content SHA-256 `{row['content_sha256']}`.",
            f"Decided: {done['citations']} citations, {done['quotes']} quotes, {done['statistics']} figures. Figures outside the checks: {done['not_applicable']}, not testable: {done['not_testable']}, not simulated: {done['not_simulated']}.",
            "",
        ]
        for level in ("reject", "incomplete", "warn"):
            lines += [f"- {level}: {f['code']} at {f['target']}. {f['detail']}" for f in row[level]]
        if not (row["reject"] or row["incomplete"] or row["warn"]):
            lines.append("- No findings.")
    lines += ["", "## Limits", "", *(f"- {note}" for note in report["notes"]), ""]
    return "\n".join(lines)


def render(report: Obj, audit: list[Obj]) -> dict[str, bytes]:
    """Serialise all files. Refuse a credential, and an audit that SRPS would refuse."""
    markdown = _markdown(report)
    texts = {
        "anti_slop_audit.json": json.dumps(audit, indent=2, sort_keys=True, allow_nan=False) + "\n",
        "grades.json": json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        "GRADES.md": markdown,
    }
    if len(texts["anti_slop_audit.json"].encode()) > LIMIT:
        raise SizeError("anti_slop_audit.json exceeds the SRPS limit")
    _require(detect_in_object(audit) is None and detect_in_object(report) is None)
    _require(all(detect_credential(text) is None for text in texts.values()))
    return {name: text.encode() for name, text in texts.items()}


def _refuse_existing(folder: int, name: str) -> None:
    try:
        os.stat(name, dir_fd=folder, follow_symlinks=False)
    except FileNotFoundError:
        return
    raise FileExistsError("existing output")


def run(
    bundle: Path,
    output: Path,
    bibliography: Path | None = None,
    bibliography_sha256: str | None = None,
) -> str:
    """Grade and publish a new directory (Linux). A failure can leave a private staging directory."""
    _require(output.name)
    with _directory(output.parent) as parent:
        _refuse_existing(parent, output.name)
        report, audit = grade_corpus(bundle, bibliography, bibliography_sha256)
        files = render(report, audit)
        stage = ".antislop-" + secrets.token_hex(16)
        os.mkdir(stage, 0o700, dir_fd=parent)
        folder = os.open(stage, _DIR, dir_fd=parent)
        try:
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
            for name, data in files.items():
                with os.fdopen(os.open(name, flags, 0o644, dir_fd=folder), "wb") as handle:
                    handle.write(data)
                    handle.flush()
                    os.fsync(handle.fileno())
            os.fsync(folder)
            base = Path(f"/proc/self/fd/{parent}")
            atomic_place_new(base / stage, base / output.name)
            os.fsync(parent)
        finally:
            os.close(folder)
    return report["verdict"]
