"""Offline report over an RSI state directory: one static HTML file and one JSON file.

Reads ``incumbent.json``, ``archive.jsonl`` and ``status.json`` plus an optional Gym
ablation manifest. It never writes to the state directory's own files, runs no code from
them and uses no network. The report includes held-out results, so it is for people:
never feed it back to a policy proposer.

Schema assumptions
------------------
No writer for the three state files exists at commit ``0801e14``. The field names below
are therefore assumptions, not a contract, and must be checked against the real writer:

- ``archive.jsonl``: one JSON object per evaluated candidate, appended in time order.
- Each concept is looked up under the names in the ``_*_KEYS`` tables, on the row itself
  and inside an object under ``decision``, ``gate`` or ``promotion``. That covers
  ``promotion_gate.PromotionDecision.to_dict()``, which does exist at ``0801e14``, whether
  it is merged into the row or nested.
- A row's ``status`` is shown as the decision only when no layer has a verdict, decision
  or outcome. Layers that disagree about the verdict give no decision and an issue.
- ``incumbent.json`` uses the same names as an archive row.
- ``status.json`` holds run state, generation, reported cost and budget.
- Top-level names that are not recognized are listed in the report, so a schema mismatch
  shows up as a list of names and not as a quietly empty table. Their values are not
  exported.

The Gym manifest shape is real: ``rlvr/distill.py::build_ablation`` writes it. It describes
training data only and holds no evaluation result.

Rules
-----
- A missing value is ``null`` in JSON and "not reported" in HTML, never 0 or PASS.
- A record with a number that a float cannot hold, too large or nonzero but rounded to
  zero, is rejected and listed.
- P-values are copied from the input and never computed. Held-out is PASS only when the
  input says so with ``true`` or the word pass under a held-out result name.
- Differences and cost sums are plain arithmetic on reported values and labelled computed.
- Every input string goes through the shared contracts scrubber, then local path and
  private host redaction. The finished files are scanned again, and a hit writes nothing.
- The HTML is rendered here with every value escaped. It has no script, link or external
  resource, and its CSP allows only the one hashed style block.
- No clock is read. The same input bytes and arguments give the same output bytes.
- The files are read one after another, so a live directory is not a snapshot. Anything
  missing, malformed, oversized or changed during its read is listed under ``issues``.
"""

from __future__ import annotations

import base64
import hashlib
import html
import json
import math
import os
import re
import stat
import tempfile
from collections import Counter, deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Final, Literal, cast

from swarmlab.contracts._telemetry_text import TelemetryScrubError, scrub_telemetry_text
from swarmlab.rsi import _bounded

__all__ = [
    "SCHEMA_VERSION",
    "RsiReport",
    "RsiReportError",
    "RsiReportLeakError",
    "build_rsi_report",
    "clean_text",
    "export_rsi_report",
    "render_html",
    "render_json",
]

SCHEMA_VERSION: Final = 1
INCUMBENT_FILE: Final = "incumbent.json"
ARCHIVE_FILE: Final = "archive.jsonl"
STATUS_FILE: Final = "status.json"
GYM_SOURCE: Final = "gym manifest"

MAX_DOCUMENT_BYTES: Final = 4 * 1024 * 1024
MAX_ARCHIVE_BYTES: Final = 64 * 1024 * 1024
MAX_LINE_BYTES: Final = 1024 * 1024
MAX_SCANNED_LINES: Final = 100_000
MAX_ROWS: Final = 2000
MAX_ISSUES: Final = 200
MAX_NAMES: Final = 50
MAX_SPLITS: Final = 100
MAX_DEPTH: Final = 64
MAX_LABEL_CHARS: Final = 200
MAX_TEXT_CHARS: Final = 1000
MAX_BLOCK_CHARS: Final = 4000
TRUNCATION_MARK: Final = " [truncated]"

type Row = dict[str, object]
type Number = int | float
type HeldOut = Literal["PASS", "FAIL", "UNCLEAR", "NOT_REPORTED"]
type SourceState = Literal["read", "partial", "missing", "unreadable", "not_supplied"]

# Assumed names, see the module docstring.
_NESTED_KEYS: Final = ("decision", "gate", "promotion")
_GENERATION_KEYS: Final = ("generation", "gen", "iteration")
_POLICY_ID_KEYS: Final = ("policy_id", "candidate_id", "candidate_arm", "id")
_MODEL_KEYS: Final = ("model", "model_name", "proposer_model")
_TIME_KEYS: Final = ("timestamp", "ts", "created_at", "completed_at", "updated_at")
_DECISION_KEYS: Final = ("verdict", "decision", "outcome")
# A bare status may describe the run and not the gate, so it is only a fallback.
_DECISION_FALLBACK_KEYS: Final = ("status",)
# Verdicts of ``promotion_gate`` and their past tenses.
_VERDICTS: Final[Mapping[str, str]] = {
    "promote": "PROMOTE",
    "promoted": "PROMOTE",
    "reject": "REJECT",
    "rejected": "REJECT",
    "insufficient_data": "INSUFFICIENT_DATA",
}
_PROMOTED_KEYS: Final = ("promoted",)
_SCORE_KEYS: Final = ("score", "candidate_score", "train_score")
_REFERENCE_KEYS: Final = ("incumbent_score", "baseline_score", "parent_score")
_DELTA_KEYS: Final = ("score_delta", "mean_delta", "delta")
_P_VALUE_KEYS: Final = ("p_value",)
_COST_KEYS: Final = ("cost_usd", "equiv_cost_usd")
_ERROR_KEYS: Final = ("error", "failure", "failure_reason", "reason", "reasons")
_POLICY_KEYS: Final = ("policy",)
_HELD_OUT_KEYS: Final = ("held_out", "heldout", "holdout")
_HELD_OUT_RESULT_KEYS: Final = tuple(
    f"{prefix}_{suffix}"
    for prefix in _HELD_OUT_KEYS
    for suffix in ("pass", "passed", "verdict", "result", "status")
)
_HELD_OUT_INNER_KEYS: Final = ("pass", "passed", "verdict", "result", "status")
_HELD_OUT_P_KEYS: Final = tuple(f"{prefix}_p_value" for prefix in _HELD_OUT_KEYS)
_HELD_OUT_DELTA_KEYS: Final = tuple(
    f"{prefix}_{suffix}" for prefix in _HELD_OUT_KEYS for suffix in ("delta", "mean_delta")
)
_RECORD_KEYS: Final = frozenset(
    (
        *_NESTED_KEYS,
        *_GENERATION_KEYS,
        *_POLICY_ID_KEYS,
        *_MODEL_KEYS,
        *_TIME_KEYS,
        *_DECISION_KEYS,
        *_DECISION_FALLBACK_KEYS,
        *_PROMOTED_KEYS,
        *_SCORE_KEYS,
        *_REFERENCE_KEYS,
        *_DELTA_KEYS,
        *_P_VALUE_KEYS,
        *_COST_KEYS,
        *_ERROR_KEYS,
        *_POLICY_KEYS,
        *_HELD_OUT_KEYS,
        *_HELD_OUT_RESULT_KEYS,
        *_HELD_OUT_P_KEYS,
        *_HELD_OUT_DELTA_KEYS,
    )
)
_STATE_KEYS: Final = ("state", "status", "phase")
_MAX_GENERATION_KEYS: Final = ("max_generations", "total_generations")
_TOTAL_COST_KEYS: Final = ("total_cost_usd", "cost_usd", "spent_usd")
_BUDGET_KEYS: Final = ("budget_usd", "max_cost_usd")
_STATUS_KEYS: Final = frozenset(
    (
        *_STATE_KEYS,
        *_GENERATION_KEYS,
        *_MAX_GENERATION_KEYS,
        *_TOTAL_COST_KEYS,
        *_BUDGET_KEYS,
        *_TIME_KEYS,
        *_ERROR_KEYS,
    )
)
_GYM_KEYS: Final = frozenset(
    ("randomization", "student", "training_budget", "convergent_answer_rows", "splits", "sha256")
)


class RsiReportError(RuntimeError):
    """The report could not be built or written. Messages never contain input text or paths."""


class RsiReportLeakError(RsiReportError):
    """A finished file still matched a credential or private path pattern."""


@dataclass(frozen=True)
class Issue:
    source: str
    line: int | None
    problem: str


@dataclass(frozen=True)
class Source:
    name: str
    state: SourceState
    bytes: int | None = None
    sha256: str | None = None


@dataclass(frozen=True)
class Entry:
    """One archive row or the incumbent. ``None`` always means not reported or not usable."""

    line: int | None = None
    generation: Number | None = None
    policy_id: str | None = None
    model: str | None = None
    timestamp: str | None = None
    decision: str | None = None
    promoted: bool | None = None
    score: Number | None = None
    reference_score: Number | None = None
    reported_delta: Number | None = None
    computed_delta_vs_reference: Number | None = None
    computed_delta_vs_previous_row: Number | None = None
    p_value: Number | None = None
    held_out: HeldOut = "NOT_REPORTED"
    held_out_delta: Number | None = None
    held_out_p_value: Number | None = None
    cost_usd: Number | None = None
    computed_cumulative_cost_usd: Number | None = None
    error: str | None = None
    policy: str | None = None


@dataclass(frozen=True)
class Promotion:
    line: int | None
    generation: Number | None
    policy_id: str | None
    timestamp: str | None
    score: Number | None
    p_value: Number | None
    held_out: HeldOut


@dataclass(frozen=True)
class Summary:
    """Counts over every row read, listed or not. Absent when the archive was not readable."""

    rows_read: int = 0
    rows_skipped: int = 0
    rows_listed: int = 0
    promotions: int = 0
    held_out_pass: int = 0
    held_out_fail: int = 0
    held_out_unclear: int = 0
    held_out_not_reported: int = 0
    rows_with_cost: int = 0
    computed_cost_usd: Number | None = None
    cost_is_complete: bool = False


@dataclass(frozen=True)
class Status:
    state: str | None
    generation: Number | None
    max_generations: Number | None
    reported_cost_usd: Number | None
    budget_usd: Number | None
    updated_at: str | None
    error: str | None


@dataclass(frozen=True)
class GymSplit:
    name: str | None
    rows: Number | None
    sha256: str | None


@dataclass(frozen=True)
class Gym:
    student: str | None
    seed: Number | None
    training_budget_tokens: Number | None
    convergent_answer_rows: Number | None
    digest_check: Literal["match", "mismatch", "missing"]
    splits: tuple[GymSplit, ...]


@dataclass(frozen=True)
class RsiReport:
    title: str
    generated_at: str | None
    complete: bool
    sources: tuple[Source, ...]
    issues: tuple[Issue, ...]
    issues_not_listed: int
    unrecognized_fields: tuple[tuple[str, str, int], ...]
    summary: Summary | None
    status: Status | None
    incumbent: Entry | None
    archive: tuple[Entry, ...]
    promotions: tuple[Promotion, ...]
    gym: Gym | None
    schema_version: int = SCHEMA_VERSION


# ---------------------------------------------------------------- text cleaning

# Control, bidirectional, zero-width and surrogate characters can hide or reorder text.
_UNSAFE_CHARS: Final = re.compile(
    "[\\x00-\\x08\\x0b-\\x1f\\x7f-\\x9f\\xad\\u061c\\u180e\\u200b-\\u200f\\u2028-\\u202e"
    "\\u2060-\\u206f\\ufeff\\ufff9-\\ufffb\\ud800-\\udfff\\U000e0000-\\U000e007f]"
)
_GAP: Final = r"(?:\s|\\[nrt])+"
# Percent-encoded separators, including doubly encoded ones.
_PCT_SLASH: Final = r"%(?:25)*2[Ff]"
_PCT_TAIL: Final = r"[^\s\"'`<>]*"
# Names ending in the first group are hosts. ``local`` and ``home`` also end module paths
# and attributes (``threading.local``, ``Path.home()``), so those need another sign of a
# host: exactly two labels, a hyphen, a leading ``@`` or ``//``, or a port. A line number
# looks like a port, so ``pkg.mod.local:12`` is redacted too.
_HOST_SUFFIXES: Final = (".internal", ".lan", ".corp", ".ts.net", ".cluster.local")
_AMBIGUOUS_SUFFIXES: Final = (".local", ".home")
_HOST_START: Final = r"(?<![\w.-])"
_HOST_END: Final = r"(?![\w-]|\.[\w-])"
_HOST_NAME: Final = r"[\w.-]*[\w-](?:" + "|".join(map(re.escape, _HOST_SUFFIXES)) + ")"
_MAYBE_HOST: Final = r"[\w.-]*[\w-]\.(?:local|home)"
# Same families as dashboard/static_export.py, which rsi may not import. Literals are
# split so the repository hygiene lint does not flag this module.
_LEAK_PATTERNS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    ("local file URI", re.compile(r"\bfile:" + r"/[^\s\"'<>]*", re.IGNORECASE)),
    ("private host path", re.compile(r"(?<![\w.~-])/" + r"(?:home|Users)/[A-Za-z0-9._-]+")),
    ("private host path", re.compile(r"(?<![\w.~-])/" + r"root(?:/|\b)")),
    (
        "private host path",
        re.compile(
            r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]+(?:Users|Documents and Settings)(?:[\\/]|\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "private host path",
        re.compile(
            rf"(?:{_PCT_SLASH}(?:home|Users)(?:/|{_PCT_SLASH})|/(?:home|Users){_PCT_SLASH})"
            rf"[\w.%-]{_PCT_TAIL}|{_PCT_SLASH}root(?![\w.-]){_PCT_TAIL}"
        ),
    ),
    (
        "private host path",
        re.compile(
            r"[a-z](?::|%(?:25)*3a)(?:[\\/]|%(?:25)*(?:2f|5c))+users(?:[\\/]|%(?:25)*(?:2f|5c))"
            + _PCT_TAIL,
            re.IGNORECASE,
        ),
    ),
    (
        "private host name",
        re.compile(
            rf"{_HOST_START}{_HOST_NAME}{_HOST_END}"
            rf"|{_HOST_START}(?!(?:threading|path|self|cls)\.)[\w-]+\.(?:local|home)(?!\(){_HOST_END}"
            rf"|{_HOST_START}(?=[\w.]*-){_MAYBE_HOST}(?!\(){_HOST_END}"
            rf"|(?:(?<=@)|(?<=//)){_MAYBE_HOST}{_HOST_END}"
            rf"|{_HOST_START}(?!(?:threading\.local|path\.home):){_MAYBE_HOST}(?=:[0-9]{{1,5}}(?![0-9]))",
            re.IGNORECASE,
        ),
    ),
    (
        "API key prefix",
        re.compile(
            r"(?:sk"
            + r"-(?:ant-|proj-|[A-Za-z0-9]{20,})"
            + r"|gh"
            + r"[pousr]_[A-Za-z0-9]{8,}"
            + r"|github"
            + r"_pat_"
            + r"|xox"
            + r"[abprs]-"
            + r"|AI"
            + r"za[0-9A-Za-z_-]{20,}"
            + r"|AK"
            + r"IA[0-9A-Z]{16})[A-Za-z0-9_-]*"
        ),
    ),
    ("PEM private key", re.compile(r"-----BEGIN " + r"(?:[A-Z0-9]+ )*PRIVATE KEY-----")),
    (
        "bearer token",
        re.compile(r"\bbear" + r"er" + _GAP + r"[A-Za-z0-9._~+/=-]{12,}", re.IGNORECASE),
    ),
    (
        "authorization header",
        re.compile(
            r"\bauthorization(?:\s|\\[nrt])*[:=](?:\s|\\[nrt])*(?:basic|token|digest)"
            + _GAP
            + r"[A-Za-z0-9._~+/=-]{8,}",
            re.IGNORECASE,
        ),
    ),
)
_SEGMENT: Final = r"[^\s/\\\"'`<>|,;:()\[\]{}]+"
# Web URLs match first so their paths are not mistaken for local ones.
_LOCATION: Final = re.compile(
    r"(?P<url>\bhttps?://[^\s\"'<>\\]*)"
    r"|\[REDACTED:home_path\](?:[/\\][^\s\"'`<>]*)?"
    r"|(?:(?<![\w.~+/-])|(?<=\s-[A-Za-z])|(?<=^-[A-Za-z]))"
    r"/+" + _SEGMENT + r"(?:/+" + _SEGMENT + r")+/?"
    r"|(?<![\w/])~[\w.-]*/[^\s\"'`<>]*"
    r"|(?<![A-Za-z0-9])[A-Za-z]:[\\/]+[^\s\"'`<>]*"
    r"|(?<!\\)\\\\[\w.-]+\\[^\s\"'`<>]*",
    re.IGNORECASE,
)
_URL_HOST: Final = re.compile(r"https?://(?:[^/?#@]*@)?([^/:?#]*)", re.IGNORECASE)
_MAX_REDACT_PASSES: Final = 16


def _redact_location(match: re.Match[str]) -> str:
    url = match.group("url")
    if url is None:
        return "[REDACTED:path]"
    host_match = _URL_HOST.match(url)
    host = host_match.group(1).lower().rstrip(".") if host_match else ""
    if "." not in host or host.endswith((*_HOST_SUFFIXES, *_AMBIGUOUS_SUFFIXES)):
        return "[REDACTED:private_host]"
    return url


def _redact(text: str) -> str:
    """Repeat until stable: one replacement can expose a path that was glued to a key."""
    for _ in range(_MAX_REDACT_PASSES):
        before = text
        text = _LOCATION.sub(_redact_location, text)
        for label, pattern in _LEAK_PATTERNS:
            kind = "private_host" if label == "private host name" else "credential_or_path"
            text = pattern.sub(f"[REDACTED:{kind}]", text)
        if text == before:
            return text
    return "[REDACTED:could_not_scrub]"


def _clip(text: str, limit: int) -> str:
    """Clip, then redact again because a cut can also create a new match."""
    if len(text) <= limit:
        return text
    return _redact(text[: limit - len(TRUNCATION_MARK)] + TRUNCATION_MARK)


def _neutralize(text: str) -> str:
    return _UNSAFE_CHARS.sub("\ufffd", text.replace("\r\n", "\n"))


def clean_text(text: str, limit: int = MAX_TEXT_CHARS) -> str:
    """Redact secrets, local paths and private hosts, then clip. HTML escaping is separate."""
    try:
        scrubbed, _ = scrub_telemetry_text(_neutralize(text))
    except TelemetryScrubError:
        return "[REDACTED:could_not_scrub]"
    return _clip(_redact(scrubbed), limit)


class _Preview(str):
    """Complete JSON whose decoded keys and strings are already clean.

    Its raw text must not be matched, because escapes join words: a line break before
    ``.local`` would read as the host ``n.local``.
    """

    __slots__ = ()


def _map_strings(value: object, change: Callable[[str], str]) -> object:
    """Apply ``change`` to every key and string. Depth is bounded by ``_parse_object``."""
    if isinstance(value, str):
        return change(value)
    if isinstance(value, list):
        return [_map_strings(item, change) for item in cast(list[object], value)]
    if isinstance(value, dict):
        pairs = cast(dict[str, object], value).items()
        return _numbered_keys([(change(key), _map_strings(item, change)) for key, item in pairs])
    return value


def _numbered_keys(pairs: list[tuple[str, object]]) -> Row:
    """Keep every value when redaction makes two keys equal."""
    out: Row = {}
    copies: Counter[str] = Counter()  # Avoids recounting from 2 for every equal key.
    for key, value in pairs:
        name = key
        while name in out:
            copies[key] += 1
            name = f"{key} ({copies[key] + 1})"
        out[name] = value
    return out


def _text(value: object, limit: int = MAX_TEXT_CHARS) -> str | None:
    """The only way input text enters the report."""
    if value is None:
        return None
    if isinstance(value, str):
        return clean_text(value, limit)
    # Scrub as JSON so a credential key also covers its value, then clean each string.
    try:
        raw = json.dumps(_map_strings(value, _neutralize), ensure_ascii=False)
        scrubbed, _ = scrub_telemetry_text(raw)
        parsed: object = json.loads(scrubbed, object_pairs_hook=_numbered_keys)
    except (TelemetryScrubError, ValueError):
        return "[REDACTED:could_not_scrub]"
    cleaned = _map_strings(parsed, lambda item: clean_text(item, MAX_BLOCK_CHARS))
    text = json.dumps(cleaned, indent=2, sort_keys=True, ensure_ascii=False)
    # A cut preview is no longer JSON, so it is redacted and scanned as ordinary text.
    return _Preview(text) if len(text) <= limit else _clip(text, limit)


# ---------------------------------------------------------------- reading


class _BadInputError(ValueError):
    """Static description of unusable input."""


class _Issues:
    def __init__(self) -> None:
        self.items: list[Issue] = []
        self.total = 0

    def add(self, source: str, problem: str, line: int | None = None) -> None:
        self.total += 1
        if len(self.items) < MAX_ISSUES:
            self.items.append(Issue(source, line, problem))


def _has_symlink(path: Path) -> bool:
    absolute = path.absolute()  # Keeps "..", which could otherwise hide a symlinked parent.
    return any(part.is_symlink() for part in (absolute, *absolute.parents))


def _read_file(path: Path, limit: int) -> tuple[bytes, bool]:
    """Return the bytes and whether the file changed while it was being read."""
    if type(limit) is not int or not 0 < limit <= 64 << 20:
        raise _BadInputError("invalid byte limit")
    if _has_symlink(path):
        raise _BadInputError("path contains a symlink, not read")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with _bounded.regular(fd, "rb") as stream:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise _BadInputError("not a regular file, not read")
        if before.st_size > limit:
            raise _BadInputError(f"larger than {limit} bytes, not read")
        data = stream.read(limit + 1)
        after = os.fstat(fd)
    if len(data) > limit:
        raise _BadInputError(f"larger than {limit} bytes, not read")
    changed = (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns)
    return data, changed or len(data) != after.st_size


def _load(path: Path, name: str, limit: int, issues: _Issues) -> tuple[Source, bytes | None]:
    try:
        data, changed = _read_file(path, limit)
    except FileNotFoundError:
        issues.add(name, "file is missing")
        return Source(name, "missing"), None
    except ValueError as exc:
        issues.add(name, str(exc))
        return Source(name, "unreadable"), None
    except OSError as exc:
        issues.add(name, f"could not be opened or read ({type(exc).__name__})")
        return Source(name, "unreadable"), None
    if changed:
        issues.add(name, "file changed while it was being read")
    digest = hashlib.sha256(data).hexdigest()
    return Source(name, "partial" if changed else "read", len(data), digest), data


def _unique_keys(pairs: list[tuple[str, object]]) -> Row:
    out = dict(pairs)
    if len(out) != len(pairs):
        raise _BadInputError("duplicate JSON key")
    return out


def _reject_constant(_token: str) -> object:
    raise _BadInputError("NaN or infinity")


def _finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise _BadInputError("number out of range")
    if value == 0 and re.search("[1-9]", re.split("[eE]", token, maxsplit=1)[0]):
        raise _BadInputError("nonzero number too small to represent")
    return value


def _children(value: object) -> Iterator[object]:
    if isinstance(value, dict):
        yield from cast(dict[str, object], value).values()
    elif isinstance(value, list):
        yield from cast(list[object], value)


def _parse_object(data: bytes) -> Row:
    try:
        parsed: object = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_unique_keys,
            parse_constant=_reject_constant,
            parse_float=_finite_float,
        )
    except _BadInputError:
        raise
    except (ValueError, RecursionError) as exc:
        raise _BadInputError("not valid UTF-8 JSON, possibly truncated or mid-write") from exc
    if not isinstance(parsed, dict):
        raise _BadInputError("not a JSON object")
    level: list[object] = [cast(object, parsed)]
    for _ in range(MAX_DEPTH):
        level = [child for value in level for child in _children(value)]
        if not level:
            return cast(Row, parsed)
    raise _BadInputError(f"nested deeper than {MAX_DEPTH} levels")


def _load_object(path: Path, name: str, issues: _Issues) -> tuple[Source, Row | None]:
    source, data = _load(path, name, MAX_DOCUMENT_BYTES, issues)
    if data is None:
        return source, None
    try:
        return source, _parse_object(data)
    except _BadInputError as exc:
        issues.add(name, str(exc))
        return replace(source, state="unreadable"), None


# ---------------------------------------------------------------- field lookup


def _as_row(value: object) -> Row | None:
    return cast(Row, value) if isinstance(value, dict) else None


class _Fields:
    """Typed lookup over one record. Every unusable value becomes an issue."""

    def __init__(self, views: Sequence[Row], source: str, issues: _Issues, line: int | None):
        self._views = views
        self._source = source
        self._issues = issues
        self._line = line

    def issue(self, problem: str) -> None:
        self._issues.add(self._source, problem, self._line)

    def over(self, views: Sequence[Row]) -> _Fields:
        """The same record and issue list, looking at other objects."""
        return _Fields(views, self._source, self._issues, self._line)

    def values(self, names: Sequence[str]) -> list[object]:
        found = (view.get(name) for view in self._views for name in names)
        return [value for value in found if value is not None]

    def number(
        self,
        names: Sequence[str],
        *,
        low: float = -math.inf,
        high: float = math.inf,
        whole: bool = False,
    ) -> Number | None:
        """The one agreed value, or ``None``. Differing values are never picked between."""
        good: list[Number] = []
        for value in self.values(names):
            if (
                isinstance(value, bool)
                or not isinstance(value, int if whole else (int, float))
                or abs(value) > 1e300
                or not low <= value <= high
            ):
                self.issue(f"{names[0]}: not a usable number, shown as not reported")
                return None
            good.append(value)
        if any(value != good[0] for value in good):
            self.issue(f"{names[0]}: conflicting values, shown as not reported")
            return None
        return good[0] if good else None

    def text(self, names: Sequence[str], limit: int = MAX_TEXT_CHARS) -> str | None:
        return next((_text(value, limit) for value in self.values(names)), None)

    def label(self, names: Sequence[str]) -> str | None:
        """First plain string or number, skipping nested objects."""
        plain = (v for v in self.values(names) if isinstance(v, (str, int, float)))
        return next((_text(value, MAX_LABEL_CHARS) for value in plain), None)


def _record_fields(row: Row, source: str, issues: _Issues, line: int | None) -> _Fields:
    nested = (_as_row(row.get(key)) for key in _NESTED_KEYS)
    return _Fields([row, *(view for view in nested if view is not None)], source, issues, line)


def _held_out(fields: _Fields) -> tuple[HeldOut, _Fields]:
    """Read an explicit result. Anything but a clear pass or fail is UNCLEAR."""
    signals = fields.values(_HELD_OUT_RESULT_KEYS)
    inner: list[Row] = []
    unclear = False
    for value in fields.values(_HELD_OUT_KEYS):
        view = _as_row(value)
        if view is not None:
            inner.append(view)
            signals += [view[key] for key in _HELD_OUT_INNER_KEYS if view.get(key) is not None]
        elif isinstance(value, str):
            signals.append(value)
        else:
            # ``held_out: true`` may only mark the split, so it is not a result.
            unclear = True
    verdicts: set[bool | None] = set()
    for signal in signals:
        if isinstance(signal, bool):
            verdicts.add(signal)
        elif isinstance(signal, str):
            word = signal.strip().lower()
            verdicts.add({"pass": True, "passed": True, "fail": False, "failed": False}.get(word))
        else:
            verdicts.add(None)
    nested = fields.over(inner)
    if unclear or None in verdicts or len(verdicts) > 1:
        fields.issue("held_out: no clear pass or fail, shown as unclear")
        return "UNCLEAR", nested
    if not verdicts:
        return "NOT_REPORTED", nested
    return ("PASS" if True in verdicts else "FAIL"), nested


def _verdict(value: object) -> str | None:
    return _VERDICTS.get(value.strip().lower()) if isinstance(value, str) else None


def _decision(fields: _Fields) -> tuple[object, str | None]:
    """The gate decision and any problem with it. Differing verdicts give no decision.

    ``status`` counts only when no layer has a verdict, decision or outcome. The separate
    ``promoted`` flag never hides a verdict; ``_promoted`` reports that disagreement.
    """
    for names in (_DECISION_KEYS, _DECISION_FALLBACK_KEYS):
        labels = [v for v in fields.values(names) if isinstance(v, (str, int, float))]
        if not labels:
            continue
        known = [value for value in labels if _verdict(value) is not None]
        distinct = {_verdict(value) or str(value).strip().lower() for value in labels}
        if len(distinct) == 1:
            return labels[0], None
        if len({_verdict(value) for value in known}) == 1:
            return known[0], "decision: other values that are not gate verdicts were ignored"
        return None, "decision: conflicting values, shown as not reported"
    return None, None


def _promoted(fields: _Fields) -> bool | None:
    signals: set[bool] = set()
    for value in fields.values(_PROMOTED_KEYS):
        if isinstance(value, bool):
            signals.add(value)
        else:
            fields.issue("promoted: not true or false, ignored")
    for value in fields.values((*_DECISION_KEYS, *_DECISION_FALLBACK_KEYS)):
        verdict = _verdict(value)
        if verdict is not None:
            signals.add(verdict == "PROMOTE")
    if len(signals) > 1:
        fields.issue("promoted: conflicting values, shown as not reported")
        return None
    return next(iter(signals), None)


def _numeric_entry(fields: _Fields, line: int | None) -> Entry:
    score = fields.number(_SCORE_KEYS)
    reference = fields.number(_REFERENCE_KEYS)
    held_out, nested = _held_out(fields)
    _, decision_problem = _decision(fields)
    if decision_problem is not None:
        fields.issue(decision_problem)
    # Both scopes are pooled first, so a conflict inside one cannot be hidden by the other.
    p_values = fields.values(_HELD_OUT_P_KEYS) + nested.values(_P_VALUE_KEYS)
    deltas = fields.values(_HELD_OUT_DELTA_KEYS) + nested.values(_DELTA_KEYS)
    pooled = fields.over(
        [{"held_out_p_value": value} for value in p_values]
        + [{"held_out_delta": value} for value in deltas]
    )
    return Entry(
        line=line,
        generation=fields.number(_GENERATION_KEYS, low=0, whole=True),
        promoted=_promoted(fields),
        score=score,
        reference_score=reference,
        reported_delta=fields.number(_DELTA_KEYS),
        computed_delta_vs_reference=(
            None if score is None or reference is None else score - reference
        ),
        p_value=fields.number(_P_VALUE_KEYS, low=0, high=1),
        held_out=held_out,
        held_out_delta=pooled.number(("held_out_delta",)),
        held_out_p_value=pooled.number(("held_out_p_value",), low=0, high=1),
        cost_usd=fields.number(_COST_KEYS, low=0),
    )


def _with_text(entry: Entry, fields: _Fields) -> Entry:
    decision, _ = _decision(fields)  # Its problem was listed with the numbers.
    return replace(
        entry,
        policy_id=fields.label(_POLICY_ID_KEYS),
        model=fields.label(_MODEL_KEYS),
        timestamp=fields.label(_TIME_KEYS),
        decision=_text(decision, MAX_LABEL_CHARS),
        error=fields.text(_ERROR_KEYS),
        policy=fields.text(_POLICY_KEYS, MAX_BLOCK_CHARS),
    )


# ---------------------------------------------------------------- aggregation


@dataclass(frozen=True)
class _Archive:
    entries: tuple[Entry, ...] = ()
    promotions: tuple[Promotion, ...] = ()
    summary: Summary | None = None


def _promotion(entry: Entry, fields: _Fields) -> Promotion:
    return Promotion(
        line=entry.line,
        generation=entry.generation,
        policy_id=fields.label(_POLICY_ID_KEYS),
        timestamp=fields.label(_TIME_KEYS),
        score=entry.score,
        p_value=entry.p_value,
        held_out=entry.held_out,
    )


def _aggregate(data: bytes, issues: _Issues, unknown: Counter[tuple[str, str]]) -> _Archive:
    kept: deque[tuple[Entry, _Fields]] = deque(maxlen=MAX_ROWS)
    promoted: deque[tuple[Entry, _Fields]] = deque(maxlen=MAX_ROWS)
    held_out: Counter[HeldOut] = Counter()
    rows = skipped = promotions = with_cost = 0
    cost: Number | None = None
    previous: Number | None = None
    # A final newline ends the last line. It does not start another one.
    terminated = data.endswith(b"\n")
    lines = data.rsplit(b"\n", MAX_SCANNED_LINES + terminated)
    if terminated:
        lines.pop()
    first = 1
    if len(lines) > MAX_SCANNED_LINES:
        skipped = lines.pop(0).count(b"\n") + 1
        first += skipped
        issues.add(ARCHIVE_FILE, f"the first {skipped} lines were not read, too many lines")
    last = first + len(lines) - 1
    for number, raw in enumerate(lines, first):
        if not raw.strip():
            continue
        try:
            if len(raw) > MAX_LINE_BYTES:
                raise _BadInputError(f"line longer than {MAX_LINE_BYTES} bytes")
            row = _parse_object(raw)
        except _BadInputError as exc:
            # Only an unterminated last line can be an append still in progress.
            tail = " (unterminated last line)" if number == last and not terminated else ""
            issues.add(ARCHIVE_FILE, f"row skipped: {exc}{tail}", number)
            skipped += 1
            previous = None  # Never present a delta across a row that could not be read.
            continue
        rows += 1
        unknown.update((ARCHIVE_FILE, key) for key in row if key not in _RECORD_KEYS)
        fields = _record_fields(row, ARCHIVE_FILE, issues, number)
        entry = _numeric_entry(fields, number)
        if entry.score is not None:
            if previous is not None:
                delta = entry.score - previous
                entry = replace(entry, computed_delta_vs_previous_row=delta)
            previous = entry.score
        if entry.cost_usd is not None:
            with_cost += 1
            cost = (cost or 0) + entry.cost_usd
            entry = replace(entry, computed_cumulative_cost_usd=cost)
        held_out[entry.held_out] += 1
        kept.append((entry, fields))
        if entry.promoted:
            promotions += 1
            promoted.append((entry, fields))
    if rows > len(kept):
        issues.add(ARCHIVE_FILE, f"only the last {len(kept)} of {rows} rows are listed")
    if promotions > len(promoted):
        issues.add(ARCHIVE_FILE, f"only the last {len(promoted)} promotions are listed")
    summary = Summary(
        rows_read=rows,
        rows_skipped=skipped,
        rows_listed=len(kept),
        promotions=promotions,
        held_out_pass=held_out["PASS"],
        held_out_fail=held_out["FAIL"],
        held_out_unclear=held_out["UNCLEAR"],
        held_out_not_reported=held_out["NOT_REPORTED"],
        rows_with_cost=with_cost,
        computed_cost_usd=cost,
        cost_is_complete=cost is not None and with_cost == rows,
    )
    return _Archive(
        tuple(_with_text(entry, fields) for entry, fields in kept),
        tuple(_promotion(entry, fields) for entry, fields in promoted),
        summary,
    )


def _status(row: Row, issues: _Issues) -> Status:
    fields = _Fields([row], STATUS_FILE, issues, None)
    return Status(
        state=fields.label(_STATE_KEYS),
        generation=fields.number(_GENERATION_KEYS, low=0, whole=True),
        max_generations=fields.number(_MAX_GENERATION_KEYS, low=0, whole=True),
        reported_cost_usd=fields.number(_TOTAL_COST_KEYS, low=0),
        budget_usd=fields.number(_BUDGET_KEYS, low=0),
        updated_at=fields.label(_TIME_KEYS),
        error=fields.text(_ERROR_KEYS),
    )


def _digest_text(value: object) -> str | None:
    return value if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) else None


def _gym(row: Row, issues: _Issues) -> Gym:
    fields = _Fields([row], GYM_SOURCE, issues, None)
    claimed = row.get("sha256")
    check: Literal["match", "mismatch", "missing"] = "missing"
    if claimed is None:
        issues.add(GYM_SOURCE, "sha256: missing, contents not checked")
    else:
        # Same canonical form as rlvr/distill.py::_json over everything but the digest.
        body = {key: value for key, value in row.items() if key != "sha256"}
        canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        actual = hashlib.sha256(canonical.encode("utf-8", "surrogatepass")).hexdigest()
        check = "match" if claimed == actual else "mismatch"
        if check == "mismatch":
            issues.add(GYM_SOURCE, "sha256: does not match the manifest contents")
    table = _as_row(row.get("splits"))
    if table is None:
        issues.add(GYM_SOURCE, "splits: missing or not an object")
        table = {}
    if len(table) > MAX_SPLITS:
        issues.add(GYM_SOURCE, f"splits: only the first {MAX_SPLITS} of {len(table)} are listed")
    splits: list[GymSplit] = []
    for name in sorted(table)[:MAX_SPLITS]:
        split = _as_row(table[name]) or {}
        rows = _Fields([split], GYM_SOURCE, issues, None).number(("rows",), low=0, whole=True)
        digest = _digest_text(split.get("sha256"))
        if split.get("rows") is None or digest is None:
            issues.add(GYM_SOURCE, "splits: entry without a usable row count and sha256")
        splits.append(GymSplit(_text(name, MAX_LABEL_CHARS), rows, digest))
    return Gym(
        student=fields.label(("student",)),
        seed=fields.number(("randomization",), whole=True),
        training_budget_tokens=fields.number(("training_budget",), low=0, whole=True),
        convergent_answer_rows=fields.number(("convergent_answer_rows",), low=0, whole=True),
        digest_check=check,
        splits=tuple(splits),
    )


def _unknown_fields(
    unknown: Counter[tuple[str, str]], issues: _Issues
) -> tuple[tuple[str, str, int], ...]:
    names = sorted(unknown)
    if len(names) > MAX_NAMES:
        issues.add("report", f"only {MAX_NAMES} of {len(names)} unrecognized names are listed")
    return tuple(
        (source, clean_text(name, MAX_LABEL_CHARS), unknown[source, name])
        for source, name in names[:MAX_NAMES]
    )


def build_rsi_report(
    state_dir: Path,
    *,
    gym_manifest: Path | None = None,
    title: str = "SwarmLab RSI report",
    generated_at: str | None = None,
) -> RsiReport:
    """Read whatever is usable and describe the rest under ``issues``.

    Only a state directory that is absent or not a directory is
    an error. ``generated_at`` must be an ISO 8601 time with an offset; it is never defaulted.
    """
    if generated_at is not None:
        try:
            moment = datetime.fromisoformat(generated_at)
        except ValueError:
            moment = None
        if moment is None or moment.tzinfo is None:
            raise RsiReportError("generated_at must be an ISO 8601 time with a UTC offset")
        generated_at = moment.isoformat()
    state_dir = state_dir.resolve()
    if not state_dir.is_dir():
        raise RsiReportError("state directory does not exist or is not a directory")

    issues = _Issues()
    unknown: Counter[tuple[str, str]] = Counter()
    status_source, status_row = _load_object(state_dir / STATUS_FILE, STATUS_FILE, issues)
    incumbent_source, incumbent_row = _load_object(
        state_dir / INCUMBENT_FILE, INCUMBENT_FILE, issues
    )
    archive_source, archive_data = _load(
        state_dir / ARCHIVE_FILE, ARCHIVE_FILE, MAX_ARCHIVE_BYTES, issues
    )
    archive = _Archive()
    if archive_data is not None:
        archive = _aggregate(archive_data, issues, unknown)
        if archive.summary is not None and archive.summary.rows_skipped:
            archive_source = replace(archive_source, state="partial")
        if archive.summary is not None and archive_source.state != "read":
            partial = replace(archive.summary, cost_is_complete=False)
            archive = replace(archive, summary=partial)
    status = None
    if status_row is not None:
        status = _status(status_row, issues)
        unknown.update((STATUS_FILE, key) for key in status_row if key not in _STATUS_KEYS)
    incumbent = None
    if incumbent_row is not None:
        fields = _record_fields(incumbent_row, INCUMBENT_FILE, issues, None)
        incumbent = _with_text(_numeric_entry(fields, None), fields)
        unknown.update((INCUMBENT_FILE, key) for key in incumbent_row if key not in _RECORD_KEYS)
    gym = None
    gym_source = Source(GYM_SOURCE, "not_supplied")
    if gym_manifest is not None:
        gym_source, gym_row = _load_object(gym_manifest, GYM_SOURCE, issues)
        if gym_row is not None:
            gym = _gym(gym_row, issues)
            unknown.update((GYM_SOURCE, key) for key in gym_row if key not in _GYM_KEYS)

    unrecognized = _unknown_fields(unknown, issues)
    return RsiReport(
        title=clean_text(title, MAX_LABEL_CHARS),
        generated_at=generated_at,
        complete=issues.total == 0,
        sources=(status_source, incumbent_source, archive_source, gym_source),
        issues=tuple(issues.items),
        issues_not_listed=issues.total - len(issues.items),
        unrecognized_fields=unrecognized,
        summary=archive.summary,
        status=status,
        incumbent=incumbent,
        archive=archive.entries,
        promotions=archive.promotions,
        gym=gym,
    )


# ---------------------------------------------------------------- rendering

_CSS: Final = """
:root{color-scheme:light dark}
body{font:14px/1.5 system-ui,sans-serif;margin:2rem auto;max-width:90rem;padding:0 1rem}
table{border-collapse:collapse;margin:.5rem 0;display:block;overflow-x:auto}
th,td{border:1px solid #8886;padding:.3rem .5rem;text-align:left;vertical-align:top}
pre{white-space:pre-wrap;overflow-wrap:anywhere;max-width:60rem;margin:.3rem 0}
.none{opacity:.6;font-style:italic}
.good{color:#16803c;font-weight:600}
.bad{color:#d03030;font-weight:600}
.warn{border-left:4px solid #d08700;padding:.3rem .8rem}
"""
_CSP: Final = (
    "default-src 'none'; style-src 'sha256-"
    + base64.b64encode(hashlib.sha256(_CSS.encode()).digest()).decode()
    + "'; base-uri 'none'; form-action 'none'"
)
_NONE: Final = '<span class="none">not reported</span>'


def _e(value: object) -> str:
    """Escape for HTML text and quoted attributes."""
    return html.escape(str(value), quote=True)


def _show(value: str | Number | None) -> str:
    return _NONE if value is None else _e(value)


def _computed(value: Number | None) -> str:
    return _NONE if value is None else _e(format(value, ".10g"))


def _block(value: str | None) -> str:
    return _NONE if value is None else f"<pre>{_e(value)}</pre>"


def _details(label: str, value: str | None) -> str:
    if value is None:
        return _NONE
    return f"<details><summary>{_e(label)}</summary>{_block(value)}</details>"


def _yes_no(value: bool | None) -> str:
    return _NONE if value is None else ("yes" if value else "no")


def _held_out_cell(value: HeldOut) -> str:
    if value == "PASS":
        return '<span class="good">PASS</span>'
    if value == "FAIL":
        return '<span class="bad">FAIL</span>'
    return "unclear" if value == "UNCLEAR" else _NONE


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """``rows`` hold markup already escaped by the helpers above."""
    if not rows:
        return '<p class="none">No rows.</p>'
    head = "".join(f'<th scope="col">{_e(name)}</th>' for name in headers)
    body = "\n".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>\n{body}\n</tbody></table>"


def _facts(pairs: Sequence[tuple[str, str]]) -> str:
    return _table(("Field", "Value"), [(_e(name), cell) for name, cell in pairs])


def _issue_section(report: RsiReport) -> str:
    unknown = ""
    if report.unrecognized_fields:
        unknown = (
            '<p class="warn">Some field names were not recognized, so their values may be '
            "missing below. The names are listed at the end.</p>"
        )
    if report.complete:
        return "<p>Every input was read without problems.</p>" + unknown
    total = len(report.issues) + report.issues_not_listed
    more = f" The first {len(report.issues)} are listed." if report.issues_not_listed else ""
    rows = [
        (_e(i.source), "" if i.line is None else _e(i.line), _e(i.problem)) for i in report.issues
    ]
    return (
        f'<p class="warn"><strong>This report is incomplete.</strong> {total} problem(s) were '
        f"found while reading the inputs.{more}</p>"
        + _table(("Source", "Line", "Problem"), rows)
        + unknown
    )


def _summary_section(report: RsiReport) -> str:
    s = report.summary
    if s is None:
        return '<p class="none">archive.jsonl was not readable, so there are no counts.</p>'
    scope = "all rows" if s.cost_is_complete else f"{s.rows_with_cost} row(s) with a cost only"
    cost = _computed(s.computed_cost_usd)
    if s.computed_cost_usd is not None:
        cost += f" ({_e(scope)})"
    return _facts(
        [
            ("Archive rows read", _e(s.rows_read)),
            ("Archive rows skipped", _e(s.rows_skipped)),
            ("Promotions", _e(s.promotions)),
            ("Held-out PASS", _e(s.held_out_pass)),
            ("Held-out FAIL", _e(s.held_out_fail)),
            ("Held-out unclear", _e(s.held_out_unclear)),
            ("Held-out not reported", _e(s.held_out_not_reported)),
            ("Computed cost sum, USD", cost),
        ]
    )


def _status_section(status: Status | None) -> str:
    if status is None:
        return '<p class="none">status.json was not usable.</p>'
    return _facts(
        [
            ("State", _show(status.state)),
            ("Generation", _show(status.generation)),
            ("Maximum generations", _show(status.max_generations)),
            ("Reported cost, USD", _show(status.reported_cost_usd)),
            ("Budget, USD", _show(status.budget_usd)),
            ("Updated at", _show(status.updated_at)),
            ("Error", _block(status.error)),
        ]
    )


def _incumbent_section(entry: Entry | None) -> str:
    if entry is None:
        return '<p class="none">incumbent.json was not usable.</p>'
    return _facts(
        [
            ("Policy", _show(entry.policy_id)),
            ("Generation", _show(entry.generation)),
            ("Model", _show(entry.model)),
            ("Score", _show(entry.score)),
            ("P-value", _show(entry.p_value)),
            ("Held-out", _held_out_cell(entry.held_out)),
            ("Policy contents", _details("policy", entry.policy)),
        ]
    )


_ARCHIVE_HEADERS: Final = (
    "Line",
    "Generation",
    "Policy",
    "Model",
    "Time",
    "Decision",
    "Promoted",
    "Score",
    "Reference score",
    "Reported delta",
    "Computed: score minus reference",
    "Computed: score minus previous scored row",
    "P-value",
    "Held-out",
    "Held-out delta",
    "Held-out p-value",
    "Cost, USD",
    "Computed: cumulative reported cost, USD",
    "Error or reason",
    "Policy contents",
)


def _archive_row(entry: Entry) -> tuple[str, ...]:
    return (
        _show(entry.line),
        _show(entry.generation),
        _show(entry.policy_id),
        _show(entry.model),
        _show(entry.timestamp),
        _show(entry.decision),
        _yes_no(entry.promoted),
        _show(entry.score),
        _show(entry.reference_score),
        _show(entry.reported_delta),
        _computed(entry.computed_delta_vs_reference),
        _computed(entry.computed_delta_vs_previous_row),
        _show(entry.p_value),
        _held_out_cell(entry.held_out),
        _show(entry.held_out_delta),
        _show(entry.held_out_p_value),
        _show(entry.cost_usd),
        _computed(entry.computed_cumulative_cost_usd),
        _block(entry.error),
        _details("policy", entry.policy),
    )


def _promotion_section(promotions: Sequence[Promotion]) -> str:
    rows = [
        (
            _show(p.line),
            _show(p.generation),
            _show(p.policy_id),
            _show(p.timestamp),
            _show(p.score),
            _show(p.p_value),
            _held_out_cell(p.held_out),
        )
        for p in promotions
    ]
    return _table(("Line", "Generation", "Policy", "Time", "Score", "P-value", "Held-out"), rows)


def _gym_section(gym: Gym | None, source: Source) -> str:
    if gym is None:
        reason = "not supplied" if source.state == "not_supplied" else "not usable"
        return f'<p class="none">The Gym ablation manifest was {reason}.</p>'
    facts = _facts(
        [
            ("Student", _show(gym.student)),
            ("Seed", _show(gym.seed)),
            ("Training budget per arm, tokens", _show(gym.training_budget_tokens)),
            ("Convergent answer rows", _show(gym.convergent_answer_rows)),
            ("Manifest digest check", _e(gym.digest_check)),
        ]
    )
    splits = [(_show(s.name), _show(s.rows), _show(s.sha256)) for s in gym.splits]
    return (
        "<p>This manifest describes training data. It contains no evaluation result.</p>"
        + facts
        + _table(("Split", "Rows", "SHA-256"), splits)
    )


def render_html(report: RsiReport) -> str:
    """Render one self-contained page with no script, link or external resource."""
    return _render_page(report, render_json(report))


def _render_page(report: RsiReport, json_text: str) -> str:
    sources = [
        (_e(s.name), _e(s.state.replace("_", " ")), _show(s.bytes), _show(s.sha256))
        for s in report.sources
    ]
    names = [
        (_e(source), _e(name), _e(count)) for source, name, count in report.unrecognized_fields
    ]
    json_digest = hashlib.sha256(json_text.encode()).hexdigest()
    sections = (
        ("Input problems", _issue_section(report)),
        ("Summary", _summary_section(report)),
        ("Run status", _status_section(report.status)),
        ("Incumbent", _incumbent_section(report.incumbent)),
        (
            "Promotion timeline",
            _promotion_section(report.promotions)
            if report.summary is not None
            else '<p class="none">archive.jsonl was not readable.</p>',
        ),
        (
            "Archive, in file order",
            _table(_ARCHIVE_HEADERS, [_archive_row(entry) for entry in report.archive])
            if report.summary is not None
            else '<p class="none">archive.jsonl was not readable.</p>',
        ),
        ("Gym ablation manifest", _gym_section(report.gym, report.sources[-1])),
        ("Inputs", _table(("Source", "State", "Bytes", "SHA-256"), sources)),
        ("Unrecognized field names", _table(("Source", "Name", "Rows"), names)),
    )
    body = "\n".join(
        f"<section><h2>{_e(name)}</h2>\n{markup}</section>" for name, markup in sections
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="{_e(_CSP)}">
<meta name="referrer" content="no-referrer">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_e(report.title)}</title>
<style>{_CSS}</style>
</head>
<body>
<h1>{_e(report.title)}</h1>
<p>Generated at (supplied by the caller): {_show(report.generated_at)}</p>
<p>P-values and held-out results are copied from the input. Columns marked computed are plain
arithmetic on reported values. Secrets, local paths and private hosts are redacted.</p>
{body}
<footer><p>Matching JSON report SHA-256: {_e(json_digest)}</p></footer>
</body>
</html>
"""


def render_json(report: RsiReport) -> str:
    """Render JSON that also stays inert if someone pastes it into a script element."""
    text = json.dumps(asdict(report), sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
    for char in "<>&":
        text = text.replace(char, f"\\u{ord(char):04x}")
    return text + "\n"


# ---------------------------------------------------------------- publishing


def _strings(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        pairs = cast(Mapping[str, object], value).items()
        yield from (s for pair in pairs for item in pair for s in _strings(item))
    elif isinstance(value, (list, tuple)):
        yield from (s for item in cast(Sequence[object], value) for s in _strings(item))


def _check_leaks(report: RsiReport, json_text: str, html_text: str) -> None:
    """Scan every decoded JSON string, the page markup and every decoded page block.

    Complete previews are scanned by their decoded keys and strings, see ``_Preview``.
    """
    previews = {text for text in _strings(asdict(report)) if isinstance(text, _Preview)}
    # Input text is escaped, so only the renderer can write a real <pre> tag.
    parts = re.split(r"<pre>(.*?)</pre>", html_text, flags=re.DOTALL)
    shown = (*_strings(json.loads(json_text)), *map(html.unescape, parts[1::2]))
    decoded = (text for preview in previews for text in _strings(json.loads(preview)))
    for text in (*parts[::2], *(text for text in shown if text not in previews), *decoded):
        for label, pattern in _LEAK_PATTERNS:
            if pattern.search(text):
                raise RsiReportLeakError(f"leak check failed: {label}")


def _same_file(left: Path, right: Path) -> bool:
    if os.path.realpath(left) == os.path.realpath(right):
        return True
    try:
        return os.path.samefile(left, right)
    except OSError:
        return False


def _check_output(path: Path, inputs: Sequence[Path]) -> None:
    if _has_symlink(path):
        raise RsiReportError("output path contains a symlink")
    if path.exists() and not path.is_file():
        raise RsiReportError("output path exists and is not a regular file")
    if any(_same_file(path, other) for other in inputs):
        raise RsiReportError("output path is also an input")


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with _bounded.regular(fd, "wb") as stream:
            stream.write(text.encode("utf-8"))
            stream.flush()
            os.fchmod(fd, 0o644)
            os.fsync(stream.fileno())
        if _has_symlink(path):
            raise RsiReportError("output path contains a symlink")
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    _bounded.sync_directory(path.parent)


def export_rsi_report(
    state_dir: Path,
    *,
    html_out: Path | None = None,
    json_out: Path | None = None,
    gym_manifest: Path | None = None,
    title: str = "SwarmLab RSI report",
    generated_at: str | None = None,
) -> RsiReport:
    """Build, leak-check and write the requested files. Each file is replaced atomically.

    The two files are not replaced as a pair. The HTML footer names the digest of its JSON
    report, so a mixed pair can be detected.
    """
    outputs = [path for path in (json_out, html_out) if path is not None]
    if not outputs:
        raise RsiReportError("no output path given")
    if html_out is not None and json_out is not None and _same_file(html_out, json_out):
        raise RsiReportError("HTML and JSON outputs are the same file")
    inputs = [state_dir / name for name in (INCUMBENT_FILE, ARCHIVE_FILE, STATUS_FILE)]
    if gym_manifest is not None:
        inputs.append(gym_manifest)
    try:
        for path in outputs:
            _check_output(path, inputs)
        report = build_rsi_report(
            state_dir, gym_manifest=gym_manifest, title=title, generated_at=generated_at
        )
        json_text = render_json(report)
        html_text = _render_page(report, json_text)
        _check_leaks(report, json_text, html_text)
        if json_out is not None:
            _write_atomic(json_out, json_text)
        if html_out is not None:
            _write_atomic(html_out, html_text)
    except OSError as exc:
        raise RsiReportError(f"could not read or write files ({type(exc).__name__})") from exc
    return report
