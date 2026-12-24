"""Train-only failure diagnostics for the RSI policy proposer.

:func:`summarize_train_diagnostics` turns decoded ``episodes.jsonl`` and
``archive.jsonl`` rows into counts under fixed labels plus per-pack bottleneck
stats. It is pure: no I/O, clock or randomness.

Held-out firewall. Each row is checked as it is read, then reduced to its outcome,
pack id, turns, cost and a digest of its patch. No other row content is kept, so
memory does not grow with patch or reason length, and changing the row afterwards
has no effect. Nothing is returned until every row of both inputs has passed. Any
violation raises ``ValueError``:

- the top-level ``split`` must be exactly the string ``"train"``, and so must any
  nested key ending in ``split`` or ``splits``;
- no key at any depth may name held-out data (``held_out``, ``heldOut``,
  ``holdout_score`` and so on), whatever its value. Only the whole word
  ``threshold_outcome`` is excused, in any case and with any separators, so
  ``min_threshold_outcome`` passes. The ambiguous ``threshold_out`` is refused, as
  are ``threshold_outcomes`` and ``minThresholdOutcome``;
- no pack, task or run identifier may contain a held-out marker or exceed 1024
  characters, and no other string may be a marker or a space-free name or path
  containing one. Other prose and longer strings are not searched or ever emitted;
- ``never_train`` and ``eval_only`` must be ``False`` wherever they appear;
- values, nesting, key length and total text per row are bounded.

Errors give the row number and the rule, never a key or value from the row. An
exception raised by the caller's own iterable is passed through unchanged.
It cannot recognise a held-out task that is wrongly labelled ``"train"``. It also
sees decoded rows only, so callers must reject duplicate JSON keys when parsing:
``json.loads`` would silently keep the last of two ``split`` keys.
FlashProve verifier metrics contain ``heldout_used`` and ``heldout_pool_size``
even on train problems. Such rows are refused, so the writer must omit them.

The summary goes to an LLM, so no free text from a row is ever copied into it.
The only row strings emitted are pack ids that match a strict pattern. A matching
id can still read like an instruction (``ignore-previous-instructions``), so
callers must supply trusted pack ids.

Each row gets one primary outcome, the first that matches:

1. success: verified and improved, or verified with no word on improvement and not
   flagged as a duplicate. A verified gain counts even if the model service failed
   later in the episode. An archive row with only a ``score`` is a success if
   nothing below matches it.
2. ``infrastructure``: the model service, worker, Witness or ledger failed. It is
   counted apart from candidate failures, since it says nothing about the policy.
3. ``duplicate_patch``: flagged by the writer, or an unsuccessful patch already
   seen for the same run, pack and task, whose cause was counted the first time.
4. ``policy_rejected``: hostile, vacuous or secret-bearing patch.
5. ``timeout``: the verifier ran out of time on the candidate.
6. ``compile_error``: compile, syntax or type-resolution error.
7. ``hidden_test_fail``: hidden tests failed and public tests did not.
8. ``turn_exhaustion``: ``max_turns`` was reached.
9. ``budget_exhaustion``: the spend cap was reached.
10. ``empty_answer``: no patch was produced.
11. ``verifier_fail``: the verifier or screen said no, without a more specific cause.
12. ``stalled_score``: verified, but no better than the frontier.
13. ``other``: anything else, including rows with no recognisable outcome.

Schema assumptions. No writer of either file exists at ``0801e14``. Field names
come from the nearest real records: ``LegRecord``, ``VerificationReceipt``,
``TrajectoryRecord``, ``swarmlab.live-transcript.v2``, the CPU perf ``Result``
and bakeoff pool rows. None of those carries ``split``, so the writer must add
it. Fields may sit at the top level or under ``receipt`` or ``transcript``.
Unknown fields are ignored once they pass the firewall. An archive row with a
numeric ``score`` and no sign of failure is assumed to be a completed evaluation.
Any text in ``error_kind`` or ``failure_kind`` is a sign of failure, known or not.
``rows_with_malformed_fields`` counts rows where any recognised field has the wrong
type or range, whatever the outcome. Such a field is ignored. Means are per row,
whatever number of episodes a row covers.
No real record has a structured compile error, so ``compile_error`` also relies
on compiler phrases in the reason fields. The CPU perf ``Result`` reports a crash
in the candidate and in its worker alike, so both count as candidate failures.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence, Sized
from dataclasses import dataclass
from typing import Final, Literal, NamedTuple, cast

from swarmlab.contracts import canonical_json
from swarmlab.contracts.models import SCAN_FAILED, SCAN_TIMEOUT

__all__ = [
    "FAILURE_LABELS",
    "DiagnosticSummary",
    "FailureLabel",
    "OutcomeStats",
    "SourceDiagnostics",
    "summarize_train_diagnostics",
]

DIAGNOSTICS_SCHEMA_VERSION: Final = 1
MAX_ROWS: Final = 50_000
MAX_DEPTH: Final = 64
MAX_VALUES_PER_ROW: Final = 200_000
MAX_TEXT_CHARS_PER_ROW: Final = 8_000_000
MAX_NAME_CHARS: Final = 1024
MAX_PACKS: Final = 32
UNLABELLED_PACK: Final = "(unlabelled)"
MERGED_PACKS: Final = "(other packs)"

type FailureLabel = Literal[
    "duplicate_patch",
    "policy_rejected",
    "timeout",
    "compile_error",
    "hidden_test_fail",
    "turn_exhaustion",
    "budget_exhaustion",
    "empty_answer",
    "verifier_fail",
    "stalled_score",
    "other",
]
type _Outcome = FailureLabel | Literal["success", "infrastructure"]
type _Source = Literal["episode", "archive"]
type _Row = dict[str, object]
type _Kind = Literal["text", "flag", "count", "signed"]

# In precedence order, which also breaks bottleneck ties.
FAILURE_LABELS: Final[tuple[FailureLabel, ...]] = (
    "duplicate_patch",
    "policy_rejected",
    "timeout",
    "compile_error",
    "hidden_test_fail",
    "turn_exhaustion",
    "budget_exhaustion",
    "empty_answer",
    "verifier_fail",
    "stalled_score",
    "other",
)

_PACK_KEYS = ("pack", "pack_id", "problem_id")
_TASK_KEYS = ("task_id", "ticket_id")
_TURN_KEYS = ("turns", "mean_turns")
_COST_KEYS = ("cost_usd", "spent_usd", "equiv_usd")
_CODE_KEYS = ("status", "stop_reason", "verdict", "error_kind", "failure_kind")
_REASON_KEYS = ("failure_reason", "scan_timeout_reason", "screen_reason", "error", "failure")

# Every field read from a row, or from its ``receipt`` or ``transcript``.
_FIELD_KINDS: Final[dict[str, _Kind]] = {
    **dict.fromkeys((*_PACK_KEYS, *_TASK_KEYS, *_CODE_KEYS, *_REASON_KEYS), "text"),
    **dict.fromkeys(("run_id", "patch_diff", "infrastructure_error"), "text"),
    **dict.fromkeys(("passed", "public_passed", "hidden_passed", "valid", "timed_out"), "flag"),
    **dict.fromkeys(("is_duplicate", "duplicate", "improved", "promoted"), "flag"),
    "referee_stopped": "flag",
    **dict.fromkeys((*_TURN_KEYS, *_COST_KEYS, "submits", "solves"), "count"),
    **dict.fromkeys(("score", "leg_best", "median", "screen_metric"), "signed"),
    **dict.fromkeys(("verified_gains", "marginal_delta"), "signed"),
}

_PACK_RE = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
_IDENTIFIER_NAMES = frozenset(key.replace("_", "") for key in (*_PACK_KEYS, *_TASK_KEYS, "run_id"))
_HELD_OUT_RE = re.compile(r"h(?:eld|old)out")
# The whole word only, matched while separators still mark where words end.
_THRESHOLD_OUTCOME_RE = re.compile(r"(?<![^\W_])threshold[\W_]*outcome(?![^\W_])")
_COMPILE_RE = re.compile(
    r"\b(?:syntax|indentation) ?error\b|\bcould not compile\b|\bfailed to compile\b"
    r"|\bcompil(?:e|er|ation) (?:error|failed|failure)|\berror\[e\d{4}\]"
    r"|\b(?:parse|resolution/type) errors? detected\b"
)
_MAX_NUMBER = 1e12

_INFRASTRUCTURE_CODES = frozenset(
    {
        "error",
        "worker_error",
        "llm_error",
        "witness_unavailable",
        "infrastructure",
        "infrastructure_error",
        "launch_error",
        "exchange",
        "verifier",
        "unknown_cost",
    }
)
_REJECTED_CODES = frozenset(
    {"policy_rejected", "sensitive_patch", "rejected_hostile", "rejected_vacuous"}
)
_TIMEOUT_CODES = frozenset({"timeout", "timed_out"})
_COMPILE_CODES = frozenset({"compile_error", "syntax_error", "build_error"})
_BUDGET_CODES = frozenset({"budget_exhaustion", "budget_exhausted", "cost_bound_exceeded"})
_TURN_CODES = frozenset({"turn_exhaustion", "max_turns"})
_EMPTY_CODES = frozenset({"empty_answer", "no_patch"})
_FAIL_CODES = frozenset({"verifier_fail", "fail", "failed"})
_PASS_CODES = frozenset({"pass", "passed"})


@dataclass(frozen=True)
class OutcomeStats:
    """Outcome counts for one pack, or for all packs of one source."""

    rows: int
    successes: int
    infrastructure_errors: int
    failures: tuple[tuple[FailureLabel, int], ...]
    turns_rows: int
    mean_turns: float | None
    cost_rows: int
    mean_cost_usd: float | None

    @property
    def candidate_failures(self) -> int:
        return sum(count for _, count in self.failures)

    @property
    def success_rate(self) -> float | None:
        """Success share of the rows that say something about the policy."""
        judged = self.rows - self.infrastructure_errors
        return round(self.successes / judged, 6) if judged else None

    @property
    def bottleneck(self) -> FailureLabel | None:
        """Most common candidate failure. ``failures`` is in precedence order."""
        return max(self.failures, key=lambda item: item[1])[0] if self.failures else None

    def to_dict(self) -> dict[str, object]:
        failures = dict(self.failures)
        top = self.bottleneck
        return {
            "rows": self.rows,
            "successes": self.successes,
            "success_rate": self.success_rate,
            "candidate_failures": self.candidate_failures,
            "infrastructure_errors": self.infrastructure_errors,
            "failures": failures,
            "bottleneck": top,
            "bottleneck_share": round(failures[top] / self.candidate_failures, 6) if top else None,
            "turns_rows": self.turns_rows,
            "mean_turns": self.mean_turns,
            "cost_rows": self.cost_rows,
            "mean_cost_usd": self.mean_cost_usd,
        }


@dataclass(frozen=True)
class SourceDiagnostics:
    """Diagnostics for one input. Packs with the most candidate failures come first."""

    totals: OutcomeStats
    packs: tuple[tuple[str, OutcomeStats], ...]
    packs_merged: int
    rows_with_malformed_fields: int

    def to_dict(self) -> dict[str, object]:
        return {
            "totals": self.totals.to_dict(),
            "packs": [{"pack": name, **stats.to_dict()} for name, stats in self.packs],
            "packs_merged": self.packs_merged,
            "rows_with_malformed_fields": self.rows_with_malformed_fields,
        }


@dataclass(frozen=True)
class DiagnosticSummary:
    """Proposer-facing summary. Archive rows may aggregate episodes, so they stay apart."""

    episodes: SourceDiagnostics
    archive: SourceDiagnostics

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": DIAGNOSTICS_SCHEMA_VERSION,
            "split": "train",
            "episodes": self.episodes.to_dict(),
            "archive": self.archive.to_dict(),
        }

    def to_json(self) -> str:
        return canonical_json(self.to_dict())


def summarize_train_diagnostics(
    episode_rows: Iterable[object], archive_rows: Iterable[object] = ()
) -> DiagnosticSummary:
    """Summarize train rows, or raise ``ValueError`` if any row breaks the firewall."""
    # Both inputs are fully checked before either is summarized.
    episodes = _checked_rows(episode_rows, "episode")
    archive = _checked_rows(archive_rows, "archive")
    return DiagnosticSummary(_summarize(episodes), _summarize(archive))


# -- firewall ----------------------------------------------------------------------


def _checked_rows(rows: Iterable[object], source: _Source) -> list[_Record]:
    checked: list[_Record] = []
    for number, row in enumerate(rows, 1):
        if number > MAX_ROWS:
            raise ValueError(f"more than {MAX_ROWS} {source} rows")
        problem = _violation(row)
        if problem is not None:
            raise ValueError(f"{source} row {number}: {problem}")
        # Reduce now: the caller may reuse or change the row before yielding the next.
        checked.append(_reduce(cast(_Row, row), source))
    return checked


def _violation(row: object) -> str | None:
    """The rule a row breaks. The text is fixed and never quotes the row."""
    if not isinstance(row, dict):
        return "not a JSON object"
    if not _is_train(cast(dict[object, object], row).get("split")):
        return "split is missing or is not exactly 'train'"
    stack: list[tuple[object, int]] = [(cast(object, row), 0)]
    seen = chars = 0
    while stack:
        value, depth = stack.pop()
        seen += 1
        if depth > MAX_DEPTH:
            return "nested too deeply"
        if isinstance(value, (dict, list, tuple)):
            # Checked before the children are read, so a huge container costs nothing.
            size = len(cast(Sized, value))
            if size > MAX_VALUES_PER_ROW - seen - len(stack):
                return "too many values"
        if isinstance(value, dict):
            for key, item in cast(dict[object, object], value).items():
                if not isinstance(key, str):
                    return "non-string key"
                chars += len(key)
                if len(key) > MAX_NAME_CHARS:
                    return "key is too long"
                if chars > MAX_TEXT_CHARS_PER_ROW:
                    return "too much text"
                name = _squeeze(key)
                if _HELD_OUT_RE.search(name):
                    return "held-out field"
                if name.endswith(("split", "splits")) and not _is_train(item):
                    return "nested split is not exactly 'train'"
                if name in ("nevertrain", "evalonly") and item is not False:
                    return "row is marked as evaluation-only"
                if name in _IDENTIFIER_NAMES and isinstance(item, str):
                    if len(item) > MAX_NAME_CHARS:
                        return "identifier is too long"
                    if _HELD_OUT_RE.search(_squeeze(item)):
                        return "held-out identifier"
                stack.append((item, depth + 1))
        elif isinstance(value, (list, tuple)):
            stack.extend((item, depth + 1) for item in cast(Sequence[object], value))
        elif isinstance(value, str):
            chars += len(value)
            if chars > MAX_TEXT_CHARS_PER_ROW:
                return "too much text"
            if _names_held_out(value):
                return "held-out identifier"
        elif isinstance(value, (int, float)):
            if not _is_finite(value):
                return "non-finite number"
        elif value is not None:
            return "value is not a JSON type"
    return None


def _is_train(value: object) -> bool:
    return type(value) is str and value == "train"


def _names_held_out(value: str) -> bool:
    if len(value) > MAX_NAME_CHARS:
        return False
    text = _squeeze(value)
    single_token = len(value.split()) == 1
    return bool(_HELD_OUT_RE.search(text) if single_token else _HELD_OUT_RE.fullmatch(text))


def _squeeze(text: str) -> str:
    """Fold case, separators and compatibility forms: ``Held-Out`` is ``heldout``."""
    folded = unicodedata.normalize("NFKC", text).casefold()
    # The "x" breaks up only the word's own "holdout". Every letter stays, so a marker
    # that overlaps or touches the word is still found.
    excused = _THRESHOLD_OUTCOME_RE.sub("thresholdxoutcome", folded)
    return "".join(c for c in excused if c.isalnum())


def _is_finite(value: int | float) -> bool:
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


# -- classification ----------------------------------------------------------------


class _Fields:
    """Typed copy of a row's recognised fields, its own before its nested layers'."""

    __slots__ = ("_values", "malformed")

    def __init__(self, row: _Row) -> None:
        self.malformed = False
        self._values: dict[str, list[str | float]] = {}
        layers = [row, *self._objects([row], "receipt"), *self._objects([row], "transcript")]
        for layer in layers:
            for key in _FIELD_KINDS.keys() & layer.keys():
                self._copy(key, _FIELD_KINDS[key], layer[key])
        for gate in self._objects(layers, "gate"):
            self._copy("gate.verdict", "text", gate.get("verdict"))
            self._copy("gate.reason", "text", gate.get("reason"))
        for usage in self._objects(layers, "usage"):
            self._copy("usage.cost_usd", "count", usage.get("cost_usd"))

    def _objects(self, layers: Sequence[_Row], key: str) -> list[_Row]:
        values = [value for layer in layers if (value := layer.get(key)) is not None]
        objects = [cast(_Row, value) for value in values if isinstance(value, dict)]
        self.malformed |= len(objects) != len(values)
        return objects

    def _copy(self, name: str, kind: _Kind, value: object) -> None:
        if value is None:
            return
        copied: str | float | None = None
        if kind == "text":
            copied = value if isinstance(value, str) else None
        elif kind == "flag":
            copied = value if isinstance(value, bool) else None
        elif (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and (kind == "signed" or 0 <= value <= _MAX_NUMBER)
        ):
            copied = float(value)
        if copied is None:
            self.malformed = True
        else:
            self._values.setdefault(name, []).append(copied)

    def _found(self, names: Sequence[str]) -> list[str | float]:
        return [value for name in names for value in self._values.get(name, ())]

    def texts(self, *names: str) -> list[str]:
        return [value for value in self._found(names) if isinstance(value, str)]

    def words(self, *names: str) -> list[str]:
        return [text.strip().lower() for text in self.texts(*names)]

    def flags(self, *names: str) -> list[bool]:
        return [value for value in self._found(names) if isinstance(value, bool)]

    def number(self, *names: str) -> float | None:
        numbers = (value for value in self._found(names) if isinstance(value, float))
        return next(numbers, None)


class _Record(NamedTuple):
    """All that is kept of a row. Its size does not depend on the row's text."""

    pack: str
    outcome: _Outcome
    patch_digest: str | None
    turns: float | None
    cost: float | None
    malformed: bool


def _reduce(row: _Row, source: _Source) -> _Record:
    fields = _Fields(row)
    raw_pack = next(iter(fields.texts(*_PACK_KEYS)), "")
    labelled = _PACK_RE.fullmatch(raw_pack) is not None
    task = next(iter(fields.texts(*_TASK_KEYS)), "")
    run = next(iter(fields.texts("run_id")), "")
    patch = next((text for text in fields.texts("patch_diff") if text.strip()), None)
    return _Record(
        pack=raw_pack if labelled else UNLABELLED_PACK,
        outcome=_primary(fields, source),
        patch_digest=None if patch is None else _digest(run, raw_pack, task, patch),
        turns=fields.number(*_TURN_KEYS),
        cost=fields.number(*_COST_KEYS, "usage.cost_usd"),
        malformed=fields.malformed or (bool(raw_pack) and not labelled),
    )


def _digest(*parts: str) -> str:
    """SHA-256 of length-prefixed parts. Decoded JSON may hold lone surrogates."""
    digest = hashlib.sha256()
    for part in parts:
        data = part.encode("utf-8", "surrogatepass")
        digest.update(len(data).to_bytes(8))
        digest.update(data)
    return digest.hexdigest()


def _primary(fields: _Fields, source: _Source) -> _Outcome:
    verdicts = set(fields.words("verdict", "gate.verdict"))
    codes = verdicts | set(fields.words(*_CODE_KEYS))
    reasons = fields.words(*_REASON_KEYS, "gate.reason")
    passes = fields.flags("passed")
    public_failed = False in fields.flags("public_passed")
    hidden_failed = False in fields.flags("hidden_passed")
    # Bakeoff pool rows report counts instead of a verdict.
    invalid_pool = False in fields.flags("valid")
    over_budget = invalid_pool and "over budget" in reasons
    submits, solves = fields.number("submits"), fields.number("solves")

    if verdicts:
        passed = verdicts == {"pass"}
    elif passes:
        passed = all(passes)
    elif solves is not None:
        passed = solves > 0
    else:
        passed = bool(codes & _PASS_CODES) or fields.number("leg_best", "median") is not None
    passed = passed and not invalid_pool and not hidden_failed
    improved = _improved(fields)
    flagged = "duplicate_patch" in codes or True in fields.flags("is_duplicate", "duplicate")

    if passed and (improved or (improved is None and not flagged)):
        return "success"
    if (
        codes & _INFRASTRUCTURE_CODES
        or any(fields.words("infrastructure_error"))
        or any(reason in (SCAN_TIMEOUT, SCAN_FAILED) for reason in reasons)
        or (invalid_pool and not over_budget)
    ):
        return "infrastructure"
    if flagged:
        return "duplicate_patch"
    if codes & _REJECTED_CODES:
        return "policy_rejected"
    if codes & _TIMEOUT_CODES or True in fields.flags("timed_out"):
        return "timeout"
    if not passed and (
        codes & _COMPILE_CODES or any(_COMPILE_RE.search(reason) for reason in reasons)
    ):
        return "compile_error"
    if "hidden_test_fail" in codes or (hidden_failed and not public_failed):
        return "hidden_test_fail"
    if codes & _TURN_CODES:
        return "turn_exhaustion"
    if codes & _BUDGET_CODES or over_budget:
        return "budget_exhaustion"
    patches = fields.words("patch_diff")
    if codes & _EMPTY_CODES or submits == 0 or (patches and not any(patches)):
        return "empty_answer"
    screened = "screen_rejected" in codes
    below_bar = screened and fields.number("screen_metric") is not None
    if (
        codes & _FAIL_CODES
        or solves == 0
        or (passes and not passed)
        or (public_failed and not passed)
        or (screened and not below_bar)
    ):
        return "verifier_fail"
    if passed or below_bar or "stalled_score" in codes or True in fields.flags("referee_stopped"):
        return "stalled_score"
    # Last, so that a bare score never hides evidence of a failure.
    if (
        source == "archive"
        and fields.number("score") is not None
        and not verdicts
        and "other" not in codes
        and not any(fields.words("error_kind", "failure_kind"))
        and not any(reasons)
    ):
        return "stalled_score" if improved is False else "success"
    return "other"


def _improved(fields: _Fields) -> bool | None:
    """Whether the frontier moved, or ``None`` when the row does not say."""
    flags = fields.flags("improved", "promoted")
    if flags:
        return any(flags)
    gain = fields.number("verified_gains", "marginal_delta")
    return None if gain is None else gain > 0


# -- aggregation -------------------------------------------------------------------


class _Tally:
    def __init__(self) -> None:
        self.outcomes: Counter[_Outcome] = Counter()
        self.turns: list[float] = []
        self.costs: list[float] = []

    def add(self, outcome: _Outcome, turns: float | None, cost: float | None) -> None:
        self.outcomes[outcome] += 1
        if turns is not None:
            self.turns.append(turns)
        if cost is not None:
            self.costs.append(cost)

    def merge(self, other: _Tally) -> None:
        self.outcomes.update(other.outcomes)
        self.turns += other.turns
        self.costs += other.costs

    def stats(self) -> OutcomeStats:
        return OutcomeStats(
            rows=self.outcomes.total(),
            successes=self.outcomes["success"],
            infrastructure_errors=self.outcomes["infrastructure"],
            failures=tuple((k, self.outcomes[k]) for k in FAILURE_LABELS if self.outcomes[k]),
            turns_rows=len(self.turns),
            mean_turns=_mean(self.turns),
            cost_rows=len(self.costs),
            mean_cost_usd=_mean(self.costs),
        )


def _mean(values: list[float]) -> float | None:
    return round(math.fsum(values) / len(values), 6) if values else None


def _summarize(rows: list[_Record]) -> SourceDiagnostics:
    totals = _Tally()
    by_pack: defaultdict[str, _Tally] = defaultdict(_Tally)
    seen_patches: set[str] = set()
    for row in rows:
        outcome = row.outcome
        if row.patch_digest in seen_patches and outcome not in ("success", "infrastructure"):
            outcome = "duplicate_patch"
        # A patch lost to infrastructure was never judged, so a retry is not a repeat.
        if row.patch_digest is not None and outcome != "infrastructure":
            seen_patches.add(row.patch_digest)
        totals.add(outcome, row.turns, row.cost)
        by_pack[row.pack].add(outcome, row.turns, row.cost)
    malformed = sum(row.malformed for row in rows)

    ranked = sorted(
        by_pack.items(), key=lambda item: (-item[1].stats().candidate_failures, item[0])
    )
    packs = [(name, tally.stats()) for name, tally in ranked[:MAX_PACKS]]
    rest = ranked[MAX_PACKS:]
    if rest:
        merged = _Tally()
        for _, tally in rest:
            merged.merge(tally)
        packs.append((MERGED_PACKS, merged.stats()))
    return SourceDiagnostics(totals.stats(), tuple(packs), len(rest), malformed)
