"""Offline concurrency audit of a router ``events.jsonl`` log.

The router is not in this repository. The row shape comes from redacted synthetic samples
supplied with the lane specification, so nothing here has been tested on a real log.

**Time.** ``ts`` is the end of a request in Unix seconds. A request occupies
``[ts - latency_ms / 1000, ts)`` in integer microseconds. A latency that rounds to zero counts
as the last microsecond before ``ts``, so no request runs past its own completion.

**Levels.** A request belongs to the rebuilt concurrency of its own backend at the moment it
starts, counting itself and every request that starts at the same moment, whatever its status.
Load that joins later is missed, so the rule is applied a second time with the highest level
during each request in place of the level at its start. The report flags a cap that this
second view does not support. Buckets are for display only; every decision uses exact levels.

**Rates.** 200 is a success, as in ``bakeoff.ingest``. 429, 503 and 529 are throttles.
Other 4xx replies except 408 say nothing about capacity and are not judged. Everything else
is a failure, throttles included. In a bucket, ``error_rate`` is failures over judged requests
and ``throttle_rate`` is throttles over successes and throttles. Both are for display: the
threshold is applied to the counts in the rule below, not to these rates.

**inflight.** This paragraph is Sol's reading of the router source, which is not in this
repository. On ``pool-`` and ``oss-`` rows the count is taken before the request gives up its
slot, so it includes the finishing request and should equal the rebuilt level just before
the end. The report gives the share of rows that differ: the log is incomplete,
``latency_ms`` includes waiting, or its rounding moves start times. Rows of any other backend
are written after the slot is released and show the pool's load, not their own, so their
``inflight`` is never used. That includes an OSS backend logged under its bare name.

**The rule.** A cap of N needs enough confirmed successes that support it, and has to pass
the tests below for direct, misplaced and possibly lost failures.

What is known about each request:

- ``inflight`` and ``limit`` are read when a request completes. ``limit`` applies to every
  backend, ``inflight`` only to ``pool-`` and ``oss-`` rows. One that is missing sets no bound.
- The *known limit* at a start comes from the completions at or before that moment, in order
  of time and ignoring rows without a limit. Each completion time sets it to the lowest limit
  reported at that time. If only failures reported one, the earlier value also stays as a
  bound, so a failed row can lower the known limit but not raise it. Before the first report
  there is no bound.
- A success is *confirmed* unless a figure that applies is missing, its level is above the
  limit on its row or the known limit at its start, or ``inflight`` is below the rebuilt level
  at its end.
- A confirmed success *supports* every level up to its own, and up to ``inflight`` where that
  applies.
- When ``inflight`` is above the rebuilt level at the end, the rule assumes that as many
  requests are missing from the log and the true level was higher, although rounding can also
  cause this. A confirmed success without such a gap is *certain*: it counts in the rate of
  its level.
- A failure is *direct* at the level where it started. It is *misplaced* at every lower level
  down to the lowest of the limit on its row, the known limit at its start and, only if it is
  below the rebuilt level at the end, ``inflight``. That floor is at least 1. It is also
  misplaced at as many higher levels as requests seem to be missing.
- A row that cannot be used is *lost*, unless its status is known to be 200 or a 4xx that is
  not judged (not 408 or 429). It may be a failure at any level. One that names no backend is
  lost for every backend.
- Usable rows with a non-null ``id`` or ``request_id`` and the same content count once.

For a level L, let S be all successes that started there, confirmed or not, G the certain
ones, D the direct and M the misplaced failures. X is the number of lost rows and T is
``min_requests``. "A of B" is over when A > threshold * B. The scan goes from 1 to the highest
level where a request started or a failure may have run, including levels where nothing
started, and stops at the first L where one of these is over. "Started" includes requests
that are not judged.

1. D of G + D. This is a knee if D of T is over as well, otherwise it is unresolved.
2. D + M of G + D + M. Unresolved.
3. D + M + X of G + D + M + X, but only where S + D + M + X is at least T. Unresolved.

Then N is the highest level that passes both of these:

4. At least T confirmed successes support N and started below the stop.
5. D + M + X of G + D + M + X is not over at any level where a request started, from N up to
   the lowest level where a success counted in 4 started.

Failures do not count towards 4. Step 3 uses S and step 5 a range of levels, because a failed
row can take away the confirmation of a success: counting only confirmed ones would let an
added failure remove a test. As it is, neither a lost row nor a failure that overlaps no
other request can raise N. A failure that overlaps others can. It is part of the load, so the
level of its neighbours rises, or an earlier failure moves out of a level with few requests.

One failure among a few requests is enough to stop the scan, so no cap is not proof of
overload. At a level that neither 3 nor 5 tests, lost rows can hide a failing rate.

Separately, there is no recommendation when unusable rows are more than 1% of the total. They
are the rows that name this backend or none, whatever their status, and the total is these
and the usable successes of the backend. An undecodable final line without a newline is left
out of the 1% test. To recover its backend and status, the reader takes everything before the
last comma and adds a closing brace. If it cannot recover a usable prefix, the line is lost for
every backend. Otherwise the usual lost-row rule applies to the recovered fields.

**Damaged rows.** Staying under 1% does not guarantee a cap. A damaged row usually counts as
lost, and requests that start while it ran appear one level lower, where a few requests and a
few lost rows can fill a sample. In synthetic logs of 12,000 successes in simultaneous waves, with
default settings, 5 damaged rows removed the cap at width 20 and 1 did at width 100.

**From N to the cap.** Subtract ``margin``, raise the result to ``min_cap`` and lower it to
``max_cap`` or the highest value that the limits file allows. There is no cap when N is below
``min_cap`` or ``min_cap`` is above that highest value. The default margin is 0: when the scan
stopped, N is already below that level. When it did not, there is no buffer if the cap still
equals N, which the report says. A cap is an empirical estimate, not a guarantee.

**Limits file.** ``pool_limits.json`` is a flat object. Its key is the backend without a
leading ``pool-``. Caps go up to 1024 for ``oss-`` backends and 256 for all others. Direct
``anthropic`` and ``pool-anthropic`` share a key. When both are in the log, neither is
written and the report says so. An OSS backend logged under its bare name cannot be told from
another provider, so it also stops at 256. Zero is a valid limit but is never recommended.
An absent key has no recommendation; it does not mean "no limit".

**Memory.** The whole log is held in memory. 500,000 rows (82 MiB) need about 600 MiB.

**Privacy.** Only ``backend`` and the named numeric and status fields are used, and the whole
row only to find copies. A parsed JSON object with a prompt, message, body, payload, response,
header or key-like field, at any depth, refuses the whole log. So does a field name of more
than 128 characters or a text value of more than 512. Measurements such as ``prompt_tokens`` or
``token_count`` may hold only a number or null, and flags such as ``has_reasoning`` only a
boolean or null. Other key-like fields are refused whatever they hold. The recovered part of a
cut-off final line is checked in the same way. Fields with other names are not refused, and any
other line that is not a JSON object is counted as damaged without this check, so this is not
proof that a log holds no private text. Diagnostics hold line numbers and fixed text, never a
value or a field name.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import unicodedata
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from typing import Any, NamedTuple, cast

from swarmlab.contracts.harness_policy import loads_strict_json

from ._support_bounded import (
    check_json_shape,
    check_relative,
    is_finite,
    is_int,
    is_utf8,
    read_file,
    split_trusted,
)
from .artifacts import write_atomic
from .scrubber import find_leaks

type Record = dict[str, Any]

SCHEMA = "swarmlab.pool-concurrency-audit.v1"
REPORT_JSON = "pool_concurrency_report.json"
REPORT_MARKDOWN = "pool_concurrency_report.md"
LIMITS_JSON = "recommended_pool_limits.json"

MAX_BYTES = 256 * 1024 * 1024
MAX_LINES = 1_000_000
MAX_LINE_BYTES = 64 * 1024
MAX_TEXT = 512
MAX_JSON_DEPTH = 64
MAX_JSON_NODES = 8192
MAX_EDGES = 1024
MAX_SETTING = 10**9
MAX_BACKENDS = 256
MAX_INT = 10**18
MAX_TOKENS = 10**9
MAX_TS_S = 10**11  # Refuses milliseconds passed as seconds.
MAX_LATENCY_MS = 86_400_000
MAX_DAMAGED = Fraction(1, 100)

DEFAULT_EDGES = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024)
MAX_OSS_CAP = 1024
MAX_POOL_CAP = 256
THROTTLES = (429, 503, 529)
NOTES = (
    "Rates are associated with concurrency; this log cannot show the cause. It holds one "
    "router's requests, so other users of the same account are invisible, and a burst of "
    "429s can be a token-rate limit.",
    "ts is the end of a request, so a request runs from ts - latency_ms / 1000 to ts. If "
    "latency_ms includes time spent waiting for a slot, the rebuilt concurrency is too high.",
    "Levels are the rebuilt concurrency at the start of a request. They miss requests outside "
    "the log and load that joins later.",
    "On pool- and oss- rows, inflight includes the finishing request and should equal the rebuilt "
    "level at the end of a request. Rounding of latency_ms alone can make many rows differ. On "
    "all other rows it shows the pool's load and is not used. This is Sol's reading of the router source, which this tool cannot check.",
    "The scan stops at the first level that is or may be over the threshold. One failure among a "
    "few requests is enough, so no cap is not proof of overload. More requests at that level "
    "would settle it.",
    "Lost rows may be failures. They are tested at levels that reach the minimum count with them "
    "and at the levels that decide the cap. At other levels they can hide a failing rate.",
    "A few damaged rows can lower or remove a cap, so staying under 1% does not guarantee one. In "
    "synthetic logs of 12,000 successes in simultaneous waves, 5 damaged rows removed it at width "
    "20 and 1 did at width 100.",
    "A cap needs min_requests confirmed successes. Failures and requests whose level the router's "
    "own figures do not confirm do not count towards that.",
    "A provider held at its limit gives no evidence for a higher cap.",
    "Caps are empirical estimates, not guarantees. Requests in one burst are not independent, so "
    "a request count overstates the evidence.",
    "The margin is an extra step back. With margin 0 and a scan that did not stop, the cap "
    "is the highest level that passes the rule, before bounds, and leaves no buffer.",
    "Caps stop at 1024 for backends whose name starts with oss- and at 256 for all others, "
    "including an OSS backend logged under its bare name.",
    "Percentiles use the nearest rank. Token figures cover successful requests only. "
    "Prompt tokens include cache reads.",
)

_NAME = re.compile(r"(?!pool-\Z)[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_KNOWN = frozenset(
    {
        "ts",
        "backend",
        "id",
        "http",
        "paid_nusd",
        "latency_ms",
        "inflight",
        "limit",
        "reservation_nusd",
        "served_model",
        "provider_model",
        "rights_class",
        "provider_model_verified",
        "has_reasoning",
        "reasoning_chars",
        "routed_target",
        "prompt_tokens",
        "completion_tokens",
        "cache_read",
        "cache_write",
        "equiv_cost_usd",
        "provider",
        "request_id",
        "attempt_id",
        "run_id",
    }
)
_SECRET = re.compile("secret|passw|credential|authoriz|cookie|bearer|(key|keys|auth|token)$|^pwd$")
_BODY = re.compile(
    "prompt|message|response|completion|header|payload|reasoning|thinking|body|bodies"
)
_BODY_WORDS = frozenset(
    {
        "text",
        "content",
        "contents",
        "input",
        "inputs",
        "output",
        "outputs",
        "choices",
        "system",
        "raw",
    }
)
_BODY_ENDINGS = frozenset({"request", "data", "json", "query", "dump"})
_UNITS = frozenset(
    {
        "tokens",
        "chars",
        "ms",
        "bytes",
        "count",
        "usd",
        "nusd",
        "index",
        "size",
        "status",
        "second",
        "seconds",
        "min",
        "minute",
        "minutes",
        "ns",
        "time",
        "sec",
        "s",
        "us",
        "cached",
    }
)
# Exact names of numbers that the secret check would refuse because of the word "token".
_TOKEN_MEASURE = re.compile(
    "((prompt|completion|reasoning|input|output|cached|total)_)?token_count"
    "|time_to_first_token(_(ns|us|ms|s|sec|seconds))?"
)
# Dumps of the exchange. Only at the end of a name, so tool_call_id is not one.
_DUMP = re.compile(
    "(^|_)(conversations?|(chat|message|conversation)_history|transcript|(tool|function)_calls?"
    "|arguments?|args|kwargs|params|parameters)$"
)


class Refused(ValueError):
    """The log must not be analysed. The text is fixed and holds no data from the log."""


class _Damaged(ValueError):
    """One line is unusable. Strict mode refuses the log, otherwise the line is counted."""


@dataclass(frozen=True)
class Settings:
    """Everything that shapes the result. All of it is written to the report."""

    threshold: Fraction = Fraction(1, 20)
    min_requests: int = 100
    margin: int = 0
    min_cap: int = 1
    max_cap: int = MAX_OSS_CAP
    edges: tuple[int, ...] = DEFAULT_EDGES
    strict: bool = False

    def __post_init__(self) -> None:
        if not (type(self.threshold) is Fraction or is_finite(self.threshold)):
            raise ValueError("threshold must be a finite number")
        if not 0 <= self.threshold < 1:
            raise ValueError("threshold must be at least 0 and below 1")
        if not is_int(self.min_requests, 1, MAX_SETTING) or not is_int(self.margin, 0, MAX_SETTING):
            raise ValueError("invalid minimum count or margin")
        if not is_int(self.max_cap, 1, MAX_OSS_CAP) or not is_int(self.min_cap, 1, self.max_cap):
            raise ValueError("invalid cap bounds")
        if type(self.strict) is not bool:
            raise ValueError("strict must be a boolean")
        if len(self.edges) > MAX_EDGES or not all(is_int(e, 1, MAX_SETTING) for e in self.edges):
            raise ValueError("bucket edges must be positive and increasing")
        if not self.edges or self.edges[0] < 1 or list(self.edges) != sorted(set(self.edges)):
            raise ValueError("bucket edges must be positive and increasing")


class Call(NamedTuple):
    start: int  # microseconds, always before end
    end: int
    latency: int  # microseconds as logged, so it can be zero
    http: int
    prompt: int | None
    completion: int | None
    cache_read: int | None
    cache_write: int | None
    inflight: int | None
    limit: int | None


@dataclass
class _Log:
    calls: dict[str, list[Call]]
    # Rows whose status is not known to be 200 or an unjudged 4xx.
    lost: Counter[str] = field(default_factory=Counter[str])
    lost_anywhere: int = 0
    lines: int = 0
    corrupt: int = 0
    invalid: Counter[str] = field(default_factory=Counter[str])
    unattributed: int = 0
    truncated: bool = False
    duplicates: int = 0
    unknown: int = 0


# Reading


@lru_cache(maxsize=4096)
def _field_kind(name: str) -> str:
    """``plain``, ``private``, ``measure`` (a number about private content) or ``flag``."""
    if len(name) > 128:
        return "private"
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", unicodedata.normalize("NFKC", name))
    words = re.findall("[a-z]+", spaced.casefold())
    plain_name = "_".join(words)
    if _TOKEN_MEASURE.fullmatch(plain_name):
        return "measure"
    tokens = any(w.endswith("tokens") for w in words)
    if any(map(_SECRET.search, words)) or (tokens and {"access", "refresh"} & {*words}):
        return "private"
    if _DUMP.search(plain_name):
        return "measure"  # A bare number is a count, anything else is content.
    body = any(_BODY.search(w) or w in _BODY_WORDS for w in words)
    if not (body or tokens or (words and words[-1] in _BODY_ENDINGS)):
        return "plain"
    if words[0] == "has":
        return "flag"
    return "measure" if words[-1] in _UNITS else "private"


def _screen(row: Record, number: int) -> None:
    """Refuse private content anywhere in the row, then reject numbers out of range."""
    damaged = False
    stack: list[object] = [row]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            for name, value in cast(Record, node).items():
                kind = _field_kind(name)
                allowed = {"measure": (int, float), "flag": (bool,)}.get(kind, ())
                if kind != "plain" and not (allowed and (value is None or type(value) in allowed)):
                    raise Refused(f"line {number}: carries a private field")
                damaged |= not is_utf8(name)
                stack.append(value)
        elif isinstance(node, list):
            stack.extend(cast(list[object], node))
        elif isinstance(node, str):
            if len(node) > MAX_TEXT:
                raise Refused(f"line {number}: carries long text")
            damaged |= not is_utf8(node)
        elif isinstance(node, float):
            damaged |= not math.isfinite(node)
        elif isinstance(node, int):
            damaged |= abs(node) > MAX_INT
    if damaged:
        raise _Damaged


def _number(row: Record, name: str, limit: int) -> int | float:
    value: object = row.get(name)
    if type(value) not in (int, float) or not 0 <= cast(float, value) <= limit:
        raise _Damaged
    return cast(float, value)


def _count(row: Record, name: str) -> int | None:
    value: object = row.get(name)
    if value is None:
        return None
    if type(value) is not int or not 0 <= value <= MAX_TOKENS:
        raise _Damaged
    return value


def _call(row: Record) -> tuple[str, Call]:
    backend, http = _named(row), row.get("http")
    if backend is None:
        raise _Damaged
    if type(http) is not int or not 0 <= http <= 999:
        raise _Damaged
    end = round(_number(row, "ts", MAX_TS_S) * 1_000_000)
    latency = round(_number(row, "latency_ms", MAX_LATENCY_MS) * 1000)
    start = end - max(1, latency)
    names = ("prompt_tokens", "completion_tokens", "cache_read", "cache_write", "inflight", "limit")
    return backend, Call(start, end, latency, http, *(_count(row, name) for name in names))


def _decode(line: bytes) -> object:
    try:
        text = line.decode("utf-8")
        opened = text.count("[") + text.count("{")
        # The cheap counts bound both limits from above, so ordinary rows skip the scan.
        if opened > MAX_JSON_DEPTH or opened + text.count(",") >= MAX_JSON_NODES:
            check_json_shape(text, depth=MAX_JSON_DEPTH, nodes=MAX_JSON_NODES)
        return loads_strict_json(text)
    except (ValueError, RecursionError, OverflowError):
        raise _Damaged from None


def _object(value: object) -> Record:
    if not isinstance(value, dict):
        raise _Damaged
    return cast(Record, value)


def _named(row: Record) -> str | None:
    name = row.get("backend")
    return name if isinstance(name, str) and _NAME.fullmatch(name) else None


def _lose(log: _Log, row: Record, number: int) -> str | None:
    """Count a lost row unless it is known not to be a failure. Return its backend."""
    name, http = _named(row), row.get("http")
    if name is not None:
        _admit(log, name, number)
    if type(http) is not int or not (http == 200 or _is_client_error(http)):
        if name is None:
            log.lost_anywhere += 1
        else:
            log.lost[name] += 1
    return name


def _cut_off(line: bytes, number: int) -> Record:
    """The complete leading fields of a cut-off line, or nothing."""
    try:
        row = _object(_decode(line[: max(line.rfind(b","), 0)] + b"}"))
        _screen(row, number)
    except _Damaged:
        return {}
    return row


def _digest(row: Record) -> bytes:
    """Hash parsed content, so key order, spacing and ``2.0`` for ``2`` make no difference.

    This rewrites such numbers in ``row`` itself, at any depth.
    """
    stack: list[object] = [row]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            record = cast(Record, node)
            for key, value in record.items():
                if type(value) is float and value.is_integer():
                    record[key] = int(value)
            stack.extend(record.values())
        elif isinstance(node, list):
            values = cast(list[object], node)
            values[:] = [int(v) if type(v) is float and v.is_integer() else v for v in values]
            stack.extend(values)
    return hashlib.blake2b(json.dumps(row, sort_keys=True).encode(), digest_size=16).digest()


def _admit(log: _Log, backend: str, number: int) -> None:
    if backend not in log.calls:
        if find_leaks(backend):
            raise Refused(f"line {number}: backend looks like private data")
        if len(log.calls) == MAX_BACKENDS:
            raise Refused("the log names too many backends")
        log.calls[backend] = []


def _parse(data: bytes, settings: Settings) -> _Log:
    log = _Log(calls={})
    log.lines = data.count(b"\n") + (not data.endswith(b"\n") and data != b"")
    if log.lines > MAX_LINES:
        raise Refused("the log has too many lines")
    seen: set[bytes] = set()
    for number, line in enumerate(data.split(b"\n")[: log.lines], 1):
        if len(line) > MAX_LINE_BYTES:
            raise Refused(f"line {number}: too long")
        decoded, value = False, None
        try:
            value = _decode(line)
            decoded = True
            row = _object(value)
            _screen(row, number)
            backend, call = _call(row)
        except _Damaged:
            if settings.strict:
                raise Refused(f"line {number}: malformed") from None
            if decoded:
                name = _lose(log, cast(Record, value) if isinstance(value, dict) else {}, number)
                if name is None:
                    log.unattributed += 1
                else:
                    log.invalid[name] += 1
            elif number == log.lines and not data.endswith(b"\n"):
                log.truncated = True
                _lose(log, _cut_off(line, number), number)
            else:
                log.corrupt += 1
                log.lost_anywhere += 1
            continue
        if row.get("id") is not None or row.get("request_id") is not None:
            # A copied row would inflate concurrency. Without an ID, equal rows can be real.
            digest = _digest(row)
            if digest in seen:
                log.duplicates += 1
                continue
            seen.add(digest)
        _admit(log, backend, number)
        log.calls[backend].append(call)
        log.unknown += len(row.keys() - _KNOWN)
    return log


# Measuring


def concurrency_steps(intervals: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Return ``(time, level)`` steps. Each level holds until the next step.

    Every interval must start before it ends.
    """
    change: defaultdict[int, int] = defaultdict(int)
    for start, end in intervals:
        change[start] += 1
        change[end] -= 1
    steps: list[tuple[int, int]] = []
    level = 0
    for time in sorted(change):
        level += change[time]
        steps.append((time, level))
    return steps


def peak_levels(steps: list[tuple[int, int]], intervals: Sequence[tuple[int, int]]) -> list[int]:
    """Return the highest level during each interval."""
    peaks = [0] * len(intervals)
    times: list[int] = []  # Steps that no later step has reached yet, so levels fall.
    levels: list[int] = []
    done = 0
    for i in sorted(range(len(intervals)), key=lambda i: intervals[i][1]):
        while done < len(steps) and steps[done][0] < intervals[i][1]:
            time, level = steps[done]
            while levels and levels[-1] <= level:
                times.pop()
                levels.pop()
            times.append(time)
            levels.append(level)
            done += 1
        peaks[i] = levels[bisect_left(times, intervals[i][0])]
    return peaks


def _latency(calls: Sequence[Call]) -> Record:
    values = sorted(c.latency for c in calls)
    n = len(values)
    ranks = {f"p{p}": values[(p * n + 99) // 100 - 1] / 1000 if n else None for p in (50, 95, 99)}
    return {"requests": n, **ranks}


def _is_client_error(http: int) -> bool:
    return 400 <= http < 500 and http not in (408, 429)


def _is_failure(http: int) -> bool:
    return http != 200 and not _is_client_error(http)


def _over(errors: int, judged: int, threshold: Fraction) -> bool:
    return errors > threshold * judged


def _ratio(part: int, whole: int) -> float | None:
    return round(part / whole, 6) if whole else None


class _Seen(NamedTuple):
    """One call, and what the router's own figures say about its level."""

    call: Call
    lowest: int  # The level may be as low as this, when it is below the rebuilt one.
    missing: int  # Requests that the router counted and the log seems not to have.
    supports: int  # inflight where that applies, otherwise no bound.
    confirmed: bool


def _compare_with_router(
    calls: list[Call], steps: list[tuple[int, int]], gated: bool
) -> list[_Seen]:
    before = {time: level for (_, level), (time, _) in pairwise(steps)}
    limits: dict[int, int] = {}
    for c in calls:
        if c.limit is not None:
            limits[c.end] = min(c.limit, limits.get(c.end, c.limit))
    settled = {c.end for c in calls if c.limit is not None and not _is_failure(c.http)}
    ends = sorted(limits)
    for earlier, end in pairwise(ends):
        # A failure can lower the known limit but not raise it.
        if end not in settled:
            limits[end] = min(limits[end], limits[earlier])
    seen: list[_Seen] = []
    for c in calls:
        lowest = MAX_LINES if c.limit is None else c.limit
        if earlier := bisect_right(ends, c.start):
            lowest = min(lowest, limits[ends[earlier - 1]])
        gap, supports, confirmed = 0, MAX_LINES, c.limit is not None
        if gated:
            confirmed = confirmed and c.inflight is not None
            if c.inflight is not None:
                supports = c.inflight
                gap = c.inflight - before[c.end]
        if gap < 0:
            confirmed = False
            lowest = min(lowest, supports)
        seen.append(_Seen(c, lowest, max(gap, 0), supports, confirmed))
    return seen


STOP_REASONS = {
    "knee": "the failures that started here exceed the threshold even for the minimum count",
    "sparse_failures": "the failures that started here exceed the threshold, but in few requests",
    "misplaced_failures": "failures whose level the router contradicts may have run here",
    "lost_failures": "lost rows may be failures that ran here",
}


@dataclass
class _Decision:
    verdicts: dict[int, str]
    stop: Record | None = None
    level: int | None = None
    evidence: Record | None = None
    rejected: Record | None = None  # The highest level with enough support that lost rows veto.
    available: int = 0  # Confirmed successes that started below the stop.


def _decide(levels: Sequence[int], seen: list[_Seen], lost: int, settings: Settings) -> _Decision:
    """Apply the rule in the module docstring to exact levels, before any bounds."""
    minimum, threshold = settings.min_requests, settings.threshold
    began: Counter[int] = Counter()  # S + D
    certain: Counter[int] = Counter()  # G
    direct: Counter[int] = Counter()  # D
    change: Counter[int] = Counter()  # Where the range of a misplaced failure starts and ends.
    supporters: defaultdict[int, list[tuple[int, int]]] = defaultdict(list)
    out = _Decision(verdicts={})
    for level, (call, lowest, missing, supports, confirmed) in zip(levels, seen, strict=True):
        if _is_client_error(call.http):
            continue
        began[level] += 1
        if call.http != 200:
            direct[level] += 1
            change[max(min(lowest, level), 1)] += 1
            change[level] -= 1
            change[level + 1] += 1
            change[level + missing + 1] -= 1
        elif confirmed and level <= lowest:
            certain[level] += not missing
            supporters[min(level, supports)].append((level, call.start))
    started = set(levels)
    marks = {1} | started | change.keys()
    top = max(*started, *(mark - 1 for mark in change), 1)
    misplaced: dict[int, int] = {}
    vetoed: list[int] = []  # Levels where a request started and rule 5 fails.
    now = 0

    def counts(level: int, failures: int, compared_with: int) -> Record:
        return {
            "observed_requests": began[level],
            "certain_successes": certain[level],
            "direct_failures": direct[level],
            "misplaced_failures": misplaced[level],
            "possibly_lost_failures": lost,
            "failures_compared": failures,
            "compared_with": compared_with,
        }

    # The level after a mark stands for all levels up to the next mark, where nothing started.
    for level in sorted(marks | {mark + 1 for mark in marks}):
        now += change[level]
        misplaced[level] = now
        if level > top:
            break
        failures, judged = direct[level], certain[level] + direct[level]
        possible = failures + now + lost
        veto = _over(possible, certain[level] + possible, threshold)
        if veto and level in started:
            vetoed.append(level)
        code, total = None, judged
        if _over(failures, max(judged, minimum), threshold):
            code, total = "knee", max(judged, minimum)
        elif _over(failures, judged, threshold):
            code = "sparse_failures"
        elif _over(failures + now, judged + now, threshold):
            code, failures, total = "misplaced_failures", failures + now, judged + now
        elif veto and began[level] + now + lost >= minimum:
            code, failures, total = "lost_failures", possible, certain[level] + possible
        if code is None:
            enough = certain[level] >= minimum
            out.verdicts[level] = "within_threshold" if enough else "too_few_certain_successes"
            continue
        out.verdicts[level] = "over_threshold" if code == "knee" else "unresolved"
        if out.stop is None:
            out.stop = {
                "level": level,
                "code": code,
                "reason": STOP_REASONS[code],
                "minimum_sample": minimum,
                "padded_to_minimum": code == "knee" and judged < minimum,
                **counts(level, failures, total),
            }
    end = MAX_LINES + 1 if out.stop is None else out.stop["level"]
    out.available = sum(level < end for group in supporters.values() for level, _ in group)
    successes = 0
    used: set[int] = set()
    times: set[int] = set()
    for level in sorted(supporters, reverse=True):
        for origin, time in supporters[level]:
            if origin < end:
                successes += 1
                used.add(origin)
                times.add(time)
        if successes < minimum:
            continue
        first = bisect_left(vetoed, level)
        if first < len(vetoed) and vetoed[first] <= min(used):
            at = vetoed[first]
            possible = direct[at] + misplaced[at] + lost
            out.rejected = out.rejected or {
                "candidate_level": level,
                "supporting_successes": successes,
                "tested_level": at,
                "code": "lost_failures_at_candidate",
                "reason": "lost rows may be failures at a level that decides this candidate",
                **counts(at, possible, certain[at] + possible),
            }
            continue
        errors = sum(direct[u] for u in used)
        out.level = level
        out.evidence = {
            "lowest_level": min(used),
            "highest_level": max(used),
            "supporting_successes": successes,
            "rate_requests": errors + sum(certain[u] for u in used),
            "rate_errors": errors,
            "distinct_start_times": len(times),
        }
        break
    return out


def count_of(number: int, noun: str) -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def explain_comparison(record: Record) -> str:
    """Say what a stop or a rejected candidate compared, apart from what was observed."""
    failures, total = record["failures_compared"], record["compared_with"]
    text = f"{count_of(record['observed_requests'], 'judged request')} started there; "
    if record.get("padded_to_minimum"):
        verb = "is" if failures == 1 else "are"
        return text + f"{count_of(failures, 'failure')} {verb} too many even for {total} requests"
    noun = "possible failure" if failures > record["direct_failures"] else "failure"
    return text + f"{count_of(failures, noun)} of {total} counted"


def _bucket(levelled: list[tuple[int, Call]], decision: _Decision) -> Record:
    calls = [call for _, call in levelled]
    status = Counter(c.http for c in calls)
    client = sum(n for http, n in status.items() if _is_client_error(http))
    throttled = sum(status[http] for http in THROTTLES)
    judged = len(calls) - client
    errors = judged - status[200]
    inside = {level for level, _ in levelled}
    verdicts = {decision.verdicts.get(level, "too_few_certain_successes") for level in inside}
    order = ("over_threshold", "unresolved", "too_few_certain_successes", "within_threshold")
    return {
        "lowest": min(inside),
        "highest": max(inside),
        "requests": len(calls),
        "successes": status[200],
        **{f"http_{http}": status[http] for http in THROTTLES},
        "other_failures": errors - throttled,
        "client_errors": client,
        "judged": judged,
        "throttle_rate": _ratio(throttled, status[200] + throttled),
        "error_rate": _ratio(errors, judged),
        "success_latency_ms": _latency([c for c in calls if c.http == 200]),
        "worst_exact_level_verdict": min(verdicts, key=order.index),
    }


def _no_cap(d: _Decision, settings: Settings, damaged: bool, ceiling: int) -> str | None:
    if damaged:
        return "too many skipped lines may belong to this backend"
    if ceiling < settings.min_cap:
        return "the configured minimum is above the highest cap allowed for this backend"
    if d.level is not None:
        return (
            "the supported level is below the configured minimum"
            if d.level < settings.min_cap
            else None
        )
    if d.rejected or (d.stop and d.stop["code"] == "lost_failures"):
        return "lost rows may be failures that would change the result"
    if d.stop and d.stop["code"] == "knee":
        return "too few confirmed successes below the first established knee"
    if d.stop:
        return "too few confirmed successes below the first unresolved level"
    return "too few confirmed successes for a cap"


def _recommend(
    d: _Decision, peak: _Decision, lost: int, settings: Settings, damaged: bool, ceiling: int
) -> Record:
    reason = _no_cap(d, settings, damaged, ceiling)
    cap = bounded = None
    if reason is None and d.level is not None:
        cap = d.level - settings.margin
        if cap < settings.min_cap:
            cap, bounded = settings.min_cap, "min_cap"
        if cap > ceiling:
            cap, bounded = ceiling, "max_cap"
    stop = d.stop["level"] if d.stop else None
    knee = d.stop is not None and d.stop["code"] == "knee"
    return {
        "cap": cap,
        "reason": reason,
        "supported_level": d.level,
        "bounded_by": bounded,
        "highest_cap_allowed": ceiling,
        "knee_observed": knee,
        "knee_levels": [stop, stop] if knee else None,
        "unresolved_level": None if knee else stop,
        "first_stop": d.stop,
        "rejected_candidate": d.rejected,
        "confirmed_successes_needed": settings.min_requests,
        "confirmed_successes_below_stop": d.available,
        "deciding_evidence": d.evidence,
        "possibly_lost_failures": lost,
        "no_buffer": cap is not None and d.stop is None and cap == d.level,
        "peak_view_level": peak.level,
        "peak_view_disagrees": cap is not None and (peak.level is None or peak.level < cap),
    }


def _tokens(calls: list[Call], span_s: float, busy_s: float) -> Record:
    inconsistent = missing = prompt = completion = cached_prompt = cache_read = cache_rows = 0
    writes: list[int] = []
    for c in calls:
        if c.prompt is not None and c.cache_read is not None and c.cache_read > c.prompt:
            inconsistent += 1
        elif c.prompt is None or c.completion is None:
            missing += 1
        else:
            if c.cache_write is not None:
                writes.append(c.cache_write)
            prompt += c.prompt
            completion += c.completion
            if c.cache_read is not None:
                cache_rows += 1
                cached_prompt += c.prompt
                cache_read += c.cache_read
    used = len(calls) - missing - inconsistent

    def per_minute(tokens: int, seconds: float) -> float | None:
        return round(tokens * 60 / seconds, 1) if used and seconds >= 1 else None

    return {
        "requests_used": used,
        "requests_without_counts": missing,
        "requests_with_more_cache_reads_than_prompt": inconsistent,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "cache_read_tokens": cache_read if cache_rows else None,
        "cache_write_tokens": sum(writes) if writes else None,
        "cache_hit_requests_used": cache_rows,
        "cache_hit_ratio": _ratio(cache_read, cached_prompt),
        "tokens_per_minute_of_span": per_minute(prompt + completion, span_s),
        "tokens_per_minute_busy": per_minute(prompt + completion, busy_s),
        "completion_tokens_per_minute_busy": per_minute(completion, busy_s),
    }


def _router_count(calls: list[Call], steps: list[tuple[int, int]], gated: bool) -> Record:
    """Compare ``inflight`` with the rebuilt level just before each request ends."""
    before = {time: level for (_, level), (time, _) in pairwise(steps)}
    counted = [(c, c.inflight) for c in calls if gated and c.inflight is not None]
    gaps = sorted(inflight - before[c.end] for c, inflight in counted)
    limits = [c.limit for c in calls if c.limit is not None]
    n = len(gaps)
    return {
        "inflight_applies": gated,
        "inflight_disagrees": n > 0 and gaps[(n - 1) // 2] != 0,
        "requests_compared": n,
        "highest_inflight": max((inflight for _, inflight in counted), default=None),
        "difference_lowest": gaps[0] if n else None,
        "difference_median": gaps[(n - 1) // 2] if n else None,
        "difference_highest": gaps[-1] if n else None,
        "fraction_different": _ratio(n - gaps.count(0), n),
        "lowest_limit": min(limits, default=None),
        "highest_limit": max(limits, default=None),
        "requests_with_inflight_above_limit": sum(
            inflight > c.limit for c, inflight in counted if c.limit is not None
        ),
    }


def _limit_key(backend: str) -> str:
    return backend.removeprefix("pool-")


def _provider(backend: str, log: _Log, settings: Settings) -> Record:
    calls, invalid = log.calls[backend], log.invalid[backend]
    unusable = invalid + log.corrupt + log.unattributed
    # Failures are left out of the total, or an added failure could lift the veto.
    damaged = unusable > MAX_DAMAGED * (sum(c.http == 200 for c in calls) + unusable)
    intervals = [(c.start, c.end) for c in calls]
    steps = concurrency_steps(intervals)
    level_at = dict(steps)
    peak = max(level_at.values())
    busy = weighted = 0
    for (time, level), (after, _) in pairwise(steps):
        if level:
            busy += after - time
            weighted += level * (after - time)
    levels = [level_at[c.start] for c in calls]
    gated = backend.startswith(("pool-", "oss-"))
    seen = _compare_with_router(calls, steps, gated)
    lost_failures = log.lost[backend] + log.lost_anywhere
    decision = _decide(levels, seen, lost_failures, settings)
    peak_view = _decide(peak_levels(steps, intervals), seen, lost_failures, settings)
    grouped: defaultdict[int, list[tuple[int, Call]]] = defaultdict(list)
    for level, call in zip(levels, calls, strict=True):
        place = bisect_left(settings.edges, level)
        grouped[place].append((level, call))
    ceiling = min(settings.max_cap, MAX_OSS_CAP if backend.startswith("oss-") else MAX_POOL_CAP)
    span_s, busy_s = (steps[-1][0] - steps[0][0]) / 1e6, busy / 1e6
    successes = [c for c in calls if c.http == 200]
    return {
        "backend": backend,
        "limit_key": _limit_key(backend),
        "requests": len(calls),
        "invalid_rows": invalid,
        "span_seconds": round(span_s, 3),
        "busy_seconds": round(busy_s, 3),
        "peak_concurrency": peak,
        "mean_concurrency_busy": round(weighted / busy, 3),
        "requests_with_unconfirmed_level": sum(
            not s.confirmed or level > s.lowest for level, s in zip(levels, seen, strict=True)
        ),
        "router_count": _router_count(calls, steps, gated),
        "success_latency_ms": _latency(successes),
        "all_latency_ms": _latency(calls),
        "tokens": _tokens(successes, span_s, busy_s),
        "buckets": [_bucket(grouped[e], decision) for e in sorted(grouped)],
        "recommendation": _recommend(
            decision, peak_view, lost_failures, settings, damaged, ceiling
        ),
    }


def audit(data: bytes, settings: Settings) -> Record:
    """Analyse the raw log and return the report. Raise :class:`Refused` on unsafe input."""
    if len(data) > MAX_BYTES:
        raise Refused("the log is too large")
    log = _parse(data, settings)
    providers = [_provider(b, log, settings) for b in sorted(log.calls) if log.calls[b]]
    caps = {p["backend"]: p["recommendation"] for p in providers}
    limits: dict[str, int] = {}
    omitted: list[Record] = []
    users = Counter(map(_limit_key, log.calls))
    for backend in sorted(log.calls):
        key = _limit_key(backend)
        result = caps.get(backend)
        if users[key] > 1:
            reason = "another backend in the log has the same limit key"
        elif result is None:
            reason = "no usable requests in the log"
        elif result["cap"] is None:
            reason = result["reason"]
        else:
            limits[key] = result["cap"]
            continue
        omitted.append({"backend": backend, "limit_key": key, "reason": reason})
    return {
        "schema": SCHEMA,
        "input": {
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
            "lines": log.lines,
            "requests_used": sum(map(len, log.calls.values())),
            "corrupt_lines": log.corrupt,
            "invalid_rows": log.invalid.total() + log.unattributed,
            "invalid_rows_without_backend": log.unattributed,
            "truncated_last_line": log.truncated,
            "duplicate_rows": log.duplicates,
            "unknown_fields": log.unknown,
        },
        "settings": {
            "ts_marks": "end",
            "buckets_use": "rebuilt concurrency at request start",
            "threshold": str(settings.threshold),
            "min_requests": settings.min_requests,
            "margin": settings.margin,
            "min_cap": settings.min_cap,
            "max_cap": settings.max_cap,
            "bucket_edges": list(settings.edges),
            "strict": settings.strict,
            "max_skipped_fraction": str(MAX_DAMAGED),
        },
        "providers": providers,
        "recommended_pool_limits": limits,
        "omitted_from_limits": omitted,
        "notes": list(NOTES),
    }


# Output


def render_json(value: object) -> str:
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _cell(value: object) -> str:
    return "n/a" if value is None else str(value)


def _table(header: Sequence[str], rows: Sequence[Sequence[object]]) -> list[str]:
    lines = [header, ["---"] * len(header), *rows]
    return ["| " + " | ".join(map(_cell, line)) + " |" for line in lines]


def render_markdown(report: Record) -> str:
    """Render the report. Backend names match ``_NAME``, so a code span cannot be escaped."""
    lines = ["# Pool concurrency audit", "", *(f"- {note}" for note in report["notes"]), ""]
    for title in ("input", "settings"):
        values = [*report[title].items()]
        lines += [f"## {title.capitalize()}", "", *_table(("Name", "Value"), values), ""]
    for p in report["providers"]:
        r, t = p["recommendation"], p["tokens"]
        c = p["router_count"]
        e: Record = r["deciding_evidence"] or {}
        stop: Record = r["first_stop"] or {}
        rejected: Record = r["rejected_candidate"] or {}
        latency, everything = p["success_latency_ms"], p["all_latency_ms"]
        summary: list[tuple[str, object]] = [
            ("Recommended cap", r["cap"]),
            ("Reason for no cap", r["reason"]),
            ("Level supported by the data", r["supported_level"]),
            ("Cap bounded by", r["bounded_by"]),
            ("Highest cap allowed", r["highest_cap_allowed"]),
            ("First established knee", r["knee_levels"] and r["knee_levels"][0]),
            ("First unresolved level, not passed", r["unresolved_level"]),
            ("Why the scan stopped there", stop.get("reason")),
            ("Stop: reason code", stop.get("code")),
            ("Stop: judged requests that started there", stop.get("observed_requests")),
            ("Stop: certain successes", stop.get("certain_successes")),
            ("Stop: failures that started there", stop.get("direct_failures")),
            ("Stop: failures that may have run there", stop.get("misplaced_failures")),
            ("Stop: lost rows that may be failures", stop.get("possibly_lost_failures")),
            ("Stop: comparison", explain_comparison(stop) if stop else None),
            ("Candidate rejected because of lost rows", rejected.get("candidate_level")),
            ("Rejected candidate: supporting successes", rejected.get("supporting_successes")),
            ("Rejected candidate: tested level", rejected.get("tested_level")),
            ("Rejected candidate: certain successes there", rejected.get("certain_successes")),
            ("Rejected candidate: reason code", rejected.get("code")),
            ("Rejected candidate: comparison", explain_comparison(rejected) if rejected else None),
            ("Confirmed successes needed for a cap", r["confirmed_successes_needed"]),
            ("Confirmed successes below the stop", r["confirmed_successes_below_stop"]),
            ("Confirmed successes that support the level", e.get("supporting_successes")),
            ("Requests in the error rate at those levels", e.get("rate_requests") or None),
            ("Errors at those levels", e.get("rate_errors") if e.get("rate_requests") else None),
            ("Different start times of the supporting successes", e.get("distinct_start_times")),
            ("Lowest level of the supporting successes", e.get("lowest_level")),
            ("Highest level of the supporting successes", e.get("highest_level")),
            ("Lost rows that may be failures", r["possibly_lost_failures"]),
            ("Cap leaves no buffer", "yes" if r["no_buffer"] else "no"),
            ("Level supported when judged by peak load", r["peak_view_level"]),
            ("Peak view disagrees with the cap", "yes" if r["peak_view_disagrees"] else "no"),
            ("Requests", p["requests"]),
            ("Invalid rows left out", p["invalid_rows"]),
            ("Peak rebuilt concurrency", p["peak_concurrency"]),
            ("Requests with an unconfirmed level", p["requests_with_unconfirmed_level"]),
            ("Lowest limit in the log", c["lowest_limit"]),
            ("Highest limit in the log", c["highest_limit"]),
            ("inflight applies to this backend", "yes" if c["inflight_applies"] else "no"),
            ("Highest inflight", c["highest_inflight"]),
            ("Requests with inflight above the limit", c["requests_with_inflight_above_limit"]),
            ("Requests with inflight to compare", c["requests_compared"]),
            ("inflight minus rebuilt, lowest", c["difference_lowest"]),
            ("inflight minus rebuilt, median", c["difference_median"]),
            ("inflight minus rebuilt, highest", c["difference_highest"]),
            ("Fraction with inflight different from rebuilt", c["fraction_different"]),
            (
                "Median differs: log incomplete, waiting in latency_ms, or rounding",
                "yes" if c["inflight_disagrees"] else "no",
            ),
            ("Mean concurrency while busy", p["mean_concurrency_busy"]),
            ("Seconds from first start to last end", p["span_seconds"]),
            ("Seconds with a request in flight", p["busy_seconds"]),
            *((f"Success latency {q} (ms)", latency[q]) for q in ("p50", "p95", "p99")),
            *((f"All requests latency {q} (ms)", everything[q]) for q in ("p50", "p95", "p99")),
            ("Successes with token counts", t["requests_used"]),
            ("Successes without token counts", t["requests_without_counts"]),
            (
                "Successes with more cache reads than prompt tokens (left out)",
                t["requests_with_more_cache_reads_than_prompt"],
            ),
            ("Cache-write tokens", t["cache_write_tokens"]),
            ("Cache-hit ratio", t["cache_hit_ratio"]),
            ("Successes used for the cache-hit ratio", t["cache_hit_requests_used"]),
            ("Tokens per minute, whole span", t["tokens_per_minute_of_span"]),
            ("Tokens per minute, busy time", t["tokens_per_minute_busy"]),
            ("Completion tokens per minute, busy time", t["completion_tokens_per_minute_busy"]),
        ]
        header = "Levels|Requests|200|429|503|529|Other failures|Client errors|Throttle rate"
        header += "|Error rate|p50 ms|p95 ms|p99 ms|Worst verdict at one exact level"
        buckets = [
            (
                f"{b['lowest']} to {b['highest']}",
                *(b[k] for k in ("requests", "successes", "http_429", "http_503", "http_529")),
                *(b[k] for k in ("other_failures", "client_errors", "throttle_rate", "error_rate")),
                *(b["success_latency_ms"][q] for q in ("p50", "p95", "p99")),
                b["worst_exact_level_verdict"].replace("_", " "),
            )
            for b in p["buckets"]
        ]
        lines += [f"## Backend `{p['backend']}`", "", *_table(("Name", "Value"), summary), ""]
        lines += [*_table(header.split("|"), buckets), ""]
    lines += ["## Recommended pool limits", ""]
    limits = [(f"`{k}`", v) for k, v in sorted(report["recommended_pool_limits"].items())]
    lines += _table(("Limit key", "Cap"), limits) if limits else ["None."]
    lines.append("")
    for row in report["omitted_from_limits"]:
        lines.append(f"- `{row['backend']}` is left out: {row['reason']}.")
    return "\n".join(lines).rstrip("\n") + "\n"


def read_log(path: Path) -> bytes:
    """Read a bounded regular file. Refuse symlinks, ``..`` and special files."""
    if path.name in ("", ".", ".."):
        raise ValueError("invalid log path")
    root, relative = split_trusted(path)
    return read_file(root, relative, MAX_BYTES)


def publish(directory: Path, report: Record) -> list[str]:
    """Write new files and return their names. A different existing file is an error.

    All three paths are checked before the first write. The set is still not one
    transaction: a crash or a race can leave the reports without the limits file, which is
    written last. Running again with the same input completes the set.
    """
    files = {REPORT_JSON: render_json(report), REPORT_MARKDOWN: render_markdown(report)}
    if report["recommended_pool_limits"]:
        files[LIMITS_JSON] = render_json(report["recommended_pool_limits"])
    root, relative = split_trusted(directory)
    check_relative(relative / REPORT_JSON)
    for name in (REPORT_JSON, REPORT_MARKDOWN, LIMITS_JSON):
        if os.path.lexists(root / relative / name):
            data = files.get(name, "").encode("utf-8")
            if name not in files or read_file(root, relative / name, len(data)) != data:
                raise ValueError("a different file is already there")
    for name, text in files.items():
        write_atomic(root, relative / name, text.encode("utf-8"), immutable=True)
    return list(files)
