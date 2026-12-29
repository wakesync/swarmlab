"""Match the three trained ablation arms on problem family, row count and token total.

Input is the row shape ``swarmlab.rlvr.distill.build_ablation`` reads: SFT rows whose
fields sit at the top level or under ``metadata``, with ``token_count`` measured by the
student tokenizer over the full chat template. The Gym sweep can supply this count;
matching does not retokenize the rows.

Rules:

1. A row is eligible only if ``classify_data_rights`` says GREEN both as written and after
   its provenance is recomputed from the trusted router events. Other rows are rejected
   and counted under the first reason that applies. A request named by two rows has no
   clear owner, so both are rejected, as ``enrich_corpus`` does. Missing values are never
   filled in, and Witness results other than the ``witness_verified`` label are not read.
   Held-out rows must pass the same rights, event and shape checks, or nothing is matched.
   ``split`` may be absent. If present it must be ``train``.
2. Two separate groupings keep rows apart. Both cover every input row, whatever its fate.
   The firewall grouping is broad and decides what held-out data reaches. Rows join if
   they share an attempt, root, parent, ancestor, episode, request, record, receipt or
   split key, or any reply text, wherever a row states it and whatever its reasoning. They
   also join if one row holds every tool call of a chat field of the other, in any order or
   place, or if they share one solution edit. A group that reaches a held-out row or scope
   supplies nothing. So one common short reply that held-out data also uses rejects every
   row with that reply. No reply is exempt, because a copy of it could not be told apart.
   The report counts such rows.
   A solution edit is a path with its old and new text, a path with its full content, or one
   file's part of a patch. Tool names do not matter. A patch needs paired file headers and
   a hunk with a changed line, or a patch envelope, unless its field or tool is named for
   patches. Other calls, such as reading or listing files, may be shared, because most
   trajectories share some.
   Edits are looked for in one set of strings per assistant message, plus the row's own
   ``patch_diff``. It holds every string of the message and whatever they decode to, again
   and again: JSON values anywhere in a text, and the bodies of code fences. The strings of
   one object or list are also joined in the order written, and an object's in key order,
   because the output is written that way. Prompts and tool results are not read, but what
   the assistant repeats from them counts. So quoting a patch, or a structured observation
   with a path and its content, is an edit and can tie rows that only looked at one file.
   A row that needs more decoding than a fixed limit is rejected as ``decode_limit``, and
   rows linked to it as ``decode_limit_link``. Neither counts as reached by held-out data.
   If such a row is itself linked to held-out data, nothing is matched.
   Every edit counts, including setup such as an empty ``__init__.py`` and edits that
   failed, because the only sign of either is an untrusted tool result. If all arms make
   one such edit, their rows are tied together and the family may become infeasible. The
   report counts rows tied by edits apart from rows tied by answers.
   Not recognised: shell edits without a patch, one change written as two kinds of edit,
   the same code quoted in different prose, patches in other encodings such as shell or
   Python string escapes, and a patch split over two calls or in another order.
   The arm grouping keeps trained rows independent. It joins the same identifiers, and
   replies as ``build_ablation`` reads them: the same answer without separate reasoning.
   A row that cannot be merged with its ``metadata`` joins by each reading of its chats.
   The output uses at most one row of each group, and each arm can only offer its first
   row of a group. A group with more than one family supplies nothing.
   Held-out scopes are the ones ``validate_splits`` compares, plus the family together with
   its pack. A row whose ``split`` says held-out also holds out its task, family and
   content, and its repo or harness if the label names one. ``never_train`` and validation
   labels only hold out linked rows, because ``corpus_bridge`` splits by lineage, not task.
3. Two arms never share an answer, ignoring case, whitespace and reasoning, or a solution
   edit. Groups linked by either form a block, and one arm at most draws on each block.
   One arm may repeat one if the reasoning differs. Edits also link through rejected rows.
   This is stricter than ``build_ablation``, which accepts one answer in two arms when both
   rows show separate reasoning. Rows of a block that joins two families and two arms are
   rejected.
   ``allow_convergent`` relaxes this: two arms may give one answer or edit if every turn of
   both rows has reasoning, their turn counts match and no reasoning is common. A task with
   one obvious fix needs this, because its rows form a single block. ``build_ablation`` asks
   the same of equal answers. Here it also covers unwrapped answers and edits, so a copied
   trace cannot pass by rewording the text around its patch.
   The arm grouping of rule 2 and the held-out firewall are unchanged.
4. Every arm gets the same number of rows from each family. Families are compared together
   with their pack. A family that cannot serve all arms makes the match infeasible unless
   the caller allows dropping it. So does a family whose rows spell ``problem_family`` in
   two ways, because ``build_ablation`` compares the names as written.
5. Token spread is ``(max - min) / max`` over the three arm totals. It is checked on the
   serialized output.
6. The unverified and verified arms must come from one ``served_model``. Mixed pools are
   refused, because picking a teacher here would be a hidden choice.

The unverified arm is meant to be unfiltered, but ``build_ablation`` only accepts rows there
labelled ``witness_verified: false``. If passing rows of that arm are labelled true upstream,
they are rejected here and the arm is biased towards failures. The report counts them.

Row counts are decided exactly for these blocks. The token search is a bounded local
search, so an infeasible token result means no match was found, not that none exists.
"""

import hashlib
import json
import math
import posixpath
import re
import shutil
import sys
import tempfile
from array import array
from bisect import bisect_left
from collections import Counter
from collections.abc import Hashable, Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from fractions import Fraction
from itertools import chain, combinations, product
from pathlib import Path
from typing import Any, Final, NamedTuple, TypeGuard, cast

from swarmlab.contracts.atomic import atomic_place_new
from swarmlab.harness._secret_guard import REDACTED, detect_in_object, refuse_symlinks_in_path
from swarmlab.rlvr._bounded import (
    fsync_dir_nofollow,
    open_bounded_regular_stream,
    write_new_file_nofollow,
)
from swarmlab.rlvr.distill import (
    DataRightsLane,
    Row,
    canonical_problem_id,
    classify_data_rights,
    enrich_provenance_from_router_events,
    validate_splits,
)

ARM_FILES: Final[dict[str, str]] = {
    "openfrontier": "openfrontier.jsonl",
    "unverified_matched": "unverified.jsonl",
    "swarmlab_verified": "sft_train.jsonl",
}
HELD_OUT_FILES: Final = ("held_out_repo.jsonl", "held_out_harness.jsonl")
REPORT_FILE: Final = "match_report.json"
DEFAULT_TOLERANCE: Final = Fraction(1, 50)
DEFAULT_MAX_STEPS: Final = 2_000
MAX_FILE_BYTES: Final = 1024**3
MAX_LINE_BYTES: Final = 2 * 1024**2
MAX_ROWS: Final = 50_000
MAX_EVENTS: Final = 1_000_000
MAX_ROW_TOKENS: Final = 10_000_000
MAX_ROWS_PER_FAMILY: Final = 64

_ARMS: Final = tuple(ARM_FILES)
_LINEAGE = ("root_attempt_id", "attempt_id", "parent_attempt_id", "episode_id")
_OTHER_IDS = ("record_id", "receipt_id", "split_key")
_PROBLEM_KEYS = ("pack_id", "pack", "problem_id", "task_id")
_CHATS = ("messages", "prompt", "chosen", "rejected")
_EDIT_FIELDS = {"edit_file": ("path", "old_text", "new_text"), "write_file": ("path", "content")}
_PATCH_FIELDS = ("patch_diff", "patch", "diff")
_ARGUMENT_KEYS = ("arguments", "args", "input", "parameters")
_PATCH_TOOL = re.compile(r"(?<!dis)patch")
_FENCE = re.compile(r"([ \t]*)(`{3,}|~{3,})([^`]*)")
_JSON_OPEN = re.compile(r'\{\s*"|\[\s*[^\s\]]')
_JSON_QUOTE = re.compile(r'(?<!\\)"')
_HUNK = re.compile(r"@@ -(\d{1,9})(?:,(\d{1,9}))? \+(\d{1,9})(?:,(\d{1,9}))? @@", re.ASCII)
_ENVELOPE_FILE = re.compile(r"\*\*\* (Add|Update|Delete) File: (.+)")
_PATCH_LINE = re.compile(r"^(?:[-+]|@@ |diff |\*\*\* )", re.MULTILINE)
_CONTEXT_ROLES = frozenset({"user", "system", "developer", "tool", "function"})
_VALIDATION_SPLITS = frozenset({"val", "validation"})
_REPO_PREFIX = re.compile(
    r"^(?:git@github\.com:|(?:ssh://git@|https?://)?(?:www\.)?github\.com/)", re.ASCII
)
# Work limits for one search step.
_MAX_MOVES = 50_000
_MAX_PAIR_STARTS = 5_000
_MAX_CONFLICT_SKIPS = 16
_MAX_COMMON_TOTALS = 1_000
# Pair searches are the slow steps, so one search gets a fixed number of them.
_MAX_PAIR_ROUNDS = 50
# Work limit for comparing sets of tool calls. Past it the input is refused.
_MAX_CALL_CHECKS = 100_000_000
# Decoding limits for one row. A row that passes either one is rejected and counted.
_MAX_DECODE_DEPTH = 20
_MAX_DECODED_CHARS = 16 * 1024**2
_UNREAD: Final = "decode_limit"
_UNREAD_LINK: Final = "decode_limit_link"
_LABELLED_VERIFIED = "unverified_row_labelled_verified"


class InfeasibleMatchError(ValueError):
    """No output meets the constraints. ``report`` holds the numbers that were reached."""

    def __init__(self, reason: str, report: Row) -> None:
        self.report: Row = {**report, "status": "infeasible", "reason": reason}
        super().__init__(f"infeasible match: {reason}")


@dataclass(frozen=True)
class MatchResult:
    arms: dict[str, list[Row]]
    report: Row


# --- Row reading -----------------------------------------------------------------------


def _json(obj: object, *, ensure_ascii: bool = False) -> str:
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=ensure_ascii
    )


def _digest(obj: object) -> str:
    # ASCII escapes, so a row holding a lone surrogate can still be ordered and counted.
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _digest_rows(rows: Iterable[Row]) -> str:
    """Hash a set of rows without regard to their order."""
    return _digest(sorted(map(_digest, rows)))


def _encode_rows(rows: Iterable[Row]) -> bytes:
    return "".join(_json(row) + "\n" for row in rows).encode()


def _present(value: object) -> bool:
    """Apply the test ``distill`` uses for a usable identifier."""
    return (
        isinstance(value, str)
        and value.strip().lower() not in ("", "unknown", "null", "none", "n/a")
        and not value.strip().lower().startswith("tier:")
    )


def _concrete(value: object) -> bool:
    """Also refuse redacted values, which cannot be told apart."""
    return _present(value) and "[REDACTED" not in cast(str, value)


def _key(value: object) -> str:
    return str(value).strip().casefold()


def _fold(text: str) -> str:
    """Ignore case and whitespace, as ``distill`` does. Folded texts are compared for equality."""
    return " ".join(text.casefold().split())


def _parts(row: Row) -> list[Row]:
    meta: object = row.get("metadata")
    return [row, cast(Row, meta)] if isinstance(meta, dict) else [row]


def _data(row: Row) -> Row:
    """Merge ``metadata`` into the row, refusing contradictions as ``distill`` does."""
    meta: object = row.get("metadata", {})
    if not isinstance(meta, dict):
        raise ValueError("metadata must be an object")
    fields = cast(Row, meta)
    if any(k in row and _json(row[k]) != _json(v) for k, v in fields.items()):
        raise ValueError("conflicting metadata")
    return {**fields, **row}


def _request_ids(data: Row) -> list[str] | None:
    """Return the requests a row names, or None if the fields are unusable."""
    single, listed = data.get("request_id"), data.get("request_ids")
    if listed is None:
        listed = [] if single is None else [single]
    elif not isinstance(listed, list) or not listed:
        return None
    named = cast(list[object], listed)
    if not all(map(_concrete, named)) or (single is not None and single not in named):
        return None
    ids = [_key(r) for r in named]
    return ids if len(set(ids)) == len(ids) else None


def _id_links(row: Row) -> set[tuple[str, str]]:
    """Return every usable identifier, even from a row that is otherwise malformed."""
    links: set[tuple[str, str]] = set()
    for part in _parts(row):
        ancestors: object = part.get("lineage_attempt_ids")
        # ``corpus_bridge`` uses the lowest attempt ID of a lineage as its split key.
        attempts = [part.get(k) for k in (*_LINEAGE, "split_key")]
        attempts += cast(list[object], ancestors) if isinstance(ancestors, list) else [ancestors]
        links |= {("attempt", _key(a)) for a in attempts if _concrete(a)}
        links |= {(k, _key(part[k])) for k in ("record_id", "receipt_id") if _concrete(part.get(k))}
        listed: object = part.get("request_ids")
        requests = cast(list[object], listed) if isinstance(listed, list) else [listed]
        links |= {("request", _key(r)) for r in (part.get("request_id"), *requests) if _concrete(r)}
    return links


@dataclass(frozen=True)
class _Speech:
    """What ``build_ablation`` compares: the answers of a row and its reasoning."""

    answers: frozenset[str]
    thoughts: tuple[str, ...]

    @property
    def reasoned(self) -> bool:
        return all(self.thoughts)


def _content_text(message: Row) -> str:
    content: object = message.get("content")
    if isinstance(content, list):
        texts = [cast(Row, p).get("text") for p in cast(list[object], content) if type(p) is dict]
        content = " ".join(t for t in texts if isinstance(t, str))
    return content if isinstance(content, str) else ""


def _answer(message: Row) -> str:
    return _fold(_content_text(message))


def _tool_calls(message: Row) -> list[Row]:
    """Return the named calls without their IDs, which differ between copies."""
    found: object = message.get("tool_calls")
    calls: list[Row] = []
    for call in cast(list[object], found) if isinstance(found, list) else []:
        if not isinstance(call, dict):
            continue
        raw = cast(Row, call)
        named: object = raw.get("function") if "function" in raw else raw
        if isinstance(named, dict) and _present(cast(Row, named).get("name")):
            calls.append({k: v for k, v in raw.items() if k != "id"})
    return calls


def _assistant_turns(part: Row) -> list[Row]:
    """Return what ``distill`` reads as assistant turns, skipping unreadable messages."""
    return [
        cast(Row, message)
        for key in _CHATS
        if isinstance(messages := part.get(key), list)
        for message in cast(list[object], messages)
        if isinstance(message, dict) and cast(Row, message).get("role") == "assistant"
    ]


def _answers(turns: Sequence[Row]) -> set[str]:
    """Return the texts ``distill`` hashes: the answers, or all calls if there are none."""
    if texts := {_answer(m) for m in turns} - {""}:
        return texts
    calls = [call for m in turns for call in _tool_calls(m)]
    return {_json(["tool_calls", calls])} if calls else set()


def _thoughts(turns: Sequence[Row]) -> tuple[str, ...]:
    reasoning = [m.get("reasoning_content") for m in turns]
    return tuple(_fold(r) if isinstance(r, str) else "" for r in reasoning)


def _speech(data: Row) -> _Speech:
    """Read a complete conversation, or raise if any part of it is unusable."""
    if not isinstance(data.get("messages"), list) or not data["messages"]:
        raise ValueError("expected messages")
    for key in _CHATS:
        messages: object = data.get(key)
        if isinstance(messages, list) and not all(
            isinstance(m, dict) for m in cast(list[object], messages)
        ):
            raise ValueError("expected message objects")
    turns = _assistant_turns(data)
    if not turns or not all(_answer(m) or _tool_calls(m) for m in turns):
        raise ValueError("empty assistant turn")
    return _Speech(frozenset(map(_digest, _answers(turns))), _thoughts(turns))


def _replies(messages: object, key: str) -> list[Row]:
    """Return everything in a chat field that is not plainly context."""
    found: list[Row] = []
    for item in cast(list[object], messages) if isinstance(messages, list) else [messages]:
        if isinstance(item, str) and key != "prompt":
            found.append({"content": item})
        elif isinstance(item, dict) and _key(cast(Row, item).get("role")) not in _CONTEXT_ROLES:
            found.append(cast(Row, item))
    return found


def _views(row: Row, *, exact: bool) -> tuple[list[list[Row]], list[list[Row]]]:
    """Read each chat field of each part, and the whole row in every way it can be merged.

    A field held by both parts gives two choices, so there are at most 16 merges. With
    ``exact`` only the messages ``distill`` counts are read, so its reading is a merge.
    """
    fields: list[list[list[Row]]] = []
    for key in _CHATS:
        found = [part[key] for part in _parts(row) if key in part]
        fields.append(
            [_assistant_turns({key: v}) if exact else _replies(v, key) for v in found] or [[]]
        )
    return list(chain(*fields)), [list(chain(*choice)) for choice in product(*fields)]


def _arguments(call: Row) -> tuple[str, object, Row]:
    """Return a call's name, its arguments decoded if they are JSON text, and the rest."""
    body = cast(Row, call["function"]) if "function" in call else call
    held = next((key for key in _ARGUMENT_KEYS if key in body), "arguments")
    given: object = body.get(held)
    with suppress(ValueError, RecursionError):
        while isinstance(given, str):
            given = json.loads(given, parse_float=_finite, parse_constant=_finite)
    rest = {k: v for k, v in body.items() if k not in ("id", "type", "name", held)}
    return _key(body["name"]), given, rest


def _lines(text: str) -> str:
    """Drop differences that do not change code: line endings and trailing whitespace."""
    return "\n".join(line.rstrip() for line in text.splitlines()).strip("\n")


def _where(path: str) -> str:
    return posixpath.normpath(path.strip().replace("\\", "/")).removeprefix("/work/repo/")


def _starts_file(lines: Sequence[str], at: int) -> bool:
    """Tell whether paired file headers and a hunk start here."""
    marks = ("--- ", "+++ ", "@@")
    return len(lines) - at >= 3 and all(lines[at + n].startswith(m) for n, m in enumerate(marks))


def _read_hunk(lines: Sequence[str], at: int) -> tuple[list[object], int]:
    """Read one hunk and return it with the line after it.

    The counts in its header tell where it ends, so that text after it is left out.
    """
    counts = _HUNK.match(lines[at])
    numbers = [int(n or 1) for n in counts.groups()] if counts else []
    old, new = (numbers[1], numbers[3]) if numbers else (len(lines), len(lines))
    body: list[str] = []
    at += 1
    while at < len(lines) and lines[at][:1] in ("", " ", "+", "-", "\\"):
        mark = lines[at][:1]
        if mark != "\\":
            if (old <= 0 and new <= 0) or _starts_file(lines, at):
                break
            old -= mark != "+"
            new -= mark != "-"
            body.append(lines[at])
        at += 1
    while body and not body[-1]:
        body.pop()
    return [numbers, body], at


def _patches(text: str) -> list[object]:
    """Return each file's part of every complete patch in a text, whatever surrounds it."""
    if "@@" not in text and "*** Begin Patch" not in text:
        return []
    lines = _lines(text).split("\n")
    last_end = max((n for n, line in enumerate(lines) if line == "*** End Patch"), default=-1)
    found: list[object] = []
    at = 0
    while at < len(lines):
        if _starts_file(lines, at):
            old, new = (line[4:].split("\t")[0].strip() for line in lines[at : at + 2])
            at += 2
            hunks: list[object] = []
            changed = False
            while at < len(lines) and lines[at].startswith("@@"):
                start = at + 1
                hunk, at = _read_hunk(lines, at)
                hunks.append(hunk)
                changed = changed or any(line[:1] in ("+", "-") for line in lines[start:at])
            names = [_where(old.removeprefix("a/")), _where(new.removeprefix("b/"))]
            if changed:
                found.append(["patch", names, hunks])
        elif lines[at] == "*** Begin Patch" and at < last_end:
            section: list[str] | None = None
            while lines[at] != "*** End Patch":
                if header := _ENVELOPE_FILE.fullmatch(lines[at]):
                    section = []
                    found.append(["envelope", header[1], _where(header[2]), section])
                elif section is not None:
                    section.append(lines[at])
                at += 1
        else:
            at += 1
    return found


def _loose_patch(text: str) -> list[object]:
    """Read a patch without complete headers, from a field or tool named for patches."""
    if _patches(text) or not _PATCH_LINE.search(text):
        return []
    kept = [line for line in _lines(text).split("\n") if not re.match(r"index \w+\.\.", line)]
    return [["patch", "\n".join(re.sub(r"^(@@ .*? @@).*", r"\1", line) for line in kept)]]


def _keep_pairs(pairs: list[tuple[str, object]]) -> object:
    """Build an object. If keys repeat, keep every value, so that none can hide another."""
    whole = dict(pairs)
    if len(whole) == len(pairs):
        return whole
    return [whole, dict(reversed(pairs)), [value for _, value in pairs]]


def _number(token: str) -> float | str:
    value = float(token)
    return value if math.isfinite(value) else token


def _integer(token: str) -> int | str:
    return int(token) if len(token) < 1_000 else token


_DECODER = json.JSONDecoder(
    object_pairs_hook=_keep_pairs,
    parse_float=_number,
    parse_int=_integer,
    parse_constant=str,
    strict=False,
)


def _joined(parts: Sequence[object]) -> list[str]:
    """Join the strings among the parts as written, and as lines."""
    texts = [part for part in parts if isinstance(part, str)]
    if len(texts) < 2:
        return []
    lines = "".join(text if text.endswith("\n") else text + "\n" for text in texts)
    return ["".join(texts), lines]


def _is_container(
    value: object,
) -> TypeGuard[dict[object, object] | list[object] | tuple[object, ...]]:
    return isinstance(value, dict | list | tuple)


def _scalar_cost(value: object) -> int:
    if isinstance(value, str):
        return len(value) + 2
    if isinstance(value, bool) or value is None:
        return 5
    if isinstance(value, int):
        return value.bit_length() // 3 + 2
    if isinstance(value, float):
        return 24
    return 1


def _tree_cost(value: object, limit: int) -> int | None:
    """Return the unrolled JSON tree cost of ``value``, or None past ``limit``."""
    if not _is_container(value):
        cost = _scalar_cost(value)
        return cost if cost <= limit else None
    # Post-order DP over container IDs computes the exact unrolled tree cost in O(DAG size).
    # Keep containers alive in ``seen`` so IDs cannot be reused during the walk.
    seen: dict[int, object] = {}
    costs: dict[int, int] = {}
    active: set[int] = set()
    stack: list[tuple[dict[object, object] | list[object] | tuple[object, ...], bool]] = [
        (value, False)
    ]
    work = 0
    while stack:
        node, ready = stack.pop()
        node_id = id(node)
        if ready:
            active.discard(node_id)
            if isinstance(node, dict):
                total = len(node) + 1
                if total > limit:
                    return None
                for key, item in node.items():
                    total += _scalar_cost(key)
                    total += costs[id(item)] if _is_container(item) else _scalar_cost(item)
                    if total > limit:
                        return None
            else:
                total = len(node) + 1
                if total > limit:
                    return None
                for item in node:
                    total += costs[id(item)] if _is_container(item) else _scalar_cost(item)
                    if total > limit:
                        return None
            costs[node_id] = total
            continue
        if node_id in costs:
            continue
        if node_id in active:
            return None
        seen[node_id] = node
        active.add(node_id)
        stack.append((node, True))
        if isinstance(node, dict):
            work += len(node) + 1
            children: Iterable[object] = node.values()
        else:
            work += len(node) + 1
            children = node
        if work > limit:
            return None
        for child in children:
            if _is_container(child) and id(child) not in costs:
                if id(child) in active:
                    return None
                stack.append((child, False))
    return costs[id(value)]


class _Reader:
    """Reduce values to every string they hold in any encoding, and find edits and calls.

    This is the only place that decodes text, so one rule applies wherever an edit sits.
    ``loose`` marks strings from a field or tool named for patches. ``complete`` turns False
    at a limit, and then nothing may be concluded from what was not found.
    """

    def __init__(self) -> None:
        self.edits: set[str] = set()
        self.complete = True
        self._left = _MAX_DECODED_CHARS
        self._digest_left = _MAX_DECODED_CHARS
        self._calls: list[str] = []
        self._stack: list[tuple[object, int, bool]] = []
        self._seen: set[tuple[str, bool]] = set()

    def message(self, message: Row) -> list[str]:
        """Read one message and return the call digests in it. Its fields are never joined."""
        if not self.complete:
            return []
        self._calls, self._seen = [], set()
        self._object(message, 0, False)
        content: object = message.get("content")
        if isinstance(content, list):
            parts = cast(list[object], content)
            texts = [cast(Row, p).get("text") if isinstance(p, dict) else p for p in parts]
            self._stack += [(text, 1, False) for text in _joined(texts)]
        return self._run()

    def patch_field(self, value: object) -> None:
        if not self.complete:
            return
        self._stack.append((value, 0, True))
        self._run()

    def _run(self) -> list[str]:
        # Keep containers alive so IDs cannot be reused between decoded fragments.
        visited: dict[tuple[int, bool], object] = {}
        while self._stack and self.complete:
            value, depth, loose = self._stack.pop()
            if isinstance(value, str):
                self._text(value, depth, loose)
            elif isinstance(value, dict | list):
                items = cast(Row | list[object], value)
                key = (id(items), loose)
                if key in visited:
                    continue
                visited[key] = items
                inner = list(items.values()) if isinstance(items, dict) else items
                self._charge(len(inner) + 1)
                self._stack += [(text, depth + 1, loose) for text in _joined(inner)]
                if isinstance(items, dict):
                    ordered = [items[key] for key in sorted(items)]
                    self._stack += [(text, depth + 1, loose) for text in _joined(ordered)]
                    self._object(items, depth, loose)
                else:
                    self._stack += [(item, depth, loose) for item in items]
        self._stack.clear()
        return self._calls

    def _charge(self, cost: int) -> None:
        self._left -= cost
        self.complete = self.complete and self._left >= 0

    def _digest(self, value: object) -> str | None:
        """Hash ``value`` if its unrolled JSON tree fits the remaining digest budget."""
        if not self.complete:
            return None
        cost = _tree_cost(value, self._digest_left)
        if cost is None:
            self.complete = False
            return None
        self._digest_left -= cost
        try:
            return _digest(value)
        except RecursionError:
            self.complete = False
            return None

    def _object(self, fields: Row, depth: int, loose: bool) -> None:
        """Take an object as an edit and as a call, and queue what it holds."""
        if not self.complete:
            return
        for kind, keys in _EDIT_FIELDS.items():
            path, *parts = (fields.get(key) for key in keys)
            if isinstance(path, str) and all(isinstance(part, str) for part in parts):
                texts = [_lines(str(part)) for part in parts]
                if (digest := self._digest([kind, _where(path), texts])) is not None:
                    self.edits.add(digest)
        label = next((k for k in ("name", "tool", "action") if _present(fields.get(k))), None)
        if label and not isinstance(fields.get("function"), dict):
            call = {k: v for k, v in fields.items() if k not in (label, "function")}
            call["name"] = fields[label]
            if label != "name" and "args" not in call:
                call.setdefault("arguments", {})
            full_name, given, rest = _arguments(call)
            name = re.split(r"\W|__", full_name)[-1]
            named_for_patches = _PATCH_TOOL.search(name) is not None
            loose = loose or named_for_patches
            if (
                any(key in call for key in _ARGUMENT_KEYS)
                and (digest := self._digest((full_name, given, rest))) is not None
            ):
                self._calls.append(sys.intern(digest))
            # The arguments may be unknown ones, so compare them all as well.
            if (
                (named_for_patches or name in _EDIT_FIELDS)
                and (given or rest)
                and (digest := self._digest([name, given, rest])) is not None
            ):
                self.edits.add(digest)
        if not self.complete:
            return
        for key, value in fields.items():
            self._stack.append((value, depth, loose or key in _PATCH_FIELDS))
            if "\n" in key or "\\" in key:
                self._stack.append((key, depth, loose))

    def _text(self, text: str, depth: int, loose: bool) -> None:
        if (text, loose) in self._seen:
            return
        self._seen.add((text, loose))
        self._charge(len(text) + 1)
        if depth > _MAX_DECODE_DEPTH:
            self.complete = False
        if not self.complete:
            return
        found = _patches(text) + (_loose_patch(text) if loose else [])
        self.edits.update(map(_digest, found))
        if "{" in text or "[" in text:
            self._json(text, _JSON_OPEN, depth, loose)
        if '"' in text and "\\" in text:
            self._json(text, _JSON_QUOTE, depth, loose)
        if "```" in text or "~~~" in text:
            self._fences(text, depth, loose)

    def _json(self, text: str, opening: re.Pattern[str], depth: int, loose: bool) -> None:
        """Decode every JSON value in the text that starts with the given opening."""
        at = 0
        while self.complete and (start := opening.search(text, at)):
            at = start.start()
            try:
                value, end = cast(tuple[object, int], _DECODER.raw_decode(text, at))
            except json.JSONDecodeError as exc:
                # An unterminated string is reported where it starts, but was read to the end.
                reached = len(text) if exc.msg.startswith("Unterminated") else exc.pos
                # Building the error also counts the lines of all the text before it.
                self._charge(reached - at + 1 + exc.pos // 64)
                at += 1
                continue
            except RecursionError:
                self.complete = False
                return
            source = text[at:end]
            self._charge(end - at)
            if isinstance(value, str):
                # A closing quote may open the next literal, if an earlier one was unpaired.
                at = max(at + 1, end - 1)
                if "\\" not in source:
                    continue
            else:
                at = end
                if (source, loose) in self._seen and source != text:
                    continue
                self._seen.add((source, loose))
            self._stack.append((value, depth + 1, loose))

    def _fences(self, text: str, depth: int, loose: bool) -> None:
        """Queue the body of every code fence, without the indentation of the fence."""
        lines = text.split("\n")
        marks = [(n, m) for n, line in enumerate(lines) if (m := _FENCE.fullmatch(line.rstrip()))]
        for k, (start, mark) in enumerate(marks):
            close = k + 1
            while close < len(marks) and self.complete:
                self._charge(1)
                other = marks[close][1]
                if not other[3].strip() and other[2].startswith(mark[2]):
                    break
                close += 1
            if not self.complete:
                return
            end = marks[close][0] if close < len(marks) else len(lines)
            indent = len(mark[1])
            inside = lines[start + 1 : end]
            self._charge(sum(map(len, inside)) + len(inside))
            if not self.complete:
                return
            body = [line[min(indent, len(line) - len(line.lstrip())) :] for line in inside]
            self._stack.append(("\n".join(body), depth + 1, loose))


def _peeled(text: str) -> str:
    """Return an answer without wrapping: a whole-text fence, or JSON that holds one string."""
    for _ in range(_MAX_DECODE_DEPTH):
        text = text.strip()
        lines = text.split("\n")
        first, last = _FENCE.fullmatch(lines[0].rstrip()), _FENCE.fullmatch(lines[-1])
        if len(lines) > 2 and first and last and not last[3].strip():
            text = "\n".join(lines[1:-1])
            continue
        if text[:1] not in ("{", "[", '"'):
            break
        try:
            value: object = json.loads(text)
        except (ValueError, RecursionError):
            break
        while isinstance(value, dict | list):
            held = cast(Row | list[object], value)
            inner: list[object] = list(held.values()) if isinstance(held, dict) else held
            if len(inner) != 1:
                break
            value = inner[0]
        if not isinstance(value, str):
            break
        text = value
    return text


def _unwrapped_answers(row: Row, *, exact: bool) -> frozenset[str]:
    """Return the answers of a row as they read once their wrapping is removed.

    Other decoded strings are not answers. Rows share many, such as paths and names.
    """
    chats, _ = _views(row, exact=exact)
    texts = {_fold(_peeled(_content_text(m))) for turns in chats for m in turns}
    return frozenset(_digest(text) for text in texts - {""})


@dataclass(frozen=True)
class _Decoded:
    """What ``_Reader`` finds in a row: its edits, and the calls of each chat field."""

    edits: frozenset[str]
    chats: frozenset[frozenset[str]]
    complete: bool


def _decoded(row: Row) -> _Decoded:
    reader = _Reader()
    chats, _ = _views(row, exact=False)
    calls = {frozenset(c for m in turns for c in reader.message(m)) for turns in chats}
    for part in _parts(row):
        for key in _PATCH_FIELDS:
            reader.patch_field(part.get(key))
    return _Decoded(frozenset(reader.edits), frozenset(calls), reader.complete)


@dataclass(frozen=True)
class _Broad:
    """Everything a row can be read as saying, for the firewall only.

    ``texts`` holds every reply text. ``sequences`` holds the text ``distill`` would hash
    for the calls of each view, so with ``texts`` it covers whatever the builder reads.
    ``chats`` holds the set of calls of each chat field in each part.
    """

    texts: frozenset[str]
    sequences: frozenset[str]
    chats: frozenset[frozenset[str]]
    edits: frozenset[str]
    complete: bool

    @property
    def calls(self) -> frozenset[str]:
        if len(self.chats) == 1:
            return next(iter(self.chats))
        return frozenset[str]().union(*self.chats)


def _broad(row: Row) -> _Broad:
    chats, merged = _views(row, exact=False)
    exact_chats, exact_merged = _views(row, exact=True)
    if exact_chats == chats:
        exact_chats, exact_merged = [], []
    # Each message is read once, although many views can hold it.
    calls_of = {id(m): _tool_calls(m) for turns in (*chats, *exact_chats) for m in turns}
    sequences: set[str] = set()
    for turns in (*chats, *merged, *exact_chats, *exact_merged):
        if calls := [call for m in turns for call in calls_of[id(m)]]:
            sequences.add(_digest(_json(["tool_calls", calls])))
    # Interned, because many rows can hold the same calls.
    sets = {
        frozenset(sys.intern(_digest(_arguments(call))) for m in turns for call in calls_of[id(m)])
        for turns in (*chats, *exact_chats)
    }
    decoded = _decoded(row)
    texts = frozenset(_digest(text) for turns in chats for m in turns if (text := _answer(m)))
    return _Broad(
        texts | _unwrapped_answers(row, exact=False),
        frozenset(sequences),
        frozenset(found for found in sets | decoded.chats if found),
        decoded.edits,
        decoded.complete,
    )


# --- Eligibility -----------------------------------------------------------------------


def _split_labels(row: Row) -> set[str]:
    return {_key(part["split"]) for part in _parts(row) if part.get("split") is not None}


def _held_out_labels(row: Row) -> set[str]:
    """Return the split labels that name held-out data, such as ``held_out_repo``."""
    found: set[str] = set()
    for label in _split_labels(row):
        words = re.findall(r"[a-z0-9]+", label)
        if re.search("heldout|holdout", "".join(words)) or {"test", "eval"} & set(words):
            found.add(label)
    return found


def _mark(row: Row) -> str | None:
    """Name the reason a row's own labels keep it out of training."""
    if _held_out_labels(row):
        return "held_out_marker"
    if any(part.get("never_train", False) is not False for part in _parts(row)):
        return "never_train"
    labels = _split_labels(row)
    if labels and labels <= _VALIDATION_SPLITS:
        return "validation_split"
    return "non_training_split" if labels - {"train"} else None


def _rejection(row: Row, arm: str | None) -> str | None:
    """Name the first reason this row can never be used in ``arm``, or as held-out (None)."""
    try:
        data = _data(row)
        _json(row).encode()
    except ValueError:
        return "malformed_row"
    if arm is not None and (mark := _mark(row)):
        return mark
    lane = classify_data_rights(row)
    if lane != DataRightsLane.GREEN:
        return f"rights_{lane.value}"
    requests = _request_ids(data)
    present = [data[k] for k in (*_LINEAGE, *_OTHER_IDS) if data.get(k) is not None]
    ancestors: object = data.get("lineage_attempt_ids")
    if ancestors is not None:
        # An unreadable list could hide a link.
        present += cast(list[object], ancestors) if isinstance(ancestors, list) else [ancestors]
    if requests is None or not all(map(_concrete, present)):
        return "invalid_id"
    if not requests:
        return "missing_request_id"
    if arm is not None and data.get("attempt_id") is None:
        return "missing_attempt_id"
    for key in ("root_attempt_id", "problem_family", "repo_id", "harness_id"):
        if not _concrete(data.get(key)):
            return f"missing_{key}"
    if not _repo(data["repo_id"]):
        return "missing_repo_id"
    try:
        problem = canonical_problem_id(row)
    except ValueError:
        return "invalid_problem_id"
    if any(data.get(k) is not None and not _concrete(data[k]) for k in _PROBLEM_KEYS):
        return "invalid_problem_id"
    if problem is None:
        return "missing_problem_id"
    if arm is not None and (reason := _arm_rejection(data, arm)):
        return reason
    try:
        speech = _speech(data)
    except ValueError:
        return "invalid_messages"
    if arm == "swarmlab_verified" and not any(speech.thoughts):
        return "missing_reasoning"
    if detect_in_object(row) is not None or REDACTED in _families(row):
        return "sensitive_text"
    return None


def _arm_rejection(data: Row, arm: str) -> str | None:
    count = data.get("token_count")
    if count is None:
        return "missing_token_count"
    if type(count) is not int or not 0 < count <= MAX_ROW_TOKENS:
        return "invalid_token_count"
    if data.get("token_count_method", "student_tokenizer") != "student_tokenizer":
        return "wrong_tokenizer"
    label = data.get("witness_verified")
    if arm == "openfrontier":
        return None
    if label is None:
        return "missing_witness_verified"
    if arm == "unverified_matched" and label is True:
        return _LABELLED_VERIFIED
    return None if label is (arm == "swarmlab_verified") else "witness_label"


def _repo(value: object) -> str:
    return _REPO_PREFIX.sub("", _key(value)).rstrip("/").removesuffix(".git")


def _packs(row: Row) -> set[str]:
    """Return every pack the row names, as written, in a pack field or an ID prefix."""
    packs: set[str] = set()
    for part in _parts(row):
        packs |= {part[k] for k in ("pack_id", "pack") if _concrete(part.get(k))}
        for key in ("problem_id", "task_id"):
            if _concrete(part.get(key)) and ":" in part[key]:
                packs.add(part[key].partition(":")[0])
    return {pack for pack in packs if pack.strip()}


def _bare(pack: str) -> str:
    """Drop the version suffix of a pack, as ``validate_splits`` does."""
    return re.sub(r"-v\d+$", "", _key(pack))


_Named = tuple[str, str | None, str]  # kind, pack or None if unknown, name


def _named(row: Row) -> set[_Named]:
    """Return every task and family the row may mean, each together with its pack.

    A family is read with its own prefix and with the row's pack, so that both spellings
    meet. A contradictory row has several readings.
    """
    packs = {_bare(pack) for pack in _packs(row)}
    names: set[_Named] = set()
    for part in _parts(row):
        for key in ("problem_id", "task_id", "problem_family"):
            if not _concrete(part.get(key)):
                continue
            kind = "problem_family" if key == "problem_family" else "problem_id"
            name = _key(part[key])
            head, sep, tail = name.partition(":")
            if sep:
                names.add((kind, _bare(head), tail.strip()))
            if not sep or kind == "problem_family":
                names |= {(kind, pack, name) for pack in packs}
            if not sep and not packs:
                names.add((kind, None, name))
    return {found for found in names if found[2]}


def _families(row: Row) -> set[str]:
    """Name the row's family together with its pack, because packs reuse short names.

    An accepted row has one name. Names that hold a credential, before or after folding,
    or that cannot be encoded become ``REDACTED``, so every name is safe to report.
    """
    packs = _packs(row)
    pack = _key(next(iter(packs))) if len(set(map(_key, packs))) == 1 else None
    names: set[str] = set()
    for part in _parts(row):
        family: object = part.get("problem_family")
        if not _concrete(family):
            continue
        name = _key(family)
        if pack is not None and not name.startswith(f"{pack}:"):
            name = f"{pack}:{name}"
        unsafe = any(detect_in_object(text) is not None for text in (family, name, *packs))
        names.add(REDACTED if unsafe or name != name.encode("utf8", "replace").decode() else name)
    return names


def _family(row: Row) -> str:
    """Return the one family of an accepted row."""
    (family,) = _families(row)
    return family


def _scopes(row: Row) -> set[tuple[str, str]]:
    """Return every scope a row names in either part, even if the row is malformed."""
    scopes: set[tuple[str, str]] = set()
    for part in _parts(row):
        for key in ("problem_family", "harness_id"):
            if _concrete(part.get(key)):
                scopes.add((key, _key(part[key])))
        if _concrete(part.get("repo_id")) and (repo := _repo(part["repo_id"])):
            scopes.add(("repo_id", repo))
        messages: object = part.get("messages")
        if isinstance(messages, list) and messages:
            said = [
                cast(Row, m).get("content") if isinstance(m, dict) else m
                for m in cast(list[object], messages)
            ]
            scopes.add(("content", _digest(said)))
    return scopes


_SCOPES = frozenset({"problem_family", "repo_id", "harness_id", "content"})


class _HeldOut:
    """Held-out scopes. Raw ones are compared as ``validate_splits`` compares them.

    Tasks and families are also compared together with their pack. A name without a pack
    matches that name in every pack.
    """

    def __init__(self) -> None:
        self._scopes: set[tuple[str, str]] = set()
        self._packs: dict[tuple[str, str], set[str | None]] = {}

    def add(self, row: Row, kinds: Iterable[str] = _SCOPES) -> None:
        wanted = set(kinds)
        self._scopes |= {scope for scope in _scopes(row) if scope[0] in wanted}
        for kind, pack, name in _named(row):
            self._packs.setdefault((kind, name), set()).add(pack)

    def overlap(self, row: Row) -> str | None:
        """Name a scope the row shares with held-out data."""
        if shared := _scopes(row) & self._scopes:
            return min(shared)[0]
        hits = {
            kind
            for kind, pack, name in _named(row)
            if (packs := self._packs.get((kind, name)))
            and (pack is None or None in packs or pack in packs)
        }
        return max(hits, default=None)


def _external(rows: Iterable[Row]) -> _HeldOut:
    """Collect every scope of the rows in the held-out files."""
    found = _HeldOut()
    for row in rows:
        found.add(row)
    return found


def _marked(rows: Iterable[Row]) -> _HeldOut:
    """Collect what explicitly held-out rows inside the arm files hold out.

    Such a row may share its repo and harness with training data, so those only count if
    its label names them.
    """
    found = _HeldOut()
    for row in rows:
        if labels := _held_out_labels(row):
            named = [f"{word}_id" for word in ("repo", "harness") if any(word in x for x in labels)]
            found.add(row, ("problem_family", "content", *named))
    return found


def _check_held_out(files: Mapping[str, Sequence[Row]], events: list[Row]) -> None:
    """Refuse held-out rows that ``build_ablation`` would refuse."""
    where = [(name, i) for name, rows in files.items() for i in range(1, len(rows) + 1)]
    rows = [row for found in files.values() for row in found]
    reasons = [_rejection(row, None) for row in rows]
    if not any(reasons):
        attested = enrich_provenance_from_router_events(rows, events)
        green = [classify_data_rights(row) == DataRightsLane.GREEN for row in attested]
        reasons = [None if ok else "not_attested" for ok in green]
    bad = [
        f"{name} row {i}: {reason}"
        for (name, i), reason in zip(where, reasons, strict=True)
        if reason
    ]
    if bad:
        more = f"; and {len(bad) - 20} more" if bad[20:] else ""
        raise ValueError(f"unusable held-out rows: {'; '.join(bad[:20])}{more}")


# --- Groups ----------------------------------------------------------------------------


class _Union:
    """Connected components over row numbers."""

    def __init__(self, size: int) -> None:
        self._parent = list(range(size))
        self._first: dict[Hashable, int] = {}

    def _find(self, node: int) -> int:
        parent = self._parent
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def join(self, nodes: Iterable[int]) -> None:
        """Connect the nodes to each other. Nothing is kept per node or per call."""
        first: int | None = None
        for node in nodes:
            root = self._find(node)
            first = root if first is None else first
            self._parent[root] = first

    def share(self, node: int, keys: Iterable[Hashable]) -> None:
        """Connect the node to every node that has one of the same keys."""
        for key in keys:
            self.join((self._first.setdefault(key, node), node))

    def labels(self) -> list[int]:
        """Label each node with the lowest node of its component.

        Keys come from sets, whose order varies between processes, so the label must not
        depend on the order of the unions.
        """
        lowest: dict[int, int] = {}
        return [lowest.setdefault(self._find(node), node) for node in range(len(self._parent))]


def _components(keys: Sequence[Iterable[Hashable]]) -> list[int]:
    union = _Union(len(keys))
    for node, own in enumerate(keys):
        union.share(node, own)
    return union.labels()


class _Reach(NamedTuple):
    """Firewall groups by everything rows share, and by narrower evidence for the report."""

    full: list[int]
    by_id: list[int]
    by_text: list[int]
    by_calls: list[int]
    by_edits: list[int]
    edits: list[frozenset[str]]
    unread: set[int]


def _firewall_groups(rows: Sequence[Row]) -> _Reach:
    """Group rows for held-out propagation. Every row counts, whatever its fate."""
    full, by_id, by_text, by_calls, by_edits = (_Union(len(rows)) for _ in range(5))
    edits: list[frozenset[str]] = []
    unread: set[int] = set()
    holders: dict[str, set[int]] = {}
    chats: set[frozenset[str]] = set()
    for i, row in enumerate(rows):
        links, said = _id_links(row), _broad(row)
        edits.append(said.edits)
        if not said.complete:
            unread.add(i)
        for union in (full, by_id, by_text, by_calls, by_edits):
            union.share(i, links)
        for union in (full, by_text):
            union.share(i, (("text", text) for text in said.texts))
        for union in (full, by_calls):
            # In ``full`` a text that spells out calls meets the calls, as in ``distill``.
            union.share(i, (("text", text) for text in said.sequences))
        for union in (full, by_edits):
            union.share(i, (("edit", edit) for edit in said.edits))
        chats |= said.chats
        for call in said.calls:
            holders.setdefault(call, set()).add(i)
    checks = 0
    for chat in chats:
        rarest, *others = sorted((holders[call] for call in chat), key=len)
        checks += len(rarest) * max(1, len(others))
        if checks > _MAX_CALL_CHECKS:
            raise ValueError("too many rows share tool calls to check them for held-out copies")
        found = rarest.intersection(*others)
        full.join(found)
        by_calls.join(found)
    labels = (union.labels() for union in (full, by_id, by_text, by_calls, by_edits))
    return _Reach(*labels, edits=edits, unread=unread)


def _readings(row: Row) -> list[_Speech]:
    """Return the row as ``distill`` reads it, or each reading if it cannot be merged."""
    try:
        return [_speech(_data(row))]
    except ValueError:
        chats, merged = _views(row, exact=True)
        return [
            _Speech(frozenset(map(_digest, _answers(turns))), _thoughts(turns))
            for turns in (*chats, *merged)
            if turns
        ]


def _copy_keys(claims: Iterable[tuple[int, Hashable, _Speech]], size: int) -> list[set[Hashable]]:
    """Return keys that join rows which claim one thing without separate reasoning.

    Reasoning is common only if two whole turns are equal after ``_fold``, as in ``distill``.
    This is not a similarity test: a near-duplicate with one word changed counts as separate.
    """
    keys: list[set[Hashable]] = [set() for _ in range(size)]
    by_claim: dict[Hashable, list[tuple[int, _Speech]]] = {}
    for i, claim, said in claims:
        by_claim.setdefault(claim, []).append((i, said))
    for claim, members in by_claim.items():
        # Rows are copies unless each has reasoning on every turn, their turn counts match
        # and no reasoning is common. One row that breaks the first two joins them all.
        whole = not all(said.reasoned for _, said in members)
        whole = whole or len({len(said.thoughts) for _, said in members}) > 1
        for i, said in members:
            keys[i] |= {("copy", claim, t) for t in ([""] if whole else said.thoughts)}
    return keys


def _arm_groups(rows: Sequence[Row]) -> list[int]:
    """Group rows that ``build_ablation`` would not accept in two arms, transitively."""
    claims = (
        (i, answer, said)
        for i, row in enumerate(rows)
        for said in _readings(row)
        for answer in said.answers
    )
    copies = _copy_keys(claims, len(rows))
    return _components([{*_id_links(row), *keys} for row, keys in zip(rows, copies, strict=True)])


def _blocks(
    groups: Sequence[int], answers: Sequence[Iterable[str]], edits: Sequence[Iterable[str]]
) -> list[int]:
    """Join groups with a common answer or solution edit, whatever their reasoning."""
    return _components(
        [
            {group, *said, *(("edit", edit) for edit in made)}
            for group, said, made in zip(groups, answers, edits, strict=True)
        ]
    )


def _copy_blocks(
    rows: Sequence[Row],
    groups: Sequence[int],
    answers: Sequence[Iterable[str]],
    edits: Sequence[Iterable[str]],
) -> list[int]:
    """Join groups as ``_blocks`` does, but only where the reasoning is not separate."""
    unreasoned = [_Speech(frozenset(), ("",))]
    claims = (
        (i, claim, said)
        for i, row in enumerate(rows)
        for said in _readings(row) or unreasoned
        for claim in (*answers[i], *(("edit", edit) for edit in edits[i]))
    )
    copies = _copy_keys(claims, len(rows))
    return _components([{group, *keys} for group, keys in zip(groups, copies, strict=True)])


@dataclass(frozen=True)
class _Unit:
    """One group. ``picks`` maps an arm index to the tokens and row it can supply there."""

    family: str
    block: int
    picks: dict[int, tuple[int, Row]]


# --- Matching --------------------------------------------------------------------------


def _allot(profiles: Sequence[tuple[int, ...]], rows: int | None = None) -> tuple[int, list[int]]:
    """Share one family's blocks between the arms.

    ``profiles`` holds the rows each block can give to each arm. Return the most rows that
    every arm can have at once, up to ``MAX_ROWS_PER_FAMILY``, and the arm that gets each
    block (or -1) so that every arm has ``rows``, or that maximum. Blocks that one arm can
    use go to it. The rest are shared by an exact dynamic program: for each pair of row
    counts in the first two arms, the most rows in the third.
    """
    arms = range(len(_ARMS))
    cap = min(
        MAX_ROWS_PER_FAMILY,
        *(
            sum(max(profile[a] for a in some) for profile in profiles) // size
            for size in range(1, len(_ARMS) + 1)
            for some in combinations(arms, size)
        ),
    )
    owners = [-1] * len(profiles)
    if cap == 0:
        return 0, owners
    clipped = [tuple(min(cap, n) for n in profile) for profile in profiles]
    layers: list[tuple[int, array[int]]] = []
    seen = Counter[tuple[int, ...]]()
    width = cap + 1
    own = [0] * len(_ARMS)
    contested: list[int] = []
    for b, profile in enumerate(clipped):
        users = [a for a in arms if profile[a]]
        if len(users) == 1:
            owners[b] = users[0]
            own[users[0]] = min(cap, own[users[0]] + profile[users[0]])
        else:
            contested.append(b)
    best = [-1] * width**2
    best[own[0] * width + own[1]] = own[2]
    for b in sorted(contested, key=lambda b: (-sum(clipped[b]), b)):
        if best[-1] == cap:
            break
        first, second, third = profile = clipped[b]
        seen[profile] += 1
        # More blocks of one profile than all arms could use change nothing.
        if seen[profile] > sum(-(-cap // n) for n in profile if n):
            continue
        after = best.copy()
        steps = array("l", [-1]) * len(best)
        for state, z in enumerate(best):
            if z < 0:
                continue
            x, y = divmod(state, width)
            for arm, target, value in (
                (0, min(cap, x + first) * width + y, z),
                (1, x * width + min(cap, y + second), z),
                (2, state, min(cap, z + third)),
            ):
                if value > after[target]:
                    after[target] = value
                    steps[target] = state * len(_ARMS) + arm
        layers.append((b, steps))
        best = after
    most = max(min(*divmod(state, width), z) for state, z in enumerate(best))
    goal = most if rows is None else rows
    if goal > most:
        return most, owners
    state = next(state for state, z in enumerate(best) if min(*divmod(state, width), z) >= goal)
    for b, steps in reversed(layers):
        if steps[state] >= 0:
            state, owners[b] = divmod(steps[state], len(_ARMS))
    return most, owners


def _share(units: Sequence[_Unit], rows: int | None = None) -> tuple[int, dict[int, int]]:
    """Apply ``_allot`` to the units of one family. Return the capacity and block owners."""
    blocks = sorted({unit.block for unit in units})
    supply = Counter((unit.block, arm) for unit in units for arm in unit.picks)
    profiles = [tuple(supply[b, a] for a in range(len(_ARMS))) for b in blocks]
    most, owners = _allot(profiles, rows)
    return most, {b: arm for b, arm in zip(blocks, owners, strict=True) if arm >= 0}


_Move = tuple[int, int, int]  # token change, unit removed, unit added


def _thin(items: list[int], limit: int) -> list[int]:
    """Keep at most ``limit`` evenly spaced items."""
    if len(items) <= limit:
        return items
    return [items[i * len(items) // limit] for i in range(limit)]


def _score(totals: Sequence[int]) -> tuple[int, int]:
    """Order totals by spread, then by squared distance so that ties can still move."""
    return max(totals) - min(totals), sum((a - b) ** 2 for a, b in combinations(totals, 2))


class _Search:
    """Swap up to one unit per arm, or two units, while that strictly lowers ``_score``.

    Scores are pairs of non-negative integers, so the search ends even without
    ``max_steps``. Work is limited by counts and never by time, so results repeat: large
    families are thinned evenly, and only ``_MAX_PAIR_ROUNDS`` steps may try pairs.
    """

    def __init__(self, units: Sequence[_Unit], quotas: Mapping[str, int]) -> None:
        self.units = units
        self.families: list[list[int]] = []
        self.owner: dict[int, int] = {}
        self.totals = [0] * len(_ARMS)
        self._family_of: dict[int, int] = {}
        self._pair_rounds = 0
        by_family: dict[str, list[int]] = {}
        for u, unit in enumerate(units):
            by_family.setdefault(unit.family, []).append(u)
        for index, (family, quota) in enumerate(sorted(quotas.items())):
            members = sorted(by_family[family], key=lambda u: (units[u].block, u))
            self.families.append(members)
            self._family_of |= dict.fromkeys(members, index)
            _, blocks = _share([units[u] for u in members], quota)
            for arm in range(len(_ARMS)):
                mine = [u for u in members if blocks.get(units[u].block) == arm]
                for u in [u for u in mine if arm in units[u].picks][:quota]:
                    self.owner[u] = arm
                    self.totals[arm] += units[u].picks[arm][0]
        self._limit = max(2, math.isqrt(_MAX_MOVES // max(1, len(self.families))))
        self._moves: list[list[_Move]] = [
            sorted(m for members in self.families for m in self._family_moves(arm, members))
            for arm in range(len(_ARMS))
        ]

    def run(self, max_steps: int) -> tuple[int, str]:
        for step in range(max_steps):
            if _score(self.totals)[0] == 0:
                return step, "exact"
            moves = self._improve()
            if not moves:
                spent = self._pair_rounds > _MAX_PAIR_ROUNDS
                return step, "pair_limit" if spent else "local_optimum"
            for arm, (change, removed, added) in moves:
                del self.owner[removed]
                self.owner[added] = arm
                self.totals[arm] += change
                self._refresh(self._family_of[added])
        return max_steps, "exact" if _score(self.totals)[0] == 0 else "step_limit"

    def _refresh(self, family: int) -> None:
        """Recompute the moves of the one family that changed."""
        for arm, moves in enumerate(self._moves):
            kept = [move for move in moves if self._family_of[move[1]] != family]
            self._moves[arm] = sorted(kept + self._family_moves(arm, self.families[family]))

    def _family_moves(self, arm: int, members: Sequence[int]) -> list[_Move]:
        """List swaps that keep each block with one arm."""

        def tokens(u: int) -> tuple[int, int]:
            return self.units[u].picks[arm][0], u

        holder = {self.units[u].block: self.owner[u] for u in members if u in self.owner}
        used = sorted((u for u in members if self.owner.get(u) == arm), key=tokens)
        free = sorted(
            (
                u
                for u in members
                if u not in self.owner
                and arm in self.units[u].picks
                and holder.get(self.units[u].block, arm) == arm
            ),
            key=tokens,
        )
        return sorted(
            (change, a, b)
            for a in _thin(used, self._limit)
            for b in _thin(free, self._limit)
            if (change := tokens(b)[0] - tokens(a)[0])
        )

    def _closest(
        self,
        moves: Sequence[_Move],
        totals: Sequence[int],
        arm: int,
        start: tuple[int, _Move] | None,
    ) -> _Move | None:
        """Return the move that best places ``arm`` midway between the other two totals.

        The midpoint minimizes both parts of ``_score`` when the other totals are fixed.
        """
        twice = sum(totals) - 3 * totals[arm]
        at = bisect_left(moves, twice, key=lambda m: 2 * m[0])
        found: list[_Move] = []
        for side in (range(at, len(moves)), range(at - 1, -1, -1)):
            for i in side[:_MAX_CONFLICT_SKIPS]:
                if start is None or self._compatible(start, (arm, moves[i])):
                    found.append(moves[i])
                    break
        return min(found, key=lambda m: (abs(2 * m[0] - twice), m), default=None)

    def _compatible(self, left: tuple[int, _Move], right: tuple[int, _Move]) -> bool:
        (arm, (_, out, new)), (other, (_, other_out, other_new)) = left, right
        if arm == other:
            return out != other_out and new != other_new
        return self.units[new].block != self.units[other_new].block

    def _improve(self) -> list[tuple[int, _Move]]:
        every = self._moves
        best, chosen = _score(self.totals), list[tuple[int, _Move]]()
        for arm, moves in enumerate(every):
            if move := self._closest(moves, self.totals, arm, None):
                score = _score(_shift(self.totals, arm, move))
                if score < best:
                    best, chosen = score, [(arm, move)]
        if chosen := chosen or self._meet(every):
            return chosen
        self._pair_rounds += 1
        if self._pair_rounds > _MAX_PAIR_ROUNDS:
            return []
        for arm, moves in enumerate(every):
            for i in _thin(list(range(len(moves))), _MAX_PAIR_STARTS):
                start = (arm, moves[i])
                totals = _shift(self.totals, *start)
                for other, options in enumerate(every):
                    if move := self._closest(options, totals, other, start):
                        score = _score(_shift(totals, other, move))
                        if score < best:
                            best, chosen = score, [start, (other, move)]
                if best[0] == 0:
                    return chosen
        return chosen

    def _meet(self, every: Sequence[Sequence[_Move]]) -> list[tuple[int, _Move]]:
        """Find a total that every arm reaches with at most one swap."""
        reach: list[dict[int, _Move | None]] = []
        for total, moves in zip(self.totals, every, strict=True):
            reach.append({total + move[0]: move for move in reversed(moves)} | {total: None})
        shared = sorted(reach[0].keys() & reach[1].keys() & reach[2].keys())
        for total in shared[:_MAX_COMMON_TOTALS]:
            swaps = [(arm, move) for arm in range(len(_ARMS)) if (move := reach[arm][total])]
            if all(self._compatible(a, b) for a, b in combinations(swaps, 2)):
                return swaps
        return []


def _shift(totals: Sequence[int], arm: int, move: _Move) -> list[int]:
    return [t + move[0] if a == arm else t for a, t in enumerate(totals)]


# --- Final check and entry points ------------------------------------------------------


def _within(totals: Sequence[int], tolerance: Fraction) -> bool:
    return max(totals) - min(totals) <= tolerance * max(totals)


def _teacher(row: Row) -> str:
    return _key(_data(row)["served_model"])


def _checked(report: Row) -> Row:
    """Refuse to hand out a report that holds a credential."""
    if detect_in_object(report) is not None:
        raise ValueError("credential detected in the match report")
    return report


def _infeasible(reason: str, report: Row) -> InfeasibleMatchError:
    return InfeasibleMatchError(reason, _checked({**report, "reason": reason}))


def _listed(names: Sequence[str]) -> str:
    return ", ".join(names[:20]) + (f" and {len(names) - 20} more" if names[20:] else "")


def _tied(
    blocks: Sequence[int], groups: Sequence[int], rows: Iterable[int], arm_of: Sequence[int]
) -> dict[int, int]:
    """Map each row whose block reaches another arm, though its group does not, to the block."""
    reach: dict[tuple[str, int], set[int]] = {}
    rows = list(rows)
    for i in rows:
        reach.setdefault(("block", blocks[i]), set()).add(arm_of[i])
        reach.setdefault(("group", groups[i]), set()).add(arm_of[i])
    return {
        i: blocks[i]
        for i in rows
        if len(reach["block", blocks[i]]) > 1 and len(reach["group", groups[i]]) == 1
    }


def _check_tolerance(tolerance: object) -> None:
    if (
        type(tolerance) is bool
        or not isinstance(tolerance, (int, float, Fraction))
        or (isinstance(tolerance, float) and not math.isfinite(tolerance))
        or not 0 <= tolerance < 1
    ):
        raise ValueError("tolerance must be at least 0 and below 1")


def verify_match(
    arms: Mapping[str, Sequence[Row]],
    held_out_repo: Sequence[Row],
    held_out_harness: Sequence[Row],
    tolerance: Fraction = DEFAULT_TOLERANCE,
    *,
    allow_convergent: bool = False,
) -> None:
    """Recheck finished arms from their rows alone, without any search state.

    Links and held-out scopes that only a rejected row revealed, and router attestation,
    cannot be seen here.
    """
    if set(arms) != set(_ARMS):
        raise ValueError("expected the three trained arms")
    _check_tolerance(tolerance)
    rows = [(arm, row) for arm in _ARMS for row in arms[arm]]
    for arm, row in rows:
        if reason := _rejection(row, arm):
            raise ValueError(f"ineligible row in {arm}: {reason}")
    data = {arm: [_data(row) for row in arms[arm]] for arm in _ARMS}
    counts = [Counter(map(_family, arms[arm])) for arm in _ARMS]
    if not counts[0] or any(found != counts[0] for found in counts):
        raise ValueError("family counts differ between arms")
    names = [Counter(_key(d["problem_family"]) for d in data[arm]) for arm in _ARMS]
    if any(found != names[0] for found in names):
        raise ValueError("problem_family is spelled differently between arms")
    if len({_teacher(row) for arm in _ARMS[1:] for row in arms[arm]}) != 1:
        raise ValueError("the unverified and verified arms have different teachers")
    if not _within([sum(d["token_count"] for d in data[arm]) for arm in _ARMS], tolerance):
        raise ValueError("token totals exceed the tolerance")
    flat = [row for _, row in rows]
    speech = [_speech(_data(row)) for row in flat]
    groups = _arm_groups(flat)
    if len(set(groups)) != len(flat):
        raise ValueError("two output rows share an identifier or content")
    decoded = [_decoded(row) for row in flat]
    if not all(found.complete for found in decoded):
        raise ValueError("an output row passes the decoding limit")
    answers = [
        said.answers | _unwrapped_answers(row, exact=True)
        for said, row in zip(speech, flat, strict=True)
    ]
    edits = [found.edits for found in decoded]
    blocks = (
        _copy_blocks(flat, groups, answers, edits)
        if allow_convergent
        else _blocks(groups, answers, edits)
    )
    if len(set(zip(blocks, (arm for arm, _ in rows), strict=True))) != len(set(blocks)):
        raise ValueError("two arms share an answer or a solution edit")
    validate_splits(flat, list(held_out_repo), list(held_out_harness))
    firewall = _external([*held_out_repo, *held_out_harness])
    if any(firewall.overlap(row) for row in flat):
        raise ValueError("an output row shares a scope with held-out data")
    links = _firewall_groups([*flat, *held_out_repo, *held_out_harness])
    if any(i >= len(flat) for i in links.unread):
        raise ValueError(f"unusable held-out rows: {_UNREAD}")
    if not set(links.full[: len(flat)]).isdisjoint(links.full[len(flat) :]):
        raise ValueError("an output row shares a link or a reply with held-out data")


def match_arms(
    arms: Mapping[str, Sequence[Row]],
    held_out_repo: Sequence[Row],
    held_out_harness: Sequence[Row],
    router_events: Sequence[Row],
    *,
    tolerance: Fraction = DEFAULT_TOLERANCE,
    rows_per_family: int | None = None,
    drop_families: bool = False,
    max_steps: int = DEFAULT_MAX_STEPS,
    allow_convergent: bool = False,
) -> MatchResult:
    """Select matched arms, or raise ``InfeasibleMatchError`` with the achieved numbers.

    Each family supplies exactly ``rows_per_family`` rows to every arm, or by default as
    many as its scarcest arm allows. A family named by any input row, except rows that are
    held-out, validation or ``never_train`` data, must be able to do so. So a misspelled
    ``split`` cannot remove a family unnoticed. ``drop_families`` leaves out those that
    cannot and lists them. The search continues past ``tolerance`` towards equal totals,
    because ``build_ablation`` requires equality.
    """
    if set(arms) != set(_ARMS):
        raise ValueError("expected the three trained arms")
    _check_tolerance(tolerance)
    if rows_per_family is not None and (
        type(rows_per_family) is not int or not 0 < rows_per_family <= MAX_ROWS_PER_FAMILY
    ):
        raise ValueError(f"rows_per_family must be from 1 to {MAX_ROWS_PER_FAMILY}")
    if type(max_steps) is not int or not 0 <= max_steps <= 1_000_000:
        raise ValueError("max_steps must be an integer from 0 to 1000000")
    if not held_out_repo or not held_out_harness:
        raise ValueError("both held-out sets are required")
    held_out = [*held_out_repo, *held_out_harness]
    _check_held_out(
        dict(zip(HELD_OUT_FILES, (held_out_repo, held_out_harness), strict=True)),
        list(router_events),
    )
    validate_splits([], list(held_out_repo), list(held_out_harness))

    # Sorting by content makes everything below independent of input order.
    rows: list[Row] = []
    arm_of: list[int] = []
    for index, arm in enumerate(_ARMS):
        rows += sorted(arms[arm], key=_digest)
        arm_of += [index] * len(arms[arm])

    # The firewall comes first and treats every row alike. No rejection can hide a link.
    links = _firewall_groups([*rows, *held_out])
    if any(i >= len(rows) for i in links.unread):
        raise ValueError(f"unusable held-out rows: {_UNREAD}")
    marks = [_mark(row) for row in rows]
    external, internal = _external(held_out), _marked(rows)
    overlaps: dict[int, str] = {}
    # Rows known not to be training data. Their families are not expected in the output.
    own = {i for i, mark in enumerate(marks) if mark and mark != "non_training_split"}
    for i, row in enumerate(rows):
        if found := external.overlap(row):
            overlaps[i] = f"held_out_{found}"
            own.add(i)
        elif found := internal.overlap(row):
            overlaps[i] = f"marked_held_out_{found}"
    held = {i for i, mark in enumerate(marks) if mark or i in overlaps}
    held |= set(range(len(rows), len(rows) + len(held_out)))

    def reached(labels: Sequence[int], sources: Iterable[int]) -> set[int]:
        hit = {labels[i] for i in sources}
        return {i for i in range(len(rows)) if labels[i] in hit}

    tainted, tainted_by_id = reached(links.full, held), reached(links.by_id, held)
    if links.unread & tainted:
        raise ValueError(f"{_UNREAD}: a row linked to held-out data cannot be read in full")
    # Unread text may hold a held-out copy, so rows linked to it are held back too. They are
    # counted apart, because nothing shows that held-out data reached them.
    beside_unread = reached(links.full, links.unread)

    groups = _arm_groups(rows)
    reasons = [_rejection(row, _ARMS[a]) for row, a in zip(rows, arm_of, strict=True)]
    for i in links.unread:
        reasons[i] = reasons[i] or _UNREAD
    screened = [i for i, reason in enumerate(reasons) if reason is None]
    speech = {i: _speech(_data(rows[i])) for i in screened}
    claims = Counter(k for row in (*rows, *held_out) for k in _id_links(row) if k[0] == "request")
    enriched = enrich_provenance_from_router_events(
        [rows[i] for i in screened], list(router_events)
    )
    for i, attested in zip(screened, enriched, strict=True):
        if i in overlaps:
            reasons[i] = overlaps[i]
        elif any(claims[k] > 1 for k in _id_links(rows[i]) if k[0] == "request"):
            reasons[i] = "request_id_reused"
        elif classify_data_rights(attested) != DataRightsLane.GREEN:
            reasons[i] = "not_attested"
    families: dict[int, set[str]] = {}
    for i in screened:
        if reasons[i] is None:
            family = _family(rows[i])
            families.setdefault(groups[i], set()).add(family)
    eligible: list[int] = []
    for i in screened:
        if reasons[i] is not None:
            continue
        if i in tainted:
            reasons[i] = "held_out_link"
        elif len(families[groups[i]]) > 1:
            reasons[i] = "group_spans_families"
        elif i in beside_unread:
            reasons[i] = _UNREAD_LINK
        else:
            eligible.append(i)
    lost = {i for i, reason in enumerate(reasons) if reason == "held_out_link"} - tainted_by_id
    kept = set(eligible)
    said = [
        speech[i].answers | _unwrapped_answers(row, exact=True) if i in kept else frozenset[str]()
        for i, row in enumerate(rows)
    ]
    edits, none = links.edits[: len(rows)], [frozenset[str]()] * len(rows)
    every_block = (
        _copy_blocks(rows, groups, said, edits)
        if allow_convergent
        else _blocks(groups, said, edits)
    )
    tied_by_answer = _tied(_blocks(groups, said, none), groups, eligible, arm_of)
    tied_by_edit = _tied(_blocks(groups, none, edits), groups, eligible, arm_of)
    ties = {"rows_tied_by_answers": tied_by_answer, "rows_tied_by_edits": tied_by_edit}
    blocks = [every_block[i] for i in eligible]
    reach: dict[int, tuple[set[str], set[int]]] = {}
    for i, block in zip(eligible, blocks, strict=True):
        found_in, used_by = reach.setdefault(block, (set(), set()))
        found_in |= families[groups[i]]
        used_by.add(arm_of[i])
    # Families are shared out one at a time, so a block may not join two of them unless
    # only one arm can use it.
    usable = [len(reach[b][0]) == 1 or len(reach[b][1]) == 1 for b in blocks]
    for i, keep in zip(eligible, usable, strict=True):
        if not keep:
            reasons[i] = "answer_spans_families"
    blocks = [b for b, keep in zip(blocks, usable, strict=True) if keep]
    eligible = [i for i, keep in zip(eligible, usable, strict=True) if keep]
    grouped = Counter(arm_of[i] for i in eligible)
    picks: dict[int, dict[int, tuple[int, Row]]] = {}
    block_of: dict[int, int] = {}
    for i, block in zip(eligible, blocks, strict=True):
        block_of[groups[i]] = block
        tokens = _data(rows[i])["token_count"]
        picks.setdefault(groups[i], {}).setdefault(arm_of[i], (tokens, rows[i]))
    units = [_Unit(next(iter(families[g])), block_of[g], found) for g, found in picks.items()]

    by_family: dict[str, list[_Unit]] = {
        family: []
        for family in sorted(
            {f for i, row in enumerate(rows) if i not in own for f in _families(row)}
        )
    }
    for unit in units:
        by_family[unit.family].append(unit)
    names: dict[str, set[str]] = {}
    for i in eligible:
        names.setdefault(_family(rows[i]), set()).add(_key(_data(rows[i])["problem_family"]))
    capacity = {family: _share(found)[0] for family, found in by_family.items()}
    renamed = [family for family in by_family if len(names.get(family, ())) > 1]
    short = [family for family, most in capacity.items() if most < (rows_per_family or 1)]
    quotas = {
        family: rows_per_family or most
        for family, most in capacity.items()
        if family not in short and family not in renamed
    }
    teachers = [
        Counter(_teacher(rows[i]) for i in eligible if arm_of[i] == a) for a in range(len(_ARMS))
    ]
    report: Row = {
        "schema_version": 1,
        "tolerance": float(tolerance),
        "tolerance_metric": "(max - min) / max over the three arm token totals",
        "rows_per_family": rows_per_family,
        "allow_convergent": allow_convergent,
        "inputs": {
            **{
                arm: {"rows": len(arms[arm]), "set_sha256": _digest_rows(arms[arm])}
                for arm in _ARMS
            },
            "held_out_repo": {
                "rows": len(held_out_repo),
                "set_sha256": _digest_rows(held_out_repo),
            },
            "held_out_harness": {
                "rows": len(held_out_harness),
                "set_sha256": _digest_rows(held_out_harness),
            },
            "router_events": {
                "rows": len(router_events),
                "set_sha256": _digest_rows(router_events),
            },
        },
        "rejected": {
            arm: dict(
                sorted(
                    Counter(
                        r for r, a in zip(reasons, arm_of, strict=True) if r and _ARMS[a] == arm
                    ).items()
                )
            )
            for arm in _ARMS
        },
        # Rows of the arm files that held-out data reaches, directly or through other rows.
        # Rows whose own labels keep them out of training count as held-out data here.
        # The rest are not reached by identifiers alone, so a common reply, call or edit is
        # what rejects them. The last counts are rows that each kind reaches by itself.
        "firewall": {
            "linked_rows": len(tainted),
            "linked_only_by_reply": len(tainted - tainted_by_id),
            "linked_by_text": len(reached(links.by_text, held) - tainted_by_id),
            "linked_by_calls": len(reached(links.by_calls, held) - tainted_by_id),
            "linked_by_edits": len(reached(links.by_edits, held) - tainted_by_id),
            "eligible_rows_lost_to_replies": len(lost),
        },
        # Otherwise usable rows that one arm at most can draw on, because rows of another arm
        # give the same answer or make the same edit. Rows tied by identifiers are left out.
        # The counts ignore reasoning, so with ``allow_convergent`` some tied rows are usable.
        "shared_between_arms": {
            **{name: len(found) for name, found in ties.items()},
            "answer_blocks": len(set(tied_by_answer.values())),
            "edit_blocks": len(set(tied_by_edit.values())),
        },
        "eligible_rows": {arm: grouped[a] for a, arm in enumerate(_ARMS)},
        "teachers": {arm: dict(sorted(teachers[a].items())) for a, arm in enumerate(_ARMS)},
        "unverified_arm": {
            "rejected_as_verified": sum(reason == _LABELLED_VERIFIED for reason in reasons),
            "note": "If passing rows of this arm are labelled witness_verified true upstream, "
            "they are rejected here and the arm is biased towards failures.",
        },
        "max_rows_per_family": MAX_ROWS_PER_FAMILY,
        # Lists of objects, because a family name used as a key can look like a credential.
        "families": [
            {
                "family": family,
                "capacity": capacity[family],
                "target_rows_per_arm": quotas.get(family, 0),
                "problem_family_names": len(names.get(family, ())),
                "answer_groups": len({unit.block for unit in found}),
                **{
                    name: sum(_family(rows[i]) == family for i in tied)
                    for name, tied in ties.items()
                },
                "independent_rows": {
                    arm: sum(a in unit.picks for unit in found) for a, arm in enumerate(_ARMS)
                },
            }
            for family, found in by_family.items()
        ],
        "infeasible_families": [
            {
                "family": family,
                "reason": "inconsistent_names" if family in renamed else "too_few_rows",
            }
            for family in by_family
            if family not in quotas
        ],
    }
    shared = sorted(teachers[1] | teachers[2])
    if len(shared) > 1:
        raise _infeasible(
            f"the unverified and verified arms mix teachers ({_listed(shared)}): split both "
            "files by served_model and match each teacher separately",
            report,
        )
    if renamed and not drop_families:
        raise _infeasible(
            f"problem_family is spelled in several ways in: {_listed(renamed)}", report
        )
    if short and not drop_families:
        raise _infeasible(
            f"too few independent rows, distinct answers or edits in: {_listed(short)}", report
        )
    if not quotas:
        raise _infeasible("no problem family can serve all three arms", report)

    search = _Search(units, quotas)
    steps, stopped = search.run(max_steps)
    chosen: dict[str, list[Row]] = {arm: [] for arm in _ARMS}
    for u, a in search.owner.items():
        chosen[_ARMS[a]].append(units[u].picks[a][1])
    chosen = {arm: sorted(found, key=_digest) for arm, found in chosen.items()}
    blobs = {arm: _encode_rows(found) for arm, found in chosen.items()}
    # Everything reported and checked from here on is read back from the output bytes.
    final = {
        arm: [cast(Row, json.loads(line)) for line in blob.splitlines()]
        for arm, blob in blobs.items()
    }
    totals = {arm: sum(_data(r)["token_count"] for r in found) for arm, found in final.items()}
    spread = max(totals.values()) - min(totals.values())
    report |= {
        "arms": {
            arm: {
                "file": ARM_FILES[arm],
                "rows": len(final[arm]),
                "tokens": totals[arm],
                "distinct_answers": len(
                    {answer for r in final[arm] for answer in _speech(_data(r)).answers}
                ),
                "teachers": dict(sorted(Counter(map(_teacher, final[arm])).items())),
                "unselected_rows": grouped[a] - len(final[arm]),
                "sha256": hashlib.sha256(blobs[arm]).hexdigest(),
            }
            for a, arm in enumerate(_ARMS)
        },
        "spread": spread,
        "tolerance_achieved": spread / max(totals.values()),
        "exact_match": spread == 0,
        "search": {"steps": steps, "max_steps": max_steps, "stopped": stopped},
    }
    if not _within(list(totals.values()), tolerance):
        why = "no better swap found" if stopped == "local_optimum" else "work limit reached"
        raise _infeasible(f"token spread above tolerance, search ended: {stopped} ({why})", report)
    verify_match(
        final, held_out_repo, held_out_harness, tolerance, allow_convergent=allow_convergent
    )
    return MatchResult(chosen, _checked({**report, "status": "matched"}))


def _unique(items: list[tuple[str, Any]]) -> Row:
    if len(dict(items)) != len(items):
        raise ValueError("duplicate JSON keys")
    return dict(items)


def _finite(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("non-finite number")
    return value


def _refuse_symlinks(path: Path, role: str) -> None:
    try:
        refuse_symlinks_in_path(path)
    except ValueError:
        raise ValueError(f"{role}: refusing a symlink in the path") from None


def _read(path: Path, role: str, max_rows: int) -> list[Row]:
    """Read bounded strict JSONL. Any malformed line refuses the whole file.

    Errors name the file's ``role``, because a caller's path may hold a credential.
    """
    _refuse_symlinks(path, role)
    try:
        stream = open_bounded_regular_stream(
            path,
            max_bytes=MAX_FILE_BYTES,
            refuse_ancestor_symlinks=False,
        )
    except OSError as exc:
        raise ValueError(f"{role}: cannot open: {exc.strerror}") from None
    except ValueError:
        raise ValueError(f"{role}: not a regular file of at most {MAX_FILE_BYTES} bytes") from None
    rows: list[Row] = []
    with stream:
        while line := stream.readline(MAX_LINE_BYTES + 1):
            where = f"{role}:{len(rows) + 1}"
            if len(line) > MAX_LINE_BYTES or len(rows) >= max_rows:
                raise ValueError(f"{where}: over {MAX_LINE_BYTES} bytes or {max_rows} rows")
            try:
                obj: object = json.loads(
                    line.decode(),
                    object_pairs_hook=_unique,
                    parse_float=_finite,
                    parse_constant=_finite,
                )
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"{where}: invalid JSON row") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{where}: expected a JSON object")
            rows.append(cast(Row, obj))
    return rows


def match_files(
    source: Path,
    events: Path,
    out: Path,
    *,
    tolerance: Fraction = DEFAULT_TOLERANCE,
    rows_per_family: int | None = None,
    drop_families: bool = False,
    allow_convergent: bool = False,
) -> Row:
    """Match the arm files in ``source`` and publish them with a report as a new directory.

    ``source`` holds the five files ``build_ablation`` reads. Only the three arm files are
    written, under the same names. ``out`` appears complete or not at all, and an existing
    path is never replaced.
    """
    if out.name in ("", ".", "..") or ".." in out.parts:
        raise ValueError("invalid output path")
    if ".." in source.parts or ".." in events.parts:
        raise ValueError("invalid input path")
    _refuse_symlinks(out, "output")
    if out.exists():
        raise ValueError("output already exists")
    result = match_arms(
        {arm: _read(source / file, file, MAX_ROWS) for arm, file in ARM_FILES.items()},
        _read(source / HELD_OUT_FILES[0], HELD_OUT_FILES[0], MAX_ROWS),
        _read(source / HELD_OUT_FILES[1], HELD_OUT_FILES[1], MAX_ROWS),
        _read(events, "router events", MAX_EVENTS),
        tolerance=tolerance,
        rows_per_family=rows_per_family,
        drop_families=drop_families,
        allow_convergent=allow_convergent,
    )
    files = {ARM_FILES[arm]: _encode_rows(rows) for arm, rows in result.arms.items()}
    files[REPORT_FILE] = (_json(result.report, ensure_ascii=True) + "\n").encode()
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{out.name}.", dir=out.parent))
    try:
        for name, blob in files.items():
            write_new_file_nofollow(staging, name, blob, mode=0o644)
        fsync_dir_nofollow(staging)
        atomic_place_new(staging, out)
        with suppress(OSError):
            fsync_dir_nofollow(out.parent)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return result.report
