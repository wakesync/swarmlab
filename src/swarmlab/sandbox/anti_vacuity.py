"""Surface B/C anti-vacuity gating for the independent Witness.

A verifier that exits 0 is not, on its own, evidence that a candidate proved
anything. This module provides the pure checks the Witness layers on top of a
passing run before it may emit ``Verdict.PASS``:

- **Fail-closed target verdicts.** Every expected verification target must be
  observed as :attr:`TargetVerdict.PASSED`. A missing target, a ``FAILED``
  target, an ``INFRA_FAIL`` target, or any value that is not a
  :class:`TargetVerdict` fails closed. There is no ``bool | None`` tri-state.
- **Surface B static checks.** Candidate Dafny text (a unified diff or a whole
  file) must not introduce proof cheats (``assume false``, ``{:axiom}``,
  ``{:verify false}``, ``decreases *``), and spec-binding ``ensures`` clauses
  listed in :class:`AntiVacuityConfig` must stay intact. Comments and string
  literals are stripped by a single-pass scanner so a cheat cannot hide behind
  comment-ordering tricks, and a cheat inside a real comment is not flagged.
- **Surface C hostile mutants.** :attr:`AntiVacuityConfig.hostile_commands`
  run through the same Witness backend. Only a declared, trusted checker can
  report admission or rejection. Incomplete judgments fail closed as errors.

Everything in this module is pure: no subprocesses, no network, no filesystem.
Diagnostics are bounded by :attr:`AntiVacuityConfig.max_diagnostic_bytes` and
never echo candidate source text, only file paths, line numbers, and rule names.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import re
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from functools import partial
from typing import cast

from swarmlab.contracts.fp2 import FP2_CORE, FP2_FAST, FP2_GPU, FP2_INDEX, FP2_PLAN
from swarmlab.contracts.witness_output import require_hostile_command

__all__ = [
    "AntiVacuityConfig",
    "AntiVacuityReport",
    "TargetVerdict",
    "bound_diagnostic",
    "check_static_anti_vacuity",
    "check_workspace_anti_vacuity",
    "evaluate_expected_targets",
    "parse_target_verdicts",
    "strip_dafny_comments",
]

_MIN_DIAGNOSTIC_BYTES = 64
_TRUNCATION_MARKER = "...[truncated]"
_TARGET_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,255}$")


class TargetVerdict(StrEnum):
    """Per-target verification outcome. Anything other than PASSED fails closed."""

    PASSED = "passed"
    FAILED = "failed"
    INFRA_FAIL = "infra_fail"


def _safe_name(name: str) -> str:
    return name if _TARGET_NAME.fullmatch(name) else "<invalid target name>"


def evaluate_expected_targets(
    expected_targets: Sequence[str],
    observed: Mapping[str, TargetVerdict],
    *,
    require_targets: bool = True,
) -> tuple[bool, tuple[str, ...]]:
    """Return ``(all_passed, reasons)`` for ``expected_targets``, failing closed.

    A target passes only when ``observed[target]`` is exactly
    :attr:`TargetVerdict.PASSED`. Missing targets, ``FAILED``, ``INFRA_FAIL``,
    and values that are not :class:`TargetVerdict` members all fail. An empty
    ``expected_targets`` fails when ``require_targets`` is True (the default),
    because "nothing was expected" must never read as "everything passed".
    Duplicate expected names are rejected so a list cannot pad itself.
    """
    reasons: list[str] = []
    if not expected_targets:
        if require_targets:
            reasons.append("no expected targets configured")
        return (not reasons, tuple(reasons))
    seen: set[str] = set()
    for target in expected_targets:
        label = _safe_name(target)
        if target in seen:
            reasons.append(f"duplicate expected target {label}")
            continue
        seen.add(target)
        verdict = cast(object, observed.get(target))
        if verdict is None:
            reasons.append(f"expected target {label} missing")
        elif not isinstance(verdict, TargetVerdict):
            reasons.append(f"expected target {label} has a non-verdict value")
        elif verdict is not TargetVerdict.PASSED:
            reasons.append(f"expected target {label} {verdict.value}")
    return (not reasons, tuple(reasons))


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def parse_target_verdicts(stdout: str) -> dict[str, TargetVerdict]:
    """Extract ``{"targets": {name: verdict}}`` from verifier stdout.

    Unknown verdict strings map to :attr:`TargetVerdict.INFRA_FAIL` (fail
    closed). Unparseable output, duplicate JSON keys at any depth, a missing ``targets`` key, or a non-object
    ``targets`` value yields an empty mapping, which makes every expected
    target count as missing.
    """
    try:
        obj: object = json.loads(stdout, object_pairs_hook=_unique_pairs)
    except (ValueError, RecursionError):
        return {}
    if not isinstance(obj, dict):
        return {}
    targets = cast(dict[str, object], obj).get("targets")
    if not isinstance(targets, dict):
        return {}
    out: dict[str, TargetVerdict] = {}
    for name, raw in cast(dict[str, object], targets).items():
        try:
            out[name] = TargetVerdict(raw) if isinstance(raw, str) else TargetVerdict.INFRA_FAIL
        except ValueError:
            out[name] = TargetVerdict.INFRA_FAIL
    return out


@dataclass(frozen=True)
class AntiVacuityConfig:
    """Per-problem anti-vacuity policy for :func:`swarmlab.sandbox.verify_attempt`."""

    forbid_dafny_cheats: bool = True
    required_ensures: tuple[str, ...] = ()
    hostile_commands: tuple[tuple[str, ...], ...] = ()
    expected_targets: tuple[str, ...] = ()
    max_diagnostic_bytes: int = 4096
    fp2_problem: str | None = None

    def __post_init__(self) -> None:
        if self.max_diagnostic_bytes < _MIN_DIAGNOSTIC_BYTES:
            raise ValueError(f"max_diagnostic_bytes must be >= {_MIN_DIAGNOSTIC_BYTES}")
        for clause in self.required_ensures:
            if not _normalize(strip_dafny_comments(clause)).startswith("ensures "):
                raise ValueError("required_ensures entries must be 'ensures <expr>' clauses")
        for index, command in enumerate(self.hostile_commands):
            if not command or not all(arg for arg in command):
                raise ValueError("hostile_commands entries must be non-empty argv tuples")
            require_hostile_command(command, index)
        if len(set(self.expected_targets)) != len(self.expected_targets):
            raise ValueError("expected_targets must be unique")


@dataclass(frozen=True)
class AntiVacuityReport:
    """Structured Surface B verdict with bounded, source-free diagnostics."""

    ok: bool
    violations: tuple[str, ...]
    diagnostics: str


def bound_diagnostic(text: str, max_bytes: int) -> str:
    """Truncate ``text`` to at most ``max_bytes`` UTF-8 bytes on a character boundary."""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    room = max(0, max_bytes - len(_TRUNCATION_MARKER))
    return encoded[:room].decode("utf-8", errors="ignore") + _TRUNCATION_MARKER


def _report(violations: Sequence[str], config: AntiVacuityConfig) -> AntiVacuityReport:
    items = tuple(violations)
    return AntiVacuityReport(
        ok=not items,
        violations=items,
        diagnostics=bound_diagnostic("; ".join(items), config.max_diagnostic_bytes),
    )


# Comment and string stripping -------------------------------------------------


_CHAR_LITERAL = re.compile(r"'(?:\\.|[^'\\\n])'")


def _blank(text: str) -> str:
    return "".join("\n" if c == "\n" else " " for c in text)


def _string_end(text: str, start: int) -> int | None:
    """Index just past the closing quote of a regular string, or None.

    A regular string may not span lines, so a newline (escaped or not) or EOF
    before the closing quote means the literal is unterminated.
    """
    j, n = start, len(text)
    while j < n:
        c = text[j]
        if c == "\n":
            return None
        if c == '"':
            return j + 1
        if c == "\\":
            if j + 1 >= n or text[j + 1] == "\n":
                return None
            j += 2
        else:
            j += 1
    return None


def _verbatim_end(text: str, start: int) -> int | None:
    """Index just past the closing quote of a verbatim ``@"..."`` string, or None.

    Backslash is literal, ``""`` is an escaped quote, and newlines are allowed.
    """
    j, n = start, len(text)
    while j < n:
        if text[j] == '"':
            if j + 1 < n and text[j + 1] == '"':
                j += 2
                continue
            return j + 1
        j += 1
    return None


def _block_end(text: str, start: int) -> int | None:
    """Index just past the ``*/`` closing a comment whose body starts at ``start``, or None."""
    depth, j, n = 1, start, len(text)
    while j < n:
        if text.startswith("/*", j):
            depth, j = depth + 1, j + 2
        elif text.startswith("*/", j):
            depth, j = depth - 1, j + 2
            if not depth:
                return j
        else:
            j += 1
    return None


def _block_ends(text: str, start: int) -> list[int | None]:
    """``_block_end(text, start + k)`` at every index ``k``, in one right-to-left pass.

    A nested opener resumes just past its own close, whose answer is already known.
    Every offset is kept because ``/*/`` and ``*/*`` tokenize differently by start.
    """
    n = len(text)
    ends: list[int | None] = [None] * (n - start + 1)
    for j in range(n - 2, start - 1, -1):
        if text.startswith("*/", j):
            ends[j - start] = j + 2
        elif text.startswith("/*", j):
            inner = ends[j + 2 - start]
            ends[j - start] = None if inner is None else ends[inner - start]
        else:
            ends[j - start] = ends[j + 1 - start]
    return ends


def _is_ident(ch: str) -> bool:
    return ch.isalnum() or ch in "_'?"


def strip_dafny_comments(text: str) -> str:
    """Replace Dafny comments with spaces in one left-to-right pass.

    Handles ``//`` line comments, nested ``/* ... */`` block comments,
    double-quoted string literals, verbatim ``@"..."`` string literals (which
    may span lines and escape a quote as ``""``), and char literals (so
    ``"//"`` does not open a comment). Literal contents are blanked as well, because a cheat spelled
    inside a string is not a cheat. Newlines are preserved so line numbers survive.

    An unterminated block comment or string literal is NOT stripped: the
    remaining text stays visible to the cheat scanner. That only ever adds findings (fail closed);
    stripping to the end could let a diff fragment hide real code.

    Linear in ``len(text)``: a terminated token is consumed whole, and failed
    lookaheads are never repeated. The first unterminated block comment tabulates
    every later one. An unterminated regular string saw only escaped quotes up to
    the end of its line, so a string opened at any of them is unterminated too. An
    unterminated verbatim string saw only even runs of quotes, so any later ``@"``
    closes within its own run and this can happen only once.
    """
    out: list[str] = []
    i, n = 0, len(text)
    block_ends: list[int | None] | None = None
    block_base = 0
    open_until = 0  # Regular strings starting before this offset are unterminated.
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            end = text.find("\n", i)
            end = n if end < 0 else end
            out.append(" " * (end - i))
            i = end
        elif ch == "/" and nxt == "*":
            if block_ends is None:
                end = _block_end(text, i + 2)
                if end is None:
                    block_base = i + 2
                    block_ends = _block_ends(text, block_base)
            else:
                end = block_ends[i + 2 - block_base]
            if end is None:
                out.append(ch)
                i += 1
                continue
            out.append(_blank(text[i:end]))
            i = end
        elif ch == "@" and nxt == '"':
            end = _verbatim_end(text, i + 2)
            if end is None:
                out.append('@"')
                i += 2
                continue
            out.append('@"' + _blank(text[i + 2 : end - 1]) + '"')
            i = end
        elif ch == '"':
            end = None if i < open_until else _string_end(text, i + 1)
            if end is None:
                if i >= open_until:
                    newline = text.find("\n", i)
                    open_until = n if newline < 0 else newline
                out.append(ch)
                i += 1
                continue
            out.append('"' + _blank(text[i + 1 : end - 1]) + '"')
            i = end
        elif ch == "'" and (i == 0 or not _is_ident(text[i - 1])):
            match = _CHAR_LITERAL.match(text, i)
            if match is None:
                out.append(ch)
                i += 1
            else:
                out.append("'" + _blank(match.group(0)[1:-1]) + "'")
                i = match.end()
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _normalize(text: str) -> str:
    return " ".join(text.split())


_CHEATS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("assume false", re.compile(r"\bassume\b(?:\s*\{[^{}]*\})*[\s(]*false\b")),
    ("requires false", re.compile(r"\brequires\b(?:\s*\{[^{}]*\})*[\s(]*false\b")),
    ("{:extern} attribute", re.compile(r"\{\s*:\s*extern\b")),
    ("{:options} attribute", re.compile(r"\{\s*:\s*options\b")),
    ("{:axiom} attribute", re.compile(r"\{\s*:\s*axiom\b")),
    ("{:verify false} attribute", re.compile(r"\{\s*:\s*verify\s+false\s*\}")),
    ("decreases *", re.compile(r"\bdecreases\s*\*")),
)

_CLAUSE_BOUNDARY = re.compile(
    r"\s*(?:$|[{};]|(?:ensures|requires|modifies|reads|decreases|invariant)\b)"
)


def _cheat_findings(code: str, where: str, line_numbers: Sequence[int] | None) -> list[str]:
    findings: list[str] = []
    for name, pattern in _CHEATS:
        # Matches ascend, so count only the newlines since the previous one.
        offset_line = counted = 0
        for match in pattern.finditer(code):
            offset_line += code.count("\n", counted, match.start())
            counted = match.start()
            if line_numbers is not None and offset_line < len(line_numbers):
                line = line_numbers[offset_line]
            else:
                line = offset_line + 1
            findings.append(f"forbidden {name} in {where} line {line}")
    return findings


def _has_intact_clause(code: str, clause: str) -> bool:
    """True when the normalized clause appears whole, not as a weakened prefix."""
    haystack = _normalize(code)
    needle = _normalize(strip_dafny_comments(clause))
    start = 0
    while True:
        index = haystack.find(needle, start)
        if index < 0:
            return False
        before_ok = index == 0 or not (haystack[index - 1].isalnum() or haystack[index - 1] == "_")
        if before_ok and _CLAUSE_BOUNDARY.match(haystack, index + len(needle)):
            return True
        start = index + 1


def _contains_clause(code: str, clause: str) -> bool:
    return _normalize(strip_dafny_comments(clause)) in _normalize(code)


# Unified diff parsing -----------------------------------------------------------

_HUNK = re.compile(r"^@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


@dataclass
class _FileDelta:
    path: str
    added: list[str]
    added_lines: list[int]
    removed: list[str]


def _diff_target(header: str) -> str:
    raw = header[4:].split("\t", 1)[0].strip()
    if raw.startswith('"') and raw.endswith('"') and len(raw) >= 2:
        raw = raw[1:-1]
    return raw[2:] if raw.startswith(("a/", "b/")) else raw


def _looks_like_diff(text: str) -> bool:
    lines = text.splitlines()
    return any(line.startswith("@@ ") for line in lines) and any(
        line.startswith("+++ ") for line in lines
    )


def _parse_diff(text: str) -> tuple[list[_FileDelta], list[str]]:
    deltas: list[_FileDelta] = []
    errors: list[str] = []
    old_path = ""
    current: _FileDelta | None = None
    old_left = new_left = 0
    new_line = 0
    for raw in text.splitlines():
        if old_left > 0 or new_left > 0:
            tag, body = raw[:1], raw[1:]
            if tag == " " or raw == "":
                old_left, new_left, new_line = old_left - 1, new_left - 1, new_line + 1
            elif tag == "-":
                old_left -= 1
                if current is not None:
                    current.removed.append(body)
            elif tag == "+":
                new_left -= 1
                if current is not None:
                    current.added.append(body)
                    current.added_lines.append(new_line)
                new_line += 1
            elif tag == "\\":
                continue
            else:
                errors.append("malformed hunk body")
                old_left = new_left = 0
            continue
        if raw.startswith("--- "):
            old_path = _diff_target(raw)
        elif raw.startswith("+++ "):
            new_path = _diff_target(raw)
            path = old_path if new_path == "/dev/null" else new_path
            current = _FileDelta(path, [], [], [])
            deltas.append(current)
        elif raw.startswith("@@"):
            match = _HUNK.match(raw)
            if match is None or current is None:
                errors.append("malformed hunk header")
                continue
            old_left = int(match.group(1)) if match.group(1) is not None else 1
            new_line = int(match.group(2))
            new_left = int(match.group(3)) if match.group(3) is not None else 1
    if old_left > 0 or new_left > 0:
        errors.append("truncated hunk")
    return deltas, errors


def _is_dafny(path: str) -> bool:
    return path.casefold().endswith(".dfy")


_SIMD = frozenset(f"proved/fast/{name}.rs" for name in ("simd_clmul", "heap", "par", "simd"))
_FAST_PREFIX = "proved/fast/"
_TEST_MARKER = re.compile(r"#\s*\[\s*(?:test\b|cfg\s*\(\s*test\s*\))")
# Possessive runs: two adjacent ``\s*`` backtrack quadratically on a long blank run, and
# a repeated group ending in one backtracks exponentially on ``:: :: ::``. The group
# itself still backtracks, because ``#[ignore::x]`` must match on ``ignore``.
_FORBIDDEN_TEST_ATTR = re.compile(
    r"#\s*+(?:!\s*+)?\[\s*+(?:\w*+\s*+::\s*+)*"
    r"(?:cfg\s*\(|cfg_attr\s*\(|should_panic\b|ignore\b)"
)
# A complete outer platform gate, e.g. ``#[cfg(not(target_os = "linux"))]``. The
# pinned sources use these on ordinary code, so one on an added line says nothing
# about tests by itself. Everything else (``any()``, features, ``cfg_attr``, inner
# attributes, unfinished fragments) stays forbidden.
_PLATFORM_CFG = r'target_(?:os|arch)\s*=\s*"[a-z0-9_]+"\s*'
_PLATFORM_CFG_ATTR = re.compile(
    r"#\s*\[\s*cfg\s*\(\s*(?:" + _PLATFORM_CFG + r"|not\s*\(\s*" + _PLATFORM_CFG + r"\)\s*)\)\s*\]"
)
_EXT_MOD = re.compile(r"\bmod\s+[A-Za-z_]\w*\s*;")
_PUB = re.compile(r"\bpub(?!\w)(\s*\()?")
_FAST_BANNED = re.compile(
    r"\b(?:println|print|eprintln|eprint|write|writeln|dbg|asm|global_asm|naked_asm|"
    r"include(?:_bytes|_str)?|env|option_env|macro_rules)\s*!"
    r"|\b(?:io|process|env|fs|net|libc)\s*::|\b(?:abort|exit)\s*\("
    r"|\b(?:host|mmap|madvise|extern|syscall|no_mangle|export_name|link_section|link|global_allocator|no_implicit_prelude)\b"
    r"|(?:\[|,)\s*used\b(?=\s*[\](,])|(?:\[|,)\s*path\s*=(?!=)|\bmacro\s+[\w$]"
    r"|\bsafe\s+fn\b",
    re.S,
)
# A lookahead, so that ``fn fn a()`` still offers its second ``fn``.
_FN_NAME = re.compile(r"\bfn(?=(\s+[A-Za-z_]\w*+\s*+))")
_RETURN_STOP = re.compile(r"[;{\[]")

# Rust 2024 Pattern_White_Space (excluding \t, \n, \r, ' ' which stay verbatim).
_RUST_WS_NORMALIZE = frozenset("\x0b\x0c\u0085\u200e\u200f\u2028\u2029")
_RUST_WS = frozenset("\t\n\r ") | _RUST_WS_NORMALIZE
_RUST_PUNCT = frozenset(";,()[]{}@#~?:$=!<>-&|+*/^%.")
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
_RUST_RAW_FORBIDDEN = frozenset(("_", "crate", "self", "super", "Self"))
_RUST_RAW_LIFETIME_FORBIDDEN = _RUST_RAW_FORBIDDEN | frozenset(("static",))
_RUST_CHAR_ESCAPES = frozenset("\\'\"nrt0")


def _has_bare_cr(text: str) -> bool:
    """True when ``text`` contains a ``\\r`` not immediately followed by ``\\n``."""
    return "\r" in text and "\r" in text.replace("\r\n", "")


def _is_rust_id_start(ch: str) -> bool:
    """Rust XID_Start or ``_`` (matches ``rustc_lexer::is_id_start``).

    Uses Python's Unicode table via ``str.isidentifier()``; newer Unicode code
    points absent from Python's table (e.g. U+1C89) fail closed.
    """
    return (
        ("a" <= ch <= "z")
        or ("A" <= ch <= "Z")
        or ch == "_"
        or (ord(ch) >= 128 and ch.isidentifier())
    )


def _is_rust_id_continue(ch: str) -> bool:
    """Rust XID_Continue, including combining marks (matches ``rustc_lexer::is_id_continue``)."""
    return (
        ("a" <= ch <= "z")
        or ("A" <= ch <= "Z")
        or ("0" <= ch <= "9")
        or ch == "_"
        or (ord(ch) >= 128 and ("a" + ch).isidentifier())
    )


def _consume_rust_ident(source: str, start: int) -> int:
    n = len(source)
    j = start
    while j < n and _is_rust_id_continue(source[j]):
        j += 1
    return j


def _consume_rust_suffix(source: str, pos: int) -> int | None:
    if pos < len(source) and _is_rust_id_start(source[pos]):
        end = _consume_rust_ident(source, pos + 1)
        if source[pos:end] == "_":
            return None
        return end
    return pos


def _is_rust_line_doc_comment(source: str, start: int) -> bool:
    """Whether ``//...`` at ``start`` is a Rust line doc comment (``///`` or ``//!``).

    Matches ``rustc_lexer``: ``//!`` is always an inner doc comment; ``///`` is an
    outer doc comment unless followed by a fourth ``/`` (``////`` is ordinary).
    """
    n = len(source)
    if start + 2 >= n:
        return False
    third = source[start + 2]
    if third == "!":
        return True
    if third == "/":
        return start + 3 >= n or source[start + 3] != "/"
    return False


def _is_rust_block_doc_comment(source: str, start: int) -> bool:
    """Whether ``/*...`` at ``start`` is a Rust block doc comment (``/**`` or ``/*!``).

    Matches ``rustc_lexer``: ``/*!`` (including ``/*!*/``) is always an inner doc
    comment; ``/**`` is an outer doc comment unless followed by ``*`` or ``/``
    (so ``/**/`` and ``/***/`` are ordinary comments).
    """
    n = len(source)
    if start + 2 >= n:
        return False
    third = source[start + 2]
    if third == "!":
        return True
    if third == "*":
        return start + 3 >= n or source[start + 3] not in ("*", "/")
    return False


def _rust_block_comment_end(source: str, start: int) -> int | None:
    """Index just past the matching ``*/`` of a nested Rust block comment, or None."""
    n = len(source)
    depth = 1
    j = start + 2
    while j < n and depth > 0:
        if source.startswith("/*", j):
            depth += 1
            j += 2
        elif source.startswith("*/", j):
            depth -= 1
            j += 2
        else:
            j += 1
    return j if depth == 0 else None


def _rust_shebang_end(source: str, start: int) -> int | None:
    """End of a Rust file shebang at ``start`` (matching ``rustc_lexer::strip_shebang``).

    ``#!`` followed by optional Rust whitespace and ordinary (non-doc) comments
    and then ``[`` is an inner attribute (returns None); anything else,
    including any doc comment (``///``, ``//!``, ``/** ... */``, ``/*! ... */``)
    before ``[``, strips up to ``\\n`` or EOF.
    """
    n = len(source)
    k = start + 2
    while k < n:
        ch = source[k]
        if ch in _RUST_WS:
            k += 1
        elif source.startswith("//", k):
            if _is_rust_line_doc_comment(source, k):
                break
            nl = source.find("\n", k + 2)
            k = n if nl < 0 else nl
        elif source.startswith("/*", k):
            if _is_rust_block_doc_comment(source, k):
                break
            end = _rust_block_comment_end(source, k)
            if end is None:
                break
            k = end
        else:
            break
    if k < n and source[k] == "[":
        return None
    nl = source.find("\n", start + 2)
    return n if nl < 0 else nl


def _rust_unicode_escape_end(source: str, u_idx: int) -> tuple[int, int] | None:
    """Parse ``u{...}`` starting at ``u``; return ``(end_idx, codepoint)`` or None."""
    n = len(source)
    if u_idx + 1 >= n or source[u_idx + 1] != "{":
        return None
    j = u_idx + 2
    if j >= n or source[j] not in _HEX_DIGITS:
        return None
    digits: list[str] = []
    while j < n and source[j] != "}":
        ch = source[j]
        if ch in _HEX_DIGITS:
            digits.append(ch)
        elif ch != "_":
            return None
        j += 1
    if j >= n or source[j] != "}" or not (1 <= len(digits) <= 6):
        return None
    codepoint = int("".join(digits), 16)
    if codepoint > 0x10FFFF or 0xD800 <= codepoint <= 0xDFFF:
        return None
    return j + 1, codepoint


def _rust_string_end(source: str, quote_idx: int, *, kind: str = "str") -> int | None:
    """Index just past the closing ``"`` of a Rust cooked string/byte/C string, or None."""
    n = len(source)
    j = quote_idx + 1
    while j < n:
        ch = source[j]
        if ch == '"':
            return j + 1
        if ch == "\\":
            j += 1
            if j >= n:
                return None
            esc = source[j]
            if esc == "\n":
                j += 1
            elif esc == "\r":
                if j + 1 < n and source[j + 1] == "\n":
                    j += 2
                else:
                    return None
            elif esc in _RUST_CHAR_ESCAPES:
                if kind == "cstr" and esc == "0":
                    return None
                j += 1
            elif esc == "x":
                if (
                    j + 2 >= n
                    or source[j + 1] not in _HEX_DIGITS
                    or source[j + 2] not in _HEX_DIGITS
                ):
                    return None
                if kind == "str" and source[j + 1] not in "01234567":
                    return None
                if kind == "cstr" and source[j + 1] == "0" and source[j + 2] == "0":
                    return None
                j += 3
            elif esc == "u" and kind != "byte":
                parsed = _rust_unicode_escape_end(source, j)
                if parsed is None:
                    return None
                j, codepoint = parsed
                if kind == "cstr" and codepoint == 0:
                    return None
            else:
                return None
        elif ch == "\r":
            if j + 1 < n and source[j + 1] == "\n":
                j += 2
            else:
                return None
        elif (ch == "\x00" and kind == "cstr") or (kind == "byte" and ord(ch) >= 128):
            return None
        else:
            j += 1
    return None


def _rust_char_end(source: str, quote_idx: int, *, byte: bool) -> int | None:
    """Index just past the closing ``'`` of a Rust char or byte literal, or None."""
    n = len(source)
    j = quote_idx + 1
    if j >= n:
        return None
    if source[j] == "\\":
        j += 1
        if j >= n:
            return None
        esc = source[j]
        if esc in _RUST_CHAR_ESCAPES:
            j += 1
        elif esc == "x":
            if j + 2 >= n or source[j + 1] not in _HEX_DIGITS or source[j + 2] not in _HEX_DIGITS:
                return None
            if not byte and source[j + 1] not in "01234567":
                return None
            j += 3
        elif esc == "u" and not byte:
            parsed = _rust_unicode_escape_end(source, j)
            if parsed is None:
                return None
            j, _ = parsed
        else:
            return None
    else:
        ch = source[j]
        if ch in ("'", "\\", "\n", "\r", "\t") or (byte and ord(ch) >= 128):
            return None
        j += 1
    return j + 1 if j < n and source[j] == "'" else None


def _rust_number_end(source: str, start: int) -> int | None:
    """Index just past a Rust numeric literal (including optional suffix), or None."""
    n = len(source)
    j = start
    if source[j] == "0" and j + 1 < n and source[j + 1] in ("b", "o", "x"):
        base = source[j + 1]
        j += 2
        valid = "01" if base == "b" else ("01234567" if base == "o" else _HEX_DIGITS)
        digits = 0
        while j < n and (source[j] in valid or source[j] == "_"):
            if source[j] != "_":
                digits += 1
            j += 1
        if digits == 0 or (j < n and source[j].isascii() and source[j].isdigit()):
            return None
        if j < n and source[j] == ".":
            after_dot = source[j + 1] if j + 1 < n else ""
            if after_dot != "." and not (after_dot and _is_rust_id_start(after_dot)):
                return None
        if base != "x" and j < n and source[j] in ("e", "E"):
            return None
        return _consume_rust_suffix(source, j)
    while j < n and ((source[j].isascii() and source[j].isdigit()) or source[j] == "_"):
        j += 1
    if j < n and source[j] == ".":
        after_dot = source[j + 1] if j + 1 < n else ""
        if after_dot.isascii() and after_dot.isdigit():
            j += 1
            while j < n and ((source[j].isascii() and source[j].isdigit()) or source[j] == "_"):
                j += 1
        elif after_dot != "." and not (after_dot and _is_rust_id_start(after_dot)):
            return j + 1
    if j < n and source[j] in ("e", "E"):
        j += 1
        if j < n and source[j] in ("+", "-"):
            j += 1
        exp_digits = 0
        while j < n and ((source[j].isascii() and source[j].isdigit()) or source[j] == "_"):
            if source[j] != "_":
                exp_digits += 1
            j += 1
        if exp_digits == 0:
            return None
    return _consume_rust_suffix(source, j)


def _scan_rust(
    source: str,
    *,
    blank_strings: bool = True,
    strip_raw_ident: bool = False,
    allow_shebang: bool = True,
) -> tuple[str, bool]:
    """Single left-to-right Rust 2024 tokenizer that masks comments and optionally literals.

    Returns ``(masked, ok)`` where ``masked`` always preserves character length and
    newline offsets. Every whole token (Unicode XID identifiers including combining
    marks, raw identifiers, lifetimes and raw lifetimes, char/byte/string/C-string
    and raw-string literals with suffixes, numeric literals with suffixes, nested
    block comments, line/doc comments, and file shebangs) is consumed as one unit
    so a literal prefix can never be matched mid-token.

    On any unterminated, invalid, reserved-prefix, or unrecognized lexeme, sets
    ``ok = False``, emits the remaining text unmasked (fail closed), and stops.
    """
    out: list[str] = []
    i, n = 0, len(source)
    ok = True
    if allow_shebang and n > 0 and source[0] == "\ufeff":
        out.append(" ")
        i = 1
    if allow_shebang and source.startswith("#!", i):
        shebang_end = _rust_shebang_end(source, i)
        if shebang_end is not None:
            out.append(" " * (shebang_end - i))
            i = shebang_end
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if ch in _RUST_WS:
            out.append(" " if ch in _RUST_WS_NORMALIZE else ch)
            i += 1
            continue
        if ch == "/" and nxt == "/":
            end = source.find("\n", i + 2)
            stop = n if end < 0 else end
            if _is_rust_line_doc_comment(source, i):
                body_end = (
                    stop - 1 if end >= 0 and stop > i + 2 and source[stop - 1] == "\r" else stop
                )
                if "\r" in source[i:body_end]:
                    ok = False
                    out.append(source[i:])
                    break
            out.append(" " * (stop - i))
            i = stop
            continue
        if ch == "/" and nxt == "*":
            end = _rust_block_comment_end(source, i)
            if end is None or (
                _is_rust_block_doc_comment(source, i) and _has_bare_cr(source[i:end])
            ):
                ok = False
                out.append(source[i:])
                break
            out.append(_blank(source[i:end]))
            i = end
            continue
        if _is_rust_id_start(ch):
            ident_end = _consume_rust_ident(source, i + 1)
            after = source[ident_end] if ident_end < n else ""
            if after not in ('"', "'", "#"):
                out.append(source[i:ident_end])
                i = ident_end
                continue
            word = source[i:ident_end]
            if (
                word == "r"
                and after == "#"
                and ident_end + 1 < n
                and _is_rust_id_start(source[ident_end + 1])
            ):
                end = _consume_rust_ident(source, ident_end + 2)
                raw_name = source[ident_end + 1 : end]
                if raw_name in _RUST_RAW_FORBIDDEN:
                    ok = False
                    out.append(source[i:])
                    break
                out.append(("  " + raw_name) if strip_raw_ident else source[i:end])
                i = end
                continue
            if word in ("r", "br", "cr") and after in ('"', "#"):
                j = ident_end
                hashes = 0
                while j < n and source[j] == "#":
                    hashes += 1
                    j += 1
                if j >= n or source[j] != '"' or hashes > 255:
                    ok = False
                    out.append(source[i:])
                    break
                closer = '"' + ("#" * hashes)
                end = source.find(closer, j + 1)
                if end < 0:
                    ok = False
                    out.append(source[i:])
                    break
                body = source[j + 1 : end]
                if (
                    _has_bare_cr(body)
                    or (word == "br" and not body.isascii())
                    or (word == "cr" and "\x00" in body)
                ):
                    ok = False
                    out.append(source[i:])
                    break
                stop = _consume_rust_suffix(source, end + len(closer))
                if stop is None:
                    ok = False
                    out.append(source[i:])
                    break
                out.append(_blank(source[i:stop]) if blank_strings else source[i:stop])
                i = stop
                continue
            if word in ("b", "c") and after == '"':
                end = _rust_string_end(source, ident_end, kind="byte" if word == "b" else "cstr")
                stop = None if end is None else _consume_rust_suffix(source, end)
                if stop is None:
                    ok = False
                    out.append(source[i:])
                    break
                out.append(_blank(source[i:stop]) if blank_strings else source[i:stop])
                i = stop
                continue
            if word == "b" and after == "'":
                end = _rust_char_end(source, ident_end, byte=True)
                stop = None if end is None else _consume_rust_suffix(source, end)
                if stop is None:
                    ok = False
                    out.append(source[i:])
                    break
                out.append(_blank(source[i:stop]) if blank_strings else source[i:stop])
                i = stop
                continue
            # Rust 2021/2024 reserved or unknown prefix (ident immediately before ", ', or #).
            ok = False
            out.append(source[i:])
            break
        if ch == '"':
            end = _rust_string_end(source, i, kind="str")
            stop = None if end is None else _consume_rust_suffix(source, end)
            if stop is None:
                ok = False
                out.append(source[i:])
                break
            out.append(_blank(source[i:stop]) if blank_strings else source[i:stop])
            i = stop
            continue
        if ch == "'":
            end = _rust_char_end(source, i, byte=False)
            if end is not None:
                stop = _consume_rust_suffix(source, end)
                if stop is None:
                    ok = False
                    out.append(source[i:])
                    break
                out.append(_blank(source[i:stop]) if blank_strings else source[i:stop])
                i = stop
                continue
            if source.startswith("'r#", i) and i + 3 < n and _is_rust_id_start(source[i + 3]):
                end = _consume_rust_ident(source, i + 4)
                raw_name = source[i + 3 : end]
                if raw_name in _RUST_RAW_LIFETIME_FORBIDDEN or (end < n and source[end] == "'"):
                    ok = False
                    out.append(source[i:])
                    break
                out.append(source[i:end])
                i = end
                continue
            if i + 1 < n and _is_rust_id_start(source[i + 1]):
                end = _consume_rust_ident(source, i + 2)
                if end < n and source[end] in ("'", "#"):
                    ok = False
                    out.append(source[i:])
                    break
                out.append(source[i:end])
                i = end
                continue
            ok = False
            out.append(source[i:])
            break
        if ch.isascii() and ch.isdigit():
            end = _rust_number_end(source, i)
            if end is None:
                ok = False
                out.append(source[i:])
                break
            out.append(source[i:end])
            i = end
            continue
        if ch == "#" and nxt in ('"', "#"):
            ok = False
            out.append(source[i:])
            break
        if ch in _RUST_PUNCT:
            out.append(ch)
            i += 1
            continue
        ok = False
        out.append(source[i:])
        break
    return "".join(out), ok


_FILE_HELPERS = {"create", "read_file", "read_handed", "start_of"}


def _protected_blocks(code: str, literals: str) -> Counter[tuple[str, ...]]:
    """Match structure on masked text, restoring literals from the parallel scan."""
    matches = list(re.finditer(r"\w+|\S", code))
    tokens = [m[0] for m in matches]
    stack: list[int] = []
    pairs: dict[int, int] = {}
    definitions: dict[int, int] = {}
    blocks: Counter[tuple[str, ...]] = Counter()
    for i, token in enumerate(tokens):
        if token == "fn" and i + 1 < len(tokens) and tokens[i + 1] in _FILE_HELPERS:
            definitions[len(stack)] = i
        elif token == ";":
            definitions.pop(len(stack), None)
        elif token in ("[", "{", "("):
            stack.append(i)
        elif token in ("]", "}", ")") and stack:
            start = stack.pop()
            pairs[i] = start
            if token != "}":
                continue
            if start and tokens[start - 1] == "extern":
                start -= 1
            elif len(stack) in definitions:
                start = definitions.pop(len(stack))
            else:
                continue
            while start and tokens[start - 1] not in (";", "{", "}", "]"):
                start -= 1
            while start and tokens[start - 1] == "]" and start - 1 in pairs:
                opening = pairs[start - 1]
                if not opening or tokens[opening - 1] != "#":
                    break
                start = opening - 1
            parts: list[str] = []
            pos = matches[start].start()
            for m in matches[start : i + 1]:
                parts.extend((literals[pos : m.start()].strip(), m[0]))
                pos = m.end()
            blocks[tuple(parts)] += 1
    return blocks


def _file_references(code: str) -> Counter[str]:
    """Count capabilities in complete masked files, never isolated diff fragments."""
    counts: Counter[str] = Counter()
    tokens = re.findall(r"::|\w+|\S", code)
    shadows: list[set[str]] = [set()]
    pending: dict[int, str] = {}
    owners = [""]
    closures: dict[int, str] = {}
    params: set[int] = set()
    items: dict[int, str] = {}
    importing = False
    public_import = False
    attributes: list[bool] = []
    attribute_end = -2
    for i, token in enumerate(tokens):
        prev = tokens[i - 1] if i else ""
        following = tokens[i + 1] if i + 1 < len(tokens) else ""
        depth = len(shadows)
        if token == "[":
            attributes.append(prev == "#" or tokens[max(0, i - 2) : i] == ["#", "!"])
        elif token == "]" and attributes and attributes.pop():
            attribute_end = i
        if token == "use":
            # Restricted visibility pub(...) also ends immediately before use.
            public_import = prev in ("pub", ")")
            importing = True
            shadows[-1].clear()
        elif token == "|" and depth in params:
            params.remove(depth)
            closures.setdefault(depth, owners[-1])
            owners[-1] += "/closure"
        elif token == "|" and (
            attribute_end == i - 1
            or prev
            in (
                "break",
                "yield",
                "=",
                "move",
                "(",
                "[",
                "{",
                ",",
                ";",
                "return",
                ">",
                "|",
                "async",
                ":",
                "&",
            )
        ):
            params.add(depth)
        elif token in ("fn", "mod", "impl", "trait") and following != "(":
            items[depth] = token + ":" + following
        elif token in ("{", "(", "["):
            item = items.pop(depth, "") if token == "{" else ""
            owners.append(owners[-1] + ("/" + item if item else ""))
            shadows.append(set() if item else shadows[-1].copy())
        elif token in ("}", ")", "]") and depth > 1:
            items.pop(depth, None)
            pending.pop(depth, None)
            closures.pop(depth, None)
            params.discard(depth)
            shadows.pop()
            owners.pop()
        elif token in (",", ";") and depth not in params:
            owners[-1] = closures.pop(depth, owners[-1])
            if token == ",":
                continue
            importing = False
            items.pop(depth, None)
            if depth in pending:
                shadows[-1].add(pending.pop(depth))
        elif token in _FILE_HELPERS and prev != "fn":
            # Activate local closures only after the entire initializer.
            if prev == "let" and (
                tokens[i + 1 : i + 3] == ["=", "|"] or tokens[i + 1 : i + 4] == ["=", "move", "|"]
            ):
                pending[depth] = token
            elif importing or prev in ("::", ".") or token not in shadows[-1]:
                if importing or following != "(":
                    # Private imports grant no budget for exports or function values.
                    kind = "value"
                    if importing:
                        kind = "export" if public_import else "import"
                        if following == "as" and i + 2 < len(tokens):
                            kind += ":alias:" + tokens[i + 2]
                    counts[f"{kind}:{owners[-1]}:{token}"] += 1
                else:
                    counts[token] += 1
                    counts[owners[-1] + ":" + token] += 1
    return counts


_SAFE_IO = r"(?:BufWriter|Write|Read|BufRead|Cursor|Result|Error)\b"
_ASM = r"\b(?:asm|global_asm|naked_asm)\b"
_ARGS = r"\benv\s*::\s*(args(?:_os)?)\s*\("


def _std_imports(code: str) -> Counter[str]:
    modules = r"\b(net|fs|process|env|os|io|path|ffi)\b"
    # Argument reads are budgeted over complete files, not added lines.
    restricted = re.sub(_ARGS, "args(", code)
    # Diagnostic streams are counted separately across the complete file.
    restricted = re.sub(r"\bio\s*::\s*(?:stdout|stderr)\b", "stream", restricted)
    restricted = re.sub(r"\bio\s*::\s*" + _SAFE_IO, "buffer", restricted)
    restricted = re.sub(r"\bio\s*::\s*\{", "group{", restricted)
    counts = Counter(re.findall(r"\b(?:std|core)\s*::\s*" + modules, restricted))
    counts["environment"] = len(re.findall(r"\benv\s*::", restricted))
    assembly_aliases: set[str] = set()
    for decl in _USE_DECL.finditer(code):
        for name in re.findall(_ASM, decl[0]):
            counts["assembly_import:" + name] += 1
        assembly_aliases.update(re.findall(_ASM + r"\s+as\s+(\w+)", decl[0]))
        # Restore the parent path at each sibling in a grouped use tree.
        parents: list[str] = []
        parent = ""
        tree = re.findall(r"::|\w+|\S", decl[0])
        for index, token in enumerate(tree):
            if token == "{":
                parents.append(parent)
            elif token == "}" and parents:
                parent = parents.pop()
            elif token == ",":
                parent = parents[-1] if parents else ""
            elif token != "::":
                if parent == "io" and token != ";" and not re.fullmatch(_SAFE_IO, token):
                    counts["restricted_io"] += 1
                if token == "*" and parent in ("crate", "super", "self"):
                    counts["local_glob"] += 1
                if token == "self" and parent not in ("use", "crate", "super"):
                    continue
                if (
                    parent in ("std", "core")
                    and not (token == "io" and tree[index + 1 : index + 2] == ["::"])
                    and (token in ("as", "*") or re.fullmatch(modules, token))
                ):
                    counts["restricted_import:" + token] += 1
                parent = token
    if assembly_aliases:
        for macro in re.findall(r"\b(\w+)\s*!", code):
            if macro in assembly_aliases:
                counts["assembly_alias:" + macro] += 1
    for pattern in (
        r"\bio\s*::\s*stdin\b",
        r"\bextern\s+crate\b",
        r"(?:\.|::)\s*(?:read_dir|read_link|metadata|symlink_metadata|exists|try_exists|canonicalize|is_file|is_dir|is_symlink)\b",
    ):
        counts[pattern] = len(re.findall(pattern, code))
    return counts


_BILL_HARNESS = "verifier/src/bill.rs"

# A candidate that reads a clock can act honestly while it is checked and skip work later.
_CLOCKS = re.compile(
    # The billing guard reads the thread clock both on entry and on drop.
    r"\bbill\s*::\s*(?:\w+\b(?:\s*\()?|[{}*])|\boptions\s*\.\s*bill\b(?:\s*=\s*\w+)?"
    r"|\bNOW\b|"
    r"\b(?:Instant|SystemTime|UNIX_EPOCH|clock|clock_gettime|_rdtsc|__rdtscp)\b"
    r"|\b(?:std|core)\s*::\s*time\b"
    r"|\btime\s*::"
    # Reads through an alias or an existing value. A function value is not a call.
    r"|::\s*now\b(?:\s*\()?"
    r"|(?:\.|::)\s*(?:elapsed|(?:checked_|saturating_)?duration_since)\b"
)


def _clock_uses(code: str) -> Counter[str]:
    """Clock names and ``std::time`` imports in masked code.

    Budgeted, because the pinned verifier times itself.
    """
    counts = Counter("".join(m[0].split()) for m in _CLOCKS.finditer(code))
    for decl in _USE_DECL.finditer(code):
        if re.search(r"\bbill\b", decl[0]):
            counts["billing_import:" + _normalize(decl[0])] += 1
        parents: list[str] = []
        parent = ""
        for token in re.findall(r"::|\w+|\S", decl[0]):
            if token == "{":
                parents.append(parent)
            elif token == "}" and parents:
                parent = parents.pop()
            elif token == ",":
                parent = parents[-1] if parents else ""
            elif token != "::":
                if token == "self" and parent not in ("use", "crate", "super"):
                    continue
                if parent in ("std", "core") and token == "time":
                    counts["time_import"] += 1
                parent = token
    return counts


_MODULES = set(
    [
        "alloc",
        "array",
        "boxed",
        "cell",
        "cmp",
        "collections",
        "convert",
        "f32",
        "f64",
        "hint",
        "i8",
        "i16",
        "i32",
        "i64",
        "i128",
        "isize",
        "iter",
        "marker",
        "mem",
        "num",
        "ops",
        "option",
        "pin",
        "ptr",
        "result",
        "simd",
        "slice",
        "sync",
        "thread",
        "u8",
        "u16",
        "u32",
        "u64",
        "u128",
        "usize",
        "vec",
        "arch",
    ]
)
_ARCH = set(
    [
        "x86",
        "x86_64",
        "aarch64",
        "wasm32",
        "wasm64",
        "is_x86_feature_detected",
        "is_aarch64_feature_detected",
    ]
)


_CRATE_MODULES = frozenset(["clmul_soft"])


def _paths_allowed(code: str) -> bool:
    """Track the required next component through grouped Rust use trees."""
    tokens = [*re.findall(r"::|\w+|\S", code), "", ""]
    groups: list[set[str] | frozenset[str] | None] = []
    required: set[str] | frozenset[str] | None = None
    for i, token in enumerate(tokens[:-2]):
        if token == "::" and required is not None:
            continue
        if token == "{":
            groups.append(required)
            continue
        if required is not None:
            # A trailing comma before `}` closes the group without another item;
            # clearing `required` lets the closing-brace branch pop the group below.
            if token == "}" and i and tokens[i - 1] == ",":
                required = None
            elif token not in required:
                return False
            else:
                required = _ARCH if token == "arch" else None
                if required and tokens[i + 1] != "::":
                    return False
                continue
        if token == "}" and groups:
            groups.pop()
        elif token == "," and groups:
            required = groups[-1]
        elif token == "super":
            return False
        elif token == "crate":
            if i >= 2 and tokens[i - 2] == "pub" and tokens[i - 1] == "(" and tokens[i + 1] == ")":
                continue  # pub(crate) visibility modifier
            if tokens[i + 1] != "::":
                return False
            required = _CRATE_MODULES
        elif token in ("std", "core", "alloc"):
            if token == "alloc" and tokens[i + 1] == "(":
                continue  # GlobalAlloc::alloc method
            if tokens[i + 1] != "::":
                return False
            required = _MODULES
    return required is None and not any(groups)


def _item_extent(code: str, start: int) -> int | None:
    """End of the item at ``start`` in masked code, or None when it has no clear end.

    A brace block closed inside ``<...>`` is a const generic argument, not a body.
    """
    depth = angle = 0
    for i in range(start, len(code)):
        ch = code[i]
        if ch in "{[(":
            depth += 1
        elif ch in "}])":
            depth -= 1
            if depth < 0:
                return None
            if depth == 0 and ch == "}":
                if angle > 0:
                    k = i + 1
                    while k < len(code) and code[k].isspace():
                        k += 1
                    if k < len(code) and code[k] in (">", ","):
                        continue
                return i + 1
        elif depth == 0:
            if ch == ";":
                return i + 1
            if ch == "<":
                angle += 1
            elif ch == ">" and code[i - 1 : i] not in ("-", "="):
                angle -= 1
    return None


def _item_end(code: str, start: int) -> int:
    """End of a declaration or its balanced body, using masked coordinates."""
    end = _item_extent(code, start)
    return len(code) if end is None else end


def _item_extents(code: str, starts: Sequence[int]) -> dict[int, int | None]:
    """``_item_extent`` of every start in masked code, in one right-to-left pass.

    Scanning forward from each start is quadratic when many items share one far end.
    Each delimiter level keeps its nearest certain end (``;`` or a ``}`` that must close
    the item) and the nearer ``}`` that end an item only when no ``<`` is open, i.e. those
    before a ``>`` or ``,``. With ``total`` the sum of angles from an offset to the end of
    its level, such a brace ends the item when its total is at least the start's. A brace
    with a nearer one of equal or larger total can never win, so the rest stay sorted.
    """
    found: dict[int, int | None] = dict.fromkeys(starts)
    pending = sorted(start for start in found if start < len(code))
    certain: int | None = None
    total = 0
    negated: list[int] = []  # -total of each candidate brace, ascending; nearest last
    ends: list[int] = []
    outer: list[tuple[int | None, int, list[int], list[int]]] = []
    for i in range(len(code) - 1, pending[0] - 1 if pending else len(code), -1):
        ch = code[i]
        if ch in _CLOSERS:
            if ch == "}":
                after = _next_nonspace(code, i + 1)
                if code[after : after + 1] in (">", ","):
                    while negated and negated[-1] >= -total:
                        negated.pop()
                        ends.pop()
                    negated.append(-total)
                    ends.append(i + 1)
                else:
                    certain, negated, ends = i + 1, [], []
            outer.append((certain, total, negated, ends))
            certain, total, negated, ends = None, 0, [], []
        elif ch in _MATCH_CLOSE:
            if outer:
                certain, total, negated, ends = outer.pop()
            else:
                # An unmatched opener hides all following ends from earlier starts.
                certain, total, negated, ends = None, 0, [], []
        elif ch == ";":
            certain, negated, ends = i + 1, [], []
        elif ch == "<":
            total += 1
        elif ch == ">" and code[i - 1 : i] not in ("-", "="):
            total -= 1
        if pending and pending[-1] == i:
            k = bisect_right(negated, -total)
            found[pending.pop()] = ends[k - 1] if k else certain
    return found


def _external_mods(code: str) -> list[tuple[int, int]]:
    """Leftmost non-overlapping spans of ``[pub[(...)]] mod <id>;``.

    One regex would rescan the same text for every ``pub(`` before a shared ``)``.
    """
    ends = {m.start(): m.end() for m in _EXT_MOD.finditer(code)}
    heads = dict(ends)
    closes = [m.start() for m in re.finditer(r"\)", code)]
    after_close: dict[int, int] = {}
    for m in _PUB.finditer(code):
        close = m.end() - 1
        if m[1]:
            close = _next_in(closes, m.end())
            if close < 0:
                continue
        if close not in after_close:
            after_close[close] = _next_nonspace(code, close + 1)
        mod = after_close[close]
        if mod > close + 1 and mod in ends:
            heads[m.start()] = ends[mod]
    found: list[tuple[int, int]] = []
    pos = 0
    for start, end in sorted(heads.items()):
        if start >= pos:
            found.append((start, end))
            pos = end
    return found


_FAST_BASE_ITEMS = {
    "proved/fast/heap.rs": r"#\[cfg\(unix\)\]\s*fn\s+grow\b|#\[global_allocator\]",
    "proved/fast/par.rs": r"#\[unsafe\(no_mangle\)\]\s*pub extern\s+fn help\(\)",
    "proved/fast/cpu.rs": r"\bmacro_rules! has\b",
}


def _has_bodyless_fn(code: str) -> bool:
    r"""Whether masked code contains a function declaration with no body.

    Same result as searching for
    ``\bfn\s+ID\s*(?:<[^>]*>)?\s*\([^)]*\)(?:\s*->\s*(?:[^;{\[]|\[[^\]]*\])+)?\s*;``
    from every ``fn``, but the closers, blank runs and return types that many ``fn``
    share are each scanned once.
    """
    names = list(_FN_NAME.finditer(code))
    if not names:
        return False
    angles = [m.start() for m in re.finditer(">", code)]
    parens = [m.start() for m in re.finditer(r"\)", code)]
    brackets = [m.start() for m in re.finditer(r"\]", code)]
    stops = [m.start() for m in _RETURN_STOP.finditer(code)]
    after: dict[int, int] = {}
    returns: dict[int, bool] = {}

    def skip(pos: int) -> int:
        if pos not in after:
            after[pos] = _next_nonspace(code, pos)
        return after[pos]

    def reaches_semicolon(pos: int) -> bool:
        path: list[int] = []
        while pos not in returns:
            path.append(pos)
            stop = _next_in(stops, pos)
            close = _next_in(brackets, stop) if stop >= 0 and code[stop] == "[" else -1
            if close < 0:
                returns[pos] = stop >= 0 and code[stop] == ";"
            else:
                pos = close + 1
        for seen in path:
            returns[seen] = returns[pos]
        return returns[pos]

    for m in names:
        pos = m.end(1)
        if code.startswith("<", pos):
            close = _next_in(angles, pos)
            if close < 0:
                continue
            pos = skip(close + 1)
        if not code.startswith("(", pos):
            continue
        close = _next_in(parens, pos)
        if close < 0:
            continue
        pos = skip(close + 1)
        if code.startswith(";", pos):
            return True
        if (
            code.startswith("->", pos)
            and not code.startswith(";", pos + 2)
            and reaches_semicolon(pos + 2)
        ):
            return True
    return False


def _fast_allowed(
    source: str, path: str = "", before: str = "", *, allow_shebang: bool | None = None
) -> bool:
    code, lex_ok = _scan_rust(
        source,
        blank_strings=True,
        strip_raw_ident=True,
        allow_shebang=bool(path) if allow_shebang is None else allow_shebang,
    )
    if path and not lex_ok:
        return False
    # Remove only whole, byte-identical trusted declarations, once per base occurrence.
    if path in _FAST_BASE_ITEMS:
        pattern = _FAST_BASE_ITEMS[path]
        base, base_ok = _scan_rust(
            before, blank_strings=True, strip_raw_ident=True, allow_shebang=True
        )
        if not base_ok:
            return False

        matches = list(re.finditer(pattern, base))
        starts = [m.end() for m in matches]
        ends = (
            _item_extents(base, starts)
            if _delimiter_tree(base) is not None
            else {start: _item_end(base, start) for start in starts}
        )
        reverse = _RangeDigests(before[::-1])
        allowed = Counter(
            reverse.digest(len(base) - (ends[m.end()] or len(base)), len(base) - m.start())
            for m in reversed(matches)
        )
        # Candidate extents depend on which earlier declarations were masked.
        for m in re.finditer(pattern, code):
            end = _item_end(code, m.end())
            item = source[m.start() : end]
            key = hashlib.sha256(item[::-1].encode("utf-8", errors="surrogatepass")).hexdigest()
            if not allowed[key]:
                return False
            allowed[key] -= 1
            if not allowed[key]:
                del allowed[key]
            code = code[: m.start()] + " " * (end - m.start()) + code[end:]
        if allowed:
            return False
    return not _FAST_BANNED.search(code) and not _has_bodyless_fn(code) and _paths_allowed(code)


def fast_policy_preserved(path: str, before: str, after: str) -> bool:
    if not (path.startswith(_FAST_PREFIX) and path.endswith(".rs")):
        return True
    return _fast_allowed(after, path, before)


RESERVED_TEST_MACROS = set(
    [
        "assert",
        "assert_eq",
        "assert_ne",
        "debug_assert",
        "debug_assert_eq",
        "debug_assert_ne",
        "panic",
        "unreachable",
        "todo",
        "unimplemented",
        "matches",
        "test",
        "cfg",
        "cfg_attr",
        "should_panic",
        "ignore",
    ]
)


_MATCH_CLOSE = {"{": "}", "(": ")", "[": "]"}
_CLOSERS = frozenset("})]")
_CLOSER_TO_OPENER = {v: k for k, v in _MATCH_CLOSE.items()}
_MAX_RUST_DELIMITER_DEPTH = 256
_MAX_LEAN_SHEBANG_LINES = 4
_RUST_ATTR = re.compile(r"#\s*+(?:!\s*+)?\[")
_USE_DECL = re.compile(r"\buse\b[^;]*(?:;|$)")
_SUPPLY_DECL = re.compile(r"\b(?:use|extern\s+crate)\b[^;]*(?:;|$)")
_WORD = re.compile(r"\w+")
_MACRO_USE_WORD = re.compile(r"\bmacro_use\b")
_HEAD_END = re.compile(r"[;{]")
_NONSPACE = re.compile(r"\S")
_SPACES = re.compile(r"\s+")
_ITEM_EDGE = re.compile(r"[;}]|#\s*(?:!\s*)?\[")
_OUTER_ATTR = re.compile(r"#\s*\[")
_CFG_WORD = re.compile(r"\bcfg")


def _delimiter_tree(
    code: str, *, max_depth: int = _MAX_RUST_DELIMITER_DEPTH
) -> tuple[list[int], list[int], list[int], list[int], list[int]] | None:
    """Matched delimiter tree plus strictly increasing endpoint events, or None.

    Returns ``(opens, closes, parents, event_pos, event_span)`` where for any
    offset ``pos``, the innermost enclosing span index is ``event_span[e]`` for
    ``e = bisect_right(event_pos, pos) - 1`` (or ``-1`` when ``e < 0``).
    Nesting deeper than ``max_depth`` fails closed and returns ``None``.
    """
    opens: list[int] = []
    closes: list[int] = []
    parents: list[int] = []
    event_pos: list[int] = []
    event_span: list[int] = []
    stack: list[int] = []
    for idx, ch in enumerate(code):
        if ch in _MATCH_CLOSE:
            if len(stack) >= max_depth:
                return None
            k = len(opens)
            parents.append(stack[-1] if stack else -1)
            opens.append(idx)
            closes.append(-1)
            stack.append(k)
            event_pos.append(idx + 1)
            event_span.append(k)
        elif ch in _CLOSERS:
            if not stack or _MATCH_CLOSE[code[opens[stack[-1]]]] != ch:
                return None
            k = stack.pop()
            closes[k] = idx
            event_pos.append(idx + 1)
            event_span.append(stack[-1] if stack else -1)
    return None if stack else (opens, closes, parents, event_pos, event_span)


def _bracket_ends(code: str) -> dict[int, int]:
    """Map each matched ``[`` offset to the offset just past its matching ``]``."""
    ends: dict[int, int] = {}
    stack: list[int] = []
    for i, ch in enumerate(code):
        if ch == "[":
            stack.append(i)
        elif ch == "]" and stack:
            ends[stack.pop()] = i + 1
    return ends


def _next_nonspace(code: str, pos: int) -> int:
    found = _NONSPACE.search(code, pos)
    return found.start() if found else len(code)


def _next_in(positions: Sequence[int], pos: int) -> int:
    """First of the ascending ``positions`` at or after ``pos``, or -1."""
    k = bisect_left(positions, pos)
    return positions[k] if k < len(positions) else -1


def _brace_ends_item(code: str, after: int) -> bool | None:
    """Whether a ``}`` followed by the token at ``after`` ends an item.

    Headers can hold braces (``Foo<{ N }>``, ``if let P { a } = x``, ``} else {``).
    Only a token that can start a new item counts as a boundary. Anything else
    extends the header, which can only make the comparison stricter. None means
    ``if``: a match guard when ``=>`` follows, otherwise a new statement.
    """
    if word := _WORD.match(code, after):
        return None if word[0] == "if" else word[0] not in ("else", "as", "in")
    return after == len(code) or code[after] in "#;}'$" or code.startswith("::", after)


@dataclass
class _Siblings:
    """Ascending offsets of the item edges directly inside one delimiter span."""

    starts: list[int] = field(default_factory=list[int])
    guard_starts: list[int] = field(default_factory=list[int])
    guard_ifs: list[int] = field(default_factory=list[int])
    outer_attrs: list[int] = field(default_factory=list[int])
    inner_attrs: list[int] = field(default_factory=list[int])


class _RangeDigests:
    """SHA-256 of ``text[start:end]``, reusing the longest prefix already hashed.

    Every header in an ``else`` chain starts at the same offset, so hashing (or
    even copying) each one from scratch is quadratic in the chain length.
    """

    def __init__(self, text: str) -> None:
        self._text = text
        self._marks: dict[
            int,
            tuple[list[int], list[hashlib._Hash]],  # pyright: ignore[reportPrivateUsage]
        ] = {}

    def digest(self, start: int, end: int) -> str:
        ends, states = self._marks.setdefault(start, ([], []))
        k = bisect_right(ends, end)
        if k and ends[k - 1] == end:
            return states[k - 1].hexdigest()
        state = states[k - 1].copy() if k else hashlib.sha256()
        chunk = self._text[ends[k - 1] if k else start : end]
        state.update(chunk.encode("utf-8", errors="surrogatepass"))
        ends.insert(k, end)
        states.insert(k, state)
        return state.hexdigest()


class _RustView:
    """One Rust source with masked text and the headers enclosing any offset."""

    def __init__(self, source: str, *, full_file: bool = True) -> None:
        self.source = source
        self.code, self.lex_ok = _scan_rust(
            source, blank_strings=True, strip_raw_ident=True, allow_shebang=full_file
        )
        # Comments blanked, literals kept: `#[/**/cfg(..)]` cannot hide in a header.
        self.literal, _ = _scan_rust(
            source, blank_strings=False, strip_raw_ident=True, allow_shebang=full_file
        )
        tree = _delimiter_tree(self.code) if self.lex_ok else None
        if tree is None:
            self._span_opens: list[int] = []
            self._span_parents: list[int] = []
            self._event_pos: list[int] = []
            self._event_span: list[int] = []
            self.spans: list[tuple[int, int]] | None = None
        else:
            opens, closes, parents, event_pos, event_span = tree
            self._span_opens = opens
            self._span_parents = parents
            self._event_pos = event_pos
            self._event_span = event_span
            self.spans = list(zip(opens, closes, strict=True))
        self._sibling_map: dict[int, _Siblings] | None = None
        self._arrows: list[int] = []
        self._first_code: dict[int, int] = {}
        self._cfg_attr_index: tuple[list[int], list[int]] | None = None
        self._source_digests = _RangeDigests(source)
        self._header_digests: _RangeDigests | None = None
        self._space_ends: list[int] = []
        self._space_cuts: list[int] = []
        self._enclosing_digests: dict[int, str] = {}
        self._span_has_cfg: dict[int, bool] = {}
        self._bracket_end_map: dict[int, int] | None = None
        self._attr_ends: dict[int, int] = {}

    def _span_at(self, pos: int) -> int:
        if not self._event_pos:
            return -1
        event_idx = bisect_right(self._event_pos, pos) - 1
        return self._event_span[event_idx] if event_idx >= 0 else -1

    def _enclosing_opens(self, pos: int) -> list[int]:
        idx = self._span_at(pos)
        found: list[int] = []
        while idx >= 0:
            found.append(self._span_opens[idx])
            idx = self._span_parents[idx]
        found.reverse()
        return found

    def opens(self, pos: int) -> frozenset[int]:
        return frozenset(self._enclosing_opens(pos))

    def attr_end(self, start: int) -> int:
        if self._bracket_end_map is None:
            self._bracket_end_map = _bracket_ends(self.code)
        if start not in self._attr_ends:
            open_b = self.code.find("[", start)
            self._attr_ends[start] = self._bracket_end_map.get(open_b, len(self.code))
        return self._attr_ends[start]

    def _siblings(self) -> dict[int, _Siblings]:
        """Item edges grouped by the span that directly contains them."""
        if self._sibling_map is not None:
            return self._sibling_map
        code = self.code
        levels: dict[int, _Siblings] = {}
        for m in _ITEM_EDGE.finditer(code):
            pos = m.start()
            closes = m[0] == "}"
            # A closing brace is an edge of the span around it, not of its own.
            level = levels.setdefault(self._span_at(pos + 1 if closes else pos), _Siblings())
            if m[0] == ";":
                level.starts.append(pos + 1)
            elif closes:
                after = _next_nonspace(code, pos + 1)
                ends_item = _brace_ends_item(code, after)
                if ends_item is None:
                    level.guard_starts.append(pos + 1)
                    level.guard_ifs.append(after)
                elif ends_item:
                    level.starts.append(pos + 1)
            else:
                (level.inner_attrs if "!" in m[0] else level.outer_attrs).append(pos)
        self._arrows = [m.start() for m in re.finditer("=>", code)]
        self._sibling_map = levels
        return levels

    def item_start(self, pos: int) -> int:
        """Start of the item or statement whose header contains ``pos``, attributes included.

        This never looks for item keywords: a signature may contain ``fn``, ``impl``,
        ``extern`` or ``const`` anywhere. It takes everything back to the previous item
        or the enclosing delimiter. Text before the first outer attribute belongs to a
        sibling, and inner attributes belong to the parent, so both are dropped.
        Needs balanced code (``spans`` is not None).
        """
        levels = self._siblings()
        span = self._span_at(pos)
        start = self._span_opens[span] + 1 if span >= 0 else 0
        if (level := levels.get(span)) is not None:
            if k := bisect_right(level.starts, pos):
                start = max(start, level.starts[k - 1])
            if k := bisect_right(level.guard_starts, pos):
                # An `=>` between the last `} if` and pos also follows every earlier one,
                # so if the last is a match guard, none of them is a boundary.
                arrow = bisect_right(self._arrows, pos - 2)
                if not arrow or self._arrows[arrow - 1] < level.guard_ifs[k - 1]:
                    start = max(start, level.guard_starts[k - 1])
            k = bisect_left(level.outer_attrs, start)
            if k < len(level.outer_attrs) and level.outer_attrs[k] <= pos:
                return level.outer_attrs[k]
            k = bisect_right(level.inner_attrs, pos)
            if k and level.inner_attrs[k - 1] >= start:
                attr = level.inner_attrs[k - 1]
                start = pos if attr == pos else self.attr_end(attr)
        if start not in self._first_code:
            self._first_code[start] = _next_nonspace(self.code, start)
        return min(self._first_code[start], pos)

    def header_digest(self, open_idx: int) -> str:
        """Digest of the item header ending at ``open_idx``, whitespace runs squashed."""
        if self._header_digests is None:
            cut = 0
            for m in _SPACES.finditer(self.literal):
                cut += m.end() - m.start() - 1
                self._space_ends.append(m.end())
                self._space_cuts.append(cut)
            self._header_digests = _RangeDigests(_SPACES.sub(" ", self.literal))
        # Both ends are code characters, never inside a whitespace run.
        return self._header_digests.digest(
            self._squashed(self.item_start(open_idx)), self._squashed(open_idx) + 1
        )

    def _squashed(self, pos: int) -> int:
        k = bisect_right(self._space_ends, pos)
        return pos - self._space_cuts[k - 1] if k else pos

    def has_cfg_attr(self, start: int, end: int) -> bool:
        """Whether ``literal[start:end]`` contains ``#[``, then ``cfg`` before any ``]``."""
        if self._cfg_attr_index is None:
            cfgs = [m.start() for m in _CFG_WORD.finditer(self.literal)]
            closes = [m.start() for m in re.finditer(r"\]", self.literal)]
            attrs: list[int] = []
            cfg_ends: list[int] = []
            for m in _OUTER_ATTR.finditer(self.literal):
                c = bisect_left(cfgs, m.end())
                b = bisect_left(closes, m.end())
                if c < len(cfgs) and (b == len(closes) or cfgs[c] < closes[b]):
                    attrs.append(m.start())
                    cfg_ends.append(cfgs[c] + len("cfg"))
            self._cfg_attr_index = attrs, cfg_ends
        attrs, cfg_ends = self._cfg_attr_index
        # cfg_ends ascends with attrs, so the first attribute in range ends earliest.
        k = bisect_left(attrs, start)
        return k < len(attrs) and cfg_ends[k] <= end

    def _enclosing_digest(self, span_idx: int) -> str:
        if span_idx < 0:
            return ""
        cached = self._enclosing_digests.get(span_idx)
        if cached is not None:
            return cached
        chain: list[int] = []
        cur = span_idx
        while cur >= 0 and cur not in self._enclosing_digests:
            chain.append(cur)
            cur = self._span_parents[cur]
        digest = "" if cur < 0 else self._enclosing_digests[cur]
        for idx in reversed(chain):
            header = self.header_digest(self._span_opens[idx])
            digest = hashlib.sha256(f"{digest}\0{header}".encode("ascii")).hexdigest()
            self._enclosing_digests[idx] = digest
        return digest

    def enclosing_has_cfg(self, pos: int) -> bool:
        span_idx = self._span_at(pos)
        if span_idx < 0:
            return False
        cached = self._span_has_cfg.get(span_idx)
        if cached is not None:
            return cached
        chain: list[int] = []
        cur = span_idx
        while cur >= 0 and cur not in self._span_has_cfg:
            chain.append(cur)
            cur = self._span_parents[cur]
        has_cfg = False if cur < 0 else self._span_has_cfg[cur]
        for idx in reversed(chain):
            if not has_cfg:
                open_idx = self._span_opens[idx]
                has_cfg = self.has_cfg_attr(self.item_start(open_idx), open_idx + 1)
            self._span_has_cfg[idx] = has_cfg
        return has_cfg

    def enclosing_opens_union(self, positions: Sequence[int]) -> set[int]:
        """Union of all enclosing open offsets for ``positions`` in O(distinct spans)."""
        found: set[int] = set()
        for pos in set(positions):
            idx = self._span_at(pos)
            while idx >= 0:
                open_idx = self._span_opens[idx]
                if open_idx in found:
                    break
                found.add(open_idx)
                idx = self._span_parents[idx]
        return found

    def enclosing_visible_to(
        self,
        pos: int,
        prefixes: set[str],
        test_opens: set[int],
        cache: dict[int, bool],
    ) -> bool:
        """Whether every non-``mod <prefix>`` enclosing span of ``pos`` is in ``test_opens``."""
        span_idx = self._span_at(pos)
        # Every span passed on the way up has the same answer.
        chain: list[int] = []
        visible = True
        while span_idx >= 0:
            if span_idx in cache:
                visible = cache[span_idx]
                break
            chain.append(span_idx)
            open_idx = self._span_opens[span_idx]
            mod_name = _mod_open_name(self.literal, open_idx)
            if mod_name is None or mod_name not in prefixes:
                visible = open_idx in test_opens
                break
            span_idx = self._span_parents[span_idx]
        cache.update(dict.fromkeys(chain, visible))
        return visible

    def key(self, start: int, end: int) -> str:
        """Digests of everything an item is nested in and of its exact text."""
        digest = self._enclosing_digest(self._span_at(start))
        return f"{digest}\n{self._source_digests.digest(start, end)}"


_CLOCK_EDGE = re.compile(r"[(){}\[\],;]")


def _clock_call_end(code: str, pos: int) -> int:
    """End of the call whose arguments start at ``pos``, or of an unclosed fragment."""
    depth = 1
    for edge in _CLOCK_EDGE.finditer(code, pos):
        depth += (edge[0] in _MATCH_CLOSE) - (edge[0] in _CLOSERS)
        if not depth:
            return edge.end()
    return len(code)


def _clock_prefixes(code: str) -> Counter[str]:
    """Screen edited lines even when a diff fragment lacks enclosing scopes.

    Like ``_ClockView``, key each clock by its enclosing headers, its own
    statement and its own argument. A semicolon only ends a statement of the
    group that holds it, so ``[0; 2]`` does not split the call around it. A
    comma whose opening parenthesis is not on the line stays strict.
    """
    prefixes: Counter[str] = Counter()
    for line in _CLOCK_HINT.sub("", code).split("\n"):
        digests = _RangeDigests(line)
        headers, start, pos = "", _next_nonspace(line, 0), 0
        stack: list[tuple[str, str, int]] = []
        for match in _CLOCKS.finditer(line):
            if match.start() < pos:
                continue  # Already pinned as part of a billing call.
            for edge in _CLOCK_EDGE.finditer(line, pos, match.start()):
                if edge[0] in _MATCH_CLOSE:
                    stack.append((edge[0], headers, start))
                    header = digests.digest(start, edge.end())
                    headers = hashlib.sha256(f"{headers}\0{header}".encode("ascii")).hexdigest()
                    start = _next_nonspace(line, edge.end())
                elif edge[0] == ";" or (edge[0] == "," and stack and stack[-1][0] == "("):
                    start = _next_nonspace(line, edge.end())
                elif edge[0] in _CLOSERS and stack:
                    _, headers, start = stack.pop()
            pos, end = match.start(), match.end()
            if match[0].startswith("bill") and match[0].endswith("("):
                pos = end = _clock_call_end(line, end)
            prefixes[f"{headers}\n{digests.digest(start, end)}"] += 1
    return prefixes


_CLOCK_HINT = re.compile(r"#\s*\[\s*(?:inline(?:\s*\(\s*(?:never|always)\s*\))?|cold)\s*\]")
_CLOCK_CLOSURE = re.compile(r"\blet\s+(?:mut\s+)?(\w+)\s*=\s*(?:async\s+)?(?:move\s+)?\|")


class _ClockView(_RustView):
    """Clock-only boundaries. Test and macro fingerprints remain strict."""

    def __init__(self, source: str) -> None:
        super().__init__(source)
        self.arguments: dict[int, list[int]] = {}
        for m in re.finditer(",", self.code):
            span = self._span_at(m.start())
            if span >= 0 and self.code[self._span_opens[span]] == "(":
                self.arguments.setdefault(span, []).append(_next_nonspace(self.code, m.end()))

    def item_start(self, pos: int) -> int:
        start = super().item_start(pos)
        args = self.arguments.get(self._span_at(pos))
        if args and (k := bisect_right(args, pos)):
            start = max(start, args[k - 1])
        return start


@dataclass
class _ClockScope:
    owner: str = ""
    associated: bool = False
    definition: str = ""
    binding: str = ""
    pattern: bool = False


def _clock_keys(tokens: list[str], i: int) -> tuple[str, ...]:
    """Keep free values, associated items and macros in separate namespaces."""
    word, nxt = tokens[i], tokens[i + 1]
    prev, qualifier = tokens[i - 1], tokens[i - 2]
    if (
        prev in ("fn", "struct", "enum", "type", "mod", "trait", "impl", "as", "const", "static")
        or nxt == ":"
        or (prev == "!" and qualifier == "macro_rules")
    ):
        return ()
    if nxt == "!":
        return ("!" + word,)
    if prev == ".":
        if nxt == "(":
            return ((".0" if tokens[i + 2] == ")" else ".+") + word,)
        return ("::" + word,) if nxt == "::" else ()
    if prev == "::" and qualifier not in ("self", "super", "crate"):
        return ("::" + word, word) if qualifier.islower() else ("::" + word,)
    return (word,)


_CLOCK_NO_ARGS = re.compile(r"\(\s*(?:&\s*(?:'\w+\s*)?)?(?:mut\s+)?self\s*+(?:,\s*)?\)")
_CLOCK_ALIAS = re.compile(r"\blet\s+(?:mut\s+)?(\w+)\s*=\s*+(?=(?:&\s*)?\w+(?:\s*::\s*\w+)*\s*;)")


_ITEM_WORDS = frozenset(
    ("fn", "const", "static", "use", "mod", "impl", "trait", "struct", "enum", "union", "type")
) | {"extern", "macro", "macro_rules"}
# A mutable local could later hold a function, unless it starts as one of these.
_SCALAR_INIT = re.compile(r"-?(?:\d\w*(?:\.\d\w*)?|true|false);")
_RUST_KEYWORDS = frozenset(
    _WORD.findall(
        "as async await break const continue dyn else enum extern false fn for if impl in let loop"
        " macro match mod move mut pub ref return static struct trait true try type unsafe use"
        " where while yield"
    )
)
# Match arm bodies that start like this can end without a comma.
_BLOCK_BODIES = frozenset(("if", "match", "while", "for", "loop", "unsafe", "const", "async")) | {
    "try",
    "'",
    "#",
}


def _clock_name(view: _RustView, match: re.Match[str], group: int = 0) -> str:
    """The matched word, marked if it is a raw identifier spelled like a keyword.

    The mark is a word character that no Rust identifier can contain, so ``r#if``
    is still a name but never looks like ``if``.
    """
    word = match[group]
    start = match.start(group)
    raw = word in _RUST_KEYWORDS and start >= 2 and view.source.startswith("r#", start - 2)
    return "\u00b2" + word if raw else word


@dataclass
class _LocalScope:
    floor: int = -1  # Locals declared at or before this token are out of reach.
    base: int = -1
    macro: bool = False
    flow: str = ""  # The local whose initializer contains the current token.
    outer: str = ""
    name: str = ""
    declared: int = -1
    arm: int = 0  # Where the current match arm, or its body, starts.
    in_body: bool = False
    angle: int = 0  # Possibly open `<` in the current arm body.
    params: int = -1  # Where the latest closure parameter list ends.
    grouped: bool = False  # Directly in `(` or `[`, where no statement can end.
    saved: list[tuple[str, int]] = field(default_factory=list[tuple[str, int]])


def _clock_barriers(tokens: list[str]) -> tuple[set[int], dict[int, int]]:
    """Delimiters that directly hold an item, or a macro that could expand to one.

    Items are visible throughout their block, so they can shadow an outer local
    even before the line that declares them. Also maps each delimiter to its partner.
    """
    barriers: set[int] = set()
    pairs: dict[int, int] = {}
    stack = [-1]
    head = ""  # The token before the current path.
    for i, word in enumerate(tokens[:-4]):
        prev = tokens[i - 1]
        # A path can also start with `::`.
        if prev != "::" if _WORD.fullmatch(word) else word == "::" and not _WORD.fullmatch(prev):
            head = prev
        if word in _ITEM_WORDS or (word == "!" and head in ("", "{", "}", ";", "]")):
            barriers.add(stack[-1])
        if word in _MATCH_CLOSE:
            stack.append(i)
        elif word in _CLOSERS:
            pairs[i] = stack.pop()
            pairs[pairs[i]] = i
    return barriers, pairs


def _clock_stop(
    tokens: list[str], pairs: dict[int, int], start: int, stops: tuple[str, ...]
) -> int:
    """First of ``stops`` at this nesting level, or where the statement or group ends."""
    j, end = start, len(tokens) - 4
    while j < end:
        word = tokens[j]
        if word in stops or word == ";" or word in _CLOSERS:
            return j
        j = pairs.get(j, j) + 1  # Jump over nested groups.
    return end


def _clock_after_value(tokens: list[str], pairs: dict[int, int], i: int, grouped: bool) -> bool:
    """Whether the ``|`` at ``i`` surely follows a value, so it cannot open a closure.

    A block may end a statement unless ``grouped``, and ``>`` may end ``=>``.
    """
    prev = tokens[i - 1]
    if prev == "}":
        return grouped
    if prev == "]":
        open_b = pairs[i - 1]
        # Closures can follow outer or inner attributes.
        return tokens[open_b - 1] != "#" and not (
            tokens[open_b - 1] == "!" and tokens[open_b - 2] == "#"
        )
    if _WORD.fullmatch(prev):
        # `break 'a |x| x` returns a closure. Only raw labels (`'r#a`) keep their `#`.
        return tokens[i - 2] not in ("'", "#") and (
            prev in ("await", "true", "false") or prev not in _RUST_KEYWORDS
        )
    return prev in (")", "?")


def _clock_guard(tokens: list[str], pairs: dict[int, int], start: int, end: int) -> int:
    """Where the guard of the match arm in ``tokens[start:end]`` begins, or ``end``.

    A comma means type arguments, or part of the previous arm. Any ``if`` may
    then belong to that arm, so keep everything.
    """
    guard = end
    j = start + (tokens[start] == ",")  # Optional after a block body.
    while j < end:
        if tokens[j] == ",":
            return end
        if tokens[j] == "if" and guard == end:
            guard = j
        j = pairs.get(j, j) + 1
    return guard


def _clock_params(tokens: list[str], pairs: dict[int, int], i: int) -> set[str]:
    """Names bound by the parameters of the ``fn`` at ``i``, without their types."""
    names: set[str] = set()
    j, end, depth = i + 2, len(tokens) - 4, 0
    while j < end and (depth or tokens[j] == "<"):  # Skip generics, which can hold `Fn(T)`.
        if tokens[j] == ";" or tokens[j] in _CLOSERS:
            return names
        arrow = tokens[j - 1] in ("-", "=")
        depth += (tokens[j] == "<") - (tokens[j] == ">" and not arrow)
        j = pairs.get(j, j) + 1
        if not depth:
            break
    if tokens[i + 1] == "(" or tokens[j] != "(" or j not in pairs:
        return names  # A function pointer type binds nothing.
    close, j, pattern, angle = pairs[j], j + 1, True, 0
    while j < close:
        after = pairs.get(j, j) + 1
        if not angle and tokens[j] in (":", ","):
            pattern = tokens[j] == ","
        elif pattern:
            names.update(tokens[j:after])
        else:
            arrow = tokens[j - 1] in ("-", "=")
            angle += (tokens[j] == "<") - (bool(angle) and tokens[j] == ">" and not arrow)
        j = after
    return names


def _clock_locals(tokens: list[str]) -> tuple[dict[int, str], dict[int, str], list[str]]:
    """Resolve plain reads to simple ``let`` bindings by lexical scope.

    Returns the local read at each token, the local whose initializer holds each
    token, and the locals copied from a pattern binding of unknown value. A local
    starts after its statement, so its initializer still sees the outer name. A
    name that any pattern, parameter or macro in the file may also bind stays
    unresolved, which keeps the stricter check by name.
    """
    reads: dict[int, str] = {}
    flows: dict[int, str] = {}
    visible: dict[str, int] = {}
    ambiguous: set[str] = set()
    in_macros: set[str] = set()
    barriers, pairs = _clock_barriers(tokens)
    scope = _LocalScope()
    stack: list[_LocalScope] = []
    for i, word in enumerate(tokens[:-4]):
        prev, nxt = tokens[i - 1], tokens[i + 1]
        if scope.flow:
            flows[i] = scope.flow
        if word == "let":
            end = _clock_stop(tokens, pairs, i + 1, ("=", "let"))
            at = i + 1 + (nxt == "mut")
            if (
                not scope.macro
                and prev in ("{", "}", ";")  # Not conditional and not behind an attribute.
                and tokens[end] == "="
                and tokens[at + 1] in ("=", ":")
                and (nxt != "mut" or _SCALAR_INIT.match("".join(tokens[end + 1 : end + 6])))
            ):
                scope.name, scope.declared, scope.flow = tokens[at], i, f"@{i}"
            else:
                ambiguous.update(tokens[i + 1 : end])
        elif word == "for":
            end = _clock_stop(tokens, pairs, i + 1, ("in", "for"))
            if tokens[end] == "in":
                ambiguous.update(tokens[i + 1 : end])
        elif word == "|":
            end = i
            while end == i or tokens[end] == "||":  # In `|x||y| z`, `||` also opens a list.
                if end == i and _clock_after_value(tokens, pairs, i, scope.grouped):
                    break
                start, end = end + 1, _clock_stop(tokens, pairs, end + 1, ("|", "||"))
                if tokens[end] in ("|", "||"):
                    ambiguous.update(tokens[start:end])
                    scope.params = end
        elif word == "=" and nxt == ">":
            # If the previous body has no clear end, the pattern has no clear start.
            end = i if scope.in_body else _clock_guard(tokens, pairs, scope.arm, i)
            ambiguous.update(tokens[scope.arm : end])
            scope.arm, scope.in_body, scope.angle = i + 2, True, 0
        elif word == "<":
            scope.angle += 1
        elif word == ">":
            if scope.angle and prev not in ("-", "="):
                scope.angle -= 1
        elif word == "else":
            scope.angle = 0  # Type arguments cannot contain `else`, so any `<` was a comparison.
        elif word == ",":
            # After a block body, this comma may instead separate type arguments or closure
            # parameters of a later arm's guard, as in `if size::<A, B>() > 0`.
            if scope.in_body and (
                tokens[scope.arm] not in _BLOCK_BODIES or (not scope.angle and i > scope.params)
            ):
                scope.arm, scope.in_body = i + 1, False
        elif word == ";":
            if scope.name:
                scope.saved.append((scope.name, visible.get(scope.name, -1)))
                visible[scope.name] = scope.declared
            scope.name, scope.flow, scope.floor = "", scope.outer, scope.base
            scope.arm, scope.in_body = i + 1, False
        elif word in _ITEM_WORDS:
            scope.floor = i
            if word == "fn" and not scope.macro:
                ambiguous.update(_clock_params(tokens, pairs, i))
        elif word in _MATCH_CLOSE:
            if word == "{" and prev not in ("<", ",", "=", "!", "const"):
                # Only a const argument or a macro type can put a block inside type arguments,
                # so before any other block, such as in `if 1 < 2 { .. }`, `<` was a comparison.
                scope.angle = 0
            macro = (prev == "!" and bool(_WORD.fullmatch(tokens[i - 2]))) or (
                tokens[i - 2] == "!" and tokens[i - 3] == "macro_rules"
            )
            floor = i if i in barriers else scope.floor
            stack.append(scope)
            scope = _LocalScope(
                floor,
                floor,
                scope.macro or macro,
                scope.flow,
                scope.flow,
                arm=i + 1,
                grouped=word != "{" and not (scope.macro or macro),
            )
        elif word in _CLOSERS:
            for name, old in reversed(scope.saved):
                visible[name] = old
            scope = stack.pop()
            if scope.in_body and pairs[i] == scope.arm and word == "}":
                scope.arm, scope.in_body = i + 1, False
        elif scope.macro:
            in_macros.add(word)
        elif (
            visible.get(word, -1) > scope.floor
            and prev not in (".", "::")
            and nxt not in ("::", "!")
        ):
            reads[i] = f"@{visible[word]}"
    names = {w for w in ambiguous if re.match(r"[^\W\d]", w)} - {"mut", "ref", "_"}
    unknown = [
        flow
        for i, flow in flows.items()
        if tokens[i] in names and tokens[i - 1] not in ("let", "mut", ".", "::", ":", "as")
    ]
    hidden = ambiguous | in_macros
    return {i: at for i, at in reads.items() if tokens[i] not in hidden}, flows, unknown


def _clock_references(view: _RustView) -> set[tuple[int, int]]:
    matches = list(re.finditer(r"::|\|\||\w+|\S", view.code))
    # Two sentinels on either side.
    tokens = [_clock_name(view, m) for m in matches] + ["", "", "", ""]
    bindings = {m.end() - 1: _clock_name(view, m, 1) for m in _CLOCK_CLOSURE.finditer(view.code)}
    bindings.update({m.end(): _clock_name(view, m, 1) for m in _CLOCK_ALIAS.finditer(view.code)})
    # A flag assignment is pinned, but parsing options is not a clock read.
    clocks = {m.start() for m in _CLOCKS.finditer(view.code) if not m[0].startswith("options")}
    # Each reference points to its innermost owner. A closure also belongs
    # to its enclosing callable. Process each reverse edge at most once.
    # A read of a local counts only if both its name and that local reach a clock.
    callers: dict[str, list[tuple[int, str, str]]] = {}
    reads, flows, pending = _clock_locals(tokens)

    def link(key: str, index: int, caller: str, local: str = "") -> None:
        callers.setdefault(key, []).append((index, caller, local))
        if local:
            callers.setdefault(local, []).append((index, caller, key))

    scope = _ClockScope()
    stack: list[_ClockScope] = []
    for i, m in enumerate(matches):
        word, nxt = tokens[i], tokens[i + 1]
        if binding := bindings.get(m.start()):
            link(binding, -1, scope.owner)
            scope.binding = binding
        owner = scope.binding or scope.owner
        if m.start() in clocks:
            pending += [owner, flows.get(i, "")]
        if word == "let":
            scope.pattern = True
            # A local inside another initializer can become part of that value.
            if (outer := flows.get(i)) and (inner := flows.get(i + 1, outer)) != outer:
                link(inner, -1, outer)
        elif word == "=":
            scope.pattern = False
        elif word == ";":
            scope.binding = scope.definition = ""
            scope.pattern = False
        elif word in ("impl", "trait") and not scope.definition:
            scope.definition = "impl:"
        elif word == "fn" and nxt != "(":
            scope.definition = ("::" if scope.associated else "") + nxt
        elif word == "macro_rules" and nxt == "!":
            scope.definition = "!" + tokens[i + 2]
        elif word in _MATCH_CLOSE:
            body = ""
            if word == "{" or scope.definition.startswith("!"):
                body, scope.definition = scope.definition, ""
            elif word == "(" and scope.definition.startswith("::"):
                # A zero-argument pool.run() cannot invoke run(&self, client, ...).
                # Unknown receiver types with compatible signatures stay protected.
                prefix = ".0" if _CLOCK_NO_ARGS.match(view.code, m.start()) else ".+"
                link(scope.definition, -1, prefix + scope.definition[2:])
            stack.append(scope)
            scope = _ClockScope(body or owner, body == "impl:", pattern=scope.pattern)
        elif word in _CLOSERS:
            scope = stack.pop()
        elif not scope.pattern and _WORD.fullmatch(word):
            local = reads.get(i, "")
            for key in _clock_keys(tokens, i):
                link(key, i, owner, local)
                if flow := flows.get(i):
                    # A value copied from a local depends on that local, not on its name.
                    link(local or key, -1, flow)

    sites: set[tuple[int, int]] = set()
    seen = {""}
    while pending:
        key = pending.pop()
        if key in seen:
            continue
        seen.add(key)
        for index, caller, other in callers.get(key, ()):
            if other and other not in seen:
                continue
            pending.append(caller)
            if index >= 0:
                ref = matches[index]
                end = matches[index + 1].end() if tokens[index + 1] in ("(", "!") else ref.end()
                sites.add((ref.start(), end))
    return sites


def _clock_sites(view: _RustView) -> Counter[str]:
    """Pin timing expressions and their transitive callers in source order."""
    # Ignore code-generation hints only here, not in the inline-test policy.
    source = list(view.source)
    for hint in _CLOCK_HINT.finditer(view.code):
        source[hint.start() : hint.end()] = _blank(hint[0])
    scoped = _ClockView("".join(source))
    sites = _clock_references(scoped)
    ends = dict(scoped.spans or ())
    for match in _CLOCKS.finditer(scoped.code):
        end = match.end()
        if match[0].startswith("bill") and end - 1 in ends:
            end = ends[end - 1] + 1
        sites.add((match.start(), end))
    return Counter(scoped.key(scoped.item_start(start), end) for start, end in sorted(sites))


def _counted(keys: Iterable[Callable[[], str]], limit: int | None) -> Counter[str] | None:
    """Count keys, or None as soon as there are more than ``limit``.

    Callers reject any key the old source lacks, and more keys than the old source had
    must include one. Stopping there bounds the work, since each key can cost a scan.
    """
    found: Counter[str] = Counter()
    for n, key in enumerate(keys):
        if limit is not None and n >= limit:
            return None
        found[key()] += 1
    return found


def _binding_items(code: str, protected: set[str]) -> Iterator[re.Match[str]]:
    for m in re.finditer(r"\b(?:macro_rules\s*!\s*|macro\s+)(\w+)", code):
        if m[1] in protected:
            yield m
    yield from re.finditer(r"\b(?:macro_rules\s*!\s*|macro\s+)\$", code)
    yield from re.finditer(r"\b(?:mod\s+|extern\s+crate\s+\w+\s+as\s+)(?:std|core)\b", code)


def _binding_keys(
    view: _RustView, protected: set[str], matches: Iterator[re.Match[str]]
) -> Iterator[Callable[[], str]]:
    source, code = view.source, view.code
    head_ends: list[int] = []

    def scoped(m: re.Match[str]) -> str:
        return view.key(view.item_start(m.start()), m.end())

    def attr_item(m: re.Match[str]) -> str:
        start = view.item_start(m.start())
        end = _next_in(head_ends, start)
        return view.key(start, len(code) if end < 0 else end)

    def text(m: re.Match[str]) -> str:
        return source[m.start() : m.end()]

    for m in _USE_DECL.finditer(code):
        if protected.intersection(_WORD.findall(m[0])) or re.search(r"\bas\s+(?:std|core)\b", m[0]):
            # Include attributes and enclosing items: a cfg on either removes the import.
            yield partial(scoped, m)
    macro_uses = [m.start() for m in _MACRO_USE_WORD.finditer(code)]
    if macro_uses:
        head_ends = [m.start() for m in _HEAD_END.finditer(code)]
        for m in _RUST_ATTR.finditer(code):
            if 0 <= _next_in(macro_uses, m.end()) < view.attr_end(m.start()):
                # The attribute imports macros, so a cfg anywhere on its item matters.
                yield partial(attr_item, m)
    for m in re.finditer(
        r"(?:\[|,)\s*(?:macro_export\b|macro_use\b|no_implicit_prelude\b|path\s*=(?!=))[^\]]*(?:\]|$)",
        code,
    ):
        yield partial(text, m)
    items = list(matches)
    if items:
        ends: dict[int, int | None] = {}
        reverse: _RangeDigests | None = None

        def item(match: re.Match[str]) -> str:
            nonlocal ends, reverse
            if reverse is None:  # Presence-only checks never evaluate a key.
                ends = _item_extents(code, [m.end() for m in items])
                # Shared ends become shared prefixes when hashed right to left.
                reverse = _RangeDigests(source[::-1])
            end = ends[match.end()] or len(code)
            return reverse.digest(len(code) - end, len(code) - match.start())

        for m in sorted(items, key=lambda match: -match.start()):
            yield partial(item, m)


def _bindings(
    view: _RustView, protected: set[str], *, limit: int | None = None
) -> Counter[str] | None:
    """Count exact definitions/imports, not just names, to detect replacements."""
    matches = _binding_items(view.code, protected)
    # Diff-only checks need one witness, not a sorted list of every match.
    # If exhausted, still check imports and attributes through the usual path.
    if limit == 0 and next(matches, None) is not None:
        return None
    return _counted(_binding_keys(view, protected, matches), limit)


def _forbidden_test_attrs(view: _RustView, *, limit: int | None = None) -> Counter[str] | None:
    """Attributes that could disable a test, except exact platform gates.

    ``_FORBIDDEN_TEST_ATTR`` is located in fully masked code, then the platform
    exemption is matched at the same offset with literals visible (masking
    preserves offsets), so text inside comments or strings cannot earn it.
    """

    def text(start: int) -> str:
        return " ".join(view.literal[start : view.attr_end(start)].split())

    return _counted(
        (
            partial(text, m.start())
            for m in _FORBIDDEN_TEST_ATTR.finditer(view.code)
            if not _PLATFORM_CFG_ATTR.match(view.literal, m.start())
        ),
        limit,
    )


def inline_tests_changed(problem: str, patch: str) -> bool:
    """Cheap diff-only screen for edits to inline tests.

    A diff cannot show which item an attribute lands on when that item is a
    context line, and joining added lines from separate hunks can misread an
    attribute. Callers must also run :func:`rust_tests_preserved` on the full pre-
    and post-patch sources, which decides both cases.
    """
    if problem not in (FP2_INDEX, FP2_CORE):
        return False
    for delta in _parse_diff(patch)[0]:
        if not delta.path.endswith(".rs"):
            continue
        removed, _ = _scan_rust(
            "\n".join(delta.removed),
            blank_strings=True,
            strip_raw_ident=True,
            allow_shebang=False,
        )
        added_text = "\n".join(delta.added)
        views = [_RustView(added_text, full_file=False)]
        if added_text.startswith("#!") or added_text.startswith("\ufeff#!"):
            views.append(_RustView(added_text, full_file=True))
        removed_mods = Counter(" ".join(removed[s:e].split()) for s, e in _external_mods(removed))
        for added_view in views:
            added = added_view.code
            if _bindings(added_view, RESERVED_TEST_MACROS, limit=0) is None or (
                RESERVED_TEST_MACROS | {"std", "core"}
            ).intersection(re.findall(r"\bas\s+(\w+)", added)):
                return True
            if _TEST_MARKER.search(removed) or _forbidden_test_attrs(added_view, limit=0) is None:
                return True
            added_mods = Counter(" ".join(added[s:e].split()) for s, e in _external_mods(added))
            if removed_mods - added_mods:
                return True
    return False


def _path_attr_count(code: str) -> tuple[int, int]:
    count = 0
    pos = 0
    while match := _RUST_ATTR.search(code, pos):
        stack = ["]"]
        pos = match.end()
        while stack:
            if pos == len(code):
                return count, 1
            ch = code[pos]
            if ch in _MATCH_CLOSE:
                stack.append(_MATCH_CLOSE[ch])
            elif ch in _CLOSERS and ch != stack.pop():
                return count, 1
            pos += 1
        if re.search(r"\bpath\s*=(?!=)", code[match.end() : pos]):
            count += 1
    return count, 0


_LEAN_USE_RUST = re.compile(r"\b(?:cfg|cfg_attr|include(?:_str|_bytes)?)\b")
_LEAN_SHEBANG_LINE = re.compile(r"(?m)^\ufeff?#!")
_USE_INCLUDE = re.compile(r"\binclude(?:_str|_bytes)?\b")
_CFG_BARE = re.compile(r"\bcfg(?:_attr)?\b(?!\s*(?:!\s*[(\[{]|\())")
_CFG_OPEN = re.compile(r"\bcfg(?:_attr)?(?:\s*!\s*([(\[{])|\s*(\())")
_CFG_TEST_OR_DOLLAR = re.compile(r"\btest\b|\$")
_LEAN_COMMENT_START = re.compile(r"--|/-")
_C_COMMENT_START = re.compile(r"//|/\*")


def _rust_in_lean_code(code: str) -> bool:
    return bool(
        _MACRO_DEF.search(code)
        or re.search(r"\bmacro_rules\b(?!\s*\|)", code)
        or re.search(r"\b(?:cfg(?:_attr)?|include(?:_str|_bytes)?)\s*!|\bcfg(?:_attr)?\s*\(", code)
        or any(_LEAN_USE_RUST.search(m[0], 3) for m in _USE_DECL.finditer(code))
        or re.search(r"#\s*(?:!\s*\[|\[\s*(?:[A-Za-z_]\w*\s*(?=::|[=(\]\[{])|::))", code)
    )


def _rust_in_lean(added: str) -> bool:
    # Lean also has include directives, cfg variables, macro_rules | ... and #[...] arrays.
    # Check both without shebang stripping (safe for hunks away from line 1 such as
    # `#! include!(...)`) and with shebang stripping from line 1 or any `#!` line
    # (safe for new files or line-1 hunks starting with `#!/*` or `#!"`).
    # Real Lean files have no `#!` lines; cap the rescan count and fail closed above it
    # so many `#!` lines cannot trigger O(N^2) suffix rescans.
    shebang_starts: list[int] = []
    for match in _LEAN_SHEBANG_LINE.finditer(added):
        shebang_starts.append(match.start())
        if len(shebang_starts) > _MAX_LEAN_SHEBANG_LINES:
            return True
    code, _ = _scan_rust(added, blank_strings=True, strip_raw_ident=True, allow_shebang=False)
    if _rust_in_lean_code(code):
        return True
    for start in shebang_starts:
        shebang_code, _ = _scan_rust(
            added[start:],
            blank_strings=True,
            strip_raw_ident=True,
            allow_shebang=True,
        )
        if _rust_in_lean_code(shebang_code):
            return True
    return False


def _cfg_test_count(code: str) -> tuple[int, int]:
    tests = 0
    count = len(_CFG_BARE.findall(code))
    matches = list(_CFG_OPEN.finditer(code))
    if not matches:
        return tests, count
    stacks: dict[str, list[int]] = {"(": [], "[": [], "{": []}
    close_after: dict[int, int] = {}
    for idx, ch in enumerate(code):
        if ch in stacks:
            stacks[ch].append(idx)
        elif ch in _CLOSER_TO_OPENER:
            stack = stacks[_CLOSER_TO_OPENER[ch]]
            if stack:
                close_after[stack.pop()] = idx + 1
    test_hits = [m.start() for m in _CFG_TEST_OR_DOLLAR.finditer(code)]
    for match in matches:
        end = close_after.get(match.end() - 1)
        if end is None:
            count += 1
        else:
            hit_idx = bisect_left(test_hits, match.end())
            if hit_idx < len(test_hits) and test_hits[hit_idx] < end:
                tests += 1
    return tests, count


_MACRO_DEF = re.compile(r"\b(?:macro_rules\s*!|macro\s+\w)")
_MACRO_CALL = re.compile(r"((?:\b\w+\s*::\s*)*)\b(\w+)(?:\s*(!(?!\=)))?")
_PATH_ROOTS = frozenset(("crate", "self", "super", "std", "core", "alloc"))


def _macro_definitions(view: _RustView) -> list[str]:
    # Diff hunks can omit the header entirely. Compare complete declarations
    # using masked offsets but retain literal and comment bytes in the body.
    # Attributes and enclosing headers count: a cfg or wrapper can remove the macro.
    matches = list(_MACRO_DEF.finditer(view.code))
    ends = _item_extents(view.code, [m.end() for m in matches])
    return [view.key(view.item_start(m.start()), ends[m.end()] or len(view.code)) for m in matches]


def _test_items(view: _RustView) -> list[tuple[int, int]] | None:
    """``(start, end)`` of every test item, or None if one has no clear end."""
    markers = [m.start() for m in _TEST_MARKER.finditer(view.code)]
    ends = _item_extents(view.code, markers)
    items: list[tuple[int, int]] = []
    for pos in markers:
        end = ends[pos]
        if end is None:
            return None
        items.append((view.item_start(pos), end))
    return items


def _mod_open_name(literal: str, open_idx: int) -> str | None:
    """Return ``name`` when ``literal[:open_idx + 1]`` ends with ``mod <name> {``."""
    if open_idx >= len(literal) or literal[open_idx] != "{":
        return None
    j = open_idx - 1
    while j >= 0 and literal[j].isspace():
        j -= 1
    if j == open_idx - 1 or j < 0 or not (literal[j].isalnum() or literal[j] == "_"):
        return None
    name_end = j + 1
    while j >= 0 and (literal[j].isalnum() or literal[j] == "_"):
        j -= 1
    name_start = j + 1
    ws_before_name = j
    while j >= 0 and literal[j].isspace():
        j -= 1
    if j == ws_before_name or j < 2 or literal[j - 2 : j + 1] != "mod":
        return None
    if j >= 3 and (literal[j - 3].isalnum() or literal[j - 3] == "_"):
        return None
    return literal[name_start:name_end]


def _indirect_imports(
    view: _RustView, test_starts: list[int], prefixes: set[str]
) -> tuple[Counter[str], Counter[str]]:
    """``(ungated, gated)`` imports that may supply a test macro without naming it.

    These are globs, and imports of a module that a test names in ``sub::check!``.
    Only imports visible to such a test count, so ``use super::*`` in an unrelated
    module stays ordinary code. ``std`` cannot supply a crate's own macros.
    """
    ungated: Counter[str] = Counter()
    gated: Counter[str] = Counter()
    if not test_starts:
        return ungated, gated
    all_test_opens = view.enclosing_opens_union(test_starts)
    span_visible: dict[int, bool] = {}

    for m in _SUPPLY_DECL.finditer(view.code):
        if re.match(r"use\s+(?:::\s*)?(?:std|core|alloc)\b", m[0]):
            continue
        if "*" not in m[0] and not prefixes.intersection(_WORD.findall(m[0])):
            continue
        start = view.item_start(m.start())
        if not view.enclosing_visible_to(start, prefixes, all_test_opens, span_visible):
            continue
        is_gated = view.enclosing_has_cfg(start) or view.has_cfg_attr(start, m.start())
        bucket = gated if is_gated else ungated
        bucket[" ".join(m[0].split())] += 1
    return ungated, gated


def rust_tests_preserved(before: str, after: str) -> bool:
    """Existing tests, and what supplies them, must stay live, identically scoped and unchanged.

    Tests, macro definitions, external modules and macro imports are compared with
    the full header of every enclosing delimiter, so a platform gate or a wrapper
    at any level counts as a change. Unbalanced sources fail closed.

    Known limits: glob and module-prefix imports are traced only for macros that a
    test in the same file calls directly, not through a helper function, a re-export
    in another module or another file. Ordinary functions a test calls are not
    protected, because changing them is the task.
    """
    old, new = _RustView(before), _RustView(after)
    if not old.lex_ok or not new.lex_ok or old.spans is None or new.spans is None:
        return False
    # Compare the counts first: many definitions can share one far end.
    if len(_MACRO_DEF.findall(old.code)) != len(_MACRO_DEF.findall(new.code)):
        return False
    if _macro_definitions(old) != _macro_definitions(new):
        return False
    # The diff-only screen joins hunks and cannot see context, so recheck here.
    old_attrs = _forbidden_test_attrs(old) or Counter[str]()
    new_attrs = _forbidden_test_attrs(new, limit=old_attrs.total())
    if new_attrs is None or new_attrs - old_attrs:
        return False
    old_tests, new_tests = _test_items(old), _test_items(new)
    if old_tests is None or new_tests is None:
        return False

    def test_keys(view: _RustView, items: list[tuple[int, int]]) -> Counter[str]:
        found: Counter[str] = Counter()
        for item, count in Counter(items).items():
            found[view.key(*item)] += count
        return found

    old_test_keys = test_keys(old, old_tests)
    if old_test_keys:
        old_lengths = {e - s for s, e in old_tests}
        new_matching = [(s, e) for s, e in new_tests if e - s in old_lengths]
        if old_test_keys - test_keys(new, new_matching):
            return False

    def modules(view: _RustView) -> Counter[str]:
        return Counter(
            view.key(view.item_start(start), end) for start, end in _external_mods(view.code)
        )

    old_mods = modules(old)
    if old_mods and old_mods - modules(new):
        return False
    called: set[str] = set()
    prefixes: set[str] = set()
    intervals: list[tuple[int, int]] = []
    for start, end in sorted(set(old_tests)):
        if intervals and start < intervals[-1][1]:
            left, right = intervals[-1]
            intervals[-1] = left, max(right, end)
        else:
            intervals.append((start, end))
    for start, end in intervals:
        for m in _MACRO_CALL.finditer(old.code, start, end):
            if m[3] is None:
                continue
            called.add(m[2])
            prefixes.update(_WORD.findall(m[1]))
    prefixes -= _PATH_ROOTS
    protected = RESERVED_TEST_MACROS | called
    old_bindings = _bindings(old, protected) or Counter[str]()
    new_bindings = _bindings(new, protected, limit=old_bindings.total())
    if new_bindings is None or new_bindings - old_bindings:
        return False
    if called - RESERVED_TEST_MACROS:
        old_free, old_gated = _indirect_imports(old, [s for s, _ in old_tests], prefixes)
        new_free, new_gated = _indirect_imports(new, [s for s, _ in new_tests], prefixes)
        # Deleting an import or adding a gated one is ordinary. Doing both can gate
        # one, and respelling it must not hide that, so the texts are not matched up.
        if old_free - new_free and new_gated - old_gated:
            return False
    return True


def _strip_tokens_comments(
    text: str, start_re: re.Pattern[str], line_prefix: str, block_close: str
) -> str:
    out: list[str] = []
    i = 0
    while match := start_re.search(text, i):
        out.append(text[i : match.start()])
        if match[0] == line_prefix:
            nl = text.find("\n", match.end())
            if nl < 0:
                return "".join(out)
            i = nl
        else:
            end = text.find(block_close, match.end())
            if end < 0:
                out.append(match[0][:1])
                tail = re.sub(re.escape(line_prefix) + r"[^\n]*", "", text[match.start() + 1 :])
                out.append(tail)
                return "".join(out)
            i = end + len(block_close)
    out.append(text[i:])
    return "".join(out)


def _tokens(path: str, lines: list[str]) -> str:
    joined = "\n".join(lines)
    if path.endswith(".rs"):
        text, _ = _scan_rust(joined, blank_strings=False, allow_shebang=False)
        return "".join(text.split())
    if path.startswith("plan/"):
        text = re.sub(r"\#[^\n]*", "", joined)
    elif path.endswith(".lean"):
        text = _strip_tokens_comments(joined, _LEAN_COMMENT_START, "--", "-/")
    else:
        text = _strip_tokens_comments(joined, _C_COMMENT_START, "//", "*/")
    return "".join(text.split())


_RUST_PATTERNS = (
    r"\binclude(?:_str|_bytes)?\s*!",
    r"\bexit\s*\(\s*0\s*\)",
    r"overflow-checks|panic\s*=",
)


def _rust_counts(problem: str, path: str, code: str) -> Counter[str]:
    counts = _std_imports(code)
    counts.update(re.findall(_ASM + r"(?=\s*!)", code))
    for pattern in _RUST_PATTERNS:
        counts[pattern] = len(re.findall(pattern, code))
    counts[r"\buse\b[^;]*\binclude(?:_str|_bytes)?\b"] = sum(
        1 for m in _USE_DECL.finditer(code) if _USE_INCLUDE.search(m[0], 3)
    )
    counts["path"], counts["unbalanced"] = _path_attr_count(code)
    counts["cfg"], counts["bare_cfg"] = _cfg_test_count(code)
    if path not in _SIMD:
        counts["unsafe"] = len(re.findall(r"\bunsafe\b", code))
    if problem in (FP2_INDEX, FP2_CORE):
        counts["macro"] = len(_MACRO_DEF.findall(code))
    return counts


def _rust_violation(
    problem: str, path: str, added_nonstr: str, added_code: str, changed: str
) -> bool:
    return bool(
        any(_rust_counts(problem, path, added_nonstr).values())
        # Fragments can lack their attribute opener.
        or re.search(r"(?:\[|,|\()\s*path\s*=(?!=)", added_nonstr)
        or re.search(r"overflow-checks|panic\s*=", changed)
        or re.search(
            r'"(?:NO:|YES\b)|(?:examples/stored|proved/stored|fixtures)/|\b(?:proof|hash)\w*\s*(?:==|!=)\s*(?:b?"|\[|0x)',
            added_code,
            re.I,
        )
    )


def _matching_blocks(old: list[str], new: list[str]) -> list[tuple[int, int, int]]:
    """The blocks of ``difflib.SequenceMatcher(None, old, new)``, without its rescans.

    difflib splits a region at its longest match (first in ``old``, then in ``new``) and
    searches both sides afresh, which repeats almost all the work when matches are short.
    Here every diagonal run is found once and taken from a heap in that same order. A run
    cut by an earlier match goes back in pieces.
    """
    where: dict[str, list[int]] = {}
    for j, line in enumerate(new):
        where.setdefault(line, []).append(j)
    if len(new) >= 200:  # difflib's autojunk rule: very common lines never start a match
        where = {line: at for line, at in where.items() if len(at) <= len(new) // 100 + 1}
    heap: list[tuple[int, int, int]] = []
    open_runs: dict[int, int] = {}
    for i in range(len(old) + 1):
        runs: dict[int, int] = {}
        for j in where.get(old[i], ()) if i < len(old) else ():
            runs[j + 1] = open_runs.pop(j, 0) + 1
        heap.extend((-size, i - size, j - size) for j, size in open_runs.items())
        open_runs = runs
    heapq.heapify(heap)
    # Unmatched regions, ascending and disjoint in both files.
    regions = [(0, len(old), 0, len(new))]
    blocks: list[tuple[int, int, int]] = []

    def take(at: int, i: int, j: int, size: int) -> None:
        """Grow a match over equal common lines, then split its region around it."""
        alo, ahi, blo, bhi = regions[at]
        while i > alo and j > blo and old[i - 1] == new[j - 1]:
            i, j, size = i - 1, j - 1, size + 1
        while i + size < ahi and j + size < bhi and old[i + size] == new[j + size]:
            size += 1
        if size:
            blocks.append((i, j, size))
            sides = [(alo, i, blo, j), (i + size, ahi, j + size, bhi)]
            regions[at : at + 1] = [r for r in sides if r[0] < r[1] and r[2] < r[3]]

    while heap:
        negated, i, j = heapq.heappop(heap)
        size = -negated
        at = max(bisect_right(regions, i, key=lambda r: r[0]) - 1, 0)
        while at < len(regions) and regions[at][0] < i + size:
            alo, ahi, blo, bhi = regions[at]
            skip = max(alo - i, blo - j, 0)
            left = min(ahi - i, bhi - j, size) - skip
            if left == size:
                take(at, i, j, size)
                break
            if left > 0:
                heapq.heappush(heap, (-left, i + skip, j + skip))
            at += 1
    # With no run left, difflib still matches common lines at the start of a region.
    for at in range(len(regions) - 1, -1, -1):
        take(at, regions[at][0], regions[at][2], 0)
    return sorted(blocks)


def _masked_delta(before: str, after: str) -> tuple[str, str]:
    old, new = before.splitlines(), after.splitlines()
    removed: list[str] = []
    added: list[str] = []
    i = j = 0
    for at, to, size in [*_matching_blocks(old, new), (len(old), len(new), 0)]:
        removed.extend(old[i:at])
        added.extend(new[j:to])
        i, j = at + size, to + size
    return "\n".join(removed), "\n".join(added)


def fp2_rust_policy_preserved(problem: str, path: str, before: str, after: str) -> bool:
    """Mask before diffing so unchanged lines establish literal and comment state."""
    if (
        problem not in (FP2_FAST, FP2_INDEX, FP2_CORE)
        or not path.endswith(".rs")
        or before == after
    ):
        return True
    # Pure profiling infrastructure. In particular, never expose NOW through
    # an accessor that would be invisible to a caller's single-file scan.
    if path == _BILL_HARNESS:
        return False
    base, candidate = _RustView(before), _RustView(after)
    old, new = base.code, candidate.code
    if not base.lex_ok or not candidate.lex_ok:
        return False
    _, nonstr = _masked_delta(old, new)
    old_lit, new_lit = base.literal, candidate.literal
    removed, added = _masked_delta(old_lit, new_lit)
    if _rust_violation(problem, path, nonstr, added, removed + "\n" + added):
        return False
    # Count across unchanged boundaries without rejecting pre-existing uses.
    references = _file_references(new)
    if not references <= _file_references(old):
        return False
    if _protected_blocks(old, old_lit) != _protected_blocks(new, new_lit):
        return False
    # A changed line can retain an existing diagnostic stream call.
    streams = r"\bio\s*::\s*(stdout|stderr)\b"
    if not Counter(re.findall(streams, new)) <= Counter(re.findall(streams, old)):
        return False
    if not Counter(re.findall(_ARGS, new)) <= Counter(re.findall(_ARGS, old)):
        return False
    if not _clock_uses(new) <= _clock_uses(old):
        return False
    if _CLOCKS.search(new):
        if base.spans is None or candidate.spans is None:
            return False
        if not _clock_sites(candidate) <= _clock_sites(base):
            return False
    return _rust_counts(problem, path, new) <= _rust_counts(problem, path, old)


def fp2_violation(problem: str, delta: _FileDelta) -> bool:
    path = delta.path
    added = "\n".join(delta.added)
    removed = "\n".join(delta.removed)
    changed = removed + "\n" + added
    if problem in (FP2_FAST, FP2_INDEX, FP2_CORE):
        if problem == FP2_CORE and path.startswith("proved/FV/") and path.endswith(".lean"):
            banned = r"macro|notation|syntax|elab|instance|attribute|sorry|admit|axiom|native_decide|unsafe|implemented_by|csimp|open\s+door|KL\.Door"
            if path != "proved/FV/Gen/FunsExternal.lean":
                banned += "|opaque|extern"
            return _rust_in_lean(added) or bool(re.search(r"\b(?:" + banned + r")\b", added, re.I))
        if path == _BILL_HARNESS or not path.endswith(".rs"):
            return True
        shebang_modes = (
            (False, True) if (added.startswith("#!") or added.startswith("\ufeff#!")) else (False,)
        )
        removed_nonstr, _ = _scan_rust(
            removed, blank_strings=True, strip_raw_ident=True, allow_shebang=False
        )
        for allow_shebang in shebang_modes:
            added_code, _ = _scan_rust(
                added, blank_strings=False, strip_raw_ident=True, allow_shebang=allow_shebang
            )
            added_nonstr, _ = _scan_rust(
                added, blank_strings=True, strip_raw_ident=True, allow_shebang=allow_shebang
            )
            if path.startswith(_FAST_PREFIX) and not _fast_allowed(
                added, allow_shebang=allow_shebang
            ):
                return True
            if _rust_violation(problem, path, added_nonstr, added_code, changed):
                return True
            # Only the full-file check can see wrappers outside the hunk.
            if not _clock_uses(added_nonstr) <= _clock_uses(removed_nonstr):
                return True
            if _CLOCKS.search(added_nonstr) and not _clock_prefixes(
                added_nonstr
            ) <= _clock_prefixes(removed_nonstr):
                return True
        return False
    if problem == FP2_PLAN:
        return bool(re.search(r"BITS_(?:ROUND|TOTAL)|\bskip\s*\(", changed))
    if problem == FP2_GPU:
        return bool(
            re.search(
                r"--padding(?:=|\s+)skip|--(?:no-)?check|(?:skip|disable)_?(?:check|wipe)",
                changed,
                re.I,
            )
            or re.search(r'\b(?:zeroize|explicit_bzero|wipe)\s*\(|#include\s+"care.h"', removed)
        )
    return True


def _check_diff(text: str, config: AntiVacuityConfig) -> list[str]:
    deltas, errors = _parse_diff(text)
    violations = [f"unparseable candidate diff: {err}" for err in errors]
    removed_code: list[str] = []
    added_code: list[str] = []
    if config.fp2_problem and not any(
        _tokens(d.path, d.added) != _tokens(d.path, d.removed) for d in deltas
    ):
        violations.append("FP2 patch has no substantive change")
    for delta in deltas:
        if config.fp2_problem and fp2_violation(config.fp2_problem, delta):
            violations.append(f"FP2 policy violation in {delta.path!r}")
        if not _is_dafny(delta.path):
            continue
        added = strip_dafny_comments("\n".join(delta.added))
        removed = strip_dafny_comments("\n".join(delta.removed))
        added_code.append(added)
        removed_code.append(removed)
        if config.forbid_dafny_cheats:
            violations.extend(
                _cheat_findings(added, f"added lines of {delta.path!r}", delta.added_lines)
            )
    all_removed = "\n".join(removed_code)
    all_added = "\n".join(added_code)
    for clause in config.required_ensures:
        if _contains_clause(all_removed, clause) and not _has_intact_clause(all_added, clause):
            violations.append(f"required clause {_normalize(clause)!r} removed or weakened")
    return violations


def _check_plain(text: str, where: str, config: AntiVacuityConfig) -> list[str]:
    code = strip_dafny_comments(text)
    violations: list[str] = []
    if config.forbid_dafny_cheats:
        violations.extend(_cheat_findings(code, where, None))
    for clause in config.required_ensures:
        if not _has_intact_clause(code, clause):
            violations.append(f"required clause {_normalize(clause)!r} missing from {where}")
    return violations


def check_static_anti_vacuity(text: str, config: AntiVacuityConfig) -> AntiVacuityReport:
    """Run Surface B checks on candidate ``text`` (a unified diff or a Dafny file).

    Diff input: cheats are searched only in added lines of ``.dfy`` files, and a
    required ``ensures`` clause that appears on a removed line must reappear
    intact on an added line. Plain input is treated as one Dafny file: cheats are
    searched everywhere and every required clause must be present intact.
    """
    if _looks_like_diff(text):
        return _report(_check_diff(text, config), config)
    return _report(_check_plain(text, "candidate text", config), config)


def check_workspace_anti_vacuity(
    files: Mapping[str, str], config: AntiVacuityConfig
) -> AntiVacuityReport:
    """Run Surface B checks over post-patch Dafny files ``{relative_path: text}``.

    Cheats are rejected in every ``.dfy`` file. Each required clause must be
    present intact in at least one ``.dfy`` file, so deleting the file that
    carried the spec, or having no Dafny sources at all, fails closed.
    """
    violations: list[str] = []
    stripped: list[str] = []
    for path in sorted(files):
        if not _is_dafny(path):
            continue
        code = strip_dafny_comments(files[path])
        stripped.append(code)
        if config.forbid_dafny_cheats:
            violations.extend(_cheat_findings(code, repr(path), None))
    for clause in config.required_ensures:
        if not any(_has_intact_clause(code, clause) for code in stripped):
            violations.append(f"required clause {_normalize(clause)!r} missing from workspace")
    return _report(violations, config)
