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
  are executed by the Witness (not here) through the same sandbox backend; any
  hostile command that exits 0 means the spec admitted a mutant and the
  candidate is rejected as vacuous.

Everything in this module is pure: no subprocesses, no network, no filesystem.
Diagnostics are bounded by :attr:`AntiVacuityConfig.max_diagnostic_bytes` and
never echo candidate source text, only file paths, line numbers, and rule names.
"""

from __future__ import annotations

import difflib
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import cast

from swarmlab.contracts.fp2 import FP2_CORE, FP2_FAST, FP2_GPU, FP2_INDEX, FP2_PLAN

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
        for command in self.hostile_commands:
            if not command or not all(arg for arg in command):
                raise ValueError("hostile_commands entries must be non-empty argv tuples")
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
    """
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            end = text.find("\n", i)
            end = n if end < 0 else end
            out.append(" " * (end - i))
            i = end
        elif ch == "/" and nxt == "*":
            depth, j = 1, i + 2
            while j < n and depth:
                if text.startswith("/*", j):
                    depth, j = depth + 1, j + 2
                elif text.startswith("*/", j):
                    depth, j = depth - 1, j + 2
                else:
                    j += 1
            if depth:
                out.append(ch)
                i += 1
                continue
            out.append(_blank(text[i:j]))
            i = j
        elif ch == "@" and nxt == '"':
            end = _verbatim_end(text, i + 2)
            if end is None:
                out.append('@"')
                i += 2
                continue
            out.append('@"' + _blank(text[i + 2 : end - 1]) + '"')
            i = end
        elif ch == '"':
            end = _string_end(text, i + 1)
            if end is None:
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
        for match in pattern.finditer(code):
            offset_line = code.count("\n", 0, match.start())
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
_FORBIDDEN_TEST_ATTR = re.compile(
    r"#\s*!?\s*\[\s*(?:(?:\w*\s*::\s*)*(?:cfg\s*\(|cfg_attr\s*\(|should_panic\b|ignore\b))"
)
# A complete outer platform gate, e.g. ``#[cfg(not(target_os = "linux"))]``. The
# pinned sources use these on ordinary code, so one on an added line says nothing
# about tests by itself. Everything else (``any()``, features, ``cfg_attr``, inner
# attributes, unfinished fragments) stays forbidden.
_PLATFORM_CFG = r'target_(?:os|arch)\s*=\s*"[a-z0-9_]+"\s*'
_PLATFORM_CFG_ATTR = re.compile(
    r"#\s*\[\s*cfg\s*\(\s*(?:" + _PLATFORM_CFG + r"|not\s*\(\s*" + _PLATFORM_CFG + r"\)\s*)\)\s*\]"
)
_INNER_CFG_ATTR = re.compile(r"#\s*!\s*\[\s*(?:(?:\w*\s*::\s*)*(?:cfg|cfg_attr))\s*\(")
_EXT_MOD = re.compile(r"\b(?:pub(?:\s*\([^)]*\))?\s+)?mod\s+[A-Za-z_]\w*\s*;")
_RAW_IDENT = re.compile(r"(?<![A-Za-z0-9_])r#(?=[A-Za-z_])")
_FAST_BANNED = re.compile(
    r"\b(?:println|print|eprintln|eprint|write|writeln|dbg|asm|global_asm|naked_asm|"
    r"include(?:_bytes|_str)?|env|option_env|macro_rules)\s*!"
    r"|\b(?:io|process|env|fs|net|libc)\s*::|\b(?:abort|exit)\s*\("
    r"|\b(?:host|mmap|madvise|extern|syscall|no_mangle|export_name|link_section|link|global_allocator|no_implicit_prelude)\b"
    r"|(?:\[|,)\s*used\b(?=\s*[\](,])|(?:\[|,)\s*path\s*=(?!=)|\bmacro\s+[\w$]"
    r"|\bsafe\s+fn\b"
    r"|\bfn\s+[A-Za-z_]\w*\s*(?:<[^>]*>)?\s*\([^)]*\)(?:\s*->\s*(?:[^;{\[]|\[[^\]]*\])+)?\s*;",
    re.S,
)


def _strip_raw_ident(code: str) -> str:
    """Replace raw-identifier prefixes with spaces while preserving character offsets."""
    return _RAW_IDENT.sub("  ", code)


def _mask_rust(source: str, *, blank_strings: bool = True) -> str:
    """Blank Rust comments (and optionally string/char literals), preserving length and newlines.

    String and char literals are always lexed so ``//`` and ``/*`` inside literals
    never begin a comment. Unterminated comments or string literals are left
    unstripped (fail closed). Rust lifetimes like ``'a`` are not mistaken for
    char literals.
    """
    out: list[str] = []
    i, n = 0, len(source)
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            end = source.find("\n", i + 2)
            stop = n if end < 0 else end
            out.append(" " * (stop - i))
            i = stop
            continue
        if ch == "/" and nxt == "*":
            depth = 1
            j = i + 2
            while j < n and depth > 0:
                if source[j : j + 2] == "/*":
                    depth += 1
                    j += 2
                elif source[j : j + 2] == "*/":
                    depth -= 1
                    j += 2
                else:
                    j += 1
            if depth == 0:
                out.append(_blank(source[i:j]))
                i = j
                continue
            out.append(source[i:])
            break
        # Raw strings: r"...", r#"..."#, br#"..."#, cr#"..."#.
        raw_prefix = 0
        prev = source[i - 1] if i > 0 else ""
        if not (prev.isalnum() or prev == "_"):
            if ch == "r":
                raw_prefix = 1
            elif ch in ("b", "c") and nxt == "r":
                raw_prefix = 2
        if raw_prefix:
            j = i + raw_prefix
            hashes = 0
            while j < n and source[j] == "#":
                hashes += 1
                j += 1
            if j < n and source[j] == '"':
                closer = '"' + ("#" * hashes)
                end = source.find(closer, j + 1)
                if end >= 0:
                    stop = end + len(closer)
                    out.append(_blank(source[i:stop]) if blank_strings else source[i:stop])
                    i = stop
                    continue
                out.append(source[i:])
                break
        if ch == '"':
            j = i + 1
            closed = False
            while j < n:
                if source[j] == "\\":
                    j += 2
                elif source[j] == '"':
                    j += 1
                    closed = True
                    break
                else:
                    j += 1
            if closed:
                out.append(_blank(source[i:j]) if blank_strings else source[i:j])
                i = j
                continue
            out.append(source[i:])
            break
        if ch == "'":
            if i + 2 < n and source[i + 1] == "\\":
                end = source.find("'", i + 3)
                nl = source.find("\n", i + 1)
                if end >= 0 and (nl < 0 or end < nl):
                    out.append(" " * (end + 1 - i) if blank_strings else source[i : end + 1])
                    i = end + 1
                    continue
            elif i + 2 < n and source[i + 1] not in ("'", "\\", "\n") and source[i + 2] == "'":
                out.append("   " if blank_strings else source[i : i + 3])
                i += 3
                continue
        # Rust Pattern_White_Space includes these two directional marks.
        out.append(" " if ch in "\u200e\u200f" else ch)
        i += 1
    return "".join(out)


def _std_imports(code: str) -> Counter[str]:
    modules = r"\b(net|fs|process)\b"
    counts = Counter(re.findall(r"\b(?:std|core)\s*::\s*" + modules, code))
    for match in re.finditer(r"\buse\s+(?:::\s*)?(?:std|core)\s*::([^;]*)", code):
        counts.update(re.findall(modules, match.group(1)))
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


def _item_end(code: str, start: int) -> int:
    """End of a declaration or its balanced body, using masked coordinates."""
    depth = 0
    for i in range(start, len(code)):
        if code[i] == ";" and not depth:
            return i + 1
        if code[i] in "{[(":
            depth += 1
        elif code[i] in "}])":
            depth -= 1
            if depth == 0 and code[i] == "}":
                return i + 1
    return len(code)


_FAST_BASE_ITEMS = {
    "proved/fast/heap.rs": r"#\[cfg\(unix\)\]\s*fn\s+grow\b|#\[global_allocator\]",
    "proved/fast/par.rs": r"#\[unsafe\(no_mangle\)\]\s*pub extern\s+fn help\(\)",
    "proved/fast/cpu.rs": r"\bmacro_rules! has\b",
}


def _fast_allowed(source: str, path: str = "", before: str = "") -> bool:
    code = _mask_rust(source)
    # Remove only whole, byte-identical trusted declarations, once per base occurrence.
    if path in _FAST_BASE_ITEMS:
        pattern = _FAST_BASE_ITEMS[path]
        base = _mask_rust(before)
        allowed = [before[m.start() : _item_end(base, m.end())] for m in re.finditer(pattern, base)]
        for m in re.finditer(pattern, code):
            end = _item_end(code, m.end())
            item = source[m.start() : end]
            if item not in allowed:
                return False
            allowed.remove(item)
            code = code[: m.start()] + " " * (end - m.start()) + code[end:]
        if allowed:
            return False
    code = _strip_raw_ident(code)
    return not _FAST_BANNED.search(code) and _paths_allowed(code)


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


def _bindings(source: str, code: str, protected: set[str]) -> Counter[str]:
    """Count exact definitions/imports, not just names, to detect replacements."""
    found: Counter[str] = Counter()
    for m in re.finditer(r"\b(?:macro_rules\s*!\s*|macro\s+)(\w+)", code):
        if m[1] in protected:
            found[source[m.start() : _item_end(code, m.end())]] += 1
    for m in re.finditer(r"\b(?:macro_rules\s*!\s*|macro\s+)\$", code):
        found[source[m.start() : _item_end(code, m.end())]] += 1
    for m in re.finditer(r"\buse\b[^;]*(?:;|$)", code):
        if protected.intersection(re.findall(r"\w+", m[0])) or re.search(
            r"\bas\s+(?:std|core)\b", m[0]
        ):
            # Include outer attributes: a cfg can remove the import.
            found[source[_decl_start(code, m.start()) : m.end()]] += 1
    for m in re.finditer(
        r"(?:\[|,)\s*(?:macro_export\b|macro_use\b|no_implicit_prelude\b|path\s*=(?!=))[^\]]*(?:\]|$)",
        code,
    ):
        found[source[m.start() : m.end()]] += 1
    for m in re.finditer(r"\b(?:mod\s+|extern\s+crate\s+\w+\s+as\s+)(?:std|core)\b", code):
        found[source[m.start() : _item_end(code, m.end())]] += 1
    return found


def _forbidden_test_attr(added: str) -> bool:
    """True if added lines carry an attribute that could disable a test.

    ``_FORBIDDEN_TEST_ATTR`` is located in fully masked code, then the platform
    exemption is matched at the same offset with literals visible (masking
    preserves offsets), so text inside comments or strings cannot earn it.
    """
    code = _strip_raw_ident(_mask_rust(added, blank_strings=True))
    literal = _strip_raw_ident(_mask_rust(added, blank_strings=False))
    return any(
        not _PLATFORM_CFG_ATTR.match(literal, m.start())
        for m in _FORBIDDEN_TEST_ATTR.finditer(code)
    )


def inline_tests_changed(problem: str, patch: str) -> bool:
    """Cheap diff-only screen for edits to inline tests.

    A diff cannot show which item an attribute lands on when that item is a
    context line. Callers must also run :func:`rust_tests_preserved` on the full
    pre- and post-patch sources, which rejects platform gates placed on a test,
    an enclosing module, or an external module declaration.
    """
    if problem not in (FP2_INDEX, FP2_CORE):
        return False
    for delta in _parse_diff(patch)[0]:
        if not delta.path.endswith(".rs"):
            continue
        removed = _strip_raw_ident(_mask_rust("\n".join(delta.removed), blank_strings=True))
        added = _strip_raw_ident(_mask_rust("\n".join(delta.added), blank_strings=True))
        if _bindings(added, added, RESERVED_TEST_MACROS) or (
            RESERVED_TEST_MACROS | {"std", "core"}
        ).intersection(re.findall(r"\bas\s+(\w+)", added)):
            return True
        if _TEST_MARKER.search(removed) or _forbidden_test_attr("\n".join(delta.added)):
            return True
        removed_mods = Counter(" ".join(m.group(0).split()) for m in _EXT_MOD.finditer(removed))
        added_mods = Counter(" ".join(m.group(0).split()) for m in _EXT_MOD.finditer(added))
        if removed_mods - added_mods:
            return True
    return False


def _attr_span_start(code: str, pos: int) -> int:
    """Walk backwards from ``pos`` over contiguous ``#[...]`` outer attributes and comments."""
    start = pos
    idx = pos
    while idx > 0:
        j = idx - 1
        while j >= 0 and code[j].isspace():
            j -= 1
        if j < 0 or code[j] != "]":
            break
        depth = 1
        k = j - 1
        while k >= 0 and depth > 0:
            if code[k] == "]":
                depth += 1
            elif code[k] == "[":
                depth -= 1
            k -= 1
        if depth != 0:
            break
        while k >= 0 and code[k].isspace():
            k -= 1
        if k < 0 or code[k] != "#":
            break
        start = k
        idx = k
    return start


_VISIBILITY_TAIL = re.compile(r"\bpub(?:\s*\([^()]*\))?\s*\Z")


def _decl_start(code: str, pos: int) -> int:
    """Start of the declaration at ``pos``, including visibility and outer attributes."""
    line_floor = max(code.rfind(ch, 0, pos) for ch in ";{}]") + 1
    visibility = _VISIBILITY_TAIL.search(code[line_floor:pos])
    return _attr_span_start(code, line_floor + visibility.start() if visibility else pos)


_ITEM_HEAD = re.compile(
    r"\b(?:pub(?:\s*\([^)]*\))?\s+)?(?:unsafe\s+)?(?:async\s+)?(?:const\s+)?"
    r"(?:mod|fn|impl|trait|struct|enum|union|extern)\b"
)


_MATCH_CLOSE = {"{": "}", "(": ")", "[": "]"}
_CLOSERS = frozenset("})]")


def _stmt_start(code: str, idx: int) -> int:
    """Walk backwards from ``idx`` to the enclosing header start, skipping balanced () and []."""
    j = idx - 1
    paren = 0
    bracket = 0
    while j >= 0:
        c = code[j]
        if c == ")":
            paren += 1
        elif c == "]":
            bracket += 1
        elif c == "(":
            if paren == 0:
                break
            paren -= 1
        elif c == "[":
            if bracket == 0:
                break
            bracket -= 1
        elif paren == 0 and bracket == 0 and c in "{};":
            break
        j -= 1
    return j + 1


def _delimiter_spans(source: str, code: str) -> list[tuple[int, int, str]] | None:
    """Return ``(open_idx, close_idx, normalized_header)`` for matched ``{}``, ``()``, ``[]`` spans.

    Returns ``None`` on unbalanced delimiters (fail closed).
    """
    stack: list[tuple[str, int, str]] = []
    spans: list[tuple[int, int, str]] = []
    for idx, ch in enumerate(code):
        if ch in _MATCH_CLOSE:
            seg_start = _stmt_start(code, idx)
            if ch == "{":
                matches = list(_ITEM_HEAD.finditer(code, seg_start, idx))
                if matches:
                    hdr_start = _attr_span_start(code, matches[-1].start())
                else:
                    hdr_start = seg_start
                    while hdr_start < idx and code[hdr_start].isspace():
                        hdr_start += 1
                    hdr_start = _attr_span_start(code, hdr_start)
            else:
                hdr_start = seg_start
                while hdr_start < idx and code[hdr_start].isspace():
                    hdr_start += 1
                hdr_start = _attr_span_start(code, hdr_start)
            header = " ".join(source[hdr_start : idx + 1].split())
            stack.append((_MATCH_CLOSE[ch], idx, header))
        elif ch in _CLOSERS:
            if not stack or stack[-1][0] != ch:
                return None
            _, open_idx, header = stack.pop()
            spans.append((open_idx, idx, header))
    if stack:
        return None
    return spans


def _inner_cfg_attrs(source: str, code: str) -> Counter[str]:
    found: Counter[str] = Counter()
    for m in _INNER_CFG_ATTR.finditer(code):
        depth = 0
        end = len(code)
        for i in range(m.start(), len(code)):
            if code[i] == "[":
                depth += 1
            elif code[i] == "]":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        found[source[m.start() : end]] += 1
    return found


_RUST_ATTR = re.compile(r"#\s*!?\s*\[")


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


def _rust_in_lean(added: str) -> bool:
    # Lean also has include directives, cfg variables, macro_rules | ... and #[...] arrays.
    code = _strip_raw_ident(_mask_rust(added, blank_strings=True))
    return bool(
        _MACRO_DEF.search(code)
        or re.search(r"\bmacro_rules\b(?!\s*\|)", code)
        or re.search(r"\b(?:cfg(?:_attr)?|include(?:_str|_bytes)?)\s*!|\bcfg(?:_attr)?\s*\(", code)
        or re.search(r"\buse\b[^;]*\b(?:cfg|cfg_attr|include(?:_str|_bytes)?)\b", code)
        or re.search(r"#\s*(?:!\s*\[|\[\s*(?:[A-Za-z_]\w*\s*(?=::|[=(\]\[{])|::))", code)
    )


def _cfg_test_count(code: str) -> tuple[int, int]:
    tests = 0
    count = len(re.findall(r"\bcfg(?:_attr)?\b(?!\s*(?:!\s*[(\[{]|\())", code))
    for match in re.finditer(r"\bcfg(?:_attr)?(?:\s*!\s*([(\[{])|\s*(\())", code):
        open_d = code[match.end() - 1]
        close_d = _MATCH_CLOSE[open_d]
        depth = 1
        i = match.end()
        while i < len(code) and depth > 0:
            if code[i] == open_d:
                depth += 1
            elif code[i] == close_d:
                depth -= 1
            i += 1
        if depth != 0:
            count += 1
        elif re.search(r"\btest\b|\$", code[match.end() : i]):
            tests += 1
    return tests, count


_CFG_IN_HEADER = re.compile(r"#\s*\[\s*cfg[^\]]*\]")
_MACRO_DEF = re.compile(r"\b(?:macro_rules\s*!|macro\s+\w)")


def _macro_definitions(source: str, code: str) -> list[str]:
    # Diff hunks can omit the header entirely. Compare complete declarations
    # using masked offsets but retain literal and comment bytes in the body.
    # Outer attributes are part of the declaration: a cfg can remove the macro.
    return [
        source[_decl_start(code, m.start()) : _item_end(code, m.end())]
        for m in _MACRO_DEF.finditer(code)
    ]


def rust_tests_preserved(before: str, after: str) -> bool:
    """Existing test items and external module declarations must remain live, identically scoped, and byte-identical."""

    def extract(
        source: str, code: str
    ) -> (
        tuple[
            list[tuple[tuple[str, ...], str]],
            list[tuple[tuple[str, ...], str]],
            list[tuple[str, ...]],
        ]
        | None
    ):
        spans = _delimiter_spans(source, code)
        if spans is None:
            return None
        ordered_spans = sorted(spans, key=lambda s: s[0])

        def enclosing_for(start: int, end_idx: int) -> tuple[str, ...]:
            return tuple(hdr for o, c, hdr in ordered_spans if o < start and c > end_idx)

        tests: list[tuple[tuple[str, ...], str]] = []
        for marker in _TEST_MARKER.finditer(code):
            item_start = _attr_span_start(code, marker.start())
            depth = 0
            closed = False
            for index in range(marker.start(), len(code)):
                ch = code[index]
                if ch in "{[(":
                    depth += 1
                elif ch in "}])":
                    depth -= 1
                    if depth < 0:
                        return None
                # A cfg(test) external module ends in a semicolon, not a body.
                if depth == 0 and ch in "};":
                    tests.append((enclosing_for(item_start, index), source[item_start : index + 1]))
                    closed = True
                    break
            if not closed:
                return None

        mods: list[tuple[tuple[str, ...], str]] = []
        for match in _EXT_MOD.finditer(code):
            item_start = _attr_span_start(code, match.start())
            mods.append(
                (enclosing_for(item_start, match.end() - 1), source[item_start : match.end()])
            )

        # A cfg on an enclosing item removes a macro as surely as one on the macro.
        # Read headers with comments blanked so `#[/**/cfg(..)]` cannot hide.
        literal = _strip_raw_ident(_mask_rust(source, blank_strings=False))
        literal_spans = sorted(_delimiter_spans(literal, code) or [])
        macro_gates = [
            tuple(
                gate
                for start, end, header in literal_spans
                if start < m.start() and end > m.end()
                for gate in _CFG_IN_HEADER.findall(header)
            )
            for m in _MACRO_DEF.finditer(code)
        ]
        return tests, mods, macro_gates

    before_code = _strip_raw_ident(_mask_rust(before, blank_strings=True))
    after_code = _strip_raw_ident(_mask_rust(after, blank_strings=True))
    if _macro_definitions(before, before_code) != _macro_definitions(after, after_code):
        return False
    if _inner_cfg_attrs(after, after_code) - _inner_cfg_attrs(before, before_code):
        return False
    before_extracted = extract(before, before_code)
    after_extracted = extract(after, after_code)
    if before_extracted is None or after_extracted is None:
        return False
    before_items, before_mods, before_gates = before_extracted
    after_items, after_mods, after_gates = after_extracted
    if before_gates != after_gates:
        return False
    protected = RESERVED_TEST_MACROS.copy()
    for _, body in before_items:
        protected.update(re.findall(r"\b(\w+)\s*!", _strip_raw_ident(_mask_rust(body))))
    if _bindings(after, after_code, protected) - _bindings(before, before_code, protected):
        return False
    for before_list, after_list in ((before_items, after_items), (before_mods, after_mods)):
        remaining = list(after_list)
        for item in before_list:
            if item not in remaining:
                return False
            remaining.remove(item)
    return True


def _tokens(path: str, lines: list[str]) -> str:
    comments = (
        r"\#[^\n]*"
        if path.startswith("plan/")
        else (r"--[^\n]*|/-.*?-/" if path.endswith(".lean") else r"//[^\n]*|/\*.*?\*/")
    )
    text = re.sub(comments, "", "\n".join(lines), flags=re.S)
    return "".join(text.split())


_RUST_PATTERNS = (
    r"\binclude(?:_str|_bytes)?\s*!",
    r"\buse\b[^;]*\binclude(?:_str|_bytes)?\b",
    r"\bexit\s*\(\s*0\s*\)",
    r"overflow-checks|panic\s*=",
)


def _rust_counts(problem: str, path: str, code: str) -> Counter[str]:
    counts = _std_imports(code)
    for pattern in _RUST_PATTERNS:
        counts[pattern] = len(re.findall(pattern, code))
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


def _masked_delta(before: str, after: str) -> tuple[str, str]:
    old, new = before.splitlines(), after.splitlines()
    removed: list[str] = []
    added: list[str] = []
    for tag, i, j, k, end in difflib.SequenceMatcher(None, old, new).get_opcodes():
        if tag != "equal":
            removed.extend(old[i:j])
            added.extend(new[k:end])
    return "\n".join(removed), "\n".join(added)


def fp2_rust_policy_preserved(problem: str, path: str, before: str, after: str) -> bool:
    """Mask before diffing so unchanged lines establish literal and comment state."""
    if (
        problem not in (FP2_FAST, FP2_INDEX, FP2_CORE)
        or not path.endswith(".rs")
        or before == after
    ):
        return True
    old = _strip_raw_ident(_mask_rust(before, blank_strings=True))
    new = _strip_raw_ident(_mask_rust(after, blank_strings=True))
    _, nonstr = _masked_delta(old, new)
    removed, added = _masked_delta(
        _strip_raw_ident(_mask_rust(before, blank_strings=False)),
        _strip_raw_ident(_mask_rust(after, blank_strings=False)),
    )
    if _rust_violation(problem, path, nonstr, added, removed + "\n" + added):
        return False
    # Count across unchanged boundaries without rejecting pre-existing uses.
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
        if not path.endswith(".rs"):
            return True
        added_code = _strip_raw_ident(_mask_rust(added, blank_strings=False))
        added_nonstr = _strip_raw_ident(_mask_rust(added, blank_strings=True))
        if path.startswith(_FAST_PREFIX) and not _fast_allowed(added):
            return True
        return _rust_violation(problem, path, added_nonstr, added_code, changed)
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
