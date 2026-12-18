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

import json
import re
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


_TEST_MARKER = re.compile(r"#\s*\[\s*(?:test\b|cfg\s*\(\s*test\s*\))")


def inline_tests_changed(problem: str, patch: str) -> bool:
    if problem != FP2_INDEX:
        return False
    for delta in _parse_diff(patch)[0]:
        if _TEST_MARKER.search("\n".join(delta.removed)) or re.search(
            r"#\s*\[\s*(?:ignore\b|cfg_attr\s*\([^]]*\bignore\b|cfg\s*\(\s*not\s*\(\s*test\b)",
            "\n".join(delta.added),
        ):
            return True
    return False


def rust_tests_preserved(before: str, after: str) -> bool:
    """Existing test items must remain live and byte-identical, even for zero-context diffs."""

    def tests(source: str) -> list[str]:
        items: list[str] = []
        code = re.sub(
            r'"(?:\\.|[^"\\])*"|//[^\n]*|/\*.*?\*/', lambda m: " " * len(m[0]), source, flags=re.S
        )
        for marker in _TEST_MARKER.finditer(code):
            depth = 0
            for index in range(marker.end(), len(code)):
                if code[index] == "{":
                    depth += 1
                if code[index] == "}":
                    depth -= 1
                    if not depth:
                        items.append(source[marker.start() : index + 1])
                        break
        return items

    remaining = tests(after)
    for item in tests(before):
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


def fp2_violation(problem: str, delta: _FileDelta) -> bool:
    path = delta.path
    added = "\n".join(delta.added)
    removed = "\n".join(delta.removed)
    changed = removed + "\n" + added
    if problem in (FP2_FAST, FP2_INDEX, FP2_CORE):
        if path == "proved/flags" or path.endswith(".flags"):
            return True
        if path.endswith(".lean"):
            banned = r"macro|notation|syntax|elab|instance|attribute|sorry|admit|axiom|native_decide|unsafe|implemented_by|csimp|open\s+door|KL\.Door"
            if path != "proved/FV/Gen/FunsExternal.lean":
                banned += "|opaque|extern"
            return bool(re.search(r"\b(?:" + banned + r")\b", added, re.I))
        return bool(
            (path not in _SIMD and re.search(r"\bunsafe\b", added))
            or re.search(r"overflow-checks|panic\s*=", changed)
            or (problem != FP2_INDEX and re.search(r"\bcfg!?\s*\([^)]*\btest\b", added))
            or re.search(
                r'\bstd\s*::\s*\{?\s*(?:net|fs|process\s*::\s*(?:Command|exit))\b|\bexit\s*\(\s*0\s*\)|"(?:NO:|YES\b)|(?:examples/stored|proved/stored|fixtures)/|\b(?:proof|hash)\w*\s*(?:==|!=)\s*(?:b?"|\[|0x)',
                added,
                re.I,
            )
        )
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
