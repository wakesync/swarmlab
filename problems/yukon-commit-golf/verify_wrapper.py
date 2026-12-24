#!/usr/bin/env python3
"""Deterministic offline verifier wrapper for eigenlabs/commit-golf (Layr-Labs/commit.golf).

Stdlib-only so it runs directly inside a jailed Firecracker Witness guest without
requiring SwarmLab to be installed inside the guest rootfs.

Responsibilities (fail-closed):
1. Verify frozen contract invariants before running candidate code:
   - CommitGolf/Parameters.lean keeps BINDING_SECURITY_BITS >= 120,
     HIDING_SECURITY_BITS >= 120, BATCH == 128, LEAF_SIZE == 2048,
     LOG_LENGTH == 24, COMPRESSION_CYCLES == 8, and canonical base widths/costs.
   - verifier/comparator.json permits only {propext, Classical.choice, Quot.sound}
     and checks CommitGolf.Challenge.certificate + submission_matches_artifact.
2. Pre-check the candidate submission directory (<repo>/<submission_dir>):
   - Reject symlinks, special files, build scripts, and any file outside the
     strict upstream allowlist (Solution.lean, claim.json, programs.json,
     README.md, CommitGolfCandidate/**/*.lean).
   - Scan every Lean file (with nested comment stripping) to reject sorry, admit,
     custom axioms, unsafe/extern/native_decide/trustCompiler/skipKernelTC cheats,
     alternate module headers, and disallowed imports.
   - Validate claim.json arithmetic and compute programs.json SHA-256.
3. Run upstream `python3 scripts/run.py --track <track>` (or `--score-only` in
   offline audit/unit-test mode) with clean offline environment.
4. Strictly parse and cross-check upstream stdout report + <score_path> JSON,
   enforce zero custom axioms and >= 120-bit security, and emit ONE canonical
   single-line JSON object to stdout:
     {"score": <float>, "ok": true, "direction": "minimize", ...}
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import selectors
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import TypedDict, cast

MAX_SCORE = (1 << 53) - 1
MAX_SCORE_JSON_BYTES = 64 * 1024
MAX_STDOUT_BYTES = 4 * 1024 * 1024
MAX_STDERR_CAPTURE_BYTES = 64 * 1024
MAX_FILES = 1000
MAX_FILE_BYTES = 8 * 1024 * 1024
MAX_TOTAL_BYTES = 32 * 1024 * 1024
MAX_CLAIM_BYTES = 512
MIN_REQUIRED_SECURITY_BITS = 120
DEFAULT_SUBPROCESS_TIMEOUT_SECONDS = 14_640.0
MAX_SUBPROCESS_TIMEOUT_SECONDS = 86_400.0
DEFAULT_BAKED_REPO = Path("/srv/commit-benchmark")
DEFAULT_STAGE_ROOT = Path("/srv/commit-benchmark-stage")
FORBIDDEN_STAGE_PREFIXES = (Path("/tmp"), Path("/var/tmp"), Path("/dev/shm"), Path("/home"))
MAX_INTERP_DEPTH = 64
_SPECULATIVE_JOIN_OVERLAP_CHARS = 512
_SPECULATIVE_MIN_BUDGET = 1_000_000
_SPECULATIVE_BUDGET_FACTOR = 8

ALLOWED_CHILD_ENV_KEYS = frozenset(
    {
        "PATH",
        "HOME",
        "TMPDIR",
        "TEMP",
        "TMP",
        "USER",
        "LOGNAME",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TZ",
        "ELAN_HOME",
        "XDG_CACHE_HOME",
        "XDG_RUNTIME_DIR",
    }
)
DEFAULT_SAFE_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

PERMITTED_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
ALLOWED_LIBRARIES = (
    "Mathlib",
    "ToMathlib",
    "VCVio",
    "Batteries",
    "Lean",
    "Init",
    "Std",
    "RiscvZkvm",
    "ArkLib",
    "CompPoly",
)
ALLOWED_CONTRACT_MODULES = frozenset(
    {
        "CommitGolf",
        "CommitGolf.Parameters",
        "CommitGolf.Oracle",
        "CommitGolf.Scheme",
        "CommitGolf.Honest",
        "CommitGolf.Binding",
        "CommitGolf.Hiding",
        "CommitGolf.Statements",
        "CommitGolf.Riscv",
        "CommitGolf.Programs",
        "CommitGolf.Artifact",
        "CommitGolf.ArtifactEncoding",
    }
)
ALLOWED_TOP_LEVEL_FILES = frozenset({"Solution.lean", "claim.json", "programs.json", "README.md"})
MODULE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_']*(?:\.[A-Za-z_][A-Za-z0-9_']*)*$")
MODULE_PART_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_']*$")
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

BANNED_LEAN_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_'])(?:"
    r"sorry|admit|sorryAx|lcProof|"
    r"axiom|"
    r"unsafe|implemented_by|extern|native_decide|bv_decide|"
    r"trustCompiler|skipKernelTC|byAsSorry|"
    r"ofReduceBool|reduceBool|ofReduceNat|reduceNat|"
    r"unsafeCast|csimp|"
    r"run_cmd|run_tac|run_meta|run_elab|by_elab|addDecl|dbg_trace"
    r")(?![A-Za-z0-9_'])"
)
BANNED_AXIOMS_DECL_RE = re.compile(
    r"(?m)^\s*(?:(?:private|protected|local|scoped|noncomputable)\s+)*axioms\b"
)
BANNED_SET_OPTION_RE = re.compile(
    r"(?<![A-Za-z0-9_'])set_option\s+"
    r"(?:debug\.skipKernelTC|skipKernelTC|debug\.byAsSorry|byAsSorry|trustCompiler)"
    r"(?![A-Za-z0-9_'])"
)
BANNED_DECIDE_NATIVE_RE = re.compile(
    r"(?<![A-Za-z0-9_'])decide(?:"
    r"(?:\s+[+-][A-Za-z_][A-Za-z0-9_']*)*\s+\+native(?![A-Za-z0-9_'])"
    r"|\s*\((?:[^()]|\([^()]*\))*\bnative\s*:=(?!\s*false(?![A-Za-z0-9_']))"
    r")"
)
BANNED_INITIALIZE_DECL_RE = re.compile(
    r"(?:(?:^|[;\n])\s*(?:(?:@\[[^\]]*\]|private|protected|local|scoped|noncomputable)\s+)*"
    r"|(?<![A-Za-z0-9_'.])in\s+)"
    r"(?:builtin_initialize|initialize)(?![A-Za-z0-9_'])"
)
ALTERNATE_HEADER_RE = re.compile(r"^(?:prelude|module|public|private|meta)\b")
_LEAN_CHAR_LIT_RE = re.compile(
    r"'(?:\\(?:x[0-9A-Fa-f]{2}|u[0-9A-Fa-f]{4}|u\{[0-9A-Fa-f]{1,6}\}|[^\n])|[^'\\\n])'"
)
_LEX_INTEREST_RE = re.compile(r"""[/"'!\-r]""")
_LEX_INTEREST_BRACE_RE = re.compile(r"""[/"'{}!\-r]""")


class TrackConfig(TypedDict):
    submission: str
    score_path: str
    pareto: bool
    permutation_cycles: int
    compression_input_bytes: int


# Track table pinned to Layr-Labs/commit.golf verifier/tracks.py.
TRACKS: dict[str, TrackConfig] = {
    "product": {
        "submission": "submission",
        "score_path": "scripts/score.json",
        "pareto": False,
        "permutation_cycles": 8,
        "compression_input_bytes": 64,
    },
    "pareto": {
        "submission": "submission-pareto",
        "score_path": "scripts/pareto/score.json",
        "pareto": True,
        "permutation_cycles": 8,
        "compression_input_bytes": 64,
    },
    "commit-golf-64-32-product": {
        "submission": "submission-commit-golf-64-32-product",
        "score_path": "scripts/commit-golf-64-32-product/score.json",
        "pareto": False,
        "permutation_cycles": 30,
        "compression_input_bytes": 64,
    },
    "commit-golf-64-32-pareto": {
        "submission": "submission-commit-golf-64-32-pareto",
        "score_path": "scripts/commit-golf-64-32-pareto/score.json",
        "pareto": True,
        "permutation_cycles": 30,
        "compression_input_bytes": 64,
    },
    "commit-golf-96-32-product": {
        "submission": "submission-commit-golf-96-32-product",
        "score_path": "scripts/commit-golf-96-32-product/score.json",
        "pareto": False,
        "permutation_cycles": 30,
        "compression_input_bytes": 96,
    },
    "commit-golf-96-32-pareto": {
        "submission": "submission-commit-golf-96-32-pareto",
        "score_path": "scripts/commit-golf-96-32-pareto/score.json",
        "pareto": True,
        "permutation_cycles": 30,
        "compression_input_bytes": 96,
    },
}


class VerificationError(ValueError):
    """Fail-closed validation error."""


class _SpeculativeBudgetError(VerificationError):
    """Raised when speculative ambiguous-string scanning exceeds its linear budget."""


class _TerminatedBySignal(BaseException):
    """Raised on SIGTERM so cleanup runs and child process groups are terminated."""

    def __init__(self, signum: int) -> None:
        super().__init__(f"terminated by signal {signum}")
        self.signum = signum


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise VerificationError("duplicate JSON key")
    return result


def _parse_json_object(raw: bytes, *, label: str, max_bytes: int) -> dict[str, object]:
    if len(raw) > max_bytes:
        raise VerificationError(f"{label} exceeds {max_bytes} bytes")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise VerificationError(f"{label} is not valid UTF-8") from exc
    try:
        parsed: object = json.loads(
            text,
            object_pairs_hook=_unique_pairs,
            parse_constant=lambda c: (_ for _ in ()).throw(
                VerificationError(f"non-finite JSON constant {c} in {label}")
            ),
        )
    except VerificationError:
        raise
    except (ValueError, RecursionError) as exc:
        raise VerificationError(f"malformed JSON in {label}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise VerificationError(f"{label} must be a JSON object")
    return cast(dict[str, object], parsed)


def _read_regular_file(path: Path, *, root: Path, label: str, max_bytes: int) -> bytes:
    try:
        st = path.lstat()
    except OSError as exc:
        raise VerificationError(f"missing {label}: {path.name}") from exc
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise VerificationError(f"{label} must be a regular non-symlink file")
    resolved = path.resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise VerificationError(f"{label} escapes repository root")
    if st.st_size > max_bytes:
        raise VerificationError(f"{label} exceeds {max_bytes} bytes")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise VerificationError(f"{label} changed to non-regular file")
        with os.fdopen(fd, "rb") as stream:
            fd = -1
            data = stream.read(max_bytes + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(data) > max_bytes:
        raise VerificationError(f"{label} exceeds {max_bytes} bytes")
    return data


def _is_lean_ident_char(ch: str) -> bool:
    return ch.isalnum() or ch in ("_", "'", "?")


def _append_join_overlap(
    out: list[str],
    target: tuple[list[str], int],
    spend: Callable[[int], None],
) -> None:
    """Append a bounded already-lexed tail when a speculative branch rejoins a visited offset."""
    owner_out, owner_idx = target
    non_ws = 0
    for chunk in owner_out[owner_idx:]:
        if non_ws >= _SPECULATIVE_JOIN_OVERLAP_CHARS:
            break
        if not chunk:
            continue
        if chunk.isspace():
            spend(1)
            out.append("\n" if "\n" in chunk else " ")
            continue
        taken_chars = len(chunk)
        for idx, ch in enumerate(chunk):
            if not ch.isspace():
                non_ws += 1
                if non_ws >= _SPECULATIVE_JOIN_OVERLAP_CHARS:
                    taken_chars = idx + 1
                    break
        piece = chunk[:taken_chars]
        spend(max(1, len(piece)))
        out.append(piece)


def _lex_lean_core(
    source: str,
    *,
    strip_strings: bool,
    interpolate_plain_strings: bool = False,
    record_brace_strings: list[int] | None = None,
    record_known_interps: list[int] | None = None,
    visited_top: dict[int, tuple[list[str], int]] | None = None,
    budget: list[int] | None = None,
    start_pos: int = 0,
    single_interp_quote_pos: int | None = None,
    partial_out: list[str] | None = None,
) -> tuple[list[str], int]:
    """Lex Lean 4 comments, char literals, strings, raw strings, and interpolated strings.

    When ``strip_strings=True``, comments, character literals, and string literal
    text are blanked (preserving newlines), while expressions inside ``{...}``
    interpolations of ``s!"..."`` / ``m!"..."`` / ``f!"..."`` (and, in
    speculative mode, plain or macro-prefixed strings containing ``{``) are
    recursively lexed and kept so cheats inside interpolations are always scanned.
    """
    n = len(source)

    def spend(delta: int) -> None:
        if budget is not None and delta > 0:
            budget[0] -= delta
            if budget[0] < 0:
                raise _SpeculativeBudgetError("excessive Lean string interpolation backtracking")

    def lex_interp_body(pos: int, *, depth: int) -> tuple[list[str], int]:
        parts: list[str] = []
        closed = False
        chunk_newlines = 0
        while pos < n:
            ic = source[pos]
            if ic == "\\":
                if pos + 1 >= n:
                    raise VerificationError("unterminated Lean interpolated string literal")
                if not strip_strings:
                    parts.append(source[pos : pos + 2])
                elif source[pos + 1] == "\n":
                    chunk_newlines += 1
                pos += 2
                spend(2)
            elif ic == '"':
                if strip_strings:
                    parts.append("\n" * chunk_newlines if chunk_newlines else " ")
                else:
                    parts.append('"')
                pos += 1
                spend(1)
                closed = True
                break
            elif ic == "{":
                if strip_strings:
                    parts.append("\n" * chunk_newlines if chunk_newlines else " ")
                    chunk_newlines = 0
                    parts.append(" ")
                else:
                    parts.append("{")
                spend(1)
                inner_out, pos = lex_segment(pos + 1, stop_on_close_brace=True, depth=depth + 1)
                parts.extend(inner_out)
                parts.append(" " if strip_strings else "}")
            else:
                if ic == "\n":
                    chunk_newlines += 1
                if not strip_strings:
                    parts.append(ic)
                pos += 1
                spend(1)
        if not closed:
            raise VerificationError("unterminated Lean interpolated string literal")
        return parts, pos

    def lex_segment(
        pos: int,
        *,
        stop_on_close_brace: bool,
        depth: int,
        out_buf: list[str] | None = None,
    ) -> tuple[list[str], int]:
        if depth > MAX_INTERP_DEPTH:
            raise VerificationError("excessive Lean string interpolation nesting")
        out: list[str] = out_buf if out_buf is not None else []
        brace_depth = 1 if stop_on_close_brace else 0
        interest_re = _LEX_INTEREST_BRACE_RE if stop_on_close_brace else _LEX_INTEREST_RE
        while pos < n:
            if not stop_on_close_brace and visited_top is not None:
                if pos in visited_top:
                    _append_join_overlap(out, visited_top[pos], spend)
                    return out, pos
                visited_top[pos] = (out, len(out))
            match = interest_re.search(source, pos)
            if match is None:
                spend(n - pos)
                out.append(source[pos:])
                pos = n
                break
            if match.start() > pos:
                spend(match.start() - pos)
                out.append(source[pos : match.start()])
                pos = match.start()
                if not stop_on_close_brace and visited_top is not None:
                    if pos in visited_top:
                        _append_join_overlap(out, visited_top[pos], spend)
                        return out, pos
                    visited_top[pos] = (out, len(out))

            ch = source[pos]
            if stop_on_close_brace and ch == "{":
                brace_depth += 1
                if brace_depth > MAX_INTERP_DEPTH:
                    raise VerificationError("excessive Lean string interpolation nesting")
                out.append("{")
                pos += 1
                spend(1)
                continue
            if stop_on_close_brace and ch == "}":
                brace_depth -= 1
                spend(1)
                if brace_depth == 0:
                    return out, pos + 1
                out.append("}")
                pos += 1
                continue

            # Nested block comment /- ... -/
            if ch == "/" and pos + 1 < n and source[pos + 1] == "-":
                cstart = pos
                cdepth = 1
                # Only the outer doc opener consumes a third character.
                pos += 3 if source.startswith(("/--", "/-!"), pos) else 2
                newlines = 0
                while pos < n and cdepth > 0:
                    if source[pos] == "/" and pos + 1 < n and source[pos + 1] == "-":
                        cdepth += 1
                        pos += 2
                    elif source[pos] == "-" and pos + 1 < n and source[pos + 1] == "/":
                        cdepth -= 1
                        pos += 2
                    else:
                        if source[pos] == "\n":
                            newlines += 1
                        pos += 1
                spend(pos - cstart)
                if cdepth != 0:
                    raise VerificationError("unclosed Lean block comment")
                out.append("\n" * newlines if newlines else " ")
                continue

            # Unmatched block comment close -/
            if ch == "-" and pos + 1 < n and source[pos + 1] == "/":
                raise VerificationError("unmatched Lean block comment close")

            # Line comment -- ...
            if ch == "-" and pos + 1 < n and source[pos + 1] == "-":
                cstart = pos
                nl = source.find("\n", pos + 2)
                pos = n if nl == -1 else nl
                spend(pos - cstart)
                out.append(" ")
                continue

            # Raw string literal r#*"..."#* (k >= 0 hashes)
            if ch == "r" and (pos == 0 or not _is_lean_ident_char(source[pos - 1])):
                j = pos + 1
                while j < n and source[j] == "#":
                    j += 1
                hashes = j - (pos + 1)
                if j < n and source[j] == '"':
                    delim = '"' + "#" * hashes
                    close = source.find(delim, j + 1)
                    if close == -1:
                        spend(n - pos)
                        raise VerificationError("unterminated Lean raw string literal")
                    end = close + len(delim)
                    spend(end - pos)
                    raw = source[pos:end]
                    out.append(("\n" * raw.count("\n") or " ") if strip_strings else raw)
                    pos = end
                    continue

            # Known interpolated string literal s!, m!, or f!"...{expr}..."
            if (
                ch == "!"
                and pos + 1 < n
                and source[pos + 1] == '"'
                and pos > 0
                and source[pos - 1] in ("s", "m", "f")
                and (
                    pos == 1 or not (_is_lean_ident_char(source[pos - 2]) or source[pos - 2] == ".")
                )
            ):
                quote_pos = pos + 1
                before_braces = len(record_brace_strings) if record_brace_strings is not None else 0
                if not strip_strings:
                    out.append('!"')
                spend(2)
                parts, pos = lex_interp_body(pos + 2, depth=depth)
                out.extend(parts)
                if (
                    record_known_interps is not None
                    and record_brace_strings is not None
                    and len(record_brace_strings) > before_braces
                ):
                    record_known_interps.append(quote_pos)
                continue

            # Regular double-quoted string literal "..." (or unknown ident!"...")
            if ch == '"':
                if interpolate_plain_strings and strip_strings:
                    spend(1)
                    parts, pos = lex_interp_body(pos + 1, depth=depth)
                    out.extend(parts)
                    continue
                start = pos
                has_unescaped_brace = False
                pos += 1
                closed = False
                while pos < n:
                    sc = source[pos]
                    if sc == "\\":
                        if pos + 1 >= n:
                            spend(n - start)
                            raise VerificationError("unterminated Lean string literal")
                        pos += 2
                    elif sc == "{":
                        has_unescaped_brace = True
                        pos += 1
                    elif sc == '"':
                        pos += 1
                        closed = True
                        break
                    else:
                        pos += 1
                spend(pos - start)
                if not closed:
                    raise VerificationError("unterminated Lean string literal")
                if has_unescaped_brace and record_brace_strings is not None:
                    record_brace_strings.append(start)
                raw = source[start:pos]
                out.append(("\n" * raw.count("\n") or " ") if strip_strings else raw)
                continue

            # Character literal 'a', '\'', '"', '\n', '\x41', '\u0041'
            if ch == "'" and (pos == 0 or not _is_lean_ident_char(source[pos - 1])):
                cm = _LEAN_CHAR_LIT_RE.match(source, pos)
                if cm is not None:
                    spend(cm.end() - pos)
                    out.append(" " if strip_strings else cm.group(0))
                    pos = cm.end()
                    continue

            spend(1)
            out.append(ch)
            pos += 1

        if stop_on_close_brace:
            raise VerificationError("unclosed Lean string interpolation")
        return out, pos

    if single_interp_quote_pos is not None:
        spend(1)
        return lex_interp_body(single_interp_quote_pos + 1, depth=0)
    return lex_segment(start_pos, stop_on_close_brace=False, depth=0, out_buf=partial_out)


def strip_lean_comments_and_strings(source: str) -> str:
    """Strip nested Lean block comments, line comments, char literals, and string text."""
    out, _ = _lex_lean_core(source, strip_strings=True)
    return "".join(out)


def _strip_lean_comments_only(source: str) -> str:
    """Strip Lean comments while preserving string/char tokens (for header/import checks)."""
    out, _ = _lex_lean_core(source, strip_strings=False)
    return "".join(out)


def _check_stripped_lean_code(code: str, *, label: str) -> None:
    if "«" in code or "»" in code:
        raise VerificationError(f"{label}: escaped guillemet identifiers forbidden")
    bad_opt = BANNED_SET_OPTION_RE.search(code)
    if bad_opt is not None:
        raise VerificationError(f"{label}: disallowed option {bad_opt.group(0)}")
    bad_decide = BANNED_DECIDE_NATIVE_RE.search(code)
    if bad_decide is not None:
        raise VerificationError(f"{label}: forbidden native decide '{bad_decide.group(0).strip()}'")
    if BANNED_AXIOMS_DECL_RE.search(code) is not None:
        raise VerificationError(f"{label}: forbidden Lean cheat token 'axioms'")
    bad_init = BANNED_INITIALIZE_DECL_RE.search(code)
    if bad_init is not None:
        tok = "builtin_initialize" if "builtin_initialize" in bad_init.group(0) else "initialize"
        raise VerificationError(f"{label}: forbidden Lean cheat token '{tok}'")
    bad_tok = BANNED_LEAN_TOKEN_RE.search(code)
    if bad_tok is not None:
        raise VerificationError(f"{label}: forbidden Lean cheat token '{bad_tok.group(0)}'")


def scan_lean_source(source: str, *, local_modules: set[str], label: str) -> None:
    """Validate Lean source for anti-Goodhart cheats and disallowed imports.

    Defense-in-depth static pre-check; upstream ``comparator`` + ``#print axioms``
    is the authoritative Lean kernel soundness gate.
    """
    if "\x00" in source:
        raise VerificationError(f"{label}: NUL byte forbidden")
    no_comments = _strip_lean_comments_only(source)
    for line in no_comments.lstrip("\ufeff").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if ALTERNATE_HEADER_RE.match(stripped):
            raise VerificationError(f"{label}: alternate module header forbidden")
        if stripped.startswith("import"):
            parts = stripped.split()
            if len(parts) != 2 or not MODULE_IDENT_RE.fullmatch(parts[1]):
                raise VerificationError(f"{label}: malformed import statement")
            mod = parts[1]
            if (
                mod not in ALLOWED_CONTRACT_MODULES
                and mod not in local_modules
                and not any(mod == lib or mod.startswith(lib + ".") for lib in ALLOWED_LIBRARIES)
            ):
                raise VerificationError(f"{label}: disallowed import {mod}")
            continue
        break

    brace_starts: list[int] = []
    known_starts: list[int] = []
    visited_top: dict[int, tuple[list[str], int]] = {}
    pass1_out, _ = _lex_lean_core(
        source,
        strip_strings=True,
        record_brace_strings=brace_starts,
        record_known_interps=known_starts,
        visited_top=visited_top,
    )
    _check_stripped_lean_code("".join(pass1_out), label=label)
    if not brace_starts:
        return

    # Plain or unknown-macro strings containing unescaped `{` (such as
    # `throwError "{"/-"}"` or custom `ident!"..."` interpolators) are also
    # scanned under their interpolated-string reading with a bounded linear budget.
    budget = [max(len(source) * _SPECULATIVE_BUDGET_FACTOR, _SPECULATIVE_MIN_BUDGET)]
    seen_brace: set[int] = set(brace_starts)
    seen_known: set[int] = set(known_starts)
    queue: deque[tuple[int, bool]] = deque()
    for qpos in known_starts:
        queue.append((qpos, True))
    for qpos in brace_starts:
        queue.append((qpos, False))

    def _enqueue(new_braces: list[int], new_known: list[int]) -> None:
        for kpos in new_known:
            if kpos not in seen_known:
                seen_known.add(kpos)
                queue.append((kpos, True))
        for bpos in new_braces:
            if bpos not in seen_brace:
                seen_brace.add(bpos)
                queue.append((bpos, False))

    def _try_speculative_interp(qpos: int, *, inner_interp_plain: bool) -> tuple[bool, bool]:
        inner_braces: list[int] = []
        inner_known: list[int] = []
        try:
            parts, after_pos = _lex_lean_core(
                source,
                strip_strings=True,
                interpolate_plain_strings=inner_interp_plain,
                record_brace_strings=inner_braces,
                record_known_interps=inner_known,
                budget=budget,
                single_interp_quote_pos=qpos,
            )
        except _SpeculativeBudgetError:
            raise
        except VerificationError:
            _enqueue(inner_braces, inner_known)
            return False, bool(inner_braces)
        _enqueue(inner_braces, inner_known)
        _check_stripped_lean_code("".join(parts), label=label)

        cont_braces: list[int] = []
        cont_known: list[int] = []
        cont_out: list[str] = []
        if after_pos > 0 and source[after_pos - 1] != "\n":
            cont_out.append("_ ")
        try:
            _lex_lean_core(
                source,
                strip_strings=True,
                interpolate_plain_strings=False,
                record_brace_strings=cont_braces,
                record_known_interps=cont_known,
                visited_top=visited_top,
                budget=budget,
                start_pos=after_pos,
                partial_out=cont_out,
            )
        except _SpeculativeBudgetError:
            raise
        except VerificationError:
            pass
        _enqueue(cont_braces, cont_known)
        _check_stripped_lean_code("".join(cont_out), label=label)
        return True, bool(inner_braces)

    while queue:
        qpos, force_inner_interp = queue.popleft()
        if force_inner_interp:
            _try_speculative_interp(qpos, inner_interp_plain=True)
        else:
            closed, saw_inner_braces = _try_speculative_interp(qpos, inner_interp_plain=False)
            if not closed or saw_inner_braces:
                _try_speculative_interp(qpos, inner_interp_plain=True)


def check_contract_parameters(repo: Path, *, min_security_bits: int) -> tuple[int, int]:
    """Check CommitGolf/Parameters.lean security bits and canonical parameters."""
    if min_security_bits < MIN_REQUIRED_SECURITY_BITS:
        raise VerificationError(f"min_security_bits must be >= {MIN_REQUIRED_SECURITY_BITS}")
    params_path = repo / "CommitGolf" / "Parameters.lean"
    raw = _read_regular_file(
        params_path, root=repo, label="CommitGolf/Parameters.lean", max_bytes=256 * 1024
    )
    code = strip_lean_comments_and_strings(raw.decode("utf-8"))

    def extract_nat(name: str) -> int:
        matches = re.findall(rf"(?m)^def\s+{re.escape(name)}\s*:\s*Nat\s*:=\s*([0-9]+)\s*$", code)
        if len(matches) != 1:
            raise VerificationError(f"CommitGolf/Parameters.lean missing unique {name}")
        return int(matches[0])

    binding_bits = extract_nat("BINDING_SECURITY_BITS")
    hiding_bits = extract_nat("HIDING_SECURITY_BITS")
    if binding_bits < min_security_bits:
        raise VerificationError(
            f"BINDING_SECURITY_BITS={binding_bits} below required {min_security_bits}"
        )
    if hiding_bits < min_security_bits:
        raise VerificationError(
            f"HIDING_SECURITY_BITS={hiding_bits} below required {min_security_bits}"
        )
    if extract_nat("BATCH") != 128:
        raise VerificationError("CommitGolf/Parameters.lean BATCH must equal 128")
    if extract_nat("LEAF_SIZE") != 2048:
        raise VerificationError("CommitGolf/Parameters.lean LEAF_SIZE must equal 2048")
    if extract_nat("LOG_LENGTH") != 24:
        raise VerificationError("CommitGolf/Parameters.lean LOG_LENGTH must equal 24")
    if extract_nat("COMPRESSION_CYCLES") != 8:
        raise VerificationError("CommitGolf/Parameters.lean COMPRESSION_CYCLES must equal 8")
    if extract_nat("PERMUTATION_CYCLES") != 8:
        raise VerificationError("CommitGolf/Parameters.lean base PERMUTATION_CYCLES must equal 8")
    if extract_nat("COMPRESSION_INPUT_LENGTH") != 512:
        raise VerificationError(
            "CommitGolf/Parameters.lean base COMPRESSION_INPUT_LENGTH must equal 512"
        )
    return binding_bits, hiding_bits


def check_comparator_config(repo: Path) -> None:
    """Check verifier/comparator.json enforces standard axioms and challenge theorems."""
    comp_path = repo / "verifier" / "comparator.json"
    raw = _read_regular_file(
        comp_path, root=repo, label="verifier/comparator.json", max_bytes=16 * 1024
    )
    cfg = _parse_json_object(raw, label="verifier/comparator.json", max_bytes=16 * 1024)
    if cfg.get("challenge_module") != "CommitGolf.Challenge":
        raise VerificationError("comparator.json challenge_module mismatch")
    if cfg.get("solution_module") != "Solution":
        raise VerificationError("comparator.json solution_module mismatch")
    theorems_obj = cfg.get("theorem_names")
    required_theorems = {
        "CommitGolf.Challenge.certificate",
        "CommitGolf.Challenge.submission_matches_artifact",
    }
    if not isinstance(theorems_obj, list):
        raise VerificationError("comparator.json theorem_names tampered")
    theorems_list = cast(list[object], theorems_obj)
    if (
        any(not isinstance(t, str) for t in theorems_list)
        or set(cast(list[str], theorems_list)) != required_theorems
    ):
        raise VerificationError("comparator.json theorem_names tampered")
    axioms_obj = cfg.get("permitted_axioms")
    if not isinstance(axioms_obj, list):
        raise VerificationError("comparator.json permits disallowed axioms")
    axioms_list = cast(list[object], axioms_obj)
    if not axioms_list or any(
        not isinstance(ax, str) or ax not in PERMITTED_AXIOMS for ax in axioms_list
    ):
        raise VerificationError("comparator.json permits disallowed axioms")


def check_submission_tree(repo: Path, submission_rel: str) -> tuple[dict[str, int], str]:
    """Validate submission tree confinement, claim.json, programs.json digest, and Lean code."""
    sub_dir = repo / submission_rel
    try:
        st = sub_dir.lstat()
    except OSError as exc:
        raise VerificationError(f"missing submission directory {submission_rel}") from exc
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise VerificationError(f"{submission_rel} must be a regular directory")
    if not sub_dir.resolve().is_relative_to(repo.resolve()):
        raise VerificationError(f"{submission_rel} escapes repository root")

    entries = sorted(sub_dir.rglob("*"))
    if len(entries) > MAX_FILES:
        raise VerificationError(f"{submission_rel} exceeds {MAX_FILES} entries")

    total_bytes = 0
    lean_files: list[Path] = []
    for entry in entries:
        rel = entry.relative_to(sub_dir)
        est = entry.lstat()
        if stat.S_ISLNK(est.st_mode):
            raise VerificationError(f"{submission_rel}/{rel.as_posix()}: symlink forbidden")
        if stat.S_ISDIR(est.st_mode):
            if rel.parts[0] != "CommitGolfCandidate":
                raise VerificationError(
                    f"{submission_rel}/{rel.as_posix()}: only CommitGolfCandidate/ dirs allowed"
                )
            if not all(MODULE_PART_RE.fullmatch(part) for part in rel.parts):
                raise VerificationError(
                    f"{submission_rel}/{rel.as_posix()}: invalid module directory name"
                )
            continue
        if not stat.S_ISREG(est.st_mode):
            raise VerificationError(f"{submission_rel}/{rel.as_posix()}: special file forbidden")
        rel_posix = rel.as_posix()
        is_allowed_lean = (
            rel.parts[0] == "CommitGolfCandidate"
            and entry.suffix == ".lean"
            and all(MODULE_PART_RE.fullmatch(part) for part in rel.with_suffix("").parts)
        )
        if rel_posix not in ALLOWED_TOP_LEVEL_FILES and not is_allowed_lean:
            raise VerificationError(f"{submission_rel}/{rel_posix}: disallowed file in submission")
        if est.st_size > MAX_FILE_BYTES:
            raise VerificationError(f"{submission_rel}/{rel_posix}: file exceeds 8 MiB")
        total_bytes += est.st_size
        if total_bytes > MAX_TOTAL_BYTES:
            raise VerificationError(f"{submission_rel}: submission exceeds 32 MiB")
        if entry.suffix == ".lean":
            lean_files.append(entry)

    if not (sub_dir / "Solution.lean").is_file():
        raise VerificationError(f"{submission_rel}/Solution.lean is required")

    claim_raw = _read_regular_file(
        sub_dir / "claim.json",
        root=sub_dir,
        label=f"{submission_rel}/claim.json",
        max_bytes=MAX_CLAIM_BYTES,
    )
    claim = _parse_json_object(
        claim_raw, label=f"{submission_rel}/claim.json", max_bytes=MAX_CLAIM_BYTES
    )
    claim_keys = ("proofBytes", "commitCycles", "openingCycles")
    if set(claim.keys()) != set(claim_keys):
        raise VerificationError("claim.json must contain proofBytes, commitCycles, openingCycles")
    claim_ints: dict[str, int] = {}
    for key in claim_keys:
        val = claim[key]
        if type(val) is not int or val < 0 or val > MAX_SCORE:
            raise VerificationError(f"invalid claim.{key}")
        claim_ints[key] = val
    prover_cycles = claim_ints["commitCycles"] + claim_ints["openingCycles"]
    if claim_ints["proofBytes"] <= 0 or prover_cycles <= 0:
        raise VerificationError("claim proofBytes and proverCycles must be positive")
    if prover_cycles > MAX_SCORE or prover_cycles * claim_ints["proofBytes"] > MAX_SCORE:
        raise VerificationError("claim product exceeds 2^53 - 1")

    programs_raw = _read_regular_file(
        sub_dir / "programs.json",
        root=sub_dir,
        label=f"{submission_rel}/programs.json",
        max_bytes=MAX_FILE_BYTES,
    )
    artifact_digest = hashlib.sha256(programs_raw).hexdigest()

    local_modules = {
        ".".join(path.relative_to(sub_dir).with_suffix("").parts) for path in lean_files
    }
    for path in lean_files:
        raw_lean = _read_regular_file(
            path,
            root=sub_dir,
            label=f"{submission_rel}/{path.relative_to(sub_dir).as_posix()}",
            max_bytes=MAX_FILE_BYTES,
        )
        try:
            text = raw_lean.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise VerificationError(
                f"{submission_rel}/{path.relative_to(sub_dir).as_posix()}: invalid UTF-8"
            ) from exc
        scan_lean_source(
            text,
            local_modules=local_modules,
            label=f"{submission_rel}/{path.relative_to(sub_dir).as_posix()}",
        )

    return claim_ints, artifact_digest


def validate_axioms(axioms: object) -> None:
    if not isinstance(axioms, list):
        raise VerificationError("axioms field must be a list of strings")
    items = cast(list[object], axioms)
    for item in items:
        if not isinstance(item, str) or item not in PERMITTED_AXIOMS:
            raise VerificationError(f"disallowed axiom reported: {item!r}")


def _require_nonneg_int(mapping: dict[str, object], key: str) -> int:
    val = mapping.get(key)
    if type(val) is not int or val < 0 or val > MAX_SCORE:
        raise VerificationError(f"score.json invalid integer metrics.{key}")
    return val


def validate_score_payload(
    payload: dict[str, object],
    *,
    track_name: str,
    expected_artifact_digest: str | None,
    expected_contract_commit: str | None,
    binding_bits: int,
    hiding_bits: int,
    min_security_bits: int,
    upstream_report: dict[str, object] | None = None,
) -> dict[str, object]:
    track = TRACKS[track_name]
    metrics_obj = payload.get("metrics")
    if not isinstance(metrics_obj, dict):
        raise VerificationError("score.json missing metrics object")
    metrics = cast(dict[str, object], metrics_obj)
    if metrics.get("verified") is not True:
        raise VerificationError("score.json metrics.verified is not true")

    reported_track = metrics.get("track")
    if reported_track is not None and reported_track != track_name:
        raise VerificationError(
            f"score.json track mismatch: expected {track_name}, got {reported_track}"
        )

    perm_val = metrics.get("permutationCycles")
    if type(perm_val) is not int or perm_val != track["permutation_cycles"]:
        raise VerificationError("score.json permutationCycles mismatch")
    comp_val = metrics.get("compressionInputBytes")
    if type(comp_val) is not int or comp_val != track["compression_input_bytes"]:
        raise VerificationError("score.json compressionInputBytes mismatch")

    proof_bytes = _require_nonneg_int(metrics, "proofBytes")
    commit_cycles = _require_nonneg_int(metrics, "commitCycles")
    opening_cycles = _require_nonneg_int(metrics, "openingCycles")
    prover_cycles = _require_nonneg_int(metrics, "proverCycles")
    if proof_bytes <= 0 or prover_cycles <= 0:
        raise VerificationError("score.json proofBytes and proverCycles must be positive")
    if commit_cycles + opening_cycles != prover_cycles:
        raise VerificationError("score.json proverCycles != commitCycles + openingCycles")
    product_score = prover_cycles * proof_bytes
    if product_score > MAX_SCORE:
        raise VerificationError("score.json product exceeds 2^53 - 1")

    if track["pareto"]:
        if payload.get("valid") is not True:
            raise VerificationError("pareto score.json valid must be true")
        scores_obj = payload.get("scores")
        if not isinstance(scores_obj, list):
            raise VerificationError("pareto score.json scores mismatch")
        scores = cast(list[object], scores_obj)
        if (
            len(scores) != 2
            or type(scores[0]) is not int
            or type(scores[1]) is not int
            or scores[0] != prover_cycles
            or scores[1] != proof_bytes
        ):
            raise VerificationError("pareto score.json scores mismatch")
    else:
        raw_score = payload.get("score")
        if type(raw_score) is not int or raw_score != product_score:
            raise VerificationError("scalar score.json score != proverCycles * proofBytes")

    contract_commit = metrics.get("contractCommit")
    if not isinstance(contract_commit, str) or not HEX40_RE.fullmatch(contract_commit):
        raise VerificationError("score.json invalid contractCommit")
    if expected_contract_commit is not None and contract_commit != expected_contract_commit:
        raise VerificationError("score.json contractCommit mismatch")

    artifact_digest = metrics.get("artifactDigest")
    if not isinstance(artifact_digest, str) or not HEX64_RE.fullmatch(artifact_digest):
        raise VerificationError("score.json invalid artifactDigest")
    if expected_artifact_digest is not None and artifact_digest != expected_artifact_digest:
        raise VerificationError("score.json artifactDigest mismatch")

    for sec_key, observed in (
        ("bindingSecurityBits", binding_bits),
        ("hidingSecurityBits", hiding_bits),
    ):
        if observed < min_security_bits:
            raise VerificationError(f"{sec_key} below {min_security_bits}")
        if sec_key in metrics:
            mval = metrics[sec_key]
            if type(mval) is not int or mval < min_security_bits:
                raise VerificationError(f"metrics.{sec_key} below {min_security_bits}")

    if "axioms" in metrics:
        validate_axioms(metrics["axioms"])

    if upstream_report is not None:
        if upstream_report.get("status") != "verified":
            raise VerificationError("upstream verifier status is not verified")
        if upstream_report.get("track") != track_name:
            raise VerificationError("upstream verifier track mismatch")
        up_score = upstream_report.get("score")
        if type(up_score) is not int or up_score != product_score:
            raise VerificationError("upstream verifier score disagrees with score.json")
        if upstream_report.get("artifact_digest") != artifact_digest:
            raise VerificationError("upstream verifier artifact_digest mismatch")
        if upstream_report.get("contract_commit") != contract_commit:
            raise VerificationError("upstream verifier contract_commit mismatch")
        if "axioms" in upstream_report:
            validate_axioms(upstream_report["axioms"])

    score_float = float(product_score)
    if not math.isfinite(score_float) or score_float <= 0.0:
        raise VerificationError("non-finite or non-positive score")

    return {
        "artifact_digest": artifact_digest,
        "binding_security_bits": binding_bits,
        "commit_cycles": commit_cycles,
        "compression_input_bytes": track["compression_input_bytes"],
        "contract_commit": contract_commit,
        "direction": "minimize",
        "hiding_security_bits": hiding_bits,
        "ok": True,
        "opening_cycles": opening_cycles,
        "permutation_cycles": track["permutation_cycles"],
        "proof_bytes": proof_bytes,
        "prover_cycles": prover_cycles,
        "score": score_float,
        "track": track_name,
    }


def _git_head(repo: Path) -> str | None:
    if not (repo / ".git").exists():
        return None
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        return None
    sha = proc.stdout.strip()
    return sha if HEX40_RE.fullmatch(sha) else None


def _repo_has_baked_runtime(repo: Path) -> bool:
    """Return True if repo itself contains .git, .lake, and verifier/.tools."""
    return (
        (repo / ".git").exists()
        and (repo / ".lake").is_dir()
        and (repo / "verifier" / ".tools").is_dir()
    )


def _build_clean_child_env() -> dict[str, str]:
    """Construct a minimal allowlisted offline environment for upstream scripts/run.py."""
    clean_env = {
        key: val for key, val in os.environ.items() if key in ALLOWED_CHILD_ENV_KEYS and val != ""
    }
    clean_env.setdefault("PATH", DEFAULT_SAFE_PATH)
    clean_env["GIT_TERMINAL_PROMPT"] = "0"
    clean_env["PYTHONDONTWRITEBYTECODE"] = "1"
    return clean_env


def _copy_regular_tree(src: Path, dst: Path, *, label: str) -> None:
    """Copy a validated regular-file-only directory tree, refusing symlinks/special files."""
    st = src.lstat()
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise VerificationError(f"{label} must be a regular directory")
    dst.mkdir(parents=True, exist_ok=False)
    for entry in sorted(src.iterdir(), key=lambda p: p.name):
        est = entry.lstat()
        target = dst / entry.name
        if stat.S_ISLNK(est.st_mode):
            raise VerificationError(f"{label}/{entry.name}: symlink forbidden")
        if stat.S_ISDIR(est.st_mode):
            _copy_regular_tree(entry, target, label=f"{label}/{entry.name}")
        elif stat.S_ISREG(est.st_mode):
            raw = _read_regular_file(
                entry,
                root=src,
                label=f"{label}/{entry.name}",
                max_bytes=MAX_FILE_BYTES,
            )
            target.write_bytes(raw)
        else:
            raise VerificationError(f"{label}/{entry.name}: special file forbidden")


def _rmtree_force(path: Path) -> None:
    """Remove a staging directory tree even when .git objects are read-only."""
    if not path.exists() and not path.is_symlink():
        return
    for root_str, dirs, files in os.walk(path, topdown=True, followlinks=False):
        root_path = Path(root_str)
        with contextlib.suppress(OSError):
            os.chmod(root_path, stat.S_IRWXU)
        for name in dirs:
            dp = root_path / name
            if not dp.is_symlink():
                with contextlib.suppress(OSError):
                    os.chmod(dp, stat.S_IRWXU)
        for name in files:
            fp = root_path / name
            if not fp.is_symlink():
                with contextlib.suppress(OSError):
                    os.chmod(fp, stat.S_IRUSR | stat.S_IWUSR)
    shutil.rmtree(path, ignore_errors=False)


def _is_under_forbidden_stage_prefix(path: Path) -> bool:
    """Return True if path resolves under /tmp, /var/tmp, /dev/shm, or /home."""
    resolved = path.resolve()
    for prefix in FORBIDDEN_STAGE_PREFIXES:
        candidates = {prefix}
        with contextlib.suppress(OSError):
            candidates.add(prefix.resolve())
        for cand in candidates:
            if resolved == cand or resolved.is_relative_to(cand):
                return True
    return False


def _validate_stage_parent(
    stage_parent: Path,
    *,
    allow_tmp_stage: bool,
    baked_repo: Path | None = None,
) -> Path:
    """Enforce that staging directory resolves outside /tmp, /var/tmp, /dev/shm, and /home."""
    resolved = stage_parent.resolve()
    if not allow_tmp_stage and _is_under_forbidden_stage_prefix(resolved):
        raise VerificationError(
            f"--stage-root {resolved} must be outside /tmp, /var/tmp, /dev/shm, and /home "
            "(upstream verify.py runs with PrivateTmp=yes and TemporaryFileSystem=/dev/shm); "
            "pass --allow-tmp-stage only for local dev unit tests"
        )
    if baked_repo is not None:
        baked_resolved = baked_repo.resolve()
        if resolved == baked_resolved or resolved.is_relative_to(baked_resolved):
            raise VerificationError(
                f"--stage-root {resolved} must not be inside --baked-repo {baked_resolved}"
            )
    return resolved


def _stage_baked_overlay(
    baked_repo: Path,
    *,
    candidate_repo: Path,
    submission_rel: str,
    score_path_rel: str,
    stage_parent: Path = DEFAULT_STAGE_ROOT,
    allow_tmp_stage: bool = False,
) -> tuple[Path, Path]:
    """Create a fresh writable staging copy of baked_repo with only submission_rel overlaid."""
    resolved_parent = _validate_stage_parent(
        stage_parent,
        allow_tmp_stage=allow_tmp_stage,
        baked_repo=baked_repo,
    )
    try:
        resolved_parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise VerificationError(f"cannot create --stage-root {resolved_parent}: {exc}") from exc
    if not resolved_parent.is_dir():
        raise VerificationError(f"--stage-root is not a directory: {resolved_parent}")
    try:
        stage_root = Path(
            tempfile.mkdtemp(prefix="yukon-commit-golf-stage-", dir=str(resolved_parent))
        )
    except OSError as exc:
        raise VerificationError(
            f"cannot create staging directory under {resolved_parent}: {exc}"
        ) from exc
    if not allow_tmp_stage and _is_under_forbidden_stage_prefix(stage_root):
        _rmtree_force(stage_root)
        raise VerificationError(
            f"staging directory {stage_root.resolve()} resolved under forbidden prefix"
        )
    stage_repo = stage_root / "repo"

    def _ignore_top_level(src_dir: str, _names: list[str]) -> set[str]:
        if Path(src_dir) == baked_repo:
            return {submission_rel, ".work"}
        return set()

    try:
        shutil.copytree(baked_repo, stage_repo, symlinks=True, ignore=_ignore_top_level)
        stale_score = stage_repo / score_path_rel
        if stale_score.exists() or stale_score.is_symlink():
            stale_score.unlink()
        _copy_regular_tree(
            candidate_repo / submission_rel,
            stage_repo / submission_rel,
            label=submission_rel,
        )
    except BaseException:
        _rmtree_force(stage_root)
        raise
    return stage_root, stage_repo


def _terminate_process_group(proc: subprocess.Popen[bytes], *, grace_seconds: float = 1.0) -> None:
    """Terminate an entire subprocess session/process group (SIGTERM then SIGKILL)."""
    pgid = proc.pid
    with contextlib.suppress(OSError):
        os.killpg(pgid, signal.SIGTERM)
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=grace_seconds)
    with contextlib.suppress(OSError):
        os.killpg(pgid, signal.SIGKILL)
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            proc.kill()
            proc.wait(timeout=5.0)


def _run_upstream_verifier(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout_seconds: float,
) -> tuple[int, bytes, bytes]:
    """Run upstream verifier draining stdout/stderr concurrently with deadline and pgid kill."""
    deadline = time.monotonic() + timeout_seconds
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    assert proc.stdout is not None and proc.stderr is not None
    stdout_fd = proc.stdout.fileno()
    stderr_fd = proc.stderr.fileno()
    os.set_blocking(stdout_fd, False)
    os.set_blocking(stderr_fd, False)

    selector = selectors.DefaultSelector()
    selector.register(stdout_fd, selectors.EVENT_READ, data="stdout")
    selector.register(stderr_fd, selectors.EVENT_READ, data="stderr")

    stdout_chunks: list[bytes] = []
    stdout_total = 0
    stderr_tail = bytearray()
    completed = False

    try:
        while selector.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise VerificationError(f"upstream verifier timed out after {timeout_seconds:g}s")
            events = selector.select(timeout=min(remaining, 0.25))
            if not events:
                continue
            for key, _mask in events:
                fd = cast(int, key.fileobj)
                stream_name = cast(str, key.data)
                try:
                    chunk = os.read(fd, 65536)
                except BlockingIOError:
                    continue
                if not chunk:
                    selector.unregister(fd)
                    continue
                if stream_name == "stdout":
                    stdout_total += len(chunk)
                    if stdout_total > MAX_STDOUT_BYTES:
                        raise VerificationError("upstream verifier stdout exceeded byte cap")
                    stdout_chunks.append(chunk)
                else:
                    if len(chunk) >= MAX_STDERR_CAPTURE_BYTES:
                        stderr_tail = bytearray(chunk[-MAX_STDERR_CAPTURE_BYTES:])
                    else:
                        stderr_tail.extend(chunk)
                        overflow = len(stderr_tail) - MAX_STDERR_CAPTURE_BYTES
                        if overflow > 0:
                            del stderr_tail[:overflow]

        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise VerificationError(f"upstream verifier timed out after {timeout_seconds:g}s")
        try:
            rc = proc.wait(timeout=remaining)
            completed = True
        except subprocess.TimeoutExpired as exc:
            raise VerificationError(
                f"upstream verifier timed out after {timeout_seconds:g}s"
            ) from exc
    finally:
        selector.close()
        with contextlib.suppress(OSError):
            proc.stdout.close()
        with contextlib.suppress(OSError):
            proc.stderr.close()
        if not completed:
            _terminate_process_group(proc)

    return rc, b"".join(stdout_chunks), bytes(stderr_tail)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SwarmLab verifier wrapper for commit.golf")
    parser.add_argument(
        "--track",
        choices=tuple(sorted(TRACKS)),
        default="commit-golf-64-32-pareto",
    )
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument(
        "--baked-repo",
        type=Path,
        default=None,
        help=(
            "Optional pre-baked commit.golf checkout (with .git, .lake, verifier/.tools) used "
            "as a read-only template when --repo is a blob-only Witness workdir"
        ),
    )
    parser.add_argument(
        "--stage-root",
        type=Path,
        default=DEFAULT_STAGE_ROOT,
        help=(
            "Parent directory for writable overlay staging copies (must resolve outside "
            "/tmp, /var/tmp, /dev/shm, and /home because upstream verify.py uses "
            "PrivateTmp=yes and TemporaryFileSystem=/dev/shm)"
        ),
    )
    parser.add_argument(
        "--allow-tmp-stage",
        action="store_true",
        help=(
            "Allow --stage-root under /tmp, /var/tmp, /dev/shm, or /home "
            "(strictly for local unit tests on dev hosts where /srv is not writable)"
        ),
    )
    parser.add_argument("--expected-commit", default=None)
    parser.add_argument("--min-security-bits", type=int, default=MIN_REQUIRED_SECURITY_BITS)
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=DEFAULT_SUBPROCESS_TIMEOUT_SECONDS,
        help="Internal deadline for scripts/run.py before terminating its process group",
    )
    parser.add_argument(
        "--score-only",
        action="store_true",
        help="Validate existing score.json + submission tree without invoking scripts/run.py",
    )
    args = parser.parse_args(argv)

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    installed_sigterm = False

    def _handle_sigterm(signum: int, _frame: object) -> None:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise _TerminatedBySignal(signum)

    with contextlib.suppress(ValueError):
        prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)
        installed_sigterm = True

    stage_root: Path | None = None
    try:
        repo = args.repo.resolve()
        if not repo.is_dir():
            raise VerificationError("repository root is not a directory")
        if args.expected_commit is not None and not HEX40_RE.fullmatch(args.expected_commit):
            raise VerificationError("--expected-commit must be a 40-hex commit SHA")
        if args.min_security_bits < MIN_REQUIRED_SECURITY_BITS:
            raise VerificationError(f"--min-security-bits must be >= {MIN_REQUIRED_SECURITY_BITS}")
        if (
            not math.isfinite(args.timeout_seconds)
            or args.timeout_seconds <= 0.0
            or args.timeout_seconds > MAX_SUBPROCESS_TIMEOUT_SECONDS
        ):
            raise VerificationError(
                f"--timeout-seconds must be in (0, {MAX_SUBPROCESS_TIMEOUT_SECONDS:g}]"
            )
        _validate_stage_parent(args.stage_root, allow_tmp_stage=args.allow_tmp_stage)

        binding_bits, hiding_bits = check_contract_parameters(
            repo, min_security_bits=args.min_security_bits
        )
        check_comparator_config(repo)
        track = TRACKS[args.track]
        _claim, artifact_digest = check_submission_tree(repo, track["submission"])

        expected_commit = args.expected_commit or _git_head(repo)
        exec_repo = repo
        upstream_report: dict[str, object] | None = None

        if not args.score_only:
            if sys.platform != "linux":
                raise VerificationError("official commit.golf verification requires Linux")

            if not _repo_has_baked_runtime(repo):
                baked_candidate: Path | None = None
                if args.baked_repo is not None:
                    resolved_baked: Path = args.baked_repo.resolve()
                    if not resolved_baked.is_dir() or not _repo_has_baked_runtime(resolved_baked):
                        raise VerificationError(
                            "baked repo missing required runtime (.git, .lake, verifier/.tools): "
                            f"{resolved_baked}"
                        )
                    baked_candidate = resolved_baked
                elif DEFAULT_BAKED_REPO.is_dir() and _repo_has_baked_runtime(DEFAULT_BAKED_REPO):
                    baked_candidate = DEFAULT_BAKED_REPO.resolve()

                if baked_candidate is not None:
                    baked_binding, baked_hiding = check_contract_parameters(
                        baked_candidate, min_security_bits=args.min_security_bits
                    )
                    check_comparator_config(baked_candidate)
                    binding_bits = min(binding_bits, baked_binding)
                    hiding_bits = min(hiding_bits, baked_hiding)
                    baked_head = _git_head(baked_candidate)
                    if baked_head is None:
                        raise VerificationError(
                            f"baked repo has invalid git HEAD: {baked_candidate}"
                        )
                    if expected_commit is not None and baked_head != expected_commit:
                        raise VerificationError(
                            f"baked repo HEAD {baked_head} does not match expected commit "
                            f"{expected_commit}"
                        )
                    expected_commit = expected_commit or baked_head
                    stage_root, exec_repo = _stage_baked_overlay(
                        baked_candidate,
                        candidate_repo=repo,
                        submission_rel=track["submission"],
                        score_path_rel=track["score_path"],
                        stage_parent=args.stage_root,
                        allow_tmp_stage=args.allow_tmp_stage,
                    )
                    _, staged_digest = check_submission_tree(exec_repo, track["submission"])
                    if staged_digest != artifact_digest:
                        raise VerificationError("staged submission digest mismatch")

            clean_env = _build_clean_child_env()
            cmd = [sys.executable, "scripts/run.py", "--track", args.track]
            rc, stdout_raw, stderr_raw = _run_upstream_verifier(
                cmd,
                cwd=exec_repo,
                env=clean_env,
                timeout_seconds=args.timeout_seconds,
            )
            if rc != 0:
                detail = stderr_raw.decode("utf-8", errors="replace").strip()[-400:]
                raise VerificationError(
                    f"scripts/run.py exited {rc}" + (f": {detail}" if detail else "")
                )
            upstream_report = _parse_json_object(
                stdout_raw.strip(),
                label="scripts/run.py stdout",
                max_bytes=MAX_STDOUT_BYTES,
            )

        score_file = exec_repo / track["score_path"]
        score_raw = _read_regular_file(
            score_file,
            root=exec_repo,
            label=track["score_path"],
            max_bytes=MAX_SCORE_JSON_BYTES,
        )
        score_payload = _parse_json_object(
            score_raw, label=track["score_path"], max_bytes=MAX_SCORE_JSON_BYTES
        )
        canonical = validate_score_payload(
            score_payload,
            track_name=args.track,
            expected_artifact_digest=artifact_digest,
            expected_contract_commit=expected_commit,
            binding_bits=binding_bits,
            hiding_bits=hiding_bits,
            min_security_bits=args.min_security_bits,
            upstream_report=upstream_report,
        )
    except _TerminatedBySignal as exc:
        sys.stderr.write(f"yukon-commit-golf verify error: {exc}\n")
        return 128 + exc.signum
    except VerificationError as exc:
        sys.stderr.write(f"yukon-commit-golf verify error: {exc}\n")
        return 1
    finally:
        try:
            if stage_root is not None:
                _rmtree_force(stage_root)
        finally:
            if installed_sigterm:
                with contextlib.suppress(ValueError):
                    signal.signal(signal.SIGTERM, prev_sigterm)

    sys.stdout.write(json.dumps(canonical, sort_keys=True, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
