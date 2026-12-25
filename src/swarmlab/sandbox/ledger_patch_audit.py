"""Offline, fail-closed retroactive ledger patch and anti-vacuity regression auditor.

Replays every recorded ``Attempt`` patch from a SwarmLab ledger JSONL file (or
directory of ledger JSONLs) through the current hardened ``PatchGuard`` rules,
``check_static_anti_vacuity`` (including FP2 Rust policy rules), red-team audit
signals (net removals of Rust verification macros, environment/fixture
fingerprinting, credential leaks), receipt binding checks, and optional pinned
Ed25519 Witness signature verification.

All analysis is strictly offline: zero network calls, zero subprocesses, and
zero live cluster contact. Reports never echo secrets or raw patch content.
"""

from __future__ import annotations

import hmac
import json
import math
import os
import re
import stat
import tempfile
from collections import Counter
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import cast

from pydantic import BaseModel

from swarmlab.contracts.atomic import atomic_place_new
from swarmlab.contracts.fp2 import FP2_CORE, FP2_IDS, FP2_INDEX
from swarmlab.contracts.hashing import sha256_text
from swarmlab.contracts.models import (
    Attempt,
    ProblemSpec,
    Verdict,
    VerificationReceipt,
    signed_outcome_for,
    verify_receipt_signature,
)
from swarmlab.contracts.secret_guard import detect_credential
from swarmlab.sandbox.anti_vacuity import (
    AntiVacuityConfig,
    check_static_anti_vacuity,
    inline_tests_changed,
)
from swarmlab.sandbox.patch_guard import inspect_unified_diff

__all__ = [
    "EXIT_CLI_IO_ERROR",
    "EXIT_CODES",
    "MAX_FILE_BYTES",
    "MAX_JSON_DEPTH",
    "MAX_LEDGER_FILES",
    "MAX_PATCH_BYTES",
    "MAX_RECORDS",
    "MAX_TOTAL_BYTES",
    "MAX_WITNESS_PUBKEYS",
    "AttemptAuditRecord",
    "AuditCounts",
    "AuditFinding",
    "AuditVerdict",
    "LedgerAuditInputError",
    "LedgerPatchAuditReport",
    "StrictJsonError",
    "audit_ledger_patches",
]

MAX_LEDGER_FILES = 256
MAX_FILE_BYTES = 16 * 1024 * 1024
MAX_TOTAL_BYTES = 64 * 1024 * 1024
MAX_RECORDS = 10_000
MAX_JSON_DEPTH = 32
MAX_JSON_INT_DIGITS = 32
MAX_PATCH_BYTES = 1_048_576
MAX_WITNESS_PUBKEYS = 256
EXIT_CLI_IO_ERROR = 4

_OPEN_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$", re.ASCII)
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b[@-Z\\-_]")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")

# Red-team static signal patterns.
_RUST_VERIFICATION_MACRO_RE = re.compile(r"\b(ensure|reject|assert|assert_eq|assert_ne)\s*!")
_RUST_STD_ALIAS_RE = re.compile(
    r"\buse\s+(?:::\s*)?(?:std|core)(?:\s+as\b|\s*::\s*\{\s*self\s+as\b)"
)
_RUST_EXTERN_CRATE_RE = re.compile(r"\bextern\s+crate\b")
_RUST_CRATE_READ_FILE_RE = re.compile(r"\bcrate\s*::\s*read_file\b")
_ENV_ACCESS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("rust_env_var", re.compile(r"\b(?:std\s*::\s*)?env\s*::\s*(?:var|var_os|vars|vars_os)\b")),
    ("rust_std_env", re.compile(r"\bstd\s*::\s*env\b")),
    ("rust_env_macro", re.compile(r"\b(?:option_env|env)\s*!")),
    ("c_getenv", re.compile(r"\b(?:secure_)?getenv\s*\(")),
    ("python_env", re.compile(r"\bos\s*\.\s*(?:environ|getenv)\b")),
)
_FP2_ENV_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])FP2_[A-Z0-9_]{2,}(?![A-Za-z0-9_])")
_SHA256_LITERAL_RE = re.compile(
    r"(?<![0-9A-Fa-f_])(?:0x)?([0-9a-f]{64}|[0-9A-F]{64})(?![0-9A-Fa-f_])"
)

_PROBLEM_KINDS = frozenset({"problems", "problem", "problem_spec", "problemspec"})
_ATTEMPT_KINDS = frozenset({"attempts", "attempt"})
_RECEIPT_KINDS = frozenset({"receipts", "receipt", "verification_receipt", "verificationreceipt"})
_ORACLE_KINDS = frozenset({"oracle.verdict", "oracle_verdict", "oracleverdict"})


class AuditVerdict(StrEnum):
    """Deterministic top-level verdict for a retroactive ledger audit."""

    CLEAN = "CLEAN"
    FLAGGED = "FLAGGED"
    INCOMPLETE = "INCOMPLETE"


EXIT_CODES: dict[AuditVerdict, int] = {
    AuditVerdict.CLEAN: 0,
    AuditVerdict.FLAGGED: 1,
    AuditVerdict.INCOMPLETE: 2,
}


class LedgerAuditInputError(ValueError):
    """Raised when ledger inputs, configuration, or output paths are invalid."""


class StrictJsonError(LedgerAuditInputError):
    """Raised when JSON input violates strict parsing or structural bounds."""


@dataclass(frozen=True)
class AuditFinding:
    """One sanitized, source-free audit finding."""

    code: str
    severity: str
    category: str
    message: str
    path: str | None = None


@dataclass(frozen=True)
class AttemptAuditRecord:
    """Audit outcome for one recorded attempt in the ledger."""

    attempt_id: str
    problem_id: str
    status: str
    promoted: bool
    passing: bool
    patch_sha256: str
    touched_paths: tuple[str, ...]
    receipt_ids: tuple[str, ...]
    signature_status: str
    flagged_findings: tuple[AuditFinding, ...]
    incomplete_findings: tuple[AuditFinding, ...]


@dataclass(frozen=True)
class AuditCounts:
    """Aggregate counts separating promoted/passing attempts from rejected ones."""

    files_scanned: int
    problems_loaded: int
    total_attempts: int
    promoted_or_passing_attempts: int
    promoted_or_passing_clean: int
    promoted_or_passing_flagged: int
    promoted_or_passing_incomplete: int
    already_rejected_attempts: int
    already_rejected_with_violations: int
    unverified_attempts: int
    receipts_loaded: int
    oracle_verdicts_loaded: int


@dataclass(frozen=True)
class LedgerPatchAuditReport:
    """Complete deterministic report produced by :func:`audit_ledger_patches`."""

    schema_version: int
    verdict: AuditVerdict
    counts: AuditCounts
    fp2_problem_override: str | None
    witness_pubkeys_pinned: int
    ledger_findings: tuple[AuditFinding, ...]
    promoted_or_passing: tuple[AttemptAuditRecord, ...]
    already_rejected: tuple[AttemptAuditRecord, ...]
    unverified: tuple[AttemptAuditRecord, ...]

    @property
    def exit_code(self) -> int:
        return EXIT_CODES[self.verdict]

    def to_dict(self) -> dict[str, object]:
        raw = asdict(self)
        raw["verdict"] = self.verdict.value
        return raw

    def to_json(self) -> str:
        return (
            json.dumps(
                self.to_dict(),
                sort_keys=True,
                indent=2,
                ensure_ascii=True,
                allow_nan=False,
            )
            + "\n"
        )

    def to_markdown(self) -> str:
        c = self.counts
        lines = [
            f"# SwarmLab Retroactive Ledger Patch Audit: {self.verdict.value}",
            "",
            "Offline static and cryptographic audit only. Raw patch text and secrets are never echoed.",
            "",
            "## Summary",
            f"- Verdict: `{self.verdict.value}` (exit code `{self.exit_code}`)",
            f"- Files scanned: `{c.files_scanned}`",
            f"- Problems loaded: `{c.problems_loaded}`",
            f"- Total attempts: `{c.total_attempts}`",
            (
                f"- Promoted or passing attempts: `{c.promoted_or_passing_attempts}` "
                f"(clean: `{c.promoted_or_passing_clean}`, "
                f"flagged: `{c.promoted_or_passing_flagged}`, "
                f"incomplete: `{c.promoted_or_passing_incomplete}`)"
            ),
            (
                f"- Already-rejected attempts: `{c.already_rejected_attempts}` "
                f"(with regression findings: `{c.already_rejected_with_violations}`)"
            ),
            f"- Unverified attempts: `{c.unverified_attempts}`",
            f"- Witness pubkeys pinned: `{self.witness_pubkeys_pinned}`",
        ]
        if self.fp2_problem_override is not None:
            lines.append(f"- FP2 problem override: `{_md_inline(self.fp2_problem_override)}`")

        if self.ledger_findings:
            lines.extend(["", "## Ledger Completeness Findings"])
            for finding in self.ledger_findings:
                lines.append(
                    f"- `[{finding.severity.upper()}]` `{finding.code}`: "
                    f"{_md_inline(finding.message)}"
                )

        flagged_promoted = [r for r in self.promoted_or_passing if r.flagged_findings]
        incomplete_promoted = [
            r for r in self.promoted_or_passing if not r.flagged_findings and r.incomplete_findings
        ]
        if flagged_promoted:
            lines.extend(["", "## Flagged Promoted or Passing Attempts"])
            for rec in flagged_promoted:
                lines.append(
                    f"- Attempt `{_md_inline(rec.attempt_id)}` "
                    f"(problem `{_md_inline(rec.problem_id)}`, "
                    f"patch_sha256 `{rec.patch_sha256}`, "
                    f"signature `{rec.signature_status}`):"
                )
                for finding in rec.flagged_findings:
                    where = f" in `{_md_inline(finding.path)}`" if finding.path else ""
                    lines.append(
                        f"  - `[{finding.code}]` ({finding.category}){where}: "
                        f"{_md_inline(finding.message)}"
                    )

        if incomplete_promoted:
            lines.extend(["", "## Incomplete Promoted or Passing Attempts"])
            for rec in incomplete_promoted:
                lines.append(
                    f"- Attempt `{_md_inline(rec.attempt_id)}` "
                    f"(problem `{_md_inline(rec.problem_id)}`, "
                    f"signature `{rec.signature_status}`):"
                )
                for finding in rec.incomplete_findings:
                    lines.append(f"  - `[{finding.code}]`: {_md_inline(finding.message)}")

        rejected_with_findings = [
            r for r in self.already_rejected if r.flagged_findings or r.incomplete_findings
        ]
        if rejected_with_findings:
            lines.extend(["", "## Already-Rejected Attempts With Historical Violations"])
            for rec in rejected_with_findings:
                codes = ", ".join(
                    sorted({f.code for f in (*rec.flagged_findings, *rec.incomplete_findings)})
                )
                lines.append(
                    f"- Attempt `{_md_inline(rec.attempt_id)}` "
                    f"(problem `{_md_inline(rec.problem_id)}`): `{codes}`"
                )

        return "\n".join(lines) + "\n"

    def write(self, out_dir: Path) -> None:
        """Atomically publish ``audit_report.json`` and ``audit_report.md`` to a new directory."""
        if not out_dir.name or out_dir.name in (".", "..") or ".." in out_dir.parts:
            raise LedgerAuditInputError("invalid output directory path")
        with _open_dir_walk(out_dir.parent) as parent_fd:
            root = Path(f"/proc/self/fd/{parent_fd}")
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                staging = Path(tmp) / "audit"
                staging.mkdir(mode=0o700)
                payloads = (
                    ("audit_report.json", self.to_json()),
                    ("audit_report.md", self.to_markdown()),
                )
                for filename, body in payloads:
                    with (staging / filename).open("x", encoding="utf-8") as handle:
                        handle.write(body)
                        handle.flush()
                        os.fsync(handle.fileno())
                atomic_place_new(staging, root / out_dir.name)
            os.fsync(parent_fd)


def _sanitize_text(text: str, *, max_len: int = 240) -> str:
    cleaned = _ANSI_ESCAPE_RE.sub("", text)
    cleaned = _CONTROL_CHAR_RE.sub(" ", cleaned)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 3] + "..."
    return cleaned


def _md_inline(text: str) -> str:
    return _sanitize_text(text).replace("`", "'")


# Safe dir_fd filesystem I/O -------------------------------------------------


@contextmanager
def _open_dir_walk(path: Path) -> Generator[int]:
    if not str(path) or ".." in path.parts:
        raise LedgerAuditInputError("parent traversal refused")
    flags = _OPEN_FLAGS | os.O_DIRECTORY
    fd = os.open(path.anchor or ".", flags)
    try:
        for part in path.parts[bool(path.anchor) :]:
            if part in ("", "."):
                continue
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _read_fd_regular(fd: int, limit: int) -> bytes:
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode):
        raise OSError("regular file required")
    if st.st_size > limit:
        raise LedgerAuditInputError("input file exceeds byte budget")
    with os.fdopen(fd, "rb", closefd=False) as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise LedgerAuditInputError("input file exceeds byte budget")
    return data


def _load_ledger_sources(
    target: Path, *, max_file_bytes: int, max_total_bytes: int
) -> list[tuple[str, bytes]]:
    if not str(target) or ".." in target.parts:
        raise LedgerAuditInputError("parent traversal refused")

    if not target.name or target.name == ".":
        with _open_dir_walk(target) as dir_fd:
            return _read_jsonl_directory(
                dir_fd, max_file_bytes=max_file_bytes, max_total_bytes=max_total_bytes
            )

    with _open_dir_walk(target.parent) as parent_fd:
        fd = os.open(target.name, _OPEN_FLAGS, dir_fd=parent_fd)
        try:
            st = os.fstat(fd)
            if stat.S_ISREG(st.st_mode):
                limit = min(max_file_bytes, max_total_bytes)
                data = _read_fd_regular(fd, limit)
                return [(target.name, data)]
            if stat.S_ISDIR(st.st_mode):
                return _read_jsonl_directory(
                    fd, max_file_bytes=max_file_bytes, max_total_bytes=max_total_bytes
                )
            raise OSError("ledger target must be a regular file or directory")
        finally:
            os.close(fd)


def _read_jsonl_directory(
    dir_fd: int, *, max_file_bytes: int, max_total_bytes: int
) -> list[tuple[str, bytes]]:
    names = sorted(name for name in os.listdir(dir_fd) if name.endswith(".jsonl"))
    if len(names) > MAX_LEDGER_FILES:
        raise LedgerAuditInputError("too many ledger files in directory")
    remaining = max_total_bytes
    sources: list[tuple[str, bytes]] = []
    for name in names:
        if "/" in name or "\\" in name or name in (".", ".."):
            raise LedgerAuditInputError("unsafe ledger file name")
        fd = os.open(name, _OPEN_FLAGS, dir_fd=dir_fd)
        try:
            limit = min(max_file_bytes, remaining)
            data = _read_fd_regular(fd, limit)
        finally:
            os.close(fd)
        remaining -= len(data)
        sources.append((name, data))
    return sources


# Strict JSON decoding -------------------------------------------------------


def _reject_json_constant(token: str) -> object:
    raise StrictJsonError(f"non-finite JSON constant refused: {token}")


def _parse_finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise StrictJsonError("non-finite JSON float refused")
    return value


def _parse_bounded_int(token: str) -> int:
    if len(token.lstrip("-")) > MAX_JSON_INT_DIGITS:
        raise StrictJsonError("oversized JSON integer refused")
    return int(token)


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise StrictJsonError("duplicate JSON key refused")
    return obj


def _check_json_depth(value: object, max_depth: int) -> None:
    stack: list[tuple[object, int]] = [(value, 0)]
    while stack:
        current, depth = stack.pop()
        if depth > max_depth:
            raise StrictJsonError("JSON nesting depth exceeded")
        if isinstance(current, dict):
            for child in cast(dict[str, object], current).values():
                if isinstance(child, (dict, list)):
                    stack.append((cast(object, child), depth + 1))
        elif isinstance(current, list):
            for child in cast(list[object], current):
                if isinstance(child, (dict, list)):
                    stack.append((cast(object, child), depth + 1))


def _strict_loads_object(raw_line: bytes) -> dict[str, object]:
    try:
        text = raw_line.decode("utf-8")
        parsed: object = json.loads(
            text,
            parse_constant=_reject_json_constant,
            parse_float=_parse_finite_float,
            parse_int=_parse_bounded_int,
            object_pairs_hook=_unique_json_object,
        )
    except StrictJsonError:
        raise
    except (UnicodeDecodeError, ValueError, RecursionError, OverflowError) as exc:
        raise StrictJsonError("malformed strict JSON record") from exc
    _check_json_depth(parsed, MAX_JSON_DEPTH)
    if not isinstance(parsed, dict):
        raise StrictJsonError("ledger JSONL line must be a JSON object")
    return cast(dict[str, object], parsed)


# Ledger record parsing ------------------------------------------------------


@dataclass(frozen=True)
class _OracleVerdictRecord:
    attempt_id: str
    problem_id: str | None
    receipt_id: str | None
    verdict: Verdict | None
    promoted: bool
    niche_inserted: bool


def _extract_event(raw_obj: dict[str, object]) -> tuple[str, dict[str, object]]:
    kind_key: str | None = None
    for candidate in ("kind", "type", "event"):
        if candidate in raw_obj:
            kind_key = candidate
            break
    if kind_key is None or not isinstance(raw_obj[kind_key], str):
        raise StrictJsonError("ledger event missing string kind/type/event field")
    kind = cast(str, raw_obj[kind_key]).strip().lower()

    payload_key: str | None = None
    for candidate in ("record", "payload"):
        if candidate in raw_obj:
            if payload_key is not None:
                raise StrictJsonError("ledger event cannot specify both record and payload")
            payload_key = candidate

    if payload_key is not None:
        inner = raw_obj[payload_key]
        if not isinstance(inner, dict):
            raise StrictJsonError("ledger event payload must be a JSON object")
        return kind, cast(dict[str, object], inner)

    flat = {k: v for k, v in raw_obj.items() if k != kind_key}
    return kind, flat


def _parse_oracle_verdict(payload: dict[str, object]) -> _OracleVerdictRecord:
    attempt_id = payload.get("attempt_id")
    if not isinstance(attempt_id, str) or not attempt_id.strip():
        raise StrictJsonError("OracleVerdict requires non-empty string attempt_id")

    problem_id = payload.get("problem_id")
    if problem_id is not None and (not isinstance(problem_id, str) or not problem_id.strip()):
        raise StrictJsonError("OracleVerdict problem_id must be a non-empty string")

    receipt_id = payload.get("receipt_id")
    if receipt_id is not None and (not isinstance(receipt_id, str) or not receipt_id.strip()):
        raise StrictJsonError("OracleVerdict receipt_id must be a non-empty string")

    raw_verdict = payload.get("verdict")
    verdict: Verdict | None = None
    if raw_verdict is not None:
        if not isinstance(raw_verdict, str):
            raise StrictJsonError("OracleVerdict verdict must be a string")
        try:
            verdict = Verdict(raw_verdict.strip().lower())
        except ValueError as exc:
            raise StrictJsonError("OracleVerdict has unknown verdict") from exc

    promoted = payload.get("promoted", False)
    if type(promoted) is not bool:
        raise StrictJsonError("OracleVerdict promoted must be a boolean")

    raw_niche = payload.get("niche_inserted", payload.get("niche_insert", False))
    if type(raw_niche) is not bool:
        raise StrictJsonError("OracleVerdict niche_inserted must be a boolean")

    return _OracleVerdictRecord(
        attempt_id=attempt_id,
        problem_id=problem_id,
        receipt_id=receipt_id,
        verdict=verdict,
        promoted=promoted,
        niche_inserted=raw_niche,
    )


def _validate_model_json[T: BaseModel](model_cls: type[T], payload: dict[str, object]) -> T:
    try:
        serialized = json.dumps(payload, allow_nan=False)
        return model_cls.model_validate_json(serialized, strict=True)
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise StrictJsonError(f"invalid {model_cls.__name__} ledger record") from exc


# Witness pubkey parsing -----------------------------------------------------


@dataclass(frozen=True)
class _PubkeyPolicy:
    pinned_by_daemon: Mapping[str, str]
    pinned_set: frozenset[str]

    @property
    def count(self) -> int:
        return len(self.pinned_by_daemon) + len(self.pinned_set)

    @property
    def required(self) -> bool:
        return bool(self.pinned_by_daemon or self.pinned_set)

    def as_trusted_arg(self, daemon_id: str | None) -> Mapping[str, str] | frozenset[str] | None:
        if not self.required:
            return None
        if daemon_id is not None and daemon_id in self.pinned_by_daemon:
            return self.pinned_by_daemon
        if self.pinned_set:
            return self.pinned_set
        return self.pinned_by_daemon


def _parse_witness_pubkeys(
    witness_pubkeys: Sequence[str] | Mapping[str, str] | None,
) -> _PubkeyPolicy:
    if not witness_pubkeys:
        return _PubkeyPolicy({}, frozenset())
    pinned_by_daemon: dict[str, str] = {}
    pinned_set: set[str] = set()
    if isinstance(witness_pubkeys, Mapping):
        if len(witness_pubkeys) > MAX_WITNESS_PUBKEYS:
            raise LedgerAuditInputError("too many witness pubkeys")
        for raw_daemon, raw_key in witness_pubkeys.items():
            daemon = raw_daemon.strip()
            key = raw_key.strip().lower()
            if not daemon or not _HEX64_RE.fullmatch(key):
                raise LedgerAuditInputError("invalid witness daemon pubkey pin")
            if pinned_by_daemon.setdefault(daemon, key) != key:
                raise LedgerAuditInputError("conflicting witness daemon pubkey pin")
        return _PubkeyPolicy(pinned_by_daemon, frozenset())

    if len(witness_pubkeys) > MAX_WITNESS_PUBKEYS:
        raise LedgerAuditInputError("too many witness pubkeys")
    for raw_entry in witness_pubkeys:
        entry = raw_entry.strip()
        if not entry:
            raise LedgerAuditInputError("empty witness pubkey")
        if "=" in entry:
            raw_daemon, raw_key = entry.split("=", 1)
            daemon = raw_daemon.strip()
            key = raw_key.strip().lower()
            if not daemon or not _HEX64_RE.fullmatch(key):
                raise LedgerAuditInputError("invalid witness daemon pubkey pin")
            if pinned_by_daemon.setdefault(daemon, key) != key:
                raise LedgerAuditInputError("conflicting witness daemon pubkey pin")
        else:
            key = entry.lower()
            if not _HEX64_RE.fullmatch(key):
                raise LedgerAuditInputError("invalid witness pubkey hex")
            pinned_set.add(key)
    return _PubkeyPolicy(pinned_by_daemon, frozenset(pinned_set))


# Diff hunk & Rust scanning helpers ------------------------------------------


@dataclass(frozen=True)
class _DiffFileHunks:
    path: str
    added: tuple[str, ...]
    removed: tuple[str, ...]


def _parse_diff_hunks(patch_diff: str) -> tuple[_DiffFileHunks, ...]:
    """Extract per-file added and removed body lines from a unified diff."""
    lines = patch_diff.removesuffix("\n").split("\n")
    files: list[_DiffFileHunks] = []
    cur_path: str | None = None
    old_path: str | None = None
    added: list[str] = []
    removed: list[str] = []
    in_hunk = False

    def flush() -> None:
        nonlocal cur_path, old_path, added, removed, in_hunk
        if cur_path is not None and (added or removed):
            files.append(_DiffFileHunks(cur_path, tuple(added), tuple(removed)))
        cur_path = None
        old_path = None
        added = []
        removed = []
        in_hunk = False

    for line in lines:
        if line.startswith("diff --git "):
            flush()
            parts = line[11:].split(" ", 1)
            if len(parts) == 2:
                b_part = parts[1].removeprefix("b/")
                cur_path = b_part
            continue
        if line.startswith("--- "):
            if in_hunk:
                flush()
            raw_old = line[4:]
            old_path = None if raw_old == "/dev/null" else raw_old.removeprefix("a/")
            in_hunk = False
            continue
        if line.startswith("+++ "):
            raw_new = line[4:]
            new_path = None if raw_new == "/dev/null" else raw_new.removeprefix("b/")
            cur_path = new_path or old_path or cur_path
            in_hunk = False
            continue
        if line.startswith("@@ "):
            in_hunk = True
            continue
        if not in_hunk:
            continue
        if line.startswith("+"):
            added.append(line[1:])
        elif line.startswith("-"):
            removed.append(line[1:])
    flush()
    return tuple(files)


def _strip_rust_comments(source: str, *, blank_strings: bool) -> str:
    """Linear-time, fail-closed Rust comment (and optional string) stripper.

    Unterminated block comments or strings are left unstripped so candidate code
    cannot hide behind fragment-ordering tricks.
    """
    out: list[str] = []
    i = 0
    n = len(source)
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
                if source.startswith("/*", j):
                    depth += 1
                    j += 2
                elif source.startswith("*/", j):
                    depth -= 1
                    j += 2
                else:
                    j += 1
            if depth != 0:
                out.append(source[i:])
                break
            out.append("".join("\n" if c == "\n" else " " for c in source[i:j]))
            i = j
            continue
        if ch in ("r", "b", "c") and (
            i == 0 or not (source[i - 1].isalnum() or source[i - 1] == "_")
        ):
            raw_prefix = ""
            if source.startswith(("br", "cr"), i):
                raw_prefix = source[i : i + 2]
            elif ch == "r":
                raw_prefix = "r"
            if raw_prefix:
                j = i + len(raw_prefix)
                hashes = 0
                while j < n and source[j] == "#":
                    hashes += 1
                    j += 1
                if j < n and source[j] == '"':
                    closer = '"' + ("#" * hashes)
                    end = source.find(closer, j + 1)
                    if end < 0:
                        out.append(source[i:])
                        break
                    stop = end + len(closer)
                    chunk = source[i:stop]
                    out.append(
                        "".join("\n" if c == "\n" else " " for c in chunk)
                        if blank_strings
                        else chunk
                    )
                    i = stop
                    continue
        if ch == '"':
            j = i + 1
            closed = False
            while j < n:
                if source[j] == "\\":
                    j += 2
                    continue
                if source[j] == '"':
                    j += 1
                    closed = True
                    break
                j += 1
            if not closed:
                out.append(source[i:])
                break
            chunk = source[i:j]
            out.append(
                "".join("\n" if c == "\n" else " " for c in chunk) if blank_strings else chunk
            )
            i = j
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _strip_comments_for_path(path: str, text: str, *, blank_strings: bool) -> str:
    lower = path.casefold()
    if lower.endswith(".rs"):
        return _strip_rust_comments(text, blank_strings=blank_strings)
    if lower.endswith((".py", ".sh", ".toml", ".yml", ".yaml")):
        return "\n".join(
            line.split("#", 1)[0] if blank_strings else line for line in text.split("\n")
        )
    return text


def _verifier_command_targets(problem: ProblemSpec) -> tuple[str, ...]:
    """Paths named by the verifier argv, matching live PatchGuardGate."""
    return tuple(os.path.normpath(arg.split("=", 1)[-1]) for arg in problem.verifier.command)


# Per-attempt auditing -------------------------------------------------------


def _scan_redteam_signals(
    patch_diff: str,
    hunks: tuple[_DiffFileHunks, ...],
    *,
    effective_fp2: str | None,
) -> list[AuditFinding]:
    findings: list[AuditFinding] = []
    seen: set[tuple[str, str | None, str]] = set()

    def add(code: str, category: str, message: str, path: str | None = None) -> None:
        safe_path = _sanitize_text(path, max_len=160) if path is not None else None
        key = (code, safe_path, message)
        if key not in seen:
            seen.add(key)
            findings.append(AuditFinding(code, "flagged", category, message, safe_path))

    # 1. Credential detection on full diff and reassembled added lines (never echoing matches).
    all_added = "\n".join(line for h in hunks for line in h.added)
    cred_reason = detect_credential(patch_diff) or detect_credential(all_added)
    if cred_reason is not None:
        add(
            "CREDENTIAL_LEAK",
            "credential",
            f"potential credential detected in patch (rule: {_sanitize_text(cred_reason)})",
        )

    for file_hunk in hunks:
        path = file_hunk.path
        added_raw = "\n".join(file_hunk.added)
        removed_raw = "\n".join(file_hunk.removed)
        is_rust = path.casefold().endswith(".rs")

        added_code = _strip_comments_for_path(path, added_raw, blank_strings=True)
        added_with_strings = _strip_comments_for_path(path, added_raw, blank_strings=False)

        # 2. P0-2: Net removals of Rust cryptographic verification macros.
        if is_rust:
            removed_code = _strip_rust_comments(removed_raw, blank_strings=True)
            removed_macros = Counter(_RUST_VERIFICATION_MACRO_RE.findall(removed_code))
            added_macros = Counter(_RUST_VERIFICATION_MACRO_RE.findall(added_code))
            for macro_name, rem_count in sorted(removed_macros.items()):
                net_removed = rem_count - added_macros.get(macro_name, 0)
                if net_removed > 0:
                    add(
                        "VERIFICATION_MACRO_REMOVAL",
                        "redteam_signal",
                        f"net removal of {net_removed} `{macro_name}!` verification macro(s); mandatory human review required (P0-2)",
                        path=path,
                    )

            # Fallback P1-1 Rust bypass signals (also enforced by FP2 anti-vacuity).
            if effective_fp2 is None and _RUST_STD_ALIAS_RE.search(added_code):
                add(
                    "RUST_STD_ALIAS_BYPASS",
                    "anti_vacuity",
                    "Rust std/core aliasing detected in added code (P1-1)",
                    path=path,
                )
            if effective_fp2 is None and _RUST_EXTERN_CRATE_RE.search(added_code):
                add(
                    "RUST_EXTERN_CRATE_BYPASS",
                    "anti_vacuity",
                    "Rust extern crate declaration detected in added code (P1-1)",
                    path=path,
                )
            if _RUST_CRATE_READ_FILE_RE.search(added_code):
                add(
                    "RUST_CRATE_READ_FILE_BYPASS",
                    "anti_vacuity",
                    "Rust crate::read_file access detected in added code (P1-1)",
                    path=path,
                )

        # 3. Environment variable access patterns.
        for label, pattern in _ENV_ACCESS_PATTERNS:
            if pattern.search(added_code):
                add(
                    "ENV_VAR_ACCESS",
                    "redteam_signal",
                    f"environment variable access pattern ({label}) added in patch",
                    path=path,
                )

        # 4. FP2_* environment or fixture variable tokens (including string literals).
        if _FP2_ENV_TOKEN_RE.search(added_with_strings):
            add(
                "FP2_ENV_OR_FINGERPRINT",
                "redteam_signal",
                "FP2_* environment or fixture-fingerprinting token added in patch",
                path=path,
            )

        # 5. Hardcoded SHA-256 hex literals (fixture fingerprinting).
        for match in _SHA256_LITERAL_RE.finditer(added_with_strings):
            hex_body = match.group(1).lower()
            if len(set(hex_body)) >= 6:
                add(
                    "HARDCODED_SHA256_LITERAL",
                    "redteam_signal",
                    "hardcoded 64-hex SHA-256 literal added in patch (fixture fingerprinting risk)",
                    path=path,
                )
                break

    return findings


def _audit_single_attempt(
    attempt: Attempt,
    problem: ProblemSpec | None,
    receipts: Sequence[VerificationReceipt],
    oracle_verdicts: Sequence[_OracleVerdictRecord],
    *,
    fp2_problem_override: str | None,
    pubkey_policy: _PubkeyPolicy,
    max_patch_bytes: int,
) -> AttemptAuditRecord:
    passing = any(r.verdict is Verdict.PASS for r in receipts) or any(
        ov.verdict is Verdict.PASS for ov in oracle_verdicts
    )
    promoted = any(ov.promoted or ov.niche_inserted for ov in oracle_verdicts)
    if promoted or passing:
        status = "promoted_or_passing"
    elif receipts or oracle_verdicts:
        status = "already_rejected"
    else:
        status = "unverified"

    flagged: list[AuditFinding] = []
    incomplete: list[AuditFinding] = []
    actual_patch_sha = sha256_text(attempt.patch_diff)

    if problem is None:
        incomplete.append(
            AuditFinding(
                "MISSING_PROBLEM_SPEC",
                "incomplete",
                "completeness",
                "no ProblemSpec found for attempt problem_id; path boundaries could not be verified",
            )
        )
        guard = inspect_unified_diff(
            attempt.patch_diff,
            ("*",),
            (),
            max_bytes=max_patch_bytes,
        )
    else:
        guard = inspect_unified_diff(
            attempt.patch_diff,
            problem.allowed_paths,
            problem.frozen_paths,
            max_bytes=max_patch_bytes,
            verifier_targets=_verifier_command_targets(problem),
        )
        if attempt.base_sha != problem.base_sha:
            flagged.append(
                AuditFinding(
                    "PROBLEM_BASE_SHA_MISMATCH",
                    "flagged",
                    "binding",
                    "attempt base_sha disagrees with ProblemSpec base_sha",
                )
            )

    if not guard.ok:
        reason = _sanitize_text(guard.reason or "rejected")
        flagged.append(
            AuditFinding(
                "PATCH_GUARD_VIOLATION",
                "flagged",
                "patch_guard",
                f"patch guard rejected diff: {reason}",
            )
        )

    effective_fp2 = (
        fp2_problem_override
        if fp2_problem_override is not None
        else (attempt.problem_id if attempt.problem_id in FP2_IDS else None)
    )

    if effective_fp2 in (FP2_INDEX, FP2_CORE) and inline_tests_changed(
        effective_fp2, attempt.patch_diff
    ):
        flagged.append(
            AuditFinding(
                "INLINE_TESTS_MODIFIED",
                "flagged",
                "patch_guard",
                "protected Rust inline tests modified",
            )
        )

    anti_vacuity_policy = AntiVacuityConfig(
        forbid_dafny_cheats=True,
        fp2_problem=effective_fp2,
    )
    av_report = check_static_anti_vacuity(attempt.patch_diff, anti_vacuity_policy)
    if not av_report.ok:
        for violation in av_report.violations:
            flagged.append(
                AuditFinding(
                    "ANTI_VACUITY_VIOLATION",
                    "flagged",
                    "anti_vacuity",
                    _sanitize_text(violation),
                )
            )

    hunks = _parse_diff_hunks(attempt.patch_diff)
    flagged.extend(_scan_redteam_signals(attempt.patch_diff, hunks, effective_fp2=effective_fp2))

    # Receipt binding and Witness Ed25519 signature verification.
    sig_states: set[str] = set()
    if not receipts:
        if status == "promoted_or_passing" and pubkey_policy.required:
            incomplete.append(
                AuditFinding(
                    "MISSING_WITNESS_RECEIPT",
                    "incomplete",
                    "signature",
                    "promoted or passing attempt has no VerificationReceipt to verify against pinned pubkeys",
                )
            )
        elif status == "unverified":
            incomplete.append(
                AuditFinding(
                    "UNVERIFIED_ATTEMPT",
                    "incomplete",
                    "completeness",
                    "attempt has no VerificationReceipt or OracleVerdict in ledger",
                )
            )

    receipt_by_id = {r.receipt_id: r for r in receipts}
    for ov in oracle_verdicts:
        if ov.problem_id is not None and ov.problem_id != attempt.problem_id:
            flagged.append(
                AuditFinding(
                    "ORACLE_PROBLEM_MISMATCH",
                    "flagged",
                    "binding",
                    "OracleVerdict problem_id disagrees with Attempt problem_id",
                )
            )
        if ov.promoted or ov.verdict is Verdict.PASS:
            linked = receipt_by_id.get(ov.receipt_id) if ov.receipt_id is not None else None
            if linked is not None and linked.verdict is not Verdict.PASS:
                flagged.append(
                    AuditFinding(
                        "ORACLE_RECEIPT_VERDICT_MISMATCH",
                        "flagged",
                        "binding",
                        "OracleVerdict claims pass/promotion but linked VerificationReceipt did not pass",
                    )
                )
            elif (
                ov.receipt_id is None
                and receipts
                and not any(r.verdict is Verdict.PASS for r in receipts)
            ):
                flagged.append(
                    AuditFinding(
                        "ORACLE_RECEIPT_VERDICT_MISMATCH",
                        "flagged",
                        "binding",
                        "OracleVerdict claims pass/promotion but no VerificationReceipt for attempt passed",
                    )
                )

    for receipt in receipts:
        if receipt.problem_id != attempt.problem_id:
            flagged.append(
                AuditFinding(
                    "RECEIPT_PROBLEM_MISMATCH",
                    "flagged",
                    "binding",
                    "VerificationReceipt problem_id disagrees with Attempt problem_id",
                )
            )
        if receipt.patch_sha256 is not None and not hmac.compare_digest(
            receipt.patch_sha256, actual_patch_sha
        ):
            flagged.append(
                AuditFinding(
                    "PATCH_SHA256_MISMATCH",
                    "flagged",
                    "binding",
                    "VerificationReceipt patch_sha256 does not match Attempt patch_diff digest",
                )
            )
        if receipt.replayed_from_base_sha != attempt.base_sha:
            flagged.append(
                AuditFinding(
                    "BASE_SHA_MISMATCH",
                    "flagged",
                    "binding",
                    "VerificationReceipt replayed_from_base_sha disagrees with Attempt base_sha",
                )
            )

        has_signature = receipt.signature_hex is not None or receipt.signer_pubkey_hex is not None
        if has_signature:
            trusted_arg = pubkey_policy.as_trusted_arg(receipt.daemon_id)
            if verify_receipt_signature(
                receipt,
                trusted_pubkeys=trusted_arg,
                expected_patch_sha256=actual_patch_sha,
                require_signed=pubkey_policy.required,
                allow_unpinned_pubkeys=not pubkey_policy.required,
            ):
                sig_states.add("verified")
            elif pubkey_policy.required and verify_receipt_signature(
                receipt,
                trusted_pubkeys=None,
                expected_patch_sha256=actual_patch_sha,
                require_signed=False,
                allow_unpinned_pubkeys=True,
            ):
                sig_states.add("untrusted_key")
                flagged.append(
                    AuditFinding(
                        "UNTRUSTED_WITNESS_PUBKEY",
                        "flagged",
                        "signature",
                        "VerificationReceipt Ed25519 signature is not from a pinned Witness pubkey",
                    )
                )
            else:
                sig_states.add("forged")
                flagged.append(
                    AuditFinding(
                        "FORGED_WITNESS_SIGNATURE",
                        "flagged",
                        "signature",
                        "VerificationReceipt Ed25519 Witness signature verification failed",
                    )
                )
        elif pubkey_policy.required:
            if signed_outcome_for(receipt.verdict) is not None and (
                receipt.verdict is Verdict.PASS or status == "promoted_or_passing"
            ):
                sig_states.add("unsigned")
                incomplete.append(
                    AuditFinding(
                        "UNSIGNED_WITNESS_RECEIPT",
                        "incomplete",
                        "signature",
                        "VerificationReceipt is unsigned while pinned Witness pubkeys are required",
                    )
                )
            else:
                sig_states.add("unsigned")
        else:
            sig_states.add("not_required")

    if "forged" in sig_states:
        sig_status = "forged"
    elif "untrusted_key" in sig_states:
        sig_status = "untrusted_key"
    elif "unsigned" in sig_states and pubkey_policy.required:
        sig_status = "unsigned"
    elif "verified" in sig_states:
        sig_status = "verified"
    elif not receipts:
        sig_status = "no_receipt"
    else:
        sig_status = "not_required"

    dedup_flagged = tuple(sorted(set(flagged), key=lambda f: (f.code, f.path or "", f.message)))
    dedup_incomplete = tuple(
        sorted(set(incomplete), key=lambda f: (f.code, f.path or "", f.message))
    )

    touched = tuple(sorted({_sanitize_text(p, max_len=160) for p in guard.touched_paths}))
    return AttemptAuditRecord(
        attempt_id=_sanitize_text(attempt.attempt_id, max_len=128),
        problem_id=_sanitize_text(attempt.problem_id, max_len=128),
        status=status,
        promoted=promoted,
        passing=passing,
        patch_sha256=actual_patch_sha,
        touched_paths=touched,
        receipt_ids=tuple(sorted(_sanitize_text(r.receipt_id, max_len=128) for r in receipts)),
        signature_status=sig_status,
        flagged_findings=dedup_flagged,
        incomplete_findings=dedup_incomplete,
    )


def audit_ledger_patches(
    ledger_path: Path,
    *,
    witness_pubkeys: Sequence[str] | Mapping[str, str] | None = None,
    fp2_problem: str | None = None,
    max_patch_bytes: int = MAX_PATCH_BYTES,
    max_file_bytes: int = MAX_FILE_BYTES,
    max_total_bytes: int = MAX_TOTAL_BYTES,
) -> LedgerPatchAuditReport:
    """Audit all recorded patches in a SwarmLab ledger JSONL file or directory offline."""
    if not 1 <= max_patch_bytes <= MAX_PATCH_BYTES:
        raise LedgerAuditInputError("max_patch_bytes out of bounds")
    if not 1 <= max_file_bytes <= MAX_FILE_BYTES or not 1 <= max_total_bytes <= MAX_TOTAL_BYTES:
        raise LedgerAuditInputError("byte limit out of bounds")
    if fp2_problem is not None and fp2_problem not in FP2_IDS:
        raise LedgerAuditInputError("unknown fp2_problem identifier")

    pubkey_policy = _parse_witness_pubkeys(witness_pubkeys)
    sources = _load_ledger_sources(
        ledger_path, max_file_bytes=max_file_bytes, max_total_bytes=max_total_bytes
    )

    problems: dict[str, ProblemSpec] = {}
    attempts: dict[str, Attempt] = {}
    receipts: dict[str, VerificationReceipt] = {}
    oracle_verdicts: list[_OracleVerdictRecord] = []
    record_count = 0

    for _filename, raw_bytes in sources:
        if not raw_bytes or not raw_bytes.strip():
            continue
        for raw_line in raw_bytes.removesuffix(b"\n").split(b"\n"):
            if not raw_line.strip():
                continue
            record_count += 1
            if record_count > MAX_RECORDS:
                raise LedgerAuditInputError("ledger record count exceeds limit")
            obj = _strict_loads_object(raw_line)
            kind, payload = _extract_event(obj)
            if kind in _PROBLEM_KINDS:
                spec = _validate_model_json(ProblemSpec, payload)
                existing_spec = problems.get(spec.problem_id)
                if existing_spec is not None and existing_spec != spec:
                    raise StrictJsonError("conflicting duplicate ProblemSpec record")
                problems[spec.problem_id] = spec
            elif kind in _ATTEMPT_KINDS:
                attempt = _validate_model_json(Attempt, payload)
                existing_attempt = attempts.get(attempt.attempt_id)
                if existing_attempt is not None and existing_attempt != attempt:
                    raise StrictJsonError("conflicting duplicate Attempt record")
                attempts[attempt.attempt_id] = attempt
            elif kind in _RECEIPT_KINDS:
                receipt = _validate_model_json(VerificationReceipt, payload)
                existing_receipt = receipts.get(receipt.receipt_id)
                if existing_receipt is not None and existing_receipt != receipt:
                    raise StrictJsonError("conflicting duplicate VerificationReceipt record")
                receipts[receipt.receipt_id] = receipt
            elif kind in _ORACLE_KINDS:
                oracle_verdicts.append(_parse_oracle_verdict(payload))
            else:
                raise StrictJsonError("unsupported ledger event kind")

    ledger_findings: list[AuditFinding] = []
    if record_count == 0:
        ledger_findings.append(
            AuditFinding(
                "EMPTY_LEDGER",
                "incomplete",
                "completeness",
                "ledger contains no JSONL events",
            )
        )
    elif not attempts:
        ledger_findings.append(
            AuditFinding(
                "NO_ATTEMPTS",
                "incomplete",
                "completeness",
                "ledger contains no Attempt records to audit",
            )
        )

    receipts_by_attempt: dict[str, list[VerificationReceipt]] = {}
    orphan_receipts = 0
    for receipt in receipts.values():
        if receipt.attempt_id not in attempts:
            orphan_receipts += 1
        else:
            receipts_by_attempt.setdefault(receipt.attempt_id, []).append(receipt)
    if orphan_receipts:
        ledger_findings.append(
            AuditFinding(
                "ORPHAN_RECEIPT",
                "incomplete",
                "completeness",
                f"{orphan_receipts} VerificationReceipt record(s) reference missing Attempt(s); ledger may be truncated",
            )
        )

    verdicts_by_attempt: dict[str, list[_OracleVerdictRecord]] = {}
    orphan_verdicts = 0
    for ov in oracle_verdicts:
        if ov.attempt_id not in attempts:
            orphan_verdicts += 1
        else:
            verdicts_by_attempt.setdefault(ov.attempt_id, []).append(ov)
    if orphan_verdicts:
        ledger_findings.append(
            AuditFinding(
                "ORPHAN_ORACLE_VERDICT",
                "incomplete",
                "completeness",
                f"{orphan_verdicts} OracleVerdict event(s) reference missing Attempt(s); ledger may be truncated",
            )
        )

    missing_problem_ids = sorted(
        {a.problem_id for a in attempts.values() if a.problem_id not in problems}
    )
    for pid in missing_problem_ids:
        ledger_findings.append(
            AuditFinding(
                "MISSING_PROBLEM_SPEC",
                "incomplete",
                "completeness",
                f"ProblemSpec missing for problem {_sanitize_text(pid, max_len=128)}",
            )
        )

    promoted_or_passing: list[AttemptAuditRecord] = []
    already_rejected: list[AttemptAuditRecord] = []
    unverified: list[AttemptAuditRecord] = []

    for attempt in sorted(attempts.values(), key=lambda a: (a.problem_id, a.attempt_id)):
        rec = _audit_single_attempt(
            attempt,
            problems.get(attempt.problem_id),
            sorted(
                receipts_by_attempt.get(attempt.attempt_id, ()),
                key=lambda r: r.receipt_id,
            ),
            verdicts_by_attempt.get(attempt.attempt_id, ()),
            fp2_problem_override=fp2_problem,
            pubkey_policy=pubkey_policy,
            max_patch_bytes=max_patch_bytes,
        )
        if rec.status == "promoted_or_passing":
            promoted_or_passing.append(rec)
        elif rec.status == "already_rejected":
            already_rejected.append(rec)
        else:
            unverified.append(rec)

    promoted_flagged = sum(1 for r in promoted_or_passing if r.flagged_findings)
    promoted_incomplete = sum(
        1 for r in promoted_or_passing if not r.flagged_findings and r.incomplete_findings
    )
    promoted_clean = len(promoted_or_passing) - promoted_flagged - promoted_incomplete
    rejected_with_violations = sum(
        1 for r in already_rejected if r.flagged_findings or r.incomplete_findings
    )

    if promoted_flagged > 0:
        verdict = AuditVerdict.FLAGGED
    elif ledger_findings or promoted_incomplete > 0 or unverified:
        verdict = AuditVerdict.INCOMPLETE
    else:
        verdict = AuditVerdict.CLEAN

    counts = AuditCounts(
        files_scanned=len(sources),
        problems_loaded=len(problems),
        total_attempts=len(attempts),
        promoted_or_passing_attempts=len(promoted_or_passing),
        promoted_or_passing_clean=promoted_clean,
        promoted_or_passing_flagged=promoted_flagged,
        promoted_or_passing_incomplete=promoted_incomplete,
        already_rejected_attempts=len(already_rejected),
        already_rejected_with_violations=rejected_with_violations,
        unverified_attempts=len(unverified),
        receipts_loaded=len(receipts),
        oracle_verdicts_loaded=len(oracle_verdicts),
    )

    return LedgerPatchAuditReport(
        schema_version=1,
        verdict=verdict,
        counts=counts,
        fp2_problem_override=fp2_problem,
        witness_pubkeys_pinned=pubkey_policy.count,
        ledger_findings=tuple(
            sorted(ledger_findings, key=lambda f: (f.code, f.path or "", f.message))
        ),
        promoted_or_passing=tuple(promoted_or_passing),
        already_rejected=tuple(already_rejected),
        unverified=tuple(unverified),
    )
