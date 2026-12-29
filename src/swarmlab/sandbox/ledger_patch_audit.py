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
import io
import json
import math
import os
import re
import shlex
import stat
import tempfile
import tokenize
from collections import Counter
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import cast

from pydantic import BaseModel

from swarmlab.contracts._telemetry_text import TelemetryScrubError, scrub_telemetry_text
from swarmlab.contracts.atomic import atomic_place_new
from swarmlab.contracts.fp2 import FP2_CORE, FP2_IDS, FP2_INDEX
from swarmlab.contracts.hashing import sha256_text
from swarmlab.contracts.ledger import attempt_id_matches_content, receipt_id_matches_content
from swarmlab.contracts.models import (
    Attempt,
    ProblemSpec,
    Verdict,
    VerificationReceipt,
    normalize_host_name,
    receipt_evidence_supported,
    signed_outcome_for,
    verify_receipt_signature,
)
from swarmlab.contracts.secret_guard import REDACTED_TAG_RE, detect_credential
from swarmlab.sandbox.anti_vacuity import (
    _RUST_PUNCT,  # pyright: ignore[reportPrivateUsage]
    _RUST_RAW_FORBIDDEN,  # pyright: ignore[reportPrivateUsage]
    _RUST_RAW_LIFETIME_FORBIDDEN,  # pyright: ignore[reportPrivateUsage]
    _RUST_WS,  # pyright: ignore[reportPrivateUsage]
    AntiVacuityConfig,
    _consume_rust_ident,  # pyright: ignore[reportPrivateUsage]
    _consume_rust_suffix,  # pyright: ignore[reportPrivateUsage]
    _has_bare_cr,  # pyright: ignore[reportPrivateUsage]
    _is_rust_block_doc_comment,  # pyright: ignore[reportPrivateUsage]
    _is_rust_id_start,  # pyright: ignore[reportPrivateUsage]
    _is_rust_line_doc_comment,  # pyright: ignore[reportPrivateUsage]
    _masked_delta,  # pyright: ignore[reportPrivateUsage]
    _rust_char_end,  # pyright: ignore[reportPrivateUsage]
    _rust_number_end,  # pyright: ignore[reportPrivateUsage]
    _rust_string_end,  # pyright: ignore[reportPrivateUsage]
    _scan_rust,  # pyright: ignore[reportPrivateUsage]
    check_static_anti_vacuity,
    inline_tests_changed,
)
from swarmlab.sandbox.patch_guard import (
    PatchGuardViolation,
    inspect_unified_diff,
    parse_hunk_header,
)

__all__ = [
    "AUDIT_SCOPE_OFFLINE_DIFF_ONLY",
    "DEFAULT_AUDIT_LIMITATIONS",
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

AUDIT_SCOPE_OFFLINE_DIFF_ONLY = "offline_diff_only"
DEFAULT_AUDIT_LIMITATIONS: tuple[str, ...] = (
    "Offline diff-only replay inspects unified diff hunks and ledger records without "
    "live mirror-backed post-patch file reconstruction (unlike live PatchGuardGate "
    "full-file FP2 Rust verification).",
    "Without base file contents, diff-only Rust auditing relies on unchanged hashed "
    'raw-string (`r#"..."#` / `br#"..."#` / `cr#"..."#`) enclosures in hunk context '
    "to avoid false-positive inverted-quote scans on edits strictly inside raw strings; "
    'a spoofed unchanged `r#"` enclosure in diff context could therefore produce a false CLEAN.',
)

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
_RUST_MACRO_OPENERS: dict[str, str] = {"(": ")", "[": "]", "{": "}"}
_RUST_NORM_TOKEN_RE = re.compile(r"::|==|!=|<=|>=|&&|\|\||->|=>|\w+|\S")
_RUST_USE_DECL_RE = re.compile(r"\buse\b[^;]*(?:;|$)")
_RUST_USE_TOKEN_RE = re.compile(r"::|\w+|\S")
_RUST_EXTERN_CRATE_RE = re.compile(r"\bextern\s+crate\b")
_RUST_CRATE_READ_FILE_RE = re.compile(r"\bcrate\s*::\s*read_file\b")
_RUST_RAW_CLOSER_RE = re.compile(r'"(#+)')
_PYTHON_ALT_DOCSTRING_DELIMS: tuple[str, ...] = ('"""', "'''")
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
    audit_scope: str = AUDIT_SCOPE_OFFLINE_DIFF_ONLY
    limitations: tuple[str, ...] = DEFAULT_AUDIT_LIMITATIONS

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
            (
                "Offline diff-only static and cryptographic audit. "
                "Does not perform live mirror-backed post-patch file reconstruction "
                "(unlike live PatchGuardGate for FP2 Rust). "
                "Raw patch text and secrets are never echoed."
            ),
            "",
            "## Summary",
            f"- Verdict: `{self.verdict.value}` (exit code `{self.exit_code}`)",
            f"- Audit scope: `{_md_inline(self.audit_scope)}`",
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
            lines.append(
                f"- Additive FP2 problem policy: `{_md_inline(self.fp2_problem_override)}`"
            )
        if self.limitations:
            lines.extend(["", "## Scope and Limitations"])
            for note in self.limitations:
                lines.append(f"- {_md_inline(note)}")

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
    try:
        scrubbed, _ = scrub_telemetry_text(cleaned)
    except TelemetryScrubError:
        return "[REDACTED_CREDENTIAL]"
    scrubbed = REDACTED_TAG_RE.sub("[REDACTED_CREDENTIAL]", scrubbed)
    if detect_credential(scrubbed) is not None:
        return "[REDACTED_CREDENTIAL]"
    if len(scrubbed) > max_len:
        scrubbed = scrubbed[: max_len - 3] + "..."
    return scrubbed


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

    @property
    def is_promoting(self) -> bool:
        return self.promoted or self.niche_inserted

    @property
    def has_decision(self) -> bool:
        return self.verdict is not None or self.promoted or self.niche_inserted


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
        if daemon_id is not None and normalize_host_name(daemon_id) in self.pinned_by_daemon:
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
            daemon = normalize_host_name(raw_daemon)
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
            daemon = normalize_host_name(raw_daemon)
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
class _DiffHunk:
    before_lines: tuple[str, ...]
    after_lines: tuple[str, ...]
    added: tuple[str, ...]
    removed: tuple[str, ...]
    ops: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class _DiffFileHunks:
    path: str
    hunks: tuple[_DiffHunk, ...]
    added: tuple[str, ...]
    removed: tuple[str, ...]


def _parse_diff_hunks(patch_diff: str) -> tuple[_DiffFileHunks, ...]:
    """Extract per-file hunks strictly by ``@@ -a,b +c,d @@`` old/new line counts.

    Never treats ``+++ `` or ``--- `` lines inside a hunk body as new file headers.
    Reconstructs BEFORE-hunk (context + removed) and AFTER-hunk (context + added)
    views per hunk so lexical context is preserved.
    """
    lines = patch_diff.removesuffix("\n").split("\n")
    files: list[_DiffFileHunks] = []
    cur_path: str | None = None
    old_path: str | None = None
    file_hunks: list[_DiffHunk] = []
    file_added: list[str] = []
    file_removed: list[str] = []

    def flush() -> None:
        nonlocal cur_path, old_path, file_hunks, file_added, file_removed
        if cur_path is not None and (file_hunks or file_added or file_removed):
            files.append(
                _DiffFileHunks(
                    cur_path,
                    tuple(file_hunks),
                    tuple(file_added),
                    tuple(file_removed),
                )
            )
        cur_path = None
        old_path = None
        file_hunks = []
        file_added = []
        file_removed = []

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if line.startswith("diff --git "):
            flush()
            parts = line[11:].split(" ", 1)
            if len(parts) == 2:
                cur_path = parts[1].removeprefix("b/")
            i += 1
            continue
        if line.startswith("--- "):
            if file_hunks:
                flush()
            raw_old = line[4:]
            old_path = None if raw_old == "/dev/null" else raw_old.removeprefix("a/")
            i += 1
            continue
        if line.startswith("+++ "):
            raw_new = line[4:]
            new_path = None if raw_new == "/dev/null" else raw_new.removeprefix("b/")
            cur_path = new_path or old_path or cur_path
            i += 1
            continue
        if line.startswith("@@ "):
            try:
                _, left, _, right = parse_hunk_header(line)
            except PatchGuardViolation:
                i += 1
                continue
            i += 1
            before_lines: list[str] = []
            after_lines: list[str] = []
            hunk_added: list[str] = []
            hunk_removed: list[str] = []
            hunk_ops: list[tuple[str, str]] = []
            while (left > 0 or right > 0) and i < n:
                body_line = lines[i]
                i += 1
                if body_line == r"\ No newline at end of file":
                    continue
                if body_line.startswith(" "):
                    body = body_line[1:]
                    before_lines.append(body)
                    after_lines.append(body)
                    hunk_ops.append((" ", body))
                    left -= 1
                    right -= 1
                elif body_line.startswith("+"):
                    body = body_line[1:]
                    after_lines.append(body)
                    hunk_added.append(body)
                    hunk_ops.append(("+", body))
                    right -= 1
                elif body_line.startswith("-"):
                    body = body_line[1:]
                    before_lines.append(body)
                    hunk_removed.append(body)
                    hunk_ops.append(("-", body))
                    left -= 1
                elif body_line == "" and left > 0 and right > 0:
                    before_lines.append("")
                    after_lines.append("")
                    hunk_ops.append((" ", ""))
                    left -= 1
                    right -= 1
                else:
                    i -= 1
                    break
                if i < n and lines[i] == r"\ No newline at end of file":
                    i += 1
            if hunk_added or hunk_removed or before_lines or after_lines:
                file_hunks.append(
                    _DiffHunk(
                        before_lines=tuple(before_lines),
                        after_lines=tuple(after_lines),
                        added=tuple(hunk_added),
                        removed=tuple(hunk_removed),
                        ops=tuple(hunk_ops),
                    )
                )
                file_added.extend(hunk_added)
                file_removed.extend(hunk_removed)
            continue
        i += 1
    flush()
    return tuple(files)


def _rust_literal_span_end(src: str, start: int) -> tuple[int, bool] | None:
    """Return ``(end_idx, is_hashed_raw_string)`` for a Rust literal starting at ``start``."""
    n = len(src)
    if start >= n:
        return None
    i = start
    raw = False
    if src.startswith(("br", "cr"), i) and i + 2 < n and src[i + 2] in ('"', "#"):
        raw = True
        i += 2
    elif src[i] == "r" and i + 1 < n and src[i + 1] in ('"', "#"):
        raw = True
        i += 1
    elif (src[i] in ("b", "c") and i + 1 < n and src[i + 1] == '"') or (
        src[i] == "b" and i + 1 < n and src[i + 1] == "'"
    ):
        i += 1

    if raw:
        hashes = 0
        while i < n and src[i] == "#":
            hashes += 1
            i += 1
        if i >= n or src[i] != '"':
            return None
        closer = '"' + ("#" * hashes)
        close_pos = src.find(closer, i + 1)
        if close_pos < 0:
            return None
        return close_pos + len(closer), hashes > 0

    if i < n and src[i] in ('"', "'"):
        quote = src[i]
        j = i + 1
        while j < n:
            ch = src[j]
            if ch == "\\":
                j += 2
                continue
            if ch == quote:
                return j + 1, False
            j += 1
    return None


def _normalize_macro_args(code_slice: str, lit_slice: str) -> str:
    """Normalize whitespace in Rust macro arguments while preserving literal spans verbatim."""
    tokens: list[str] = []
    i = 0
    n = len(code_slice)
    while i < n:
        if code_slice[i].isspace():
            if not lit_slice[i].isspace():
                lit_span = _rust_literal_span_end(lit_slice, i)
                if lit_span is not None:
                    end, _ = lit_span
                    while end < n and code_slice[end].isspace() and not lit_slice[end].isspace():
                        end += 1
                    if all(ch.isspace() for ch in code_slice[i:end]):
                        tokens.append(lit_slice[i:end])
                        i = end
                        continue
                j = i
                while j < n and code_slice[j].isspace() and not lit_slice[j].isspace():
                    j += 1
                tokens.append(lit_slice[i:j])
                i = j
            else:
                i += 1
            continue
        match = _RUST_NORM_TOKEN_RE.match(code_slice, i)
        if match is not None:
            tokens.append(match.group(0))
            i = match.end()
        else:
            tokens.append(code_slice[i])
            i += 1
    while tokens and tokens[-1] == ",":
        tokens.pop()
    return " ".join(tokens)


def _extract_rust_macro_calls(code: str, literals: str) -> list[tuple[str, str]]:
    """Extract ``(macro_name, normalized_args)`` for Rust verification macro calls."""
    calls: list[tuple[str, str]] = []
    n = len(code)
    for match in _RUST_VERIFICATION_MACRO_RE.finditer(code):
        macro_name = match.group(1)
        pos = match.end()
        while pos < n and code[pos].isspace():
            pos += 1
        if pos >= n or code[pos] not in _RUST_MACRO_OPENERS:
            calls.append((macro_name, ""))
            continue
        opener = code[pos]
        closer = _RUST_MACRO_OPENERS[opener]
        depth = 1
        j = pos + 1
        while j < n and depth > 0:
            ch = code[j]
            if ch == opener:
                depth += 1
            elif ch == closer:
                depth -= 1
            j += 1
        end = j - 1 if depth == 0 else n
        norm_args = _normalize_macro_args(code[pos + 1 : end], literals[pos + 1 : end])
        calls.append((macro_name, norm_args))
    return calls


def _count_rust_std_aliases(code: str) -> int:
    """Count ``std`` / ``core`` crate aliases in comment/string-masked Rust code.

    Catches direct aliases (``use std as s;``, ``use ::core as c;``) and braced
    self-aliases in any position (``use std::{fmt, self as s};``).
    """
    count = 0
    for decl in _RUST_USE_DECL_RE.finditer(code):
        tokens = _RUST_USE_TOKEN_RE.findall(decl.group(0))
        parents: list[str] = []
        parent = ""
        for token in tokens:
            if token == "{":
                parents.append(parent)
            elif token == "}":
                parent = parents.pop() if parents else ""
            elif token == ",":
                parent = parents[-1] if parents else ""
            elif token == "::" or (token == "self" and parent in ("std", "core")):
                continue
            elif token == "as" and parent in ("std", "core"):
                count += 1
                parent = ""
            elif token in ("std", "core") and parent in ("use", ""):
                parent = token
            else:
                parent = token
    return count


def _count_rust_use_env_imports(code: str) -> int:
    """Count ``std::env`` imports in comment/string-masked Rust ``use`` trees.

    Catches braced and aliased forms such as ``use std::{env as e};``,
    ``use std::{fmt, env as e};``, ``use std::env::{self as e, var};``, and
    ``use ::std::{fmt, env::{self as e, var}};``.
    """
    count = 0
    for decl in _RUST_USE_DECL_RE.finditer(code):
        tokens = _RUST_USE_TOKEN_RE.findall(decl.group(0))
        if tokens and tokens[0] == "use":
            tokens = tokens[1:]
        stack: list[list[str]] = []
        path: list[str] = []
        expect_alias = False
        for token in tokens:
            if token == ";":
                break
            if token == "{":
                stack.append(list(path))
                expect_alias = False
            elif token == "}":
                path = stack.pop() if stack else []
                expect_alias = False
            elif token == ",":
                path = list(stack[-1]) if stack else []
                expect_alias = False
            elif token == "::":
                continue
            elif token == "as":
                expect_alias = True
            elif expect_alias:
                expect_alias = False
            elif token == "self":
                continue
            else:
                path.append(token)
                if path == ["std", "env"]:
                    count += 1
    return count


def _mask_python_block(text: str) -> str:
    """Mask only ``tokenize.COMMENT`` tokens, keeping strings intact.

    Uses ``io.StringIO(text).readlines()`` so line indices match
    ``tokenize.generate_tokens(io.StringIO(text).readline)`` 1-to-1 even when
    lines contain form-feed (``\\x0c``) or Unicode line separators.
    """
    if not text:
        return text
    lines = io.StringIO(text).readlines()
    chars_per_line = [list(line) for line in lines]
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type != tokenize.COMMENT:
            continue
        (srow, scol), (erow, ecol) = tok.start, tok.end
        for row_idx in range(srow, erow + 1):
            if not 1 <= row_idx <= len(chars_per_line):
                continue
            row_chars = chars_per_line[row_idx - 1]
            c_start = scol if row_idx == srow else 0
            c_end = ecol if row_idx == erow else len(row_chars)
            for col in range(c_start, min(c_end, len(row_chars))):
                if row_chars[col] not in ("\n", "\r"):
                    row_chars[col] = " "
    return "".join("".join(row) for row in chars_per_line)


def _strip_python_line_comments(raw_line: str) -> str:
    """Strip only Python comments on a single line, failing closed on TokenError."""
    stripped_body = raw_line.lstrip(" \t\f")
    leading_ws = raw_line[: len(raw_line) - len(stripped_body)]
    if not stripped_body:
        return raw_line
    try:
        return leading_ws + _mask_python_block(stripped_body)
    except (tokenize.TokenError, IndentationError):
        return raw_line


def _strip_python_comments(text: str) -> str:
    """Strip Python comments with string-aware lexing while keeping strings intact.

    Falls back to per-line lexing when partial/dedented hunks raise TokenError or
    IndentationError, keeping any unlexable line verbatim (fail closed).
    """
    if not text:
        return text
    try:
        return _mask_python_block(text)
    except (tokenize.TokenError, IndentationError):
        pass
    return "\n".join(_strip_python_line_comments(raw_line) for raw_line in text.split("\n"))


def _dedent_shared_python_lines(
    before_lines: Sequence[str],
    after_lines: Sequence[str],
) -> tuple[str, str]:
    """Strip common leading space/tab indent shared across non-blank hunk lines."""
    indents: list[str] = []
    for line in (*before_lines, *after_lines):
        stripped = line.lstrip(" \t")
        if stripped:
            indents.append(line[: len(line) - len(stripped)])
    if not indents:
        return "\n".join(before_lines), "\n".join(after_lines)
    prefix = indents[0]
    for indent in indents[1:]:
        limit = min(len(prefix), len(indent))
        k = 0
        while k < limit and prefix[k] == indent[k]:
            k += 1
        prefix = prefix[:k]
        if not prefix:
            return "\n".join(before_lines), "\n".join(after_lines)
    plen = len(prefix)
    ded_before = "\n".join(
        line[plen:] if line.startswith(prefix) else line for line in before_lines
    )
    ded_after = "\n".join(line[plen:] if line.startswith(prefix) else line for line in after_lines)
    return ded_before, ded_after


def _mask_python_alt_entry(text: str, delim: str) -> tuple[str, bool]:
    """Scan Python ``text`` assuming hunk entry inside a ``delim`` triple-quoted string.

    Prepends ``delim`` (and appends a matching ``delim`` closer if EOF is unclosed),
    blanks comments and synthetic/multiline ``delim``-quoted docstring spans, and
    returns ``(unmasked_text, ok)`` containing only code/literals exposed outside
    the enclosing docstring.
    """
    if not text:
        return "", True
    candidates: tuple[tuple[str, bool], ...] = (
        (f"{delim}\n{text}", False),
        (f"{delim}\n{text}\n{delim}", True),
    )
    for wrapped, used_closer in candidates:
        lines = io.StringIO(wrapped).readlines()
        chars_per_line = [list(line) for line in lines]
        last_row = len(chars_per_line)
        try:
            tokens = list(tokenize.generate_tokens(io.StringIO(wrapped).readline))
        except (tokenize.TokenError, IndentationError):
            continue
        for tok in tokens:
            is_comment = tok.type == tokenize.COMMENT
            is_masked_string = False
            if tok.type == tokenize.STRING:
                (srow, scol), (erow, _ecol) = tok.start, tok.end
                is_synthetic_entry = srow == 1 and scol == 0
                is_synthetic_exit = used_closer and erow == last_row
                is_multiline_delim = srow < erow and tok.string.endswith(delim)
                is_masked_string = is_synthetic_entry or is_synthetic_exit or is_multiline_delim
            if not (is_comment or is_masked_string):
                continue
            (srow, scol), (erow, ecol) = tok.start, tok.end
            for row_idx in range(srow, erow + 1):
                if not 1 <= row_idx <= len(chars_per_line):
                    continue
                row_chars = chars_per_line[row_idx - 1]
                c_start = scol if row_idx == srow else 0
                c_end = ecol if row_idx == erow else len(row_chars)
                for col in range(c_start, min(c_end, len(row_chars))):
                    if row_chars[col] not in ("\n", "\r"):
                        row_chars[col] = " "
        body_rows = chars_per_line[1:-1] if used_closer else chars_per_line[1:]
        result = "".join("".join(row) for row in body_rows)
        if used_closer:
            result = result.removesuffix("\n")
        return result, True
    return "", False


def _strip_comments_for_path(path: str, text: str, *, blank_strings: bool) -> tuple[str, bool]:
    lower = path.casefold()
    if lower.endswith(".rs"):
        return _scan_rust(
            text,
            blank_strings=blank_strings,
            strip_raw_ident=True,
            allow_shebang=False,
        )
    if lower.endswith(".py"):
        return _strip_python_comments(text), True
    if lower.endswith((".sh", ".toml", ".yml", ".yaml")):
        stripped = "\n".join(
            line.split("#", 1)[0] if blank_strings else line for line in text.split("\n")
        )
        return stripped, True
    return text, True


def _rust_has_ambiguous_masked_edit(
    raw: str,
    code: str,
    lit: str,
    line_is_edited: Sequence[bool],
) -> bool:
    """Return True if any edited line lies in a multiline masked span that is
    not an unchanged hashed raw string (``r#"..."#`` / ``br#"..."#`` / ``cr#"..."#``).

    Symmetric quotes (``"..."``, ``b"..."``, ``c"..."``, ``r"..."``) and block
    comment openers (``/*``) can appear inside a string literal opened before
    the hunk, so any multiline symmetric string or ``/* ... */`` comment
    covering an edited line signals ambiguous starting lexical state.
    """
    if not any(line_is_edited):
        return False
    n = len(raw)
    i = 0
    cur_line = 0
    while i < n:
        if (
            raw[i] == "/"
            and i + 1 < n
            and raw[i + 1] == "*"
            and lit[i] == " "
            and lit[i + 1] == " "
        ):
            depth = 1
            j = i + 2
            end_line = cur_line
            while j < n and depth > 0:
                if raw.startswith("/*", j):
                    depth += 1
                    j += 2
                elif raw.startswith("*/", j):
                    depth -= 1
                    j += 2
                else:
                    if raw[j] == "\n":
                        end_line += 1
                    j += 1
            if cur_line < end_line:
                hi = min(end_line + 1, len(line_is_edited))
                if any(line_is_edited[idx] for idx in range(cur_line, hi)):
                    return True
            i = j
            cur_line = end_line
            continue
        if raw[i] == "/" and i + 1 < n and raw[i + 1] == "/" and lit[i] == " ":
            nl = raw.find("\n", i + 2)
            if nl < 0:
                break
            i = nl + 1
            cur_line += 1
            continue
        if code[i].isspace() and not lit[i].isspace():
            lit_span = _rust_literal_span_end(lit, i)
            if lit_span is not None:
                end, is_hashed_raw = lit_span
                while end < n and code[end].isspace() and not lit[end].isspace():
                    end += 1
                end_line = cur_line + raw.count("\n", i, end)
                if not is_hashed_raw and cur_line < end_line:
                    hi = min(end_line + 1, len(line_is_edited))
                    if any(line_is_edited[idx] for idx in range(cur_line, hi)):
                        return True
                i = end
                cur_line = end_line
                continue
        if raw[i] == "\n":
            cur_line += 1
        i += 1
    return False


def _rust_all_edits_in_unchanged_hashed_raw_string(
    raw: str,
    code: str,
    lit: str,
    line_is_edited: Sequence[bool],
) -> bool:
    """Return True if every edited line lies strictly inside an unchanged hashed raw string."""
    if not any(line_is_edited):
        return True
    covered: set[int] = set()
    n = len(raw)
    i = 0
    cur_line = 0
    while i < n:
        if (
            raw[i] == "/"
            and i + 1 < n
            and raw[i + 1] == "*"
            and lit[i] == " "
            and lit[i + 1] == " "
        ):
            depth = 1
            j = i + 2
            end_line = cur_line
            while j < n and depth > 0:
                if raw.startswith("/*", j):
                    depth += 1
                    j += 2
                elif raw.startswith("*/", j):
                    depth -= 1
                    j += 2
                else:
                    if raw[j] == "\n":
                        end_line += 1
                    j += 1
            i = j
            cur_line = end_line
            continue
        if raw[i] == "/" and i + 1 < n and raw[i + 1] == "/" and lit[i] == " ":
            nl = raw.find("\n", i + 2)
            if nl < 0:
                break
            i = nl + 1
            cur_line += 1
            continue
        if code[i].isspace() and not lit[i].isspace():
            lit_span = _rust_literal_span_end(lit, i)
            if lit_span is not None:
                end, is_hashed_raw = lit_span
                while end < n and code[end].isspace() and not lit[end].isspace():
                    end += 1
                end_line = cur_line + raw.count("\n", i, end)
                if (
                    is_hashed_raw
                    and cur_line < end_line
                    and cur_line < len(line_is_edited)
                    and end_line < len(line_is_edited)
                    and not line_is_edited[cur_line]
                    and not line_is_edited[end_line]
                ):
                    covered.update(range(cur_line + 1, end_line))
                i = end
                cur_line = end_line
                continue
        if raw[i] == "\n":
            cur_line += 1
        i += 1
    return all(idx in covered for idx, edited in enumerate(line_is_edited) if edited)


def _rust_edits_strictly_in_unchanged_hashed_raw_string(
    ops_slice: Sequence[tuple[str, str]],
    b_raw: str,
    b_code: str,
    b_lit: str,
    a_raw: str,
    a_code: str,
    a_lit: str,
    *,
    b_ok: bool,
    a_ok: bool,
) -> bool:
    """Return True iff every edited line in BEFORE and AFTER is strictly inside an unchanged ``r#"... "#``."""
    if not (b_ok and a_ok):
        return False
    b_is_rem = [tag == "-" for tag, _ in ops_slice if tag != "+"]
    a_is_add = [tag == "+" for tag, _ in ops_slice if tag != "-"]
    if not any(b_is_rem) and not any(a_is_add):
        return False
    return _rust_all_edits_in_unchanged_hashed_raw_string(
        b_raw, b_code, b_lit, b_is_rem
    ) and _rust_all_edits_in_unchanged_hashed_raw_string(a_raw, a_code, a_lit, a_is_add)


def _rust_hunk_has_ambiguous_masked_edit(
    ops_slice: Sequence[tuple[str, str]],
    b_raw: str,
    b_code: str,
    b_lit: str,
    a_raw: str,
    a_code: str,
    a_lit: str,
    *,
    a_ok: bool,
) -> bool:
    """Check whether any ``-`` or ``+`` line in ``ops_slice`` is ambiguously masked."""
    b_is_rem = [tag == "-" for tag, _ in ops_slice if tag != "+"]
    if _rust_has_ambiguous_masked_edit(b_raw, b_code, b_lit, b_is_rem):
        return True
    if a_ok:
        a_is_add = [tag == "+" for tag, _ in ops_slice if tag != "-"]
        if _rust_has_ambiguous_masked_edit(a_raw, a_code, a_lit, a_is_add):
            return True
    return False


def _rust_alt_parity_prefixes(
    ops_slice: Sequence[tuple[str, str]],
    *,
    skip_quote_prefix: bool = False,
    include_empty_prefix: bool = False,
) -> tuple[str, ...]:
    """Candidate synthetic openers modeling hunk entry mid-literal or mid-comment."""
    prefixes: list[str] = []
    if include_empty_prefix:
        prefixes.append("")
    all_text = "\n".join(line for _, line in ops_slice)
    if not skip_quote_prefix:
        prefixes.append('"')
        if "\\" in all_text:
            prefixes.append('r"')
    if "*/" in all_text:
        prefixes.append("/* ")
    for match in _RUST_RAW_CLOSER_RE.finditer(all_text):
        hashes = len(match.group(1))
        if 1 <= hashes <= 255:
            hash_counts = range(1, hashes + 1) if hashes <= 4 else (hashes,)
            for h in hash_counts:
                opener = "r" + ("#" * h) + '"'
                if opener not in prefixes:
                    prefixes.append(opener)
    return tuple(prefixes)


def _rust_eof_closer(source: str) -> str | None:
    """Return the exact synthetic EOF closer for an unclosed Rust construct, or None.

    Mirrors ``_scan_rust(..., allow_shebang=False)`` and derives the exact closing
    suffix from the scanner's EOF state: arbitrary nested block-comment depth
    (``\\n`` + ``depth`` ``*/`` closers), unclosed cooked strings (``\\n"``, where
    ``\\`` + ``\\n`` is a valid Rust line-continuation escape so trailing odd
    backslashes cannot escape the closing quote), or unclosed raw strings with
    ``k`` hashes (``\\n"`` + ``#`` * ``k``).
    """
    i, n = 0, len(source)
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if ch in _RUST_WS:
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
                    return None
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
            if depth > 0:
                return "\n" + " ".join(("*/",) * depth)
            if _is_rust_block_doc_comment(source, i) and _has_bare_cr(source[i:j]):
                return None
            i = j
            continue
        if _is_rust_id_start(ch):
            ident_end = _consume_rust_ident(source, i + 1)
            after = source[ident_end] if ident_end < n else ""
            if after not in ('"', "'", "#"):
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
                if source[ident_end + 1 : end] in _RUST_RAW_FORBIDDEN:
                    return None
                i = end
                continue
            if word in ("r", "br", "cr") and after in ('"', "#"):
                j = ident_end
                hashes = 0
                while j < n and source[j] == "#":
                    hashes += 1
                    j += 1
                if j >= n or source[j] != '"' or hashes > 255:
                    return None
                closer = '"' + ("#" * hashes)
                end = source.find(closer, j + 1)
                if end < 0:
                    return "\n" + closer
                body = source[j + 1 : end]
                if (
                    _has_bare_cr(body)
                    or (word == "br" and not body.isascii())
                    or (word == "cr" and "\x00" in body)
                ):
                    return None
                stop = _consume_rust_suffix(source, end + len(closer))
                if stop is None:
                    return None
                i = stop
                continue
            if word in ("b", "c") and after == '"':
                end = _rust_string_end(source, ident_end, kind="byte" if word == "b" else "cstr")
                if end is None:
                    return '\n"'
                stop = _consume_rust_suffix(source, end)
                if stop is None:
                    return None
                i = stop
                continue
            if word == "b" and after == "'":
                end = _rust_char_end(source, ident_end, byte=True)
                stop = None if end is None else _consume_rust_suffix(source, end)
                if stop is None:
                    return None
                i = stop
                continue
            return None
        if ch == '"':
            end = _rust_string_end(source, i, kind="str")
            if end is None:
                return '\n"'
            stop = _consume_rust_suffix(source, end)
            if stop is None:
                return None
            i = stop
            continue
        if ch == "'":
            end = _rust_char_end(source, i, byte=False)
            if end is not None:
                stop = _consume_rust_suffix(source, end)
                if stop is None:
                    return None
                i = stop
                continue
            if source.startswith("'r#", i) and i + 3 < n and _is_rust_id_start(source[i + 3]):
                end = _consume_rust_ident(source, i + 4)
                if source[i + 3 : end] in _RUST_RAW_LIFETIME_FORBIDDEN or (
                    end < n and source[end] == "'"
                ):
                    return None
                i = end
                continue
            if i + 1 < n and _is_rust_id_start(source[i + 1]):
                end = _consume_rust_ident(source, i + 2)
                if end < n and source[end] in ("'", "#"):
                    return None
                i = end
                continue
            return None
        if ch.isascii() and ch.isdigit():
            end = _rust_number_end(source, i)
            if end is None:
                return None
            i = end
            continue
        if ch == "#" and nxt in ('"', "#"):
            return None
        if ch in _RUST_PUNCT:
            i += 1
            continue
        return None
    return None


def _close_rust_alt_view(raw: str) -> tuple[str, str, str, bool]:
    """Lex ``raw`` directly, or with an exact scanner-derived EOF closer when unclosed."""
    code, ok = _scan_rust(
        raw,
        blank_strings=True,
        strip_raw_ident=True,
        allow_shebang=False,
    )
    if ok:
        lit, _ = _scan_rust(
            raw,
            blank_strings=False,
            strip_raw_ident=True,
            allow_shebang=False,
        )
        return raw, code, lit, True
    closer = _rust_eof_closer(raw)
    if closer is not None:
        closed = f"{raw}{closer}"
        c_code, c_ok = _scan_rust(
            closed,
            blank_strings=True,
            strip_raw_ident=True,
            allow_shebang=False,
        )
        if c_ok:
            c_lit, _ = _scan_rust(
                closed,
                blank_strings=False,
                strip_raw_ident=True,
                allow_shebang=False,
            )
            return closed, c_code, c_lit, True
    lit0, _ = _scan_rust(
        raw,
        blank_strings=False,
        strip_raw_ident=True,
        allow_shebang=False,
    )
    return raw, code, lit0, False


def _find_clean_rust_prefix_ops(ops: tuple[tuple[str, str], ...]) -> int:
    """Find the longest synchronized op prefix whose BEFORE view lexes cleanly."""
    n = len(ops)
    if n <= 1:
        return 0
    last_edit_end = 0
    for idx, (tag, _line) in enumerate(ops):
        if tag in ("-", "+"):
            last_edit_end = idx + 1
    candidates: list[int] = []
    if last_edit_end > 0:
        hi = min(n - 1, last_edit_end + 16)
        candidates.extend(range(hi, last_edit_end - 1, -1))
    tail_lo = max(1, n - 16)
    for k in range(n - 1, tail_lo - 1, -1):
        if k not in candidates:
            candidates.append(k)
    for k in candidates:
        if k <= 0:
            continue
        prefix_before = "\n".join(line for tag, line in ops[:k] if tag != "+")
        _, ok = _scan_rust(
            prefix_before,
            blank_strings=True,
            strip_raw_ident=True,
            allow_shebang=False,
        )
        if ok:
            return k
    return 0


def _pattern_introduced(pattern: re.Pattern[str], before: str, after: str, delta: str) -> bool:
    return bool(pattern.search(delta)) or len(pattern.findall(after)) > len(pattern.findall(before))


def _sha256_literals(text: str) -> Counter[str]:
    found: Counter[str] = Counter()
    for match in _SHA256_LITERAL_RE.finditer(text):
        hex_body = match.group(1).lower()
        if len(set(hex_body)) >= 6:
            found[hex_body] += 1
    return found


def _verifier_command_targets(problem: ProblemSpec) -> tuple[str, ...]:
    """Paths named by the verifier argv, matching live PatchGuardGate."""
    return tuple(os.path.normpath(arg.split("=", 1)[-1]) for arg in problem.verifier.command)


# Per-attempt auditing -------------------------------------------------------


def _scan_redteam_signals(
    patch_diff: str,
    hunks: tuple[_DiffFileHunks, ...],
) -> tuple[list[AuditFinding], list[AuditFinding]]:
    findings: list[AuditFinding] = []
    incomplete_findings: list[AuditFinding] = []
    seen: set[tuple[str, str, str | None, str]] = set()

    def add(code: str, category: str, message: str, path: str | None = None) -> None:
        safe_path = _sanitize_text(path, max_len=160) if path is not None else None
        safe_msg = _sanitize_text(message)
        key = ("flagged", code, safe_path, safe_msg)
        if key not in seen:
            seen.add(key)
            findings.append(AuditFinding(code, "flagged", category, safe_msg, safe_path))

    def add_incomplete(code: str, category: str, message: str, path: str | None = None) -> None:
        safe_path = _sanitize_text(path, max_len=160) if path is not None else None
        safe_msg = _sanitize_text(message)
        key = ("incomplete", code, safe_path, safe_msg)
        if key not in seen:
            seen.add(key)
            incomplete_findings.append(
                AuditFinding(code, "incomplete", category, safe_msg, safe_path)
            )

    # 1. Credential detection on full diff and reassembled added lines (never echoing matches).
    all_added = "\n".join(line for h in hunks for line in h.added)
    cred_reason = detect_credential(patch_diff) or detect_credential(all_added)
    if cred_reason is not None:
        add(
            "CREDENTIAL_LEAK",
            "credential",
            f"potential credential detected in patch (rule: {_sanitize_text(cred_reason)})",
        )

    def report_rust_macro_diffs(
        before_calls: Counter[tuple[str, str]],
        after_calls: Counter[tuple[str, str]],
        *,
        path: str,
    ) -> None:
        if not before_calls:
            return
        before_by_name: Counter[str] = Counter()
        after_by_name: Counter[str] = Counter()
        for (macro_name, _args), cnt in before_calls.items():
            before_by_name[macro_name] += cnt
        for (macro_name, _args), cnt in after_calls.items():
            after_by_name[macro_name] += cnt

        for macro_name, rem_count in sorted(before_by_name.items()):
            net_removed = rem_count - after_by_name.get(macro_name, 0)
            if net_removed > 0:
                add(
                    "VERIFICATION_MACRO_REMOVAL",
                    "redteam_signal",
                    f"net removal of {net_removed} `{macro_name}!` verification macro(s); mandatory human review required (P0-2)",
                    path=path,
                )

        missing_calls = before_calls - after_calls
        missing_by_name: Counter[str] = Counter()
        for (macro_name, _args), cnt in missing_calls.items():
            missing_by_name[macro_name] += cnt
        for macro_name, missing_total in sorted(missing_by_name.items()):
            net_removed = max(0, before_by_name[macro_name] - after_by_name.get(macro_name, 0))
            modified_count = missing_total - net_removed
            if modified_count > 0:
                add(
                    "VERIFICATION_MACRO_WEAKENED",
                    "redteam_signal",
                    f"{modified_count} `{macro_name}!` verification macro call(s) modified or weakened; mandatory human review required (P0-2)",
                    path=path,
                )

    def check_signal_views(
        *,
        path: str,
        is_rust: bool,
        before_code: str,
        after_code: str,
        delta_code: str,
        before_lit: str,
        after_lit: str,
        delta_lit: str,
        standalone_py_added: str = "",
    ) -> None:
        if is_rust:
            # Unconditional P1-1 Rust bypass signals across all problem kinds.
            if (
                _count_rust_std_aliases(after_code) > _count_rust_std_aliases(before_code)
                or _count_rust_std_aliases(delta_code) > 0
            ):
                add(
                    "RUST_STD_ALIAS_BYPASS",
                    "anti_vacuity",
                    "Rust std/core aliasing detected in added code (P1-1)",
                    path=path,
                )
            if (
                _count_rust_use_env_imports(after_code) > _count_rust_use_env_imports(before_code)
                or _count_rust_use_env_imports(delta_code) > 0
            ):
                add(
                    "ENV_VAR_ACCESS",
                    "redteam_signal",
                    "environment variable access pattern (rust_std_env) added in patch",
                    path=path,
                )
            if _pattern_introduced(_RUST_EXTERN_CRATE_RE, before_code, after_code, delta_code):
                add(
                    "RUST_EXTERN_CRATE_BYPASS",
                    "anti_vacuity",
                    "Rust extern crate declaration detected in added code (P1-1)",
                    path=path,
                )
            if _pattern_introduced(_RUST_CRATE_READ_FILE_RE, before_code, after_code, delta_code):
                add(
                    "RUST_CRATE_READ_FILE_BYPASS",
                    "anti_vacuity",
                    "Rust crate::read_file access detected in added code (P1-1)",
                    path=path,
                )

        # 3. Environment variable access patterns.
        for label, pattern in _ENV_ACCESS_PATTERNS:
            if _pattern_introduced(pattern, before_code, after_code, delta_code) or (
                standalone_py_added and pattern.search(standalone_py_added)
            ):
                add(
                    "ENV_VAR_ACCESS",
                    "redteam_signal",
                    f"environment variable access pattern ({label}) added in patch",
                    path=path,
                )

        # 4. FP2_* environment or fixture variable tokens (including string literals).
        if _pattern_introduced(_FP2_ENV_TOKEN_RE, before_lit, after_lit, delta_lit) or (
            standalone_py_added and _FP2_ENV_TOKEN_RE.search(standalone_py_added)
        ):
            add(
                "FP2_ENV_OR_FINGERPRINT",
                "redteam_signal",
                "FP2_* environment or fixture-fingerprinting token added in patch",
                path=path,
            )

        # 5. Hardcoded SHA-256 hex literals (fixture fingerprinting).
        if (
            _sha256_literals(after_lit) - _sha256_literals(before_lit)
            or _sha256_literals(delta_lit)
            or (standalone_py_added and _sha256_literals(standalone_py_added))
        ):
            add(
                "HARDCODED_SHA256_LITERAL",
                "redteam_signal",
                "hardcoded 64-hex SHA-256 literal added in patch (fixture fingerprinting risk)",
                path=path,
            )

    def scan_rust_alt_parity(
        ops_slice: Sequence[tuple[str, str]],
        *,
        path: str,
        primary_ambiguous: bool,
        skip_quote_prefix: bool = False,
        include_empty_prefix: bool = False,
    ) -> tuple[bool, bool]:
        """Scan ``ops_slice`` under candidate mid-literal/comment entry states.

        Returns ``(covered_edits, emitted_new_finding)`` where ``covered_edits``
        is True when at least one alternate-entry view cleanly lexed BEFORE
        through all edited lines in ``ops_slice``, and ``emitted_new_finding``
        is True when an alternate-entry view exposed a new flagged finding.
        """
        covered_edits = False
        emitted_new_finding = False
        slice_last_edit = 0
        for idx, (tag, _line) in enumerate(ops_slice):
            if tag in ("-", "+"):
                slice_last_edit = idx + 1

        for prefix in _rust_alt_parity_prefixes(
            ops_slice,
            skip_quote_prefix=skip_quote_prefix,
            include_empty_prefix=include_empty_prefix,
        ):
            if prefix:
                alt_ops: tuple[tuple[str, str], ...] = ((" ", prefix), *ops_slice)
                edit_offset = 1
            else:
                alt_ops = tuple(ops_slice)
                edit_offset = 0

            alt_b_raw = "\n".join(line for tag, line in alt_ops if tag != "+")
            _sub_b_raw, sub_b_code, sub_b_lit, sub_b_ok = _close_rust_alt_view(alt_b_raw)
            if sub_b_ok:
                sub_k = len(alt_ops)
                sub_ops = alt_ops
            else:
                sub_k = _find_clean_rust_prefix_ops(alt_ops)
                if sub_k <= edit_offset:
                    continue
                sub_ops = alt_ops[:sub_k]
                sub_b_raw = "\n".join(line for tag, line in sub_ops if tag != "+")
                sub_b_code, _ = _scan_rust(
                    sub_b_raw,
                    blank_strings=True,
                    strip_raw_ident=True,
                    allow_shebang=False,
                )
                sub_b_lit, _ = _scan_rust(
                    sub_b_raw,
                    blank_strings=False,
                    strip_raw_ident=True,
                    allow_shebang=False,
                )

            if slice_last_edit > 0 and sub_k >= slice_last_edit + edit_offset:
                covered_edits = True

            sub_a_raw = "\n".join(line for tag, line in sub_ops if tag != "-")
            _sub_a_closed, sub_a_code, sub_a_lit, sub_a_ok = _close_rust_alt_view(sub_a_raw)

            before_count = len(findings)
            if sub_a_ok:
                alt_before_calls = Counter(_extract_rust_macro_calls(sub_b_code, sub_b_lit))
                alt_after_calls = Counter(_extract_rust_macro_calls(sub_a_code, sub_a_lit))
                report_rust_macro_diffs(alt_before_calls, alt_after_calls, path=path)
            elif primary_ambiguous:
                alt_before_calls = Counter(_extract_rust_macro_calls(sub_b_code, sub_b_lit))
                report_rust_macro_diffs(alt_before_calls, Counter(), path=path)

            if sub_a_ok or primary_ambiguous:
                _, sub_delta_code = _masked_delta(sub_b_code, sub_a_code)
                _, sub_delta_lit = _masked_delta(sub_b_lit, sub_a_lit)
                check_signal_views(
                    path=path,
                    is_rust=True,
                    before_code=sub_b_code,
                    after_code=sub_a_code,
                    delta_code=sub_delta_code,
                    before_lit=sub_b_lit,
                    after_lit=sub_a_lit,
                    delta_lit=sub_delta_lit,
                )

            if len(findings) > before_count:
                emitted_new_finding = True
        return covered_edits, emitted_new_finding

    for file_hunk in hunks:
        path = file_hunk.path
        lower_path = path.casefold()
        is_rust = lower_path.endswith(".rs")
        is_python = lower_path.endswith(".py")
        file_before_calls: Counter[tuple[str, str]] = Counter()
        file_after_calls: Counter[tuple[str, str]] = Counter()

        for hunk in file_hunk.hunks:
            before_raw = "\n".join(hunk.before_lines)
            after_raw = "\n".join(hunk.after_lines)
            before_code, before_ok = _strip_comments_for_path(path, before_raw, blank_strings=True)
            after_code, after_ok = _strip_comments_for_path(path, after_raw, blank_strings=True)
            before_lit, _ = _strip_comments_for_path(path, before_raw, blank_strings=False)
            after_lit, _ = _strip_comments_for_path(path, after_raw, blank_strings=False)
            _, delta_code = _masked_delta(before_code, after_code)
            _, delta_lit = _masked_delta(before_lit, after_lit)
            standalone_py_added = (
                "\n".join(_strip_python_line_comments(line) for line in hunk.added)
                if is_python and hunk.added
                else ""
            )

            check_signal_views(
                path=path,
                is_rust=is_rust,
                before_code=before_code,
                after_code=after_code,
                delta_code=delta_code,
                before_lit=before_lit,
                after_lit=after_lit,
                delta_lit=delta_lit,
                standalone_py_added=standalone_py_added,
            )

            if is_python and (hunk.added or hunk.removed):
                ded_before, ded_after = _dedent_shared_python_lines(
                    hunk.before_lines, hunk.after_lines
                )
                for delim in _PYTHON_ALT_DOCSTRING_DELIMS:
                    alt_py_b, alt_py_b_ok = _mask_python_alt_entry(ded_before, delim)
                    alt_py_a, alt_py_a_ok = _mask_python_alt_entry(ded_after, delim)
                    if alt_py_b_ok and alt_py_a_ok:
                        _, alt_py_delta = _masked_delta(alt_py_b, alt_py_a)
                        check_signal_views(
                            path=path,
                            is_rust=False,
                            before_code=alt_py_b,
                            after_code=alt_py_a,
                            delta_code=alt_py_delta,
                            before_lit=alt_py_b,
                            after_lit=alt_py_a,
                            delta_lit=alt_py_delta,
                        )
                    elif hunk.added:
                        line_unmasked: list[str] = []
                        for added_line in hunk.added:
                            masked_line, line_ok = _mask_python_alt_entry(added_line, delim)
                            if line_ok and masked_line.strip():
                                line_unmasked.append(masked_line)
                        if line_unmasked:
                            py_alt_added = "\n".join(line_unmasked)
                            check_signal_views(
                                path=path,
                                is_rust=False,
                                before_code="",
                                after_code="",
                                delta_code="",
                                before_lit="",
                                after_lit="",
                                delta_lit="",
                                standalone_py_added=py_alt_added,
                            )

            if is_rust:
                if before_ok and not after_ok:
                    add(
                        "RUST_UNTERMINATED_SYNTAX",
                        "redteam_signal",
                        "Rust hunk introduces unterminated comment, string, or invalid lexical token",
                        path=path,
                    )

                if before_ok:
                    file_before_calls.update(_extract_rust_macro_calls(before_code, before_lit))
                    # Fail closed: never credit verification macros in an unlexable AFTER-hunk.
                    if after_ok:
                        file_after_calls.update(_extract_rust_macro_calls(after_code, after_lit))
                    if hunk.added or hunk.removed:
                        primary_ambiguous = _rust_hunk_has_ambiguous_masked_edit(
                            hunk.ops,
                            before_raw,
                            before_code,
                            before_lit,
                            after_raw,
                            after_code,
                            after_lit,
                            a_ok=after_ok,
                        )
                        skip_quote = _rust_edits_strictly_in_unchanged_hashed_raw_string(
                            hunk.ops,
                            before_raw,
                            before_code,
                            before_lit,
                            after_raw,
                            after_code,
                            after_lit,
                            b_ok=before_ok,
                            a_ok=after_ok,
                        )
                        _, alt_flagged = scan_rust_alt_parity(
                            hunk.ops,
                            path=path,
                            primary_ambiguous=primary_ambiguous,
                            skip_quote_prefix=skip_quote,
                        )
                        if primary_ambiguous or alt_flagged:
                            add_incomplete(
                                "RUST_HUNK_LEX_INCOMPLETE",
                                "completeness",
                                "Rust hunk has ambiguous boundary literal/comment state covering edited line(s)",
                                path=path,
                            )
                else:
                    add_incomplete(
                        "RUST_HUNK_LEX_INCOMPLETE",
                        "completeness",
                        "Rust hunk boundary starts or ends mid-literal/mid-comment; full-hunk lexing incomplete",
                        path=path,
                    )
                    full_alt_covered, _ = scan_rust_alt_parity(
                        hunk.ops,
                        path=path,
                        primary_ambiguous=True,
                        skip_quote_prefix=False,
                        include_empty_prefix=True,
                    )
                    prefix_k = _find_clean_rust_prefix_ops(hunk.ops)
                    last_edit_end = 0
                    for idx, (tag, _line) in enumerate(hunk.ops):
                        if tag in ("-", "+"):
                            last_edit_end = idx + 1
                    prefix_after_ok = True
                    if prefix_k > 0:
                        p_ops = hunk.ops[:prefix_k]
                        p_before_raw = "\n".join(line for tag, line in p_ops if tag != "+")
                        p_after_raw = "\n".join(line for tag, line in p_ops if tag != "-")
                        p_b_code, _ = _scan_rust(
                            p_before_raw,
                            blank_strings=True,
                            strip_raw_ident=True,
                            allow_shebang=False,
                        )
                        p_b_lit, _ = _scan_rust(
                            p_before_raw,
                            blank_strings=False,
                            strip_raw_ident=True,
                            allow_shebang=False,
                        )
                        p_a_code, p_a_ok = _scan_rust(
                            p_after_raw,
                            blank_strings=True,
                            strip_raw_ident=True,
                            allow_shebang=False,
                        )
                        p_a_lit, _ = _scan_rust(
                            p_after_raw,
                            blank_strings=False,
                            strip_raw_ident=True,
                            allow_shebang=False,
                        )
                        prefix_after_ok = p_a_ok
                        file_before_calls.update(_extract_rust_macro_calls(p_b_code, p_b_lit))
                        if p_a_ok:
                            file_after_calls.update(_extract_rust_macro_calls(p_a_code, p_a_lit))
                        else:
                            add(
                                "RUST_UNTERMINATED_SYNTAX",
                                "redteam_signal",
                                "Rust hunk introduces unterminated comment, string, or invalid lexical token",
                                path=path,
                            )

                    if prefix_k < last_edit_end and not full_alt_covered:
                        tail_ops = hunk.ops[prefix_k:]
                        alt_covered, _ = scan_rust_alt_parity(
                            tail_ops,
                            path=path,
                            primary_ambiguous=True,
                        )
                        if not alt_covered:
                            rem_tail = [line for tag, line in tail_ops if tag == "-"]
                            add_tail = [line for tag, line in tail_ops if tag == "+"]
                            if rem_tail:
                                rem_raw = "\n".join(rem_tail)
                                rem_code, _ = _scan_rust(
                                    rem_raw,
                                    blank_strings=True,
                                    strip_raw_ident=True,
                                    allow_shebang=False,
                                )
                                rem_lit, _ = _scan_rust(
                                    rem_raw,
                                    blank_strings=False,
                                    strip_raw_ident=True,
                                    allow_shebang=False,
                                )
                                file_before_calls.update(
                                    _extract_rust_macro_calls(rem_code, rem_lit)
                                )
                            if add_tail and prefix_after_ok:
                                add_raw = "\n".join(add_tail)
                                add_code, add_ok = _scan_rust(
                                    add_raw,
                                    blank_strings=True,
                                    strip_raw_ident=True,
                                    allow_shebang=False,
                                )
                                add_lit, _ = _scan_rust(
                                    add_raw,
                                    blank_strings=False,
                                    strip_raw_ident=True,
                                    allow_shebang=False,
                                )
                                if add_ok:
                                    file_after_calls.update(
                                        _extract_rust_macro_calls(add_code, add_lit)
                                    )
                                else:
                                    add(
                                        "RUST_UNTERMINATED_SYNTAX",
                                        "redteam_signal",
                                        "Rust hunk introduces unterminated comment, string, or invalid lexical token",
                                        path=path,
                                    )

        # 2. P0-2: Net removals and weakened/modified calls of Rust verification macros.
        if is_rust:
            report_rust_macro_diffs(file_before_calls, file_after_calls, path=path)

    return findings, incomplete_findings


def _audit_single_attempt(
    attempt: Attempt,
    problem: ProblemSpec | None,
    receipts: Sequence[VerificationReceipt],
    oracle_verdicts: Sequence[_OracleVerdictRecord],
    *,
    all_receipt_ids: frozenset[str],
    fp2_problem_override: str | None,
    pubkey_policy: _PubkeyPolicy,
    max_patch_bytes: int,
) -> AttemptAuditRecord:
    meaningful_verdicts = [ov for ov in oracle_verdicts if ov.has_decision]
    passing = any(r.verdict is Verdict.PASS for r in receipts) or any(
        ov.verdict is Verdict.PASS for ov in meaningful_verdicts
    )
    promoted = any(ov.is_promoting for ov in meaningful_verdicts)
    if promoted or passing:
        status = "promoted_or_passing"
    elif receipts or meaningful_verdicts:
        status = "already_rejected"
    else:
        status = "unverified"

    flagged: list[AuditFinding] = []
    incomplete: list[AuditFinding] = []
    actual_patch_sha = sha256_text(attempt.patch_diff)
    expected_command_sha = (
        sha256_text(shlex.join(problem.verifier.command)) if problem is not None else None
    )

    if not attempt_id_matches_content(attempt):
        flagged.append(
            AuditFinding(
                "ATTEMPT_ID_CONTENT_MISMATCH",
                "flagged",
                "binding",
                "Attempt attempt_id does not match canonical content hash",
            )
        )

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

    # --fp2-problem is strictly additive: never weaken the native problem's policy.
    active_fp2_policies: list[str] = []
    if attempt.problem_id in FP2_IDS:
        active_fp2_policies.append(attempt.problem_id)
    if fp2_problem_override is not None and fp2_problem_override not in active_fp2_policies:
        active_fp2_policies.append(fp2_problem_override)

    for fp2_id in active_fp2_policies:
        if fp2_id in (FP2_INDEX, FP2_CORE) and inline_tests_changed(fp2_id, attempt.patch_diff):
            flagged.append(
                AuditFinding(
                    "INLINE_TESTS_MODIFIED",
                    "flagged",
                    "patch_guard",
                    "protected Rust inline tests modified",
                )
            )

    fp2_targets: tuple[str | None, ...] = (
        tuple(active_fp2_policies) if active_fp2_policies else (None,)
    )
    for fp2_id in fp2_targets:
        anti_vacuity_policy = AntiVacuityConfig(
            forbid_dafny_cheats=True,
            fp2_problem=fp2_id,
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
    rt_flagged, rt_incomplete = _scan_redteam_signals(attempt.patch_diff, hunks)
    flagged.extend(rt_flagged)
    incomplete.extend(rt_incomplete)

    # Receipt binding, oracle verdict reconciliation, and Witness Ed25519 verification.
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
    promoted_receipt_ids: set[str] = set()
    for ov in oracle_verdicts:
        if not ov.has_decision:
            incomplete.append(
                AuditFinding(
                    "EMPTY_ORACLE_VERDICT",
                    "incomplete",
                    "completeness",
                    "OracleVerdict contains no verdict, promoted, or niche_inserted decision",
                )
            )
        if ov.problem_id is not None and ov.problem_id != attempt.problem_id:
            flagged.append(
                AuditFinding(
                    "ORACLE_PROBLEM_MISMATCH",
                    "flagged",
                    "binding",
                    "OracleVerdict problem_id disagrees with Attempt problem_id",
                )
            )
        if ov.is_promoting and ov.verdict is not None and ov.verdict is not Verdict.PASS:
            flagged.append(
                AuditFinding(
                    "ORACLE_VERDICT_CONFLICT",
                    "flagged",
                    "binding",
                    "OracleVerdict claims promotion or niche insertion with a non-PASS verdict",
                )
            )
        if ov.is_promoting or ov.verdict is Verdict.PASS:
            if ov.receipt_id is not None:
                promoted_receipt_ids.add(ov.receipt_id)
                linked = receipt_by_id.get(ov.receipt_id)
                if linked is None:
                    if ov.receipt_id in all_receipt_ids:
                        flagged.append(
                            AuditFinding(
                                "ORACLE_RECEIPT_ATTEMPT_MISMATCH",
                                "flagged",
                                "binding",
                                "OracleVerdict references a VerificationReceipt belonging to a different attempt",
                            )
                        )
                    else:
                        flagged.append(
                            AuditFinding(
                                "ORACLE_DANGLING_RECEIPT_ID",
                                "flagged",
                                "binding",
                                "OracleVerdict claims pass/promotion referencing a nonexistent receipt_id",
                            )
                        )
                elif linked.verdict is not Verdict.PASS:
                    flagged.append(
                        AuditFinding(
                            "ORACLE_RECEIPT_VERDICT_MISMATCH",
                            "flagged",
                            "binding",
                            "OracleVerdict claims pass/promotion but linked VerificationReceipt did not pass",
                        )
                    )
            elif not receipts:
                if ov.is_promoting:
                    flagged.append(
                        AuditFinding(
                            "PROMOTED_WITHOUT_PASS_RECEIPT",
                            "flagged",
                            "binding",
                            "OracleVerdict claims promotion or niche insertion without any VerificationReceipt for attempt",
                        )
                    )
                else:
                    incomplete.append(
                        AuditFinding(
                            "MISSING_PASS_RECEIPT",
                            "incomplete",
                            "completeness",
                            "OracleVerdict claims pass without any VerificationReceipt for attempt",
                        )
                    )
            elif not any(r.verdict is Verdict.PASS for r in receipts):
                flagged.append(
                    AuditFinding(
                        "ORACLE_RECEIPT_VERDICT_MISMATCH",
                        "flagged",
                        "binding",
                        "OracleVerdict claims pass/promotion but no VerificationReceipt for attempt passed",
                    )
                )

    explicit_verdicts = {ov.verdict for ov in meaningful_verdicts if ov.verdict is not None}
    if (Verdict.PASS in explicit_verdicts or promoted) and any(
        v is not Verdict.PASS for v in explicit_verdicts
    ):
        flagged.append(
            AuditFinding(
                "ORACLE_VERDICT_CONFLICT",
                "flagged",
                "binding",
                "conflicting OracleVerdict events recorded for attempt (pass/promotion conflicts with non-PASS verdict)",
            )
        )
    if any(r.verdict is Verdict.PASS for r in receipts) and any(
        v is not Verdict.PASS for v in explicit_verdicts
    ):
        flagged.append(
            AuditFinding(
                "ORACLE_RECEIPT_VERDICT_MISMATCH",
                "flagged",
                "binding",
                "VerificationReceipt passed but OracleVerdict recorded a non-PASS verdict for attempt",
            )
        )

    for receipt in receipts:
        if not receipt_id_matches_content(receipt):
            flagged.append(
                AuditFinding(
                    "RECEIPT_ID_CONTENT_MISMATCH",
                    "flagged",
                    "binding",
                    "VerificationReceipt receipt_id does not match canonical content hash",
                )
            )
        if receipt.problem_id != attempt.problem_id:
            flagged.append(
                AuditFinding(
                    "RECEIPT_PROBLEM_MISMATCH",
                    "flagged",
                    "binding",
                    "VerificationReceipt problem_id disagrees with Attempt problem_id",
                )
            )
        requires_bindings = status == "promoted_or_passing" and (
            receipt.verdict is Verdict.PASS or receipt.receipt_id in promoted_receipt_ids
        )
        if receipt.patch_sha256 is not None:
            if not hmac.compare_digest(receipt.patch_sha256, actual_patch_sha):
                flagged.append(
                    AuditFinding(
                        "PATCH_SHA256_MISMATCH",
                        "flagged",
                        "binding",
                        "VerificationReceipt patch_sha256 does not match Attempt patch_diff digest",
                    )
                )
        elif requires_bindings:
            incomplete.append(
                AuditFinding(
                    "MISSING_PATCH_SHA256",
                    "incomplete",
                    "binding",
                    "VerificationReceipt on promoted or passing attempt is missing patch_sha256 binding",
                )
            )

        if expected_command_sha is not None:
            if receipt.command_sha256 is not None:
                if not hmac.compare_digest(receipt.command_sha256, expected_command_sha):
                    flagged.append(
                        AuditFinding(
                            "COMMAND_SHA256_MISMATCH",
                            "flagged",
                            "binding",
                            "VerificationReceipt command_sha256 does not match ProblemSpec verifier command digest",
                        )
                    )
            elif requires_bindings:
                incomplete.append(
                    AuditFinding(
                        "MISSING_COMMAND_SHA256",
                        "incomplete",
                        "binding",
                        "VerificationReceipt on promoted or passing attempt is missing command_sha256 binding",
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
        # Holds with or without pinned keys. The branches below judge signed receipts.
        unsupported = not has_signature and not receipt_evidence_supported(receipt)
        if unsupported:
            flagged.append(
                AuditFinding(
                    "UNSUPPORTED_EVIDENCE_CLAIM",
                    "flagged",
                    "signature",
                    "Unsigned VerificationReceipt claims evidence that needs a signed Witness proof",
                )
            )
        if has_signature:
            trusted_arg = pubkey_policy.as_trusted_arg(receipt.daemon_id)
            if verify_receipt_signature(
                receipt,
                trusted_pubkeys=trusted_arg,
                expected_patch_sha256=actual_patch_sha,
                expected_command_sha256=expected_command_sha,
                require_signed=pubkey_policy.required,
                allow_unpinned_pubkeys=not pubkey_policy.required,
            ):
                # Anyone can sign with a key of their own, so only a pinned key verifies.
                sig_states.add("verified" if pubkey_policy.required else "unpinned")
                if not pubkey_policy.required and (
                    receipt.verdict is Verdict.PASS or status == "promoted_or_passing"
                ):
                    incomplete.append(
                        AuditFinding(
                            "UNPINNED_WITNESS_PUBKEY",
                            "incomplete",
                            "signature",
                            "VerificationReceipt signature is valid, but no Witness pubkey is pinned to trust it",
                        )
                    )
            elif pubkey_policy.required and verify_receipt_signature(
                receipt,
                trusted_pubkeys=None,
                expected_patch_sha256=actual_patch_sha,
                expected_command_sha256=expected_command_sha,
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
            sig_states.add("unsigned" if unsupported else "not_required")

    if "forged" in sig_states:
        sig_status = "forged"
    elif "untrusted_key" in sig_states:
        sig_status = "untrusted_key"
    elif "unsigned" in sig_states:
        sig_status = "unsigned"
    elif "unpinned" in sig_states:
        sig_status = "unpinned"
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

    all_receipt_ids = frozenset(receipts.keys())
    for attempt in sorted(attempts.values(), key=lambda a: (a.problem_id, a.attempt_id)):
        rec = _audit_single_attempt(
            attempt,
            problems.get(attempt.problem_id),
            sorted(
                receipts_by_attempt.get(attempt.attempt_id, ()),
                key=lambda r: r.receipt_id,
            ),
            verdicts_by_attempt.get(attempt.attempt_id, ()),
            all_receipt_ids=all_receipt_ids,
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
