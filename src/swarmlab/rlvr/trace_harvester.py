"""Fail-closed trace harvester for verified SwarmLab RLVR and SFT corpora.

Extracts clean, secret-redacted, deduplicated training records from completed
SwarmLab run directories (``status.json``, ``ledger/``, ``journals/*.jsonl``,
and ``telemetry.sqlite``).

Security and quality invariants:

- Vacuous/empty patches (``patch_diff.strip() == ""``) never enter positive
  splits (``sft_positive`` or ``rlvr_positive``).
- ``worker_error``, ``infra_error``, missing-receipt, and
  ``security_acceptance == False`` attempts never enter positive splits.
- ``sft_positive`` requires ``verdict == "pass"``, ``security_acceptance is True``,
  ``evidence_level >= config.min_evidence_level``,
  ``replicates >= config.min_replicates``, and genuine direction-aware
  improvement over ``baseline_metric`` beyond ``noise_floor_ratio`` (or a
  verified frontier promotion when ``baseline_metric`` is unknown).
- All text fields (``patch_diff``, ``tool_trace``, ``model_id``,
  ``witness_meta``) pass through deterministic secret redaction.
- Output files refuse symlinks and write atomically via temp file + fsync +
  ``os.replace`` with cross-run incremental deduplication.
- Corrupt or truncated journal/ledger/telemetry entries are counted in
  ``HarvestReport.skipped_corrupt`` instead of aborting the harvest.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import sqlite3
import statistics
import sys
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal, cast
from urllib.parse import quote

from swarmlab.contracts import EvidenceLevel, MetricDirection, Verdict

__all__ = [
    "DEFAULT_MAX_PATCH_BYTES",
    "DEFAULT_MAX_TRACE_EVENTS",
    "DEFAULT_MAX_TRACE_FIELD_CHARS",
    "DEFAULT_MIN_EVIDENCE_LEVEL",
    "DEFAULT_MIN_REPLICATES",
    "DEFAULT_NOISE_FLOOR_RATIO",
    "SCHEMA_VERSION",
    "DirectionKind",
    "HarvestConfig",
    "HarvestReport",
    "HarvestedTrace",
    "SplitKind",
    "build_parser",
    "compute_record_id",
    "harvest_run",
    "harvest_runs",
    "harvest_to_jsonl",
    "load_existing_record_ids",
    "main",
    "redact_secrets",
]

SCHEMA_VERSION: Final[int] = 1
DEFAULT_NOISE_FLOOR_RATIO: Final[float] = 0.005
DEFAULT_MIN_REPLICATES: Final[int] = 3
DEFAULT_MIN_EVIDENCE_LEVEL: Final[int] = int(EvidenceLevel.LIMITED)
DEFAULT_MAX_PATCH_BYTES: Final[int] = 262_144
DEFAULT_MAX_TRACE_EVENTS: Final[int] = 256
DEFAULT_MAX_TRACE_FIELD_CHARS: Final[int] = 2048

type SplitKind = Literal["sft_positive", "rlvr_positive", "rlvr_negative"]
type DirectionKind = Literal["minimize", "maximize"]

_VALID_SPLITS: Final[frozenset[str]] = frozenset({"sft_positive", "rlvr_positive", "rlvr_negative"})
_VALID_DIRECTIONS: Final[frozenset[str]] = frozenset(
    {MetricDirection.MINIMIZE.value, MetricDirection.MAXIMIZE.value}
)
_INFRA_ERROR_STATUSES: Final[frozenset[str]] = frozenset(
    {
        "worker_error",
        "infra_error",
        "llm_error",
        "witness_unavailable",
        "error",
        "no_patch",
        "budget_exhausted",
    }
)
_VERIFIED_NEGATIVE_VERDICTS: Final[frozenset[str]] = frozenset(
    {
        Verdict.FAIL.value,
        Verdict.TIMEOUT.value,
        Verdict.REJECTED_VACUOUS.value,
    }
)
_NEGATIVE_REWARDS: Final[dict[str, float]] = {
    Verdict.REJECTED_HOSTILE.value: -1.0,
    Verdict.REJECTED_VACUOUS.value: -0.75,
    Verdict.FAIL.value: -0.5,
    Verdict.TIMEOUT.value: -0.5,
    "screen_rejected": -0.25,
}
_REDACTED: Final[str] = "[REDACTED]"
_MAX_REDACT_PASSES: Final[int] = 8
_MAX_READ_FILE_BYTES: Final[int] = 64 * 1024 * 1024

# Assemble secret-shaped regex literals via concatenation so static hygiene
# scanners (scripts/arch_lint.py) never see a raw credential prefix in source.
_REDACT_RULES: Final[tuple[tuple[re.Pattern[str], str], ...]] = (
    # Private key PEM blocks first.
    (
        re.compile(
            r"-----BEGIN "
            + r"(?:[A-Z0-9]+ )*PRIVATE KEY-----[\s\S]*?"
            + r"-----END "
            + r"(?:[A-Z0-9]+ )*PRIVATE KEY-----"
        ),
        _REDACTED,
    ),
    # Authorization header values (Bearer, Basic, Token, or bare credential).
    (
        re.compile(
            r"(?i)(Authorization[ \t]*:[ \t]*)(?!\[REDACTED\])"
            r"(?:(?:Bearer|Basic|Token)[ \t]+)?[^\s\r\n,;\"'`]+"
        ),
        r"\1" + _REDACTED,
    ),
    # SwarmLab worker auth header (either ':' or '=' separator).
    (
        re.compile(
            r"(?i)(X-Swarmlab-Worker-Token[ \t]*[:=][ \t]*)(?!\[REDACTED\])[^\s\r\n,;\"'`]+"
        ),
        r"\1" + _REDACTED,
    ),
    # Standalone Bearer tokens outside an Authorization header.
    (
        re.compile(r"(?i)\bBearer[ \t]+(?!\[REDACTED\])[A-Za-z0-9._~+/=-]{8,}"),
        _REDACTED,
    ),
    # Anthropic / OpenAI API keys.
    (
        re.compile(
            r"(?<![A-Za-z0-9_])"
            + r"sk"
            + r"-(?:ant-[A-Za-z0-9_-]{8,}|(?:proj-|live-|test-)?[A-Za-z0-9_-]{10,})"
        ),
        _REDACTED,
    ),
    # GitHub personal access and OAuth tokens.
    (
        re.compile(
            r"(?<![A-Za-z0-9_])(?:"
            + r"gh"
            + r"[pousr]_[A-Za-z0-9]{10,}|"
            + r"github"
            + r"_pat_[A-Za-z0-9_]{12,})"
        ),
        _REDACTED,
    ),
    # Slack tokens.
    (
        re.compile(r"\b" + r"xox" + r"[abprs]-[A-Za-z0-9-]+"),
        _REDACTED,
    ),
    # Google API keys.
    (
        re.compile(r"(?<![A-Za-z0-9_])" + r"AI" + r"za[0-9A-Za-z_-]{16,}"),
        _REDACTED,
    ),
    # AWS access key IDs.
    (
        re.compile(r"(?<![A-Z0-9])" + r"AK" + r"IA[0-9A-Z]{16}(?![A-Z0-9])"),
        _REDACTED,
    ),
    # JWTs.
    (
        re.compile(r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+"),
        _REDACTED,
    ),
    # Explicit credential key=value assignments (api_key=, secret=, password=, etc.).
    (
        re.compile(
            r"""(?i)(\b(?:api_key|apikey|access_token|auth_token|worker_token|secret|password)"""
            r"""[ \t]*=[ \t]*)(?!\[REDACTED\])"""
            r"""(?:"[^"\r\n]+"|'[^'\r\n]+'|[^\s;&,'"`]{6,})"""
        ),
        r"\1" + _REDACTED,
    ),
    # Hex or high-entropy values assigned to token=.
    (
        re.compile(
            r"""(?i)(\btoken[ \t]*=[ \t]*)(?!\[REDACTED\])"""
            r"""(?:"[A-Za-z0-9._~+/=-]{8,}"|'[A-Za-z0-9._~+/=-]{8,}'|"""
            r"""[0-9a-fA-F]{8,}\b|[A-Za-z0-9._~+/=-]{16,})"""
        ),
        r"\1" + _REDACTED,
    ),
)


def redact_secrets(text: str, extra_secrets: Sequence[str] = ()) -> str:
    """Deterministically redact credentials, tokens, and caller secrets from text.

    Replaces matched secrets with ``[REDACTED]``. Calling this function on
    already-redacted text is idempotent.
    """
    if not text:
        return text
    current = text
    cleaned_extras = sorted(
        {secret for secret in extra_secrets if secret},
        key=len,
        reverse=True,
    )
    for _ in range(_MAX_REDACT_PASSES):
        previous = current
        for secret in cleaned_extras:
            if secret in current:
                current = current.replace(secret, _REDACTED)
        for pattern, replacement in _REDACT_RULES:
            current = pattern.sub(replacement, current)
        if current == previous:
            return current
    return current


def _redact_obj(
    value: object,
    extra_secrets: Sequence[str],
    *,
    max_str_chars: int,
) -> object:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        redacted = redact_secrets(value, extra_secrets)
        if len(redacted) > max_str_chars:
            return redacted[: max_str_chars - 15] + "... [TRUNCATED]"
        return redacted
    if isinstance(value, Mapping):
        mapping = cast(Mapping[object, object], value)
        out: dict[str, object] = {}
        for k, v in mapping.items():
            key_str = redact_secrets(str(k), extra_secrets)
            out[key_str] = _redact_obj(v, extra_secrets, max_str_chars=max_str_chars)
        return out
    if isinstance(value, (list, tuple)):
        seq = cast(Sequence[object], value)
        return [_redact_obj(item, extra_secrets, max_str_chars=max_str_chars) for item in seq]
    redacted = redact_secrets(str(value), extra_secrets)
    if len(redacted) > max_str_chars:
        return redacted[: max_str_chars - 15] + "... [TRUNCATED]"
    return redacted


def _truncate_utf8(text: str, max_bytes: int) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    suffix = "\n... [TRUNCATED]"
    suffix_bytes = suffix.encode("utf-8")
    budget = max(0, max_bytes - len(suffix_bytes))
    trimmed = encoded[:budget].decode("utf-8", errors="ignore")
    return trimmed + suffix


def compute_record_id(attempt_id: str, receipt_id: str | None, run_id: str) -> str:
    """Compute a deterministic SHA-256 record identifier for cross-run deduplication."""
    payload = json.dumps(
        [attempt_id, receipt_id or "", run_id],
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _is_finite_float(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _as_dict(value: object) -> dict[str, object] | None:
    if isinstance(value, dict):
        return cast(dict[str, object], value)
    return None


def _as_list(value: object) -> list[object] | None:
    if isinstance(value, list):
        return cast(list[object], value)
    return None


def _as_str(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _as_nonempty_str(value: object) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _as_int(value: object) -> int | None:
    return value if type(value) is int else None


def _as_bool(value: object) -> bool | None:
    return value if isinstance(value, bool) else None


def _as_finite_float(value: object) -> float | None:
    if _is_finite_float(value):
        return float(cast(int | float, value))
    return None


def _parse_iso_utc(raw: str | None) -> datetime:
    if not raw:
        return datetime.min.replace(tzinfo=UTC)
    text = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return datetime.min.replace(tzinfo=UTC)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


@dataclass(frozen=True)
class HarvestConfig:
    """Configuration controlling trace harvesting, quality gates, and redaction."""

    baseline_metric: float | None = None
    direction: DirectionKind | None = None
    noise_floor_ratio: float = DEFAULT_NOISE_FLOOR_RATIO
    min_replicates: int = DEFAULT_MIN_REPLICATES
    min_evidence_level: int = DEFAULT_MIN_EVIDENCE_LEVEL
    include_non_improving: bool = True
    include_negatives: bool = False
    extra_secrets: tuple[str, ...] = ()
    max_patch_bytes: int = DEFAULT_MAX_PATCH_BYTES
    max_trace_events: int = DEFAULT_MAX_TRACE_EVENTS
    max_trace_field_chars: int = DEFAULT_MAX_TRACE_FIELD_CHARS

    def __post_init__(self) -> None:
        if self.baseline_metric is not None and not _is_finite_float(self.baseline_metric):
            raise ValueError(f"baseline_metric must be finite, got {self.baseline_metric!r}")
        if self.direction is not None and self.direction not in _VALID_DIRECTIONS:
            raise ValueError(f"direction must be one of {sorted(_VALID_DIRECTIONS)}")
        if not _is_finite_float(self.noise_floor_ratio) or self.noise_floor_ratio < 0.0:
            raise ValueError("noise_floor_ratio must be finite and >= 0.0")
        if type(self.min_replicates) is not int or self.min_replicates < 1:
            raise ValueError("min_replicates must be an integer >= 1")
        if type(self.min_evidence_level) is not int or not (0 <= self.min_evidence_level <= 4):
            raise ValueError("min_evidence_level must be an integer in 0..4")
        if type(self.include_non_improving) is not bool:
            raise ValueError("include_non_improving must be a bool")
        if type(self.include_negatives) is not bool:
            raise ValueError("include_negatives must be a bool")
        if type(self.max_patch_bytes) is not int or self.max_patch_bytes < 64:
            raise ValueError("max_patch_bytes must be an integer >= 64")
        if type(self.max_trace_events) is not int or self.max_trace_events < 1:
            raise ValueError("max_trace_events must be an integer >= 1")
        if type(self.max_trace_field_chars) is not int or self.max_trace_field_chars < 64:
            raise ValueError("max_trace_field_chars must be an integer >= 64")


@dataclass(frozen=True)
class HarvestedTrace:
    """Verified, secret-redacted RLVR or SFT training record."""

    record_id: str
    run_id: str
    problem_id: str
    attempt_id: str
    receipt_id: str | None
    model_id: str | None
    base_sha: str | None
    split: SplitKind
    verdict: str
    evidence_level: int
    replicates: int
    promoted: bool
    metric: float | None
    baseline_metric: float | None
    delta_pct: float | None
    reward: float
    patch_diff: str
    tool_trace: tuple[dict[str, object], ...]
    witness_meta: dict[str, object]
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version: {self.schema_version!r}")
        if not self.record_id or not self.run_id or not self.problem_id or not self.attempt_id:
            raise ValueError("record_id, run_id, problem_id, and attempt_id must be non-empty")
        if self.split not in _VALID_SPLITS:
            raise ValueError(f"invalid split: {self.split!r}")
        if not self.verdict:
            raise ValueError("verdict must be non-empty")
        if type(self.evidence_level) is not int or self.evidence_level < 0:
            raise ValueError("evidence_level must be a non-negative int")
        if type(self.replicates) is not int or self.replicates < 0:
            raise ValueError("replicates must be a non-negative int")
        if type(self.promoted) is not bool:
            raise ValueError("promoted must be a bool")
        for label, val in (
            ("metric", self.metric),
            ("baseline_metric", self.baseline_metric),
            ("delta_pct", self.delta_pct),
        ):
            if val is not None and not _is_finite_float(val):
                raise ValueError(f"{label} must be finite or None, got {val!r}")
        if not _is_finite_float(self.reward) or not (-1.0 <= self.reward <= 1.0):
            raise ValueError(f"reward must be finite and in [-1.0, 1.0], got {self.reward!r}")
        if self.split in ("sft_positive", "rlvr_positive"):
            if not self.patch_diff.strip():
                raise ValueError(f"vacuous patch_diff is forbidden in split {self.split!r}")
            if self.receipt_id is None:
                raise ValueError(f"receipt_id is required in split {self.split!r}")
            if self.verdict != Verdict.PASS.value:
                raise ValueError(f"verdict must be 'pass' in split {self.split!r}")
            if self.witness_meta.get("security_acceptance") is not True:
                raise ValueError(f"security_acceptance must be True in split {self.split!r}")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "record_id": self.record_id,
            "run_id": self.run_id,
            "problem_id": self.problem_id,
            "attempt_id": self.attempt_id,
            "receipt_id": self.receipt_id,
            "model_id": self.model_id,
            "base_sha": self.base_sha,
            "split": self.split,
            "verdict": self.verdict,
            "evidence_level": self.evidence_level,
            "replicates": self.replicates,
            "promoted": self.promoted,
            "metric": self.metric,
            "baseline_metric": self.baseline_metric,
            "delta_pct": self.delta_pct,
            "reward": self.reward,
            "patch_diff": self.patch_diff,
            "tool_trace": [dict(entry) for entry in self.tool_trace],
            "witness_meta": dict(self.witness_meta),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, allow_nan=False)


@dataclass(frozen=True)
class HarvestReport:
    """Structured counters summarizing a trace harvest run."""

    runs_scanned: int = 0
    records_written: int = 0
    sft_positive: int = 0
    rlvr_positive: int = 0
    rlvr_negative: int = 0
    duplicates_skipped: int = 0
    rejected_vacuous: int = 0
    rejected_unverified: int = 0
    skipped_corrupt: int = 0
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "runs_scanned": self.runs_scanned,
            "records_written": self.records_written,
            "sft_positive": self.sft_positive,
            "rlvr_positive": self.rlvr_positive,
            "rlvr_negative": self.rlvr_negative,
            "duplicates_skipped": self.duplicates_skipped,
            "rejected_vacuous": self.rejected_vacuous,
            "rejected_unverified": self.rejected_unverified,
            "skipped_corrupt": self.skipped_corrupt,
        }


@dataclass
class _MutableCounters:
    runs_scanned: int = 0
    records_written: int = 0
    sft_positive: int = 0
    rlvr_positive: int = 0
    rlvr_negative: int = 0
    duplicates_skipped: int = 0
    rejected_vacuous: int = 0
    rejected_unverified: int = 0
    skipped_corrupt: int = 0

    def freeze(self) -> HarvestReport:
        return HarvestReport(
            runs_scanned=self.runs_scanned,
            records_written=self.records_written,
            sft_positive=self.sft_positive,
            rlvr_positive=self.rlvr_positive,
            rlvr_negative=self.rlvr_negative,
            duplicates_skipped=self.duplicates_skipped,
            rejected_vacuous=self.rejected_vacuous,
            rejected_unverified=self.rejected_unverified,
            skipped_corrupt=self.skipped_corrupt,
        )


@dataclass(frozen=True)
class _ParsedReceipt:
    receipt_id: str
    attempt_id: str
    problem_id: str
    verdict: str
    metric_value: float | None
    evidence_level: int
    security_acceptance: bool
    verified_at: datetime
    failure_reason: str | None


@dataclass(frozen=True)
class _ParsedAttempt:
    attempt_id: str
    problem_id: str
    base_sha: str | None
    model_id: str | None
    patch_diff: str
    metadata: dict[str, str]


@dataclass(frozen=True)
class _ProblemMeta:
    problem_id: str
    direction: DirectionKind
    baseline_metric: float | None
    base_sha: str | None


@dataclass
class _TelemetryIndex:
    run_id: str | None = None
    attempt_to_rollout: dict[str, str] | None = None
    oracle_by_attempt: dict[str, dict[str, object]] | None = None
    leg_by_attempt: dict[str, dict[str, object]] | None = None
    screen_by_attempt: dict[str, dict[str, object]] | None = None
    model_by_rollout: dict[str, str] | None = None
    trace_by_rollout: dict[str, list[dict[str, object]]] | None = None
    trace_by_attempt: dict[str, list[dict[str, object]]] | None = None

    def __post_init__(self) -> None:
        if self.attempt_to_rollout is None:
            self.attempt_to_rollout = {}
        if self.oracle_by_attempt is None:
            self.oracle_by_attempt = {}
        if self.leg_by_attempt is None:
            self.leg_by_attempt = {}
        if self.screen_by_attempt is None:
            self.screen_by_attempt = {}
        if self.model_by_rollout is None:
            self.model_by_rollout = {}
        if self.trace_by_rollout is None:
            self.trace_by_rollout = {}
        if self.trace_by_attempt is None:
            self.trace_by_attempt = {}


def _read_text_nofollow(path: Path, *, max_bytes: int = _MAX_READ_FILE_BYTES) -> str:
    if path.is_symlink():
        raise ValueError(f"refusing symlink path: {path}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 65_536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"file exceeds maximum read size ({max_bytes} bytes): {path}")
            chunks.append(chunk)
        return b"".join(chunks).decode("utf-8", errors="replace")
    finally:
        os.close(fd)


def _load_json_object(path: Path, counters: _MutableCounters) -> dict[str, object] | None:
    if path.is_symlink() or not path.is_file():
        return None
    try:
        raw = _read_text_nofollow(path)
        parsed: object = json.loads(raw)
    except (OSError, ValueError):
        counters.skipped_corrupt += 1
        return None
    obj = _as_dict(parsed)
    if obj is None:
        counters.skipped_corrupt += 1
        return None
    return obj


def _load_problems(ledger_dir: Path, counters: _MutableCounters) -> dict[str, _ProblemMeta]:
    problems: dict[str, _ProblemMeta] = {}
    problems_dir = ledger_dir / "problems"
    if problems_dir.is_symlink() or not problems_dir.is_dir():
        return problems
    for entry in sorted(problems_dir.glob("*.json")):
        obj = _load_json_object(entry, counters)
        if obj is None:
            continue
        problem_id = _as_nonempty_str(obj.get("problem_id"))
        if problem_id is None:
            counters.skipped_corrupt += 1
            continue
        verifier = _as_dict(obj.get("verifier"))
        raw_dir = _as_str(verifier.get("direction")) if verifier else None
        direction: DirectionKind = (
            cast(DirectionKind, raw_dir)
            if raw_dir in _VALID_DIRECTIONS
            else MetricDirection.MINIMIZE.value
        )
        baseline = _as_finite_float(obj.get("baseline_metric"))
        base_sha = _as_nonempty_str(obj.get("base_sha"))
        problems[problem_id] = _ProblemMeta(
            problem_id=problem_id,
            direction=direction,
            baseline_metric=baseline,
            base_sha=base_sha,
        )
    return problems


def _load_attempts(ledger_dir: Path, counters: _MutableCounters) -> dict[str, _ParsedAttempt]:
    attempts: dict[str, _ParsedAttempt] = {}
    attempts_dir = ledger_dir / "attempts"
    if attempts_dir.is_symlink() or not attempts_dir.is_dir():
        return attempts
    for entry in sorted(attempts_dir.glob("*.json")):
        obj = _load_json_object(entry, counters)
        if obj is None:
            continue
        attempt_id = _as_nonempty_str(obj.get("attempt_id"))
        problem_id = _as_nonempty_str(obj.get("problem_id"))
        patch_diff = _as_str(obj.get("patch_diff"))
        if attempt_id is None or problem_id is None or patch_diff is None:
            counters.skipped_corrupt += 1
            continue
        base_sha = _as_nonempty_str(obj.get("base_sha"))
        model_obj = _as_dict(obj.get("model"))
        model_id = _as_nonempty_str(model_obj.get("model_name")) if model_obj else None
        raw_meta = _as_dict(obj.get("metadata")) or {}
        metadata: dict[str, str] = {}
        for k, v in raw_meta.items():
            if isinstance(v, str):
                metadata[k] = v
            elif v is not None:
                metadata[k] = str(v)
        attempts[attempt_id] = _ParsedAttempt(
            attempt_id=attempt_id,
            problem_id=problem_id,
            base_sha=base_sha,
            model_id=model_id,
            patch_diff=patch_diff,
            metadata=metadata,
        )
    return attempts


def _load_receipts(ledger_dir: Path, counters: _MutableCounters) -> dict[str, list[_ParsedReceipt]]:
    by_attempt: dict[str, list[_ParsedReceipt]] = {}
    seen_receipts: set[str] = set()
    receipts_dir = ledger_dir / "receipts"
    if receipts_dir.is_symlink() or not receipts_dir.is_dir():
        return by_attempt
    for entry in sorted(receipts_dir.glob("*.json")):
        obj = _load_json_object(entry, counters)
        if obj is None:
            continue
        receipt_id = _as_nonempty_str(obj.get("receipt_id"))
        attempt_id = _as_nonempty_str(obj.get("attempt_id"))
        problem_id = _as_nonempty_str(obj.get("problem_id"))
        verdict = _as_nonempty_str(obj.get("verdict"))
        evidence_level = _as_int(obj.get("evidence_level"))
        security_acceptance = _as_bool(obj.get("security_acceptance"))
        if (
            receipt_id is None
            or attempt_id is None
            or problem_id is None
            or verdict is None
            or evidence_level is None
            or evidence_level < 0
            or security_acceptance is None
        ):
            counters.skipped_corrupt += 1
            continue
        if receipt_id in seen_receipts:
            continue
        seen_receipts.add(receipt_id)
        metric_value = _as_finite_float(obj.get("metric_value"))
        if obj.get("metric_value") is not None and metric_value is None:
            counters.skipped_corrupt += 1
            continue
        verified_at = _parse_iso_utc(_as_str(obj.get("verified_at")))
        failure_reason = _as_str(obj.get("failure_reason"))
        by_attempt.setdefault(attempt_id, []).append(
            _ParsedReceipt(
                receipt_id=receipt_id,
                attempt_id=attempt_id,
                problem_id=problem_id,
                verdict=verdict,
                metric_value=metric_value,
                evidence_level=evidence_level,
                security_acceptance=security_acceptance,
                verified_at=verified_at,
                failure_reason=failure_reason,
            )
        )
    for receipts in by_attempt.values():
        receipts.sort(key=lambda r: (r.verified_at, r.receipt_id))
    return by_attempt


def _load_trajectory_steps(
    ledger_dir: Path, counters: _MutableCounters
) -> dict[str, list[dict[str, object]]]:
    steps_by_attempt: dict[str, list[dict[str, object]]] = {}
    traj_dir = ledger_dir / "trajectories"
    if traj_dir.is_symlink() or not traj_dir.is_dir():
        return steps_by_attempt
    for entry in sorted(traj_dir.glob("*.jsonl")):
        if entry.is_symlink() or not entry.is_file():
            continue
        try:
            text = _read_text_nofollow(entry)
        except (OSError, ValueError):
            counters.skipped_corrupt += 1
            continue
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                parsed: object = json.loads(line)
            except ValueError:
                counters.skipped_corrupt += 1
                continue
            obj = _as_dict(parsed)
            if obj is None:
                counters.skipped_corrupt += 1
                continue
            attempt_id = _as_nonempty_str(obj.get("attempt_id"))
            steps_raw = _as_list(obj.get("steps"))
            if attempt_id is None or steps_raw is None:
                continue
            bucket = steps_by_attempt.setdefault(attempt_id, [])
            for item in steps_raw:
                step = _as_dict(item)
                if step is None:
                    continue
                tool_name = _as_nonempty_str(step.get("tool_name"))
                if tool_name is None:
                    continue
                normalized: dict[str, object] = {
                    "source": "trajectory",
                    "kind": "tool_step",
                    "step_index": _as_int(step.get("step_index")),
                    "tool": tool_name,
                    "input_summary": _as_str(step.get("input_summary")) or "",
                    "output_summary": _as_str(step.get("output_summary")) or "",
                    "exit_code": _as_int(step.get("exit_code")),
                    "duration_ms": _as_int(step.get("duration_ms")),
                }
                bucket.append(normalized)
    return steps_by_attempt


def _load_status_metadata(
    run_dir: Path, counters: _MutableCounters
) -> tuple[str | None, dict[str, dict[str, object]], set[str]]:
    """Return ``(run_id, leg_by_attempt, frontier_best_attempts)`` from status.json."""
    status_path = run_dir / "status.json"
    if not status_path.exists() and not status_path.is_symlink():
        return None, {}, set()
    obj = _load_json_object(status_path, counters)
    if obj is None:
        return None, {}, set()
    run_id = _as_nonempty_str(obj.get("run_id"))
    leg_by_attempt: dict[str, dict[str, object]] = {}
    summary = _as_dict(obj.get("summary"))
    if summary is not None:
        legs = _as_list(summary.get("legs"))
        if legs is not None:
            for item in legs:
                leg = _as_dict(item)
                if leg is None:
                    continue
                attempt_id = _as_nonempty_str(leg.get("attempt_id"))
                if attempt_id is not None:
                    leg_by_attempt[attempt_id] = leg
    frontier_best: set[str] = set()
    cluster_state = _as_dict(obj.get("cluster_state"))
    if cluster_state is not None:
        frontier = _as_list(cluster_state.get("frontier"))
        if frontier is not None:
            for item in frontier:
                entry = _as_dict(item)
                if entry is None:
                    continue
                best_id = _as_nonempty_str(entry.get("best_attempt_id"))
                if best_id is not None:
                    frontier_best.add(best_id)
    return run_id, leg_by_attempt, frontier_best


def _open_sqlite_readonly(db_path: Path) -> sqlite3.Connection:
    encoded = quote(str(db_path))
    try:
        return sqlite3.connect(f"file:{encoded}?mode=ro", uri=True)
    except sqlite3.OperationalError:
        return sqlite3.connect(f"file:{encoded}?mode=ro&immutable=1", uri=True)


def _classify_telemetry_trace_event(
    kind: str,
    payload: dict[str, object],
    *,
    seq: int | None,
    ts_ms: int | None,
) -> dict[str, object] | None:
    payload_event = _as_str(payload.get("event")) or ""
    payload_name = _as_str(payload.get("name")) or ""

    if kind == "tool.exec":
        return {
            "source": "telemetry",
            "kind": "tool.exec",
            "seq": seq,
            "ts_ms": ts_ms,
            "tool": _as_str(payload.get("tool")),
            "category": _as_str(payload.get("category")),
            "exit_code": _as_int(payload.get("exit_code")),
            "ok": _as_bool(payload.get("ok")),
            "duration_ms": _as_int(payload.get("duration_ms")),
        }

    is_referee_verdict = (
        kind == "referee.verdict"
        or payload_event == "referee.verdict"
        or payload_name.startswith("referee_verdict")
    )
    if is_referee_verdict:
        return {
            "source": "telemetry",
            "kind": "referee.verdict",
            "seq": seq,
            "ts_ms": ts_ms,
            "turn": _as_int(payload.get("turn")),
            "action": _as_str(payload.get("action")),
            "stop": _as_bool(payload.get("stop")),
            "gate": _as_str(payload.get("gate")),
            "confidence": _as_int(payload.get("confidence")),
            "reason": _as_str(payload.get("reason")),
        }

    is_referee_error = (
        kind == "referee.error"
        or payload_event == "referee.error"
        or payload_name == "referee_error"
    )
    if is_referee_error:
        return {
            "source": "telemetry",
            "kind": "referee.error",
            "seq": seq,
            "ts_ms": ts_ms,
            "turn": _as_int(payload.get("turn")),
            "error": _as_str(payload.get("error")),
            "detail": _as_str(payload.get("detail")),
        }

    is_witness_screen = (
        kind == "witness.screen"
        or payload_event == "witness.screen"
        or payload_name.startswith("witness_screen")
    )
    if is_witness_screen:
        return {
            "source": "telemetry",
            "kind": "witness.screen",
            "seq": seq,
            "ts_ms": ts_ms,
            "passed": _as_bool(payload.get("passed")),
            "escalated": _as_bool(payload.get("escalated")),
            "metric": _as_finite_float(payload.get("metric")),
            "reference": _as_finite_float(payload.get("reference")),
            "reason": _as_str(payload.get("reason")),
            "node": _as_str(payload.get("node")),
        }

    if kind == "oracle.verdict":
        return {
            "source": "telemetry",
            "kind": "oracle.verdict",
            "seq": seq,
            "ts_ms": ts_ms,
            "verdict": _as_str(payload.get("verdict")),
            "receipt_id": _as_str(payload.get("receipt_id")),
            "metric_value": _as_finite_float(payload.get("metric_value")),
            "replicates": _as_int(payload.get("replicates")),
            "promoted": _as_bool(payload.get("promoted")),
            "evidence_level": _as_int(payload.get("evidence_level")),
            "security_acceptance": _as_bool(payload.get("security_acceptance")),
        }

    return None


def _load_telemetry(run_dir: Path, counters: _MutableCounters) -> _TelemetryIndex:
    index = _TelemetryIndex()
    db_path = run_dir / "telemetry.sqlite"
    if db_path.is_symlink() or not db_path.is_file():
        return index
    assert index.attempt_to_rollout is not None
    assert index.oracle_by_attempt is not None
    assert index.leg_by_attempt is not None
    assert index.screen_by_attempt is not None
    assert index.model_by_rollout is not None
    assert index.trace_by_rollout is not None
    assert index.trace_by_attempt is not None

    try:
        with contextlib.closing(_open_sqlite_readonly(db_path)) as con:
            try:
                run_row = con.execute("SELECT run_id FROM runs LIMIT 1").fetchone()
                if run_row and isinstance(run_row[0], str) and run_row[0].strip():
                    index.run_id = run_row[0].strip()
            except sqlite3.DatabaseError:
                pass
            rows = con.execute(
                "SELECT seq, kind, event_json FROM events ORDER BY seq ASC"
            ).fetchall()
    except sqlite3.DatabaseError:
        counters.skipped_corrupt += 1
        return index

    for row in rows:
        if len(row) != 3:
            counters.skipped_corrupt += 1
            continue
        seq_raw, kind_raw, event_json_raw = row
        if not isinstance(kind_raw, str) or not isinstance(event_json_raw, str):
            counters.skipped_corrupt += 1
            continue
        try:
            parsed: object = json.loads(event_json_raw)
        except ValueError:
            counters.skipped_corrupt += 1
            continue
        event_obj = _as_dict(parsed)
        if event_obj is None:
            counters.skipped_corrupt += 1
            continue
        payload = _as_dict(event_obj.get("payload")) or {}
        seq = _as_int(seq_raw) if _as_int(seq_raw) is not None else _as_int(event_obj.get("seq"))
        ts_ms = _as_int(event_obj.get("ts_ms"))
        if index.run_id is None:
            ev_run_id = _as_nonempty_str(event_obj.get("run_id"))
            if ev_run_id is not None:
                index.run_id = ev_run_id

        rollout_id = _as_nonempty_str(payload.get("rollout_id")) or _as_nonempty_str(
            payload.get("leg_id")
        )
        attempt_id = _as_nonempty_str(payload.get("attempt_id"))
        model_id = _as_nonempty_str(event_obj.get("model_id"))

        if rollout_id is not None and model_id is not None:
            index.model_by_rollout.setdefault(rollout_id, model_id)
        if attempt_id is not None and rollout_id is not None:
            index.attempt_to_rollout[attempt_id] = rollout_id

        if kind_raw == "oracle.verdict" and attempt_id is not None:
            index.oracle_by_attempt[attempt_id] = payload
        elif kind_raw == "leg.completed" and attempt_id is not None:
            index.leg_by_attempt[attempt_id] = payload
        elif (
            kind_raw == "witness.screen"
            or _as_str(payload.get("event")) == "witness.screen"
            or (_as_str(payload.get("name")) or "").startswith("witness_screen")
        ) and attempt_id is not None:
            index.screen_by_attempt[attempt_id] = payload

        trace_entry = _classify_telemetry_trace_event(kind_raw, payload, seq=seq, ts_ms=ts_ms)
        if trace_entry is not None:
            if rollout_id is not None:
                index.trace_by_rollout.setdefault(rollout_id, []).append(trace_entry)
            elif attempt_id is not None:
                index.trace_by_attempt.setdefault(attempt_id, []).append(trace_entry)

    return index


def _load_journals(run_dir: Path, counters: _MutableCounters) -> dict[str, list[dict[str, object]]]:
    """Read ``journals/*.jsonl`` keyed by filename stem (rollout_id or attempt_id)."""
    journals: dict[str, list[dict[str, object]]] = {}
    journals_dir = run_dir / "journals"
    if journals_dir.is_symlink() or not journals_dir.is_dir():
        return journals
    for entry in sorted(journals_dir.glob("*.jsonl")):
        if entry.is_symlink() or not entry.is_file():
            continue
        try:
            text = _read_text_nofollow(entry)
        except (OSError, ValueError):
            counters.skipped_corrupt += 1
            continue
        events: list[dict[str, object]] = []
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                parsed: object = json.loads(line)
            except ValueError:
                counters.skipped_corrupt += 1
                continue
            obj = _as_dict(parsed)
            if obj is None:
                counters.skipped_corrupt += 1
                continue
            normalized: dict[str, object] = {"source": "journal"}
            for key in (
                "event",
                "kind",
                "turn",
                "call_id",
                "tool",
                "command_sha256",
                "executed",
                "exit_code",
                "action",
                "stop",
                "gate",
                "confidence",
                "reason",
                "passed",
                "escalated",
                "metric",
                "ts",
                "detail",
            ):
                if key in obj:
                    normalized[key] = obj[key]
            # Preserve any extra string/scalar detail fields if no standard event key matched.
            if len(normalized) == 1:
                for k, v in obj.items():
                    normalized[k] = v
            events.append(normalized)
        journals[entry.stem] = events
    return journals


def _compute_improvement(
    *,
    metric: float,
    baseline_metric: float,
    direction: DirectionKind,
    noise_floor_ratio: float,
) -> tuple[bool, float | None, float]:
    """Return ``(genuinely_improved, delta_pct, improvement_ratio)``."""
    raw_delta = (
        baseline_metric - metric
        if direction == MetricDirection.MINIMIZE.value
        else metric - baseline_metric
    )
    if not math.isfinite(raw_delta):
        return False, None, 0.0
    if baseline_metric == 0.0:
        if raw_delta == 0.0:
            return False, 0.0, 0.0
        improved = raw_delta > noise_floor_ratio
        return improved, None, raw_delta
    ratio = raw_delta / abs(baseline_metric)
    if not math.isfinite(ratio):
        return False, None, 0.0
    delta_pct = ratio * 100.0
    if not math.isfinite(delta_pct):
        delta_pct = None
    improved = ratio > noise_floor_ratio
    return improved, delta_pct, ratio


def _compute_positive_reward(
    *,
    improvement_ratio: float | None,
    baseline_metric: float | None,
    raw_delta: float | None,
) -> float:
    """Compute a smooth, monotonic, strictly finite reward in ``(0.1, 1.0]``."""
    if baseline_metric is None:
        return 0.5
    if baseline_metric == 0.0:
        magnitude = abs(raw_delta) if raw_delta is not None and raw_delta > 0.0 else 0.0
        reward = 0.1 + 0.9 * (1.0 - math.exp(-min(magnitude, 50.0)))
    else:
        ratio = (
            improvement_ratio if improvement_ratio is not None and improvement_ratio > 0.0 else 0.0
        )
        reward = 0.1 + 0.9 * (1.0 - math.exp(-5.0 * min(ratio, 20.0)))
    return round(min(1.0, max(0.05, reward)), 6)


def _select_canonical_pass_receipt(
    receipts: Sequence[_ParsedReceipt],
    oracle_receipt_id: str | None,
) -> tuple[_ParsedReceipt, float]:
    metrics = [cast(float, r.metric_value) for r in receipts]
    median_metric = float(statistics.median(metrics))
    if oracle_receipt_id is not None:
        for receipt in receipts:
            if receipt.receipt_id == oracle_receipt_id:
                return receipt, median_metric
    canonical = min(
        receipts,
        key=lambda r: (
            abs(cast(float, r.metric_value) - median_metric),
            r.verified_at,
            r.receipt_id,
        ),
    )
    return canonical, median_metric


def _build_tool_trace(
    *,
    attempt_id: str,
    rollout_id: str | None,
    journals: Mapping[str, list[dict[str, object]]],
    telemetry: _TelemetryIndex,
    trajectory_steps: Mapping[str, list[dict[str, object]]],
    config: HarvestConfig,
) -> tuple[dict[str, object], ...]:
    raw_entries: list[dict[str, object]] = []
    if rollout_id is not None and rollout_id in journals:
        raw_entries.extend(journals[rollout_id])
    elif attempt_id in journals:
        raw_entries.extend(journals[attempt_id])

    if telemetry.trace_by_rollout is not None and rollout_id is not None:
        raw_entries.extend(telemetry.trace_by_rollout.get(rollout_id, ()))
    if telemetry.trace_by_attempt is not None:
        raw_entries.extend(telemetry.trace_by_attempt.get(attempt_id, ()))

    if attempt_id in trajectory_steps:
        raw_entries.extend(trajectory_steps[attempt_id])

    bounded = raw_entries[: config.max_trace_events]
    redacted_entries: list[dict[str, object]] = []
    for entry in bounded:
        cleaned = _redact_obj(
            entry,
            config.extra_secrets,
            max_str_chars=config.max_trace_field_chars,
        )
        cleaned_dict = _as_dict(cleaned)
        if cleaned_dict is not None:
            redacted_entries.append(cleaned_dict)
    return tuple(redacted_entries)


def _extract_witness_meta(
    *,
    attempt: _ParsedAttempt,
    oracle_payload: dict[str, object] | None,
    screen_payload: dict[str, object] | None,
    security_acceptance: bool,
    extra_secrets: Sequence[str],
) -> dict[str, object]:
    witness_node: str | None = None
    witness_daemon_id: str | None = None
    if oracle_payload is not None:
        witness_node = _as_nonempty_str(oracle_payload.get("witness_node")) or _as_nonempty_str(
            oracle_payload.get("witness_node_id")
        )
        witness_daemon_id = _as_nonempty_str(oracle_payload.get("witness_daemon_id"))
    if witness_node is None and screen_payload is not None:
        witness_node = _as_nonempty_str(screen_payload.get("node"))
    if witness_daemon_id is None and screen_payload is not None:
        witness_daemon_id = _as_nonempty_str(screen_payload.get("daemon_id"))
    if witness_node is None:
        witness_node = _as_nonempty_str(attempt.metadata.get("witness_node"))
    if witness_daemon_id is None:
        witness_daemon_id = _as_nonempty_str(attempt.metadata.get("witness_daemon_id"))
    return {
        "witness_node": (
            redact_secrets(witness_node, extra_secrets) if witness_node is not None else None
        ),
        "witness_daemon_id": (
            redact_secrets(witness_daemon_id, extra_secrets)
            if witness_daemon_id is not None
            else None
        ),
        "security_acceptance": security_acceptance,
    }


def _harvest_single_run(
    run_dir: Path,
    config: HarvestConfig,
    seen_record_ids: set[str],
    counters: _MutableCounters,
) -> list[HarvestedTrace]:
    if run_dir.is_symlink() or not run_dir.is_dir():
        raise ValueError(f"run_dir must be an existing non-symlink directory: {run_dir}")

    counters.runs_scanned += 1

    status_run_id, status_legs, frontier_best_attempts = _load_status_metadata(run_dir, counters)
    telemetry = _load_telemetry(run_dir, counters)
    journals = _load_journals(run_dir, counters)

    ledger_dir = run_dir / "ledger"
    problems = _load_problems(ledger_dir, counters)
    attempts = _load_attempts(ledger_dir, counters)
    receipts_by_attempt = _load_receipts(ledger_dir, counters)
    trajectory_steps = _load_trajectory_steps(ledger_dir, counters)

    run_id = status_run_id or telemetry.run_id or run_dir.name
    traces: list[HarvestedTrace] = []

    assert telemetry.attempt_to_rollout is not None
    assert telemetry.oracle_by_attempt is not None
    assert telemetry.leg_by_attempt is not None
    assert telemetry.screen_by_attempt is not None
    assert telemetry.model_by_rollout is not None

    for attempt_id in sorted(attempts):
        attempt = attempts[attempt_id]
        problem_meta = problems.get(attempt.problem_id)
        direction: DirectionKind = (
            config.direction
            if config.direction is not None
            else (
                problem_meta.direction
                if problem_meta is not None
                else MetricDirection.MINIMIZE.value
            )
        )
        baseline_metric = (
            config.baseline_metric
            if config.baseline_metric is not None
            else (problem_meta.baseline_metric if problem_meta is not None else None)
        )

        oracle_payload = telemetry.oracle_by_attempt.get(attempt_id)
        leg_payload = telemetry.leg_by_attempt.get(attempt_id) or status_legs.get(attempt_id)
        screen_payload = telemetry.screen_by_attempt.get(attempt_id)

        rollout_id = (
            telemetry.attempt_to_rollout.get(attempt_id)
            or (_as_nonempty_str(leg_payload.get("leg_id")) if leg_payload else None)
            or _as_nonempty_str(attempt.metadata.get("rollout_id"))
            or _as_nonempty_str(attempt.metadata.get("leg_id"))
        )

        meta_run_status = _as_nonempty_str(attempt.metadata.get("run_status")) or ""
        leg_stop_reason = (
            _as_nonempty_str(leg_payload.get("stop_reason")) if leg_payload else None
        ) or ""
        status_leg = status_legs.get(attempt_id)
        status_stop_reason = (
            _as_nonempty_str(status_leg.get("stop_reason")) if status_leg else None
        ) or ""
        observed_statuses = {s for s in (meta_run_status, leg_stop_reason, status_stop_reason) if s}

        # Fail closed on worker/infra errors regardless of any partial artifacts.
        if observed_statuses & _INFRA_ERROR_STATUSES:
            counters.rejected_unverified += 1
            continue

        attempt_receipts = receipts_by_attempt.get(attempt_id, [])

        # Determine whether this attempt is a screen_rejected negative.
        is_screen_rejected = "screen_rejected" in observed_statuses or (
            not attempt_receipts
            and screen_payload is not None
            and _as_bool(screen_payload.get("escalated")) is False
        )

        # Build redacted patch_diff (check vacuity before truncation).
        raw_patch = attempt.patch_diff
        patch_is_vacuous = raw_patch.strip() == ""
        redacted_patch = _truncate_utf8(
            redact_secrets(raw_patch, config.extra_secrets),
            config.max_patch_bytes,
        )

        raw_model_id = attempt.model_id or (
            telemetry.model_by_rollout.get(rollout_id) if rollout_id is not None else None
        )
        model_id = (
            redact_secrets(raw_model_id, config.extra_secrets) if raw_model_id is not None else None
        )
        base_sha = attempt.base_sha or (problem_meta.base_sha if problem_meta is not None else None)

        split: SplitKind | None = None
        final_verdict: str
        final_receipt_id: str | None
        final_evidence_level: int
        final_replicates: int
        final_promoted: bool
        final_metric: float | None
        final_delta_pct: float | None = None
        final_reward: float
        final_security_acceptance: bool

        if is_screen_rejected:
            if not config.include_negatives:
                continue
            if patch_is_vacuous:
                counters.rejected_vacuous += 1
                continue
            split = "rlvr_negative"
            final_verdict = "screen_rejected"
            final_receipt_id = attempt_receipts[0].receipt_id if attempt_receipts else None
            final_evidence_level = attempt_receipts[0].evidence_level if attempt_receipts else 0
            final_replicates = len(attempt_receipts)
            final_promoted = False
            final_metric = (
                _as_finite_float(screen_payload.get("metric"))
                if screen_payload is not None
                else (attempt_receipts[0].metric_value if attempt_receipts else None)
            )
            if final_metric is not None and baseline_metric is not None:
                _, final_delta_pct, _ = _compute_improvement(
                    metric=final_metric,
                    baseline_metric=baseline_metric,
                    direction=direction,
                    noise_floor_ratio=config.noise_floor_ratio,
                )
            final_reward = _NEGATIVE_REWARDS["screen_rejected"]
            final_security_acceptance = (
                attempt_receipts[0].security_acceptance if attempt_receipts else False
            )
        elif not attempt_receipts:
            counters.rejected_unverified += 1
            continue
        else:
            # Classify based on authoritative ledger receipts.
            hostile_receipts = [
                r for r in attempt_receipts if r.verdict == Verdict.REJECTED_HOSTILE.value
            ]
            error_receipts = [r for r in attempt_receipts if r.verdict == Verdict.ERROR.value]
            negative_receipts = [
                r for r in attempt_receipts if r.verdict in _VERIFIED_NEGATIVE_VERDICTS
            ]
            pass_receipts = [r for r in attempt_receipts if r.verdict == Verdict.PASS.value]

            if hostile_receipts:
                if not config.include_negatives:
                    continue
                if patch_is_vacuous:
                    counters.rejected_vacuous += 1
                    continue
                rep = hostile_receipts[0]
                split = "rlvr_negative"
                final_verdict = Verdict.REJECTED_HOSTILE.value
                final_receipt_id = rep.receipt_id
                final_evidence_level = rep.evidence_level
                final_replicates = len(hostile_receipts)
                final_promoted = False
                final_metric = rep.metric_value
                final_reward = _NEGATIVE_REWARDS[Verdict.REJECTED_HOSTILE.value]
                final_security_acceptance = rep.security_acceptance
            elif error_receipts and not negative_receipts:
                counters.rejected_unverified += 1
                continue
            elif negative_receipts:
                # Fail closed: any attested failure disqualifies positive splits.
                attested_negatives = [r for r in negative_receipts if r.security_acceptance]
                if not attested_negatives:
                    counters.rejected_unverified += 1
                    continue
                if not config.include_negatives:
                    continue
                rep = attested_negatives[0]
                if patch_is_vacuous and rep.verdict != Verdict.REJECTED_VACUOUS.value:
                    counters.rejected_vacuous += 1
                    continue
                split = "rlvr_negative"
                final_verdict = rep.verdict
                final_receipt_id = rep.receipt_id
                final_evidence_level = min(r.evidence_level for r in attested_negatives)
                final_replicates = len(attested_negatives)
                final_promoted = False
                final_metric = rep.metric_value
                if final_metric is not None and baseline_metric is not None:
                    _, final_delta_pct, _ = _compute_improvement(
                        metric=final_metric,
                        baseline_metric=baseline_metric,
                        direction=direction,
                        noise_floor_ratio=config.noise_floor_ratio,
                    )
                final_reward = _NEGATIVE_REWARDS.get(rep.verdict, -0.5)
                final_security_acceptance = True
            elif pass_receipts:
                if patch_is_vacuous:
                    counters.rejected_vacuous += 1
                    continue
                qualifying = [
                    r
                    for r in pass_receipts
                    if r.security_acceptance
                    and r.evidence_level >= config.min_evidence_level
                    and r.metric_value is not None
                ]
                if len(qualifying) < config.min_replicates:
                    counters.rejected_unverified += 1
                    continue
                oracle_receipt_id = (
                    _as_nonempty_str(oracle_payload.get("receipt_id"))
                    if oracle_payload is not None
                    else None
                )
                canonical, median_metric = _select_canonical_pass_receipt(
                    qualifying, oracle_receipt_id
                )
                final_verdict = Verdict.PASS.value
                final_receipt_id = canonical.receipt_id
                final_evidence_level = min(r.evidence_level for r in qualifying)
                final_replicates = len(qualifying)
                final_metric = median_metric
                final_security_acceptance = True

                raw_promoted = (
                    (_as_bool(oracle_payload.get("promoted")) if oracle_payload else None)
                    if oracle_payload is not None and "promoted" in oracle_payload
                    else (
                        _as_bool(leg_payload.get("promoted"))
                        if leg_payload is not None and "promoted" in leg_payload
                        else (attempt_id in frontier_best_attempts)
                    )
                )
                final_promoted = bool(raw_promoted)

                if baseline_metric is not None:
                    genuinely_improved, final_delta_pct, improvement_ratio = _compute_improvement(
                        metric=median_metric,
                        baseline_metric=baseline_metric,
                        direction=direction,
                        noise_floor_ratio=config.noise_floor_ratio,
                    )
                    if genuinely_improved:
                        split = "sft_positive"
                        raw_delta = (
                            baseline_metric - median_metric
                            if direction == MetricDirection.MINIMIZE.value
                            else median_metric - baseline_metric
                        )
                        final_reward = _compute_positive_reward(
                            improvement_ratio=improvement_ratio,
                            baseline_metric=baseline_metric,
                            raw_delta=raw_delta,
                        )
                    else:
                        if not config.include_non_improving:
                            continue
                        split = "rlvr_positive"
                        final_reward = 0.0
                else:
                    if final_promoted:
                        split = "sft_positive"
                        final_reward = _compute_positive_reward(
                            improvement_ratio=None,
                            baseline_metric=None,
                            raw_delta=None,
                        )
                    else:
                        if not config.include_non_improving:
                            continue
                        split = "rlvr_positive"
                        final_reward = 0.0
            else:
                counters.rejected_unverified += 1
                continue

        assert split is not None
        record_id = compute_record_id(attempt_id, final_receipt_id, run_id)
        if record_id in seen_record_ids:
            counters.duplicates_skipped += 1
            continue

        tool_trace = _build_tool_trace(
            attempt_id=attempt_id,
            rollout_id=rollout_id,
            journals=journals,
            telemetry=telemetry,
            trajectory_steps=trajectory_steps,
            config=config,
        )
        witness_meta = _extract_witness_meta(
            attempt=attempt,
            oracle_payload=oracle_payload,
            screen_payload=screen_payload,
            security_acceptance=final_security_acceptance,
            extra_secrets=config.extra_secrets,
        )

        trace = HarvestedTrace(
            record_id=record_id,
            run_id=run_id,
            problem_id=attempt.problem_id,
            attempt_id=attempt_id,
            receipt_id=final_receipt_id,
            model_id=model_id,
            base_sha=base_sha,
            split=split,
            verdict=final_verdict,
            evidence_level=final_evidence_level,
            replicates=final_replicates,
            promoted=final_promoted,
            metric=final_metric,
            baseline_metric=baseline_metric,
            delta_pct=final_delta_pct,
            reward=final_reward,
            patch_diff=redacted_patch,
            tool_trace=tool_trace,
            witness_meta=witness_meta,
        )

        seen_record_ids.add(record_id)
        traces.append(trace)
        counters.records_written += 1
        if split == "sft_positive":
            counters.sft_positive += 1
        elif split == "rlvr_positive":
            counters.rlvr_positive += 1
        else:
            counters.rlvr_negative += 1

    return traces


def harvest_run(
    run_dir: Path | str,
    config: HarvestConfig | None = None,
    *,
    seen_record_ids: set[str] | None = None,
) -> tuple[list[HarvestedTrace], HarvestReport]:
    """Harvest verified traces from a single completed SwarmLab run directory."""
    cfg = config or HarvestConfig()
    seen: set[str] = seen_record_ids if seen_record_ids is not None else set()
    counters = _MutableCounters()
    traces = _harvest_single_run(Path(run_dir), cfg, seen, counters)
    return traces, counters.freeze()


def harvest_runs(
    run_dirs: Sequence[Path | str],
    config: HarvestConfig | None = None,
    *,
    existing_record_ids: Iterable[str] = (),
) -> tuple[list[HarvestedTrace], HarvestReport]:
    """Harvest verified traces across multiple run directories with deduplication."""
    cfg = config or HarvestConfig()
    seen: set[str] = {rid for rid in existing_record_ids if rid}
    counters = _MutableCounters()
    all_traces: list[HarvestedTrace] = []
    for raw_dir in run_dirs:
        traces = _harvest_single_run(Path(raw_dir), cfg, seen, counters)
        all_traces.extend(traces)
    return all_traces, counters.freeze()


def load_existing_record_ids(path: Path | str) -> tuple[set[str], list[str], int]:
    """Load existing ``record_id`` values from a JSONL corpus or newline index.

    Refuses symlinks via ``is_symlink()`` and ``O_NOFOLLOW``. Returns
    ``(record_ids, valid_jsonl_lines, skipped_corrupt)``.
    """
    target = Path(path)
    if target.is_symlink():
        raise ValueError(f"refusing symlink index path: {target}")
    if not target.exists():
        return set(), [], 0
    if not target.is_file():
        raise ValueError(f"index path is not a regular file: {target}")

    text = _read_text_nofollow(target)
    record_ids: set[str] = set()
    valid_lines: list[str] = []
    skipped_corrupt = 0

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("{"):
            try:
                parsed: object = json.loads(line)
            except ValueError:
                skipped_corrupt += 1
                continue
            obj = _as_dict(parsed)
            if obj is None:
                skipped_corrupt += 1
                continue
            rid = _as_nonempty_str(obj.get("record_id"))
            if rid is None:
                skipped_corrupt += 1
                continue
            record_ids.add(rid)
            valid_lines.append(line)
        else:
            # Support plain newline-delimited record_id index files.
            if re.fullmatch(r"[0-9a-f]{64}", line):
                record_ids.add(line)
            else:
                skipped_corrupt += 1
    return record_ids, valid_lines, skipped_corrupt


def _atomic_write_text(target: Path, payload: str) -> None:
    if target.is_symlink():
        raise ValueError(f"refusing to write to symlink output path: {target}")
    if target.exists() and target.is_dir():
        raise ValueError(f"output path is a directory: {target}")
    if target.parent.is_symlink():
        raise ValueError(f"refusing symlink parent directory: {target.parent}")

    target.parent.mkdir(parents=True, exist_ok=True)
    data = payload.encode("utf-8")

    with tempfile.NamedTemporaryFile(
        mode="wb",
        dir=target.parent,
        prefix=f".{target.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        tmp_path = Path(handle.name)
        try:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    try:
        if target.is_symlink():
            raise ValueError(f"refusing to replace symlink output path: {target}")
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    # Best-effort directory fsync for crash durability.
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        dir_fd = os.open(target.parent, dir_flags)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def harvest_to_jsonl(
    run_dirs: Sequence[Path | str],
    out_path: Path | str,
    config: HarvestConfig | None = None,
    *,
    existing_index: Path | str | None = None,
    append_dedup: bool = False,
    report_json: Path | str | None = None,
) -> HarvestReport:
    """Harvest verified traces across ``run_dirs`` and write atomically to JSONL."""
    target = Path(out_path)
    if target.is_symlink():
        raise ValueError(f"refusing to write to symlink output path: {target}")
    if target.exists() and target.is_dir():
        raise ValueError(f"output path is a directory: {target}")

    report_target = Path(report_json) if report_json is not None else None
    if report_target is not None:
        if report_target.is_symlink():
            raise ValueError(f"refusing to write to symlink report path: {report_target}")
        if report_target.exists() and report_target.is_dir():
            raise ValueError(f"report path is a directory: {report_target}")

    seen_ids: set[str] = set()
    preserved_lines: list[str] = []
    extra_corrupt = 0

    if existing_index is not None:
        idx_ids, _, idx_corrupt = load_existing_record_ids(existing_index)
        seen_ids.update(idx_ids)
        extra_corrupt += idx_corrupt

    if append_dedup and target.exists():
        out_ids, out_lines, out_corrupt = load_existing_record_ids(target)
        seen_ids.update(out_ids)
        preserved_lines.extend(out_lines)
        extra_corrupt += out_corrupt

    traces, raw_report = harvest_runs(run_dirs, config=config, existing_record_ids=seen_ids)
    report = HarvestReport(
        runs_scanned=raw_report.runs_scanned,
        records_written=raw_report.records_written,
        sft_positive=raw_report.sft_positive,
        rlvr_positive=raw_report.rlvr_positive,
        rlvr_negative=raw_report.rlvr_negative,
        duplicates_skipped=raw_report.duplicates_skipped,
        rejected_vacuous=raw_report.rejected_vacuous,
        rejected_unverified=raw_report.rejected_unverified,
        skipped_corrupt=raw_report.skipped_corrupt + extra_corrupt,
    )

    output_lines = [*preserved_lines, *(trace.to_json() for trace in traces)]
    serialized = ("\n".join(output_lines) + "\n") if output_lines else ""
    _atomic_write_text(target, serialized)

    if report_target is not None:
        _atomic_write_text(
            report_target,
            json.dumps(report.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n",
        )

    return report


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``python3 -m swarmlab.rlvr.trace_harvester``."""
    parser = argparse.ArgumentParser(
        prog="swarmlab.rlvr.trace_harvester",
        description="Harvest verified, secret-redacted RLVR and SFT traces from SwarmLab run directories.",
    )
    parser.add_argument(
        "--run-dir",
        action="append",
        required=True,
        dest="run_dirs",
        help="Completed SwarmLab run directory to scan (repeatable).",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Destination JSONL output path (symlinks refused, written atomically).",
    )
    parser.add_argument(
        "--baseline-metric",
        type=float,
        default=None,
        help="Override problem baseline metric for strict sft_positive gating.",
    )
    parser.add_argument(
        "--direction",
        choices=("minimize", "maximize"),
        default=None,
        help="Optimization direction override (defaults to ProblemSpec direction or minimize).",
    )
    parser.add_argument(
        "--noise-floor-ratio",
        type=float,
        default=DEFAULT_NOISE_FLOOR_RATIO,
        help="Relative improvement threshold above baseline required for sft_positive.",
    )
    parser.add_argument(
        "--min-replicates",
        type=int,
        default=DEFAULT_MIN_REPLICATES,
        help="Minimum number of verified pass witness replicates required for positive splits.",
    )
    parser.add_argument(
        "--min-evidence-level",
        type=int,
        default=DEFAULT_MIN_EVIDENCE_LEVEL,
        help="Minimum EvidenceLevel (0-4) required for positive splits.",
    )
    parser.add_argument(
        "--include-negatives",
        action="store_true",
        help="Include verified fail, screen_rejected, and rejected_hostile records in rlvr_negative.",
    )
    parser.add_argument(
        "--exclude-non-improving",
        action="store_true",
        help="Omit non-improving passing patches (rlvr_positive split).",
    )
    parser.add_argument(
        "--existing-index",
        default=None,
        help="Existing JSONL or newline record_id index used to skip duplicate records.",
    )
    parser.add_argument(
        "--append-dedup",
        action="store_true",
        help="Load existing record_ids from --out and preserve existing records while appending new ones.",
    )
    parser.add_argument(
        "--extra-secret",
        action="append",
        default=[],
        dest="extra_secrets",
        help="Additional literal secret string to redact (repeatable).",
    )
    parser.add_argument(
        "--max-patch-bytes",
        type=int,
        default=DEFAULT_MAX_PATCH_BYTES,
        help="Maximum UTF-8 byte length for patch_diff per record.",
    )
    parser.add_argument(
        "--max-trace-events",
        type=int,
        default=DEFAULT_MAX_TRACE_EVENTS,
        help="Maximum number of normalized tool_trace entries per record.",
    )
    parser.add_argument(
        "--report-json",
        default=None,
        help="Optional path to write the structured HarvestReport JSON.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for harvesting SwarmLab traces into a JSONL corpus."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    config = HarvestConfig(
        baseline_metric=cast(float | None, args.baseline_metric),
        direction=cast(DirectionKind | None, args.direction),
        noise_floor_ratio=cast(float, args.noise_floor_ratio),
        min_replicates=cast(int, args.min_replicates),
        min_evidence_level=cast(int, args.min_evidence_level),
        include_non_improving=not bool(args.exclude_non_improving),
        include_negatives=bool(args.include_negatives),
        extra_secrets=tuple(cast(list[str], args.extra_secrets)),
        max_patch_bytes=cast(int, args.max_patch_bytes),
        max_trace_events=cast(int, args.max_trace_events),
    )
    report = harvest_to_jsonl(
        run_dirs=cast(list[str], args.run_dirs),
        out_path=cast(str, args.out),
        config=config,
        existing_index=cast(str | None, args.existing_index),
        append_dedup=bool(args.append_dedup),
        report_json=cast(str | None, args.report_json),
    )
    sys.stdout.write(json.dumps(report.to_dict(), sort_keys=True, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
