"""Fail-closed trace harvester for verified SwarmLab RLVR and SFT corpora.

Extracts clean, secret-redacted, deduplicated training records from completed
SwarmLab run directories (``status.json``, ``ledger/``, ``journals/*.jsonl``,
and ``telemetry.sqlite``).

Security and quality invariants:

- Vacuous/empty patches (``patch_diff.strip() == ""``) never enter positive
  splits (``sft_positive`` or ``rlvr_positive``).
- ``worker_error``, ``infra_error``, missing-receipt, malformed-receipt,
  ``Verdict.ERROR``, ``Verdict.TIMEOUT``, contradictory mixed-verdict, and
  ``security_acceptance == False`` attempts fail closed and emit neither
  positive splits nor ``rlvr_negative``.
- Replicate counting supports deterministic verifiers whose content-addressed
  receipts deduplicate to a single receipt file on disk, reading replicate
  batches from ``relay/<problem_id>.json`` and/or cross-checked telemetry
  (``oracle.verdict.replicates`` / ``leg.completed.replicates``) without ever
  inflating replicates when any receipt in the batch is missing, corrupt,
  mismatched, or disqualified.
- ``sft_positive`` requires unanimous ``verdict == "pass"``,
  ``security_acceptance is True`` across every replicate, consistent
  ``replayed_from_base_sha`` and ``environment_digest``,
  ``evidence_level >= config.min_evidence_level``,
  ``replicates >= config.min_replicates``, and genuine direction-aware
  improvement over ``baseline_metric`` beyond ``noise_floor_ratio`` using
  SwarmLab's conservative ``witnessed_median`` (or a verified frontier
  promotion when ``baseline_metric`` is genuinely absent).
- ``screen_rejected`` telemetry-only note: in live SwarmLab runs
  (``swarmlab.harness.live_agent``), Tier-1 witness screen rejections return
  before ``record_live_attempt`` and therefore emit telemetry without writing
  ``ledger/attempts/<attempt_id>.json``. A ``screen_rejected`` attempt is only
  harvested into ``rlvr_negative`` when an attempt artifact is explicitly
  persisted in ``ledger/attempts/`` alongside a consistent non-escalated screen
  signal and zero full-verification receipts.
- All text fields (``patch_diff``, ``tool_trace``, ``model_id``,
  ``witness_meta``) pass through deterministic, idempotent secret redaction. A
  credential, or a credential tag left by ``scrub_text``, blanks its whole field.
- A stored evidence level is only a claim. Above ``LIMITED`` it needs a valid Witness
  signature with current hostile proof, for this patch and verifier command. An
  unsigned higher level counts as ``LIMITED``. A broken signature, or one that names
  another patch, command or an already counted run, refuses the attempt. Each trace
  carries its receipts in ``witness_receipts``, so that a later stage can check them.
  A patch or receipt changed by redaction cannot be checked: the trace then carries no
  receipts and has at most ``LIMITED``.
- ``witness_key_check`` says whether the signers were pinned. Without
  ``--witness-pubkey`` a signature shows that a receipt is intact, not who signed it.
- Output files refuse symlinks and write atomically via temp file + fsync +
  ``os.replace`` with cross-run incremental deduplication keyed on
  ``(attempt_id, receipt_id)``.
- Quarantine excludes both positives and negatives (including DPO rejects)
  across all copies of an attempt and all known descendants. Append mode also
  removes previously written copies of newly quarantined episodes.
- Unreadable or unassignable trajectory lines, orphan transcripts without an
  attempt, unreadable status or telemetry, malformed legs/events/payloads,
  duplicate ledger or event keys and corrupt append rows abort the harvest.
  Bad problem, attempt, receipt, relay, transcript and journal records can
  instead increment ``skipped_corrupt`` and taint their known owners. Labels
  with no ownership link (for example an unassigned status leg) cannot be
  attributed. Missing artifacts cannot in general be inferred from silence.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import itertools
import json
import math
import os
import re
import shlex
import sqlite3
import stat
import sys
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Final, Literal, NamedTuple, cast

from swarmlab.contracts import (
    EvidenceLevel,
    MetricDirection,
    Verdict,
    VerificationReceipt,
    receipt_id_matches_content,
    sha256_text,
)
from swarmlab.contracts.ledger import LedgerError, LedgerIntegrityError, UnsafeRecordIdError
from swarmlab.contracts.ledger_db import (
    LedgerDatabaseError,
    LedgerUnavailableError,
    SnapshotLockTimeoutError,
)
from swarmlab.contracts.ledger_import import file_view
from swarmlab.contracts.models import receipt_evidence_supported
from swarmlab.contracts.open_weight import is_closed_model, open_identity
from swarmlab.contracts.telemetry_stream import StreamCheck
from swarmlab.core.relay import witnessed_median
from swarmlab.harness.reasoning import safe_reasoning
from swarmlab.rlvr._bounded import (
    DEFAULT_MAX_DIR_ENTRIES,
    DEFAULT_MAX_JSONL_ROWS,
    DEFAULT_MAX_LINE_BYTES,
    DEFAULT_MAX_SQLITE_BYTES,
    DEFAULT_MAX_SQLITE_EVENTS,
    DEFAULT_MAX_SQLITE_RUNS,
    JSONNestingError,
    _temp_path,  # pyright: ignore[reportPrivateUsage]
    is_finite_number,
    iter_bounded_jsonl_lines,
    iter_bounded_stream_lines,
    loads_strict_json,
    open_bounded_regular_stream,
    read_bounded_bytes,
    scandir_bounded_paths,
    write_file_atomic,
)
from swarmlab.rlvr._secret_guard import (
    REDACTED as _REDACTED,
)
from swarmlab.rlvr._secret_guard import (
    classify_credential_key,
    load_secrets_from_files,
    redact_context_field,
    redact_secrets,
    split_and_redact_prompt,
)
from swarmlab.rlvr._secret_guard import (
    credential_key as credential_key,
)
from swarmlab.rlvr._secret_guard import (
    refuse_symlinks_in_path as _refuse_symlinks_in_path,
)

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
    "QuarantineLimitError",
    "QuarantineLineage",
    "SplitKind",
    "build_parser",
    "compute_record_id",
    "harvest_run",
    "harvest_runs",
    "harvest_to_jsonl",
    "is_gym_quarantined",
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
# Retain larger JSON actions; the bridge rejects marked overflows as incomplete.
DEFAULT_MAX_TRACE_FIELD_CHARS: Final[int] = 65_536
MAX_CONFIG_REPLICATES: Final[int] = 10_000
MAX_CONFIG_PATCH_BYTES: Final[int] = 64 << 20
MAX_CONFIG_TRACE_EVENTS: Final[int] = 100_000
MAX_CONFIG_TRACE_FIELD_CHARS: Final[int] = 4 << 20
MAX_DIR_ENTRIES: Final[int] = DEFAULT_MAX_DIR_ENTRIES
MAX_JSONL_LINES: Final[int] = DEFAULT_MAX_JSONL_ROWS
MAX_JSONL_LINE_BYTES: Final[int] = DEFAULT_MAX_LINE_BYTES
MAX_SQLITE_DB_BYTES: Final[int] = DEFAULT_MAX_SQLITE_BYTES
MAX_SQLITE_EVENT_BYTES: Final[int] = DEFAULT_MAX_SQLITE_BYTES
MAX_SQLITE_RUNS: Final[int] = DEFAULT_MAX_SQLITE_RUNS
MAX_SQLITE_RUN_FIELD_BYTES: Final[int] = 4_096
MAX_SQLITE_RUNS_BYTES: Final[int] = 1 << 20
MAX_SQLITE_EVENTS: Final[int] = DEFAULT_MAX_SQLITE_EVENTS
_SQLITE_XINFO_PRAGMAS: Final[dict[str, str]] = {
    "runs": "PRAGMA main.table_xinfo(runs)",
    "events": "PRAGMA main.table_xinfo(events)",
}
MAX_RUN_DIRS: Final[int] = 1_024
SQLITE_TIMEOUT_S: Final[float] = 5.0

type SplitKind = Literal["sft_positive", "rlvr_positive", "rlvr_negative"]
type DirectionKind = Literal["minimize", "maximize"]

_VALID_SPLITS: Final[frozenset[str]] = frozenset({"sft_positive", "rlvr_positive", "rlvr_negative"})
_VALID_DIRECTIONS: Final[frozenset[str]] = frozenset(
    {MetricDirection.MINIMIZE.value, MetricDirection.MAXIMIZE.value}
)
_VALID_VERDICTS: Final[frozenset[str]] = frozenset(v.value for v in Verdict)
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
_ERROR_VERDICTS: Final[frozenset[str]] = frozenset(
    {
        Verdict.ERROR.value,
        Verdict.TIMEOUT.value,
    }
)
_VERIFIED_NEGATIVE_VERDICTS: Final[frozenset[str]] = frozenset(
    {
        Verdict.FAIL.value,
        Verdict.REJECTED_VACUOUS.value,
    }
)
_NEGATIVE_REWARDS: Final[dict[str, float]] = {
    Verdict.REJECTED_HOSTILE.value: -1.0,
    Verdict.REJECTED_VACUOUS.value: -0.75,
    Verdict.FAIL.value: -0.5,
    "screen_rejected": -0.25,
}
_RECORD_ID_RE: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{64}")
_MAX_READ_FILE_BYTES: Final[int] = 64 * 1024 * 1024
_PATCH_REDACT_MARGIN_BYTES: Final[int] = 4096
_MAX_RECORD_BYTES: Final[int] = 2 * 1024 * 1024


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
            key_class = classify_credential_key(str(k))
            if key_class == "strong" or (
                key_class == "ambiguous" and isinstance(v, (str, Mapping, list, tuple))
            ):
                out[key_str] = _REDACTED
            else:
                out[key_str] = _redact_obj(v, extra_secrets, max_str_chars=max_str_chars)
        return out
    if isinstance(value, (list, tuple)):
        seq = cast(Sequence[object], value)
        if (
            len(seq) == 2
            and isinstance(seq[0], str)
            and isinstance(seq[1], str)
            and seq[1]
            and credential_key(seq[0])
        ):
            return [redact_secrets(seq[0], extra_secrets), _REDACTED]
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


def compute_record_id(attempt_id: str, receipt_id: str | None) -> str:
    """Compute a deterministic SHA-256 record identifier for cross-run deduplication.

    Keyed strictly on ``(attempt_id, receipt_id)`` (omitting ``run_id``) so
    harvesting a shared ledger across multiple run directories deduplicates cleanly.
    """
    payload = json.dumps(
        [attempt_id, receipt_id or ""],
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


type KeyCheck = Literal["unsigned", "unpinned", "pinned"]
# Weakest first. A summary shows the weakest value among its positive records.
KEY_CHECKS: Final[tuple[KeyCheck, ...]] = ("unsigned", "unpinned", "pinned")
KEY_CHECK_NOTES: Final[dict[KeyCheck, str]] = {
    "unsigned": "Some positive records carry no Witness signature that a reader can check. "
    "Their evidence is at most LIMITED. This is not trusted oracle proof.",
    "unpinned": "Signatures were checked without pinned Witness keys. They show that a receipt "
    "is intact, not who signed it. This is not trusted oracle proof.",
    "pinned": "Every positive record is signed by a pinned Witness key.",
}
_WITNESS_KEY_RE = re.compile(r"[0-9a-f]{64}")
_PROOF_FIELDS = (
    "patch_sha256",
    "command_sha256",
    "run_id",
    "request_nonce",
    "signature_hex",
    "signer_pubkey_hex",
    "hostile_set_sha256",
    "hostile_attestations",
)


def require_witness_keys(keys: object) -> None:
    if not isinstance(keys, tuple) or not all(
        isinstance(key, str) and _WITNESS_KEY_RE.fullmatch(key)
        for key in cast(tuple[object, ...], keys)
    ):
        raise ValueError("a Witness public key must be 64 lowercase hex characters")


def weakest_key_check(checks: Iterable[KeyCheck]) -> KeyCheck:
    present = set(checks)
    for check in KEY_CHECKS:
        if check in present:
            return check
    return "unsigned"


def _support(
    receipt: VerificationReceipt, trusted_keys: tuple[str, ...]
) -> tuple[int, KeyCheck] | None:
    """The level that ``receipt`` proves and how its signer was checked. None if broken."""
    signed = receipt.signature_hex is not None
    level = receipt.evidence_level
    # The level itself is not signed. Without proof for it, the rest can still be intact.
    for candidate in dict.fromkeys((level, min(level, EvidenceLevel.LIMITED))):
        claim = receipt.model_copy(update={"evidence_level": candidate})
        if (
            signed
            and trusted_keys
            and receipt_evidence_supported(claim, trusted_pubkeys=trusted_keys)
        ):
            return int(candidate), "pinned"
        if receipt_evidence_supported(claim):
            return int(candidate), "unpinned" if signed else "unsigned"
    return None


def _infer_direction_and_ratio(
    *,
    metric: float | None,
    baseline_metric: float | None,
    delta_pct: float | None,
    explicit_direction: DirectionKind | None,
) -> tuple[DirectionKind | None, float | None, bool]:
    """Return ``(direction, improvement_ratio, is_consistent)`` without silent minimize defaults."""
    if metric is not None and baseline_metric is not None and baseline_metric != 0.0:
        min_ratio = (baseline_metric - metric) / abs(baseline_metric)
        max_ratio = (metric - baseline_metric) / abs(baseline_metric)
        if not (math.isfinite(min_ratio) and math.isfinite(max_ratio)):
            return explicit_direction, None, False
        if delta_pct is not None:
            from_delta = delta_pct / 100.0
            tol = 1e-4 * max(1.0, abs(min_ratio), abs(max_ratio))
            min_match = abs(from_delta - min_ratio) <= tol
            max_match = abs(from_delta - max_ratio) <= tol
            if explicit_direction == MetricDirection.MINIMIZE.value:
                if not min_match:
                    return explicit_direction, None, False
                return MetricDirection.MINIMIZE.value, min_ratio, True
            if explicit_direction == MetricDirection.MAXIMIZE.value:
                if not max_match:
                    return explicit_direction, None, False
                return MetricDirection.MAXIMIZE.value, max_ratio, True
            if min_match and not max_match:
                return MetricDirection.MINIMIZE.value, min_ratio, True
            if max_match and not min_match:
                return MetricDirection.MAXIMIZE.value, max_ratio, True
            if min_match and max_match:
                return None, 0.0, True
            return None, None, False
        if explicit_direction == MetricDirection.MAXIMIZE.value:
            return MetricDirection.MAXIMIZE.value, max_ratio, True
        if explicit_direction == MetricDirection.MINIMIZE.value:
            return MetricDirection.MINIMIZE.value, min_ratio, True
        return None, None, True

    if metric is not None and baseline_metric is not None and baseline_metric == 0.0:
        if explicit_direction == MetricDirection.MAXIMIZE.value:
            raw = metric - baseline_metric
            return MetricDirection.MAXIMIZE.value, raw if math.isfinite(raw) else None, True
        if explicit_direction == MetricDirection.MINIMIZE.value:
            raw = baseline_metric - metric
            return MetricDirection.MINIMIZE.value, raw if math.isfinite(raw) else None, True
        # Zero baseline without authoritative direction is ambiguous: fail closed.
        return None, None, True

    if delta_pct is not None:
        ratio = delta_pct / 100.0
        return explicit_direction, ratio if math.isfinite(ratio) else None, math.isfinite(ratio)

    return explicit_direction, None, True


PROVENANCE_KEYS = ("provider_model", "served_model", "rights_class", "provenance")
# Optional fields that a row can state at the top level, in witness_meta, or in both.
METADATA_KEYS = (*PROVENANCE_KEYS, "tools", "tool_manifest")


def merge_metadata(
    meta: dict[str, object], other: Mapping[str, object], keys: tuple[str, ...]
) -> None:
    """Merge ``keys`` of ``other`` into ``meta``. Refuse invalid and contradictory values."""
    for key in keys:
        selected: object = None
        for value in (meta.pop(key, None), other.get(key)):
            if value is None:
                continue
            if key in PROVENANCE_KEYS:
                if not isinstance(value, str):
                    raise ValueError(f"invalid {key}")
                value = value.strip()
                if not value:
                    if key == "served_model" and meta.get("provider_model"):
                        continue
                    raise ValueError(f"invalid {key}")
            if selected is not None and selected != value:
                raise ValueError(f"contradictory {key}")
            selected = value
        if selected is not None and not (isinstance(selected, str) and "[REDACTED" in selected):
            meta[key] = selected


def check_trace_row(
    row: Mapping[str, object], *, strict: bool = False, lost: Collection[str] = ()
) -> None:
    """Refuse a stored row whose fields a reader cannot use. The one check for all readers.

    ``lost`` is only for an append, which keeps some damaged rows without counting them. It
    can name ``attempt_id``, so that ``record_id`` cannot be compared, and ``tool_trace``.
    """
    schema_version = row.get("schema_version")
    if type(schema_version) is not int or schema_version != SCHEMA_VERSION:
        raise ValueError("unsupported or missing schema_version")
    names = (
        "record_id",
        "run_id",
        "problem_id",
        *(() if "attempt_id" in lost else ("attempt_id",)),
    )
    if any(_as_nonempty_str(row.get(name)) is None for name in names):
        raise ValueError("record_id, run_id, problem_id, and attempt_id must be non-empty strings")
    for name in ("receipt_id", "parent_attempt_id", "root_attempt_id", "base_sha"):
        if row.get(name) is not None and _as_nonempty_str(row[name]) is None:
            raise ValueError(f"invalid {name}")
    if "attempt_id" not in lost and row["record_id"] != compute_record_id(
        cast(str, row["attempt_id"]), cast(str | None, row.get("receipt_id"))
    ):
        raise ValueError("canonical record_id mismatch")
    lineage = row.get("lineage_attempt_ids")
    if lineage is not None:
        ancestors = _as_list(lineage)
        if ancestors is None:
            raise ValueError("invalid lineage_attempt_ids")
        if any(_as_nonempty_str(ancestor) is None for ancestor in ancestors):
            raise ValueError("invalid lineage_attempt_ids entry")
    if not isinstance(row.get("model_id"), str | None):
        raise ValueError("invalid model_id")
    if row.get("split") not in tuple(_VALID_SPLITS):
        raise ValueError("invalid split")
    if row.get("verdict") not in (*_VALID_VERDICTS, "screen_rejected"):
        raise ValueError("invalid verdict")
    level, replicates = _as_int(row.get("evidence_level")), _as_int(row.get("replicates"))
    if level is None or not 0 <= level <= 4:
        raise ValueError("invalid evidence_level")
    if replicates is None or replicates < 0:
        raise ValueError("invalid replicates")
    if type(row.get("promoted")) is not bool:
        raise ValueError("invalid promoted")
    for name in ("metric", "baseline_metric", "delta_pct"):
        if row.get(name) is not None and not _is_finite_float(row[name]):
            raise ValueError(f"{name} must be finite or null")
    reward = _as_finite_float(row.get("reward"))
    if reward is None:
        raise ValueError("reward must be finite")
    if not -1.0 <= reward <= 1.0:
        raise ValueError("reward must be in [-1.0, 1.0]")
    if not isinstance(row.get("patch_diff"), str):
        raise ValueError("patch_diff must be a string")
    steps = [] if "tool_trace" in lost else _as_list(row.get("tool_trace"))
    if steps is None:
        raise ValueError("tool_trace must be a list of JSON objects")
    for step in steps:
        entry = _as_dict(step)
        if entry is None:
            raise ValueError("each tool_trace entry must be a JSON object")
        if (
            entry.get("source") == "trajectory"
            and entry.get("tool") == "prompt"
            and "prompt_split_index" in entry
        ):
            index, text = entry["prompt_split_index"], entry.get("input_summary")
            if (
                type(index) is not int
                or not isinstance(text, str)
                or not 0 <= index <= len(text) - 2
                or text[index : index + 2] != "\n\n"
                or (strict and entry.get("prompt_complete") is not True)
            ):
                raise ValueError("invalid prompt_split_index")
    meta = _as_dict(row.get("witness_meta"))
    if meta is None:
        raise ValueError("witness_meta must be a JSON object")
    if "security_acceptance" not in meta:
        raise ValueError("missing required canonical witness_meta.security_acceptance boolean")
    accepted = meta["security_acceptance"]
    if type(accepted) is not bool:
        raise ValueError("witness_meta.security_acceptance must be bool")
    if "security_acceptance" in row and row["security_acceptance"] is not accepted:
        raise ValueError("contradictory or invalid top-level security_acceptance vs witness_meta")
    merge_metadata(dict(meta), row, METADATA_KEYS)


def _check_positive_fields(row: Mapping[str, object]) -> None:
    """What every positive record needs, whether it is new or stored."""
    split, patch = row.get("split"), row.get("patch_diff")
    if not isinstance(patch, str) or not patch.strip():
        raise ValueError(f"vacuous patch_diff is forbidden in split {split!r}")
    if row.get("receipt_id") is None:
        raise ValueError(f"receipt_id is required in split {split!r}")
    if row.get("verdict") != Verdict.PASS.value:
        raise ValueError(f"verdict must be 'pass' in split {split!r}")
    if (_as_dict(row.get("witness_meta")) or {}).get("security_acceptance") is not True:
        raise ValueError(f"security_acceptance must be True in split {split!r}")
    if row.get("metric") is None or not row.get("replicates"):
        raise ValueError(f"metric and replicates are required in split {split!r}")


def _load_receipt(raw: object) -> VerificationReceipt:
    """Parse a stored receipt. The model would turn ``true`` or ``"1.0"`` into a metric."""
    fields = _as_dict(raw) or {}
    measured = list((_as_dict(fields.get("metrics")) or {}).values())
    if fields.get("metric_value") is not None:
        measured.append(fields["metric_value"])
    if not all(is_finite_number(value) for value in measured):
        raise ValueError("a stored metric must be a finite number")
    return VerificationReceipt.model_validate_json(json.dumps(raw))


class TraceEvidence(NamedTuple):
    level: int
    key_check: KeyCheck
    # The directions for which the metric can be the worse middle replicate.
    fits: frozenset[DirectionKind]
    # What the row itself says about its direction and improvement.
    direction: DirectionKind | None
    improvement_ratio: float | None


def _can_be_median(
    metric: float, single: list[float], free: list[float], replicates: int, *, minimize: bool
) -> bool:
    """Whether ``metric`` can be the worse middle one of ``replicates`` values.

    Each value counts once. The other replicates repeat values in ``free``, in any split.
    """
    values = [*single, *free]
    if metric not in values:
        return False
    extra = replicates - len(values)
    middle = replicates // 2 if minimize else (replicates - 1) // 2
    below = middle - sum(value < metric for value in values)
    above = replicates - 1 - middle - sum(value > metric for value in values)
    if below < 0 or above < 0:
        return False
    if extra == 0 or metric in free:
        return True
    # All extra replicates must go to the sides that have a value to repeat.
    lower, higher = min(free) < metric, max(free) > metric
    return (lower and higher) or extra <= (below if lower else above)


def trace_evidence(
    row: Mapping[str, object],
    trusted_keys: tuple[str, ...] = (),
    direction: DirectionKind | None = None,
) -> TraceEvidence:
    """Check whether a stored row matches its own receipts. The one rule for all readers.

    The row is not signed, so its own ``evidence_level`` is only an upper limit, and the
    value of its ``witness_key_check`` is left to the caller. Without receipts the level is at
    most ``LIMITED``. Receipts that contradict the row, also its patch text, or carry a broken
    signature raise ``ValueError``. The verifier command is not
    in the row, so here the receipts only have to agree on it. ``check_trace_row`` comes
    first: it checks the other fields and ``record_id``.

    The metric must fit the direction that the row shows and ``direction``, if known. An
    even quorum has two middle values, so a caller that learns the direction later must
    look it up in ``fits``.
    """
    if ("witness_receipts" in row) != ("witness_key_check" in row):
        raise ValueError("witness_receipts and witness_key_check belong together")
    label = _as_int(row.get("evidence_level"))
    if label is None or not 0 <= label <= 4:
        raise ValueError("invalid evidence_level")
    numbers: list[float | None] = []
    for key in ("metric", "baseline_metric", "delta_pct"):
        numbers.append(_as_finite_float(row.get(key)))
        if numbers[-1] is None and row.get(key) is not None:
            raise ValueError(f"{key} must be finite or null")
    metric, baseline, delta_pct = numbers
    meta = _as_dict(row.get("witness_meta")) or {}
    stated: DirectionKind | None = None  # Rows from before state none.
    for value in (row.get("direction"), meta.get("direction")):
        if value is None:
            continue
        if value not in ("minimize", "maximize"):
            raise ValueError("invalid direction")
        if stated is not None and stated != value:
            raise ValueError("contradictory direction")
        stated = value
    shown, ratio, consistent = _infer_direction_and_ratio(
        metric=metric,
        baseline_metric=baseline,
        delta_pct=delta_pct,
        explicit_direction=stated,
    )
    if not consistent:
        raise ValueError("inconsistent metric, baseline_metric, and delta_pct")
    fits: frozenset[DirectionKind] = frozenset(("minimize", "maximize"))
    capped = TraceEvidence(min(label, int(EvidenceLevel.LIMITED)), "unsigned", fits, shown, ratio)
    raw = row.get("witness_receipts")
    if "witness_receipts" not in row or raw == []:
        return capped
    items = _as_list(raw)
    if items is None or len(items) > MAX_CONFIG_REPLICATES:
        raise ValueError("invalid witness_receipts")
    try:
        receipts = [_load_receipt(item) for item in items]
        intact = all(receipt_id_matches_content(r) for r in receipts)
    except (ValueError, OverflowError):
        raise ValueError("invalid witness_receipts") from None
    replicates = _as_int(row.get("replicates")) or 0
    # A receipt that names its run is one replay. Only an older one can stand for several.
    single = [r.metric_value for r in receipts if r.run_id or r.request_nonce]
    free = [r.metric_value for r in receipts if not (r.run_id or r.request_nonce)]
    if (
        not intact
        or row.get("receipt_id") not in {r.receipt_id for r in receipts}
        or any(
            (r.problem_id, r.attempt_id, r.verdict.value, r.replayed_from_base_sha)
            != tuple(row.get(key) for key in ("problem_id", "attempt_id", "verdict", "base_sha"))
            for r in receipts
        )
        or (
            meta.get("security_acceptance") is True
            and not all(r.security_acceptance for r in receipts)
        )
        or len({r.environment_digest for r in receipts}) != 1
        or len({r.command_sha256 for r in receipts} - {None}) > 1
        or not len(receipts) <= replicates <= MAX_CONFIG_REPLICATES
        or (replicates != len(receipts) and not free)
        or _repeats(r.receipt_id for r in receipts)
        or _repeats(r.run_id for r in receipts)
        or _repeats(r.request_nonce for r in receipts)
    ):
        raise ValueError("witness_receipts contradict the record")
    if row.get("verdict") == Verdict.PASS.value and metric is not None:
        once = [value for value in single if value is not None]
        often = [value for value in free if value is not None]
        fits = frozenset(
            kind
            for kind in fits
            if _can_be_median(metric, once, often, replicates, minimize=kind == "minimize")
        )
    elif metric not in (*single, *free):
        fits = frozenset()
    for known in (shown, direction):
        if not fits or (known is not None and known not in fits):
            raise ValueError(f"witness_receipts contradict the metric ({known or 'any direction'})")
    found = [_support(r, trusted_keys) for r in receipts]
    proofs = [proof for proof in found if proof is not None]
    if len(proofs) != len(found):
        raise ValueError("witness_receipts have no valid Witness signature")
    patch = row.get("patch_diff")
    digest = sha256_text(patch) if isinstance(patch, str) else None
    if any(r.patch_sha256 not in (None, digest) for r in receipts):
        # A harvest that shortens or redacts the patch writes no receipts.
        raise ValueError("witness_receipts contradict patch_diff")
    level = min(label, *(level for level, _ in proofs))
    return capped._replace(
        level=level, key_check=weakest_key_check(check for _, check in proofs), fits=fits
    )


def _numbers(value: object) -> Iterator[int | float]:
    if isinstance(value, Mapping):
        value = list(cast(Mapping[str, object], value).values())
    if isinstance(value, list | tuple):
        for item in cast(Sequence[object], value):
            yield from _numbers(item)
    elif isinstance(value, int | float) and not isinstance(value, bool):
        yield value


def _is_secret_number(value: int | float, extra_secrets: Sequence[str]) -> bool:
    """Whether the text of ``value`` holds a secret, or a secret is the same number.

    As in ``redact_secrets``, a secret matches anywhere in the text, however short it is.
    The sign, an exponent and trailing zeros make no other number.
    """
    text = json.dumps(value)
    if redact_secrets(text, extra_secrets) != text:
        return True
    number = Decimal(text)
    plain = format(number, "f")
    for secret in extra_secrets:
        if secret.strip() and secret in plain:
            return True
        try:
            same = Decimal(secret)
        except InvalidOperation:
            continue
        if same.is_finite() and same.copy_abs() == number.copy_abs():
            return True
    return False


def _separated(name: str) -> str:
    """``name`` with ``_`` for spaces, ``-`` and ``=``, and without outer whitespace."""
    return re.sub(r"[\s=-]+", "_", name.strip())


def _snake(name: str) -> str:
    """``name`` in snake_case, from any case and from camelCase."""
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", _separated(name)).lower()


# The fields that a journal step can have. A line without any of them is copied whole. Every step
# from telemetry or a trajectory has one of them as well, in all versions of this file.
_JOURNAL_KEYS = (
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
)

# Names of fields that hold a score or the value it is compared with.
_SCORE_NAME_RE = re.compile(
    r"(?:.*_)?(?:metrics?|metric_value|scores?|reference|baseline|median|best|delta_pct)|value"
)
# Other names for a score in this repository. Exact, because not every name in ``_s`` is one.
_SCORE_ALIASES = frozenset(
    {
        "baseline_median_s",
        "baseline_s",
        "best_so_far",
        "best_unverified_s",
        "best_verified_s",
        "current_median_s",
        "median_s",
    }
)


def _is_score_name(name: str) -> bool:
    """Whether a field holds a score. A name that a redaction masked can have been one."""
    words = _snake(name)
    return bool(_SCORE_NAME_RE.fullmatch(words)) or words in _SCORE_ALIASES or "[REDACTED" in name


def load_secret_files(paths: Sequence[Path | str]) -> tuple[str, ...]:
    """Load the secrets files. Errors number a file and keep no path, text or cause.

    A secret that was not loaded cannot be redacted, and its file can be named after it.
    """
    found: list[str] = []
    for number, path in enumerate(paths, 1):
        try:
            found += load_secrets_from_files([_temp_path(Path(path))])
            continue
        except UnicodeError:
            reason = "unusable path"
        except ValueError as exc:
            reason = str(exc)
        except OSError as exc:
            reason = exc.strerror or "unreadable"
        raise ValueError(f"secrets file {number}: {reason}")
    return tuple(found)


# How ledger errors begin. A value from the database is often escaped in them, and redaction
# cannot find a secret then, so only these reasons are shown.
_LEDGER_REASONS = (
    "unknown record kind",
    "corrupt batch of problem",
    "record id must be non-empty",
    "record id contains a path separator",
    "record id contains a parent reference",
    "record id has unsafe characters",
    "ledger database busy",
    "ledger database unavailable",
    "invalid ledger database",
)
# These hold only a path or a limit, never a value from the database.
_LEDGER_PLAIN = (
    "unsupported ledger schema in ",
    "unexpected journal mode in ",
    "ledger database must not be a symlink: ",
    "ledger path is not a directory: ",
    "exported ledger files exceed ",
    "timed out after ",
)
_SQLITE_REASONS = (
    "Could not decode to UTF-8",
    "attempt to write a readonly database",
    "database disk image is malformed",
    "database is locked",
    "database or disk is full",
    "disk I/O error",
    "file is not a database",
    "malformed database schema",
    "no such column",
    "no such table",
    "unable to open database file",
)


@dataclass
class _RunLedgerError(Exception):
    position: int
    original: Exception


def _ledger_reason(text: str, secrets: Sequence[str]) -> str:
    if text.startswith(_LEDGER_PLAIN):
        return redact_secrets(text, secrets)
    if text.endswith(" is not stored as bytes"):
        return "a record or niche archive is not stored as bytes"
    for reason in _LEDGER_REASONS:
        if text.startswith(reason):
            detail = text.removeprefix(f"{reason}: ")
            return ": ".join(
                [reason, *(known for known in _SQLITE_REASONS if detail.startswith(known))]
            )
    return "damaged or unreadable ledger"


def _safe_error(
    exc: Exception, secrets: Sequence[str], path_names: Collection[str] | None
) -> Exception:
    """A new error without cause or context.

    The text of a ledger error without an errno becomes a fixed reason, in some cases with a
    path. In paths and in all other texts, configured secrets are masked as ``redact_secrets``
    finds them, so not in an escaped or changed form.

    It keeps the errno, and the type if that is a built-in ``OSError`` or one of the types
    listed here, the most specific first. Any other type becomes the base that is listed.
    """
    if isinstance(exc, OSError):
        kind = type(exc) if type(exc).__module__ == "builtins" else OSError
        for known in (SnapshotLockTimeoutError, LedgerUnavailableError):
            if isinstance(exc, known):
                kind = known
                break
        if exc.errno is None and isinstance(exc, LedgerUnavailableError):
            return kind(_ledger_reason(str(exc), secrets))
        if exc.errno is None:
            return kind(redact_secrets(str(exc), secrets))
        reason, path = redact_secrets(exc.strerror or "os error", secrets), exc.filename
        if path is None:
            return kind(exc.errno, reason)
        text = os.fsdecode(path) if isinstance(path, bytes) else str(path)
        if path_names is None:
            return kind(exc.errno, reason, redact_secrets(text, secrets))
        name = Path(text).name
        return kind(exc.errno, reason, name if name in path_names else "<path>")
    if isinstance(exc, UnicodeError):  # It holds the whole text.
        return ValueError("invalid Unicode")
    kinds = (
        *(UnsafeRecordIdError, LedgerIntegrityError, LedgerError, LedgerDatabaseError),
        *(QuarantineLimitError, _DuplicateField, JSONNestingError, RecursionError, RuntimeError),
    )
    kind = next((known for known in kinds if isinstance(exc, known)), ValueError)
    if isinstance(exc, LedgerError | LedgerDatabaseError):
        return kind(_ledger_reason(str(exc), secrets))
    if str(exc).startswith("invalid literal for int()"):  # The position of a ledger stop.
        return kind("a stored number is not an integer")
    return kind(redact_secrets(str(exc), secrets))


def call_with_safe_errors[T](
    run: Callable[[], T], secrets: Sequence[str], path_names: Collection[str] | None = None
) -> T:
    """Run a reader. Replace its errors as in ``_safe_error``.

    ``secrets`` is read when an error occurs, so ``run`` can add to it. Until all secrets are
    known, a path can hold one: with ``path_names`` only these file names are shown.
    Other types, such as ``TypeError``, pass unchanged. No reader is known to raise one with
    input data in its text.
    """
    try:
        return run()
    except _RunLedgerError as failure:
        # Add the position only after replacing any stored text with a known reason.
        original = failure.original
        error = _safe_error(original, secrets, path_names).with_traceback(original.__traceback__)
        prefix = redact_secrets(f"run {failure.position}: ", secrets)
        if isinstance(error, OSError) and error.errno is not None:
            error.strerror = prefix + (error.strerror or "os error")
        else:
            error.args = (prefix + str(error),)
    except (ValueError, OSError, RuntimeError, LedgerError) as exc:
        error = _safe_error(exc, secrets, path_names).with_traceback(exc.__traceback__)
    raise error  # Outside of the handler, so that the original is not its context.


class SecretScoreError(ValueError):
    """A score is a configured secret, so its row must stay out."""


def require_publishable_score(row: Mapping[str, object], extra_secrets: Sequence[str]) -> None:
    """Refuse a row whose score is a configured secret. The one rule for all writers.

    A score cannot be masked without changing the measurement, so the whole row stays out.
    Only fields with the name of a score are checked, in the row and in each step. Values
    calculated from a score, confidence, turn numbers, times, counters and exit codes are not.
    A step without any known key is a journal line that was copied whole. Its names say nothing,
    so there every number at the top level is checked, except a turn number and an exit code.
    The message names the field, never the value.
    """
    steps = [_as_dict(step) or {} for step in _as_list(row.get("tool_trace")) or []]
    for place, fields in (("", row), *(("tool_trace[].", step) for step in steps)):
        copied_whole = bool(place) and not any(key in fields for key in _JOURNAL_KEYS)
        for name, value in fields.items():
            if not _is_score_name(name) and not (
                copied_whole
                and isinstance(value, int | float)
                and _snake(name) not in ("turn", "exit_code")
            ):
                continue
            if any(_is_secret_number(number, extra_secrets) for number in _numbers(value)):
                safe_name = redact_secrets(name, extra_secrets)[:80]
                raise SecretScoreError(f"its {place}{safe_name} holds a configured secret")


class RedactedRow(NamedTuple):
    witness_meta: dict[str, object]
    patch_diff: str
    evidence: TraceEvidence


def redact_trace_row(
    row: Mapping[str, object], evidence: TraceEvidence, extra_secrets: Sequence[str]
) -> RedactedRow:
    """What is left of a checked row after redaction. The one rule for all readers.

    ``check_trace_row`` compared the raw values, but redaction can change or drop one of them.
    Raise ``ValueError`` if the metadata is then invalid. If the patch changes, the receipts
    are for a text that the reader does not have, so they prove nothing about it.
    """
    require_publishable_score(row, extra_secrets)

    def redact(value: object) -> object:
        return _redact_obj(value, extra_secrets, max_str_chars=sys.maxsize)

    raw_meta = cast(dict[str, object], row["witness_meta"])
    meta = cast(dict[str, object], redact(raw_meta))
    merge_metadata(meta, {k: redact(row[k]) for k in METADATA_KEYS if k in row}, METADATA_KEYS)
    meta["security_acceptance"] = raw_meta["security_acceptance"]
    patch = redact_secrets(cast(str, row["patch_diff"]), extra_secrets)
    if patch != row["patch_diff"]:
        level = min(evidence.level, int(EvidenceLevel.LIMITED))
        evidence = evidence._replace(level=level, key_check="unsigned")
    return RedactedRow(meta, patch, evidence)


def _repeats(values: Iterable[str | None]) -> bool:
    known = [value for value in values if value is not None]
    return len(set(known)) != len(known)


def _is_finite_float(value: object) -> bool:
    return is_finite_number(value)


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


_LABEL_KEYS = frozenset({"tag", "tags", "label", "labels"})
_GYM_MARKERS = frozenset(
    {"closed_model_non_gym", "closed_frontier_quarantined", "unverified_quarantined"}
)


def _open_parent(obj: Mapping[str, object]) -> bool:
    witness = _as_dict(obj.get("witness_meta")) or {}
    metadata = _as_dict(obj.get("metadata")) or {}
    for location in (obj, metadata, witness):
        current: Mapping[str, object] | None = location
        while current is not None:
            if current.get("provider_model_verified", True) is not True:
                return False
            current = _as_dict(current.get("provenance"))
    fields = {**witness, **metadata, **obj}
    served = open_identity(fields.get("served_model"))
    return (
        fields.get("rights_class") == "open_weight_oss"
        and served is not None
        and served == open_identity(fields.get("provider_model"))
    )


def is_gym_quarantined(source: dict[str, object]) -> bool:
    """Inspect raw labels before projection. Only JSON false negates a marker key.

    Match whole strings, never substrings. Descend through label and rights
    containers, not arbitrary text, patches or serialized tool responses.
    Attempt metadata is string-only: label fields may encode comma-separated
    values or JSON lists. Exhausting an inspection budget means quarantine.
    A label starting with ``[`` must be valid JSON, even for free-form labels.
    """
    remaining = 10_000

    def tagged(value: object, depth: int) -> bool:
        nonlocal remaining
        remaining -= 1
        if remaining < 0 or depth > 32:
            return True
        if isinstance(value, str):
            return value.strip().casefold() in _GYM_MARKERS
        if (items := _as_list(value)) is not None:
            return any(tagged(item, depth + 1) for item in items)
        mapping = _as_dict(value)
        if mapping is not None:
            if len(mapping) > remaining:
                return True
            for raw_key, item in mapping.items():
                key = raw_key.strip().casefold()
                if key == "rights_class" and item is not None and item != "open_weight_oss":
                    return True
                if key in {
                    "model",
                    "model_id",
                    "provider",
                    "provenance",
                    "teacher_model",
                    "teacher",
                    "source_model",
                    "base_model",
                    "model_name",
                    "served_model",
                    "provider_model",
                    "served_models",
                    "provider_models",
                }:
                    for model in _as_list(item) or [item]:
                        info = _as_dict(model) or {}
                        names = (
                            model,
                            info.get("model_name"),
                            info.get("name"),
                            info.get("model"),
                            info.get("model_id"),
                        )
                        if any(isinstance(name, str) and is_closed_model(name) for name in names):
                            return True
                if key in _GYM_MARKERS and item is not False:
                    return True
                if key in _LABEL_KEYS and isinstance(item, str):
                    if len(item) > 65_536:
                        return True
                    if item.lstrip().startswith("["):
                        try:
                            item = json.loads(item, object_pairs_hook=_unique_fields)
                        except (ValueError, RecursionError):
                            return True
                    elif "," in item:
                        item = item.split(",", remaining)
                if (
                    depth
                    or isinstance(item, str)
                    or "rights" in key
                    or key in _LABEL_KEYS
                    or key
                    in {"metadata", "witness_meta", "provenance", "turn_provenance", "messages"}
                ) and tagged(item, depth + 1):
                    return True
        return False

    return tagged(source, 0)


class QuarantineLimitError(ValueError):
    """Abort rather than skip evidence that cannot be inspected within bounds."""


class QuarantineLineage:
    """Follow ancestry only from parent to child, not to siblings.

    Fully redacted IDs are indistinguishable. Chains sharing the same
    redaction placeholder can therefore be excluded together.
    """

    def __init__(self) -> None:
        self.children: dict[str, set[str]] = {}
        self.present: set[str] = set()
        self.uncertain: set[str] = set()
        self.orphans: dict[str | None, set[str]] = {}
        self.last_orphan_source = ""
        self.aliases: dict[str, str] = {}
        self.alias_edges: dict[str, set[str]] = {}

    def add(self, child: str, ancestors: Iterable[str | None]) -> None:
        child = child.strip()
        for ancestor in ancestors:
            if ancestor and ancestor.strip() and ancestor.strip() != child:
                # Compare raw IDs first: distinct relatives can redact to one ID.
                parent = self.aliases.get(ancestor.strip(), ancestor.strip())
                self.children.setdefault(parent, set()).add(self.aliases.get(child, child))

    def observe(
        self, obj: Mapping[str, object], *, source: str, redact_with: Sequence[str] | None = None
    ) -> None:

        def ids(key: str) -> list[str]:
            value = obj.get(key)
            raw = [
                item.strip()
                for item in _as_list(value) or [value]
                if isinstance(item, str) and item.strip()
            ]
            if redact_with is not None:
                for item in raw:
                    safe = redact_secrets(item, redact_with)
                    if safe != item:
                        self.aliases[item] = safe
            return raw

        children = ids("attempt_id")
        exported = [self.aliases.get(child, child) for child in children]
        self.present.update(exported)
        if redact_with is not None and not _open_parent(obj):
            self.uncertain.update(exported)
        chain = ids("lineage_attempt_ids")
        # The harvester writes nearest parent first. This also recovers
        # edges for ancestors whose own rows predate lineage export.
        for child, ancestor in itertools.pairwise(chain):
            self.add(child, (ancestor,))
        parents = ids("parent_attempt_id") + ids("root_attempt_id") + ids("seed_attempt_id") + chain
        if len(children) * len(parents) > 100_000:
            raise QuarantineLimitError(f"{source}: ambiguous lineage exceeds inspection limit")
        for child in children:
            self.add(child, parents)

    def note_orphan(self, obj: Mapping[str, object], source: str) -> None:
        attempts = obj.get("attempt_id")
        if all(_as_nonempty_str(a) for a in _as_list(attempts) or [attempts]):
            return
        records, receipts = obj.get("record_id"), obj.get("receipt_id")
        ids = _as_list(records) or [records]
        owners = _as_list(receipts) or [receipts]
        if len(ids) * len(owners) > 100_000:
            raise QuarantineLimitError(f"{source}: ambiguous orphan")
        for value in ids:
            rid = _as_nonempty_str(value)
            if rid and _RECORD_ID_RE.fullmatch(rid.strip()):
                for owner in owners:
                    self.orphans.setdefault(_as_nonempty_str(owner), set()).add(rid.strip())
                self.last_orphan_source = source

    def recover_owners(self) -> set[str]:
        """Match missing owners against known IDs without unbounded pair scans."""
        if not self.orphans:
            return set()
        candidates = self.present.union(self.children, self.aliases, self.alias_edges)
        if len(candidates) * len(self.orphans) > 1_000_000 or (
            sum(map(len, candidates)) * len(self.orphans)
            + sum(len(receipt or "") for receipt in self.orphans) * len(candidates)
            > 128 * 1024 * 1024
        ):
            # The budget is aggregate. Locate the last orphan, not row content.
            raise QuarantineLimitError(
                f"{self.last_orphan_source}: quarantine owner recovery exceeds inspection limit"
            )
        return {
            self.aliases.get(aid, aid)
            for receipt, digests in self.orphans.items()
            for aid in candidates
            if compute_record_id(aid, receipt) in digests
        }

    def uncertain_descendants(self) -> set[str]:
        seeds = {child for aid in self.uncertain for child in self.children.get(aid, ())}
        return seeds | self.descendants(seeds)

    def descendants(self, direct: set[str]) -> set[str]:
        """Iterative closure handles cross-file chains, duplicate edges and cycles."""
        pending = list(direct)
        inherited: set[str] = set()
        while pending:
            aid = pending.pop()
            for child in self.children.get(aid, set()) | self.alias_edges.get(aid, set()):
                if child not in direct and child not in inherited:
                    inherited.add(child)
                    pending.append(child)
        return inherited


# Rollout IDs are run-local. Attempt and receipt IDs are content addressed.
_Node = tuple[str, str]


_IDENTITY_FIELDS = ("served_model", "provider_model", "rights_class")
_ANCESTRY_FIELDS = (
    "parent_attempt_id",
    "root_attempt_id",
    "seed_attempt_id",
    "lineage_attempt_ids",
)


def _ancestry_ids(ancestry: Mapping[str, object]) -> set[str]:
    return {
        item.strip()
        for value in ancestry.values()
        for item in _as_list(value) or [value]
        if isinstance(item, str) and item.strip()
    }


@dataclass
class _Evidence:
    """Raw claims, never exported. Track turns even if no tool step survives."""

    claims: dict[str, str] = field(default_factory=dict[str, str])
    turns: set[str] = field(default_factory=set[str])
    incomplete: bool = False

    def add(self, key: str, value: str) -> None:
        self.incomplete |= self.claims.setdefault(key, value) != value

    def observe(self, source: Mapping[str, object], *, turn: bool = False) -> None:
        for key, values in _provenance(source).items():
            if key in _IDENTITY_FIELDS:
                for value in values:
                    self.add(key, value)
                if turn:
                    self.turns.add(key)

    def missing_from(self, witness: Mapping[str, object]) -> bool:
        return self.incomplete or any(witness.get(k) != self.claims[k] for k in self.turns)


def _has_closed_turn(steps: Iterable[Mapping[str, object]]) -> bool:
    """Read the live agent's model label before redaction or clipping."""
    for step in steps:
        if step.get("tool") == "llm.turn":
            summary = (_as_str(step.get("input_summary")) or "").strip().casefold()
            match = re.match(r"model\s*=\s*(.+)", summary)
            if match and is_closed_model(match[1].partition(" finish_reason=")[0]):
                return True
    return False


def _step_counts(entries: Iterable[object]) -> Counter[bytes]:
    """Compare turn content and multiplicity, not transcript verification state."""
    counts: Counter[bytes] = Counter()
    verified_prompt = False
    for item in entries:
        step = _as_dict(item)
        if step is None or step.get("source") != "trajectory":
            continue
        fields = [
            step.get(k)
            for k in (
                "tool",
                "input_summary",
                "output_summary",
                "reasoning_content",
                "trajectory_clipped",
            )
        ]
        # Re-verification can replace a tool result's observation status with
        # transcript_mismatch, but preserves the verified prompt boundary.
        if step.get("tool") == "prompt":
            verified_prompt = step.get("prompt_complete") is True
        for index, flag in ((1, "prompt_complete"), (2, "observation_complete")):
            value = fields[index]
            checked = step.get(flag) is True or (
                index == 2
                and verified_prompt
                and step.get("tool") != "llm.turn"
                and step.get("observation_error") == "transcript_mismatch"
            )
            if checked and isinstance(value, str):
                meter = _METER.search(value)
                if meter and meter.end() == len(value):
                    fields[index] = value[: meter.start()]
        encoded = json.dumps(fields, sort_keys=True, allow_nan=False).encode()
        counts[hashlib.sha256(encoded).digest()] += 1
    return counts


@dataclass
class _StepCoverage:
    written: Counter[bytes] | None = None
    omitted: Counter[bytes] | None = None
    indexed: Counter[bytes] | None = None
    disagree: bool = False

    def observe(self, counts: Counter[bytes], written: bool) -> None:
        # A repeated copy must not inflate the number of available occurrences.
        seen = self.written if written else self.omitted
        if seen is None:
            if written:
                self.written = counts.copy()
            else:
                self.omitted = counts.copy()
            return
        if not written and seen != counts:
            self.disagree = True
        for key, count in counts.items():
            seen[key] = max(seen[key], count)

    def lost(self) -> bool:
        reference = self.written if self.written is not None else self.indexed
        if reference is None:
            return self.disagree
        return self.omitted is not None and not self.omitted <= reference


class _Quarantine:
    """Keep every possible ownership edge, even when attribution is ambiguous."""

    def __init__(self) -> None:
        self.edges: dict[_Node, set[_Node]] = {}
        self.lineage = QuarantineLineage()
        self.blocked: set[_Node] = set()
        self.attempts: set[str] = set()
        self.problems: dict[str, str] = {}
        self.run = "prior"
        self.prior_ids: list[str] = []
        self.traced_ids: set[str] = set()
        self.evidence: dict[_Node, _Evidence] = {}
        self.dropped: set[str] = set()
        self.copies: dict[_Node, list[tuple[bool, Counter[bytes]]]] = {}
        self.indexed: dict[_Node, list[Counter[bytes]]] = {}
        self.divergent_records: set[str] = set()
        self.incomplete_ancestors: set[str] = set()
        # Exported IDs that hide an owner and a different ancestor. Counting only.
        self.masked_ancestors: set[str] = set()
        self.projections: dict[str, list[Mapping[str, object]]] = {}
        self.attempt_metadata: dict[str, list[Mapping[str, object]]] = {}
        # Prior rows without attempt_id:
        # (record_id, witness, dropped, ancestor loss, ancestry fields, source).
        self.unowned: list[
            tuple[str, Mapping[str, object], bool, bool, dict[str, object], str]
        ] = []

    def note_steps(
        self,
        aid: str | None,
        rid: str,
        entries: Iterable[object],
        *,
        written: bool,
        indexed: bool = False,
    ) -> None:
        node = ("attempt", aid.strip()) if aid else ("record", rid)
        counts = _step_counts(entries)
        self.copies.setdefault(node, []).append((written, counts))
        if indexed:
            self.indexed.setdefault(node, []).append(counts)

    def spellings(self, ids: set[str]) -> set[str]:
        """Add the raw and exported spelling of every attempt ID."""
        aliases = self.lineage.aliases
        expanded = ids | {aliases[aid] for aid in ids if aid in aliases}
        return expanded | {raw for raw, safe in aliases.items() if safe in expanded}

    def record_owners(self, rid: str) -> set[str]:
        """Attempts that own a prior row, also when only its receipt links them.

        Stop at attempts and at other records. Walking past them would credit
        this row's steps to another attempt that shares a rollout, and could
        hide that attempt's own loss.
        """
        start: _Node = ("record", rid)
        if direct := {aid for kind, aid in self.edges.get(start, ()) if kind == "attempt"}:
            return direct
        owners: set[str] = set()
        receipts: set[str] = set()
        seen: set[_Node] = {start}
        pending: list[_Node] = [start]
        while pending:
            for node in self.edges.get(pending.pop(), ()):
                if node in seen:
                    continue
                seen.add(node)
                kind, identity = node
                if kind == "attempt":
                    owners.add(identity)
                elif kind != "record":
                    pending.append(node)
                    if kind == "receipt":
                        receipts.add(identity)
        # A foreign trajectory can claim the same receipt. The record ID hashes
        # the exported owner, so use it to choose when it can be recomputed.
        aliases = self.lineage.aliases
        exact = {
            aid
            for aid in owners
            for receipt in receipts
            if rid
            in (compute_record_id(aid, receipt), compute_record_id(aliases.get(aid, aid), receipt))
        }
        return exact or owners

    def adopt_unowned(self) -> None:
        aliases = self.lineage.aliases
        for rid, witness, dropped, incomplete, ancestry, source in self.unowned:
            owners = self.record_owners(rid)
            # Lineage edges use exported IDs, so two raw IDs with one mask look
            # like a self edge. An ID that may be the owner proves no ancestor,
            # and neither does a masked spelling, which has no alias.
            others = {aliases.get(raw) for raw in _ancestry_ids(ancestry) - owners}
            self.masked_ancestors.update(
                safe for aid in owners if (safe := aliases.get(aid)) and safe in others
            )
            for aid in owners:
                # The ledger that names the owner may not repeat its ancestors.
                self.lineage.observe({**ancestry, "attempt_id": aid}, source=source)
                self.projections.setdefault(aid, []).append(witness)
                if dropped:
                    self.dropped.add(aid)
                if incomplete:
                    self.incomplete_ancestors.add(aid)

    def resolve_steps(self) -> None:
        # Prefer retained rows, including an explicitly empty trajectory.
        # Only when none are retained can an index stand in as a reference.
        coverage: dict[str, _StepCoverage] = {}
        aliases = self.lineage.aliases
        for node, copies in self.copies.items():
            owners = {node[1]} if node[0] == "attempt" else self.record_owners(node[1])
            for aid in owners:
                owner = coverage.setdefault(aliases.get(aid, aid), _StepCoverage())
                for written, counts in copies:
                    owner.observe(counts, written)
                for counts in self.indexed.get(node, ()):
                    if owner.indexed is None:
                        owner.indexed = Counter()
                    for key, count in counts.items():
                        owner.indexed[key] = max(owner.indexed[key], count)
        for aid, owner in coverage.items():
            if owner.lost():
                self.dropped.add(aid)
        self.dropped = self.spellings(self.dropped)
        for rid in self.prior_ids:
            if self.record_owners(rid) & self.dropped:
                self.divergent_records.add(rid)

    def resolve_evidence(self, extras: Sequence[str]) -> None:
        # Reuse ownership (not ancestry). A later duplicate, ambiguous rollout,
        # or transcript found only by filename must not hide an earlier claim.
        seen: set[_Node] = set()
        for start in list(self.evidence):
            if start in seen:
                continue
            combined = _Evidence()
            pending = [start]
            while pending:
                node = pending.pop()
                if node in seen:
                    continue
                seen.add(node)
                pending.extend(self.edges.get(node, ()))
                if part := self.evidence.get(node):
                    for key, value in part.claims.items():
                        combined.add(key, value)
                    combined.turns.update(part.turns)
                    combined.incomplete |= part.incomplete
                self.evidence[node] = combined
        self.adopt_unowned()
        self.resolve_steps()
        self.dropped.update({redact_secrets(aid, extras) for aid in self.dropped})

    def resolve_ancestors(self, traces: Sequence[HarvestedTrace]) -> None:
        # Include attempts rejected by split/quality gates. For an unexported
        # parent compare its turns to the ledger aggregate, not an empty trace.
        for trace in traces:
            self.projections.setdefault(trace.attempt_id.strip(), []).append(trace.witness_meta)
        # Group both spellings: a prior row can use the raw ID that is now
        # masked. Keep every copy so the order of the runs does not matter.
        aliases = self.lineage.aliases
        exported: dict[str, list[Mapping[str, object]]] = {}
        unexported: dict[str, list[Mapping[str, object]]] = {}
        for grouped, source in (
            (exported, self.projections),
            (unexported, self.attempt_metadata),
        ):
            for aid, copies in source.items():
                grouped.setdefault(aliases.get(aid, aid), []).extend(copies)
        damaged = self.dropped | self.incomplete_ancestors
        for (kind, aid), evidence in self.evidence.items():
            if kind != "attempt":
                continue
            safe = aliases.get(aid, aid)
            projections = exported.get(safe) or unexported.get(safe) or [{}]
            if any(evidence.missing_from(meta) for meta in projections):
                damaged.add(aid)
        # Start at children so an attempt with its own loss can also have a
        # damaged ancestor. Follow known edges even across runs and append rows.
        damaged = self.spellings(damaged)
        children = {child for aid in damaged for child in self.lineage.children.get(aid, ())}
        self.incomplete_ancestors = self.spellings(
            self.incomplete_ancestors | children | self.lineage.descendants(children)
        )

    def register_attempt(self, aid: str, obj: Mapping[str, object]) -> None:
        aid = aid.strip()
        self.attempts.add(aid)
        if not _open_parent(obj):
            self.lineage.uncertain.add(aid)
        problem = _as_nonempty_str(obj.get("problem_id"))
        if problem and self.problems.setdefault(aid, problem) != problem:
            self.problems[aid] = "unknown"

    def observe(
        self,
        obj: dict[str, object],
        *,
        source: str,
        payload: dict[str, object] | None = None,
        journal: str | None = None,
        record: str | None = None,
        marked: bool = False,
        fallback: _Node | None = None,
        compare_payload: bool = True,
    ) -> None:
        nodes: list[_Node] = []
        for part in (obj, payload or {}):
            if aid := _as_nonempty_str(part.get("attempt_id")):
                nodes.append(("attempt", aid.strip()))
                self.lineage.observe(part, source=source)
            if receipt := _as_nonempty_str(part.get("receipt_id")):
                nodes.append(("receipt", receipt))
            if tid := _as_nonempty_str(part.get("trajectory_id")):
                nodes.append((f"transcript:{self.run}", tid))
            for fields in (part, _as_dict(part.get("metadata")) or {}):
                for key in ("rollout_id", "leg_id"):
                    if rid := _as_nonempty_str(fields.get(key)):
                        nodes.append((self.run, rid))
        if fallback and fallback not in nodes:
            nodes.append(fallback)
        if journal:
            nodes.extend([("attempt", journal.strip()), (self.run, journal)])
        if record:
            nodes.append(("record", record))
        if not nodes:
            return
        evidence = self.evidence.setdefault(nodes[0], _Evidence())
        evidence.observe(obj)
        if payload and compare_payload:
            evidence.observe(payload)
        if record:
            witness = _as_dict(obj.get("witness_meta")) or {}
            evidence.observe(witness)
            evidence.incomplete |= obj.get("provenance_incomplete") is True
            # Rows written before the loss flag existed still carry the clip marker.
            dropped = obj.get("trajectory_steps_dropped") is True or any(
                step.get("source") == "trajectory" and step.get("trajectory_clipped") is True
                for item in _as_list(obj.get("tool_trace")) or ()
                if (step := _as_dict(item)) is not None
            )
            incomplete = obj.get("ancestor_evidence_incomplete") is True
            if aid := _as_nonempty_str(obj.get("attempt_id")):
                self.projections.setdefault(aid.strip(), []).append(witness)
                if dropped:
                    self.dropped.add(aid.strip())
                if incomplete:
                    self.incomplete_ancestors.add(aid.strip())
            else:
                # The owner may only be known once every ledger is loaded.
                ancestry = {key: obj[key] for key in _ANCESTRY_FIELDS if key in obj}
                self.unowned.append((record, witness, dropped, incomplete, ancestry, source))
        if marked or is_gym_quarantined(obj) or (payload and is_gym_quarantined(payload)):
            self.blocked.update(nodes)
            if record:
                self.lineage.note_orphan(obj, source)
        for other in nodes[1:]:
            self.link(nodes[0], other)

    def link(self, first: _Node, second: _Node) -> None:
        self.edges.setdefault(first, set()).add(second)
        self.edges.setdefault(second, set()).add(first)

    def resolve(self, extras: Sequence[str]) -> None:
        # An owner or seed may exist only in a previous output/index. Its ID
        # there can be the raw or exported spelling. Count the raw owner once.
        # A row without attempt_id can be the only one that names an ancestor.
        named = {aid for *_, ancestry, _ in self.unowned for aid in _ancestry_ids(ancestry)}
        for aid in (
            self.attempts
            | self.lineage.children.keys()
            | self.lineage.present
            | named
            | {aid for kind, aid in self.blocked if kind == "attempt"}
            | {aid for kind, aid in self.edges if kind == "attempt"}
        ):
            safe_id = redact_secrets(aid, extras)
            if safe_id != aid:
                # Prior record IDs hash the exported spelling. Check both
                # spellings without an extra redaction pass over the ledger.
                self.link(("attempt", aid), ("attempt", safe_id))
                self.lineage.aliases[aid] = safe_id
                self.lineage.alias_edges.setdefault(aid, set()).add(safe_id)
                self.lineage.alias_edges.setdefault(safe_id, set()).add(aid)
                if aid in self.attempts:
                    self.attempts.discard(safe_id)
        # Expand uncertain identities before following any real ancestry edge.
        uncertain = self.lineage.uncertain
        aliases = self.lineage.aliases
        uncertain.update({aliases.get(aid, aid) for aid in uncertain})
        uncertain.update(aid for aid, safe in aliases.items() if safe in uncertain)
        self.blocked.update(("attempt", aid) for aid in self.lineage.recover_owners())
        pending = list(self.blocked)
        while pending:
            for owner in self.edges.get(pending.pop(), ()):
                if owner not in self.blocked:
                    self.blocked.add(owner)
                    pending.append(owner)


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
    extra_secrets_files: tuple[str | Path, ...] = ()
    max_patch_bytes: int = DEFAULT_MAX_PATCH_BYTES
    max_trace_events: int = DEFAULT_MAX_TRACE_EVENTS
    max_trace_field_chars: int = DEFAULT_MAX_TRACE_FIELD_CHARS
    # With keys, every positive record must be signed by one of them.
    trusted_keys: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        require_witness_keys(self.trusted_keys)
        if self.baseline_metric is not None and not _is_finite_float(self.baseline_metric):
            raise ValueError(f"baseline_metric must be finite, got {self.baseline_metric!r}")
        if self.direction is not None and self.direction not in _VALID_DIRECTIONS:
            raise ValueError(f"direction must be one of {sorted(_VALID_DIRECTIONS)}")
        if not _is_finite_float(self.noise_floor_ratio) or self.noise_floor_ratio < 0.0:
            raise ValueError("noise_floor_ratio must be finite and >= 0.0")
        if type(self.min_replicates) is not int or not (
            1 <= self.min_replicates <= MAX_CONFIG_REPLICATES
        ):
            raise ValueError(f"min_replicates must be an integer in 1..{MAX_CONFIG_REPLICATES}")
        if type(self.min_evidence_level) is not int or not (0 <= self.min_evidence_level <= 4):
            raise ValueError("min_evidence_level must be an integer in 0..4")
        if type(self.include_non_improving) is not bool:
            raise ValueError("include_non_improving must be a bool")
        if type(self.include_negatives) is not bool:
            raise ValueError("include_negatives must be a bool")
        if type(self.max_patch_bytes) is not int or not (
            64 <= self.max_patch_bytes <= MAX_CONFIG_PATCH_BYTES
        ):
            raise ValueError(f"max_patch_bytes must be an integer in 64..{MAX_CONFIG_PATCH_BYTES}")
        if type(self.max_trace_events) is not int or not (
            1 <= self.max_trace_events <= MAX_CONFIG_TRACE_EVENTS
        ):
            raise ValueError(f"max_trace_events must be an integer in 1..{MAX_CONFIG_TRACE_EVENTS}")
        if type(self.max_trace_field_chars) is not int or not (
            64 <= self.max_trace_field_chars <= MAX_CONFIG_TRACE_FIELD_CHARS
        ):
            raise ValueError(
                f"max_trace_field_chars must be an integer in 64..{MAX_CONFIG_TRACE_FIELD_CHARS}"
            )


@dataclass(frozen=True)
class HarvestedTrace:
    """Verified, secret-redacted RLVR or SFT training record.

    Additive v1 evidence: missing flags on legacy rows are unknown, not false.
    Dropped means trajectory normalization lost steps or an attributable record,
    or any copy had more than ``max_trace_events`` steps. It also includes a step missing from the written copies or, if none were written,
    from the indexed copies. Without either reference, disagreement between
    rejected copies counts as loss. Verification status is not step content,
    but a missing transcript can change prompt splitting and redaction.
    Redaction and size changes can change step content. Compare tool name,
    input, output, reasoning and clipping, counting repeated steps. Incomplete means
    conflicting model or rights claims, malformed turns, or turn claims absent
    from witness_meta. For fully verified open escalations only the last turn
    must match, as in the live writer. Lane 18 must also read
    ``ancestor_evidence_incomplete``: a known ancestor had either loss, even
    if it was not exported. These flags do not certify missing ancestors.
    """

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
    parent_attempt_id: str | None = None
    root_attempt_id: str | None = None
    lineage_attempt_ids: tuple[str, ...] = ()
    trajectory_steps_dropped: bool = False
    provenance_incomplete: bool = False
    ancestor_evidence_incomplete: bool = False
    # The counted receipts, unchanged except for host telemetry, which no ID or signature covers.
    witness_receipts: tuple[dict[str, object], ...] = ()
    witness_key_check: KeyCheck = "unsigned"
    # The direction that chose the metric, or None if neither problem nor config stated one.
    direction: DirectionKind | None = None

    def __post_init__(self) -> None:
        if self.direction is not None and self.direction not in _VALID_DIRECTIONS:
            raise ValueError("invalid direction")
        if self.witness_key_check not in KEY_CHECKS:
            raise ValueError("invalid witness_key_check")
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version: {self.schema_version!r}")
        if not self.record_id or not self.run_id or not self.problem_id or not self.attempt_id:
            raise ValueError("record_id, run_id, problem_id, and attempt_id must be non-empty")
        if self.parent_attempt_id is not None and not _as_nonempty_str(self.parent_attempt_id):
            raise ValueError("invalid parent_attempt_id")
        if self.root_attempt_id is not None and not _as_nonempty_str(self.root_attempt_id):
            raise ValueError("invalid root_attempt_id")
        if any(not _as_nonempty_str(aid) for aid in self.lineage_attempt_ids):
            raise ValueError("lineage_attempt_ids must contain only non-empty strings")
        if self.split not in _VALID_SPLITS:
            raise ValueError(f"invalid split: {self.split!r}")
        if not self.verdict:
            raise ValueError("verdict must be non-empty")
        if type(self.evidence_level) is not int or self.evidence_level < 0:
            raise ValueError("evidence_level must be a non-negative int")
        if type(self.replicates) is not int or self.replicates < 0:
            raise ValueError("replicates must be a non-negative int")
        if (
            type(self.trajectory_steps_dropped) is not bool
            or type(self.provenance_incomplete) is not bool
            or type(self.ancestor_evidence_incomplete) is not bool
        ):
            raise ValueError("trace evidence flags must be bools")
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
            _check_positive_fields(vars(self))

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "record_id": self.record_id,
            "run_id": self.run_id,
            "problem_id": self.problem_id,
            "attempt_id": self.attempt_id,
            "parent_attempt_id": self.parent_attempt_id,
            "root_attempt_id": self.root_attempt_id,
            "lineage_attempt_ids": list(self.lineage_attempt_ids),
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
            "direction": self.direction,
            "reward": self.reward,
            "patch_diff": self.patch_diff,
            "tool_trace": [dict(entry) for entry in self.tool_trace],
            "trajectory_steps_dropped": self.trajectory_steps_dropped,
            "provenance_incomplete": self.provenance_incomplete,
            "ancestor_evidence_incomplete": self.ancestor_evidence_incomplete,
            "witness_meta": dict(self.witness_meta),
            "witness_receipts": [dict(receipt) for receipt in self.witness_receipts],
            "witness_key_check": self.witness_key_check,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, allow_nan=False)


def key_check_summary(counts: Mapping[KeyCheck, int]) -> dict[str, object]:
    """The weakest key check among positive records, what it means, and the counts."""
    present: list[KeyCheck] = [check for check in KEY_CHECKS if counts.get(check)]
    weakest = present[0] if present else None
    return {
        "witness_key_check": weakest,
        "witness_key_check_note": KEY_CHECK_NOTES[weakest] if weakest else "No positive records.",
        "witness_key_checks": {check: counts.get(check, 0) for check in KEY_CHECKS},
    }


@dataclass(frozen=True)
class HarvestReport:
    """Count distinct attempts, separating direct restrictions from descendants.

    This includes non-exported intermediate attempts. A directly restricted
    descendant counts only in ``quarantined``, never in both counters.
    ``unknown_parents`` counts distinct referenced ancestors with no attempt
    or prior row among these inputs. It is not an exclusion count. Use this
    figure to check ledger coverage: a failed parent may be known here yet
    absent from the bridge because the parent was not exported.
    ``witness_key_checks`` counts the positive records of the output, including
    those kept from an earlier harvest, by how their signers were checked now.
    """

    runs_scanned: int = 0
    runs_without_gap_tracking: int = 0
    records_written: int = 0
    sft_positive: int = 0
    rlvr_positive: int = 0
    rlvr_negative: int = 0
    duplicates_skipped: int = 0
    rejected_vacuous: int = 0
    rejected_unverified: int = 0
    skipped_corrupt: int = 0
    unverified_transcripts: int = 0
    schema_version: int = SCHEMA_VERSION
    quarantined: int = 0
    quarantined_descendants: int = 0
    unknown_parents: int = 0
    quarantined_descendants_by_problem: dict[str, int] = field(default_factory=dict[str, int])
    witness_key_checks: dict[KeyCheck, int] = field(default_factory=dict[KeyCheck, int])
    skipped_secret_scores: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            **key_check_summary(self.witness_key_checks),
            "schema_version": self.schema_version,
            "runs_scanned": self.runs_scanned,
            "runs_without_gap_tracking": self.runs_without_gap_tracking,
            "quarantined": self.quarantined,
            "quarantined_descendants": self.quarantined_descendants,
            "unknown_parents": self.unknown_parents,
            "quarantined_descendants_by_problem": self.quarantined_descendants_by_problem,
            "records_written": self.records_written,
            "sft_positive": self.sft_positive,
            "rlvr_positive": self.rlvr_positive,
            "rlvr_negative": self.rlvr_negative,
            "duplicates_skipped": self.duplicates_skipped,
            "rejected_vacuous": self.rejected_vacuous,
            "rejected_unverified": self.rejected_unverified,
            "skipped_secret_scores": self.skipped_secret_scores,
            "skipped_corrupt": self.skipped_corrupt,
            "unverified_transcripts": self.unverified_transcripts,
        }


@dataclass
class _MutableCounters:
    runs_scanned: int = 0
    records_written: int = 0
    sft_positive: int = 0
    rlvr_positive: int = 0
    rlvr_negative: int = 0
    runs_without_gap_tracking: int = 0
    duplicates_skipped: Counter[str] = field(default_factory=Counter[str])
    rejected_vacuous: Counter[str] = field(default_factory=Counter[str])
    rejected_unverified: Counter[str] = field(default_factory=Counter[str])
    skipped_secret_scores: Counter[str] = field(default_factory=Counter[str])
    skipped_corrupt: int = 0
    unverified_transcripts: int = 0

    quarantine: _Quarantine = field(default_factory=_Quarantine)
    quarantined: int = 0
    quarantined_descendants: int = 0
    unknown_parents: int = 0
    quarantined_descendants_by_problem: dict[str, int] = field(default_factory=dict[str, int])
    key_checks: Counter[KeyCheck] = field(default_factory=Counter[KeyCheck])
    # What the problem records of the input state, by the problem_id as it is exported.
    directions: dict[str, set[DirectionKind]] = field(default_factory=dict[str, set[DirectionKind]])

    def freeze(self) -> HarvestReport:
        # A restriction discovered in a later run supersedes earlier gate
        # rejections or duplicate skips for the same attempt.
        def remaining(counts: Counter[str]) -> int:
            return sum(
                count
                for aid, count in counts.items()
                if ("attempt", aid.strip()) not in self.quarantine.blocked
            )

        return HarvestReport(
            runs_scanned=self.runs_scanned,
            runs_without_gap_tracking=self.runs_without_gap_tracking,
            quarantined=self.quarantined,
            quarantined_descendants=self.quarantined_descendants,
            unknown_parents=self.unknown_parents,
            quarantined_descendants_by_problem=self.quarantined_descendants_by_problem,
            records_written=self.records_written,
            sft_positive=self.sft_positive,
            rlvr_positive=self.rlvr_positive,
            rlvr_negative=self.rlvr_negative,
            duplicates_skipped=remaining(self.duplicates_skipped),
            rejected_vacuous=remaining(self.rejected_vacuous),
            rejected_unverified=remaining(self.rejected_unverified),
            skipped_secret_scores=remaining(self.skipped_secret_scores),
            skipped_corrupt=self.skipped_corrupt,
            unverified_transcripts=self.unverified_transcripts,
            witness_key_checks=dict(self.key_checks),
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
    replayed_from_base_sha: str | None
    environment_digest: str | None

    provenance: dict[str, set[str]]
    # The stored proof fields as they are, and the whole record if it is intact.
    proof: dict[str, object]
    receipt: VerificationReceipt | None

    def support(self, trusted_keys: tuple[str, ...]) -> tuple[int, KeyCheck] | None:
        """What this record proves, or None if it carries proof that does not hold."""
        if self.receipt is not None:
            return _support(self.receipt, trusted_keys)
        malformed = any(not isinstance(self.proof[key], str | None) for key in _PROOF_FIELDS[:4])
        if malformed or any(self.proof[key] is not None for key in _PROOF_FIELDS[4:]):
            return None
        return min(self.evidence_level, int(EvidenceLevel.LIMITED)), "unsigned"

    @property
    def plain(self) -> bool:
        """An unsigned development record, without any proof field or higher claim."""
        return self.evidence_level <= EvidenceLevel.LIMITED and all(
            self.proof[key] is None for key in _PROOF_FIELDS[4:]
        )

    def evidence_signature(self) -> tuple[object, ...]:
        return (
            json.dumps(self.proof, sort_keys=True),
            self.attempt_id,
            self.problem_id,
            self.verdict,
            self.metric_value,
            self.evidence_level,
            self.security_acceptance,
            self.replayed_from_base_sha,
            self.environment_digest,
        )


class _ReceiptIndex:
    def __init__(self) -> None:
        self.by_attempt: dict[str, list[_ParsedReceipt]] = {}
        self.by_id: dict[str, _ParsedReceipt] = {}
        self.tainted_attempts: set[str] = set()
        self.tainted_receipt_ids: set[str] = set()


@dataclass(frozen=True)
class _ParsedAttempt:
    attempt_id: str
    problem_id: str
    base_sha: str | None
    model_id: str | None
    patch_diff: str
    metadata: dict[str, str]
    parent_attempt_id: str | None = None


@dataclass(frozen=True)
class _ProblemMeta:
    problem_id: str
    direction: DirectionKind
    baseline_metric: float | None
    base_sha: str | None
    command_sha256: str | None
    direction_stated: bool = field(default=True, compare=False)


@dataclass(frozen=True)
class _TaggedTraceEntry:
    run_id: str | None
    rollout_id: str | None
    attempt_id: str | None
    entry: dict[str, object]


@dataclass(frozen=True)
class _TaggedPayload:
    run_id: str | None
    rollout_id: str | None
    payload: dict[str, object]


@dataclass(frozen=True)
class _StatusMetadata:
    run_id: str | None
    leg_by_attempt: dict[str, dict[str, object]]
    frontier_best: set[str]
    ambiguous_rollouts: set[str]
    ambiguous_attempts: set[str]


def _provenance(source: Mapping[str, object]) -> dict[str, set[str]]:
    candidates: dict[str, set[str]] = {}
    for fields in (source, _as_dict(source.get("metadata")) or {}):
        for key in (*_IDENTITY_FIELDS, "provenance"):
            if value := _as_nonempty_str(fields.get(key)):
                candidates.setdefault(key, set()).add(value.strip())
    return candidates


class _TelemetryIndex:
    def __init__(self) -> None:
        self.run_id: str | None = None
        self.has_multiple_runs: bool = False
        self.tracked: bool = False
        self.attempt_to_rollout: dict[str, str] = {}
        self.rollout_to_attempt: dict[str, str] = {}
        self.ambiguous_rollouts: set[str] = set()
        self.ambiguous_attempts: set[str] = set()
        self.conflicting_oracle_attempts: set[str] = set()
        self.conflicting_leg_attempts: set[str] = set()
        self.conflicting_screen_attempts: set[str] = set()
        self.oracle_by_attempt: dict[str, _TaggedPayload] = {}
        self.leg_by_attempt: dict[str, _TaggedPayload] = {}
        self.screen_by_attempt: dict[str, _TaggedPayload] = {}
        self.provenance_by_rollout: dict[str, dict[str, set[str]]] = {}
        self.turn_names_by_rollout: dict[str, dict[str, set[str]]] = {}
        self.model_by_rollout: dict[str, str] = {}
        self.trace_by_rollout: dict[str, list[_TaggedTraceEntry]] = {}
        self.trace_by_attempt: dict[str, list[_TaggedTraceEntry]] = {}


def _decode_line(raw: bytes, source: str) -> str:
    with contextlib.suppress(UnicodeDecodeError):  # That error holds the whole line.
        return raw.decode("utf-8").strip()
    raise ValueError(f"{source}: invalid UTF-8")


def _read_text_nofollow(path: Path, *, max_bytes: int = _MAX_READ_FILE_BYTES) -> str:
    if path.is_symlink():
        raise ValueError(f"refusing symlink path: {path}")
    return read_bounded_bytes(path, max_bytes=max_bytes, refuse_ancestor_symlinks=False).decode(
        "utf-8"
    )


def _load_json_object(path: Path, counters: _MutableCounters) -> dict[str, object] | None:
    if path.is_symlink() or not path.is_file():
        return None
    try:
        raw = _read_text_nofollow(path)
        parsed: object = loads_strict_json(raw, object_pairs_hook=_unique_fields)
    except _DuplicateField as exc:
        raise _DuplicateField(f"{path.name}:1: duplicate field") from exc
    except (OSError, ValueError):
        counters.skipped_corrupt += 1
        return None
    obj = _as_dict(parsed)
    if obj is None:
        counters.skipped_corrupt += 1
        return None
    return obj


def _load_problems(
    ledger_dir: Path, counters: _MutableCounters
) -> tuple[dict[str, _ProblemMeta], set[str]]:
    problems: dict[str, _ProblemMeta] = {}
    corrupt_problems: set[str] = set()
    problems_dir = ledger_dir / "problems"
    if problems_dir.is_symlink() or not problems_dir.is_dir():
        return problems, corrupt_problems

    for entry in scandir_bounded_paths(
        problems_dir,
        max_entries=MAX_DIR_ENTRIES,
        suffix=".json",
        refuse_dir_symlinks=False,
        refuse_entry_symlinks=False,
    ):
        if entry.is_symlink() or not entry.is_file():
            continue
        obj = _load_json_object(entry, counters)
        if obj is None:
            corrupt_problems.add(entry.stem)
            continue

        problem_id = _as_nonempty_str(obj.get("problem_id"))
        if problem_id is None:
            counters.skipped_corrupt += 1
            corrupt_problems.add(entry.stem)
            continue

        raw_verifier = obj.get("verifier")
        verifier = _as_dict(raw_verifier)
        if raw_verifier is not None and verifier is None:
            counters.skipped_corrupt += 1
            corrupt_problems.add(problem_id)
            problems.pop(problem_id, None)
            continue

        # Distinguish genuinely absent direction from explicit null or invalid values.
        has_verifier_dir = verifier is not None and "direction" in verifier
        has_top_dir = "direction" in obj
        raw_verifier_dir = (
            verifier.get("direction") if has_verifier_dir and verifier is not None else None
        )
        raw_top_dir = obj.get("direction") if has_top_dir else None
        if (has_verifier_dir and raw_verifier_dir is None) or (has_top_dir and raw_top_dir is None):
            counters.skipped_corrupt += 1
            corrupt_problems.add(problem_id)
            problems.pop(problem_id, None)
            continue
        if (
            raw_verifier_dir is not None
            and raw_top_dir is not None
            and raw_verifier_dir != raw_top_dir
        ):
            counters.skipped_corrupt += 1
            corrupt_problems.add(problem_id)
            problems.pop(problem_id, None)
            continue
        raw_dir = raw_verifier_dir if raw_verifier_dir is not None else raw_top_dir
        if raw_dir is None:
            direction: DirectionKind = MetricDirection.MINIMIZE.value
        elif isinstance(raw_dir, str) and raw_dir in _VALID_DIRECTIONS:
            direction = cast(DirectionKind, raw_dir)
        else:
            counters.skipped_corrupt += 1
            corrupt_problems.add(problem_id)
            problems.pop(problem_id, None)
            continue

        # Distinguish genuinely absent baseline_metric from malformed values.
        raw_baseline = obj.get("baseline_metric")
        if raw_baseline is None:
            baseline: float | None = None
        else:
            baseline = _as_finite_float(raw_baseline)
            if baseline is None:
                counters.skipped_corrupt += 1
                corrupt_problems.add(problem_id)
                problems.pop(problem_id, None)
                continue

        base_sha = _as_nonempty_str(obj.get("base_sha"))
        if base_sha is None and "base_sha" in obj:  # Blank or null is not absent.
            counters.skipped_corrupt += 1
            corrupt_problems.add(problem_id)
            problems.pop(problem_id, None)
            continue
        words = _as_list(verifier.get("command")) if verifier is not None else None
        command = [word for word in words or () if isinstance(word, str)]
        meta = _ProblemMeta(
            problem_id=problem_id,
            direction=direction,
            baseline_metric=baseline,
            base_sha=base_sha,
            command_sha256=sha256_text(shlex.join(command))
            if words and len(command) == len(words)
            else None,
            direction_stated=raw_dir is not None,
        )
        if problem_id in corrupt_problems:
            continue
        existing = problems.get(problem_id)
        if existing is not None and existing != meta:
            counters.skipped_corrupt += 1
            corrupt_problems.add(problem_id)
            problems.pop(problem_id, None)
            continue
        problems[problem_id] = meta

    return problems, corrupt_problems


def _load_attempts(ledger_dir: Path, counters: _MutableCounters) -> dict[str, _ParsedAttempt]:
    attempts: dict[str, _ParsedAttempt] = {}
    attempts_dir = ledger_dir / "attempts"
    if attempts_dir.is_symlink():
        raise ValueError("symlink attempts directory")
    if not attempts_dir.is_dir():
        return attempts
    for entry in scandir_bounded_paths(
        attempts_dir,
        max_entries=MAX_DIR_ENTRIES,
        suffix=".json",
        refuse_dir_symlinks=False,
        refuse_entry_symlinks=False,
    ):
        obj = _load_json_object(entry, counters)
        if obj is None:
            counters.quarantine.blocked.add(("attempt", entry.stem))
            continue
        attempt_id = _as_nonempty_str(obj.get("attempt_id"))
        stem = ("attempt", entry.stem.strip())
        counters.quarantine.observe(obj, source=f"{entry.name}:1", fallback=stem)
        if not attempt_id or attempt_id.strip() != entry.stem.strip():
            counters.quarantine.blocked.add(stem)
        if attempt_id:
            counters.quarantine.register_attempt(attempt_id, obj)
        problem_id = _as_nonempty_str(obj.get("problem_id"))
        patch_diff = _as_str(obj.get("patch_diff"))
        if attempt_id is None or problem_id is None or patch_diff is None:
            counters.skipped_corrupt += 1
            continue
        raw_parent = obj.get("parent_attempt_id")
        if raw_parent is None:
            parent_attempt_id: str | None = None
        elif isinstance(raw_parent, str):
            parent_attempt_id = raw_parent.strip() or None
        else:
            counters.skipped_corrupt += 1
            continue
        base_sha = _as_nonempty_str(obj.get("base_sha"))
        if base_sha is None and "base_sha" in obj:  # Blank or null is not absent.
            counters.skipped_corrupt += 1
            continue
        model_obj = _as_dict(obj.get("model"))
        model_id = _as_nonempty_str(model_obj.get("model_name")) if model_obj else None
        raw_meta = _as_dict(obj.get("metadata")) or {}
        metadata: dict[str, str] = {}
        for k, v in raw_meta.items():
            if isinstance(v, str):
                metadata[k] = v
            elif v is not None:
                metadata[k] = str(v)
        # Projection also sees stringified legacy metadata, not just raw JSON strings.
        counters.quarantine.evidence[("attempt", attempt_id.strip())].observe(metadata)
        counters.quarantine.attempt_metadata.setdefault(attempt_id.strip(), []).append(
            {key: metadata[key].strip() for key in _IDENTITY_FIELDS if key in metadata}
        )
        attempts[attempt_id] = _ParsedAttempt(
            attempt_id=attempt_id,
            problem_id=problem_id,
            base_sha=base_sha,
            model_id=model_id,
            patch_diff=patch_diff,
            metadata=metadata,
            parent_attempt_id=parent_attempt_id,
        )
    return attempts


def _resolve_attempt_lineage(
    attempt_id: str,
    attempts: Mapping[str, _ParsedAttempt],
) -> tuple[str | None, str, tuple[str, ...]]:
    """Resolve ``(parent_attempt_id, root_attempt_id, lineage_attempt_ids)`` for an attempt.

    Walks ``parent_attempt_id`` across the full ledger (including ancestors that
    are not exported). ``lineage_attempt_ids`` lists discovered ancestors from
    direct parent to root (excluding ``attempt_id``). Cycles terminate
    deterministically using ``min(visited)`` as the canonical root.
    """
    current = attempts.get(attempt_id)
    direct_parent = current.parent_attempt_id if current is not None else None
    visited: set[str] = {attempt_id}
    ancestors: list[str] = []
    root = attempt_id
    next_parent = direct_parent
    while next_parent is not None:
        if next_parent in visited:
            root = min(visited)
            break
        visited.add(next_parent)
        ancestors.append(next_parent)
        root = next_parent
        parent_obj = attempts.get(next_parent)
        if parent_obj is None:
            break
        next_parent = parent_obj.parent_attempt_id
    return direct_parent, root, tuple(ancestors)


def _intact_receipt(obj: Mapping[str, object]) -> VerificationReceipt | None:
    """The complete record, if its content matches its ID. Older ledgers hold partial ones."""
    try:
        receipt = _load_receipt(obj)
        return receipt if receipt_id_matches_content(receipt) else None
    except (ValueError, OverflowError):
        return None


def _load_receipts(ledger_dir: Path, counters: _MutableCounters) -> _ReceiptIndex:
    index = _ReceiptIndex()
    receipts_dir = ledger_dir / "receipts"
    if receipts_dir.is_symlink():
        raise ValueError("symlink receipts directory")
    if not receipts_dir.is_dir():
        return index

    for entry in scandir_bounded_paths(
        receipts_dir,
        max_entries=MAX_DIR_ENTRIES,
        suffix=".json",
        refuse_dir_symlinks=False,
        refuse_entry_symlinks=False,
    ):
        obj = _load_json_object(entry, counters)
        if obj is None:
            counters.quarantine.blocked.add(("receipt", entry.stem))
            index.tainted_receipt_ids.add(entry.stem)
            continue

        receipt_id = _as_nonempty_str(obj.get("receipt_id"))
        stem = entry.stem.strip()
        counters.quarantine.observe(obj, source=f"{entry.name}:1", fallback=("receipt", stem))
        if not receipt_id or receipt_id.strip() != stem:
            for suspect in (stem, receipt_id, receipt_id.strip() if receipt_id else None):
                if suspect is not None:
                    counters.quarantine.blocked.add(("receipt", suspect))
                    index.tainted_receipt_ids.add(suspect)
        attempt_id = _as_nonempty_str(obj.get("attempt_id"))
        problem_id = _as_nonempty_str(obj.get("problem_id"))
        verdict = _as_nonempty_str(obj.get("verdict"))
        evidence_level = _as_int(obj.get("evidence_level"))
        security_acceptance = _as_bool(obj.get("security_acceptance"))

        raw_replayed = obj.get("replayed_from_base_sha")
        replayed_from_base_sha = (
            _as_nonempty_str(raw_replayed) if raw_replayed is not None else None
        )
        replayed_invalid = "replayed_from_base_sha" in obj and replayed_from_base_sha is None

        raw_env = obj.get("environment_digest")
        environment_digest = _as_nonempty_str(raw_env) if raw_env is not None else None
        env_invalid = raw_env is not None and environment_digest is None

        raw_metric = obj.get("metric_value")
        metric_value = _as_finite_float(raw_metric) if raw_metric is not None else None
        metric_invalid = raw_metric is not None and metric_value is None

        if (
            receipt_id is None
            or attempt_id is None
            or problem_id is None
            or verdict is None
            or verdict not in _VALID_VERDICTS
            or evidence_level is None
            or evidence_level < 0
            or security_acceptance is None
            or metric_invalid
            or replayed_invalid
            or env_invalid
        ):
            counters.skipped_corrupt += 1
            if attempt_id is not None:
                index.tainted_attempts.add(attempt_id)
            if receipt_id is not None:
                index.tainted_receipt_ids.add(receipt_id)
            index.tainted_receipt_ids.add(entry.stem)
            continue

        verified_at = _parse_iso_utc(_as_str(obj.get("verified_at")))
        failure_reason = _as_str(obj.get("failure_reason"))
        parsed = _ParsedReceipt(
            receipt_id=receipt_id,
            attempt_id=attempt_id,
            problem_id=problem_id,
            verdict=verdict,
            metric_value=metric_value,
            evidence_level=evidence_level,
            security_acceptance=security_acceptance,
            verified_at=verified_at,
            failure_reason=failure_reason,
            replayed_from_base_sha=replayed_from_base_sha,
            environment_digest=environment_digest,
            provenance=_provenance(obj),
            proof={key: obj.get(key) for key in _PROOF_FIELDS},
            receipt=_intact_receipt(obj),
        )

        existing = index.by_id.get(receipt_id)
        if existing is not None:
            if existing.evidence_signature() != parsed.evidence_signature():
                counters.skipped_corrupt += 1
                index.tainted_receipt_ids.add(receipt_id)
                index.tainted_attempts.add(existing.attempt_id)
                index.tainted_attempts.add(parsed.attempt_id)
            continue

        index.by_id[receipt_id] = parsed
        index.by_attempt.setdefault(attempt_id, []).append(parsed)

    for receipts in index.by_attempt.values():
        receipts.sort(key=lambda r: (r.verified_at, r.receipt_id))
    return index


def _load_relay_batches(
    run_dir: Path, ledger_dir: Path, counters: _MutableCounters
) -> tuple[dict[str, list[list[str]]], set[str]]:
    """Read ``relay/<problem_id>.json`` batch lists from ``ledger/relay`` (or ``run_dir/relay``)."""
    batches_by_problem: dict[str, list[list[str]]] = {}
    corrupt_problems: set[str] = set()

    relay_dirs: list[Path] = []
    ledger_relay = ledger_dir / "relay"
    run_relay = run_dir / "relay"
    if ledger_relay.is_symlink():
        raise ValueError(f"refusing symlink relay directory: {ledger_relay}")
    if run_relay.is_symlink():
        raise ValueError(f"refusing symlink relay directory: {run_relay}")
    if ledger_relay.is_dir():
        relay_dirs.append(ledger_relay)
    elif run_relay.is_dir():
        relay_dirs.append(run_relay)

    for relay_dir in relay_dirs:
        for entry in scandir_bounded_paths(
            relay_dir,
            max_entries=MAX_DIR_ENTRIES,
            suffix=".json",
            refuse_dir_symlinks=False,
            refuse_entry_symlinks=False,
        ):
            if entry.is_symlink():
                raise ValueError(f"refusing symlink relay file: {entry}")
            if not entry.is_file():
                continue
            problem_id = entry.stem
            try:
                raw = _read_text_nofollow(entry)
                parsed: object = loads_strict_json(raw, object_pairs_hook=_unique_fields)
            except (OSError, ValueError):
                counters.skipped_corrupt += 1
                corrupt_problems.add(problem_id)
                continue
            outer = _as_list(parsed)
            if outer is None:
                counters.skipped_corrupt += 1
                corrupt_problems.add(problem_id)
                continue
            validated_batches: list[list[str]] = []
            valid = True
            for raw_batch in outer:
                inner = _as_list(raw_batch)
                if inner is None or not inner:
                    valid = False
                    break
                batch: list[str] = []
                for item in inner:
                    rid = _as_nonempty_str(item)
                    if rid is None:
                        valid = False
                        break
                    batch.append(rid)
                if not valid:
                    break
                validated_batches.append(batch)
            if not valid:
                counters.skipped_corrupt += 1
                corrupt_problems.add(problem_id)
                continue
            batches_by_problem[problem_id] = validated_batches

    return batches_by_problem, corrupt_problems


# live_agent appends this budget reminder to the previous message AFTER
# recording its ToolStep. Preserve it in replay, including on the user turn.
_METER = re.compile(
    r"\nTurn ([0-9]{1,9})/([0-9]{1,9})\. (?:75% warning: prepare to finish\.|90% warning: finish now\.)? "
    r"Tokens used: [0-9]+; spent: [0-9]+ microdollars; tool output cap per call: [0-9]+ bytes\."
)


def _visible(summary: object, content: object, turn: int) -> str:
    # Both ledger surfaces are already scrubbed. Compare before the harvester's
    # additional lossy redaction. Never accept either storage boundary.
    if not isinstance(summary, str) or not isinstance(content, str):
        raise ValueError
    if (
        summary.endswith("... [TRUNCATED]")
        or len(summary) >= 16000
        or len(content) >= 65536
        or not content.startswith(summary)
    ):
        raise ValueError
    if content != summary:
        meter = _METER.fullmatch(content[len(summary) :])
        if not turn or not meter or int(meter[1]) != turn or int(meter[2]) < turn:
            raise ValueError
    return content


def _observe_transcript(
    doc: dict[str, object],
    counters: _MutableCounters,
    source: str,
    trajectory: dict[str, object] | None = None,
) -> None:
    transcript = _as_dict(doc.get("transcript")) or {}
    counters.quarantine.observe(
        doc, source=source, payload=trajectory, marked=is_gym_quarantined(transcript)
    )
    turns = transcript.get("turn_provenance", [])
    # The filename ties even a transcript without an attempt ID to its ledger record.
    owner = (f"transcript:{counters.quarantine.run}", Path(source).stem)
    evidence = counters.quarantine.evidence.setdefault(owner, _Evidence())
    if _as_list(turns) is None or ("transcript" in doc and _as_dict(doc["transcript"]) is None):
        evidence.incomplete = True
    listed = _as_list(turns) or []
    # The writer copies only the last model of an all-open escalation to the attempt.
    all_open = all(
        (t := _as_dict(v)) is not None
        and all(key in t for key in _IDENTITY_FIELDS)
        and ("metadata" not in t or _as_dict(t["metadata"]) is not None)
        and _open_parent(t)
        and all(
            (_as_dict(t.get("metadata")) or {}).get(key, t[key]) == t[key]
            for key in _IDENTITY_FIELDS
        )
        for v in listed
    )
    for index, value in enumerate(listed):
        if (turn := _as_dict(value)) is not None:
            evidence.incomplete |= any(
                fields.get(key) is not None and not _as_nonempty_str(fields[key])
                for fields in (turn, _as_dict(turn.get("metadata")) or {})
                for key in _IDENTITY_FIELDS
            )
            compare = not all_open or index == len(listed) - 1
            if compare:
                evidence.observe(turn, turn=True)
            # Never skip quarantine or ownership edges on earlier turns.
            counters.quarantine.observe(doc, source=source, payload=turn, compare_payload=compare)
        else:
            evidence.incomplete = True


def _verify_transcript(
    ledger: Path,
    trajectory: dict[str, object],
    steps: list[dict[str, object]],
    counters: _MutableCounters,
) -> str:
    tid = _as_str(trajectory.get("trajectory_id")) or ""
    directory = ledger / "transcripts"
    if not re.fullmatch("[a-f0-9]{64}", tid) or directory.is_symlink():
        return "missing_transcript"
    path = directory / f"{tid}.json"
    try:
        if not path.is_file():
            return "missing_transcript"
        raw = _read_text_nofollow(path)
        if "\ufffd" in raw:
            raise ValueError
        doc = _as_dict(loads_strict_json(raw, object_pairs_hook=_unique_fields)) or {}
        _observe_transcript(doc, counters, path.name, trajectory)
        messages = _as_list((_as_dict(doc.get("transcript")) or {}).get("messages"))
        if not messages or len(messages) < 3:
            raise ValueError
    except (_DuplicateField, JSONNestingError, RecursionError):
        raise
    except (ValueError, OSError):
        return "invalid_transcript"
    if any(
        doc.get(key) != trajectory.get(key) for key in ("trajectory_id", "attempt_id", "problem_id")
    ):
        return "transcript_mismatch"
    traj_rid = trajectory.get("receipt_id")
    doc_rid = doc.get("receipt_id")
    if (traj_rid is not None and not isinstance(traj_rid, str)) or (
        doc_rid is not None and not isinstance(doc_rid, str)
    ):
        return "transcript_mismatch"
    if traj_rid != doc_rid:
        return "transcript_mismatch"
    try:
        system, user = (_as_dict(x) or {} for x in messages[:2])
        if (
            system.get("role") != "system"
            or user.get("role") != "user"
            or not isinstance(system.get("content"), str)
            or not isinstance(user.get("content"), str)
            or steps[0].get("tool") != "prompt"
        ):
            raise ValueError
        sys_text = str(system["content"])
        user_text = str(user["content"])
        prompt = _visible(steps[0].get("input_summary"), sys_text + "\n\n" + user_text, 1)
        seen: set[str] = set()
        outputs: list[tuple[int, str]] = []
        i, j = 1, 2
        number = 1
        while j < len(messages):
            number += 1
            turn = _as_dict(messages[j]) or {}
            calls = _as_list(turn.get("tool_calls"))
            if turn.get("role") != "assistant" or not calls or steps[i]["tool"] != "llm.turn":
                raise ValueError
            action = (
                _as_dict(
                    loads_strict_json(
                        str(steps[i]["output_summary"]), object_pairs_hook=_unique_fields
                    )
                )
                or {}
            )
            if steps[i].get("reasoning_content", action.get("reasoning_content")) != turn.get(
                "reasoning_content"
            ):
                raise ValueError
            # Native tool-only turns serialize absent assistant text as null or "".
            expected, actual = action.get("content"), turn.get("content")
            if expected != actual and not (expected in (None, "") and actual in (None, "")):
                raise ValueError
            i += 1
            j += 1
            for item in calls:
                call = _as_dict(item) or {}
                fn = _as_dict(call.get("function")) or {}
                cid = _as_nonempty_str(call.get("id"))
                result = _as_dict(messages[j]) or {}
                if (
                    not cid
                    or cid in seen
                    or result.get("role") != "tool"
                    or result.get("tool_call_id") != cid
                    or fn.get("name") != steps[i]["tool"]
                ):
                    raise ValueError
                seen.add(cid)
                args = [
                    json.dumps(
                        loads_strict_json(_as_str(value) or "", object_pairs_hook=_unique_fields),
                        sort_keys=True,
                        allow_nan=False,
                    )
                    for value in (fn["arguments"], steps[i]["input_summary"])
                ]
                if args[0] != args[1]:
                    raise ValueError
                position = number if item is calls[-1] and j + 1 < len(messages) else 0
                visible = _visible(steps[i]["output_summary"], result.get("content"), position)
                outputs.append((i, visible))
                i += 1
                j += 1
        if any(s["tool"] not in ("witness.verify", "witness.screen") for s in steps[i:]):
            raise ValueError
    except (IndexError, KeyError, ValueError):
        return "transcript_mismatch"
    steps[0].update(
        input_summary=prompt,
        prompt_complete=True,
        prompt_split_index=len(sys_text),
    )
    for index, visible in outputs:
        steps[index].update(output_summary=visible, observation_complete=True)
    return "verified"


def _load_trajectory_steps(
    ledger_dir: Path, counters: _MutableCounters
) -> dict[tuple[str, str], list[dict[str, object]]]:
    steps_by_key: dict[tuple[str, str], list[dict[str, object]]] = {}
    directory = ledger_dir / "transcripts"
    if directory.is_symlink():
        raise ValueError("symlink transcript directory")
    owners: dict[str, str | None] = {}
    matched: set[str] = set()
    transcript_paths = (
        scandir_bounded_paths(
            directory,
            max_entries=MAX_DIR_ENTRIES,
            suffix=".json",
            refuse_dir_symlinks=False,
            refuse_entry_symlinks=False,
        )
        if directory.is_dir()
        else []
    )
    for path in transcript_paths:
        doc = _load_json_object(path, counters)
        owners[path.stem] = _as_nonempty_str(doc.get("attempt_id")) if doc else None
        if not doc:
            counters.quarantine.blocked.add((f"transcript:{counters.quarantine.run}", path.stem))
        else:
            _observe_transcript(doc, counters, path.name, {"trajectory_id": path.stem})
    traj_dir = ledger_dir / "trajectories"
    if traj_dir.is_symlink():
        raise ValueError("symlink trajectories directory")
    traj_paths = (
        scandir_bounded_paths(
            traj_dir,
            max_entries=MAX_DIR_ENTRIES,
            suffix=".jsonl",
            refuse_dir_symlinks=False,
            refuse_entry_symlinks=False,
        )
        if traj_dir.is_dir()
        else []
    )
    for entry in traj_paths:
        if entry.is_symlink() or not entry.is_file():
            raise ValueError(f"unreadable trajectory: {entry.name}")
        for line_no, raw_line in iter_bounded_jsonl_lines(
            entry,
            max_file_bytes=_MAX_READ_FILE_BYTES,
            max_line_bytes=MAX_JSONL_LINE_BYTES,
            max_lines=MAX_JSONL_LINES,
            refuse_ancestor_symlinks=False,
        ):
            line = _decode_line(raw_line, f"{entry.name}:{line_no}")
            if not line:
                continue
            try:
                parsed: object = loads_strict_json(line, object_pairs_hook=_unique_fields)
            except _DuplicateField as exc:
                raise _DuplicateField(f"{entry.name}:{line_no}: duplicate field") from exc
            except ValueError as exc:
                raise ValueError(f"{entry.name}:{line_no}: unreadable trajectory") from exc
            obj = _as_dict(parsed)
            if obj is None or not (attempt_id := _as_nonempty_str(obj.get("attempt_id"))):
                raise ValueError(f"{entry.name}:{line_no}: missing attempt identity")
            problem_id = _as_nonempty_str(obj.get("problem_id"))
            tid = _as_nonempty_str(obj.get("trajectory_id"))
            has_transcript = tid is not None and tid in owners
            if tid and has_transcript:
                owner = owners[tid]
                if owner is not None and owner != attempt_id:
                    counters.quarantine.dropped.update((owner.strip(), attempt_id.strip()))
                matched.add(tid)
            steps_raw = _as_list(obj.get("steps"))
            counters.quarantine.observe(
                obj,
                source=f"{entry.name}:{line_no}",
                marked=any(
                    is_gym_quarantined(step)
                    for item in steps_raw or ()
                    if (step := _as_dict(item)) is not None
                ),
            )
            if problem_id is None or steps_raw is None:
                counters.quarantine.dropped.add(attempt_id.strip())
                continue
            bucket = steps_by_key.setdefault((attempt_id, problem_id), [])
            start = len(bucket)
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
                    "output_summary": _as_str(step.get("output_summary")),
                    "exit_code": _as_int(step.get("exit_code")),
                    "duration_ms": _as_int(step.get("duration_ms")),
                }
                if tool_name == "llm.turn" and step.get("reasoning_content"):
                    normalized["reasoning_content"] = step["reasoning_content"]
                bucket.append(normalized)
            segment = bucket[start:]
            raw_traj_rid = obj.get("receipt_id")
            traj_rid_valid = raw_traj_rid is None or (
                isinstance(raw_traj_rid, str) and bool(raw_traj_rid.strip())
            )
            reason = _verify_transcript(ledger_dir, obj, segment, counters)
            dropped = len(segment) != len(steps_raw) or (not segment and has_transcript)
            if dropped:
                counters.quarantine.dropped.add(attempt_id.strip())
            if dropped or not traj_rid_valid:
                reason = "transcript_mismatch"
            if isinstance(raw_traj_rid, str) and raw_traj_rid.strip():
                for record in segment:
                    record["_trajectory_receipt_id"] = raw_traj_rid
            if reason != "verified":
                counters.unverified_transcripts += 1
                for record in segment:
                    record.update(observation_complete=False, observation_error=reason)
    # The writer saves the trajectory first, so a transcript alone means a lost record.
    for tid, owner in owners.items():
        if tid in matched:
            continue
        if owner is None:
            raise ValueError(f"{tid}.json: transcript without trajectory or attempt identity")
        counters.quarantine.dropped.add(owner.strip())
    return steps_by_key


def _load_status_metadata(run_dir: Path, counters: _MutableCounters) -> _StatusMetadata:
    """Return status.json metadata with conflict detection across leg mappings."""
    status_path = run_dir / "status.json"
    if not status_path.exists() and not status_path.is_symlink():
        return _StatusMetadata(None, {}, set(), set(), set())
    obj = _load_json_object(status_path, counters)
    if obj is None:
        raise ValueError("unreadable status.json")

    counters.quarantine.observe(obj, source="status.json:1")
    run_id = _as_nonempty_str(obj.get("run_id"))
    leg_by_attempt: dict[str, dict[str, object]] = {}
    rollout_to_attempts: dict[str, set[str]] = {}
    attempt_to_rollouts: dict[str, set[str]] = {}
    ambiguous_rollouts: set[str] = set()
    ambiguous_attempts: set[str] = set()

    summary = _as_dict(obj.get("summary"))
    if obj.get("summary") is not None and summary is None:
        raise ValueError("malformed status.json summary")
    if summary is not None and summary.get("legs") is not None:
        legs = _as_list(summary["legs"])
        if legs is None:
            raise ValueError("malformed status.json legs")
        for item in legs:
            leg = _as_dict(item)
            if leg is None:
                raise ValueError("malformed status.json leg")
            counters.quarantine.observe(leg, source=f"{status_path.name}:1")
            attempt_id = _as_nonempty_str(leg.get("attempt_id"))
            leg_id = _as_nonempty_str(leg.get("leg_id")) or _as_nonempty_str(leg.get("rollout_id"))
            if attempt_id is None:
                continue
            if attempt_id in leg_by_attempt and leg_by_attempt[attempt_id] != leg:
                ambiguous_attempts.add(attempt_id)
            leg_by_attempt[attempt_id] = leg
            if leg_id is not None:
                rollout_to_attempts.setdefault(leg_id, set()).add(attempt_id)
                attempt_to_rollouts.setdefault(attempt_id, set()).add(leg_id)
    for leg_id, aids in rollout_to_attempts.items():
        if len(aids) > 1:
            ambiguous_rollouts.add(leg_id)
            ambiguous_attempts.update(aids)
            counters.skipped_corrupt += 1
    for attempt_id, lids in attempt_to_rollouts.items():
        if len(lids) > 1:
            if attempt_id not in ambiguous_attempts:
                counters.skipped_corrupt += 1
            ambiguous_attempts.add(attempt_id)
            ambiguous_rollouts.update(lids)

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

    return _StatusMetadata(
        run_id=run_id,
        leg_by_attempt=leg_by_attempt,
        frontier_best=frontier_best,
        ambiguous_rollouts=ambiguous_rollouts,
        ambiguous_attempts=ambiguous_attempts,
    )


def _open_sqlite_readonly(db_path: Path) -> sqlite3.Connection:
    """Open SQLite read-only without silently dropping uncheckpointed WAL/journal."""
    if db_path.is_symlink():
        raise ValueError(f"refusing symlink sqlite path: {db_path}")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        db_fd = os.open(db_path, flags)
    except OSError as exc:
        raise ValueError(f"unreadable sqlite database path: {db_path}") from exc
    try:
        info = os.fstat(db_fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"sqlite path is not a regular file: {db_path}")
        total_bytes = info.st_size
        if total_bytes > MAX_SQLITE_DB_BYTES:
            raise ValueError(
                f"sqlite database exceeds maximum size ({total_bytes} > {MAX_SQLITE_DB_BYTES} bytes)"
            )
    finally:
        os.close(db_fd)

    for suffix in ("wal", "shm", "journal"):
        sidecar = db_path.parent / f"{db_path.name}-{suffix}"
        try:
            sidecar_info = os.lstat(sidecar)
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(sidecar_info.st_mode):
            raise ValueError(f"refusing symlink sqlite sidecar: {sidecar}")
        if not stat.S_ISREG(sidecar_info.st_mode):
            raise ValueError(f"sqlite sidecar is not a regular file: {sidecar}")
        if suffix in ("wal", "journal"):
            total_bytes += sidecar_info.st_size
            if total_bytes > MAX_SQLITE_DB_BYTES:
                raise ValueError(
                    f"sqlite database and sidecars exceed maximum size ({total_bytes} > {MAX_SQLITE_DB_BYTES} bytes)"
                )

    base_uri = db_path.absolute().as_uri()
    sqlite_value_limit = max(1, MAX_JSONL_LINE_BYTES)
    con: sqlite3.Connection | None = None
    try:
        con = sqlite3.connect(f"{base_uri}?mode=ro", uri=True, timeout=SQLITE_TIMEOUT_S)
        con.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, sqlite_value_limit)
        con.execute("PRAGMA query_only = ON")
        con.execute("SELECT 1").fetchone()
        return con
    except sqlite3.OperationalError as exc:
        if con is not None:
            con.close()
        has_uncheckpointed = any(
            (db_path.parent / f"{db_path.name}-{suffix}").exists() for suffix in ("wal", "journal")
        )
        if has_uncheckpointed:
            raise ValueError(
                f"refusing immutable read on uncheckpointed SQLite WAL/journal: {db_path}"
            ) from exc
        imm_con: sqlite3.Connection | None = None
        try:
            imm_con = sqlite3.connect(
                f"{base_uri}?mode=ro&immutable=1", uri=True, timeout=SQLITE_TIMEOUT_S
            )
            imm_con.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, sqlite_value_limit)
            imm_con.execute("PRAGMA query_only = ON")
            return imm_con
        except BaseException:
            if imm_con is not None:
                imm_con.close()
            raise
    except BaseException:
        if con is not None:
            con.close()
        raise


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


def _oracle_signature(payload: Mapping[str, object]) -> tuple[object, ...]:
    return (
        _as_nonempty_str(payload.get("receipt_id")),
        _as_nonempty_str(payload.get("verdict")),
        _as_finite_float(payload.get("metric_value")),
        _as_int(payload.get("replicates")),
        _as_int(payload.get("evidence_level")),
        _as_bool(payload.get("security_acceptance")),
    )


def _leg_signature(payload: Mapping[str, object]) -> tuple[object, ...]:
    raw_reps = payload.get("replicates")
    reps_key: object = (type(raw_reps).__name__, raw_reps)
    return (
        _as_nonempty_str(payload.get("stop_reason")),
        reps_key,
        _as_bool(payload.get("promoted")),
    )


def _screen_signature(payload: Mapping[str, object]) -> tuple[object, ...]:
    return (
        _as_bool(payload.get("passed")),
        _as_bool(payload.get("escalated")),
        _as_finite_float(payload.get("metric")),
        _as_finite_float(payload.get("reference")),
        _as_nonempty_str(payload.get("reason")),
    )


def _load_telemetry(
    run_dir: Path,
    counters: _MutableCounters,
    *,
    expected_run_id: str | None = None,
) -> _TelemetryIndex:
    index = _TelemetryIndex()
    db_path = run_dir / "telemetry.sqlite"
    if db_path.is_symlink():
        raise ValueError(f"refusing symlink telemetry database: {db_path}")
    if not db_path.exists():
        return index
    if not stat.S_ISREG(os.lstat(db_path).st_mode):
        raise ValueError(f"telemetry database is not a regular file: {db_path}")

    rollout_to_attempts: dict[str, set[str]] = {}
    attempt_to_rollouts: dict[str, set[str]] = {}
    rollout_run_ids: dict[str, set[str]] = {}
    attempt_run_ids: dict[str, set[str]] = {}
    model_candidates: dict[str, set[str]] = {}
    seen_event_run_ids: set[str] = set()
    checks: dict[str | None, StreamCheck] = {}
    total_event_bytes = 0

    try:
        with contextlib.closing(_open_sqlite_readonly(db_path)) as con:
            master_rows = con.execute(
                "SELECT lower(name), type, COALESCE(sql, '') FROM main.sqlite_master "
                "WHERE lower(name) IN ('runs', 'events')"
            ).fetchall()
            schema_info = {str(name): (str(kind), str(sql)) for name, kind, sql in master_rows}
            table_columns: dict[str, set[str]] = {}
            for table_name in ("runs", "events"):
                if table_name not in schema_info:
                    continue
                obj_type, obj_sql = schema_info[table_name]
                if obj_type != "table" or obj_sql.lstrip().upper().startswith(
                    "CREATE VIRTUAL TABLE"
                ):
                    raise ValueError(
                        f"telemetry schema object '{table_name}' must be a regular table"
                    )
                xinfo_rows = con.execute(_SQLITE_XINFO_PRAGMAS[table_name]).fetchall()
                col_names: set[str] = set()
                for col in xinfo_rows:
                    if len(col) < 7:
                        raise ValueError("unreadable telemetry database")
                    hidden = int(col[6])
                    if hidden in (2, 3):
                        raise ValueError(
                            f"telemetry table '{table_name}' must not define generated columns"
                        )
                    col_names.add(str(col[1]).lower())
                table_columns[table_name] = col_names
            if "events" not in schema_info:
                raise ValueError("unreadable telemetry database")

            runs_table_ids: list[str] = []
            if "runs" in schema_info and "run_id" in table_columns.get("runs", set()):
                con.setlimit(
                    sqlite3.SQLITE_LIMIT_LENGTH,
                    max(1, min(MAX_SQLITE_RUN_FIELD_BYTES, MAX_SQLITE_RUNS_BYTES)),
                )
                total_runs_bytes = 0
                try:
                    runs_cursor = con.execute(
                        "SELECT run_id FROM runs LIMIT ?", (MAX_SQLITE_RUNS + 1,)
                    )
                    with contextlib.closing(runs_cursor):
                        for run_no, run_row in enumerate(runs_cursor, 1):
                            if run_no > MAX_SQLITE_RUNS:
                                raise ValueError(
                                    f"telemetry runs table exceeds maximum limit ({MAX_SQLITE_RUNS})"
                                )
                            if not run_row:
                                continue
                            raw_run_id = run_row[0]
                            if isinstance(raw_run_id, (bytes, bytearray)):
                                field_bytes = len(raw_run_id)
                                if field_bytes > MAX_SQLITE_RUN_FIELD_BYTES:
                                    raise ValueError(
                                        f"{db_path.name}:{run_no}: telemetry run_id exceeds maximum byte limit ({MAX_SQLITE_RUN_FIELD_BYTES})"
                                    )
                                total_runs_bytes += field_bytes
                                if total_runs_bytes > MAX_SQLITE_RUNS_BYTES:
                                    raise ValueError(
                                        f"telemetry runs exceed maximum byte budget ({MAX_SQLITE_RUNS_BYTES} bytes)"
                                    )
                                continue
                            if isinstance(raw_run_id, str):
                                field_bytes = len(raw_run_id.encode("utf-8"))
                                if field_bytes > MAX_SQLITE_RUN_FIELD_BYTES:
                                    raise ValueError(
                                        f"{db_path.name}:{run_no}: telemetry run_id exceeds maximum byte limit ({MAX_SQLITE_RUN_FIELD_BYTES})"
                                    )
                                total_runs_bytes += field_bytes
                                if total_runs_bytes > MAX_SQLITE_RUNS_BYTES:
                                    raise ValueError(
                                        f"telemetry runs exceed maximum byte budget ({MAX_SQLITE_RUNS_BYTES} bytes)"
                                    )
                                stripped = raw_run_id.strip()
                                if stripped:
                                    runs_table_ids.append(stripped)
                except sqlite3.DataError as exc:
                    if MAX_SQLITE_RUNS_BYTES < MAX_SQLITE_RUN_FIELD_BYTES:
                        raise ValueError(
                            f"telemetry runs exceed maximum byte budget ({MAX_SQLITE_RUNS_BYTES} bytes)"
                        ) from exc
                    raise ValueError(
                        f"{db_path.name}: telemetry run_id exceeds maximum byte limit ({MAX_SQLITE_RUN_FIELD_BYTES})"
                    ) from exc
            distinct_runs = sorted(set(runs_table_ids))
            if len(distinct_runs) == 1:
                index.run_id = distinct_runs[0]
            elif len(distinct_runs) > 1:
                index.has_multiple_runs = True

            con.setlimit(
                sqlite3.SQLITE_LIMIT_LENGTH,
                max(1, min(MAX_JSONL_LINE_BYTES, MAX_SQLITE_EVENT_BYTES)),
            )
            has_run_id_col = "run_id" in table_columns["events"]
            try:
                if has_run_id_col:
                    cursor = con.execute(
                        "SELECT run_id, seq, kind, event_json FROM events ORDER BY run_id ASC, seq ASC LIMIT ?",
                        (MAX_SQLITE_EVENTS + 1,),
                    )
                else:
                    cursor = con.execute(
                        "SELECT seq, kind, event_json FROM events ORDER BY seq ASC LIMIT ?",
                        (MAX_SQLITE_EVENTS + 1,),
                    )

                with contextlib.closing(cursor):
                    # Report the one-based position in the ordered event stream, never payload text.
                    for row_no, raw_row in enumerate(cursor, 1):
                        if row_no > MAX_SQLITE_EVENTS:
                            raise ValueError(
                                f"telemetry events table exceeds maximum limit ({MAX_SQLITE_EVENTS})"
                            )
                        row = (
                            raw_row
                            if has_run_id_col
                            else (None, raw_row[0], raw_row[1], raw_row[2])
                        )
                        if len(row) != 4:
                            counters.skipped_corrupt += 1
                            continue
                        row_run_raw, seq_raw, kind_raw, event_json_raw = row
                        if not isinstance(kind_raw, str) or not isinstance(event_json_raw, str):
                            raise ValueError(f"{db_path.name}:{row_no}: unreadable telemetry event")
                        if (
                            isinstance(row_run_raw, (bytes, bytearray))
                            and len(row_run_raw) > MAX_SQLITE_RUN_FIELD_BYTES
                        ) or (
                            isinstance(row_run_raw, str)
                            and len(row_run_raw.encode("utf-8")) > MAX_SQLITE_RUN_FIELD_BYTES
                        ):
                            raise ValueError(
                                f"{db_path.name}:{row_no}: telemetry run_id exceeds maximum byte limit ({MAX_SQLITE_RUN_FIELD_BYTES})"
                            )
                        if len(kind_raw.encode("utf-8")) > MAX_SQLITE_RUN_FIELD_BYTES:
                            raise ValueError(
                                f"{db_path.name}:{row_no}: telemetry kind exceeds maximum byte limit ({MAX_SQLITE_RUN_FIELD_BYTES})"
                            )
                        event_bytes = len(event_json_raw.encode("utf-8"))
                        if event_bytes > MAX_JSONL_LINE_BYTES:
                            raise ValueError(
                                f"{db_path.name}:{row_no}: telemetry event exceeds maximum byte limit ({MAX_JSONL_LINE_BYTES})"
                            )
                        total_event_bytes += event_bytes
                        if total_event_bytes > MAX_SQLITE_EVENT_BYTES:
                            raise ValueError(
                                f"telemetry events exceed maximum byte budget ({MAX_SQLITE_EVENT_BYTES} bytes)"
                            )
                        try:
                            parsed: object = loads_strict_json(
                                event_json_raw, object_pairs_hook=_unique_fields
                            )
                        except _DuplicateField as exc:
                            raise _DuplicateField(
                                f"{db_path.name}:{row_no}: duplicate field"
                            ) from exc
                        except ValueError as exc:
                            raise ValueError(
                                f"{db_path.name}:{row_no}: unreadable telemetry event"
                            ) from exc
                        event_obj = _as_dict(parsed)
                        if event_obj is None or not isinstance(event_obj.get("payload", {}), dict):
                            raise ValueError(f"{db_path.name}:{row_no}: malformed telemetry event")

                        payload = _as_dict(event_obj.get("payload")) or {}
                        seq = (
                            _as_int(seq_raw)
                            if _as_int(seq_raw) is not None
                            else _as_int(event_obj.get("seq"))
                        )
                        ts_ms = _as_int(event_obj.get("ts_ms"))

                        rollout_id = _as_nonempty_str(
                            payload.get("rollout_id")
                        ) or _as_nonempty_str(payload.get("leg_id"))
                        attempt_id = _as_nonempty_str(payload.get("attempt_id"))
                        model_id = _as_nonempty_str(event_obj.get("model_id"))

                        # MAP-Elites niche.selected events reference earlier archive attempts as
                        # seeds for later runs; they do not assert run/rollout ownership.
                        event_name = _as_str(payload.get("event")) or ""
                        metric_name = _as_str(payload.get("name")) or ""
                        is_niche_reference = (
                            kind_raw == "niche.selected"
                            or event_name == "niche.selected"
                            or metric_name == "niche_selected"
                            or (
                                (
                                    kind_raw == "niche.error"
                                    or event_name == "niche.error"
                                    or metric_name == "niche_error"
                                )
                                and _as_str(payload.get("operation")) == "select"
                            )
                        )

                        # Disputed run identity must not erase otherwise readable restrictions.
                        if not is_niche_reference:
                            counters.quarantine.observe(
                                event_obj, payload=payload, source=f"{db_path.name}:{row_no}"
                            )

                        row_run_id = _as_nonempty_str(row_run_raw)
                        ev_run_id = _as_nonempty_str(event_obj.get("run_id"))
                        # The column first: the store numbers events by it. None is one stream.
                        checks.setdefault(row_run_id or ev_run_id, StreamCheck()).add(
                            seq, kind_raw, payload
                        )
                        if (
                            row_run_id is not None
                            and ev_run_id is not None
                            and row_run_id != ev_run_id
                        ):
                            counters.skipped_corrupt += 1
                            continue
                        event_run_id = ev_run_id or row_run_id
                        if event_run_id is not None:
                            seen_event_run_ids.add(event_run_id)

                        # Track ownership mappings across ALL rows first so cross-run / cross-attempt
                        # collisions are always caught even when expected_run_id is specified.
                        if not is_niche_reference:
                            if rollout_id is not None and event_run_id is not None:
                                rollout_run_ids.setdefault(rollout_id, set()).add(event_run_id)
                            if attempt_id is not None and event_run_id is not None:
                                attempt_run_ids.setdefault(attempt_id, set()).add(event_run_id)
                            if attempt_id is not None and rollout_id is not None:
                                rollout_to_attempts.setdefault(rollout_id, set()).add(attempt_id)
                                attempt_to_rollouts.setdefault(attempt_id, set()).add(rollout_id)

                        # Do not ingest foreign-run events into payloads/traces when expected_run_id is known.
                        if (
                            expected_run_id is not None
                            and event_run_id is not None
                            and event_run_id != expected_run_id
                        ):
                            continue

                        if rollout_id is not None and not is_niche_reference:
                            is_turn = "llm.turn" in (kind_raw, event_obj.get("kind"), event_name)
                            for source in (event_obj, payload):
                                for key, values in _provenance(source).items():
                                    target = index.provenance_by_rollout
                                    if is_turn and key in ("served_model", "provider_model"):
                                        target = index.turn_names_by_rollout
                                    target.setdefault(rollout_id, {}).setdefault(key, set()).update(
                                        values
                                    )
                        if rollout_id is not None and model_id is not None:
                            model_candidates.setdefault(rollout_id, set()).add(model_id)

                        tagged = _TaggedPayload(
                            run_id=event_run_id, rollout_id=rollout_id, payload=payload
                        )
                        if kind_raw == "oracle.verdict" and attempt_id is not None:
                            prev_oracle = index.oracle_by_attempt.get(attempt_id)
                            if prev_oracle is not None and _oracle_signature(
                                prev_oracle.payload
                            ) != _oracle_signature(payload):
                                index.conflicting_oracle_attempts.add(attempt_id)
                                counters.skipped_corrupt += 1
                            else:
                                index.oracle_by_attempt[attempt_id] = tagged
                        elif kind_raw == "leg.completed" and attempt_id is not None:
                            prev_leg = index.leg_by_attempt.get(attempt_id)
                            if prev_leg is not None and _leg_signature(
                                prev_leg.payload
                            ) != _leg_signature(payload):
                                index.conflicting_leg_attempts.add(attempt_id)
                                counters.skipped_corrupt += 1
                            else:
                                index.leg_by_attempt[attempt_id] = tagged
                        elif (
                            kind_raw == "witness.screen"
                            or _as_str(payload.get("event")) == "witness.screen"
                            or (_as_str(payload.get("name")) or "").startswith("witness_screen")
                        ) and attempt_id is not None:
                            prev_screen = index.screen_by_attempt.get(attempt_id)
                            if prev_screen is not None and _screen_signature(
                                prev_screen.payload
                            ) != _screen_signature(payload):
                                index.conflicting_screen_attempts.add(attempt_id)
                                counters.skipped_corrupt += 1
                            else:
                                index.screen_by_attempt[attempt_id] = tagged

                        trace_entry = _classify_telemetry_trace_event(
                            kind_raw, payload, seq=seq, ts_ms=ts_ms
                        )
                        if trace_entry is not None:
                            tagged_trace = _TaggedTraceEntry(
                                run_id=event_run_id,
                                rollout_id=rollout_id,
                                attempt_id=attempt_id,
                                entry=trace_entry,
                            )
                            if rollout_id is not None:
                                index.trace_by_rollout.setdefault(rollout_id, []).append(
                                    tagged_trace
                                )
                            elif attempt_id is not None:
                                index.trace_by_attempt.setdefault(attempt_id, []).append(
                                    tagged_trace
                                )
            except sqlite3.DataError as exc:
                if MAX_SQLITE_EVENT_BYTES < MAX_JSONL_LINE_BYTES:
                    raise ValueError(
                        f"telemetry events exceed maximum byte budget ({MAX_SQLITE_EVENT_BYTES} bytes)"
                    ) from exc
                raise ValueError(
                    f"{db_path.name}: telemetry event exceeds maximum byte limit ({MAX_JSONL_LINE_BYTES})"
                ) from exc
    except sqlite3.DataError as exc:
        raise ValueError(f"{db_path.name}: telemetry value exceeds maximum byte limit") from exc
    except sqlite3.DatabaseError as exc:
        raise ValueError("unreadable telemetry database") from exc

    streams = [
        check
        for stream_id, check in checks.items()
        if stream_id is None or expected_run_id in (None, stream_id)
    ]
    for check in streams:
        # A lost event may have named a model that must not be trained on.
        if check.gap or (check.lifecycle and check.fault()):
            raise ValueError(f"{db_path.name}: {check.fault()}")
    index.tracked = bool(streams) and all(check.tracked for check in streams)

    if index.run_id is None and not index.has_multiple_runs:
        if len(seen_event_run_ids) == 1:
            index.run_id = next(iter(seen_event_run_ids))
        elif len(seen_event_run_ids) > 1:
            index.has_multiple_runs = True

    # Identify all ambiguous/conflicting rollout_id <-> attempt_id and run_id mappings.
    for rollout_id, mapped_attempts in rollout_to_attempts.items():
        if len(mapped_attempts) > 1:
            index.ambiguous_rollouts.add(rollout_id)
            index.ambiguous_attempts.update(mapped_attempts)
            counters.skipped_corrupt += 1

    for rollout_id, rids in rollout_run_ids.items():
        if len(rids) > 1:
            if rollout_id not in index.ambiguous_rollouts:
                counters.skipped_corrupt += 1
            index.ambiguous_rollouts.add(rollout_id)
            index.ambiguous_attempts.update(rollout_to_attempts.get(rollout_id, ()))

    for attempt_id, mapped_rollouts in attempt_to_rollouts.items():
        if len(mapped_rollouts) > 1:
            if attempt_id not in index.ambiguous_attempts:
                counters.skipped_corrupt += 1
            index.ambiguous_attempts.add(attempt_id)
            index.ambiguous_rollouts.update(mapped_rollouts)

    for attempt_id, rids in attempt_run_ids.items():
        if len(rids) > 1:
            if attempt_id not in index.ambiguous_attempts:
                counters.skipped_corrupt += 1
            index.ambiguous_attempts.add(attempt_id)
            index.ambiguous_rollouts.update(attempt_to_rollouts.get(attempt_id, ()))

    # Populate only unambiguous 1-to-1 rollout <-> attempt bindings and models.
    for attempt_id, mapped_rollouts in attempt_to_rollouts.items():
        if attempt_id in index.ambiguous_attempts or len(mapped_rollouts) != 1:
            continue
        rollout_id = next(iter(mapped_rollouts))
        if rollout_id in index.ambiguous_rollouts:
            continue
        index.attempt_to_rollout[attempt_id] = rollout_id
        index.rollout_to_attempt[rollout_id] = attempt_id

    for rollout_id, models in model_candidates.items():
        if rollout_id in index.ambiguous_rollouts:
            continue
        if len(models) == 1:
            index.model_by_rollout[rollout_id] = next(iter(models))

    return index


@dataclass(frozen=True)
class _JournalEntry:
    run_id: str | None
    rollout_id: str | None
    attempt_id: str | None
    entry: dict[str, object]


def _load_journals(run_dir: Path, counters: _MutableCounters) -> dict[str, list[_JournalEntry]]:
    """Read ``journals/*.jsonl`` keyed by filename stem (rollout_id or attempt_id)."""
    journals: dict[str, list[_JournalEntry]] = {}
    journals_dir = run_dir / "journals"
    if journals_dir.is_symlink():
        raise ValueError("symlink journals directory")
    if not journals_dir.is_dir():
        return journals
    for entry in scandir_bounded_paths(
        journals_dir,
        max_entries=MAX_DIR_ENTRIES,
        suffix=".jsonl",
        refuse_dir_symlinks=False,
        refuse_entry_symlinks=False,
    ):
        if entry.is_symlink() or not entry.is_file():
            counters.quarantine.observe({}, journal=entry.stem, source=entry.name, marked=True)
            continue
        try:
            stream = open_bounded_regular_stream(
                entry, max_bytes=_MAX_READ_FILE_BYTES, refuse_ancestor_symlinks=False
            )
        except (OSError, ValueError):
            counters.quarantine.observe({}, journal=entry.stem, source=entry.name, marked=True)
            counters.skipped_corrupt += 1
            continue
        events: list[_JournalEntry] = []
        valid_utf8 = True
        with stream:
            for line_no, raw_line in iter_bounded_stream_lines(
                stream,
                name=entry.name,
                max_file_bytes=_MAX_READ_FILE_BYTES,
                max_line_bytes=MAX_JSONL_LINE_BYTES,
                max_lines=MAX_JSONL_LINES,
            ):
                try:
                    line = raw_line.decode("utf-8").strip()
                except UnicodeDecodeError:
                    counters.quarantine.observe(
                        {}, journal=entry.stem, source=entry.name, marked=True
                    )
                    counters.skipped_corrupt += 1
                    valid_utf8 = False
                    break
                if not line:
                    continue
                try:
                    parsed: object = loads_strict_json(line, object_pairs_hook=_unique_fields)
                except _DuplicateField as exc:
                    raise _DuplicateField(f"{entry.name}:{line_no}: duplicate field") from exc
                except ValueError:
                    counters.quarantine.observe(
                        {}, journal=entry.stem, source=entry.name, marked=True
                    )
                    counters.skipped_corrupt += 1
                    continue
                obj = _as_dict(parsed)
                if obj is None:
                    counters.quarantine.observe(
                        {}, journal=entry.stem, source=entry.name, marked=True
                    )
                    counters.skipped_corrupt += 1
                    continue
                counters.quarantine.observe(
                    obj, journal=entry.stem, source=f"{entry.name}:{line_no}"
                )
                entry_run_id = _as_nonempty_str(obj.get("run_id"))
                entry_rollout_id = _as_nonempty_str(obj.get("rollout_id")) or _as_nonempty_str(
                    obj.get("leg_id")
                )
                entry_attempt_id = _as_nonempty_str(obj.get("attempt_id"))

                normalized: dict[str, object] = {"source": "journal"}
                for key in _JOURNAL_KEYS:
                    if key in obj:
                        normalized[key] = obj[key]
                if len(normalized) == 1:
                    for k, v in obj.items():
                        normalized[k] = v
                events.append(
                    _JournalEntry(
                        run_id=entry_run_id,
                        rollout_id=entry_rollout_id,
                        attempt_id=entry_attempt_id,
                        entry=normalized,
                    )
                )
        if valid_utf8:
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
    *,
    direction: DirectionKind,
) -> tuple[_ParsedReceipt, float]:
    metrics = [cast(float, r.metric_value) for r in receipts]
    minimize = direction == MetricDirection.MINIMIZE.value
    median_metric = witnessed_median(metrics, minimize=minimize)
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


def _ownership_matches(
    *,
    item_run_id: str | None,
    item_rollout_id: str | None,
    item_attempt_id: str | None,
    run_id: str,
    rollout_id: str | None,
    attempt_id: str,
) -> bool:
    if item_run_id is not None and item_run_id != run_id:
        return False
    if item_attempt_id is not None and item_attempt_id != attempt_id:
        return False
    return not (
        item_rollout_id is not None and (rollout_id is None or item_rollout_id != rollout_id)
    )


class _DuplicateField(ValueError):
    """Ambiguous evidence: never let the last field overwrite a restriction."""


def _unique_fields(items: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(items)
    if len(result) != len(items):
        raise _DuplicateField("duplicate field")
    return result


def _build_tool_trace(
    *,
    run_id: str,
    attempt_id: str,
    problem_id: str,
    rollout_id: str | None,
    is_ambiguous_attempt: bool,
    ambiguous_rollouts: set[str],
    journals: Mapping[str, list[_JournalEntry]],
    telemetry: _TelemetryIndex,
    trajectory_steps: Mapping[tuple[str, str], list[dict[str, object]]],
    config: HarvestConfig,
    counters: _MutableCounters,
    verified_receipt_ids: frozenset[str] = frozenset(),
    extra_secrets: Sequence[str] | None = None,
) -> tuple[dict[str, object], ...]:
    effective_extras: Sequence[str] = (
        config.extra_secrets if extra_secrets is None else extra_secrets
    )
    raw_entries: list[dict[str, object]] = []
    rollout_allowed = (
        rollout_id is not None and not is_ambiguous_attempt and rollout_id not in ambiguous_rollouts
    )

    if rollout_allowed and rollout_id is not None and rollout_id in journals:
        for jentry in journals[rollout_id]:
            if _ownership_matches(
                item_run_id=jentry.run_id,
                item_rollout_id=jentry.rollout_id,
                item_attempt_id=jentry.attempt_id,
                run_id=run_id,
                rollout_id=rollout_id,
                attempt_id=attempt_id,
            ):
                raw_entries.append(jentry.entry)
            else:
                counters.skipped_corrupt += 1
    elif not is_ambiguous_attempt and attempt_id in journals:
        for jentry in journals[attempt_id]:
            if _ownership_matches(
                item_run_id=jentry.run_id,
                item_rollout_id=jentry.rollout_id,
                item_attempt_id=jentry.attempt_id,
                run_id=run_id,
                rollout_id=rollout_id,
                attempt_id=attempt_id,
            ):
                raw_entries.append(jentry.entry)
            else:
                counters.skipped_corrupt += 1

    if rollout_allowed and rollout_id is not None:
        for tentry in telemetry.trace_by_rollout.get(rollout_id, ()):
            if _ownership_matches(
                item_run_id=tentry.run_id,
                item_rollout_id=tentry.rollout_id,
                item_attempt_id=tentry.attempt_id,
                run_id=run_id,
                rollout_id=rollout_id,
                attempt_id=attempt_id,
            ):
                raw_entries.append(tentry.entry)

    if not is_ambiguous_attempt:
        for tentry in telemetry.trace_by_attempt.get(attempt_id, ()):
            if _ownership_matches(
                item_run_id=tentry.run_id,
                item_rollout_id=tentry.rollout_id,
                item_attempt_id=tentry.attempt_id,
                run_id=run_id,
                rollout_id=rollout_id,
                attempt_id=attempt_id,
            ):
                raw_entries.append(tentry.entry)

    traj_key = (attempt_id, problem_id)
    steps = [dict(step) for step in trajectory_steps.get(traj_key, [])]
    # Verify any receipt_id recorded on the trajectory/transcript against the
    # attempt's verified receipts; forged or unverified receipt_ids fail closed.
    traj_receipt_mismatch = False
    for step in steps:
        traj_rid = step.pop("_trajectory_receipt_id", None)
        if isinstance(traj_rid, str) and traj_rid not in verified_receipt_ids:
            traj_receipt_mismatch = True
    if traj_receipt_mismatch:
        if any(step.get("observation_complete") is True for step in steps):
            counters.unverified_transcripts += 1
        for step in steps:
            step["observation_complete"] = False
            step["observation_error"] = "transcript_mismatch"

    # Check the original names of what is exported. Redaction can mask the name of a score.
    selected = (steps + raw_entries)[: config.max_trace_events]
    require_publishable_score({"tool_trace": selected}, effective_extras)
    return _redact_trace_entries(steps, raw_entries, config, effective_extras)


def _redact_trace_entries(
    steps: list[dict[str, object]],
    raw_entries: list[dict[str, object]],
    config: HarvestConfig,
    effective_extras: Sequence[str],
) -> tuple[dict[str, object], ...]:
    bounded = (steps + raw_entries)[: config.max_trace_events]
    if len(steps) > config.max_trace_events:
        bounded[0] = {**bounded[0], "trajectory_clipped": True}
    redacted_entries: list[dict[str, object]] = []
    for entry in bounded:
        # Preserve verified system/user boundary when redacting trajectory prompts so
        # a credential in user does not wipe the system tool inventory, while a blank
        # line inside a multiline secret/PGP block in system never leaks into user.
        if (
            entry.get("source") == "trajectory"
            and entry.get("tool") == "prompt"
            and isinstance(entry.get("input_summary"), str)
        ):
            raw_prompt = cast(str, entry["input_summary"])
            prompt_verified = entry.get("prompt_complete") is True
            raw_split_idx = entry.get("prompt_split_index")
            split_idx = raw_split_idx if (prompt_verified and type(raw_split_idx) is int) else None
            red_sys, red_user, had_sep = split_and_redact_prompt(
                raw_prompt, effective_extras, split_index=split_idx
            )
            if had_sep:
                red_prompt = red_sys + "\n\n" + red_user
                new_split_idx: int | None = len(red_sys) if prompt_verified else None
            else:
                red_prompt = red_user
                new_split_idx = None
            if len(red_prompt) > config.max_trace_field_chars:
                red_prompt = red_prompt[: config.max_trace_field_chars - 15] + "... [TRUNCATED]"
                new_split_idx = None
            entry = {**entry, "input_summary": ""}
            cleaned = _redact_obj(
                entry,
                effective_extras,
                max_str_chars=config.max_trace_field_chars,
            )
            cleaned_dict = _as_dict(cleaned)
            if cleaned_dict is not None:
                cleaned_dict["input_summary"] = red_prompt
                if new_split_idx is not None:
                    cleaned_dict["prompt_split_index"] = new_split_idx
                else:
                    cleaned_dict.pop("prompt_split_index", None)
                redacted_entries.append(cleaned_dict)
            continue

        step_reasoning = safe_reasoning(entry.get("reasoning_content"), effective_extras)
        if "reasoning_content" in entry:
            entry = dict(entry)
            entry.pop("reasoning_content")
        # Decode the JSON envelope before applying regexes to its string leaves.
        field = "output_summary" if entry.get("tool") == "llm.turn" else "input_summary"
        raw = entry.get(field)
        encoded: str | None = None
        if (
            entry.get("source") == "trajectory"
            and entry.get("tool") != "prompt"
            and isinstance(raw, str)
            and raw.lstrip().startswith("{")
        ):
            try:
                decoded: object = loads_strict_json(raw, object_pairs_hook=_unique_fields)
                action = _as_dict(decoded)
                if (
                    action is not None
                    and entry.get("tool") == "llm.turn"
                    and "reasoning_content" in action
                ):
                    action = dict(action)
                    reasoning = safe_reasoning(action.pop("reasoning_content"), effective_extras)
                    if reasoning:
                        action["reasoning_content"] = reasoning
                safe = _redact_obj(
                    action if action is not None else decoded,
                    effective_extras,
                    max_str_chars=config.max_trace_field_chars,
                )
                encoded = json.dumps(safe, ensure_ascii=False) if safe != decoded else raw
                encoded.encode("utf-8")
                if len(encoded) > config.max_trace_field_chars:
                    encoded = "... [TRUNCATED]"
            except (ValueError, RecursionError):
                encoded = "... [TRUNCATED]"
            entry = {**entry, field: ""}
        # For non-llm.turn trajectory steps, output_summary is tool context:
        # a literal extra secret blanks the whole field too, not just a detected credential.
        ctx_output: str | None = None
        if (
            entry.get("source") == "trajectory"
            and entry.get("tool") not in ("prompt", "llm.turn")
            and isinstance(entry.get("output_summary"), str)
        ):
            ctx_output = redact_context_field(cast(str, entry["output_summary"]), effective_extras)
            if len(ctx_output) > config.max_trace_field_chars:
                ctx_output = ctx_output[: config.max_trace_field_chars - 15] + "... [TRUNCATED]"
            entry = {**entry, "output_summary": ""}
        cleaned = _redact_obj(
            entry,
            effective_extras,
            max_str_chars=config.max_trace_field_chars,
        )
        cleaned_dict = _as_dict(cleaned)
        if cleaned_dict is not None:
            if step_reasoning and len(step_reasoning) <= config.max_trace_field_chars:
                cleaned_dict["reasoning_content"] = step_reasoning
            if encoded is not None:
                cleaned_dict[field] = encoded
            if ctx_output is not None:
                cleaned_dict["output_summary"] = ctx_output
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


def _parse_positive_replicates(
    payload: Mapping[str, object] | None,
) -> tuple[int | None, bool]:
    """Return ``(replicates, is_invalid)`` from a telemetry or status payload."""
    if payload is None or "replicates" not in payload or payload["replicates"] is None:
        return None, False
    val = _as_int(payload["replicates"])
    if val is None or not 1 <= val <= MAX_CONFIG_REPLICATES:
        return None, True
    return val, False


def _resolve_attempt_rollouts(
    attempts: Mapping[str, _ParsedAttempt],
    status: _StatusMetadata,
    telemetry: _TelemetryIndex,
    counters: _MutableCounters,
) -> tuple[dict[str, str], set[str], set[str]]:
    """Resolve unambiguous 1-to-1 ``attempt_id -> rollout_id`` across all sources."""
    ambiguous_rollouts = set(telemetry.ambiguous_rollouts) | set(status.ambiguous_rollouts)
    ambiguous_attempts = set(telemetry.ambiguous_attempts) | set(status.ambiguous_attempts)

    candidates_by_attempt: dict[str, set[str]] = {}
    attempts_by_rollout: dict[str, set[str]] = {}

    for attempt_id, attempt in attempts.items():
        rids: set[str] = set()
        tel_rid = telemetry.attempt_to_rollout.get(attempt_id)
        if tel_rid is not None:
            rids.add(tel_rid)
        status_leg = status.leg_by_attempt.get(attempt_id)
        if status_leg is not None:
            s_rid = _as_nonempty_str(status_leg.get("leg_id")) or _as_nonempty_str(
                status_leg.get("rollout_id")
            )
            if s_rid is not None:
                rids.add(s_rid)
        meta_rid = _as_nonempty_str(attempt.metadata.get("rollout_id")) or _as_nonempty_str(
            attempt.metadata.get("leg_id")
        )
        if meta_rid is not None:
            rids.add(meta_rid)
        candidates_by_attempt[attempt_id] = rids
        for rid in rids:
            attempts_by_rollout.setdefault(rid, set()).add(attempt_id)

    for rid, aids in attempts_by_rollout.items():
        if len(aids) > 1:
            if rid not in ambiguous_rollouts:
                counters.skipped_corrupt += 1
            ambiguous_rollouts.add(rid)
            ambiguous_attempts.update(aids)

    for aid, rids in candidates_by_attempt.items():
        if len(rids) > 1:
            if aid not in ambiguous_attempts:
                counters.skipped_corrupt += 1
            ambiguous_attempts.add(aid)
            ambiguous_rollouts.update(rids)

    resolved: dict[str, str] = {}
    for aid, rids in candidates_by_attempt.items():
        if aid in ambiguous_attempts or len(rids) != 1:
            continue
        rid = next(iter(rids))
        if rid in ambiguous_rollouts:
            continue
        resolved[aid] = rid

    return resolved, ambiguous_rollouts, ambiguous_attempts


def _resolve_relay_batch_for_attempt(
    *,
    attempt: _ParsedAttempt,
    problem_batches: Sequence[Sequence[str]],
    receipt_index: _ReceiptIndex,
    oracle_receipt_id: str | None,
    counters: _MutableCounters,
) -> tuple[list[_ParsedReceipt] | None, bool]:
    """Resolve the authoritative relay batch for ``attempt``.

    Returns ``(samples, failed_closed)``. ``samples`` is ``None`` when no batch
    in ``problem_batches`` references ``attempt``. If any batch touching
    ``attempt`` references a missing, corrupt, or mismatched receipt, returns
    ``(None, True)``.
    """
    touching_batches: list[Sequence[str]] = []
    for batch in problem_batches:
        touches = False
        for rid in batch:
            rec = receipt_index.by_id.get(rid)
            if rec is not None and rec.attempt_id == attempt.attempt_id:
                touches = True
                break
            if oracle_receipt_id is not None and rid == oracle_receipt_id:
                touches = True
                break
        if touches:
            if len(batch) > MAX_CONFIG_REPLICATES:
                return None, True
            touching_batches.append(batch)

    if not touching_batches:
        return None, False

    resolved_batches: list[list[_ParsedReceipt]] = []
    for batch in touching_batches:
        samples: list[_ParsedReceipt] = []
        for rid in batch:
            if rid in receipt_index.tainted_receipt_ids:
                counters.skipped_corrupt += 1
                return None, True
            rec = receipt_index.by_id.get(rid)
            if rec is None:
                counters.skipped_corrupt += 1
                return None, True
            if rec.attempt_id != attempt.attempt_id or rec.problem_id != attempt.problem_id:
                counters.skipped_corrupt += 1
                return None, True
            samples.append(rec)
        resolved_batches.append(samples)

    if len(resolved_batches) == 1:
        return resolved_batches[0], False

    if oracle_receipt_id is not None:
        matching = [
            b for b in resolved_batches if any(r.receipt_id == oracle_receipt_id for r in b)
        ]
        if len(matching) == 1:
            return matching[0], False

    # Multiple distinct touching batches with no unique authoritative match.
    first_sig = [r.receipt_id for r in resolved_batches[0]]
    if all([r.receipt_id for r in b] == first_sig for b in resolved_batches[1:]):
        return resolved_batches[0], False
    counters.skipped_corrupt += 1
    return None, True


def _check_batch_provenance_consistency(
    samples: Sequence[_ParsedReceipt], attempt_base: str | None, problem_base: str | None
) -> bool:
    """Verify ``replayed_from_base_sha`` and ``environment_digest`` consistency.

    A receipt with a signature, any part of one or a level above ``LIMITED`` needs the same
    base in the receipt, the attempt and the problem. Only for a plain development record
    can one that is absent stay unknown.
    """
    if not all(r.plain for r in samples) and (attempt_base is None or problem_base is None):
        return False
    base_sha = attempt_base or problem_base
    replayed_shas = {r.replayed_from_base_sha for r in samples}
    if len(replayed_shas) > 1:
        return False
    sole_replayed = next(iter(replayed_shas))
    if sole_replayed is None and not all(r.plain for r in samples):
        return False
    if sole_replayed is not None and base_sha is not None and sole_replayed != base_sha:
        return False

    env_digests = {r.environment_digest for r in samples}
    return len(env_digests) <= 1


def _receipts_fit(
    samples: Sequence[_ParsedReceipt], attempt: _ParsedAttempt, problem: _ProblemMeta | None
) -> bool:
    """Whether the receipts name this patch, one command, and each replay only once.

    ``attempt_id`` is not signed, so a valid proof could be moved to another attempt.
    """
    patch = sha256_text(attempt.patch_diff)
    # Stored values can have any JSON type, so compare their text.
    commands = {json.dumps(r.proof["command_sha256"]) for r in samples}
    commands.add(json.dumps(problem.command_sha256 if problem is not None else None))
    return (
        all(r.proof["patch_sha256"] in (None, patch) for r in samples)
        and len(commands - {"null"}) <= 1
        and not any(
            _repeats(None if r.proof[key] is None else json.dumps(r.proof[key]) for r in samples)
            for key in ("run_id", "request_nonce")
        )
    )


# Measurements whose names ``credential_key`` takes for a credential. Exact names only, in the
# spellings that ``_snake`` reads. Every other name that it flags withholds the receipt.
_SAFE_METRIC_NAMES = frozenset(
    {
        "completion_tokens",
        "cost_per_token",
        "ms_per_token",
        "tests_pass",
        "token_throughput",
        "tokens_per_second",
        "total_tokens",
        "verified_pass",
    }
)
# ``credential_key`` does not split words that are written together.
_JOINED_TOKEN_RE = re.compile(
    r"(?:access|api|auth|bearer|client|discord|npm|oauth|refresh|session|user)token(?!s?iz)"
)


def _is_credential_metric(name: str) -> bool:
    """Whether a metric name is a credential field, such as ``password`` or ``access tokens``."""
    words = _snake(name)
    if _JOINED_TOKEN_RE.search(words):
        return True
    return credential_key(_separated(name)) and words not in _SAFE_METRIC_NAMES


def _is_withheld(receipt: Mapping[str, object], extra_secrets: Sequence[str]) -> bool:
    """Whether a receipt holds a value that must not be published. The one rule for all rows.

    Signed values cannot be masked, so the receipt is published as it is or not at all.
    Metric names are free text, so they follow ``_is_credential_metric`` and not the rule
    for field names.
    """
    metrics = _as_dict(receipt.get("metrics")) or {}
    rest = {key: value for key, value in receipt.items() if key != "metrics"}
    return (
        any(redact_secrets(n, extra_secrets) != n or _is_credential_metric(n) for n in metrics)
        or any(_is_secret_number(number, extra_secrets) for number in _numbers(receipt))
        or _redact_obj(rest, extra_secrets, max_str_chars=MAX_CONFIG_TRACE_FIELD_CHARS) != rest
    )


def _portable_receipts(
    samples: Sequence[_ParsedReceipt], extra_secrets: Sequence[str]
) -> tuple[dict[str, object], ...]:
    """The receipts as JSON, or none if one is incomplete or holds a secret."""
    out: list[dict[str, object]] = []
    for sample in samples:
        if sample.receipt is None:
            return ()
        data = sample.receipt.model_copy(update={"host_telemetry": None}).model_dump(mode="json")
        if _is_withheld(data, extra_secrets):
            return ()
        out.append(data)
    return tuple(out)


def _oracle_matches_receipt(
    oracle_payload: Mapping[str, object],
    receipt: _ParsedReceipt,
) -> bool:
    o_rid = _as_nonempty_str(oracle_payload.get("receipt_id"))
    if o_rid is not None and o_rid != receipt.receipt_id:
        return False
    o_verdict = _as_nonempty_str(oracle_payload.get("verdict"))
    if o_verdict is not None and o_verdict != receipt.verdict:
        return False
    if (
        "security_acceptance" in oracle_payload
        and oracle_payload["security_acceptance"] is not None
    ):
        o_sec = _as_bool(oracle_payload.get("security_acceptance"))
        if o_sec is None or o_sec != receipt.security_acceptance:
            return False
    if "evidence_level" in oracle_payload and oracle_payload["evidence_level"] is not None:
        o_ev = _as_int(oracle_payload.get("evidence_level"))
        if o_ev is None or o_ev != receipt.evidence_level:
            return False
    if "metric_value" in oracle_payload and oracle_payload["metric_value"] is not None:
        o_metric = _as_finite_float(oracle_payload.get("metric_value"))
        if (
            o_metric is None
            or receipt.metric_value is None
            or not math.isclose(o_metric, receipt.metric_value, rel_tol=1e-12, abs_tol=1e-12)
        ):
            return False
    return True


def _harvest_single_run(
    run_dir: Path,
    config: HarvestConfig,
    seen_record_ids: set[str],
    counters: _MutableCounters,
    effective_extras: Sequence[str] = (),
) -> list[HarvestedTrace]:
    if run_dir.is_symlink() or not run_dir.is_dir():
        raise ValueError(f"run_dir must be an existing non-symlink directory: {run_dir}")

    counters.runs_scanned += 1

    counters.quarantine.run = f"run:{counters.runs_scanned}"
    status = _load_status_metadata(run_dir, counters)
    telemetry = _load_telemetry(run_dir, counters, expected_run_id=status.run_id)
    counters.runs_without_gap_tracking += not telemetry.tracked
    journals = _load_journals(run_dir, counters)

    ledger_root = run_dir / "ledger"
    if ledger_root.is_symlink():
        raise ValueError("symlinked ledger")
    with file_view(ledger_root) as ledger_dir:
        problems, corrupt_problems = _load_problems(ledger_dir, counters)
        for problem_id, problem_meta in problems.items():
            if problem_meta.direction_stated:
                exported = redact_secrets(problem_id, effective_extras)
                counters.directions.setdefault(exported, set()).add(problem_meta.direction)
        attempts = _load_attempts(ledger_dir, counters)
        receipt_index = _load_receipts(ledger_dir, counters)
        relay_batches, corrupt_relay_problems = _load_relay_batches(run_dir, ledger_dir, counters)
        trajectory_steps = _load_trajectory_steps(ledger_dir, counters)
        # A normalized bucket under the wrong problem is never projected. Steps
        # past the event cap are not either. Check here, before clipping, so an
        # exported, rejected or skipped copy cannot hide what the cap removed.
        for (aid, problem), steps in trajectory_steps.items():
            if (
                aid not in attempts
                or attempts[aid].problem_id != problem
                or len(steps) > config.max_trace_events
            ):
                counters.quarantine.dropped.add(aid.strip())

    run_id = status.run_id or telemetry.run_id or run_dir.name
    resolved_rollouts, ambiguous_rollouts, ambiguous_attempts = _resolve_attempt_rollouts(
        attempts, status, telemetry, counters
    )
    traces: list[HarvestedTrace] = []
    unprojected = set(attempts)

    # Cover every early gate exit, including split exclusions. A rejected copy
    # may be the only one containing a turn. There is no verified receipt to
    # check here; compare its normalized trajectory, never its journal/telemetry.
    def compare_rejected(aid: str) -> None:
        key = (aid, attempts[aid].problem_id)
        steps = trajectory_steps.get(key, [])
        for step in steps:
            step.pop("_trajectory_receipt_id", None)
        quarantine = counters.quarantine
        owner = ("attempt", aid.strip())
        counts = _step_counts(_redact_trace_entries(steps, [], config, effective_extras))
        if aid in effective_extras and owner in quarantine.copies:
            # An append row can predate masking this ID. Prove equality by
            # recomputing the incoming projection without that one mask, not
            # by masking the old row (which could conceal a different turn).
            others = tuple(secret for secret in effective_extras if secret != aid)
            earlier = _step_counts(_redact_trace_entries(steps, [], config, others))
            if any(written and earlier <= prior for written, prior in quarantine.copies[owner]):
                counts = earlier
        quarantine.copies.setdefault(owner, []).append((False, counts))

    for attempt_id in sorted(attempts):
        attempt = attempts[attempt_id]
        if attempt.problem_id in corrupt_problems or attempt.problem_id in corrupt_relay_problems:
            counters.rejected_unverified[attempt_id] += 1
            continue

        problem_meta = problems.get(attempt.problem_id)
        # An attempt on another base than its problem has no valid baseline or proof here.
        problem_base = problem_meta.base_sha if problem_meta is not None else None
        if None not in (problem_base, attempt.base_sha) and problem_base != attempt.base_sha:
            counters.rejected_unverified[attempt_id] += 1
            continue
        base_sha = attempt.base_sha or problem_base
        direction: DirectionKind = (
            config.direction
            if config.direction is not None
            else (
                problem_meta.direction
                if problem_meta is not None
                else MetricDirection.MINIMIZE.value
            )
        )
        # The fallback is a guess. Never pass it on as something that the ledger states.
        direction_known = config.direction is not None or (
            problem_meta is not None and problem_meta.direction_stated
        )
        baseline_metric = (
            config.baseline_metric
            if config.baseline_metric is not None
            else (problem_meta.baseline_metric if problem_meta is not None else None)
        )

        is_ambiguous_attempt = attempt_id in ambiguous_attempts
        rollout_id = resolved_rollouts.get(attempt_id)

        # Only trust telemetry payloads whose ownership is unambiguous and matches run_id.
        oracle_tagged = telemetry.oracle_by_attempt.get(attempt_id)
        oracle_payload: dict[str, object] | None = None
        if (
            oracle_tagged is not None
            and not is_ambiguous_attempt
            and (oracle_tagged.run_id is None or oracle_tagged.run_id == run_id)
            and (
                oracle_tagged.rollout_id is None
                or oracle_tagged.rollout_id not in ambiguous_rollouts
            )
        ):
            oracle_payload = oracle_tagged.payload

        leg_tagged = telemetry.leg_by_attempt.get(attempt_id)
        telemetry_leg_payload: dict[str, object] | None = None
        if (
            leg_tagged is not None
            and not is_ambiguous_attempt
            and (leg_tagged.run_id is None or leg_tagged.run_id == run_id)
            and (leg_tagged.rollout_id is None or leg_tagged.rollout_id not in ambiguous_rollouts)
        ):
            telemetry_leg_payload = leg_tagged.payload

        status_leg = status.leg_by_attempt.get(attempt_id)
        leg_payload = telemetry_leg_payload or status_leg

        screen_tagged = telemetry.screen_by_attempt.get(attempt_id)
        screen_payload: dict[str, object] | None = None
        if (
            screen_tagged is not None
            and not is_ambiguous_attempt
            and (screen_tagged.run_id is None or screen_tagged.run_id == run_id)
            and (
                screen_tagged.rollout_id is None
                or screen_tagged.rollout_id not in ambiguous_rollouts
            )
        ):
            screen_payload = screen_tagged.payload

        meta_run_status = _as_nonempty_str(attempt.metadata.get("run_status")) or ""
        leg_stop_reason = (
            _as_nonempty_str(leg_payload.get("stop_reason")) if leg_payload else None
        ) or ""
        status_stop_reason = (
            _as_nonempty_str(status_leg.get("stop_reason")) if status_leg else None
        ) or ""
        observed_statuses = {s for s in (meta_run_status, leg_stop_reason, status_stop_reason) if s}

        # Error precedence FIRST: fail closed on worker/infra errors regardless of partial artifacts.
        if observed_statuses & _INFRA_ERROR_STATUSES:
            counters.rejected_unverified[attempt_id] += 1
            continue

        # Fail closed on tainted/corrupt receipts or conflicting telemetry payloads.
        if (
            attempt_id in receipt_index.tainted_attempts
            or attempt_id in telemetry.conflicting_oracle_attempts
            or attempt_id in telemetry.conflicting_leg_attempts
            or attempt_id in telemetry.conflicting_screen_attempts
        ):
            counters.rejected_unverified[attempt_id] += 1
            continue

        # Enforce strict receipt.problem_id == attempt.problem_id attribution.
        raw_attempt_receipts = receipt_index.by_attempt.get(attempt_id, [])
        mismatched_receipts = [
            r for r in raw_attempt_receipts if r.problem_id != attempt.problem_id
        ]
        if mismatched_receipts:
            counters.skipped_corrupt += len(mismatched_receipts)
            counters.rejected_unverified[attempt_id] += 1
            continue
        attempt_receipts = raw_attempt_receipts

        # Validate replicate counts reported in telemetry / status.
        oracle_reps, oracle_reps_bad = _parse_positive_replicates(oracle_payload)
        leg_reps, leg_reps_bad = _parse_positive_replicates(telemetry_leg_payload)
        status_reps, status_reps_bad = _parse_positive_replicates(status_leg)
        if oracle_reps_bad or leg_reps_bad or status_reps_bad:
            counters.skipped_corrupt += 1
            counters.rejected_unverified[attempt_id] += 1
            continue
        non_none_reps = {r for r in (oracle_reps, leg_reps, status_reps) if r is not None}
        if len(non_none_reps) > 1:
            counters.rejected_unverified[attempt_id] += 1
            continue
        telemetry_replicates = next(iter(non_none_reps)) if non_none_reps else None

        oracle_receipt_id = (
            _as_nonempty_str(oracle_payload.get("receipt_id"))
            if oracle_payload is not None
            else None
        )

        # Resolve replicate samples from relay/<problem_id>.json if present.
        problem_batches = relay_batches.get(attempt.problem_id, ())
        relay_samples, relay_failed = _resolve_relay_batch_for_attempt(
            attempt=attempt,
            problem_batches=problem_batches,
            receipt_index=receipt_index,
            oracle_receipt_id=oracle_receipt_id,
            counters=counters,
        )
        if relay_failed:
            counters.rejected_unverified[attempt_id] += 1
            continue

        samples: list[_ParsedReceipt]
        if relay_samples is not None:
            if telemetry_replicates is not None and telemetry_replicates != len(relay_samples):
                counters.rejected_unverified[attempt_id] += 1
                continue
            if oracle_receipt_id is not None and not any(
                r.receipt_id == oracle_receipt_id for r in relay_samples
            ):
                counters.rejected_unverified[attempt_id] += 1
                continue
            # Ensure no extra disk receipt for this attempt contradicts or fails outside the batch.
            batch_ids = {r.receipt_id for r in relay_samples}
            extra_disk_receipts = [r for r in attempt_receipts if r.receipt_id not in batch_ids]
            if extra_disk_receipts:
                counters.rejected_unverified[attempt_id] += 1
                continue
            samples = relay_samples
        elif len(attempt_receipts) == 1 and telemetry_replicates is not None:
            sole = attempt_receipts[0]
            if oracle_payload is not None and not _oracle_matches_receipt(oracle_payload, sole):
                counters.rejected_unverified[attempt_id] += 1
                continue
            if (
                telemetry_replicates > 1
                and sole.verdict == Verdict.PASS.value
                and sole.security_acceptance
                # A receipt that names its run is one replay, so refuse it before it is copied.
                and sole.proof["run_id"] is None
                and sole.proof["request_nonce"] is None
                and sole.metric_value is not None
                and not is_ambiguous_attempt
            ):
                # Deterministic verifier: single content-addressed receipt on disk
                # attested as N agreeing replicates in unambiguous telemetry.
                samples = [sole] * telemetry_replicates
            elif telemetry_replicates == 1:
                samples = [sole]
            else:
                # Never inflate non-qualifying or ambiguous receipts.
                counters.rejected_unverified[attempt_id] += 1
                continue
        else:
            if (
                attempt_receipts
                and telemetry_replicates is not None
                and telemetry_replicates != len(attempt_receipts)
            ):
                counters.rejected_unverified[attempt_id] += 1
                continue
            if len(attempt_receipts) > MAX_CONFIG_REPLICATES:
                counters.rejected_unverified[attempt_id] += 1
                continue
            samples = list(attempt_receipts)

        # Check screen_rejected status and detect contradictory combinations FIRST.
        status_says_screen_rejected = "screen_rejected" in observed_statuses
        screen_escalated = (
            _as_bool(screen_payload.get("escalated")) if screen_payload is not None else None
        )
        if status_says_screen_rejected and screen_escalated is True:
            counters.rejected_unverified[attempt_id] += 1
            continue
        is_screen_rejected = status_says_screen_rejected or (screen_escalated is False)
        if is_screen_rejected and (samples or attempt_receipts or oracle_payload is not None):
            # Contradictory: Tier-1 screen rejection combined with full verification evidence.
            counters.rejected_unverified[attempt_id] += 1
            continue

        # Build redacted patch_diff (check vacuity before truncation; bound huge
        # patches with a margin before redaction so O(N) work stays bounded).
        raw_patch = attempt.patch_diff
        patch_is_vacuous = raw_patch.strip() == ""
        raw_patch_bytes = raw_patch.encode("utf-8")
        patch_limit = config.max_patch_bytes + _PATCH_REDACT_MARGIN_BYTES
        patch_pre_clipped = len(raw_patch_bytes) > patch_limit
        bounded_patch = (
            raw_patch_bytes[:patch_limit].decode("utf-8", errors="ignore")
            if patch_pre_clipped
            else raw_patch
        )
        redacted_patch = _truncate_utf8(
            redact_secrets(bounded_patch, effective_extras),
            config.max_patch_bytes,
        )
        # A blanked patch must stay exactly `[REDACTED]` so the bridge can group it.
        if (
            patch_pre_clipped
            and redacted_patch != _REDACTED
            and not redacted_patch.endswith("... [TRUNCATED]")
        ):
            redacted_patch = _truncate_utf8(
                redacted_patch + "\n... [TRUNCATED]", config.max_patch_bytes
            )

        raw_model_id = attempt.model_id or (
            telemetry.model_by_rollout.get(rollout_id)
            if rollout_id is not None and not is_ambiguous_attempt
            else None
        )
        model_id = (
            redact_secrets(raw_model_id, effective_extras) if raw_model_id is not None else None
        )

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
        receipts_out: tuple[dict[str, object], ...] = ()
        key_check: KeyCheck = "unsigned"

        if is_screen_rejected:
            if not config.include_negatives:
                continue
            if patch_is_vacuous:
                counters.rejected_vacuous[attempt_id] += 1
                continue
            split = "rlvr_negative"
            final_verdict = "screen_rejected"
            final_receipt_id = None
            final_evidence_level = 0
            final_replicates = 0
            final_promoted = False
            final_metric = (
                _as_finite_float(screen_payload.get("metric"))
                if screen_payload is not None
                else None
            )
            if final_metric is not None and baseline_metric is not None:
                _, final_delta_pct, _ = _compute_improvement(
                    metric=final_metric,
                    baseline_metric=baseline_metric,
                    direction=direction,
                    noise_floor_ratio=config.noise_floor_ratio,
                )
            final_reward = _NEGATIVE_REWARDS["screen_rejected"]
            final_security_acceptance = False
        elif not samples:
            counters.rejected_unverified[attempt_id] += 1
            continue
        else:
            # Error and contradiction precedence BEFORE assigning any positive or negative split.
            if any(r.verdict in _ERROR_VERDICTS for r in samples):
                counters.rejected_unverified[attempt_id] += 1
                continue

            distinct_verdicts = {r.verdict for r in samples}
            if len(distinct_verdicts) != 1:
                # Contradictory verdicts across replicates (e.g. pass + fail, pass + hostile).
                counters.rejected_unverified[attempt_id] += 1
                continue

            # Compare first. A signature is expensive, and one record can stand for many replays.
            if not _check_batch_provenance_consistency(
                samples, attempt.base_sha, problem_base
            ) or not _receipts_fit(samples, attempt, problem_meta):
                counters.rejected_unverified[attempt_id] += 1
                continue

            distinct = list({r.receipt_id: r for r in samples}.values())
            supports = [r.support(config.trusted_keys) for r in distinct]
            proofs = [proof for proof in supports if proof is not None]
            if len(proofs) != len(distinct):
                counters.rejected_unverified[attempt_id] += 1
                continue
            # Later stages can check a proof only for the exact patch, base, command and direction.
            if (
                redacted_patch == raw_patch
                and direction_known
                and problem_meta is not None
                and problem_meta.command_sha256 is not None
                and all(r.replayed_from_base_sha == base_sha for r in distinct)
            ):
                receipts_out = _portable_receipts(distinct, effective_extras)
            proven_level = min(level for level, _ in proofs)
            if receipts_out:
                key_check = weakest_key_check(check for _, check in proofs)
            else:
                proven_level = min(proven_level, int(EvidenceLevel.LIMITED))

            sole_verdict = next(iter(distinct_verdicts))

            # Cross-check oracle telemetry against resolved ledger samples when present.
            if oracle_payload is not None:
                o_verdict = _as_nonempty_str(oracle_payload.get("verdict"))
                if o_verdict is not None and o_verdict != sole_verdict:
                    counters.rejected_unverified[attempt_id] += 1
                    continue
                if oracle_receipt_id is not None:
                    matched_oracle = next(
                        (r for r in samples if r.receipt_id == oracle_receipt_id), None
                    )
                    if matched_oracle is None or not _oracle_matches_receipt(
                        oracle_payload, matched_oracle
                    ):
                        counters.rejected_unverified[attempt_id] += 1
                        continue
                elif (
                    "security_acceptance" in oracle_payload
                    and oracle_payload["security_acceptance"] is not None
                    and sole_verdict == Verdict.PASS.value
                    and _as_bool(oracle_payload.get("security_acceptance")) is not True
                ):
                    counters.rejected_unverified[attempt_id] += 1
                    continue

            if sole_verdict == Verdict.REJECTED_HOSTILE.value:
                if not config.include_negatives:
                    continue
                if patch_is_vacuous:
                    counters.rejected_vacuous[attempt_id] += 1
                    continue
                rep = samples[0]
                split = "rlvr_negative"
                final_verdict = Verdict.REJECTED_HOSTILE.value
                final_receipt_id = rep.receipt_id
                final_evidence_level = proven_level
                final_replicates = len(samples)
                final_promoted = False
                final_metric = rep.metric_value
                final_reward = _NEGATIVE_REWARDS[Verdict.REJECTED_HOSTILE.value]
                final_security_acceptance = all(r.security_acceptance for r in samples)
            elif sole_verdict in _VERIFIED_NEGATIVE_VERDICTS:
                # Require unanimous security_acceptance across all negative replicates.
                if not all(r.security_acceptance for r in samples):
                    counters.rejected_unverified[attempt_id] += 1
                    continue
                if not config.include_negatives:
                    continue
                if patch_is_vacuous and sole_verdict != Verdict.REJECTED_VACUOUS.value:
                    counters.rejected_vacuous[attempt_id] += 1
                    continue
                rep = samples[0]
                split = "rlvr_negative"
                final_verdict = sole_verdict
                final_receipt_id = rep.receipt_id
                final_evidence_level = proven_level
                final_replicates = len(samples)
                final_promoted = False
                final_metric = rep.metric_value
                if final_metric is not None and baseline_metric is not None:
                    _, final_delta_pct, _ = _compute_improvement(
                        metric=final_metric,
                        baseline_metric=baseline_metric,
                        direction=direction,
                        noise_floor_ratio=config.noise_floor_ratio,
                    )
                final_reward = _NEGATIVE_REWARDS.get(sole_verdict, -0.5)
                final_security_acceptance = True
            elif sole_verdict == Verdict.PASS.value:
                if patch_is_vacuous:
                    counters.rejected_vacuous[attempt_id] += 1
                    continue
                # Every replicate in the set must qualify; never drop bad replicates to pass quorum.
                all_qualify = all(
                    r.security_acceptance
                    and proven_level >= config.min_evidence_level
                    and r.metric_value is not None
                    for r in samples
                )
                if config.trusted_keys and key_check != "pinned":
                    all_qualify = False
                if not all_qualify or len(samples) < config.min_replicates:
                    counters.rejected_unverified[attempt_id] += 1
                    continue

                canonical, median_metric = _select_canonical_pass_receipt(
                    samples, oracle_receipt_id, direction=direction
                )
                final_verdict = Verdict.PASS.value
                final_receipt_id = canonical.receipt_id
                final_evidence_level = proven_level
                final_replicates = len(samples)
                final_metric = median_metric
                final_security_acceptance = True

                raw_promoted = (
                    (_as_bool(oracle_payload.get("promoted")) if oracle_payload else None)
                    if oracle_payload is not None and "promoted" in oracle_payload
                    else (
                        _as_bool(leg_payload.get("promoted"))
                        if leg_payload is not None and "promoted" in leg_payload
                        else (attempt_id in status.frontier_best)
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
                counters.rejected_unverified[attempt_id] += 1
                continue

        assert split is not None
        safe_run_id = redact_secrets(run_id, effective_extras)
        safe_problem_id = redact_secrets(attempt.problem_id, effective_extras)
        safe_attempt_id = redact_secrets(attempt_id, effective_extras)
        raw_parent_id, raw_root_id, raw_lineage_ids = _resolve_attempt_lineage(attempt_id, attempts)
        safe_parent_id = (
            redact_secrets(raw_parent_id, effective_extras) if raw_parent_id is not None else None
        )
        safe_root_id = redact_secrets(raw_root_id, effective_extras)
        safe_lineage_ids = tuple(redact_secrets(anc, effective_extras) for anc in raw_lineage_ids)
        safe_receipt_id = (
            redact_secrets(final_receipt_id, effective_extras)
            if final_receipt_id is not None
            else None
        )
        safe_base_sha = redact_secrets(base_sha, effective_extras) if base_sha is not None else None
        record_id = compute_record_id(safe_attempt_id, safe_receipt_id)
        verified_receipt_ids = frozenset(r.receipt_id for r in samples)
        try:
            tool_trace = _build_tool_trace(
                run_id=run_id,
                attempt_id=attempt_id,
                problem_id=attempt.problem_id,
                rollout_id=rollout_id,
                is_ambiguous_attempt=is_ambiguous_attempt,
                ambiguous_rollouts=ambiguous_rollouts,
                journals=journals,
                telemetry=telemetry,
                trajectory_steps=trajectory_steps,
                verified_receipt_ids=verified_receipt_ids,
                extra_secrets=effective_extras,
                config=config,
                counters=counters,
            )
            published = {
                "metric": final_metric,
                "baseline_metric": baseline_metric,
                "delta_pct": final_delta_pct,
                "tool_trace": list(tool_trace),
            }
            require_publishable_score(published, effective_extras)
        except SecretScoreError:
            counters.skipped_secret_scores[attempt_id] += 1
            counters.rejected_unverified[attempt_id] += 1
            continue
        id_only = record_id in seen_record_ids and record_id not in counters.quarantine.traced_ids
        if id_only and _has_closed_turn(trajectory_steps.get((attempt_id, attempt.problem_id), ())):
            # The ID hashes the attempt and receipt, not the trajectory. A
            # restriction visible only in this skipped copy would disappear.
            counters.quarantine.dropped.add(attempt_id.strip())
        counters.quarantine.note_steps(
            attempt_id,
            record_id,
            tool_trace,
            written=record_id not in seen_record_ids,
            indexed=id_only,
        )
        unprojected.remove(attempt_id)
        if record_id in seen_record_ids:
            # Even a legacy append row with only a record ID has an owner.
            counters.quarantine.link(("record", record_id), ("attempt", attempt_id.strip()))
            counters.duplicates_skipped[attempt_id] += 1
            continue

        witness_meta = _extract_witness_meta(
            attempt=attempt,
            oracle_payload=oracle_payload,
            screen_payload=screen_payload,
            security_acceptance=final_security_acceptance,
            extra_secrets=effective_extras,
        )

        # Keep the requested model separate. Omit conflicting attributions.
        candidates: dict[str, set[str]] = {}
        turn_names: dict[str, set[str]] = {}
        if (
            rollout_id is not None
            and not is_ambiguous_attempt
            and rollout_id not in telemetry.ambiguous_rollouts
        ):
            turn_names = telemetry.turn_names_by_rollout.get(rollout_id, {})
            candidates = {
                k: set(v) for k, v in telemetry.provenance_by_rollout.get(rollout_id, {}).items()
            }
        for fields in (
            _provenance(attempt.metadata),
            _provenance(oracle_payload or {}),
            *(r.provenance for r in samples),
        ):
            for key, values in fields.items():
                candidates.setdefault(key, set[str]()).update(values)
        # A turn can contradict a name, never supply a missing one.
        for key, values in candidates.items():
            values.update(turn_names.get(key, ()))
            if len(values) == 1:
                witness_meta[key] = redact_secrets(next(iter(values)), effective_extras)

        trace = HarvestedTrace(
            record_id=record_id,
            run_id=safe_run_id,
            problem_id=safe_problem_id,
            attempt_id=safe_attempt_id,
            receipt_id=safe_receipt_id,
            model_id=model_id,
            base_sha=safe_base_sha,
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
            parent_attempt_id=safe_parent_id,
            root_attempt_id=safe_root_id,
            lineage_attempt_ids=safe_lineage_ids,
            witness_receipts=receipts_out,
            witness_key_check=key_check,
            direction=direction if direction_known else None,
        )
        if (
            receipts_out
            and not config.trusted_keys
            and config.min_evidence_level <= EvidenceLevel.LIMITED
            and len(trace.to_json().encode()) > _MAX_RECORD_BYTES
        ):
            # Receipts must not push a record over the line limit that it met without them.
            trace = replace(
                trace,
                witness_receipts=(),
                witness_key_check="unsigned",
                evidence_level=min(final_evidence_level, int(EvidenceLevel.LIMITED)),
            )

        seen_record_ids.add(record_id)
        counters.quarantine.traced_ids.add(record_id)
        traces.append(trace)

    for aid in sorted(unprojected):
        compare_rejected(aid)
    return traces


def _with_secrets_loaded(config: HarvestConfig | None) -> HarvestConfig:
    """Read the secrets files once and first, so that every later step and error knows them."""
    cfg = config or HarvestConfig()
    if not cfg.extra_secrets_files:
        return cfg
    secrets = (*cfg.extra_secrets, *load_secret_files(cfg.extra_secrets_files))
    return replace(cfg, extra_secrets=secrets, extra_secrets_files=())


def _finish_harvest(
    traces: list[HarvestedTrace], counters: _MutableCounters, extras: Sequence[str]
) -> list[HarvestedTrace]:
    quarantine = counters.quarantine
    known = {redact_secrets(aid, extras) for aid in quarantine.attempts}
    quarantine.resolve(extras)
    quarantine.resolve_evidence(extras)
    # Count only now: a prior row without attempt_id adds its ancestors once its
    # owner is recovered. If it names that owner in the other spelling, the edge
    # joins the owner to itself and is not an ancestor. A different ancestor
    # with the same mask is recorded separately.
    counters.unknown_parents = len(
        {
            redact_secrets(aid, extras)
            for aid, children in quarantine.lineage.children.items()
            if children - {aid}
        }.union(quarantine.masked_ancestors)
        - known
    )
    quarantine.resolve_ancestors(traces)
    direct = {identity for kind, identity in quarantine.blocked if kind == "attempt"}
    # Ownership is symmetric; ancestry is not. Resolve them separately so a
    # marked child cannot taint its ancestors or their other descendants.
    if direct or quarantine.lineage.uncertain:
        for trace in traces:
            quarantine.lineage.add(trace.attempt_id, trace.lineage_attempt_ids)
    inherited = quarantine.lineage.descendants(direct) | (
        quarantine.lineage.uncertain_descendants() - direct
    )
    counters.quarantined = len(direct & quarantine.attempts)
    counted = inherited & quarantine.attempts
    counters.quarantined_descendants = len(counted)
    losses = Counter(
        redact_secrets(quarantine.problems.get(aid, "unknown"), extras) for aid in counted
    )
    counters.quarantined_descendants_by_problem = dict(sorted(losses.items()))
    pending: list[_Node] = [("attempt", aid) for aid in inherited]
    seen = set(pending)
    quarantine.blocked.update(pending)
    while pending:
        for edge in quarantine.edges.get(pending.pop(), ()):
            if edge not in seen:
                seen.add(edge)
                pending.append(edge)
                if edge[0] == "record":
                    quarantine.blocked.add(edge)
    kept: list[HarvestedTrace] = []
    for trace in traces:
        if ("attempt", trace.attempt_id.strip()) in quarantine.blocked:
            continue
        aid = trace.attempt_id.strip()
        evidence = quarantine.evidence.get(("attempt", aid), _Evidence())
        kept.append(
            replace(
                trace,
                trajectory_steps_dropped=aid in quarantine.dropped,
                provenance_incomplete=evidence.missing_from(trace.witness_meta),
                ancestor_evidence_incomplete=aid in quarantine.incomplete_ancestors,
            )
        )
        counters.records_written += 1
        if trace.split != "rlvr_negative":
            counters.key_checks[trace.witness_key_check] += 1
        if trace.split == "sft_positive":
            counters.sft_positive += 1
        elif trace.split == "rlvr_positive":
            counters.rlvr_positive += 1
        else:
            counters.rlvr_negative += 1
    return kept


def harvest_run(
    run_dir: Path | str,
    config: HarvestConfig | None = None,
    *,
    seen_record_ids: set[str] | None = None,
) -> tuple[list[HarvestedTrace], HarvestReport]:
    """Harvest verified traces from a single completed SwarmLab run directory."""
    cfg = _with_secrets_loaded(config)
    seen = set(seen_record_ids or ())
    counters = _MutableCounters()
    kept = call_with_safe_errors(
        lambda: _collect_runs([run_dir], cfg, seen, counters), cfg.extra_secrets
    )
    if seen_record_ids is not None:
        seen_record_ids.update(trace.record_id for trace in kept)
    return kept, counters.freeze()


def harvest_runs(
    run_dirs: Sequence[Path | str],
    config: HarvestConfig | None = None,
    *,
    existing_record_ids: Iterable[str] = (),
) -> tuple[list[HarvestedTrace], HarvestReport]:
    """Harvest verified traces across multiple run directories with deduplication."""
    counters = _MutableCounters()
    seen = {rid for rid in existing_record_ids if rid}
    cfg = _with_secrets_loaded(config)
    traces = call_with_safe_errors(
        lambda: _collect_runs(run_dirs, cfg, seen, counters), cfg.extra_secrets
    )
    return traces, counters.freeze()


def _collect_runs(
    run_dirs: Sequence[Path | str], cfg: HarvestConfig, seen: set[str], counters: _MutableCounters
) -> list[HarvestedTrace]:
    if len(run_dirs) > MAX_RUN_DIRS:
        raise ValueError(f"too many run directories ({len(run_dirs)} > {MAX_RUN_DIRS})")
    all_traces: list[HarvestedTrace] = []
    for position, raw_dir in enumerate(run_dirs, 1):
        run_dir = _temp_path(Path(raw_dir), directory=True)
        try:
            traces = _harvest_single_run(
                run_dir, cfg, seen, counters, effective_extras=cfg.extra_secrets
            )
        except (LedgerError, LedgerUnavailableError, LedgerDatabaseError) as exc:
            if len(run_dirs) == 1:
                raise
            raise _RunLedgerError(position, exc) from None
        all_traces.extend(traces)
    return _finish_harvest(all_traces, counters, cfg.extra_secrets)


def _load_record_index_file(
    path: Path, *, require_valid_jsonl: bool, quarantine: _Quarantine | None = None
) -> tuple[set[str], list[str], int]:
    path = _temp_path(path)
    _refuse_symlinks_in_path(path)
    if not path.exists():
        return set(), [], 0
    if not stat.S_ISREG(os.lstat(path).st_mode):
        raise ValueError(f"index path is not a regular file: {path}")

    record_ids: set[str] = set()
    valid_lines: list[str] = []
    skipped_corrupt = 0

    for line_no, raw_line in iter_bounded_jsonl_lines(
        path,
        max_file_bytes=_MAX_READ_FILE_BYTES,
        max_line_bytes=MAX_JSONL_LINE_BYTES,
        max_lines=MAX_JSONL_LINES,
        refuse_ancestor_symlinks=False,
    ):
        line = _decode_line(raw_line, f"{path.name}:{line_no}")
        if not line:
            continue
        if line.startswith("{"):
            try:
                parsed: object = loads_strict_json(line, object_pairs_hook=_unique_fields)
            except ValueError as exc:
                if quarantine is not None and isinstance(exc, _DuplicateField):
                    raise _DuplicateField(f"{path.name}:{line_no}: duplicate field") from exc
                if require_valid_jsonl:
                    if "non-finite JSON" in str(exc):
                        raise ValueError(
                            f"non-finite value is not JSON compliant on line {line_no} in existing output file: {path}"
                        ) from exc
                    raise ValueError(
                        f"corrupt JSONL line {line_no} in existing output file: {path}"
                    ) from exc
                skipped_corrupt += 1
                continue
            obj = _as_dict(parsed)
            if obj is None:
                if require_valid_jsonl:
                    raise ValueError(
                        f"non-object JSONL line {line_no} in existing output file: {path}"
                    )
                skipped_corrupt += 1
                continue
            rid = _as_nonempty_str(obj.get("record_id"))
            if quarantine is not None:
                if aid := _as_nonempty_str(obj.get("attempt_id")):
                    quarantine.register_attempt(aid, obj)
                quarantine.observe(obj, record=rid, source=f"{path.name}:{line_no}")
            if rid is None or _RECORD_ID_RE.fullmatch(rid) is None:
                if require_valid_jsonl:
                    raise ValueError(
                        f"invalid or missing SHA-256 record_id on line {line_no} in {path}"
                    )
                skipped_corrupt += 1
                continue
            if quarantine is not None and require_valid_jsonl:
                quarantine.prior_ids.append(rid)
            if quarantine is not None and (require_valid_jsonl or "tool_trace" in obj):
                quarantine.traced_ids.add(rid)
                quarantine.note_steps(
                    _as_nonempty_str(obj.get("attempt_id")),
                    rid,
                    _as_list(obj.get("tool_trace")) or (),
                    written=require_valid_jsonl,
                    indexed=not require_valid_jsonl,
                )
            record_ids.add(rid)
            valid_lines.append(line)
        else:
            if require_valid_jsonl:
                raise ValueError(f"non-JSONL line {line_no} in existing output file: {path}")
            if _RECORD_ID_RE.fullmatch(line) is not None:
                record_ids.add(line)
            else:
                skipped_corrupt += 1
    return record_ids, valid_lines, skipped_corrupt


def load_existing_record_ids(path: Path | str) -> tuple[set[str], list[str], int]:
    """Load existing ``record_id`` values from a JSONL corpus or newline index.

    Refuses symlinks via ``is_symlink()`` and ``O_NOFOLLOW``, and validates both
    JSONL and plaintext ``record_id`` values against the 64-hex SHA-256 format.
    Returns ``(record_ids, valid_jsonl_lines, skipped_corrupt)``.
    """
    return _load_record_index_file(Path(path), require_valid_jsonl=False)


def _atomic_write_text(target: Path, payload: str) -> None:
    write_file_atomic(target, payload.encode("utf-8"), mode=0o644, refuse_ancestor_symlinks=True)


def _check_retained_row(
    row: Mapping[str, object], cfg: HarvestConfig, directions: Mapping[str, set[DirectionKind]]
) -> KeyCheck | None:
    """Check a row that an append keeps. Return its key check if it counts as positive.

    Rows are never rewritten. A row must be valid and confirm what it says under the current
    keys, direction and redaction, as in the bridge. Otherwise the append is refused. The direction is
    that of the config, else the one that the input states for the problem. Three kinds stay
    without counting if the bridge cannot use them: a row from before ``witness_receipts``
    and ``witness_key_check``, with neither, a row without receipts whose ``attempt_id`` was
    lost or masked, and a row that lost its ``tool_trace``, which is marked as a loss. With
    pinned keys every positive row must be pinned and complete.
    """
    # A record ID is a hash, but it can contain a short secret.
    record = f"existing record {redact_secrets(str(row.get('record_id')), cfg.extra_secrets)}"
    try:  # For every kept row, also one that does not count.
        require_publishable_score(row, cfg.extra_secrets)
    except ValueError as exc:
        raise ValueError(
            f"{record} cannot be kept: {exc}; harvest all runs into a new file"
        ) from exc
    positive = row.get("split") in ("sft_positive", "rlvr_positive")
    old = "witness_receipts" not in row and "witness_key_check" not in row
    owner = row.get("attempt_id")
    lost = {name for name in ("attempt_id", "tool_trace") if name not in row}
    if (
        isinstance(owner, str)
        and _REDACTED in owner
        and row.get("record_id") != compute_record_id(owner, _as_str(row.get("receipt_id")))
    ):
        lost.add("attempt_id")
    known: set[DirectionKind] = directions.get(_as_str(row.get("problem_id")) or "", set())
    if cfg.direction is not None:
        known = {cfg.direction}
    direction: DirectionKind | None = next(iter(known)) if len(known) == 1 else None
    key_check: KeyCheck = "unsigned"
    counts = positive and not lost
    try:
        check_trace_row(row, lost=lost)
        if positive:
            _check_positive_fields(row)
        found = trace_evidence(row, cfg.trusted_keys, direction)
        if found.direction is not None and known - {found.direction}:
            raise ValueError(f"its direction {found.direction} contradicts that of the problem")
        if redact_trace_row(row, found, cfg.extra_secrets).evidence != found:
            raise ValueError("the current redaction changes its patch, so its proof is lost")
        receipts = cast(list[Mapping[str, object]], row.get("witness_receipts") or [])
        if any(_is_withheld(receipt, cfg.extra_secrets) for receipt in receipts):
            raise ValueError(
                "its receipts hold a value that the current redaction withholds; "
                "harvest all runs into a new file"
            )
    except ValueError as exc:
        if not old:
            raise ValueError(f"{record} cannot be kept: {exc}") from exc
        counts = False
    else:
        key_check = found.key_check
        if not old:
            if not positive and row.get("verdict") == Verdict.PASS.value:
                raise ValueError(f"{record} has a split that contradicts its verdict")
            if (
                found.level > EvidenceLevel.LIMITED
                and found.direction is direction is None
                and len(found.fits) == 1
            ):
                raise ValueError(
                    f"{record} has a metric that fits one direction only; set --direction"
                )
            if row.get("witness_key_check") == key_check and row["evidence_level"] != found.level:
                raise ValueError(f"{record} has an evidence_level that its receipts do not prove")
    if row.get("witness_key_check", "unsigned") != key_check or (
        positive and cfg.trusted_keys and key_check != "pinned"
    ):
        raise ValueError(
            f"{record} does not fit the current Witness key check ({key_check}); append with the "
            "same --witness-pubkey values as before, or harvest all runs into a new file"
        )
    if positive and cfg.trusted_keys and lost:
        raise ValueError(
            f"{record} has lost its {', '.join(sorted(lost))} and cannot count as pinned; "
            "harvest all runs into a new file"
        )
    return key_check if counts else None


def harvest_to_jsonl(
    run_dirs: Sequence[Path | str],
    out_path: Path | str,
    config: HarvestConfig | None = None,
    *,
    existing_index: Path | str | None = None,
    append_dedup: bool = False,
    report_json: Path | str | None = None,
) -> HarvestReport:
    """Write verified traces atomically, removing quarantined prior rows on append.

    Both positives and negatives are filtered. JSONL index rows also contribute
    quarantine evidence. All known descendants are excluded across runs and
    prior rows. Missing lineage cannot be inferred. A status-only seed link
    may not identify an old row whose attempt ID was redacted and whose raw
    attempt is no longer available. Duplicate ledger or event fields
    abort the harvest rather than let the last value hide a marker.
    Re-evaluate all relevant runs on
    each invocation: the JSONL stores only retained rows, not removal history.
    If no row is retained for an attempt, external index rows are a reference
    for steps only. This comparison does not judge their turn models: readers
    must check the indexed corpus too. With a bare-ID index, or when only a
    rejected ledger copy of an ancestor exists, the ancestor is known here but
    has no row in this output, so ``unknown_parents`` does not count it. Lane 18
    must count the ancestors missing from the corpus itself, not rely on
    ``unknown_parents`` alone. A bare ID supplies no step content; a matching
    ledger copy can stand in, but cannot silently cover its own closed model
    label or steps past ``max_trace_events``. With no row retained, step
    comparison does not flag a turn in such a copy whose model name is unknown
    or missing, or a difference between two such copies.
    Compare step content, not verification status. Changed redaction or
    size settings can flag a difference. For a rejected copy whose ID is now
    masked, an exact match to the prior raw-ID projection also counts. In the
    reverse direction a prior redacted owner cannot in general be recovered
    without the old settings.
    Reharvest rows from before 4c91d9f: their missing witness model names can
    make turn provenance incomplete on append.
    """
    cfg = _with_secrets_loaded(config)

    def run() -> HarvestReport:
        return _harvest_to_jsonl(
            run_dirs, Path(out_path), cfg, existing_index, append_dedup, report_json
        )

    return call_with_safe_errors(run, cfg.extra_secrets)


def _harvest_to_jsonl(
    run_dirs: Sequence[Path | str],
    target: Path,
    cfg: HarvestConfig,
    existing_index: Path | str | None,
    append_dedup: bool,
    report_json: Path | str | None,
) -> HarvestReport:
    target = _temp_path(target)
    _refuse_symlinks_in_path(target)
    if target.exists() and target.is_dir():
        raise ValueError(f"output path is a directory: {target}")

    report_target = _temp_path(Path(report_json)) if report_json is not None else None
    if report_target is not None:
        _refuse_symlinks_in_path(report_target)
        if report_target.exists() and report_target.is_dir():
            raise ValueError(f"report path is a directory: {report_target}")

    seen_ids: set[str] = set()
    preserved_lines: list[str] = []
    counters = _MutableCounters()
    quarantine = counters.quarantine
    if existing_index is not None:
        idx_ids, _, idx_corrupt = _load_record_index_file(
            Path(existing_index), require_valid_jsonl=False, quarantine=quarantine
        )
        seen_ids.update(idx_ids)
        counters.skipped_corrupt += idx_corrupt

    if append_dedup and target.exists():
        # Refuse to silently delete corrupt/unparseable lines in an existing output file.
        out_ids, preserved_lines, _ = _load_record_index_file(
            target, require_valid_jsonl=True, quarantine=quarantine
        )
        seen_ids.update(out_ids)

    traces = _collect_runs(run_dirs, cfg, seen_ids, counters)
    retained: list[str] = []
    for rid, line in zip(quarantine.prior_ids, preserved_lines, strict=True):
        if ("record", rid) in quarantine.blocked:
            continue
        # Record known losses even on legacy rows, but never backfill false.
        prior = cast(dict[str, object], loads_strict_json(line, object_pairs_hook=_unique_fields))
        aid = (_as_str(prior.get("attempt_id")) or "").strip()
        key_check = _check_retained_row(prior, cfg, counters.directions)
        if key_check is not None:
            counters.key_checks[key_check] += 1
        evidence = quarantine.evidence[("record", rid)]
        updates = {
            key: True
            for key, lost in (
                (
                    "trajectory_steps_dropped",
                    aid in quarantine.dropped or rid in quarantine.divergent_records,
                ),
                (
                    "ancestor_evidence_incomplete",
                    aid in quarantine.incomplete_ancestors
                    or not quarantine.incomplete_ancestors.isdisjoint(
                        quarantine.record_owners(rid)
                    ),
                ),
                (
                    "provenance_incomplete",
                    evidence.missing_from(_as_dict(prior.get("witness_meta")) or {}),
                ),
            )
            if lost and prior.get(key) is not True
        }
        retained.append(
            json.dumps({**prior, **updates}, sort_keys=True, allow_nan=False) if updates else line
        )
    report = counters.freeze()

    output_lines = [*retained, *(trace.to_json() for trace in traces)]
    if any(len(line.encode()) > _MAX_RECORD_BYTES for line in output_lines):
        raise ValueError("harvest record exceeds line limit")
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
        description="Harvest secret-redacted RLVR and SFT traces from SwarmLab run directories. "
        "The report says how the Witness signatures of positive records were checked.",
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
        help="Load existing record_ids from --out and preserve existing records while appending new "
        "ones. Refused if an existing record does not match its own receipts under the current "
        "--witness-pubkey and --direction values.",
    )
    parser.add_argument(
        "--extra-secret",
        action="append",
        default=[],
        dest="extra_secrets",
        help="Additional literal secret string to redact (repeatable).",
    )
    parser.add_argument(
        "--secrets-file",
        action="append",
        default=[],
        dest="extra_secrets_files",
        help="Path to a file of exact-match secrets (one per line) to redact (repeatable).",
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
        "--max-trace-field-chars",
        type=int,
        default=DEFAULT_MAX_TRACE_FIELD_CHARS,
        help="Maximum character length for individual string fields inside tool_trace entries.",
    )
    parser.add_argument(
        "--witness-pubkey",
        action="append",
        default=[],
        metavar="HEX",
        help="Trusted Witness key, 64 lowercase hex (repeatable). Positive records must then be "
        "signed by one of them. Without it: " + KEY_CHECK_NOTES["unpinned"],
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
    try:
        config = HarvestConfig(
            baseline_metric=cast(float | None, args.baseline_metric),
            direction=cast(DirectionKind | None, args.direction),
            noise_floor_ratio=cast(float, args.noise_floor_ratio),
            min_replicates=cast(int, args.min_replicates),
            min_evidence_level=cast(int, args.min_evidence_level),
            include_non_improving=not bool(args.exclude_non_improving),
            include_negatives=bool(args.include_negatives),
            extra_secrets=tuple(cast(list[str], args.extra_secrets)),
            extra_secrets_files=tuple(cast(list[str], args.extra_secrets_files)),
            max_patch_bytes=cast(int, args.max_patch_bytes),
            max_trace_events=cast(int, args.max_trace_events),
            max_trace_field_chars=cast(int, args.max_trace_field_chars),
            trusted_keys=tuple(cast(list[str], args.witness_pubkey)),
        )
        report = harvest_to_jsonl(
            run_dirs=cast(list[str], args.run_dirs),
            out_path=cast(str, args.out),
            config=config,
            existing_index=cast(str | None, args.existing_index),
            append_dedup=bool(args.append_dedup),
            report_json=cast(str | None, args.report_json),
        )
    except ValueError as exc:
        parser.error(str(exc))
    sys.stdout.write(json.dumps(report.to_dict(), sort_keys=True, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
