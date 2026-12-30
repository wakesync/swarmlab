"""Fail-closed bridge from verified HarvestedTrace JSONL to SFT, DPO, and RLVR corpora.

Consumes JSONL records emitted by ``swarmlab.rlvr.trace_harvester`` and emits
deterministically split, secret-redacted, atomically written training artifacts:

- ``sft_train.jsonl`` and ``sft_val.jsonl``: HF/Qwen ``messages`` plus
  structured ``metadata`` for verified ``sft_positive`` records meeting all
  fail-closed gates and ``min_improvement_ratio``. Use assistant-only loss
  with a tool-aware generation-mask template. ``assistant.tool_calls`` uses
  ``{id, type: function, function: {name, arguments: object}}``; each tool
  response has the corresponding ``tool_call_id``. Keep argument objects
  sparse when loading (do not pad absent parameters with nulls).
  ``tools`` uses live_agent schemas selected by the recorded system prompt.
  For legacy prompts without an inventory, use base tools plus observed optional
  tools and count each replay using that fallback in ``tool_schema_fallbacks``.
- ``dpo_train.jsonl`` and ``dpo_val.jsonl``: Experimental, empty unless
  ``--include-dpo`` is set. Preference pairs
  ``{prompt, chosen, rejected, problem_id, chosen_record_id, rejected_record_id, margin}``
  pairing verified ``sft_positive`` records against verified ``rlvr_negative``
  or strictly worse ``rlvr_positive`` records on the same ``problem_id``,
  deterministically ordered and capped per problem. TRL conversational
  preferences compare one divergent assistant message per side after an
  identical history and base, not whole rollouts with different observations.
- ``rlvr_tasks.jsonl``: Unique verified task prompts per ``problem_id`` with
  reference baseline/best metric and direction ready for ``env_server.py`` and
  ``spot_gpu_bridge.py``.
- ``manifest.json``: Provenance manifest containing ``schema_version``, SHA-256
  digests of every input (sanitized basename only, never raw host paths) and
  output file, exact counts per split/problem/model, and sanitized configuration
  (never persisting ``extra_secrets``).

Security and quality invariants:

- Refuses symlinks and non-regular files (including FIFOs via ``O_NONBLOCK``)
  on every input file, output directory, and output file (via path checks and
  ``O_NOFOLLOW | O_NONBLOCK``).
- Rejects path collisions between input files and output artifacts before any
  write.
- Enforces bounded file and line sizes and strict JSON parsing (rejecting
  ``NaN``/``Infinity`` constants, numeric overflow, excessive nesting, and
  duplicate object keys). A single line beyond decoder depth or the hard
  inspection ceiling (2 MiB by default) aborts the whole build even in
  non-strict mode, since we cannot exclude its copies reliably.
- Validates canonical ``record_id == compute_record_id(attempt_id, receipt_id)``
  and defensively re-applies ``redact_secrets`` on every text field and exported
  identifier, including caller-supplied ``extra_secrets``. A credential, or a
  credential tag left by ``scrub_text``, blanks its whole field.
- Vacuous, empty, or header-only/change-free ``patch_diff`` NEVER enters SFT or
  DPO ``chosen``.
- Positive traces require canonical ``witness_meta["security_acceptance"] is True``,
  a finite measured ``metric``, ``replicates >= min_replicates``,
  ``evidence_level >= min_evidence_level``, and ``verdict == "pass"``.
- A trace is not signed, so its ``evidence_level`` is only an upper limit. Above
  ``LIMITED`` it counts only if the trace carries valid ``witness_receipts`` for its exact
  patch. Traces from before that field count as at most ``LIMITED``.
- ``witness_key_check`` in the rows, manifest and report is computed here, never copied
  from a trace. Without ``--witness-pubkey`` a signature shows that a receipt is intact,
  not who signed it. The verifier command is not in a trace and is checked at harvest only.
- Authoritative optimization direction is resolved strictly from gate-eligible
  records (and optional ``BridgeConfig.direction`` / ``--direction``); conflicting
  directions or ambiguous zero-baseline records without authoritative direction
  fail closed.
- Both chosen and rejected records are partitioned into train vs val strictly on
  transitive equivalence-class split keys BEFORE DPO pairing and RLVR task
  reference selection. Equivalence classes union:
  1. shared ``attempt_id``,
  2. attempt lineage (``parent_attempt_id``, ``root_attempt_id``, and
     ``lineage_attempt_ids``, including ancestors that were not exported),
  3. identical built full chat content, and
  4. identical normalized substantive ``patch_diff`` within ``(problem_id, base_sha)``.
  Grouping is transitive and independent of input order. Families are NEVER
  broken to fill ``val``; when ``val`` is empty, the manifest and CLI report an
  explicit ``no_validation_split`` status with the reason. Older harvested
  records without lineage fields are accepted without error, counted in
  ``records_without_lineage``, and still grouped by ``attempt_id``, identical
  chat, and normalized substantive patch.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import heapq
import json
import math
import os
import re
import sys
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path
from typing import BinaryIO, Final, Literal, cast

from swarmlab.contracts import EvidenceLevel, MetricDirection, Verdict
from swarmlab.contracts._telemetry_text import has_credential_marker
from swarmlab.harness.live_agent import openai_tool_schemas
from swarmlab.harness.reasoning import request_messages, safe_reasoning
from swarmlab.harness.scrub import scrub_pii
from swarmlab.rlvr._bounded import (
    open_bounded_regular_stream,
    parse_finite_json_float,
    write_file_atomic,
)
from swarmlab.rlvr._secret_guard import (
    REDACTED as _REDACTED,
)
from swarmlab.rlvr._secret_guard import (
    classify_credential_key,
    detect_credential,
    detect_in_object,
    load_secrets_from_files,
    redact_context_field,
    redact_secrets,
    split_and_redact_prompt,
)
from swarmlab.rlvr._secret_guard import (
    refuse_symlinks_in_path as _refuse_symlinks_in_path,
)
from swarmlab.rlvr.trace_harvester import (
    DEFAULT_MIN_EVIDENCE_LEVEL,
    DEFAULT_MIN_REPLICATES,
    DEFAULT_NOISE_FLOOR_RATIO,
    KEY_CHECK_NOTES,
    KEY_CHECKS,
    SCHEMA_VERSION,
    DirectionKind,
    KeyCheck,
    QuarantineLimitError,
    QuarantineLineage,
    SplitKind,
    compute_record_id,
    is_gym_quarantined,
    key_check_summary,
    require_witness_keys,
    trace_evidence,
    weakest_key_check,
)

__all__ = [
    "BRIDGE_SCHEMA_VERSION",
    "DEFAULT_MAX_FILE_BYTES",
    "DEFAULT_MAX_LINE_BYTES",
    "DEFAULT_MAX_PAIRS_PER_PROBLEM",
    "DEFAULT_VAL_RATIO",
    "BridgeConfig",
    "BridgeReport",
    "DatasetSplit",
    "assign_dataset_split",
    "build_corpus",
    "build_parser",
    "main",
]

BRIDGE_SCHEMA_VERSION: Final[int] = 1
DEFAULT_VAL_RATIO: Final[float] = 0.1
DEFAULT_MAX_PAIRS_PER_PROBLEM: Final[int] = 64
DEFAULT_MAX_FILE_BYTES: Final[int] = 128 * 1024 * 1024
DEFAULT_MAX_LINE_BYTES: Final[int] = 2 * 1024 * 1024
MAX_INPUT_FILES: Final[int] = 1_024
MAX_TOTAL_RECORDS: Final[int] = 500_000
MAX_CONFIG_FILE_BYTES: Final[int] = 256 * 1024 * 1024
MAX_CONFIG_PAIRS_PER_PROBLEM: Final[int] = 10_000
MAX_CONFIG_REPLICATES: Final[int] = 10_000
_DEFAULT_MAX_TRACE_FIELD_CHARS: Final[int] = sys.maxsize

type DatasetSplit = Literal["train", "val"]

_VALID_SPLITS: Final[frozenset[str]] = frozenset({"sft_positive", "rlvr_positive", "rlvr_negative"})
_VALID_DIRECTIONS: Final[frozenset[str]] = frozenset(
    {MetricDirection.MINIMIZE.value, MetricDirection.MAXIMIZE.value}
)
_VALID_VERDICTS: Final[frozenset[str]] = frozenset({*(v.value for v in Verdict), "screen_rejected"})
_DISALLOWED_TRAINING_VERDICTS: Final[frozenset[str]] = frozenset(
    {Verdict.ERROR.value, Verdict.TIMEOUT.value}
)
_SYSTEM_PROMPT: Final[str] = (
    "You are an autonomous SwarmLab research engineer. Inspect the repository, "
    "run targeted diagnostics, and emit a minimal, verified unified git diff patch "
    "that measurably improves the target benchmark metric."
)
_HUNK_HEADER_RE: Final[re.Pattern[str]] = re.compile(r"^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@")


def _is_finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _as_dict(value: object) -> dict[str, object] | None:
    if isinstance(value, dict):
        return cast(dict[str, object], value)
    return None


def _as_list(value: object) -> list[object] | None:
    if isinstance(value, list):
        return cast(list[object], value)
    return None


def _as_nonempty_str(value: object) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _reject_non_finite_constant(_token: str) -> object:
    raise ValueError("non-finite JSON constant rejected")


def _strict_object_pairs_hook(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate JSON key rejected")
        out[key] = value
    return out


def _loads_strict_json(raw: str) -> object:
    try:
        return json.loads(
            raw,
            parse_constant=_reject_non_finite_constant,
            parse_float=parse_finite_json_float,
            object_pairs_hook=_strict_object_pairs_hook,
        )
    except RecursionError as exc:
        raise ValueError("JSON nesting depth exceeded") from exc


def _unsafe_artifact(value: object, extras: Sequence[str]) -> bool:
    """Return True if ``value`` contains any credential per the shared detector."""
    return detect_in_object(value, extras) is not None


def _defensive_redact(text: str, extra_secrets: Sequence[str]) -> str:
    return redact_secrets(text, extra_secrets)


def _defensive_redact_obj(
    value: object,
    extra_secrets: Sequence[str],
    *,
    max_str_chars: int = _DEFAULT_MAX_TRACE_FIELD_CHARS,
) -> object:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite float encountered")
        return value
    if isinstance(value, str):
        cleaned = _defensive_redact(value, extra_secrets)
        if len(cleaned) > max_str_chars:
            return cleaned[: max_str_chars - 15] + "... [TRUNCATED]"
        return cleaned
    if isinstance(value, Mapping):
        mapping = cast(Mapping[object, object], value)
        out: dict[str, object] = {}
        for key, item in mapping.items():
            clean_key = _defensive_redact(str(key), extra_secrets)
            key_class = classify_credential_key(str(key))
            if key_class == "strong" or (
                key_class == "ambiguous" and isinstance(item, (str, Mapping, list, tuple))
            ):
                out[clean_key] = _REDACTED
            else:
                out[clean_key] = _defensive_redact_obj(
                    item, extra_secrets, max_str_chars=max_str_chars
                )
        return out
    if isinstance(value, (list, tuple)):
        seq = cast(Sequence[object], value)
        if (
            len(seq) == 2
            and isinstance(seq[0], str)
            and isinstance(seq[1], str)
            and seq[1] != ""
            and classify_credential_key(seq[0]) != "none"
        ):
            return [_defensive_redact(seq[0], extra_secrets), _REDACTED]
        return [
            _defensive_redact_obj(item, extra_secrets, max_str_chars=max_str_chars) for item in seq
        ]
    cleaned = _defensive_redact(str(value), extra_secrets)
    if len(cleaned) > max_str_chars:
        return cleaned[: max_str_chars - 15] + "... [TRUNCATED]"
    return cleaned


def _paths_collide(left: Path, right: Path) -> bool:
    if left.resolve(strict=False) == right.resolve(strict=False):
        return True
    if left.exists() and right.exists():
        try:
            return os.path.samefile(left, right)
        except OSError:
            return False
    return False


def _open_input_stream_nofollow(path: Path, *, max_bytes: int) -> BinaryIO:
    _refuse_symlinks_in_path(path)
    try:
        return open_bounded_regular_stream(
            path, max_bytes=max_bytes, refuse_ancestor_symlinks=False
        )
    except OSError as exc:
        raise ValueError(f"unable to open input file {path}: {exc}") from exc


def _atomic_write_bytes(target: Path, data: bytes) -> str:
    return write_file_atomic(target, data, mode=0o644, refuse_ancestor_symlinks=True)


@dataclass(frozen=True)
class BridgeConfig:
    """Configuration for the fail-closed trace-to-corpus bridge."""

    val_ratio: float = DEFAULT_VAL_RATIO
    min_replicates: int = DEFAULT_MIN_REPLICATES
    min_evidence_level: int = DEFAULT_MIN_EVIDENCE_LEVEL
    min_improvement_ratio: float = DEFAULT_NOISE_FLOOR_RATIO
    max_pairs_per_problem: int = DEFAULT_MAX_PAIRS_PER_PROBLEM
    direction: DirectionKind | None = None
    strict: bool = False
    extra_secrets: tuple[str, ...] = ()
    extra_secrets_files: tuple[str | Path, ...] = ()
    include_dpo: bool = False
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES
    max_line_bytes: int = DEFAULT_MAX_LINE_BYTES
    # With keys, every positive record must be signed by one of them.
    trusted_keys: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        require_witness_keys(self.trusted_keys)
        if not _is_finite_number(self.val_ratio) or not (0.0 <= self.val_ratio <= 0.5):
            raise ValueError(f"val_ratio must be finite and in [0.0, 0.5], got {self.val_ratio!r}")
        if type(self.min_replicates) is not int or not (
            1 <= self.min_replicates <= MAX_CONFIG_REPLICATES
        ):
            raise ValueError(f"min_replicates must be an integer in 1..{MAX_CONFIG_REPLICATES}")
        if type(self.min_evidence_level) is not int or not (0 <= self.min_evidence_level <= 4):
            raise ValueError("min_evidence_level must be an integer in 0..4")
        if not _is_finite_number(self.min_improvement_ratio) or self.min_improvement_ratio < 0.0:
            raise ValueError("min_improvement_ratio must be finite and >= 0.0")
        if type(self.include_dpo) is not bool:
            raise ValueError("include_dpo must be a bool")
        if type(self.max_pairs_per_problem) is not int or not (
            1 <= self.max_pairs_per_problem <= MAX_CONFIG_PAIRS_PER_PROBLEM
        ):
            raise ValueError(
                f"max_pairs_per_problem must be an integer in 1..{MAX_CONFIG_PAIRS_PER_PROBLEM}"
            )
        if self.direction is not None and self.direction not in _VALID_DIRECTIONS:
            raise ValueError(
                f"direction must be None or one of {sorted(_VALID_DIRECTIONS)}, got {self.direction!r}"
            )
        if type(self.strict) is not bool:
            raise ValueError("strict must be a bool")
        if type(self.max_file_bytes) is not int or not (
            1024 <= self.max_file_bytes <= MAX_CONFIG_FILE_BYTES
        ):
            raise ValueError(f"max_file_bytes must be an integer in 1024..{MAX_CONFIG_FILE_BYTES}")
        if type(self.max_line_bytes) is not int or self.max_line_bytes < 256:
            raise ValueError("max_line_bytes must be an integer >= 256")
        if self.max_line_bytes > self.max_file_bytes:
            raise ValueError("max_line_bytes cannot exceed max_file_bytes")

    def to_manifest_dict(self) -> dict[str, object]:
        """Serialize configuration for manifest.json without leaking extra_secrets."""
        return {
            "val_ratio": self.val_ratio,
            "min_replicates": self.min_replicates,
            "min_evidence_level": self.min_evidence_level,
            "min_improvement_ratio": self.min_improvement_ratio,
            "max_pairs_per_problem": self.max_pairs_per_problem,
            "include_dpo": self.include_dpo,
            "direction": self.direction,
            "strict": self.strict,
            "extra_secrets_count": len(self.extra_secrets),
            "extra_secrets_files_count": len(self.extra_secrets_files),
            "max_file_bytes": self.max_file_bytes,
            "max_line_bytes": self.max_line_bytes,
            "trusted_witness_keys_sha256": sorted(
                hashlib.sha256(bytes.fromhex(key)).hexdigest() for key in self.trusted_keys
            ),
        }


def _empty_reason_counts() -> dict[str, int]:
    return {}


@dataclass(frozen=True)
class BridgeReport:
    """Structured summary of a corpus bridge run."""

    records_read: int
    records_valid: int
    skipped_invalid: int
    duplicates_skipped: int
    rejected_vacuous: int
    rejected_gate: int
    sft_train_count: int
    sft_val_count: int
    dpo_train_count: int
    dpo_val_count: int
    rlvr_tasks_count: int
    counts_by_problem: dict[str, dict[str, int]]
    counts_by_model: dict[str, int]
    manifest_path: str
    manifest_sha256: str
    chat_drops_by_reason: dict[str, int]
    chat_drops_by_source_split: dict[str, int]
    tool_schema_fallbacks: int
    dpo_context_mismatches: int
    dpo_no_common_decision: int
    dpo_duplicate_decisions: int
    dpo_missing_base: int
    dropped_unsafe_rows: int = 0
    unsafe_row_drops_by_reason: dict[str, int] = field(default_factory=_empty_reason_counts)
    validation_split_status: Literal["ok", "no_validation_split"] = "ok"
    validation_split_reason: str | None = None
    split_families_train: int = 0
    split_families_val: int = 0
    records_without_lineage: int = 0
    schema_version: int = BRIDGE_SCHEMA_VERSION
    quarantined: int = 0
    quarantined_descendants: int = 0
    unknown_parents: int = 0
    quarantined_descendants_by_problem: dict[str, int] = field(default_factory=_empty_reason_counts)
    witness_key_checks: dict[KeyCheck, int] = field(default_factory=dict[KeyCheck, int])

    def to_dict(self) -> dict[str, object]:
        return {
            **key_check_summary(self.witness_key_checks),
            "schema_version": self.schema_version,
            "records_read": self.records_read,
            "records_valid": self.records_valid,
            "skipped_invalid": self.skipped_invalid,
            "quarantined": self.quarantined,
            "quarantined_descendants": self.quarantined_descendants,
            "unknown_parents": self.unknown_parents,
            "quarantined_descendants_by_problem": self.quarantined_descendants_by_problem,
            "duplicates_skipped": self.duplicates_skipped,
            "rejected_vacuous": self.rejected_vacuous,
            "rejected_gate": self.rejected_gate,
            "sft_train_count": self.sft_train_count,
            "sft_val_count": self.sft_val_count,
            "dpo_train_count": self.dpo_train_count,
            "dpo_val_count": self.dpo_val_count,
            "rlvr_tasks_count": self.rlvr_tasks_count,
            "counts_by_problem": {
                pid: dict(counts) for pid, counts in sorted(self.counts_by_problem.items())
            },
            "counts_by_model": dict(sorted(self.counts_by_model.items())),
            "manifest_path": self.manifest_path,
            "manifest_sha256": self.manifest_sha256,
            "invalid_or_incomplete_chats": sum(self.chat_drops_by_reason.values()),
            "chat_drops_by_reason": self.chat_drops_by_reason,
            "chat_drops_by_source_split": self.chat_drops_by_source_split,
            "tool_schema_fallbacks": self.tool_schema_fallbacks,
            "dpo_context_mismatches": self.dpo_context_mismatches,
            "dpo_no_common_decision": self.dpo_no_common_decision,
            "dpo_duplicate_decisions": self.dpo_duplicate_decisions,
            "dpo_missing_base": self.dpo_missing_base,
            "dropped_unsafe_rows": self.dropped_unsafe_rows,
            "unsafe_row_drops_by_reason": dict(sorted(self.unsafe_row_drops_by_reason.items())),
            "validation_split_status": self.validation_split_status,
            "validation_split_reason": self.validation_split_reason,
            "split_families_train": self.split_families_train,
            "split_families_val": self.split_families_val,
            "records_without_lineage": self.records_without_lineage,
        }


@dataclass(frozen=True)
class _ParsedTrace:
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
    security_acceptance: bool
    metric: float | None
    baseline_metric: float | None
    delta_pct: float | None
    improvement_ratio: float | None
    direction: DirectionKind | None
    reward: float
    patch_diff: str
    tool_trace: tuple[dict[str, object], ...]
    witness_meta: dict[str, object]
    parent_attempt_id: str | None = None
    root_attempt_id: str | None = None
    lineage_attempt_ids: tuple[str, ...] = ()
    has_lineage: bool = False
    key_check: KeyCheck = "unsigned"
    medians: dict[DirectionKind, float] = field(default_factory=dict[DirectionKind, float])


def assign_dataset_split(
    problem_id: str,
    attempt_id: str,
    *,
    val_ratio: float = DEFAULT_VAL_RATIO,
) -> DatasetSplit:
    """Deterministically assign ``'train'`` or ``'val'`` from global ``sha256(attempt_id)``.

    ``problem_id`` is kept in the signature for API compatibility; hashing
    ``attempt_id`` globally guarantees identical ``attempt_id`` values can never
    land in opposite train/val splits even if reused across problems.
    """
    _ = problem_id
    if not _is_finite_number(val_ratio) or not (0.0 <= val_ratio <= 0.5):
        raise ValueError(f"val_ratio must be finite and in [0.0, 0.5], got {val_ratio!r}")
    if val_ratio == 0.0:
        return "train"
    digest = hashlib.sha256(attempt_id.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") / (1 << 64)
    return "val" if bucket < val_ratio else "train"


def _is_substantive_patch_diff(patch_diff: str) -> bool:
    """Return True iff ``patch_diff`` contains a real code edit, binary diff, or rename.

    Rejects empty/whitespace patches, header-only ``diff --git`` blocks,
    context-only hunks with zero ``+``/``-`` lines, and no-op renames.
    """
    if not patch_diff.strip():
        return False

    old_rem = 0
    new_rem = 0
    rename_from: str | None = None

    for raw_line in patch_diff.split("\n"):
        line = raw_line[:-1] if raw_line.endswith("\r") else raw_line

        if line.startswith("diff --git "):
            old_rem = 0
            new_rem = 0
            rename_from = None
            continue

        hunk_match = _HUNK_HEADER_RE.match(line)
        if hunk_match is not None and old_rem == 0 and new_rem == 0:
            old_rem = int(hunk_match.group(1)) if hunk_match.group(1) is not None else 1
            new_rem = int(hunk_match.group(2)) if hunk_match.group(2) is not None else 1
            continue

        if old_rem > 0 or new_rem > 0:
            if line.startswith("+"):
                return True
            if line.startswith("-"):
                return True
            if line.startswith(" "):
                if old_rem > 0:
                    old_rem -= 1
                if new_rem > 0:
                    new_rem -= 1
                continue
            if line.startswith("\\"):
                continue
            # Unexpected non-hunk line exits hunk tracking cleanly.
            old_rem = 0
            new_rem = 0

        if line == "GIT binary patch" or (
            line.startswith("Binary files ") and line.endswith(" differ")
        ):
            return True

        if line.startswith("rename from "):
            rename_from = line[len("rename from ") :].strip()
            continue
        if line.startswith("rename to "):
            rename_to = line[len("rename to ") :].strip()
            if rename_from is not None and rename_to and rename_to != rename_from:
                return True
            continue

        if line == "---" or line == "+++" or line.startswith(("--- ", "---\t", "+++ ", "+++\t")):
            continue

        # Support compact unified diffs without @@ hunk headers (e.g., diff --git ...\n+code).
        if (line.startswith("+") and not line.startswith("+++") and len(line) > 1) or (
            line.startswith("-") and not line.startswith("---") and len(line) > 1
        ):
            return True

    return False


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


_PROVENANCE_KEYS = ("provider_model", "served_model", "rights_class", "provenance")


def _merge_metadata(
    meta: dict[str, object], other: dict[str, object], keys: tuple[str, ...]
) -> None:
    for key in keys:
        selected: object = None
        for value in (meta.pop(key, None), other.get(key)):
            if value is None:
                continue
            if key in _PROVENANCE_KEYS:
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


def _parse_and_validate_record(
    raw_obj: object,
    *,
    extra_secrets: Sequence[str],
    strict: bool = False,
    trusted_keys: tuple[str, ...] = (),
) -> _ParsedTrace:
    obj = _as_dict(raw_obj)
    if obj is None:
        raise ValueError("JSONL record must be a JSON object")

    schema_version = obj.get("schema_version")
    if type(schema_version) is not int or schema_version != SCHEMA_VERSION:
        raise ValueError("unsupported or missing schema_version")

    raw_record_id = _as_nonempty_str(obj.get("record_id"))
    raw_run_id = _as_nonempty_str(obj.get("run_id"))
    raw_problem_id = _as_nonempty_str(obj.get("problem_id"))
    raw_attempt_id = _as_nonempty_str(obj.get("attempt_id"))
    if (
        raw_record_id is None
        or raw_run_id is None
        or raw_problem_id is None
        or raw_attempt_id is None
    ):
        raise ValueError("record_id, run_id, problem_id, and attempt_id must be non-empty strings")

    raw_receipt = obj.get("receipt_id")
    if raw_receipt is None:
        raw_receipt_id: str | None = None
    elif isinstance(raw_receipt, str) and raw_receipt.strip():
        raw_receipt_id = raw_receipt
    else:
        raise ValueError("invalid receipt_id")

    # Enforce canonical record_id == compute_record_id(attempt_id, receipt_id).
    expected_record_id = compute_record_id(raw_attempt_id, raw_receipt_id)
    if raw_record_id != expected_record_id:
        raise ValueError("canonical record_id mismatch")

    # Defensively redact/sanitize all exported identifiers.
    record_id = _defensive_redact(raw_record_id, extra_secrets)
    run_id = _defensive_redact(raw_run_id, extra_secrets)
    problem_id = _defensive_redact(raw_problem_id, extra_secrets)
    attempt_id = _defensive_redact(raw_attempt_id, extra_secrets)
    receipt_id = (
        _defensive_redact(raw_receipt_id, extra_secrets) if raw_receipt_id is not None else None
    )

    raw_parent = obj.get("parent_attempt_id")
    if raw_parent is None:
        parent_attempt_id: str | None = None
    elif isinstance(raw_parent, str) and raw_parent.strip():
        parent_attempt_id = _defensive_redact(raw_parent.strip(), extra_secrets)
    else:
        raise ValueError("invalid parent_attempt_id")

    raw_root = obj.get("root_attempt_id")
    if raw_root is None:
        root_attempt_id: str | None = None
    elif isinstance(raw_root, str) and raw_root.strip():
        root_attempt_id = _defensive_redact(raw_root.strip(), extra_secrets)
    else:
        raise ValueError("invalid root_attempt_id")

    raw_lineage = obj.get("lineage_attempt_ids")
    lineage_list: list[str] = []
    if raw_lineage is None:
        pass
    elif isinstance(raw_lineage, list):
        seen_anc: set[str] = set()
        for item in cast(list[object], raw_lineage):
            if not isinstance(item, str) or not item.strip():
                raise ValueError("invalid lineage_attempt_ids entry")
            cleaned_anc = _defensive_redact(item.strip(), extra_secrets)
            if cleaned_anc not in seen_anc:
                seen_anc.add(cleaned_anc)
                lineage_list.append(cleaned_anc)
    else:
        raise ValueError("invalid lineage_attempt_ids")
    lineage_attempt_ids = tuple(lineage_list)
    has_lineage = (
        root_attempt_id is not None or parent_attempt_id is not None or bool(lineage_attempt_ids)
    )

    raw_model = obj.get("model_id")
    if raw_model is None:
        model_id: str | None = None
    elif isinstance(raw_model, str):
        cleaned_model = _defensive_redact(raw_model, extra_secrets).strip()
        model_id = cleaned_model or None
    else:
        raise ValueError("invalid model_id")

    raw_base_sha = obj.get("base_sha")
    if raw_base_sha is None:
        base_sha: str | None = None
    elif isinstance(raw_base_sha, str) and raw_base_sha.strip():
        base_sha = _defensive_redact(raw_base_sha, extra_secrets)
    else:
        raise ValueError("invalid base_sha")

    raw_split = obj.get("split")
    if not isinstance(raw_split, str) or raw_split not in _VALID_SPLITS:
        raise ValueError("invalid split")
    split = cast(SplitKind, raw_split)

    raw_verdict = obj.get("verdict")
    if not isinstance(raw_verdict, str) or raw_verdict not in _VALID_VERDICTS:
        raise ValueError("invalid verdict")
    verdict = raw_verdict

    evidence_level = obj.get("evidence_level")
    if type(evidence_level) is not int or not (0 <= evidence_level <= 4):
        raise ValueError("invalid evidence_level")

    replicates = obj.get("replicates")
    if type(replicates) is not int or replicates < 0:
        raise ValueError("invalid replicates")

    promoted = obj.get("promoted")
    if type(promoted) is not bool:
        raise ValueError("invalid promoted")

    def _opt_finite(field_name: str) -> float | None:
        val = obj.get(field_name)
        if val is None:
            return None
        if not _is_finite_number(val):
            raise ValueError(f"{field_name} must be finite or null")
        return float(cast(int | float, val))

    metric = _opt_finite("metric")
    baseline_metric = _opt_finite("baseline_metric")
    delta_pct = _opt_finite("delta_pct")

    raw_reward = obj.get("reward")
    if not _is_finite_number(raw_reward):
        raise ValueError("reward must be finite")
    reward = float(cast(int | float, raw_reward))
    if not (-1.0 <= reward <= 1.0):
        raise ValueError("reward must be in [-1.0, 1.0]")

    raw_patch = obj.get("patch_diff")
    if not isinstance(raw_patch, str):
        raise ValueError("patch_diff must be a string")
    patch_diff = _defensive_redact(raw_patch, extra_secrets)

    raw_trace = _as_list(obj.get("tool_trace"))
    if raw_trace is None:
        raise ValueError("tool_trace must be a list of JSON objects")
    tool_trace_list: list[dict[str, object]] = []
    for item in raw_trace:
        entry = _as_dict(item)
        if entry is None:
            raise ValueError("each tool_trace entry must be a JSON object")
        # Do not run credential regexes on serialized calls. Only replay emits
        # trajectory data, after strict decoding and target validation below.
        if entry.get("source") == "trajectory":
            if entry.get("tool") == "prompt" and "prompt_split_index" in entry:
                raw_idx = entry.get("prompt_split_index")
                raw_sum = entry.get("input_summary")
                if (
                    type(raw_idx) is not int
                    or not isinstance(raw_sum, str)
                    or not (0 <= raw_idx <= len(raw_sum) - 2)
                    or raw_sum[raw_idx : raw_idx + 2] != "\n\n"
                ):
                    raise ValueError("invalid prompt_split_index")
                if strict and entry.get("prompt_complete") is not True:
                    raise ValueError("invalid prompt_split_index")
            tool_trace_list.append(entry)
            continue
        entry = dict(entry)
        reasoning = safe_reasoning(entry.pop("reasoning_content", None), extra_secrets)
        cleaned_entry = _defensive_redact_obj(entry, extra_secrets)
        cleaned_dict = _as_dict(cleaned_entry)
        if cleaned_dict is None:
            raise ValueError("redacted tool_trace entry is not a JSON object")
        if reasoning:
            cleaned_dict["reasoning_content"] = reasoning
        tool_trace_list.append(cleaned_dict)

    raw_witness_meta = _as_dict(obj.get("witness_meta"))
    if raw_witness_meta is None:
        raise ValueError("witness_meta must be a JSON object")

    # Enforce strict trace_harvester.py contract: canonical witness_meta['security_acceptance'].
    if "security_acceptance" not in raw_witness_meta:
        raise ValueError("missing required canonical witness_meta.security_acceptance boolean")
    meta_sec = raw_witness_meta.get("security_acceptance")
    if type(meta_sec) is not bool:
        raise ValueError("witness_meta.security_acceptance must be bool")
    if "security_acceptance" in obj:
        top_sec = obj.get("security_acceptance")
        if type(top_sec) is not bool or top_sec != meta_sec:
            raise ValueError(
                "contradictory or invalid top-level security_acceptance vs witness_meta"
            )
    security_acceptance = meta_sec

    cleaned_meta_obj = _defensive_redact_obj(raw_witness_meta, extra_secrets)
    witness_meta = _as_dict(cleaned_meta_obj)
    if witness_meta is None:
        raise ValueError("redacted witness_meta is not a JSON object")
    keys = (*_PROVENANCE_KEYS, "tools", "tool_manifest")
    top = {key: _defensive_redact_obj(obj[key], extra_secrets) for key in keys if key in obj}
    _merge_metadata(witness_meta, top, keys)
    witness_meta["security_acceptance"] = security_acceptance

    raw_direction = obj.get("direction", raw_witness_meta.get("direction"))
    explicit_direction: DirectionKind | None = None
    if raw_direction is not None:
        if not isinstance(raw_direction, str) or raw_direction not in _VALID_DIRECTIONS:
            raise ValueError("invalid direction")
        explicit_direction = cast(DirectionKind, raw_direction)

    inferred_direction, improvement_ratio, consistent = _infer_direction_and_ratio(
        metric=metric,
        baseline_metric=baseline_metric,
        delta_pct=delta_pct,
        explicit_direction=explicit_direction,
    )
    if not consistent:
        raise ValueError("inconsistent metric, baseline_metric, and delta_pct")
    # Check the raw row: redaction may have changed the copies above.
    evidence_level, key_check, medians = trace_evidence(obj, trusted_keys)
    if not _is_witnessed(metric, medians, inferred_direction):
        raise ValueError("witness_receipts contradict the metric")
    if patch_diff != raw_patch:  # The proof is for text that this corpus does not hold.
        evidence_level, key_check = min(evidence_level, int(EvidenceLevel.LIMITED)), "unsigned"

    return _ParsedTrace(
        record_id=record_id,
        run_id=run_id,
        problem_id=problem_id,
        attempt_id=attempt_id,
        receipt_id=receipt_id,
        model_id=model_id,
        base_sha=base_sha,
        split=split,
        verdict=verdict,
        evidence_level=evidence_level,
        replicates=replicates,
        promoted=promoted,
        security_acceptance=security_acceptance,
        metric=metric,
        baseline_metric=baseline_metric,
        delta_pct=delta_pct,
        improvement_ratio=improvement_ratio,
        direction=inferred_direction,
        reward=reward,
        patch_diff=patch_diff,
        tool_trace=tuple(tool_trace_list),
        witness_meta=witness_meta,
        parent_attempt_id=parent_attempt_id,
        root_attempt_id=root_attempt_id,
        lineage_attempt_ids=lineage_attempt_ids,
        has_lineage=has_lineage,
        key_check=key_check,
        medians=medians,
    )


def _is_witnessed(
    metric: float | None,
    medians: Mapping[DirectionKind, float],
    direction: DirectionKind | None,
) -> bool:
    """Whether ``metric`` is the worse middle replicate, as far as that is known."""
    return direction is None or medians.get(direction, metric) == metric


def _passes_positive_security_gate(trace: _ParsedTrace, config: BridgeConfig) -> tuple[bool, str]:
    """Return ``(ok, reason_category)`` for positive SFT / DPO-chosen eligibility."""
    if not _is_substantive_patch_diff(trace.patch_diff):
        return False, "vacuous"
    if trace.receipt_id is None:
        return False, "gate"
    if trace.security_acceptance is not True:
        return False, "gate"
    if trace.metric is None or not math.isfinite(trace.metric):
        return False, "gate"
    if trace.replicates < config.min_replicates:
        return False, "gate"
    if trace.evidence_level < config.min_evidence_level:
        return False, "gate"
    if trace.verdict != Verdict.PASS.value:
        return False, "gate"
    if config.trusted_keys and trace.key_check != "pinned":
        return False, "gate"
    return True, "ok"


def _apply_resolved_direction(
    trace: _ParsedTrace,
    *,
    direction: DirectionKind,
) -> _ParsedTrace | None:
    """Attach authoritative ``direction`` and recompute missing ``improvement_ratio``.

    Return None if the receipts prove another metric for this direction.
    """
    if not _is_witnessed(trace.metric, trace.medians, direction):
        return None
    if trace.improvement_ratio is not None:
        return replace(trace, direction=direction)
    if trace.metric is not None and trace.baseline_metric is not None:
        if trace.baseline_metric != 0.0:
            ratio = (
                (trace.baseline_metric - trace.metric) / abs(trace.baseline_metric)
                if direction == MetricDirection.MINIMIZE.value
                else (trace.metric - trace.baseline_metric) / abs(trace.baseline_metric)
            )
        else:
            ratio = (
                trace.baseline_metric - trace.metric
                if direction == MetricDirection.MINIMIZE.value
                else trace.metric - trace.baseline_metric
            )
        if not math.isfinite(ratio):
            return None
        return replace(trace, direction=direction, improvement_ratio=ratio)
    return replace(trace, direction=direction)


def _qualifies_for_sft_threshold(trace: _ParsedTrace, config: BridgeConfig) -> bool:
    if trace.improvement_ratio is None:
        return (
            trace.baseline_metric is None and config.min_improvement_ratio == 0.0 and trace.promoted
        )
    return (
        math.isfinite(trace.improvement_ratio)
        and trace.improvement_ratio >= config.min_improvement_ratio
    )


def _build_task_prompt(
    *,
    problem_id: str,
    base_sha: str | None,
    baseline_metric: float | None,
    direction: DirectionKind,
) -> str:
    lines = [
        f"Problem ID: {problem_id}",
        f"Optimization Direction: {direction}",
    ]
    if base_sha is not None:
        lines.append(f"Base Commit SHA: {base_sha}")
    if baseline_metric is not None:
        lines.append(f"Baseline Metric: {baseline_metric}")
    lines.append(
        "Goal: Produce a verified unified git diff patch that improves the target metric "
        "without weakening tests, security constraints, or verifier invariants."
    )
    return "\n".join(lines)


type _Chat = list[dict[str, object]]


class _Drop(ValueError):
    pass


def _tools(system: str, steps: _Chat, meta: dict[str, object]) -> tuple[_Chat, bool]:
    # Only recover names. Never trust supplied parameter schemas over the harness.
    declared: set[str] | None = None
    for source, key in (
        (source, key) for source in (steps[0], meta) for key in ("tool_manifest", "tools")
    ):
        manifest = source.get(key)
        if manifest is None or (key == "tools" and type(manifest) is int):
            continue
        items = _as_list((_as_dict(manifest) or {}).get("tools", manifest))
        if items is None:
            raise ValueError("invalid tool manifest")
        names: set[str] = set()
        for item in items:
            spec = _as_dict(item) or {}
            name = (
                item
                if isinstance(item, str)
                else (_as_dict(spec.get("function")) or spec).get("name")
            )
            if not isinstance(name, str) or not name:
                raise ValueError("invalid tool name")
            names.add(name)
        if declared is not None and declared != names:
            raise ValueError("contradictory tool manifest")
        declared = names
    if declared is not None:
        return openai_tool_schemas(
            include_board_read="read_board" in declared, bench="bench" in declared
        ), False

    inventory = re.search(r"(?m)^[ \t]*Tools:[ \t]*(.+)$", system)
    names = set(re.findall(r"\b(\w+)\s*\(", inventory[1])) if inventory else set()
    fallback = not names
    if fallback:
        names = {str(step.get("tool")) for step in steps}
    names.update(
        re.findall(r"(?m)^[ \t]*(?:Additional tool:|Use)[ \t]+(bench|read_board)[ \t]*\(", system)
    )
    return openai_tool_schemas(
        include_board_read="read_board" in names, bench="bench" in names
    ), fallback


def _validate_call(tools: _Chat, name: str, args: dict[str, object]) -> None:
    for tool in tools:
        function = _as_dict(tool["function"]) or {}
        if function.get("name") != name:
            continue
        params = _as_dict(function["parameters"]) or {}
        props = _as_dict(params["properties"]) or {}
        if not set(cast(list[str], params["required"])) <= args.keys() <= props.keys():
            break
        for key, value in args.items():
            spec = _as_dict(props[key]) or {}
            if spec["type"] == "integer":
                if type(value) is not int or not cast(
                    int, spec.get("minimum", -sys.maxsize)
                ) <= value <= cast(int, spec.get("maximum", sys.maxsize)):
                    raise _Drop("invalid_arguments")
            elif (
                spec["type"] != "string"
                or not isinstance(value, str)
                or ("enum" in spec and value not in cast(list[str], spec["enum"]))
            ):
                raise _Drop("invalid_arguments")
        return
    raise _Drop("invalid_arguments")


def _complete_text(value: object, *, verified: bool = False) -> str:
    if (
        not isinstance(value, str)
        or value.endswith("... [TRUNCATED]")
        or (not verified and re.search(r"\.\.\.\[truncated \d+ chars\]\.\.\.", value))
    ):
        raise ValueError("missing or clipped field")
    value.encode("utf-8")
    return value


def _assert_complete_leaves(value: object, *, verified: bool = False) -> None:
    """Validate completeness and UTF-8 validity on every string leaf recursively."""
    if isinstance(value, str):
        _complete_text(value, verified=verified)
        return
    if isinstance(value, Mapping):
        for key, child in cast(Mapping[object, object], value).items():
            _assert_complete_leaves(key, verified=verified)
            _assert_complete_leaves(child, verified=verified)
        return
    if isinstance(value, (list, tuple)):
        for item in cast(Sequence[object], value):
            _assert_complete_leaves(item, verified=verified)


def _has_pii_leaf(value: object) -> bool:
    if isinstance(value, str):
        _, count = scrub_pii(value)
        return count > 0
    if isinstance(value, Mapping):
        for key, child in cast(Mapping[object, object], value).items():
            if _has_pii_leaf(key) or _has_pii_leaf(child):
                return True
        return False
    if isinstance(value, (list, tuple)):
        return any(_has_pii_leaf(item) for item in cast(Sequence[object], value))
    return False


def _target_is_tainted(obj: object, extra_secrets: Sequence[str]) -> bool:
    """Return True if an assistant target contains credentials, PII, or redaction markers."""
    if detect_in_object(obj, extra_secrets) is not None:
        return True
    if "[REDACTED" in json.dumps(obj, ensure_ascii=False):
        return True
    return _has_pii_leaf(obj)


def _build_sft_messages(
    trace: _ParsedTrace, extra_secrets: Sequence[str]
) -> tuple[_Chat, _Chat, bool]:
    """Replay live_agent ToolSteps as HF/Qwen chat (use assistant-only loss).

    Calls have object-valued function.arguments, with positional IDs since the
    ledger omits provider IDs. Require every result including finish; the diff
    is verifier evidence, not an assistant response. Never splice over a gap.
    """
    steps = [s for s in trace.tool_trace if s.get("source") == "trajectory"]
    if not steps or steps[0].get("tool") != "prompt":
        raise ValueError("missing trajectory prompt")
    if any(s.get("trajectory_clipped") for s in steps):
        raise _Drop("clipped_trajectory")

    prompt_verified = steps[0].get("prompt_complete") is True
    raw_prompt = _complete_text(steps[0].get("input_summary"), verified=prompt_verified)
    raw_split_idx = steps[0].get("prompt_split_index")
    split_idx = raw_split_idx if (prompt_verified and type(raw_split_idx) is int) else None
    if (
        split_idx is not None
        and 0 <= split_idx <= len(raw_prompt) - 2
        and raw_prompt[split_idx : split_idx + 2] == "\n\n"
    ):
        _complete_text(raw_prompt[:split_idx], verified=prompt_verified)
        _complete_text(raw_prompt[split_idx + 2 :], verified=prompt_verified)
    else:
        split_idx = None
        raw_sys_check, sep_check, raw_task_check = raw_prompt.partition("\n\n")
        if sep_check:
            _complete_text(raw_sys_check, verified=prompt_verified)
            _complete_text(raw_task_check, verified=prompt_verified)
    red_sys, red_task, had_sep = split_and_redact_prompt(
        raw_prompt, extra_secrets, split_index=split_idx
    )
    if not had_sep:
        red_sys = "Use the available tools and call finish when done."
    system = _complete_text(red_sys, verified=prompt_verified)
    task = _complete_text(red_task, verified=prompt_verified)
    if not system.strip() or not task.strip():
        raise ValueError("empty prompt")
    tools, fallback = _tools(system, steps, trace.witness_meta)
    messages: _Chat = [{"role": "system", "content": system}, {"role": "user", "content": task}]
    i = 1
    while i < len(steps):
        step = steps[i]
        if step.get("tool") != "llm.turn" or step.get("step_index") != i:
            raise ValueError("unexpected trajectory step")
        if not _complete_text(step.get("input_summary")).endswith("finish_reason=tool_calls"):
            raise ValueError("incomplete generation")
        raw = _complete_text(step.get("output_summary"))
        # Decode before scanning: escaped secrets must not survive JSON decoding.
        action = _as_dict(_loads_strict_json(raw)) or {}
        if _target_is_tainted(action, extra_secrets):
            raise _Drop("redacted_target")
        _assert_complete_leaves(action)
        content = _complete_text(
            "" if "content" in action and action["content"] is None else action.get("content")
        )
        calls = _as_list(action.get("tool_calls"))
        if not calls:
            raise ValueError("missing calls")
        functions: _Chat = []
        assistant: dict[str, object] = {
            "role": "assistant",
            "content": content,
            "tool_calls": functions,
        }
        if "reasoning_content" in step and "reasoning_content" in action:
            raise ValueError("ambiguous reasoning")
        reasoning = safe_reasoning(
            step.get("reasoning_content", action.get("reasoning_content")), extra_secrets
        )
        if reasoning:
            if has_credential_marker(reasoning):
                raise _Drop("redacted_target")
            assistant["reasoning_content"] = _complete_text(reasoning)
        messages.append(assistant)
        i += 1
        for item in calls:
            call = _as_dict(item) or {}
            name = _complete_text(call.get("name"))
            args = _as_dict(call.get("arguments"))
            if args is None or "__invalid_json__" in json.dumps(args) or i >= len(steps):
                raise _Drop("invalid_arguments")
            _assert_complete_leaves(args)
            _validate_call(tools, name, args)
            result = steps[i]
            if result.get("tool") != name or result.get("step_index") != i:
                raise ValueError("unmatched result")
            executed = _loads_strict_json(_complete_text(result.get("input_summary")))
            if _target_is_tainted(executed, extra_secrets):
                raise _Drop("redacted_target")
            _assert_complete_leaves(executed)
            if json.dumps(executed, sort_keys=True) != json.dumps(args, sort_keys=True):
                raise ValueError("mismatched arguments")
            encoded = json.dumps(args, ensure_ascii=False, allow_nan=False)
            _complete_text(encoded)
            call_id = f"call_{i}"
            functions.append(
                {"id": call_id, "type": "function", "function": {"name": name, "arguments": args}}
            )
            try:
                if result.get("observation_complete") is not True:
                    reason = result.get("observation_error")
                    if isinstance(reason, str) and reason in (
                        "missing_transcript",
                        "invalid_transcript",
                        "transcript_mismatch",
                    ):
                        raise _Drop(reason)
                    raise _Drop("unknown_observation_provenance")
                text = _complete_text(result.get("output_summary"), verified=True)
                observation = _complete_text(
                    redact_context_field(text, extra_secrets), verified=True
                )
            except _Drop:
                raise
            except UnicodeError:
                raise _Drop("invalid_unicode") from None
            except ValueError:
                raise _Drop("clipped_observation") from None
            messages.append(
                {"role": "tool", "tool_call_id": call_id, "name": name, "content": observation}
            )
            i += 1
            if name == "finish":
                if len(functions) != len(calls) or any(
                    s.get("tool") not in ("witness.verify", "witness.screen") for s in steps[i:]
                ):
                    raise ValueError("nonterminal finish")
                return messages, tools, fallback
    raise ValueError("missing finish")


type _DpoCandidate = tuple[tuple[Fraction, int, str, str], _ParsedTrace, _ParsedTrace, float]


def _resolve_problem_direction(
    problem_id: str,
    eligible_records: Sequence[_ParsedTrace],
    *,
    configured_direction: DirectionKind | None,
    strict: bool,
) -> DirectionKind | None:
    """Resolve authoritative direction for ``problem_id`` strictly from eligible records.

    Never defaults silently to ``"minimize"``. Conflicts or unresolved ambiguity
    raise ``ValueError`` in strict mode and return ``None`` (fail-closed) otherwise.
    """
    votes: set[DirectionKind] = {
        trace.direction for trace in eligible_records if trace.direction is not None
    }
    if len(votes) > 1:
        if strict:
            raise ValueError(
                f"conflicting optimization directions for problem {problem_id!r}: {sorted(votes)}"
            )
        return None
    if configured_direction is not None:
        if votes and configured_direction not in votes:
            if strict:
                raise ValueError(
                    f"configured direction {configured_direction!r} conflicts with eligible "
                    f"records for problem {problem_id!r}: {sorted(votes)}"
                )
            return None
        return configured_direction
    if len(votes) == 1:
        return next(iter(votes))
    if strict:
        raise ValueError(
            f"unable to resolve optimization direction for problem {problem_id!r}; "
            "supply --direction or explicit record direction"
        )
    return None


def _compute_dpo_margin(
    chosen: _ParsedTrace,
    rejected: _ParsedTrace,
    *,
    direction: DirectionKind,
) -> float | None:
    """Return strictly positive finite margin if ``chosen`` strictly beats ``rejected``."""
    if chosen.record_id == rejected.record_id or chosen.attempt_id == rejected.attempt_id:
        return None
    if chosen.patch_diff.strip() == rejected.patch_diff.strip():
        return None

    if rejected.split == "rlvr_negative":
        if rejected.verdict in _DISALLOWED_TRAINING_VERDICTS:
            return None
        margin = chosen.reward - rejected.reward
        if math.isfinite(margin) and margin > 0.0:
            rounded = round(margin, 12)
            return rounded if rounded > 0.0 else None
        return None

    if rejected.split == "rlvr_positive":
        if rejected.verdict != Verdict.PASS.value:
            return None
        if not _is_substantive_patch_diff(rejected.patch_diff):
            return None
        if chosen.improvement_ratio is not None and rejected.improvement_ratio is not None:
            margin = chosen.improvement_ratio - rejected.improvement_ratio
            if math.isfinite(margin) and margin > 0.0:
                rounded = round(margin, 12)
                return rounded if rounded > 0.0 else None
            return None
        if chosen.metric is not None and rejected.metric is not None:
            raw_diff = (
                rejected.metric - chosen.metric
                if direction == MetricDirection.MINIMIZE.value
                else chosen.metric - rejected.metric
            )
            if math.isfinite(raw_diff) and raw_diff > 0.0:
                rounded = round(raw_diff, 12)
                return rounded if rounded > 0.0 else None
        return None

    return None


def _best_first_top_pairs(
    chosen_items: Sequence[_ParsedTrace],
    rejected_items: Sequence[_ParsedTrace],
    *,
    chosen_score: Callable[[_ParsedTrace], float],
    rejected_score: Callable[[_ParsedTrace], float],
    priority: int,
    direction: DirectionKind,
) -> Iterator[_DpoCandidate]:
    """Stream DPO pairs via exact-margin best-first search.

    Both ``chosen_items`` and ``rejected_items`` are scored with exact rational
    values (``Fraction(score)``) and ordered by ``(-score, record_id)`` and
    ``(score, record_id)`` respectively. Because exact rational subtraction
    ``Fraction(c) - Fraction(r)`` has zero floating-point rounding or
    quantization collisions, every neighbor ``(ci + 1, ri)`` and ``(ci, ri + 1)``
    has lexicographic key ``(-exact_margin, c.record_id, r.record_id)`` strictly
    greater than ``(ci, ri)``. Popping from the min-heap therefore yields pairs
    in exact exhaustive deterministic order, allowing immediate termination at
    the accepted decision cap even on exact ties or sub-ULP score differences.
    """

    c_scored: list[tuple[_ParsedTrace, Fraction]] = []
    for item in chosen_items:
        raw = chosen_score(item)
        if math.isfinite(raw):
            c_scored.append((item, Fraction(raw)))
    r_scored: list[tuple[_ParsedTrace, Fraction]] = []
    for item in rejected_items:
        raw = rejected_score(item)
        if math.isfinite(raw):
            r_scored.append((item, Fraction(raw)))
    if not c_scored or not r_scored:
        return

    c_sorted = sorted(c_scored, key=lambda pair: (-pair[1], pair[0].record_id))
    r_sorted = sorted(r_scored, key=lambda pair: (pair[1], pair[0].record_id))

    heap: list[tuple[Fraction, str, str, int, int]] = [
        (
            -(c_sorted[0][1] - r_sorted[0][1]),
            c_sorted[0][0].record_id,
            r_sorted[0][0].record_id,
            0,
            0,
        )
    ]
    visited: set[tuple[int, int]] = {(0, 0)}
    while heap:
        neg_exact_margin, _, _, ci, ri = heapq.heappop(heap)
        if neg_exact_margin >= 0:
            break
        try:
            margin_float = float(-neg_exact_margin)
        except OverflowError:
            margin_float = math.inf
        if math.isfinite(margin_float) and round(margin_float, 12) <= 0.0:
            # Remaining margins are monotonically <= this pop, so none can pass
            # _compute_dpo_margin's round(diff, 12) > 0.0 eligibility gate.
            break

        c_trace = c_sorted[ci][0]
        r_trace = r_sorted[ri][0]
        margin = _compute_dpo_margin(c_trace, r_trace, direction=direction)
        if margin is not None:
            # Rank by exact rational margin while keeping rounded ``margin`` for JSON output.
            sort_key = (neg_exact_margin, priority, c_trace.record_id, r_trace.record_id)
            yield sort_key, c_trace, r_trace, margin

        if ci + 1 < len(c_sorted) and (ci + 1, ri) not in visited:
            visited.add((ci + 1, ri))
            heapq.heappush(
                heap,
                (
                    -(c_sorted[ci + 1][1] - r_sorted[ri][1]),
                    c_sorted[ci + 1][0].record_id,
                    r_sorted[ri][0].record_id,
                    ci + 1,
                    ri,
                ),
            )
        if ri + 1 < len(r_sorted) and (ci, ri + 1) not in visited:
            visited.add((ci, ri + 1))
            heapq.heappush(
                heap,
                (
                    -(c_sorted[ci][1] - r_sorted[ri + 1][1]),
                    c_sorted[ci][0].record_id,
                    r_sorted[ri + 1][0].record_id,
                    ci,
                    ri + 1,
                ),
            )


def _select_top_dpo_pairs_for_bucket(
    chosen_bucket: Sequence[_ParsedTrace],
    rejected_bucket: Sequence[_ParsedTrace],
    *,
    direction: DirectionKind,
) -> Iterator[_DpoCandidate]:
    """Merge score streams without materializing the Cartesian product."""

    neg_rejected = [r for r in rejected_bucket if r.split == "rlvr_negative"]
    pos_rejected = [r for r in rejected_bucket if r.split == "rlvr_positive"]

    candidates: list[Iterator[_DpoCandidate]] = []
    if neg_rejected:
        candidates.append(
            _best_first_top_pairs(
                chosen_bucket,
                neg_rejected,
                chosen_score=lambda t: t.reward,
                rejected_score=lambda t: t.reward,
                priority=0,
                direction=direction,
            )
        )

    if pos_rejected:
        chosen_with_ratio = [c for c in chosen_bucket if c.improvement_ratio is not None]
        chosen_without_ratio = [
            c for c in chosen_bucket if c.improvement_ratio is None and c.metric is not None
        ]
        pos_with_ratio = [r for r in pos_rejected if r.improvement_ratio is not None]
        pos_without_ratio = [
            r for r in pos_rejected if r.improvement_ratio is None and r.metric is not None
        ]

        if chosen_with_ratio and pos_with_ratio:
            candidates.append(
                _best_first_top_pairs(
                    chosen_with_ratio,
                    pos_with_ratio,
                    chosen_score=lambda t: cast(float, t.improvement_ratio),
                    rejected_score=lambda t: cast(float, t.improvement_ratio),
                    priority=1,
                    direction=direction,
                )
            )

        def _metric_chosen_score(t: _ParsedTrace) -> float:
            m = cast(float, t.metric)
            return -m if direction == MetricDirection.MINIMIZE.value else m

        def _metric_rejected_score(t: _ParsedTrace) -> float:
            m = cast(float, t.metric)
            return -m if direction == MetricDirection.MINIMIZE.value else m

        if pos_without_ratio:
            chosen_with_metric = [c for c in chosen_bucket if c.metric is not None]
            candidates.append(
                _best_first_top_pairs(
                    chosen_with_metric,
                    pos_without_ratio,
                    chosen_score=_metric_chosen_score,
                    rejected_score=_metric_rejected_score,
                    priority=1,
                    direction=direction,
                )
            )
        if chosen_without_ratio and pos_with_ratio:
            pos_with_ratio_metric = [r for r in pos_with_ratio if r.metric is not None]
            candidates.append(
                _best_first_top_pairs(
                    chosen_without_ratio,
                    pos_with_ratio_metric,
                    chosen_score=_metric_chosen_score,
                    rejected_score=_metric_rejected_score,
                    priority=1,
                    direction=direction,
                )
            )

    return heapq.merge(*candidates, key=lambda item: item[0])


def _normalize_substantive_patch(patch_diff: str) -> str | None:
    """Return a canonical normalized form for a substantive unified diff, else ``None``.

    Drops volatile git ``index`` blob-hash lines, normalizes line endings,
    strips tab-delimited header timestamps and trailing hunk context headings,
    trims outer blank lines per file section, and sorts file sections so two
    attempts that emit the same substantive code change under the same
    ``(problem_id, base_sha)`` map to the same equivalence key even when tool
    output or diff metadata varies.
    """
    if not _is_substantive_patch_diff(patch_diff):
        return None
    normalized = patch_diff.replace("\r\n", "\n").replace("\r", "\n")
    sections: list[list[str]] = []
    current: list[str] = []
    for line in normalized.split("\n"):
        if line.startswith("diff --git "):
            if current:
                sections.append(current)
            current = [line.rstrip()]
            continue
        if line.startswith("index ") and ".." in line:
            continue
        if (line.startswith("--- ") or line.startswith("+++ ")) and "\t" in line:
            line = line.split("\t", 1)[0].rstrip()
        elif line.startswith("@@ "):
            close = line.find(" @@", 3)
            if close >= 0:
                line = line[: close + 3]
        current.append(line)
    if current:
        sections.append(current)

    canonical_sections: list[str] = []
    for sec in sections:
        body = "\n".join(sec).strip("\n")
        if body.strip():
            canonical_sections.append(body)
    if not canonical_sections:
        return None
    canonical_sections.sort()
    return "\n".join(canonical_sections)


def _merge_duplicate_lineage(kept: _ParsedTrace, duplicate: _ParsedTrace) -> _ParsedTrace:
    """Return ``kept`` carrying the lineage of both copies, independent of input order."""
    merged = kept.witness_meta.copy()
    _merge_metadata(merged, duplicate.witness_meta, _PROVENANCE_KEYS)
    kept = replace(
        kept,
        witness_meta=merged,
        evidence_level=min(kept.evidence_level, duplicate.evidence_level),
        key_check=weakest_key_check((kept.key_check, duplicate.key_check)),
    )
    if not duplicate.has_lineage:
        return kept
    parents = {p for p in (kept.parent_attempt_id, duplicate.parent_attempt_id) if p is not None}
    roots = {r for r in (kept.root_attempt_id, duplicate.root_attempt_id) if r is not None}
    ancestors = {*kept.lineage_attempt_ids, *duplicate.lineage_attempt_ids, *parents, *roots}
    return replace(
        kept,
        parent_attempt_id=min(parents, default=None),
        root_attempt_id=min(roots, default=None),
        lineage_attempt_ids=tuple(sorted(ancestors)),
        has_lineage=True,
    )


def _is_unionable_attempt_id(attempt_id: str | None) -> bool:
    """Return True iff ``attempt_id`` is a real non-redacted attempt identifier."""
    return attempt_id is not None and bool(attempt_id.strip()) and "[REDACTED" not in attempt_id


def _compute_split_keys_by_attempt(
    pools: Sequence[Mapping[str, Sequence[_ParsedTrace]]],
    chats: Mapping[str, _Chat],
    all_traces: Sequence[_ParsedTrace],
    excluded: set[str],
) -> dict[str, str]:
    """Group related attempts into transitive, order-independent deterministic split keys.

    Equivalence classes union all four leak surfaces across SFT, DPO, and RLVR:
    1. Shared ``attempt_id``.
    2. Attempt lineage (``parent_attempt_id``, ``root_attempt_id``, and
       ``lineage_attempt_ids``, including ancestors that were not exported or
       dropped from chat replay).
    3. Identical built full chat messages.
    4. Identical normalized substantive ``patch_diff`` within ``(problem_id, base_sha)``.

    Lineage and patches are unioned over ``all_traces`` (every parsed trace, a superset
    of ``pools``), because a rejected trace can still connect two exported families.

    Every connected component is keyed by ``min(eligible_ids_in_class)`` so the
    assignment is strictly transitive and independent of input record order.
    Singleton attempts without parents/ancestors, duplicate chats, or duplicate
    patches keep their exact original ``attempt_id`` split key.
    """
    parent: dict[tuple[str, str], tuple[str, str]] = {}

    def _find(node: tuple[str, str]) -> tuple[str, str]:
        root = node
        while parent.get(root, root) != root:
            root = parent[root]
        while parent.get(node, node) != root:
            nxt = parent[node]
            parent[node] = root
            node = nxt
        return root

    def _union(left: tuple[str, str], right: tuple[str, str]) -> None:
        rl = _find(left)
        rr = _find(right)
        if rl != rr:
            if rl < rr:
                parent[rr] = rl
            else:
                parent[rl] = rr

    candidates: set[str] = set()

    def _register_attempt(aid: str) -> tuple[str, str]:
        node = ("att", aid)
        parent.setdefault(node, node)
        return node

    def _union_lineage(trace: _ParsedTrace) -> tuple[str, str]:
        eligible = trace.attempt_id.strip() not in excluded
        if eligible:
            candidates.add(trace.attempt_id)
        att_node = _register_attempt(trace.attempt_id)
        if not _is_unionable_attempt_id(trace.attempt_id):
            return att_node
        for anc in (trace.parent_attempt_id, trace.root_attempt_id, *trace.lineage_attempt_ids):
            if _is_unionable_attempt_id(anc):
                assert anc is not None
                if eligible:
                    candidates.add(anc)
                anc_node = _register_attempt(anc)
                _union(att_node, anc_node)
        return att_node

    # Include lineage and patch edges from all valid parsed traces (even rejected,
    # unexported or chat-dropped ones) so related families stay connected.
    for trace in all_traces:
        att_node = _union_lineage(trace)
        # Blanked patches cannot be told apart, so group them rather than risk a split leak.
        norm_patch = (
            _REDACTED
            if trace.patch_diff == _REDACTED
            else _normalize_substantive_patch(trace.patch_diff)
        )
        if norm_patch is not None:
            patch_digest = hashlib.sha256(norm_patch.encode("utf-8")).hexdigest()
            patch_key = json.dumps([trace.problem_id, trace.base_sha, patch_digest])
            patch_node = ("patch", patch_key)
            parent.setdefault(patch_node, patch_node)
            _union(att_node, patch_node)

    for pool in pools:
        for traces in pool.values():
            for trace in traces:
                att_node = _register_attempt(trace.attempt_id)
                chat = chats.get(trace.record_id)
                if chat is not None:
                    chat_digest = hashlib.sha256(
                        json.dumps(request_messages(chat), sort_keys=True, allow_nan=False).encode(
                            "utf-8"
                        )
                    ).hexdigest()
                    chat_node = ("chat", chat_digest)
                    parent.setdefault(chat_node, chat_node)
                    _union(att_node, chat_node)

    members_by_root: dict[tuple[str, str], list[str]] = {}
    for aid in candidates:
        # Split keys are exported, so never name a group after a quarantined owner.
        if aid.strip() in excluded:
            continue
        members_by_root.setdefault(_find(("att", aid)), []).append(aid)

    split_key_by_attempt: dict[str, str] = {}
    for members in members_by_root.values():
        canonical = min(members)
        for aid in members:
            split_key_by_attempt[aid] = canonical
    return split_key_by_attempt


def _serialize_jsonl(rows: Sequence[Mapping[str, object]]) -> bytes:
    if not rows:
        return b""
    lines = [json.dumps(row, sort_keys=True, allow_nan=False) for row in rows]
    return ("\n".join(lines) + "\n").encode("utf-8")


def _check_serialized_row(row: Mapping[str, object], extras: Sequence[str]) -> str | None:
    """Verify a serialized row via the shared detector; return a fixed drop reason or None."""
    encoded = json.dumps(row, sort_keys=True, allow_nan=False).encode("utf-8")
    if len(encoded) > DEFAULT_MAX_LINE_BYTES:
        return "line_limit_exceeded"
    parsed = _loads_strict_json(encoded.decode("utf-8"))
    return detect_in_object(parsed, extras)


def _safe_manifest_record_id(record_id: str, extras: Sequence[str]) -> str:
    cleaned = _defensive_redact(record_id, extras)
    return cleaned if detect_credential(cleaned, extras) is None else _REDACTED


def _decode_corpus_row(
    raw: str, lineage: QuarantineLineage, extras: Sequence[str], source: str
) -> tuple[object, dict[str, object] | None]:
    """Keep all marker and ID evidence on otherwise invalid JSON objects.

    Never return a malformed object for training. Duplicate keys and non-finite
    numbers are errors, but must not hide a quarantine on a readable copy.
    """
    error: str | None = None

    def invalid_number(_token: str) -> None:
        nonlocal error
        error = "non-finite JSON constant rejected"

    def strict_float(token: str) -> float:
        nonlocal error
        value = float(token)
        if not math.isfinite(value):
            error = "non-finite JSON float rejected"
        return value

    def pairs(fields: list[tuple[str, object]]) -> dict[str, object]:
        nonlocal error
        obj = dict(fields)
        if len(obj) != len(fields):
            error = "duplicate JSON key rejected"
            values: dict[str, list[object]] = {}
            for key, value in fields:
                values.setdefault(key, []).append(value)
            for key, items in values.items():
                if len(items) > 1:
                    obj[key] = items
        return obj

    parsed: object = json.loads(
        raw, parse_constant=invalid_number, parse_float=strict_float, object_pairs_hook=pairs
    )
    obj = _as_dict(parsed)
    if obj is not None:
        # Even a malformed intermediate can carry the only link to a seed.
        lineage.observe(obj, redact_with=extras, source=source)
        if is_gym_quarantined(obj):
            lineage.note_orphan(obj, source)
            return None, obj
    if error:
        raise ValueError(error)
    return parsed, None


def build_corpus(
    inputs: Path | str | Sequence[Path | str],
    out_dir: Path | str,
    config: BridgeConfig | None = None,
) -> BridgeReport:
    """Build deterministic SFT, DPO, and RLVR task datasets from HarvestedTrace JSONL.

    Strict mode refuses quarantined input like any other invalid row. Otherwise
    exclude and count every marked row and every valid copy of its record or attempt
    and separately count its transitive descendants before resolving directions,
    splits or preferences. Missing ancestry cannot be checked: retained legacy
    rows without lineage are counted in ``records_without_lineage``. Distinct
    referenced ancestors absent from all inputs count as ``unknown_parents``.
    Failed parents are often not exported; use the harvester count to check
    ledger coverage. Chains sharing a fully redacted ID may be dropped together.

    Starting a rebuild invalidates the previous manifest even on preflight failure.
    Publication invalidates the manifest first and writes it last. A process
    killed during deletion can leave stale rows without a manifest. Readers
    must require a complete manifest and verify the file digests before use,
    including before invoking ``distill.py``, which reads SFT files directly.
    """
    cfg = config or BridgeConfig()
    input_paths = [Path(inputs)] if isinstance(inputs, (Path, str)) else [Path(p) for p in inputs]

    target_dir = Path(out_dir)
    _refuse_symlinks_in_path(target_dir)
    if target_dir.exists() and not target_dir.is_dir():
        raise ValueError(f"output directory path exists and is not a directory: {target_dir}")

    output_names = (
        "sft_train.jsonl",
        "sft_val.jsonl",
        "dpo_train.jsonl",
        "dpo_val.jsonl",
        "rlvr_tasks.jsonl",
        "manifest.json",
    )
    output_targets: list[Path] = []
    for name in output_names:
        candidate = target_dir / name
        if candidate.is_symlink():
            raise ValueError(f"refusing symlink output file: {candidate}")
        if candidate.exists() and candidate.is_dir():
            raise ValueError(f"output file path is a directory: {candidate}")
        output_targets.append(candidate)

    # Reject any path collision between input files and output directory/artifacts before reading/writing.
    for input_path in input_paths:
        if _paths_collide(input_path, target_dir):
            raise ValueError(f"input path collides with output directory: {input_path}")
        for out_target in output_targets:
            if _paths_collide(input_path, out_target):
                raise ValueError(
                    f"input path {input_path} collides with output artifact {out_target}"
                )

    # Invalidate manifest first, then all directly trainable files.
    failure: OSError | None = None
    for stale in reversed(output_targets):
        try:
            stale.unlink(missing_ok=True)
        except OSError as exc:
            if failure is None:
                failure = exc
    if failure is not None:
        raise failure

    if not input_paths:
        raise ValueError("at least one input JSONL file is required")
    if len(input_paths) > MAX_INPUT_FILES:
        raise ValueError(f"too many input JSONL files ({len(input_paths)} > {MAX_INPUT_FILES})")
    for input_path in input_paths:
        _refuse_symlinks_in_path(input_path)
    effective_extras = (
        (*cfg.extra_secrets, *load_secrets_from_files(cfg.extra_secrets_files))
        if cfg.extra_secrets_files
        else cfg.extra_secrets
    )

    input_provenance: list[dict[str, object]] = []
    parsed_traces: list[_ParsedTrace] = []
    # Even a non-exportable trace can bridge two families via its patch.
    split_traces: list[_ParsedTrace] = []
    index_by_record_id: dict[str, int] = {}
    lineage = QuarantineLineage()
    blocked_ids: set[str] = set()
    blocked_attempts: set[str] = set()
    valid_copies: dict[str, int] = {}
    quarantined = 0
    quarantined_descendants = 0
    losses: dict[str, int] = {}
    records_read = 0
    total_lines = 0
    skipped_invalid = 0
    duplicates_skipped = 0

    for input_path in input_paths:
        hasher = hashlib.sha256()
        file_bytes = 0
        inspect_max_line = (
            cfg.max_line_bytes if cfg.strict else max(cfg.max_line_bytes, DEFAULT_MAX_LINE_BYTES)
        )
        read_cap = inspect_max_line + 2

        with _open_input_stream_nofollow(input_path, max_bytes=cfg.max_file_bytes) as stream:
            line_no = 0
            while chunk := stream.readline(read_cap):
                file_bytes += len(chunk)
                if file_bytes > cfg.max_file_bytes:
                    raise ValueError(f"file exceeds maximum read size ({cfg.max_file_bytes} bytes)")
                hasher.update(chunk)
                line_no += 1
                total_lines += 1
                raw_line = chunk[:-1] if chunk.endswith(b"\n") else chunk
                oversized = len(raw_line) > cfg.max_line_bytes
                # Enforce physical line-byte limits BEFORE skipping whitespace-only lines.
                # Never decode arbitrarily large lines just to recover an identity.
                if oversized and (
                    cfg.strict or len(raw_line) > DEFAULT_MAX_LINE_BYTES or not raw_line.strip()
                ):
                    raise ValueError(
                        f"{input_path.name}:{line_no}: line exceeds max_line_bytes ({cfg.max_line_bytes})"
                    )
                if total_lines > MAX_TOTAL_RECORDS:
                    raise ValueError(
                        f"corpus exceeds maximum record limit ({MAX_TOTAL_RECORDS} records)"
                    )
                if not raw_line.strip():
                    continue
                records_read += 1
                try:
                    parsed_json, marked = _decode_corpus_row(
                        raw_line.decode("utf-8"),
                        lineage,
                        effective_extras,
                        f"{input_path.name}:{line_no}",
                    )
                    if marked is not None:
                        if cfg.strict:
                            raise ValueError("quarantined Gym record (rights_class or marker)")
                        # Multiple receipts can describe one restricted episode. Match
                        # against the same exported identities as validated traces.
                        for key, blocked in (
                            ("record_id", blocked_ids),
                            ("attempt_id", blocked_attempts),
                        ):
                            raw_id = marked.get(key)
                            for value in _as_list(raw_id) or [raw_id]:
                                if isinstance(value, str) and value.strip():
                                    blocked.add(_defensive_redact(value, effective_extras))
                                    if value != value.strip():
                                        blocked.add(
                                            _defensive_redact(value.strip(), effective_extras)
                                        )
                        quarantined += 1
                        if not oversized:
                            with contextlib.suppress(ValueError, OverflowError, RecursionError):
                                split_traces.append(
                                    _parse_and_validate_record(
                                        marked, extra_secrets=effective_extras, strict=False
                                    )
                                )
                        continue
                    if oversized:
                        skipped_invalid += 1
                        continue
                    trace = _parse_and_validate_record(
                        parsed_json,
                        extra_secrets=effective_extras,
                        strict=cfg.strict,
                        trusted_keys=cfg.trusted_keys,
                    )
                except QuarantineLimitError:
                    raise
                except RecursionError as exc:
                    # No reliable identity remains if the decoder itself ran out of depth.
                    raise ValueError(
                        f"{input_path.name}:{line_no}: JSON nesting depth exceeded"
                    ) from exc
                except UnicodeDecodeError as exc:
                    raise ValueError(f"{input_path.name}:{line_no}: invalid UTF-8") from exc
                except (ValueError, OverflowError) as exc:
                    if cfg.strict:
                        raise ValueError(f"{input_path.name}:{line_no}: {exc}") from exc
                    skipped_invalid += 1
                    continue

                split_traces.append(trace)
                valid_copies[trace.record_id] = valid_copies.get(trace.record_id, 0) + 1
                kept_index = index_by_record_id.get(trace.record_id)
                if kept_index is not None:
                    # An older copy may lack the lineage that a fresh harvest carries.
                    parsed_traces[kept_index] = _merge_duplicate_lineage(
                        parsed_traces[kept_index], trace
                    )
                    duplicates_skipped += 1
                    continue
                index_by_record_id[trace.record_id] = len(parsed_traces)
                parsed_traces.append(trace)

        # Store sanitized basename + digest only; never persist raw host filesystem paths.
        input_provenance.append(
            {
                "filename": _defensive_redact(input_path.name, effective_extras),
                "sha256": hasher.hexdigest(),
                "bytes": file_bytes,
            }
        )

    unknown_parents = len(lineage.children.keys() - lineage.present)
    blocked_attempts.update(lineage.recover_owners())
    inherited: set[str] = set()
    if blocked_ids or blocked_attempts or lineage.uncertain:
        blocked_attempts.update(
            trace.attempt_id.strip() for trace in parsed_traces if trace.record_id in blocked_ids
        )
        inherited = lineage.descendants(blocked_attempts) | lineage.uncertain_descendants()
        retained: list[_ParsedTrace] = []
        for trace in parsed_traces:
            copies = valid_copies[trace.record_id]
            if trace.attempt_id.strip() in blocked_attempts:
                quarantined += copies
            elif trace.attempt_id.strip() in inherited:
                quarantined_descendants += copies
                losses[trace.problem_id] = losses.get(trace.problem_id, 0) + copies
            else:
                retained.append(trace)
                continue
            duplicates_skipped -= copies - 1
        parsed_traces = retained

    # Sort deterministically so downstream order never depends on input file ordering.
    parsed_traces.sort(key=lambda t: (t.problem_id, t.attempt_id, t.record_id))

    # Pass 1: apply direction-independent fail-closed gates BEFORE resolving directions
    # so rejected/corrupt records never influence per-problem direction resolution.
    rejected_vacuous = 0
    rejected_gate = 0
    pre_sft_by_problem: dict[str, list[_ParsedTrace]] = {}
    pre_rlvr_pos_by_problem: dict[str, list[_ParsedTrace]] = {}
    pre_rlvr_neg_by_problem: dict[str, list[_ParsedTrace]] = {}

    for trace in parsed_traces:
        if trace.split == "sft_positive":
            ok, reason = _passes_positive_security_gate(trace, cfg)
            if ok:
                pre_sft_by_problem.setdefault(trace.problem_id, []).append(trace)
            elif reason == "vacuous":
                rejected_vacuous += 1
            else:
                rejected_gate += 1
        elif trace.split == "rlvr_positive":
            ok, reason = _passes_positive_security_gate(trace, cfg)
            if ok:
                pre_rlvr_pos_by_problem.setdefault(trace.problem_id, []).append(trace)
            elif reason == "vacuous":
                rejected_vacuous += 1
            else:
                rejected_gate += 1
        elif trace.split == "rlvr_negative":
            if trace.verdict not in _DISALLOWED_TRAINING_VERDICTS:
                pre_rlvr_neg_by_problem.setdefault(trace.problem_id, []).append(trace)
            else:
                rejected_gate += 1

    # Pass 2: resolve authoritative direction per problem strictly from eligible records.
    positive_problems = sorted(set(pre_sft_by_problem) | set(pre_rlvr_pos_by_problem))
    directions: dict[str, DirectionKind] = {}
    qualified_sft: list[_ParsedTrace] = []
    verified_positives_by_problem: dict[str, list[_ParsedTrace]] = {}
    sft_by_problem: dict[str, list[_ParsedTrace]] = {}
    rejected_pool_by_problem: dict[str, list[_ParsedTrace]] = {}

    for pid in positive_problems:
        sft_cands = pre_sft_by_problem.get(pid, [])
        pos_cands = pre_rlvr_pos_by_problem.get(pid, [])
        neg_cands = pre_rlvr_neg_by_problem.get(pid, [])
        direction = _resolve_problem_direction(
            pid,
            [*sft_cands, *pos_cands, *neg_cands],
            configured_direction=cfg.direction,
            strict=cfg.strict,
        )
        if direction is None:
            rejected_gate += len(sft_cands) + len(pos_cands)
            continue
        directions[pid] = direction

        for trace in sft_cands:
            resolved_trace = _apply_resolved_direction(trace, direction=direction)
            if resolved_trace is None or not _qualifies_for_sft_threshold(resolved_trace, cfg):
                rejected_gate += 1
                continue
            qualified_sft.append(resolved_trace)
            sft_by_problem.setdefault(pid, []).append(resolved_trace)
            verified_positives_by_problem.setdefault(pid, []).append(resolved_trace)

        for trace in pos_cands:
            resolved_trace = _apply_resolved_direction(trace, direction=direction)
            if resolved_trace is None:
                rejected_gate += 1
                continue
            verified_positives_by_problem.setdefault(pid, []).append(resolved_trace)
            rejected_pool_by_problem.setdefault(pid, []).append(resolved_trace)

        witnessed = [t for t in neg_cands if _is_witnessed(t.metric, t.medians, direction)]
        rejected_gate += len(neg_cands) - len(witnessed)
        if witnessed:
            rejected_pool_by_problem.setdefault(pid, []).extend(witnessed)

    sft_train_rows: list[dict[str, object]] = []
    sft_val_rows: list[dict[str, object]] = []
    counts_by_problem: dict[str, dict[str, int]] = {}
    counts_by_model: dict[str, int] = {}

    def _bump_problem(pid: str, key: str) -> None:
        bucket = counts_by_problem.setdefault(
            pid,
            {
                "sft_train": 0,
                "sft_val": 0,
                "dpo_train": 0,
                "dpo_val": 0,
                "rlvr_tasks": 0,
            },
        )
        bucket[key] += 1

    chats: dict[str, _Chat] = {}
    inventories: dict[str, _Chat] = {}
    reasons: dict[str, int] = {}
    fallbacks = missing_base = 0
    invalid_chats: dict[str, int] = {}
    context_mismatches = 0
    no_decision = 0
    duplicate_decisions = 0
    dropped_unsafe_rows: list[dict[str, str]] = []
    unsafe_row_drops_by_reason: dict[str, int] = {}

    def _record_unsafe_drop(artifact: str, record_id: str, reason: str) -> None:
        dropped_unsafe_rows.append(
            {
                "artifact": artifact,
                "record_id": _safe_manifest_record_id(record_id, effective_extras),
                "reason": reason,
            }
        )
        unsafe_row_drops_by_reason[reason] = unsafe_row_drops_by_reason.get(reason, 0) + 1

    for pool in (sft_by_problem, rejected_pool_by_problem):
        for traces in pool.values():
            for candidate in traces:
                try:
                    chat, schemas, unknown = _build_sft_messages(candidate, effective_extras)
                    chats[candidate.record_id] = chat
                    inventories[candidate.record_id] = schemas
                    fallbacks += int(unknown)
                except (ValueError, RecursionError, OverflowError) as exc:
                    reason = str(exc) if isinstance(exc, _Drop) else "invalid_or_incomplete"
                    reasons[reason] = reasons.get(reason, 0) + 1
                    # Count only fixed labels. Parser errors can contain private input.
                    label = candidate.split
                    invalid_chats[label] = invalid_chats.get(label, 0) + 1

    split_key_by_attempt = _compute_split_keys_by_attempt(
        (sft_by_problem, rejected_pool_by_problem),
        chats,
        all_traces=split_traces,
        excluded=blocked_attempts | inherited,
    )
    records_without_lineage = sum(1 for t in parsed_traces if not t.has_lineage)

    def _trace_split(trace: _ParsedTrace) -> DatasetSplit:
        return assign_dataset_split(
            trace.problem_id,
            split_key_by_attempt.get(trace.attempt_id, trace.attempt_id),
            val_ratio=cfg.val_ratio,
        )

    exported_train_families: set[str] = set()
    exported_val_families: set[str] = set()

    for trace in qualified_sft:
        messages = chats.get(trace.record_id)
        if not messages:
            continue
        split_key = split_key_by_attempt.get(trace.attempt_id, trace.attempt_id)
        sft_row: dict[str, object] = {
            "messages": messages,
            "tools": inventories[trace.record_id],
            "metadata": {
                "record_id": trace.record_id,
                "problem_id": trace.problem_id,
                "attempt_id": trace.attempt_id,
                "parent_attempt_id": trace.parent_attempt_id,
                "root_attempt_id": trace.root_attempt_id,
                "split_key": split_key,
                "receipt_id": trace.receipt_id,
                "run_id": trace.run_id,
                "base_sha": trace.base_sha,
                "metric": trace.metric,
                "baseline_metric": trace.baseline_metric,
                "improvement_ratio": trace.improvement_ratio,
                "delta_pct": trace.delta_pct,
                "evidence_level": trace.evidence_level,
                "witness_key_check": trace.key_check,
                "replicates": trace.replicates,
                "model_id": trace.model_id,
                **{
                    key: value
                    for key in _PROVENANCE_KEYS
                    if isinstance(value := trace.witness_meta.get(key), str) and value.strip()
                },
            },
        }
        split_name = _trace_split(trace)
        artifact_name = "sft_val.jsonl" if split_name == "val" else "sft_train.jsonl"
        row_drop_reason = _check_serialized_row(sft_row, effective_extras)
        if row_drop_reason is not None:
            _record_unsafe_drop(artifact_name, trace.record_id, row_drop_reason)
            continue
        if split_name == "val":
            sft_val_rows.append(sft_row)
            exported_val_families.add(split_key)
            _bump_problem(trace.problem_id, "sft_val")
        else:
            sft_train_rows.append(sft_row)
            exported_train_families.add(split_key)
            _bump_problem(trace.problem_id, "sft_train")
        concrete = trace.witness_meta.get("served_model") or trace.witness_meta.get(
            "provider_model"
        )
        model_key = (
            concrete
            if isinstance(concrete, str) and concrete.strip()
            else trace.model_id or "unknown"
        )
        counts_by_model[model_key] = counts_by_model.get(model_key, 0) + 1

    dpo_train_rows: list[dict[str, object]] = []
    dpo_val_rows: list[dict[str, object]] = []

    for problem_id in sorted(sft_by_problem) if cfg.include_dpo else ():
        chosen_list = sft_by_problem[problem_id]
        rejected_list = rejected_pool_by_problem.get(problem_id, [])
        if not rejected_list:
            continue
        direction = directions[problem_id]

        # Partition BOTH chosen and rejected attempts BEFORE pairing so the same
        # attempt_id can never leak across train and val in either SFT or DPO.
        chosen_train: list[_ParsedTrace] = []
        chosen_val: list[_ParsedTrace] = []
        for c in chosen_list:
            if c.record_id not in chats:
                continue
            if _trace_split(c) == "val":
                chosen_val.append(c)
            else:
                chosen_train.append(c)

        rejected_train: list[_ParsedTrace] = []
        rejected_val: list[_ParsedTrace] = []
        for r in rejected_list:
            if r.record_id not in chats:
                continue
            if _trace_split(r) == "val":
                rejected_val.append(r)
            else:
                rejected_train.append(r)

        # Partition before ranking so incompatible seeds cannot exhaust top-k.
        def compatible_pairs(
            left: list[_ParsedTrace], right: list[_ParsedTrace], resolved: DirectionKind
        ) -> Iterator[_DpoCandidate]:
            nonlocal context_mismatches, missing_base
            groups: dict[tuple[str | None, str], tuple[list[_ParsedTrace], list[_ParsedTrace]]] = {}
            for side, bucket in enumerate((left, right)):
                for item in bucket:
                    if not item.base_sha or not item.base_sha.strip():
                        missing_base += 1
                        continue
                    context = json.dumps(
                        [chats[item.record_id][:2], inventories[item.record_id]], sort_keys=True
                    )
                    groups.setdefault((item.base_sha, context), ([], []))[side].append(item)
            context_mismatches += sum(len(a) for a, _ in groups.values()) * sum(
                len(b) for _, b in groups.values()
            )
            pairs: list[Iterator[_DpoCandidate]] = []
            for good, bad in groups.values():
                context_mismatches -= len(good) * len(bad)
                pairs.append(_select_top_dpo_pairs_for_bucket(good, bad, direction=resolved))
            return heapq.merge(*pairs, key=lambda item: item[0])

        train_pairs = compatible_pairs(chosen_train, rejected_train, direction)
        val_pairs = compatible_pairs(chosen_val, rejected_val, direction)

        seen_decisions: set[str] = set()
        for _, chosen, rejected, margin in heapq.merge(
            train_pairs, val_pairs, key=lambda item: item[0]
        ):
            split_name = _trace_split(chosen)
            # TRL conversational DPO: compare the first divergent decision under
            # identical history. Never optimize likelihood of environment output.
            win, loss = chats[chosen.record_id], chats[rejected.record_id]
            # Trace metadata is never part of the policy's decision context.
            left, right = request_messages(win), request_messages(loss)
            idx = next(
                (i for i, (a, b) in enumerate(zip(left, right, strict=False)) if a != b), None
            )
            if idx is None or win[idx]["role"] != "assistant" or loss[idx]["role"] != "assistant":
                no_decision += 1
                continue
            # Distinct rollouts can collapse to the same decision. Keep only
            # the highest-ranked occurrence, including across splits.
            decision = json.dumps([left[:idx], left[idx], right[idx]], sort_keys=True)
            if decision in seen_decisions:
                duplicate_decisions += 1
                continue
            dpo_row: dict[str, object] = {
                "prompt": left[:idx],
                "chosen": [win[idx]],
                "rejected": [loss[idx]],
                "problem_id": problem_id,
                "chosen_record_id": chosen.record_id,
                "rejected_record_id": rejected.record_id,
                "chosen_witness_key_check": chosen.key_check,
                "rejected_witness_key_check": rejected.key_check,
                "margin": margin,
            }
            dpo_artifact = "dpo_val.jsonl" if split_name == "val" else "dpo_train.jsonl"
            dpo_drop_reason = _check_serialized_row(dpo_row, effective_extras)
            if dpo_drop_reason is not None:
                _record_unsafe_drop(
                    dpo_artifact, f"{chosen.record_id}:{rejected.record_id}", dpo_drop_reason
                )
                continue
            seen_decisions.add(decision)
            chosen_key = split_key_by_attempt.get(chosen.attempt_id, chosen.attempt_id)
            rejected_key = split_key_by_attempt.get(rejected.attempt_id, rejected.attempt_id)
            if split_name == "val":
                dpo_val_rows.append(dpo_row)
                exported_val_families.update((chosen_key, rejected_key))
                _bump_problem(problem_id, "dpo_val")
            else:
                dpo_train_rows.append(dpo_row)
                exported_train_families.update((chosen_key, rejected_key))
                _bump_problem(problem_id, "dpo_train")
            if len(seen_decisions) >= cfg.max_pairs_per_problem:
                break

    rlvr_task_rows: list[dict[str, object]] = []
    for problem_id in sorted(verified_positives_by_problem):
        all_positives = verified_positives_by_problem[problem_id]
        train_positives = [t for t in all_positives if _trace_split(t) == "train"]
        if train_positives:
            positives = train_positives
            rlvr_split: DatasetSplit = "train"
        else:
            positives = all_positives
            rlvr_split = "val"
        direction = directions[problem_id]
        with_metric = [t for t in positives if t.metric is not None]
        best_trace: _ParsedTrace
        if with_metric:
            if direction == MetricDirection.MAXIMIZE.value:
                best_trace = max(
                    with_metric,
                    key=lambda t: (cast(float, t.metric), t.replicates, t.record_id),
                )
            else:
                best_trace = min(
                    with_metric,
                    key=lambda t: (cast(float, t.metric), -t.replicates, t.record_id),
                )
        else:
            best_trace = positives[0]

        baseline_metric = best_trace.baseline_metric
        if baseline_metric is None:
            for item in positives:
                if item.baseline_metric is not None:
                    baseline_metric = item.baseline_metric
                    break

        base_sha = best_trace.base_sha
        if base_sha is None:
            for item in positives:
                if item.base_sha is not None:
                    base_sha = item.base_sha
                    break

        task_prompt = _defensive_redact(
            _build_task_prompt(
                problem_id=problem_id,
                base_sha=base_sha,
                baseline_metric=baseline_metric,
                direction=direction,
            ),
            effective_extras,
        )
        best_split_key = split_key_by_attempt.get(best_trace.attempt_id, best_trace.attempt_id)
        rlvr_row: dict[str, object] = {
            "schema_version": BRIDGE_SCHEMA_VERSION,
            "task_id": problem_id,
            "problem_id": problem_id,
            "split": rlvr_split,
            "system_prompt": _SYSTEM_PROMPT,
            "prompt": task_prompt,
            "base_sha": base_sha,
            "direction": direction,
            "baseline_metric": baseline_metric,
            "best_metric": best_trace.metric,
            "best_improvement_ratio": best_trace.improvement_ratio,
            "best_record_id": best_trace.record_id,
            "best_witness_key_check": best_trace.key_check,
            "best_split_key": best_split_key,
            "positive_count": len(positives),
        }
        rlvr_drop_reason = _check_serialized_row(rlvr_row, effective_extras)
        if rlvr_drop_reason is not None:
            _record_unsafe_drop("rlvr_tasks.jsonl", best_trace.record_id, rlvr_drop_reason)
            continue
        rlvr_task_rows.append(rlvr_row)
        _bump_problem(problem_id, "rlvr_tasks")

    key_checks = Counter[KeyCheck](
        trace.key_check for traces in verified_positives_by_problem.values() for trace in traces
    )

    validation_split_status: Literal["ok", "no_validation_split"]
    validation_split_reason: str | None
    if len(sft_val_rows) > 0 or len(dpo_val_rows) > 0:
        validation_split_status = "ok"
        validation_split_reason = None
    else:
        validation_split_status = "no_validation_split"
        if cfg.val_ratio == 0.0:
            validation_split_reason = (
                "no validation split: val_ratio is 0.0 (validation split disabled)"
            )
        elif len(sft_train_rows) == 0 and len(dpo_train_rows) == 0:
            validation_split_reason = (
                "no validation split: no eligible SFT or DPO rows were exported"
            )
        elif len(exported_train_families) == 1:
            validation_split_reason = (
                f"no validation split: all {len(sft_train_rows)} exported SFT rows belong to 1 "
                "equivalence family (lineage/patch/chat); families are never broken to fill val"
            )
        else:
            validation_split_reason = (
                f"no validation split: all {len(exported_train_families)} equivalence families "
                f"(lineage/patch/chat) hashed to train under val_ratio={cfg.val_ratio}; "
                "families are never broken to fill val"
            )

    target_dir.mkdir(parents=True, exist_ok=True)
    _refuse_symlinks_in_path(target_dir)

    artifacts: dict[str, tuple[bytes, int]] = {
        "sft_train.jsonl": (_serialize_jsonl(sft_train_rows), len(sft_train_rows)),
        "sft_val.jsonl": (_serialize_jsonl(sft_val_rows), len(sft_val_rows)),
        "dpo_train.jsonl": (_serialize_jsonl(dpo_train_rows), len(dpo_train_rows)),
        "dpo_val.jsonl": (_serialize_jsonl(dpo_val_rows), len(dpo_val_rows)),
        "rlvr_tasks.jsonl": (_serialize_jsonl(rlvr_task_rows), len(rlvr_task_rows)),
    }

    output_provenance: dict[str, dict[str, object]] = {
        filename: {
            "sha256": hashlib.sha256(payload).hexdigest(),
            "bytes": len(payload),
            "records": record_count,
        }
        for filename, (payload, record_count) in artifacts.items()
    }

    manifest_payload: dict[str, object] = {
        **key_check_summary(key_checks),
        "schema_version": BRIDGE_SCHEMA_VERSION,
        "inputs": input_provenance,
        "outputs": output_provenance,
        "dropped_unsafe_rows": dropped_unsafe_rows,
        "validation_split": {
            "status": validation_split_status,
            "reason": validation_split_reason,
            "val_ratio": cfg.val_ratio,
            "train_families": len(exported_train_families),
            "val_families": len(exported_val_families),
            "records_without_lineage": records_without_lineage,
        },
        "counts": {
            "records_read": records_read,
            "records_valid": len(parsed_traces),
            "records_without_lineage": records_without_lineage,
            "invalid_or_incomplete_chats": sum(invalid_chats.values()),
            "chat_drops_by_source_split": invalid_chats,
            "chat_drops_by_reason": reasons,
            "dropped_unsafe_rows": len(dropped_unsafe_rows),
            "unsafe_row_drops_by_reason": dict(sorted(unsafe_row_drops_by_reason.items())),
            "tool_schema_fallbacks": fallbacks,
            "dpo_missing_base": missing_base,
            "dpo_context_mismatches": context_mismatches,
            "dpo_no_common_decision": no_decision,
            "dpo_duplicate_decisions": duplicate_decisions,
            "skipped_invalid": skipped_invalid,
            "quarantined": quarantined,
            "quarantined_descendants": quarantined_descendants,
            "unknown_parents": unknown_parents,
            "quarantined_descendants_by_problem": dict(sorted(losses.items())),
            "duplicates_skipped": duplicates_skipped,
            "rejected_vacuous": rejected_vacuous,
            "rejected_gate": rejected_gate,
            "splits": {
                "sft_train": len(sft_train_rows),
                "sft_val": len(sft_val_rows),
                "dpo_train": len(dpo_train_rows),
                "dpo_val": len(dpo_val_rows),
                "rlvr_tasks": len(rlvr_task_rows),
            },
            "by_problem": {pid: dict(counts) for pid, counts in sorted(counts_by_problem.items())},
            "by_model": dict(sorted(counts_by_model.items())),
        },
        "config": cfg.to_manifest_dict(),
    }
    manifest_bytes = (
        json.dumps(manifest_payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")

    # Final pre-publication verification over exact bytes of all 6 artifacts
    # (including manifest.json) before writing a single file.
    for payload, _ in artifacts.values():
        for line in payload.split(b"\n"):
            if not line:
                continue
            if len(line) > DEFAULT_MAX_LINE_BYTES:
                raise ValueError("training record exceeds line limit")
            row = _loads_strict_json(line.decode("utf-8"))
            if _unsafe_artifact(row, effective_extras):
                raise ValueError("unsafe serialized training artifact")
    parsed_manifest = _loads_strict_json(manifest_bytes.decode("utf-8"))
    if _unsafe_artifact(parsed_manifest, effective_extras):
        raise ValueError("unsafe serialized training artifact")

    for filename, (payload, _) in artifacts.items():
        _atomic_write_bytes(target_dir / filename, payload)
    manifest_path = target_dir / "manifest.json"
    manifest_sha = _atomic_write_bytes(manifest_path, manifest_bytes)

    return BridgeReport(
        records_read=records_read,
        records_valid=len(parsed_traces),
        skipped_invalid=skipped_invalid,
        quarantined=quarantined,
        quarantined_descendants=quarantined_descendants,
        unknown_parents=unknown_parents,
        quarantined_descendants_by_problem=dict(sorted(losses.items())),
        duplicates_skipped=duplicates_skipped,
        rejected_vacuous=rejected_vacuous,
        rejected_gate=rejected_gate,
        sft_train_count=len(sft_train_rows),
        sft_val_count=len(sft_val_rows),
        dpo_train_count=len(dpo_train_rows),
        dpo_val_count=len(dpo_val_rows),
        rlvr_tasks_count=len(rlvr_task_rows),
        counts_by_problem=counts_by_problem,
        counts_by_model=counts_by_model,
        manifest_path=str(manifest_path),
        manifest_sha256=manifest_sha,
        chat_drops_by_reason=reasons,
        chat_drops_by_source_split=invalid_chats,
        tool_schema_fallbacks=fallbacks,
        dpo_missing_base=missing_base,
        dpo_context_mismatches=context_mismatches,
        dpo_no_common_decision=no_decision,
        dpo_duplicate_decisions=duplicate_decisions,
        dropped_unsafe_rows=len(dropped_unsafe_rows),
        unsafe_row_drops_by_reason=dict(sorted(unsafe_row_drops_by_reason.items())),
        validation_split_status=validation_split_status,
        validation_split_reason=validation_split_reason,
        split_families_train=len(exported_train_families),
        split_families_val=len(exported_val_families),
        records_without_lineage=records_without_lineage,
        witness_key_checks={check: key_checks[check] for check in KEY_CHECKS},
    )


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for ``python3 -m swarmlab.rlvr.corpus_bridge``."""
    parser = argparse.ArgumentParser(
        prog="swarmlab.rlvr.corpus_bridge",
        description=(
            "Convert HarvestedTrace JSONL files into deterministic SFT, DPO, and RLVR task "
            "datasets with provenance manifest. Stored receipts are checked again."
        ),
    )
    parser.add_argument(
        "--in",
        dest="inputs",
        action="append",
        required=True,
        help="Input HarvestedTrace JSONL file path (repeatable).",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        help="Destination directory for SFT, DPO, RLVR task files, and manifest.json.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=DEFAULT_VAL_RATIO,
        help="Deterministic validation split ratio in [0.0, 0.5] (default: 0.1).",
    )
    parser.add_argument(
        "--min-replicates",
        type=int,
        default=DEFAULT_MIN_REPLICATES,
        help="Minimum witness replicates required for SFT / DPO chosen records (default: 3).",
    )
    parser.add_argument(
        "--min-evidence-level",
        type=int,
        default=DEFAULT_MIN_EVIDENCE_LEVEL,
        help="Minimum EvidenceLevel (0-4) required for SFT / DPO chosen records (default: 2).",
    )
    parser.add_argument(
        "--min-improvement-ratio",
        type=float,
        default=DEFAULT_NOISE_FLOOR_RATIO,
        help="Minimum relative improvement ratio required for SFT / DPO chosen records (default: 0.005).",
    )
    parser.add_argument(
        "--include-dpo",
        action="store_true",
        help="Enable experimental DPO decision pairs (off by default).",
    )
    parser.add_argument(
        "--max-pairs-per-problem",
        type=int,
        default=DEFAULT_MAX_PAIRS_PER_PROBLEM,
        help="Maximum DPO preference pairs emitted per problem_id (default: 64).",
    )
    parser.add_argument(
        "--direction",
        choices=sorted(_VALID_DIRECTIONS),
        default=None,
        help="Authoritative optimization direction override ('minimize' or 'maximize').",
    )
    parser.add_argument(
        "--extra-secret",
        action="append",
        default=[],
        dest="extra_secrets",
        help="Additional literal secret string to redact defensively (repeatable).",
    )
    parser.add_argument(
        "--secrets-file",
        action="append",
        default=[],
        dest="extra_secrets_files",
        help="Path to a file of exact-match secrets (one per line) to redact (repeatable).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail closed on any malformed or schema-invalid input line instead of skipping.",
    )
    parser.add_argument(
        "--witness-pubkey",
        action="append",
        default=[],
        metavar="HEX",
        help="Trusted Witness key, 64 lowercase hex (repeatable). Positive records must then be "
        "signed by one of them. Without it: " + KEY_CHECK_NOTES["unpinned"],
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for building SFT/DPO/RLVR datasets from harvested traces."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        config = BridgeConfig(
            val_ratio=cast(float, args.val_ratio),
            min_replicates=cast(int, args.min_replicates),
            min_evidence_level=cast(int, args.min_evidence_level),
            min_improvement_ratio=cast(float, args.min_improvement_ratio),
            include_dpo=args.include_dpo,
            max_pairs_per_problem=cast(int, args.max_pairs_per_problem),
            direction=cast(DirectionKind | None, args.direction),
            strict=bool(args.strict),
            extra_secrets=tuple(cast(list[str], args.extra_secrets)),
            extra_secrets_files=tuple(cast(list[str], args.extra_secrets_files)),
            trusted_keys=tuple(cast(list[str], args.witness_pubkey)),
        )
        report = build_corpus(
            inputs=cast(list[str], args.inputs),
            out_dir=cast(str, args.out_dir),
            config=config,
        )
    except (ValueError, OSError, OverflowError, RecursionError) as exc:
        parser.error(str(exc))
    if (
        config.val_ratio > 0.0
        and report.validation_split_status == "no_validation_split"
        and report.validation_split_reason
    ):
        sys.stderr.write(f"corpus_bridge: {report.validation_split_reason}\n")
    sys.stdout.write(json.dumps(report.to_dict(), sort_keys=True, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
