"""Canonical JSON serialization and content-addressed identifiers.

Every identifier in the ledger is the SHA-256 of a canonical JSON document:

- keys sorted (``sort_keys=True``)
- compact separators (``","`` and ``":"``)
- UTF-8 encoding with non-ASCII characters emitted verbatim
- timezone-aware datetimes rendered as ISO-8601 in UTC
- tuples rendered as JSON arrays, enums rendered as their values
- non-finite floats (NaN, +inf, -inf) and naive datetimes rejected
- negative zero (``-0.0``) normalized to ``0.0``, so metrics that compare
  equal also hash identically

Each identifier payload carries a ``kind`` field for domain separation, so an
attempt payload can never collide with a receipt or trajectory payload.

This module is pure: no subprocesses, no network I/O, no filesystem access.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from datetime import UTC, datetime
from enum import Enum

from pydantic import BaseModel

from swarmlab.contracts.models import Verdict

__all__ = [
    "CanonicalizationError",
    "canonical_json",
    "canonical_json_bytes",
    "canonical_sha256",
    "compute_attempt_id",
    "compute_receipt_id",
    "compute_trajectory_id",
    "normalize_for_hashing",
    "sha256_text",
]

type JsonValue = bool | int | float | str | list[JsonValue] | dict[str, JsonValue] | None


class CanonicalizationError(ValueError):
    """Raised when a value cannot be rendered as canonical JSON."""


def _format_datetime(value: datetime) -> str:
    if value.tzinfo is None or value.utcoffset() is None:
        raise CanonicalizationError("naive datetimes are not allowed; attach a timezone")
    return value.astimezone(UTC).isoformat()


def normalize_for_hashing(obj: object) -> JsonValue:
    """Convert ``obj`` into plain JSON-compatible values in canonical form."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, Enum):
        return normalize_for_hashing(obj.value)
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise CanonicalizationError("non-finite floats are not allowed in canonical JSON")
        if obj == 0.0:
            # -0.0 == 0.0 as a metric, so both must share one canonical form.
            return 0.0
        return float(obj)
    if isinstance(obj, str):
        return str(obj)
    if isinstance(obj, datetime):
        return _format_datetime(obj)
    if isinstance(obj, BaseModel):
        return normalize_for_hashing(obj.model_dump(mode="python"))
    if isinstance(obj, Mapping):
        out: dict[str, JsonValue] = {}
        items: Mapping[object, object] = obj  # pyright: ignore[reportUnknownVariableType]
        for key, value in items.items():
            if not isinstance(key, str):
                raise CanonicalizationError(
                    f"mapping keys must be strings, got {type(key).__name__}"
                )
            out[key] = normalize_for_hashing(value)
        return out
    if isinstance(obj, list | tuple):
        seq: list[object] | tuple[object, ...] = obj  # pyright: ignore[reportUnknownVariableType]
        return [normalize_for_hashing(item) for item in seq]
    raise CanonicalizationError(f"unsupported type for canonical JSON: {type(obj).__name__}")


def canonical_json(obj: object) -> str:
    """Render ``obj`` as deterministic canonical JSON text."""
    return json.dumps(
        normalize_for_hashing(obj),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def canonical_json_bytes(obj: object) -> bytes:
    """Render ``obj`` as UTF-8 encoded canonical JSON bytes."""
    return canonical_json(obj).encode("utf-8")


def canonical_sha256(obj: object) -> str:
    """Return the lowercase hex SHA-256 digest of the canonical JSON of ``obj``."""
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def sha256_text(text: str) -> str:
    """Return the lowercase hex SHA-256 digest of ``text`` encoded as UTF-8."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_attempt_id(
    problem_id: str,
    parent_attempt_id: str | None,
    base_sha: str,
    contributor_id: str,
    hypothesis: str,
    patch_diff: str,
) -> str:
    """Content-addressed identifier for an :class:`Attempt`."""
    return canonical_sha256(
        {
            "kind": "swarmlab.attempt.v1",
            "problem_id": problem_id,
            "parent_attempt_id": parent_attempt_id,
            "base_sha": base_sha,
            "contributor_id": contributor_id,
            "hypothesis": hypothesis,
            "patch_diff_sha256": sha256_text(patch_diff),
        }
    )


def compute_receipt_id(
    attempt_id: str,
    verdict: Verdict | str,
    metric_value: float | None,
    stdout_sha256: str,
    stderr_sha256: str,
    environment_digest: str,
    replayed_from_base_sha: str,
) -> str:
    """Content-addressed identifier for a :class:`VerificationReceipt`."""
    return canonical_sha256(
        {
            "kind": "swarmlab.receipt.v1",
            "attempt_id": attempt_id,
            "verdict": Verdict(verdict).value,
            "metric_value": metric_value,
            "stdout_sha256": stdout_sha256,
            "stderr_sha256": stderr_sha256,
            "environment_digest": environment_digest,
            "replayed_from_base_sha": replayed_from_base_sha,
        }
    )


def compute_trajectory_id(
    attempt_id: str,
    prompt_sha256: str,
    patch_diff: str,
    verdict: Verdict | str,
) -> str:
    """Content-addressed identifier for a :class:`TrajectoryRecord`."""
    return canonical_sha256(
        {
            "kind": "swarmlab.trajectory.v1",
            "attempt_id": attempt_id,
            "prompt_sha256": prompt_sha256,
            "patch_diff_sha256": sha256_text(patch_diff),
            "verdict": Verdict(verdict).value,
        }
    )
