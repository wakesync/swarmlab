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

Each identifier is ``sha256(domain || 0x00 || canonical_json(content))`` where
``domain`` is ``swarmlab:attempt:v1``, ``swarmlab:receipt:v1``, or
``swarmlab:trajectory:v1``, so an attempt payload can never collide with a
receipt or trajectory payload. ``content`` is the full record minus its own
identifier and observational metadata (see ``*_ID_EXCLUDED_FIELDS``). This is
the single canonical definition used by the ledger, the Witness, and the
harness.

This module is pure: no subprocesses, no network I/O, no filesystem access.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from datetime import UTC, datetime
from enum import Enum
from typing import cast

from pydantic import BaseModel

from swarmlab.contracts.models import Attempt, TrajectoryRecord, VerificationReceipt

__all__ = [
    "ATTEMPT_ID_DOMAIN",
    "ATTEMPT_ID_EXCLUDED_FIELDS",
    "RECEIPT_ID_DOMAIN",
    "RECEIPT_ID_EXCLUDED_FIELDS",
    "TRAJECTORY_ID_DOMAIN",
    "TRAJECTORY_ID_EXCLUDED_FIELDS",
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
        items = cast("Mapping[object, object]", obj)
        for key, value in items.items():
            if not isinstance(key, str):
                raise CanonicalizationError(
                    f"mapping keys must be strings, got {type(key).__name__}"
                )
            out[key] = normalize_for_hashing(value)
        return out
    if isinstance(obj, list | tuple):
        seq = cast("list[object] | tuple[object, ...]", obj)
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


ATTEMPT_ID_DOMAIN = "swarmlab:attempt:v1"
RECEIPT_ID_DOMAIN = "swarmlab:receipt:v1"
TRAJECTORY_ID_DOMAIN = "swarmlab:trajectory:v1"

# Observational metadata excluded from each content identifier. Everything else
# on the record (security, sandbox, execution, and training evidence) is hashed,
# so a new field added to a model is covered by default and editing any hashed
# field breaks the identifier.
# ``Attempt.created_at`` is deliberately hashed: each submission is a distinct
# event, so re-submitting an identical patch yields a new attempt (which earns
# zero frontier credit) instead of colliding with the earlier record.
ATTEMPT_ID_EXCLUDED_FIELDS: frozenset[str] = frozenset({"attempt_id"})
RECEIPT_ID_EXCLUDED_FIELDS: frozenset[str] = frozenset(
    {"receipt_id", "verified_at", "duration_seconds", "host_telemetry"}
)
TRAJECTORY_ID_EXCLUDED_FIELDS: frozenset[str] = frozenset({"trajectory_id", "recorded_at"})


def _content_id(domain: str, record: BaseModel, excluded: frozenset[str]) -> str:
    content = record.model_dump(mode="python", exclude=set(excluded))
    return hashlib.sha256(
        domain.encode("utf-8") + b"\0" + canonical_json_bytes(content)
    ).hexdigest()


def compute_attempt_id(attempt: Attempt) -> str:
    """Content-addressed identifier for an :class:`Attempt`.

    Hashes every field except ``attempt_id`` itself (including ``model``,
    ``changed_paths``, ``metadata``, and ``created_at``) under the
    ``swarmlab:attempt:v1`` domain.
    """
    return _content_id(ATTEMPT_ID_DOMAIN, attempt, ATTEMPT_ID_EXCLUDED_FIELDS)


def compute_receipt_id(receipt: VerificationReceipt) -> str:
    """Content-addressed identifier for a :class:`VerificationReceipt`.

    Hashes every security, sandbox, and execution evidence field (verdict,
    metrics, ``evidence_level``, ``sandbox_kind``, ``security_acceptance``,
    ``allow_unsandboxed_reason``, output digests, ``environment_digest``,
    ``replayed_from_base_sha``, ``failure_reason``, and the attempt/problem
    binding) under the ``swarmlab:receipt:v1`` domain. Only the observational
    metadata ``receipt_id``, ``verified_at``, ``duration_seconds``, and ``host_telemetry`` are
    excluded, so replaying the same attempt yields the same identifier.
    """
    return _content_id(RECEIPT_ID_DOMAIN, receipt, RECEIPT_ID_EXCLUDED_FIELDS)


def compute_trajectory_id(trajectory: TrajectoryRecord) -> str:
    """Content-addressed identifier for a :class:`TrajectoryRecord`.

    Hashes every field except ``trajectory_id`` and the observational
    ``recorded_at`` timestamp (including steps, metric, marginal delta, reward,
    and the scrubbed flag) under the ``swarmlab:trajectory:v1`` domain.
    """
    return _content_id(TRAJECTORY_ID_DOMAIN, trajectory, TRAJECTORY_ID_EXCLUDED_FIELDS)
