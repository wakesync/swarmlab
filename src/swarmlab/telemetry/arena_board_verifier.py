r"""Offline Arena v1 verification. No production snapshot writer exists yet.

Each receipt must be a real signed VerificationReceipt, not an MCP server
receipt or usage ticket. contracts.models.verify_receipt_signature
verifies the Witness execution payload and required hostile rejections.
The trusted snapshot signer vouches for everything else, including contributor,
attempt ID, evidence level, sandbox kind, verification time, pack bindings,
direction, membership and snapshot time. We do not ingest private Attempt
records or independently authenticate attribution. Both signatures must be
from the caller's out-of-band Witness key set, not necessarily the same key.
No redundant per-entry wrapper signature is needed.

Wire format and one-entry example (given a signed FlashProve receipt r,
its lock.json bytes, an integer Unix timestamp now and trusted key signer)::

    digest = hashlib.sha256(lock_bytes).hexdigest()
    entry = {"track": "open_arena", "pack_id": "flashprove",
             "pack_sha256": digest, "lock_sha256": digest,
             "direction": "minimize", "contributor": "Player-1",
             "receipt": r.model_dump(mode="json")}
    body = {"version": "arena-snapshot-v1", "snapshot_time": now,
            "entries": [entry]}
    body["entries"].sort(key=lambda e: e["receipt"]["receipt_id"])
    message = b"swarmlab:arena-snapshot:v1\0" + canonical_json_bytes(body)
    snapshot = canonical_json_bytes({**body, "signature_hex": signer.sign(message).hex()})

Exactly these keys; 1-512 entries, direction minimize or maximize. Sort by
receipt_id for signing only. Sign the raw parsed fields, retaining receipt
signatures and omitting only the top-level signature_hex. snapshot_sha256
is SHA-256 of message. Hashes and Ed25519 signatures are lowercase hex.
Without an external minimum time an old snapshot can be replayed; supply a
maximum as well to reject future dates. Completeness and clock accuracy still
require trust. Reject reused receipt/attempt IDs, run IDs, nonces or signatures,
and any second copy of the same patch per (pack, problem), even under another
contributor. The board cannot decide which submission deserves attribution.

Caller pins hash exact file bytes: lock_sha256 hashes lock.json; pack_sha256
hashes manifest.json when present and lock.json otherwise. A manifest_sha256
inside lock.json is not the manifest file-byte digest. The caller must verify
that the pack and tasks are public Arena. The marker screen matches word
starts (including camelCase), not arbitrary substrings such as openaigym.
The only held-out metadata exception is the exact pair heldout_used and
heldout_pool_size in receipt.metrics when both are numeric zero.

Writers must map contributor names to a narrower public handle than MCP:
1-32 ASCII alphanumerics or hyphens, starting with an alphanumeric.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Annotated, Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, field_validator

from swarmlab.contracts import (
    EvidenceLevel,
    MetricDirection,
    Verdict,
    VerificationReceipt,
    canonical_json_bytes,
    compute_receipt_id,
)
from swarmlab.contracts.models import verify_ed25519_signature, verify_receipt_signature

MAX_BYTES = 4 * 1024 * 1024
MAX_ENTRIES = 512
SNAPSHOT_DOMAIN = b"swarmlab:arena-snapshot:v1"
type Record = dict[str, Any]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Signature = Annotated[str, Field(pattern=r"^[0-9a-f]{128}$")]
Slug = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,95}$")]
_PROBLEM_SEGMENT = r"[a-z0-9](?:[a-z0-9_-]|\.[a-z0-9])*"
PROBLEM_ID_PATTERN = rf"^{_PROBLEM_SEGMENT}(?::{_PROBLEM_SEGMENT})*$"


class Refused(ValueError):
    """Only fixed diagnostics cross the export boundary. Zero denotes the whole file."""

    def __init__(self, number: int, reason: str):
        super().__init__(f"entry {number}: {reason}")


class _Strict(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid", allow_inf_nan=False)


class Pin(_Strict):
    pack_id: Slug
    problem_id: str = Field(min_length=1, max_length=128, pattern=PROBLEM_ID_PATTERN)
    pack_sha256: Digest
    lock_sha256: Digest
    direction: MetricDirection

    @field_validator("pack_id", "problem_id")
    @classmethod
    def _reject_restricted_identifier(cls, value: str) -> str:
        if _RESTRICTED.search(unicodedata.normalize("NFKC", value)):
            raise ValueError("restricted marker")
        return value


class _Entry(_Strict):
    track: Literal["open_arena"]
    pack_id: Slug
    pack_sha256: Digest
    lock_sha256: Digest
    direction: MetricDirection
    contributor: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9-]{0,31}$")
    receipt: VerificationReceipt


class _Snapshot(_Strict):
    version: Literal["arena-snapshot-v1"]
    snapshot_time: int = Field(ge=0, le=253402300799)
    entries: list[Any] = Field(min_length=1, max_length=MAX_ENTRIES)
    signature_hex: Signature


def _parse_float(token: str) -> float:
    # A nonzero held-out counter must not underflow to an exempt zero.
    value = float(token)
    if value == 0 and re.search("[1-9]", token.lower().partition("e")[0]):
        raise Refused(0, "numeric underflow")
    return value


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise Refused(0, "duplicate JSON key")
    return obj


# Check the boundary before case folding, so camelCase remains visible. Allow
# punctuation within a marker, but never join the tail of one word to the next.
_MARKERS = (
    "gym",
    "heldout",
    "holdout",
    "nevertrain",
    "quarantin",
    "closedmodelnongym",
    "closedfrontierquarantined",
    "evalonly",
    "donottrain",
)
_RESTRICTED = re.compile(
    r"(?:(?<![A-Za-z0-9])|(?<=[a-z0-9])(?=[A-Z]))(?i:"
    + "|".join(r"[^a-z0-9]*".join(word) for word in _MARKERS)
    + ")"
)
_COUNTERS = ("heldout_used", "heldout_pool_size")


def _firewall(value: Any, number: int, path: tuple[str, ...] = ()) -> None:
    if len(path) > 16:
        raise Refused(number, "nesting limit")
    if isinstance(value, str):
        if len(value) > 4096:
            raise Refused(number, "string limit")
        if _RESTRICTED.search(unicodedata.normalize("NFKC", value)):
            raise Refused(number, "restricted marker")
    elif type(value) is dict:
        obj = cast(Record, value)
        empty_pool = path == ("receipt", "metrics") and all(
            type(obj.get(k)) in (int, float) and obj[k] == 0 for k in _COUNTERS
        )
        for key, child in obj.items():
            if not (empty_pool and key in _COUNTERS):
                _firewall(key, number, (*path, key))
            _firewall(child, number, (*path, key))
    elif type(value) is list:
        for child in cast(list[Any], value):
            _firewall(child, number, (*path, "[]"))


def _authenticate_snapshot(raw: Record, keys: Sequence[bytes]) -> bytes:
    body = raw.copy()
    signature = bytes.fromhex(body.pop("signature_hex"))
    message = SNAPSHOT_DOMAIN + b"\0" + canonical_json_bytes(body)
    if not any(verify_ed25519_signature(key, message, signature) for key in keys):
        raise Refused(0, "invalid signature")
    return message


def _verify_receipts(entries: list[_Entry], keys: Sequence[bytes]) -> None:
    trusted = tuple(key.hex() for key in keys)
    seen: set[tuple[str, str | None]] = set()
    patches: set[tuple[str, str, str | None]] = set()
    for number, entry in enumerate(entries, 1):
        receipt = entry.receipt
        if not verify_receipt_signature(receipt, trusted_pubkeys=trusted, require_signed=True):
            raise Refused(number, "invalid Witness signature or proof")
        # The core verifier also checks uniqueness within each hostile proof.
        # Extend that check across the whole snapshot, including primary runs.
        for run in (receipt, *(receipt.hostile_attestations or ())):
            for kind, value in (
                ("signature", run.signature_hex),
                ("nonce", run.request_nonce),
                ("run", run.run_id),
            ):
                if (kind, value) in seen:
                    raise Refused(number, f"duplicate {kind}")
                seen.add((kind, value))
        patch = (entry.pack_id, receipt.problem_id, receipt.patch_sha256)
        if patch in patches:
            raise Refused(number, "duplicate patch")
        patches.add(patch)


def verify_board(
    data: bytes,
    *,
    trusted_keys: Sequence[bytes],
    pins: Sequence[Pin],
    evidence_floor: EvidenceLevel,
    minimum_time: int = 0,
    maximum_time: int | None = None,
) -> bytes:
    """Return canonical public JSON plus LF, or refuse the entire board.

    Rank separately per pack/problem, best first. Equal values share a
    competition rank (1, 1, 3); receipt ID breaks display ties only.
    """
    number = 0
    try:
        if not 0 < len(data) <= MAX_BYTES:
            raise Refused(0, "size limit")
        if (
            not 1 <= len(trusted_keys) <= 8
            or any(type(k) is not bytes or len(k) != 32 for k in trusted_keys)
            or type(evidence_floor) is not EvidenceLevel
            or type(minimum_time) is not int
            or minimum_time < 0
            or (
                maximum_time is not None
                and (type(maximum_time) is not int or maximum_time < minimum_time)
            )
            or not 1 <= len(pins) <= 4096
        ):
            raise Refused(0, "invalid policy")
        allowed = {(p.pack_id, p.problem_id): p for p in pins}
        if len(allowed) != len(pins):
            raise Refused(0, "duplicate pin")
        raw: Record = json.loads(
            data.decode("utf-8"), object_pairs_hook=_unique, parse_float=_parse_float
        )
        snapshot = _Snapshot.model_validate(raw)
        if snapshot.snapshot_time < minimum_time:
            raise Refused(0, "stale snapshot")
        if maximum_time is not None and snapshot.snapshot_time > maximum_time:
            raise Refused(0, "future snapshot")
        captured_at = datetime.fromtimestamp(snapshot.snapshot_time, UTC)
        seen: set[str] = set()
        attempts: set[str] = set()
        entries: list[_Entry] = []
        rows: list[Record] = []
        for number, item in enumerate(snapshot.entries, 1):
            _firewall(item, number)
            entry = _Entry.model_validate_json(canonical_json_bytes(item), strict=True)
            r = entry.receipt
            pin = allowed.get((entry.pack_id, r.problem_id))
            if not pin or (pin.pack_sha256, pin.lock_sha256, pin.direction) != (
                entry.pack_sha256,
                entry.lock_sha256,
                entry.direction,
            ):
                raise Refused(number, "not pinned")
            if (
                r.verdict is not Verdict.PASS
                or not r.security_acceptance
                or r.evidence_level < evidence_floor
                or r.metric_value is None
                or not math.isfinite(r.metric_value)
                or r.metric_value != item["receipt"]["metric_value"]
                or r.verified_at.utcoffset() is None
                or r.verified_at > captured_at
            ):
                raise Refused(number, "ineligible receipt")
            if compute_receipt_id(r) != r.receipt_id:
                raise Refused(number, "receipt ID mismatch")
            if r.receipt_id in seen:
                raise Refused(number, "duplicate receipt")
            if r.attempt_id in attempts:
                raise Refused(number, "duplicate attempt")
            seen.add(r.receipt_id)
            attempts.add(r.attempt_id)
            entries.append(entry)
            rows.append(
                dict(
                    pack_id=entry.pack_id,
                    problem_id=r.problem_id,
                    contributor=entry.contributor,
                    direction=entry.direction.value,
                    metric=r.metric_value,
                    receipt_id=r.receipt_id,
                )
            )
        number = 0
        snapshot.entries.sort(key=lambda e: e["receipt"]["receipt_id"])
        raw["entries"] = snapshot.entries
        message = _authenticate_snapshot(raw, trusted_keys)
        _verify_receipts(entries, trusted_keys)
        _rank(rows)
        return (
            canonical_json_bytes(
                dict(
                    version="arena-board-v1",
                    snapshot_time=snapshot.snapshot_time,
                    snapshot_sha256=hashlib.sha256(message).hexdigest(),
                    count=len(rows),
                    rows=rows,
                )
            )
            + b"\n"
        )
    except Refused:
        raise
    except (ValueError, TypeError, RecursionError, OverflowError, OSError):
        raise Refused(number, "invalid data") from None


def _rank(rows: list[Record]) -> None:
    rows.sort(
        key=lambda r: (
            r["pack_id"],
            r["problem_id"],
            r["metric"] if r["direction"] == "minimize" else -r["metric"],
            r["receipt_id"],
        )
    )
    previous: Record | None = None
    position = 0
    for row in rows:
        if previous is None or (row["pack_id"], row["problem_id"]) != (
            previous["pack_id"],
            previous["problem_id"],
        ):
            position = 0
        position += 1
        row["rank"] = (
            previous["rank"]
            if previous and position > 1 and previous["metric"] == row["metric"]
            else position
        )
        previous = row
