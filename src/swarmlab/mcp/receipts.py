"""Ed25519-signed receipts, additive scoring, and the receipt signing key."""

from __future__ import annotations

import base64
import binascii
import contextlib
import hashlib
import json
import math
import os
import secrets
import stat
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from swarmlab.contracts import (
    EvidenceLevel,
    MetricDirection,
    SandboxKind,
    Verdict,
    canonical_json_bytes,
)
from swarmlab.contracts.ed25519 import Ed25519KeyPair, keypair_from_seed, verify

RECEIPT_DOMAIN = b"swarmlab:mcp-receipt:v1"
KEY_FILE = "receipt_signing_seed"
PUBLIC_KEY_FILE = "receipt_public_key.hex"
MAX_RECEIPT_BYTES = 1 << 20


def log_improvement(direction: MetricDirection, old_best: float, new_best: float) -> float:
    """``log(old/new)`` for minimize, ``log(new/old)`` for maximize, floored at 0.

    The score is additive: splitting one improvement into many small patches earns
    the same total as submitting it once.
    """
    for value in (old_best, new_best):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("log-improvement scoring needs finite metrics > 0")
    gain = math.log(new_best) - math.log(old_best)
    return max(0.0, -gain if direction is MetricDirection.MINIMIZE else gain)


def no_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key")
    return result


class McpReceipt(BaseModel):
    """Verification result for one MCP submission.

    ``baseline_metric`` is the frontier value the candidate was scored against, not
    the bounty's original baseline. ``sandbox_kind`` and ``witness_receipt_id`` are those of
    the Witness receipt, for a timed bounty of the median replicate. ``evidence_level`` is the
    lowest of all replicates, and ``security_acceptance`` is true only if it is for all of them.
    So a signature proves who issued the result, not how strong the sandbox was.
    """

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid", allow_inf_nan=False)

    receipt_version: Literal[1]
    track: Literal["open_arena"]
    receipt_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    submission_id: str
    bounty_id: str
    lease_id: str
    contributor_id: str
    commit_hash: str
    patch_sha256: str
    verdict: Verdict
    baseline_metric: float
    candidate_metric: float | None
    marginal_delta: float = Field(ge=0.0)
    log_improvement_score: float = Field(ge=0.0)
    witness_receipt_id: str | None
    sandbox_kind: SandboxKind | None
    security_acceptance: bool
    evidence_level: EvidenceLevel
    failure_reason: str | None
    verified_at_utc: str
    public_key_hex: str = Field(pattern=r"^[0-9a-f]{64}$")
    signature_b64: str


def load_receipt(raw: str) -> McpReceipt:
    """Reject duplicate keys before Pydantic can collapse them."""
    json.loads(raw, object_pairs_hook=no_duplicates)
    return McpReceipt.model_validate_json(raw)


def signing_bytes(domain: bytes, record: BaseModel, *exclude: str) -> bytes:
    body = record.model_dump(mode="json", exclude=set(exclude))
    return domain + b"\0" + canonical_json_bytes(body)


def content_id(domain: bytes, record: BaseModel, id_field: str) -> str:
    return hashlib.sha256(signing_bytes(domain, record, id_field, "signature_b64")).hexdigest()


def signature_ok(public_key_hex: str, message: bytes, signature_b64: str) -> bool:
    try:
        return verify(
            bytes.fromhex(public_key_hex), message, base64.b64decode(signature_b64, validate=True)
        )
    except (ValueError, binascii.Error):
        return False


def seal_receipt(draft: McpReceipt, key: Ed25519KeyPair) -> McpReceipt:
    """Fill in ``receipt_id``, ``public_key_hex`` and ``signature_b64``."""
    keyed = draft.model_copy(update={"public_key_hex": key.public_key_hex})
    named = keyed.model_copy(update={"receipt_id": content_id(RECEIPT_DOMAIN, keyed, "receipt_id")})
    signature = key.sign(signing_bytes(RECEIPT_DOMAIN, named, "signature_b64"))
    return named.model_copy(update={"signature_b64": base64.b64encode(signature).decode("ascii")})


def verify_receipt(receipt: McpReceipt | Mapping[str, object], public_key_hex: str) -> bool:
    """Check a receipt against a public key the caller obtained out of band.

    Trusting the key embedded in the receipt would prove nothing, so it must equal
    the pinned one. Returns False on any malformed input.
    """
    try:
        parsed = McpReceipt.model_validate_json(json.dumps(dict(receipt)))
    except (ValueError, TypeError):
        return False
    return (
        parsed.public_key_hex == public_key_hex
        and parsed.receipt_id == content_id(RECEIPT_DOMAIN, parsed, "receipt_id")
        and signature_ok(
            public_key_hex,
            signing_bytes(RECEIPT_DOMAIN, parsed, "signature_b64"),
            parsed.signature_b64,
        )
    )


def load_or_create_key(state_dir: Path) -> Ed25519KeyPair:
    """Load the receipt key, creating it on first use. Never follows a symlink."""
    path = state_dir / KEY_FILE
    if not os.path.lexists(path):
        staging = state_dir / f".{KEY_FILE}.{secrets.token_hex(8)}"
        fd = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(secrets.token_bytes(32))
                handle.flush()
                os.fsync(handle.fileno())
            # Link, not rename: a server starting at the same time must not replace the key.
            with contextlib.suppress(FileExistsError):
                os.link(staging, path)
        finally:
            staging.unlink()
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077:
            raise ValueError("receipt key must be a regular file with mode 0600")
        seed = handle.read(33)
    key = keypair_from_seed(seed)
    (state_dir / PUBLIC_KEY_FILE).write_text(key.public_key_hex + "\n", encoding="ascii")
    return key
