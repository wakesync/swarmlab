"""Package-private trusted projection provenance seals for Arena #4 public exports.

Public export models (viewport thumbnails, citation verdicts, evidence graph
nodes, stats reports, and graph exports) must only ever be produced by a
trusted projection boundary: the factory or oracle that derives every public
identifier, receipt reference, and digest from verified inputs. A format-valid
string is not proof of projection, so each export carries a seal that:

- can only be issued while a trusted projection boundary is active, so direct
  construction (kwargs, dicts, JSON, ``model_validate``) fails closed;
- is an HMAC over the model name and every exported field value under a
  per-process random key, so it cannot be supplied as data and cannot be
  reused after any field is changed (``model_construct``, ``model_copy``);
- is stored in a pydantic ``PrivateAttr``, so it is never part of the wire
  format and is re-verified on every serialization.

Threat model: this guards the public export boundary against untrusted DATA
(agent-supplied identifiers, forged wire payloads, deserialized documents) and
against accidental direct construction. It is not a sandbox: code running in
the same interpreter can import this module and issue seals, exactly as it
could rewrite any other in-process state. Seals are per-process and are not a
substitute for signing exports that cross a process boundary.
"""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import hmac
import re
import secrets
from collections.abc import Generator
from typing import cast

from swarmlab.contracts.hashing import canonical_json_bytes

__all__ = [
    "ProvenanceError",
    "ProvenanceSeal",
    "issue_provenance_seal",
    "trusted_projection_context",
    "validate_sha256_hex",
    "validate_sha256_tuple",
    "verify_provenance_seal",
]

_LOWERCASE_HEX_64_RE = re.compile(r"^[0-9a-f]{64}$")
_PROVENANCE_KEY: bytes = secrets.token_bytes(32)
_TRUSTED_PROJECTION_ACTIVE: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "swarmlab_osint_trusted_projection_active",
    default=False,
)


class ProvenanceError(ValueError):
    """Raised when a public export lacks, or fails, trusted projection provenance checks."""


class ProvenanceSeal:
    """Opaque capability binding one public export instance to a trusted projection."""

    __slots__ = ("digest",)

    def __init__(self, digest: str) -> None:
        self.digest = digest


@contextlib.contextmanager
def trusted_projection_context() -> Generator[None, None, None]:
    """Mark the current execution context as a trusted projection boundary.

    Only factories and oracles that derive every exported value from verified
    inputs may enter this context, and only around the export constructors.
    """
    token = _TRUSTED_PROJECTION_ACTIVE.set(True)
    try:
        yield
    finally:
        _TRUSTED_PROJECTION_ACTIVE.reset(token)


def _compute_provenance_digest(model_name: str, payload: tuple[object, ...]) -> str:
    try:
        encoded = canonical_json_bytes([model_name, payload])
    except (TypeError, ValueError) as exc:
        raise ProvenanceError(
            f"{model_name} contains values that cannot be bound to trusted provenance"
        ) from exc
    return hmac.new(_PROVENANCE_KEY, encoded, hashlib.sha256).hexdigest()


def issue_provenance_seal(model_name: str, payload: tuple[object, ...]) -> ProvenanceSeal:
    """Issue a seal over ``payload``, failing closed outside a trusted projection boundary."""
    if not _TRUSTED_PROJECTION_ACTIVE.get():
        raise ProvenanceError(
            f"{model_name} must be constructed through a trusted projection boundary; "
            f"direct construction lacks trusted provenance"
        )
    return ProvenanceSeal(_compute_provenance_digest(model_name, payload))


def verify_provenance_seal(seal: object, model_name: str, payload: tuple[object, ...]) -> str:
    """Verify ``seal`` still covers exactly ``payload`` and return its digest."""
    if not isinstance(seal, ProvenanceSeal):
        raise ProvenanceError(
            f"{model_name} lacks trusted projection provenance; "
            f"direct or unverified export serialization is forbidden"
        )
    expected = _compute_provenance_digest(model_name, payload)
    if not hmac.compare_digest(seal.digest, expected):
        raise ProvenanceError(
            f"{model_name} failed trusted projection provenance verification; "
            f"export fields were changed after projection"
        )
    return seal.digest


def validate_sha256_hex(value: object, *, field_name: str) -> str:
    """Enforce that ``value`` is a canonical lowercase 64-hex SHA-256 digest."""
    if not isinstance(value, str) or _LOWERCASE_HEX_64_RE.fullmatch(value) is None:
        raise ProvenanceError(f"{field_name} must be a canonical lowercase 64-hex SHA-256 digest")
    return value


def validate_sha256_tuple(value: object, *, field_name: str) -> tuple[str, ...]:
    """Enforce that ``value`` is a sequence of canonical lowercase 64-hex SHA-256 digests."""
    if not isinstance(value, (tuple, list)):
        raise ProvenanceError(
            f"{field_name} must be a sequence of canonical lowercase 64-hex SHA-256 digests"
        )
    items = cast("tuple[object, ...] | list[object]", value)
    return tuple(validate_sha256_hex(item, field_name=field_name) for item in items)
