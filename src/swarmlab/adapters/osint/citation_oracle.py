"""Anti-slop citation-verified evidence graph oracle for Arena #4 OSINT swarms.

Every claim submitted by an OSINT investigator agent must attach one or more
:class:`CitationRef` pointers to proxy-recorded :class:`ProxyReceipt` objects.
The oracle separates **quote attestation** (``quote_verified``) from
**claim verification** (``claim_verified``) and verifies both fail-closed:

Quote attestation (``quote_verified``):
- Safe opaque identifiers for ``run_id``, ``claim_id``, ``topic_id``,
  ``agent_id``, and ``cohort`` on internal submission inputs.
- Non-empty claim statement, >= 1 citation, and non-trivial snippet meeting
  minimum character and token thresholds (default >= 12 chars, >= 2 tokens).
- Canonical lowercase 64-hex ``snippet_sha256`` matching
  ``sha256(snippet.encode("utf-8"))``.
- Atomic single-lock lookup against :meth:`ProxyReceiptLog.get_verified_entry`,
  verifying full hash-chain continuity, exact stored-text digest
  (``raw_text_sha256``), normalized digest, index membership (rejecting orphan
  entries and metadata-only or whitespace-only tampering), and ``run_id``.
- Citation ``url`` matches ``receipt.url`` or ``receipt.final_url`` and passes
  the strict HTTP(S)-only origin projection (no fallback to raw invalid URLs).
- Citation ``ts_ms`` matches ``receipt.ts_ms``, and receipt status is non-error
  (``status_code < 400`` unless explicitly allowed).
- Compound/numeric token-boundary-aware substring match against exact stored
  response text (or record-preserving horizontal-whitespace normalization when
  ``allow_whitespace_normalization=True``, collapsing only space/tab and
  preserving newline, ``\\v``, and ``\\f`` record separators).

Claim verification (``claim_verified``):
- By default (when no explicit trusted ``claim_verifier`` is configured), the
  oracle performs quote attestation ONLY: a matched source quote sets
  ``quote_verified=True``, ``claim_verified=False``, ``verified=False``,
  ``accepted=False``, ``credit_awarded=0.0``, and
  ``status=CitationStatus.QUOTE_ATTESTED_ONLY``.
- Verified-claim credit is awarded ONLY when an explicit trusted source-bound
  ``claim_verifier`` callback is configured and verifies the full claim against
  the full verified source text/context (``VerifiedCitation.source_text``).
- When a configured ``claim_verifier`` rejects a quote-attested claim, the
  oracle emits ``CitationStatus.UNGROUNDED_CLAIM`` with ``quote_verified=True``,
  ``claim_verified=False``, and ``credit_awarded=0.0``.

Novelty scoring semantics:
- Verified claims receive Yukon-style marginal novelty credit keyed on exact
  syntactic deduplication of ``(normalized_topic_id, normalized_statement)``:
  first verified claim earns ``1.0`` (``verified_novel``), syntactic duplicates
  earn ``0.0`` (``duplicate_claim``). This is syntactic deduplication on the
  normalized claim key, not semantic/paraphrase deduplication.

Public export & privacy invariants:
- Public export models (:class:`CitationVerdict`, :class:`EvidenceGraphNode`,
  :class:`AgentCitationStats`, :class:`CohortCitationStats`,
  :class:`EvidenceGraphExport`) enforce origin-only public URLs
  (``scheme://host[:port]``, plus canonical URL SHA-256 digests) and projected
  closed public identifiers (``pub:<kind>:<24-hex>``) on BOTH direct
  construction and serialization (``model_dump``, ``model_dump_json``,
  ``to_canonical_json``).
- A format-valid identifier or digest is NOT proof of projection. Every public
  export model carries a trusted projection provenance seal (see
  ``_provenance``) that only :class:`EvidenceGraphOracle` can issue, bound to
  every exported field. Direct construction (kwargs, dicts, JSON) fails closed,
  and serialization re-verifies the seal, so ``model_construct`` and
  ``model_copy(update=...)`` cannot publish forged or altered values.
  :class:`EvidenceGraphExport` additionally re-verifies every nested node,
  verdict, and stats report at construction and at serialization.
- ``verified_receipt_ids``, ``cited_receipt_ids``, and ``snippet_sha256s`` are
  canonical lowercase 64-hex SHA-256 values taken from the hash-chain-verified
  receipt and recomputed from the attested snippet, never copied from
  caller-supplied citation strings.
- Token boundaries treat ASCII hyphen-minus, non-breaking hyphen (U+2011), and
  Unicode minus (U+2212) as compound joiners, and Unicode minus as a numeric
  sign, so a quote cannot be cut out of a hyphenated compound or strip the sign
  from a negative number.
- Free-text redaction via :func:`scrub_secret_text` on claim statements and
  verdict reasons is explicitly best-effort hygiene, NOT a confidentiality
  guarantee.
"""

from __future__ import annotations

import hashlib
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    SerializerFunctionWrapHandler,
    field_serializer,
    field_validator,
    model_serializer,
    model_validator,
)

from swarmlab.adapters.osint._provenance import (
    ProvenanceSeal as _ProvenanceSeal,
)
from swarmlab.adapters.osint._provenance import (
    issue_provenance_seal as _issue_provenance_seal,
)
from swarmlab.adapters.osint._provenance import (
    trusted_projection_context as _trusted_projection_context,
)
from swarmlab.adapters.osint._provenance import (
    validate_sha256_hex as _validate_sha256_hex,
)
from swarmlab.adapters.osint._provenance import (
    validate_sha256_tuple as _validate_sha256_tuple,
)
from swarmlab.adapters.osint._provenance import (
    verify_provenance_seal as _verify_provenance_seal,
)
from swarmlab.adapters.osint.egress_proxy import (
    ProxyReceipt,
    ProxyReceiptLog,
    ReceiptLogTamperedError,
)
from swarmlab.adapters.osint.viewport import (
    ViewportValidationError,
    compute_url_sha256,
    project_public_id,
    sanitize_url,
    scrub_secret_text,
    validate_opaque_identifier,
    validate_public_id,
)
from swarmlab.contracts.hashing import canonical_json, canonical_json_bytes, sha256_text

__all__ = [
    "DEFAULT_MIN_SNIPPET_CHARS",
    "DEFAULT_MIN_SNIPPET_TOKENS",
    "OSINT_EVIDENCE_GRAPH_DOMAIN",
    "AgentCitationStats",
    "CitationRef",
    "CitationStatus",
    "CitationVerdict",
    "ClaimVerifier",
    "CohortCitationStats",
    "EvidenceClaim",
    "EvidenceGraphExport",
    "EvidenceGraphNode",
    "EvidenceGraphOracle",
    "VerifiedCitation",
    "compute_claim_fingerprint",
    "compute_snippet_sha256",
]

OSINT_EVIDENCE_GRAPH_DOMAIN = "swarmlab:osint-evidence-graph:v1"
DEFAULT_MIN_SNIPPET_CHARS = 12
DEFAULT_MIN_SNIPPET_TOKENS = 2

_WHITESPACE_RE = re.compile(r"\s+")
_HORIZONTAL_WS_RE = re.compile(r"[ \t]+")
_RECORD_SEP_SPLIT_RE = re.compile(r"([\n\v\f\x1c\x1d\x1e\x85\u2028\u2029])")
_EDGE_PUNCT_RE = re.compile(r"^[\s.,;:!?\"'()\[\]{}]+|[\s.,;:!?\"'()\[\]{}]+$")
_LOWERCASE_HEX_64_RE = re.compile(r"^[0-9a-f]{64}$")
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_TOKEN_JOINERS: frozenset[str] = frozenset(
    {"-", "\u2011", "\u2212", "/", ".", ",", ":", "@", "+", "'"}
)
_SIGN_PREFIXES: frozenset[str] = frozenset({"-", "+", "\u2212"})


class CitationStatus(StrEnum):
    """Deterministic verification status for an OSINT evidence claim."""

    VERIFIED_NOVEL = "verified_novel"
    DUPLICATE_CLAIM = "duplicate_claim"
    QUOTE_ATTESTED_ONLY = "quote_attested_only"
    EMPTY_CLAIM = "empty_claim"
    MISSING_CITATIONS = "missing_citations"
    EMPTY_SNIPPET = "empty_snippet"
    TRIVIAL_SNIPPET = "trivial_snippet"
    UNKNOWN_RECEIPT = "unknown_receipt"
    CROSS_RUN_RECEIPT = "cross_run_receipt"
    URL_MISMATCH = "url_mismatch"
    TIMESTAMP_MISMATCH = "timestamp_mismatch"
    SNIPPET_HASH_MISMATCH = "snippet_hash_mismatch"
    HTTP_ERROR_RECEIPT = "http_error_receipt"
    RECEIPT_TAMPERED = "receipt_tampered"
    UNVERIFIED_SNIPPET = "unverified_snippet"
    UNGROUNDED_CLAIM = "ungrounded_claim"


_HALLUCINATION_STATUSES: frozenset[CitationStatus] = frozenset(
    {
        CitationStatus.UNKNOWN_RECEIPT,
        CitationStatus.CROSS_RUN_RECEIPT,
        CitationStatus.URL_MISMATCH,
        CitationStatus.TIMESTAMP_MISMATCH,
        CitationStatus.SNIPPET_HASH_MISMATCH,
        CitationStatus.TRIVIAL_SNIPPET,
        CitationStatus.UNVERIFIED_SNIPPET,
        CitationStatus.UNGROUNDED_CLAIM,
    }
)


def compute_snippet_sha256(snippet: str) -> str:
    """Return the canonical lowercase 64-hex SHA-256 digest of ``snippet`` encoded as UTF-8."""
    return hashlib.sha256(snippet.encode("utf-8")).hexdigest()


def _normalize_claim_text(statement: str) -> str:
    collapsed = _WHITESPACE_RE.sub(" ", statement.strip().lower())
    return _EDGE_PUNCT_RE.sub("", collapsed)


def _normalize_lines_preserve_records(text: str) -> str:
    """Collapse space/tab runs inside each record while preserving ``\\n``, ``\\v``, and ``\\f``."""
    unified = text.replace("\r\n", "\n").replace("\r", "\n")
    parts = _RECORD_SEP_SPLIT_RE.split(unified)
    normalized: list[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            normalized.append(part)
        else:
            normalized.append(_HORIZONTAL_WS_RE.sub(" ", part).strip(" \t"))
    return "".join(normalized)


def _is_token_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def _is_left_token_boundary(haystack: str, idx: int, needle: str) -> bool:
    if idx == 0:
        return True
    prev = haystack[idx - 1]
    first = needle[0]
    if _is_token_char(first):
        if _is_token_char(prev):
            return False
        if prev in _SIGN_PREFIXES and first.isdigit():
            return False
        if prev == "/":
            return False
        if prev in _TOKEN_JOINERS and idx >= 2 and _is_token_char(haystack[idx - 2]):
            return False
    elif first in _TOKEN_JOINERS and _is_token_char(prev):
        return False
    return True


def _is_right_token_boundary(haystack: str, end: int, needle: str) -> bool:
    haystack_len = len(haystack)
    if end == haystack_len:
        return True
    nxt = haystack[end]
    last = needle[-1]
    if _is_token_char(last):
        if _is_token_char(nxt):
            return False
        if nxt == "/":
            return False
        if nxt in _TOKEN_JOINERS and end + 1 < haystack_len and _is_token_char(haystack[end + 1]):
            return False
    elif last in _TOKEN_JOINERS and _is_token_char(nxt):
        return False
    return True


def _contains_boundary_aware(haystack: str, needle: str) -> bool:
    """Return True iff ``needle`` occurs in ``haystack`` on full token/compound/numeric boundaries."""
    if not needle:
        return False
    start = 0
    needle_len = len(needle)
    while True:
        idx = haystack.find(needle, start)
        if idx == -1:
            return False
        end = idx + needle_len
        if _is_left_token_boundary(haystack, idx, needle) and _is_right_token_boundary(
            haystack, end, needle
        ):
            return True
        start = idx + 1


def compute_claim_fingerprint(topic_id: str, statement: str) -> str:
    """Return the canonical syntactic novelty fingerprint for ``(topic_id, statement)``."""
    norm_topic = _WHITESPACE_RE.sub(" ", topic_id.strip().lower())
    norm_statement = _normalize_claim_text(statement)
    return sha256_text(f"{norm_topic}\0{norm_statement}")


def _project_export_url(url: str) -> str:
    """Apply the single strict HTTP(S)-only origin projection with zero fallback to raw text."""
    return sanitize_url(
        url,
        reject_query_secrets=False,
        reject_query_or_fragment=False,
        reject_non_origin=False,
    )


def _enforce_public_origin_url(url: object) -> str:
    if not isinstance(url, str):
        raise ViewportValidationError("exported URL must be a string")
    return sanitize_url(
        url,
        reject_query_secrets=True,
        reject_query_or_fragment=True,
        reject_non_origin=True,
    )


class CitationRef(BaseModel):
    """Reference tying an OSINT claim to a specific proxy-recorded HTTP receipt."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    receipt_id: str = Field(min_length=1, max_length=128)
    url: str = Field(min_length=1, max_length=4096)
    ts_ms: int = Field(ge=0)
    snippet: str
    snippet_sha256: str = Field(min_length=1, max_length=128)

    @classmethod
    def from_receipt(
        cls,
        receipt: ProxyReceipt,
        snippet: str,
        *,
        use_final_url: bool = True,
    ) -> CitationRef:
        """Build a valid :class:`CitationRef` directly from a recorded receipt and snippet."""
        return cls(
            receipt_id=receipt.receipt_id,
            url=receipt.final_url if use_final_url else receipt.url,
            ts_ms=receipt.ts_ms,
            snippet=snippet,
            snippet_sha256=compute_snippet_sha256(snippet),
        )


@dataclass(frozen=True, slots=True)
class VerifiedCitation:
    """Citation whose quote has been mechanically attested against a verified receipt chain.

    Exposes ``source_text`` (the full exact proxy-recorded response text) so a
    trusted source-bound :data:`ClaimVerifier` can evaluate full context
    (negation, qualification, attribution) rather than only the excerpted quote.
    """

    citation: CitationRef
    receipt: ProxyReceipt
    safe_url: str
    url_sha256: str
    source_text: str


class EvidenceClaim(BaseModel):
    """Claim submitted by an OSINT investigator agent for mechanical verification."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    claim_id: str = Field(min_length=1, max_length=128)
    topic_id: str = Field(min_length=1, max_length=128)
    agent_id: str = Field(min_length=1, max_length=128)
    cohort: str = Field(default="default", min_length=1, max_length=128)
    statement: str
    citations: tuple[CitationRef, ...] = Field(default_factory=tuple)
    submitted_ts_ms: int = Field(default=0, ge=0)

    @field_validator("claim_id", "topic_id", "agent_id", "cohort")
    @classmethod
    def _validate_safe_ids(cls, value: str) -> str:
        return validate_opaque_identifier(value, field_name="claim identifier")


type ClaimVerifier = Callable[[EvidenceClaim, tuple[VerifiedCitation, ...]], bool]


class CitationVerdict(BaseModel):
    """Immutable public verdict emitted by :class:`EvidenceGraphOracle` for each claim.

    Enforces trusted projection provenance, projected closed public identifiers,
    and canonical 64-hex receipt/claim digests on BOTH construction and
    serialization.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    claim_id: str
    run_id: str
    topic_id: str
    agent_id: str
    cohort: str
    accepted: bool
    quote_verified: bool
    claim_verified: bool
    verified: bool
    status: CitationStatus
    is_novel: bool
    credit_awarded: float = Field(ge=0.0)
    claim_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    verified_receipt_ids: tuple[str, ...] = Field(default_factory=tuple)
    reason: str
    _provenance_seal: _ProvenanceSeal | None = PrivateAttr(default=None)

    def _provenance_fields(self) -> tuple[object, ...]:
        return (
            self.claim_id,
            self.run_id,
            self.topic_id,
            self.agent_id,
            self.cohort,
            self.accepted,
            self.quote_verified,
            self.claim_verified,
            self.verified,
            str(self.status),
            self.is_novel,
            self.credit_awarded,
            self.claim_fingerprint,
            self.verified_receipt_ids,
            self.reason,
        )

    def verify_provenance(self) -> str:
        """Verify that this verdict was produced by the trusted oracle projection boundary."""
        return _verify_provenance_seal(
            self._provenance_seal,
            "CitationVerdict",
            self._provenance_fields(),
        )

    @field_validator("claim_id", mode="before")
    @classmethod
    def _validate_claim_id(cls, value: object) -> str:
        return validate_public_id(value, kind="claim")

    @field_validator("run_id", mode="before")
    @classmethod
    def _validate_run_id(cls, value: object) -> str:
        return validate_public_id(value, kind="run")

    @field_validator("topic_id", mode="before")
    @classmethod
    def _validate_topic_id(cls, value: object) -> str:
        return validate_public_id(value, kind="topic")

    @field_validator("agent_id", mode="before")
    @classmethod
    def _validate_agent_id(cls, value: object) -> str:
        return validate_public_id(value, kind="agent")

    @field_validator("cohort", mode="before")
    @classmethod
    def _validate_cohort(cls, value: object) -> str:
        return validate_public_id(value, kind="cohort")

    @field_validator("claim_fingerprint", mode="before")
    @classmethod
    def _validate_claim_fingerprint(cls, value: object) -> str:
        return _validate_sha256_hex(value, field_name="claim_fingerprint")

    @field_validator("verified_receipt_ids", mode="before")
    @classmethod
    def _validate_verified_receipt_ids(cls, value: object) -> tuple[str, ...]:
        return _validate_sha256_tuple(value, field_name="verified_receipt_ids")

    @field_validator("reason")
    @classmethod
    def _scrub_reason(cls, value: str) -> str:
        return scrub_secret_text(value)

    @model_validator(mode="after")
    def _seal_provenance(self) -> CitationVerdict:
        self._provenance_seal = _issue_provenance_seal(
            "CitationVerdict",
            self._provenance_fields(),
        )
        return self

    @field_serializer("claim_id")
    def _serialize_claim_id(self, value: str) -> str:
        return validate_public_id(value, kind="claim")

    @field_serializer("run_id")
    def _serialize_run_id(self, value: str) -> str:
        return validate_public_id(value, kind="run")

    @field_serializer("topic_id")
    def _serialize_topic_id(self, value: str) -> str:
        return validate_public_id(value, kind="topic")

    @field_serializer("agent_id")
    def _serialize_agent_id(self, value: str) -> str:
        return validate_public_id(value, kind="agent")

    @field_serializer("cohort")
    def _serialize_cohort(self, value: str) -> str:
        return validate_public_id(value, kind="cohort")

    @field_serializer("claim_fingerprint")
    def _serialize_claim_fingerprint(self, value: str) -> str:
        return _validate_sha256_hex(value, field_name="claim_fingerprint")

    @field_serializer("verified_receipt_ids")
    def _serialize_verified_receipt_ids(self, value: tuple[str, ...]) -> tuple[str, ...]:
        return _validate_sha256_tuple(value, field_name="verified_receipt_ids")

    @field_serializer("reason")
    def _serialize_reason(self, value: str) -> str:
        return scrub_secret_text(value)

    @model_serializer(mode="wrap")
    def _serialize_with_provenance(
        self,
        handler: SerializerFunctionWrapHandler,
    ) -> object:
        serialized = handler(self)
        self.verify_provenance()
        return serialized


class EvidenceGraphNode(BaseModel):
    """Public verified claim node included in an exported evidence graph.

    Enforces trusted projection provenance, projected closed public identifiers,
    canonical 64-hex receipt/snippet/URL digests, and origin-only public URLs
    on BOTH construction and serialization.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    claim_id: str
    topic_id: str
    agent_id: str
    cohort: str
    statement: str
    claim_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    is_novel: bool
    credit_awarded: float = Field(ge=0.0)
    cited_receipt_ids: tuple[str, ...]
    cited_urls: tuple[str, ...]
    cited_url_sha256s: tuple[str, ...] = Field(default_factory=tuple)
    snippet_sha256s: tuple[str, ...]
    submitted_ts_ms: int = Field(ge=0)
    _provenance_seal: _ProvenanceSeal | None = PrivateAttr(default=None)

    def _provenance_fields(self) -> tuple[object, ...]:
        return (
            self.claim_id,
            self.topic_id,
            self.agent_id,
            self.cohort,
            self.statement,
            self.claim_fingerprint,
            self.is_novel,
            self.credit_awarded,
            self.cited_receipt_ids,
            self.cited_urls,
            self.cited_url_sha256s,
            self.snippet_sha256s,
            self.submitted_ts_ms,
        )

    def verify_provenance(self) -> str:
        """Verify that this node was produced by the trusted oracle projection boundary."""
        return _verify_provenance_seal(
            self._provenance_seal,
            "EvidenceGraphNode",
            self._provenance_fields(),
        )

    @field_validator("claim_id", mode="before")
    @classmethod
    def _validate_claim_id(cls, value: object) -> str:
        return validate_public_id(value, kind="claim")

    @field_validator("topic_id", mode="before")
    @classmethod
    def _validate_topic_id(cls, value: object) -> str:
        return validate_public_id(value, kind="topic")

    @field_validator("agent_id", mode="before")
    @classmethod
    def _validate_agent_id(cls, value: object) -> str:
        return validate_public_id(value, kind="agent")

    @field_validator("cohort", mode="before")
    @classmethod
    def _validate_cohort(cls, value: object) -> str:
        return validate_public_id(value, kind="cohort")

    @field_validator("statement")
    @classmethod
    def _scrub_statement(cls, value: str) -> str:
        return scrub_secret_text(value)

    @field_validator("claim_fingerprint", mode="before")
    @classmethod
    def _validate_claim_fingerprint(cls, value: object) -> str:
        return _validate_sha256_hex(value, field_name="claim_fingerprint")

    @field_validator("cited_receipt_ids", mode="before")
    @classmethod
    def _validate_cited_receipt_ids(cls, value: object) -> tuple[str, ...]:
        return _validate_sha256_tuple(value, field_name="cited_receipt_ids")

    @field_validator("cited_urls", mode="before")
    @classmethod
    def _validate_cited_urls(cls, value: object) -> tuple[str, ...]:
        if not isinstance(value, (tuple, list)):
            raise ViewportValidationError("cited_urls must be a sequence of origin-only URLs")
        items = cast("tuple[object, ...] | list[object]", value)
        return tuple(_enforce_public_origin_url(item) for item in items)

    @field_validator("cited_url_sha256s", mode="before")
    @classmethod
    def _validate_cited_url_sha256s(cls, value: object) -> tuple[str, ...]:
        return _validate_sha256_tuple(value, field_name="cited_url_sha256s")

    @field_validator("snippet_sha256s", mode="before")
    @classmethod
    def _validate_snippet_sha256s(cls, value: object) -> tuple[str, ...]:
        return _validate_sha256_tuple(value, field_name="snippet_sha256s")

    @model_validator(mode="after")
    def _seal_provenance(self) -> EvidenceGraphNode:
        self._provenance_seal = _issue_provenance_seal(
            "EvidenceGraphNode",
            self._provenance_fields(),
        )
        return self

    @field_serializer("claim_id")
    def _serialize_claim_id(self, value: str) -> str:
        return validate_public_id(value, kind="claim")

    @field_serializer("topic_id")
    def _serialize_topic_id(self, value: str) -> str:
        return validate_public_id(value, kind="topic")

    @field_serializer("agent_id")
    def _serialize_agent_id(self, value: str) -> str:
        return validate_public_id(value, kind="agent")

    @field_serializer("cohort")
    def _serialize_cohort(self, value: str) -> str:
        return validate_public_id(value, kind="cohort")

    @field_serializer("statement")
    def _serialize_statement(self, value: str) -> str:
        return scrub_secret_text(value)

    @field_serializer("claim_fingerprint")
    def _serialize_claim_fingerprint(self, value: str) -> str:
        return _validate_sha256_hex(value, field_name="claim_fingerprint")

    @field_serializer("cited_receipt_ids")
    def _serialize_cited_receipt_ids(self, value: tuple[str, ...]) -> tuple[str, ...]:
        return _validate_sha256_tuple(value, field_name="cited_receipt_ids")

    @field_serializer("cited_urls")
    def _serialize_cited_urls(self, value: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(_enforce_public_origin_url(item) for item in value)

    @field_serializer("cited_url_sha256s")
    def _serialize_cited_url_sha256s(self, value: tuple[str, ...]) -> tuple[str, ...]:
        return _validate_sha256_tuple(value, field_name="cited_url_sha256s")

    @field_serializer("snippet_sha256s")
    def _serialize_snippet_sha256s(self, value: tuple[str, ...]) -> tuple[str, ...]:
        return _validate_sha256_tuple(value, field_name="snippet_sha256s")

    @model_serializer(mode="wrap")
    def _serialize_with_provenance(
        self,
        handler: SerializerFunctionWrapHandler,
    ) -> object:
        serialized = handler(self)
        self.verify_provenance()
        return serialized


class AgentCitationStats(BaseModel):
    """Per-agent precision, novelty credit, and rejection/hallucination metrics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    agent_id: str
    cohort: str
    submitted_claims: int = Field(ge=0)
    quote_verified_claims: int = Field(ge=0)
    verified_claims: int = Field(ge=0)
    novel_claims: int = Field(ge=0)
    duplicate_claims: int = Field(ge=0)
    rejected_claims: int = Field(ge=0)
    hallucinated_claims: int = Field(ge=0)
    total_credit: float = Field(ge=0.0)
    verified_precision: float = Field(ge=0.0, le=1.0)
    rejection_rate: float = Field(ge=0.0, le=1.0)
    hallucination_rate: float = Field(ge=0.0, le=1.0)
    _provenance_seal: _ProvenanceSeal | None = PrivateAttr(default=None)

    def _provenance_fields(self) -> tuple[object, ...]:
        return (
            self.agent_id,
            self.cohort,
            self.submitted_claims,
            self.quote_verified_claims,
            self.verified_claims,
            self.novel_claims,
            self.duplicate_claims,
            self.rejected_claims,
            self.hallucinated_claims,
            self.total_credit,
            self.verified_precision,
            self.rejection_rate,
            self.hallucination_rate,
        )

    def verify_provenance(self) -> str:
        """Verify that this stats report was produced by the trusted oracle projection boundary."""
        return _verify_provenance_seal(
            self._provenance_seal,
            "AgentCitationStats",
            self._provenance_fields(),
        )

    @field_validator("agent_id", mode="before")
    @classmethod
    def _validate_agent_id(cls, value: object) -> str:
        return validate_public_id(value, kind="agent")

    @field_validator("cohort", mode="before")
    @classmethod
    def _validate_cohort(cls, value: object) -> str:
        return validate_public_id(value, kind="cohort")

    @model_validator(mode="after")
    def _seal_provenance(self) -> AgentCitationStats:
        self._provenance_seal = _issue_provenance_seal(
            "AgentCitationStats",
            self._provenance_fields(),
        )
        return self

    @field_serializer("agent_id")
    def _serialize_agent_id(self, value: str) -> str:
        return validate_public_id(value, kind="agent")

    @field_serializer("cohort")
    def _serialize_cohort(self, value: str) -> str:
        return validate_public_id(value, kind="cohort")

    @model_serializer(mode="wrap")
    def _serialize_with_provenance(
        self,
        handler: SerializerFunctionWrapHandler,
    ) -> object:
        serialized = handler(self)
        self.verify_provenance()
        return serialized


class CohortCitationStats(BaseModel):
    """Per-cohort aggregated verification precision and hallucination metrics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    cohort: str
    agent_count: int = Field(ge=0)
    submitted_claims: int = Field(ge=0)
    quote_verified_claims: int = Field(ge=0)
    verified_claims: int = Field(ge=0)
    novel_claims: int = Field(ge=0)
    duplicate_claims: int = Field(ge=0)
    rejected_claims: int = Field(ge=0)
    hallucinated_claims: int = Field(ge=0)
    total_credit: float = Field(ge=0.0)
    verified_precision: float = Field(ge=0.0, le=1.0)
    rejection_rate: float = Field(ge=0.0, le=1.0)
    hallucination_rate: float = Field(ge=0.0, le=1.0)
    _provenance_seal: _ProvenanceSeal | None = PrivateAttr(default=None)

    def _provenance_fields(self) -> tuple[object, ...]:
        return (
            self.cohort,
            self.agent_count,
            self.submitted_claims,
            self.quote_verified_claims,
            self.verified_claims,
            self.novel_claims,
            self.duplicate_claims,
            self.rejected_claims,
            self.hallucinated_claims,
            self.total_credit,
            self.verified_precision,
            self.rejection_rate,
            self.hallucination_rate,
        )

    def verify_provenance(self) -> str:
        """Verify that this stats report was produced by the trusted oracle projection boundary."""
        return _verify_provenance_seal(
            self._provenance_seal,
            "CohortCitationStats",
            self._provenance_fields(),
        )

    @field_validator("cohort", mode="before")
    @classmethod
    def _validate_cohort(cls, value: object) -> str:
        return validate_public_id(value, kind="cohort")

    @model_validator(mode="after")
    def _seal_provenance(self) -> CohortCitationStats:
        self._provenance_seal = _issue_provenance_seal(
            "CohortCitationStats",
            self._provenance_fields(),
        )
        return self

    @field_serializer("cohort")
    def _serialize_cohort(self, value: str) -> str:
        return validate_public_id(value, kind="cohort")

    @model_serializer(mode="wrap")
    def _serialize_with_provenance(
        self,
        handler: SerializerFunctionWrapHandler,
    ) -> object:
        serialized = handler(self)
        self.verify_provenance()
        return serialized


class EvidenceGraphExport(BaseModel):
    """Deterministic, origin-projected evidence graph summary with integrity hash.

    Public serialization invariants (enforced on BOTH direct construction and
    serialization via ``model_dump``, ``model_dump_json``, and
    ``to_canonical_json``):
    - Must be constructed via the trusted oracle projection boundary
      (:meth:`EvidenceGraphOracle.export_evidence_graph`), with verified
      provenance across the root export AND every nested node, verdict, and
      stats report.
    - Exported ``cited_urls`` must be origin-only (``scheme://host[:port]``).
    - All exported IDs/keys (``run_id``, ``claim_id``, ``topic_id``,
      ``agent_id``, ``cohort``) must be projected closed public identifiers
      (``pub:<kind>:<24-hex>``), and all receipt/snippet/URL digests must be
      canonical lowercase 64-hex SHA-256 digests.
    - Free-text scrubbing of ``statement`` and ``reason`` is best-effort
      hygiene only, not a confidentiality guarantee.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: int = 1
    run_id: str
    receipt_log_head_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    total_claims: int = Field(ge=0)
    verified_novel_claims: int = Field(ge=0)
    duplicate_claims: int = Field(ge=0)
    rejected_claims: int = Field(ge=0)
    total_credit: float = Field(ge=0.0)
    nodes: tuple[EvidenceGraphNode, ...]
    verdicts: tuple[CitationVerdict, ...]
    agent_stats: dict[str, AgentCitationStats]
    cohort_stats: dict[str, CohortCitationStats]
    graph_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    _provenance_seal: _ProvenanceSeal | None = PrivateAttr(default=None)

    def _provenance_fields(self) -> tuple[object, ...]:
        node_digests = tuple(node.verify_provenance() for node in self.nodes)
        verdict_digests = tuple(verdict.verify_provenance() for verdict in self.verdicts)
        agent_digests = tuple(
            (key, self.agent_stats[key].verify_provenance()) for key in sorted(self.agent_stats)
        )
        cohort_digests = tuple(
            (key, self.cohort_stats[key].verify_provenance()) for key in sorted(self.cohort_stats)
        )
        return (
            self.schema_version,
            self.run_id,
            self.receipt_log_head_sha256,
            self.total_claims,
            self.verified_novel_claims,
            self.duplicate_claims,
            self.rejected_claims,
            self.total_credit,
            node_digests,
            verdict_digests,
            agent_digests,
            cohort_digests,
            self.graph_sha256,
        )

    def verify_provenance(self) -> str:
        """Verify trusted projection provenance for this export and all nested reports."""
        return _verify_provenance_seal(
            self._provenance_seal,
            "EvidenceGraphExport",
            self._provenance_fields(),
        )

    @field_validator("run_id", mode="before")
    @classmethod
    def _validate_run_id(cls, value: object) -> str:
        return validate_public_id(value, kind="run")

    @field_validator("receipt_log_head_sha256", mode="before")
    @classmethod
    def _validate_head_sha256(cls, value: object) -> str:
        return _validate_sha256_hex(value, field_name="receipt_log_head_sha256")

    @field_validator("graph_sha256", mode="before")
    @classmethod
    def _validate_graph_sha256(cls, value: object) -> str:
        return _validate_sha256_hex(value, field_name="graph_sha256")

    @field_validator("nodes")
    @classmethod
    def _validate_nodes_provenance(
        cls, value: tuple[EvidenceGraphNode, ...]
    ) -> tuple[EvidenceGraphNode, ...]:
        for node in value:
            node.verify_provenance()
        return value

    @field_validator("verdicts")
    @classmethod
    def _validate_verdicts_provenance(
        cls, value: tuple[CitationVerdict, ...]
    ) -> tuple[CitationVerdict, ...]:
        for verdict in value:
            verdict.verify_provenance()
        return value

    @field_validator("agent_stats")
    @classmethod
    def _validate_agent_stats_keys(
        cls, value: dict[str, AgentCitationStats]
    ) -> dict[str, AgentCitationStats]:
        for key, stats in value.items():
            checked = validate_public_id(key, kind="agent")
            if checked != stats.agent_id:
                raise ViewportValidationError(
                    "agent_stats key must match projected AgentCitationStats.agent_id"
                )
            stats.verify_provenance()
        return value

    @field_validator("cohort_stats")
    @classmethod
    def _validate_cohort_stats_keys(
        cls, value: dict[str, CohortCitationStats]
    ) -> dict[str, CohortCitationStats]:
        for key, stats in value.items():
            checked = validate_public_id(key, kind="cohort")
            if checked != stats.cohort:
                raise ViewportValidationError(
                    "cohort_stats key must match projected CohortCitationStats.cohort"
                )
            stats.verify_provenance()
        return value

    @model_validator(mode="after")
    def _seal_provenance(self) -> EvidenceGraphExport:
        self._provenance_seal = _issue_provenance_seal(
            "EvidenceGraphExport",
            self._provenance_fields(),
        )
        return self

    @field_serializer("run_id")
    def _serialize_run_id(self, value: str) -> str:
        return validate_public_id(value, kind="run")

    @field_serializer("receipt_log_head_sha256")
    def _serialize_head_sha256(self, value: str) -> str:
        return _validate_sha256_hex(value, field_name="receipt_log_head_sha256")

    @field_serializer("graph_sha256")
    def _serialize_graph_sha256(self, value: str) -> str:
        return _validate_sha256_hex(value, field_name="graph_sha256")

    @field_serializer("agent_stats")
    def _serialize_agent_stats(
        self, value: dict[str, AgentCitationStats]
    ) -> dict[str, dict[str, object]]:
        out: dict[str, dict[str, object]] = {}
        for key, stats in value.items():
            checked = validate_public_id(key, kind="agent")
            dumped = stats.model_dump(mode="python")
            if dumped["agent_id"] != checked:
                raise ViewportValidationError(
                    "agent_stats key must match projected AgentCitationStats.agent_id"
                )
            out[checked] = dumped
        return out

    @field_serializer("cohort_stats")
    def _serialize_cohort_stats(
        self, value: dict[str, CohortCitationStats]
    ) -> dict[str, dict[str, object]]:
        out: dict[str, dict[str, object]] = {}
        for key, stats in value.items():
            checked = validate_public_id(key, kind="cohort")
            dumped = stats.model_dump(mode="python")
            if dumped["cohort"] != checked:
                raise ViewportValidationError(
                    "cohort_stats key must match projected CohortCitationStats.cohort"
                )
            out[checked] = dumped
        return out

    @model_serializer(mode="wrap")
    def _serialize_with_provenance(
        self,
        handler: SerializerFunctionWrapHandler,
    ) -> object:
        serialized = handler(self)
        self.verify_provenance()
        return serialized

    def to_canonical_json(self) -> str:
        """Render this export as deterministic canonical JSON."""
        return canonical_json(self)


class EvidenceGraphOracle:
    """Mechanical citation-hash quote attestor and claim oracle for OSINT swarms.

    Quote attestation (``quote_verified``) and claim verification
    (``claim_verified``) are evaluated separately. By default (when
    ``claim_verifier=None``), the oracle attests quotes ONLY and awards ZERO
    verified-claim credit; callers must configure an explicit trusted
    source-bound ``claim_verifier`` to award verified-claim credit. Syntactic
    novelty deduplication operates on ``(normalized_topic_id, normalized_statement)``.
    """

    def __init__(
        self,
        *,
        run_id: str,
        receipt_log: ProxyReceiptLog,
        allow_whitespace_normalization: bool = False,
        allow_http_error_citations: bool = False,
        min_snippet_chars: int = DEFAULT_MIN_SNIPPET_CHARS,
        min_snippet_tokens: int = DEFAULT_MIN_SNIPPET_TOKENS,
        claim_verifier: ClaimVerifier | None = None,
    ) -> None:
        self._run_id = validate_opaque_identifier(run_id, field_name="run_id")
        self._public_run_id = project_public_id("run", self._run_id)
        if min_snippet_chars < 4:
            raise ValueError("min_snippet_chars must be >= 4")
        if min_snippet_tokens < 2:
            raise ValueError("min_snippet_tokens must be >= 2")
        self._receipt_log = receipt_log
        self._allow_whitespace_normalization = allow_whitespace_normalization
        self._allow_http_error_citations = allow_http_error_citations
        self._min_snippet_chars = min_snippet_chars
        self._min_snippet_tokens = min_snippet_tokens
        self._claim_verifier = claim_verifier
        self._lock = threading.Lock()
        self._seen_fingerprints: dict[str, str] = {}
        self._verdicts: list[CitationVerdict] = []
        self._nodes: list[EvidenceGraphNode] = []

    @property
    def run_id(self) -> str:
        """Return the internal run identifier bound to this oracle."""
        return self._run_id

    @property
    def public_run_id(self) -> str:
        """Return the projected public run identifier emitted in verdicts and exports."""
        return self._public_run_id

    @property
    def verdicts(self) -> tuple[CitationVerdict, ...]:
        """Return all recorded verdicts (including rejections) in submission order."""
        with self._lock:
            return tuple(self._verdicts)

    def _reject(
        self,
        claim: EvidenceClaim,
        fingerprint: str,
        status: CitationStatus,
        reason: str,
        *,
        quote_verified: bool = False,
        verified_receipt_ids: tuple[str, ...] = (),
    ) -> CitationVerdict:
        with _trusted_projection_context():
            verdict = CitationVerdict(
                claim_id=project_public_id("claim", claim.claim_id),
                run_id=self._public_run_id,
                topic_id=project_public_id("topic", claim.topic_id),
                agent_id=project_public_id("agent", claim.agent_id),
                cohort=project_public_id("cohort", claim.cohort),
                accepted=False,
                quote_verified=quote_verified,
                claim_verified=False,
                verified=False,
                status=status,
                is_novel=False,
                credit_awarded=0.0,
                claim_fingerprint=fingerprint,
                verified_receipt_ids=verified_receipt_ids,
                reason=scrub_secret_text(reason),
            )
        self._verdicts.append(verdict)
        return verdict

    def _verify_citation(
        self, citation: CitationRef
    ) -> tuple[VerifiedCitation | None, CitationStatus | None, str]:
        if not citation.snippet or not citation.snippet.strip():
            return (
                None,
                CitationStatus.EMPTY_SNIPPET,
                "citation snippet must not be empty or whitespace",
            )

        trimmed_snippet = citation.snippet.strip()
        snippet_tokens = _TOKEN_RE.findall(trimmed_snippet)
        if (
            len(trimmed_snippet) < self._min_snippet_chars
            or len(snippet_tokens) < self._min_snippet_tokens
        ):
            return (
                None,
                CitationStatus.TRIVIAL_SNIPPET,
                f"citation snippet is too short or trivial "
                f"(min_chars={self._min_snippet_chars}, min_tokens={self._min_snippet_tokens})",
            )

        if _LOWERCASE_HEX_64_RE.fullmatch(citation.snippet_sha256) is None:
            return (
                None,
                CitationStatus.SNIPPET_HASH_MISMATCH,
                "citation snippet_sha256 must be canonical lowercase 64-hex SHA-256",
            )

        expected_snippet_hash = compute_snippet_sha256(citation.snippet)
        if citation.snippet_sha256 != expected_snippet_hash:
            return (
                None,
                CitationStatus.SNIPPET_HASH_MISMATCH,
                "citation snippet_sha256 does not match sha256(snippet)",
            )

        try:
            entry = self._receipt_log.get_verified_entry(citation.receipt_id)
        except ReceiptLogTamperedError:
            return (
                None,
                CitationStatus.RECEIPT_TAMPERED,
                "receipt log hash-chain or stored-text integrity verification failed",
            )

        if entry is None:
            return (
                None,
                CitationStatus.UNKNOWN_RECEIPT,
                "unknown receipt_id",
            )

        receipt = entry.receipt
        if receipt.run_id != self._run_id:
            return (
                None,
                CitationStatus.CROSS_RUN_RECEIPT,
                "receipt run_id does not match oracle run_id",
            )

        if citation.url not in (receipt.url, receipt.final_url):
            return (
                None,
                CitationStatus.URL_MISMATCH,
                "citation url does not match recorded receipt url or final_url",
            )

        try:
            safe_url = _project_export_url(citation.url)
            url_sha256 = compute_url_sha256(citation.url)
        except ViewportValidationError:
            return (
                None,
                CitationStatus.URL_MISMATCH,
                "citation url violates HTTP(S)-only URL projection policy",
            )

        if citation.ts_ms != receipt.ts_ms:
            return (
                None,
                CitationStatus.TIMESTAMP_MISMATCH,
                "citation ts_ms does not match recorded receipt ts_ms",
            )

        if receipt.status_code >= 400 and not self._allow_http_error_citations:
            return (
                None,
                CitationStatus.HTTP_ERROR_RECEIPT,
                f"cannot cite HTTP error receipt (status_code={receipt.status_code})",
            )

        if _contains_boundary_aware(entry.raw_text, citation.snippet):
            return (
                VerifiedCitation(
                    citation=citation,
                    receipt=receipt,
                    safe_url=safe_url,
                    url_sha256=url_sha256,
                    source_text=entry.raw_text,
                ),
                None,
                "ok",
            )

        if self._allow_whitespace_normalization:
            norm_lines = _normalize_lines_preserve_records(entry.raw_text)
            norm_snippet_lines = _normalize_lines_preserve_records(citation.snippet)
            if norm_snippet_lines and _contains_boundary_aware(norm_lines, norm_snippet_lines):
                return (
                    VerifiedCitation(
                        citation=citation,
                        receipt=receipt,
                        safe_url=safe_url,
                        url_sha256=url_sha256,
                        source_text=entry.raw_text,
                    ),
                    None,
                    "ok",
                )

        return (
            None,
            CitationStatus.UNVERIFIED_SNIPPET,
            "cited snippet was not found on token/record boundaries in proxy-recorded response",
        )

    def submit_claim(self, claim: EvidenceClaim) -> CitationVerdict:
        """Verify ``claim`` quotes and grounding against proxy receipts, then score novelty."""
        fingerprint = compute_claim_fingerprint(claim.topic_id, claim.statement)

        with self._lock:
            if not claim.statement or not claim.statement.strip():
                return self._reject(
                    claim,
                    fingerprint,
                    CitationStatus.EMPTY_CLAIM,
                    "claim statement must not be empty or whitespace",
                )
            if not claim.citations:
                return self._reject(
                    claim,
                    fingerprint,
                    CitationStatus.MISSING_CITATIONS,
                    "claim must attach at least one CitationRef",
                )

            verified_citations: list[VerifiedCitation] = []
            verified_receipt_ids: list[str] = []
            cited_urls: list[str] = []
            cited_url_sha256s: list[str] = []
            snippet_hashes: list[str] = []

            for citation in claim.citations:
                verified_cite, failure_status, failure_reason = self._verify_citation(citation)
                if failure_status is not None or verified_cite is None:
                    return self._reject(
                        claim,
                        fingerprint,
                        failure_status or CitationStatus.UNVERIFIED_SNIPPET,
                        failure_reason,
                    )
                verified_citations.append(verified_cite)
                verified_receipt_id = verified_cite.receipt.receipt_id
                if verified_receipt_id not in verified_receipt_ids:
                    verified_receipt_ids.append(verified_receipt_id)
                if verified_cite.safe_url not in cited_urls:
                    cited_urls.append(verified_cite.safe_url)
                if verified_cite.url_sha256 not in cited_url_sha256s:
                    cited_url_sha256s.append(verified_cite.url_sha256)
                snippet_hashes.append(compute_snippet_sha256(verified_cite.citation.snippet))

            if self._claim_verifier is None:
                return self._reject(
                    claim,
                    fingerprint,
                    CitationStatus.QUOTE_ATTESTED_ONLY,
                    "quote attested against proxy receipt; no trusted claim_verifier configured "
                    "so zero verified-claim credit awarded",
                    quote_verified=True,
                    verified_receipt_ids=tuple(verified_receipt_ids),
                )

            verified_tuple = tuple(verified_citations)
            is_claim_grounded = bool(self._claim_verifier(claim, verified_tuple))

            if not is_claim_grounded:
                return self._reject(
                    claim,
                    fingerprint,
                    CitationStatus.UNGROUNDED_CLAIM,
                    "quote attested against proxy receipt, but trusted claim verifier rejected "
                    "claim against full source text/context",
                    quote_verified=True,
                    verified_receipt_ids=tuple(verified_receipt_ids),
                )

            public_claim_id = project_public_id("claim", claim.claim_id)
            public_topic_id = project_public_id("topic", claim.topic_id)
            public_agent_id = project_public_id("agent", claim.agent_id)
            public_cohort_id = project_public_id("cohort", claim.cohort)

            first_public_claim_id = self._seen_fingerprints.get(fingerprint)
            if first_public_claim_id is None:
                self._seen_fingerprints[fingerprint] = public_claim_id
                is_novel = True
                credit = 1.0
                status = CitationStatus.VERIFIED_NOVEL
                reason = "verified novel claim"
            else:
                is_novel = False
                credit = 0.0
                status = CitationStatus.DUPLICATE_CLAIM
                reason = f"verified duplicate of claim {first_public_claim_id}"

            with _trusted_projection_context():
                verdict = CitationVerdict(
                    claim_id=public_claim_id,
                    run_id=self._public_run_id,
                    topic_id=public_topic_id,
                    agent_id=public_agent_id,
                    cohort=public_cohort_id,
                    accepted=True,
                    quote_verified=True,
                    claim_verified=True,
                    verified=True,
                    status=status,
                    is_novel=is_novel,
                    credit_awarded=credit,
                    claim_fingerprint=fingerprint,
                    verified_receipt_ids=tuple(verified_receipt_ids),
                    reason=reason,
                )
                node = EvidenceGraphNode(
                    claim_id=public_claim_id,
                    topic_id=public_topic_id,
                    agent_id=public_agent_id,
                    cohort=public_cohort_id,
                    statement=scrub_secret_text(claim.statement.strip()),
                    claim_fingerprint=fingerprint,
                    is_novel=is_novel,
                    credit_awarded=credit,
                    cited_receipt_ids=tuple(verified_receipt_ids),
                    cited_urls=tuple(cited_urls),
                    cited_url_sha256s=tuple(cited_url_sha256s),
                    snippet_sha256s=tuple(snippet_hashes),
                    submitted_ts_ms=claim.submitted_ts_ms,
                )
            self._verdicts.append(verdict)
            self._nodes.append(node)
            return verdict

    def export_evidence_graph(self) -> EvidenceGraphExport:
        """Export a deterministic, origin-projected evidence graph with SHA-256 hash."""
        with self._lock:
            verdicts = tuple(self._verdicts)
            nodes = tuple(self._nodes)
            head_hash = self._receipt_log.head_chain_sha256

        # Re-verify trusted provenance and origin-only URL invariants across every exported item.
        for verdict in verdicts:
            verdict.verify_provenance()
        for node in nodes:
            node.verify_provenance()
            for url in node.cited_urls:
                _enforce_public_origin_url(url)
        projected_nodes = nodes

        agent_buckets: dict[str, list[CitationVerdict]] = {}
        cohort_buckets: dict[str, list[CitationVerdict]] = {}
        cohort_agents: dict[str, set[str]] = {}

        novel_total = 0
        duplicate_total = 0
        rejected_total = 0
        credit_total = 0.0

        for verdict in verdicts:
            agent_buckets.setdefault(verdict.agent_id, []).append(verdict)
            cohort_buckets.setdefault(verdict.cohort, []).append(verdict)
            cohort_agents.setdefault(verdict.cohort, set()).add(verdict.agent_id)
            if verdict.status == CitationStatus.VERIFIED_NOVEL:
                novel_total += 1
            elif verdict.status == CitationStatus.DUPLICATE_CLAIM:
                duplicate_total += 1
            else:
                rejected_total += 1
            credit_total += verdict.credit_awarded

        agent_stats: dict[str, AgentCitationStats] = {}
        cohort_stats: dict[str, CohortCitationStats] = {}
        with _trusted_projection_context():
            for agent_id in sorted(agent_buckets):
                items = agent_buckets[agent_id]
                submitted = len(items)
                quote_verified_count = sum(1 for item in items if item.quote_verified)
                verified = sum(1 for item in items if item.claim_verified)
                novel = sum(1 for item in items if item.status == CitationStatus.VERIFIED_NOVEL)
                duplicate = sum(
                    1 for item in items if item.status == CitationStatus.DUPLICATE_CLAIM
                )
                rejected = submitted - verified
                hallucinated = sum(1 for item in items if item.status in _HALLUCINATION_STATUSES)
                credit = round(sum(item.credit_awarded for item in items), 6)
                agent_stats[agent_id] = AgentCitationStats(
                    agent_id=agent_id,
                    cohort=items[0].cohort,
                    submitted_claims=submitted,
                    quote_verified_claims=quote_verified_count,
                    verified_claims=verified,
                    novel_claims=novel,
                    duplicate_claims=duplicate,
                    rejected_claims=rejected,
                    hallucinated_claims=hallucinated,
                    total_credit=credit,
                    verified_precision=round(verified / submitted, 6) if submitted else 0.0,
                    rejection_rate=round(rejected / submitted, 6) if submitted else 0.0,
                    hallucination_rate=round(hallucinated / submitted, 6) if submitted else 0.0,
                )

            for cohort in sorted(cohort_buckets):
                items = cohort_buckets[cohort]
                submitted = len(items)
                quote_verified_count = sum(1 for item in items if item.quote_verified)
                verified = sum(1 for item in items if item.claim_verified)
                novel = sum(1 for item in items if item.status == CitationStatus.VERIFIED_NOVEL)
                duplicate = sum(
                    1 for item in items if item.status == CitationStatus.DUPLICATE_CLAIM
                )
                rejected = submitted - verified
                hallucinated = sum(1 for item in items if item.status in _HALLUCINATION_STATUSES)
                credit = round(sum(item.credit_awarded for item in items), 6)
                cohort_stats[cohort] = CohortCitationStats(
                    cohort=cohort,
                    agent_count=len(cohort_agents[cohort]),
                    submitted_claims=submitted,
                    quote_verified_claims=quote_verified_count,
                    verified_claims=verified,
                    novel_claims=novel,
                    duplicate_claims=duplicate,
                    rejected_claims=rejected,
                    hallucinated_claims=hallucinated,
                    total_credit=credit,
                    verified_precision=round(verified / submitted, 6) if submitted else 0.0,
                    rejection_rate=round(rejected / submitted, 6) if submitted else 0.0,
                    hallucination_rate=round(hallucinated / submitted, 6) if submitted else 0.0,
                )

        payload_for_hash: dict[str, object] = {
            "schema_version": 1,
            "run_id": self._public_run_id,
            "receipt_log_head_sha256": head_hash,
            "total_claims": len(verdicts),
            "verified_novel_claims": novel_total,
            "duplicate_claims": duplicate_total,
            "rejected_claims": rejected_total,
            "total_credit": round(credit_total, 6),
            "nodes": [node.model_dump(mode="python") for node in projected_nodes],
            "verdicts": [verdict.model_dump(mode="python") for verdict in verdicts],
            "agent_stats": {k: v.model_dump(mode="python") for k, v in agent_stats.items()},
            "cohort_stats": {k: v.model_dump(mode="python") for k, v in cohort_stats.items()},
        }
        graph_sha256 = hashlib.sha256(
            OSINT_EVIDENCE_GRAPH_DOMAIN.encode("utf-8")
            + b"\0"
            + canonical_json_bytes(payload_for_hash)
        ).hexdigest()

        with _trusted_projection_context():
            return EvidenceGraphExport(
                schema_version=1,
                run_id=self._public_run_id,
                receipt_log_head_sha256=head_hash,
                total_claims=len(verdicts),
                verified_novel_claims=novel_total,
                duplicate_claims=duplicate_total,
                rejected_claims=rejected_total,
                total_credit=round(credit_total, 6),
                nodes=projected_nodes,
                verdicts=verdicts,
                agent_stats=agent_stats,
                cohort_stats=cohort_stats,
                graph_sha256=graph_sha256,
            )
