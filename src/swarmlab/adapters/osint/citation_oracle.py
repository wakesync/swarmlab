"""Anti-slop citation-verified evidence graph oracle for Arena #4 OSINT swarms.

Every claim submitted by an OSINT investigator agent must attach one or more
:class:`CitationRef` pointers to proxy-recorded :class:`ProxyReceipt` objects.
The oracle separates **quote verification** (``quote_verified``) from
**claim verification** (``claim_verified``) and verifies both fail-closed:

Quote verification (``quote_verified``):
- Safe opaque identifiers for ``run_id``, ``claim_id``, ``topic_id``,
  ``agent_id``, and ``cohort``.
- Non-empty claim statement, >= 1 citation, and non-trivial snippet meeting
  minimum character and token thresholds (default >= 12 chars, >= 2 tokens).
- Canonical lowercase 64-hex ``snippet_sha256`` matching
  ``sha256(snippet.encode("utf-8"))``.
- Atomic single-lock lookup against :meth:`ProxyReceiptLog.get_verified_entry`,
  verifying full hash-chain continuity, exact stored-text digest
  (``raw_text_sha256``), normalized digest, index membership (rejecting orphan
  entries and metadata-only or whitespace-only tampering), and ``run_id``.
- Citation ``url`` matches ``receipt.url`` or ``receipt.final_url`` and passes
  the strict HTTP(S)-only URL projection (no fallback to raw invalid URLs).
- Citation ``ts_ms`` matches ``receipt.ts_ms``, and receipt status is non-error
  (``status_code < 400`` unless explicitly allowed).
- Boundary-aware substring match against exact stored response text (or
  line-preserving horizontal-whitespace normalization when
  ``allow_whitespace_normalization=True``, never folding line/record
  boundaries silently).

Claim verification (``claim_verified``):
- Bare quote presence NEVER earns verified-claim credit.
- By default, deterministic claim grounding requires the normalized claim
  statement to match a boundary-aware contiguous span of a verified cited
  snippet (preventing unrelated statements, entity swaps, numeric mutations,
  or polarity flips from earning credit). Callers with structured extraction
  schemas may supply a deterministic ``claim_verifier`` callback.
- When ``quote_verified=True`` but ``claim_verified=False``, the oracle emits
  ``CitationStatus.UNGROUNDED_CLAIM`` with ``verified=False``,
  ``accepted=False``, and ``credit_awarded=0.0``.

Novelty scoring semantics:
- Verified claims receive Yukon-style marginal novelty credit keyed on exact
  syntactic deduplication of ``(normalized_topic_id, normalized_statement)``:
  first verified claim earns ``1.0`` (``verified_novel``), syntactic duplicates
  earn ``0.0`` (``duplicate_claim``). This is syntactic deduplication on the
  normalized claim key, not semantic/paraphrase deduplication.

Privacy note:
- Exported URLs use the single strict HTTP(S)-only projection (no userinfo,
  no query string, no fragment, secret path segments redacted) with no fallback
  to raw URL text.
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

from pydantic import BaseModel, ConfigDict, Field, field_validator

from swarmlab.adapters.osint.egress_proxy import (
    ProxyReceipt,
    ProxyReceiptLog,
    ReceiptLogTamperedError,
)
from swarmlab.adapters.osint.viewport import (
    ViewportValidationError,
    sanitize_url,
    scrub_secret_text,
    validate_opaque_identifier,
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
_HORIZONTAL_WS_RE = re.compile(r"[ \t\f\v]+")
_EDGE_PUNCT_RE = re.compile(r"^[\s.,;:!?\"'()\[\]{}]+|[\s.,;:!?\"'()\[\]{}]+$")
_LOWERCASE_HEX_64_RE = re.compile(r"^[0-9a-f]{64}$")
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


class CitationStatus(StrEnum):
    """Deterministic verification status for an OSINT evidence claim."""

    VERIFIED_NOVEL = "verified_novel"
    DUPLICATE_CLAIM = "duplicate_claim"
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
    """Collapse horizontal whitespace within each line while preserving newline record boundaries."""
    unified = text.replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(_HORIZONTAL_WS_RE.sub(" ", line).strip() for line in unified.split("\n"))


def _contains_boundary_aware(haystack: str, needle: str) -> bool:
    """Return True iff ``needle`` occurs in ``haystack`` on alphanumeric token boundaries."""
    if not needle:
        return False
    need_left = needle[0].isalnum()
    need_right = needle[-1].isalnum()
    start = 0
    needle_len = len(needle)
    haystack_len = len(haystack)
    while True:
        idx = haystack.find(needle, start)
        if idx == -1:
            return False
        left_ok = (not need_left) or idx == 0 or not haystack[idx - 1].isalnum()
        end = idx + needle_len
        right_ok = (not need_right) or end == haystack_len or not haystack[end].isalnum()
        if left_ok and right_ok:
            return True
        start = idx + 1


def compute_claim_fingerprint(topic_id: str, statement: str) -> str:
    """Return the canonical syntactic novelty fingerprint for ``(topic_id, statement)``."""
    norm_topic = _WHITESPACE_RE.sub(" ", topic_id.strip().lower())
    norm_statement = _normalize_claim_text(statement)
    return sha256_text(f"{norm_topic}\0{norm_statement}")


def _project_export_url(url: str) -> str:
    """Apply the single strict HTTP(S)-only URL projection with zero fallback to raw text."""
    return sanitize_url(url, reject_query_secrets=False, reject_query_or_fragment=False)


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
    """Citation whose quote has been mechanically attested against a verified receipt chain."""

    citation: CitationRef
    receipt: ProxyReceipt
    safe_url: str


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
    """Immutable verdict emitted by :class:`EvidenceGraphOracle` for each claim."""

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


class EvidenceGraphNode(BaseModel):
    """Sanitized verified claim node included in an exported evidence graph."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    claim_id: str
    topic_id: str
    agent_id: str
    cohort: str
    statement: str
    claim_fingerprint: str
    is_novel: bool
    credit_awarded: float
    cited_receipt_ids: tuple[str, ...]
    cited_urls: tuple[str, ...]
    snippet_sha256s: tuple[str, ...]
    submitted_ts_ms: int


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


class EvidenceGraphExport(BaseModel):
    """Deterministic, URL-projected evidence graph summary with integrity hash.

    Exported ``cited_urls`` enforce the strict HTTP(S)-only, userinfo/query/
    fragment-stripped URL projection. Exported IDs/labels are restricted to
    safe opaque identifiers. Free-text scrubbing of ``statement`` and
    ``reason`` is best-effort hygiene only, not a confidentiality guarantee.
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

    def to_canonical_json(self) -> str:
        """Render this export as deterministic canonical JSON."""
        return canonical_json(self)


def _default_claim_grounded(
    claim: EvidenceClaim,
    verified_citations: tuple[VerifiedCitation, ...],
    *,
    min_chars: int,
    min_tokens: int,
) -> bool:
    """Deterministically verify that ``claim.statement`` is directly grounded in a verified quote.

    Requires the normalized claim statement to meet minimum span thresholds and
    appear as a boundary-aware contiguous span within a single verified cited
    snippet (preserving line/record boundaries). This prevents unrelated
    statements, entity swaps, numeric fabrications, and negation flips from
    earning verified-claim credit from bare quote presence.
    """
    norm_statement = _normalize_claim_text(claim.statement)
    if len(norm_statement) < min_chars or len(_TOKEN_RE.findall(norm_statement)) < min_tokens:
        return False
    for verified in verified_citations:
        snippet_lines = _normalize_lines_preserve_records(verified.citation.snippet).lower()
        if _contains_boundary_aware(snippet_lines, norm_statement):
            return True
    return False


class EvidenceGraphOracle:
    """Mechanical citation-hash verifier and Yukon novelty scorer for OSINT swarms.

    Quote attestation (``quote_verified``) and claim grounding
    (``claim_verified``) are evaluated separately. Syntactic novelty
    deduplication operates on ``(normalized_topic_id, normalized_statement)``.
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
        """Return the run identifier bound to this oracle."""
        return self._run_id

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
        verdict = CitationVerdict(
            claim_id=claim.claim_id,
            run_id=self._run_id,
            topic_id=claim.topic_id,
            agent_id=claim.agent_id,
            cohort=claim.cohort,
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
                VerifiedCitation(citation=citation, receipt=receipt, safe_url=safe_url),
                None,
                "ok",
            )

        if self._allow_whitespace_normalization:
            norm_lines = _normalize_lines_preserve_records(entry.raw_text)
            norm_snippet_lines = _normalize_lines_preserve_records(citation.snippet)
            if norm_snippet_lines and _contains_boundary_aware(norm_lines, norm_snippet_lines):
                return (
                    VerifiedCitation(citation=citation, receipt=receipt, safe_url=safe_url),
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
                if citation.receipt_id not in verified_receipt_ids:
                    verified_receipt_ids.append(citation.receipt_id)
                if verified_cite.safe_url not in cited_urls:
                    cited_urls.append(verified_cite.safe_url)
                snippet_hashes.append(citation.snippet_sha256)

            verified_tuple = tuple(verified_citations)
            if self._claim_verifier is not None:
                is_claim_grounded = bool(self._claim_verifier(claim, verified_tuple))
            else:
                is_claim_grounded = _default_claim_grounded(
                    claim,
                    verified_tuple,
                    min_chars=self._min_snippet_chars,
                    min_tokens=self._min_snippet_tokens,
                )

            if not is_claim_grounded:
                return self._reject(
                    claim,
                    fingerprint,
                    CitationStatus.UNGROUNDED_CLAIM,
                    "quote attested against proxy receipt, but claim statement is not "
                    "deterministically grounded in the cited evidence",
                    quote_verified=True,
                    verified_receipt_ids=tuple(verified_receipt_ids),
                )

            first_claim_id = self._seen_fingerprints.get(fingerprint)
            if first_claim_id is None:
                self._seen_fingerprints[fingerprint] = claim.claim_id
                is_novel = True
                credit = 1.0
                status = CitationStatus.VERIFIED_NOVEL
                reason = "verified novel claim"
            else:
                is_novel = False
                credit = 0.0
                status = CitationStatus.DUPLICATE_CLAIM
                reason = f"verified duplicate of claim {first_claim_id}"

            verdict = CitationVerdict(
                claim_id=claim.claim_id,
                run_id=self._run_id,
                topic_id=claim.topic_id,
                agent_id=claim.agent_id,
                cohort=claim.cohort,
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
            self._verdicts.append(verdict)
            self._nodes.append(
                EvidenceGraphNode(
                    claim_id=claim.claim_id,
                    topic_id=claim.topic_id,
                    agent_id=claim.agent_id,
                    cohort=claim.cohort,
                    statement=scrub_secret_text(claim.statement.strip()),
                    claim_fingerprint=fingerprint,
                    is_novel=is_novel,
                    credit_awarded=credit,
                    cited_receipt_ids=tuple(verified_receipt_ids),
                    cited_urls=tuple(cited_urls),
                    snippet_sha256s=tuple(snippet_hashes),
                    submitted_ts_ms=claim.submitted_ts_ms,
                )
            )
            return verdict

    def export_evidence_graph(self) -> EvidenceGraphExport:
        """Export a deterministic, URL-projected evidence graph with SHA-256 hash."""
        with self._lock:
            verdicts = tuple(self._verdicts)
            nodes = tuple(self._nodes)
            head_hash = self._receipt_log.head_chain_sha256

        # Enforce strict URL projection invariant across every exported node.
        projected_nodes = tuple(
            node.model_copy(
                update={
                    "cited_urls": tuple(
                        sanitize_url(
                            url,
                            reject_query_secrets=True,
                            reject_query_or_fragment=True,
                        )
                        for url in node.cited_urls
                    )
                }
            )
            for node in nodes
        )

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
        for agent_id in sorted(agent_buckets):
            items = agent_buckets[agent_id]
            submitted = len(items)
            quote_verified_count = sum(1 for item in items if item.quote_verified)
            verified = sum(1 for item in items if item.claim_verified)
            novel = sum(1 for item in items if item.status == CitationStatus.VERIFIED_NOVEL)
            duplicate = sum(1 for item in items if item.status == CitationStatus.DUPLICATE_CLAIM)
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

        cohort_stats: dict[str, CohortCitationStats] = {}
        for cohort in sorted(cohort_buckets):
            items = cohort_buckets[cohort]
            submitted = len(items)
            quote_verified_count = sum(1 for item in items if item.quote_verified)
            verified = sum(1 for item in items if item.claim_verified)
            novel = sum(1 for item in items if item.status == CitationStatus.VERIFIED_NOVEL)
            duplicate = sum(1 for item in items if item.status == CitationStatus.DUPLICATE_CLAIM)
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
            "run_id": self._run_id,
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

        return EvidenceGraphExport(
            schema_version=1,
            run_id=self._run_id,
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
