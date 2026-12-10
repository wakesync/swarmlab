"""Anti-slop citation-verified evidence graph oracle for Arena #4 OSINT swarms.

Every claim submitted by an OSINT investigator agent must attach one or more
:class:`CitationRef` pointers to proxy-recorded :class:`ProxyReceipt` objects.
The oracle mechanically verifies every citation fail-closed:

- Non-empty claim statement, non-empty topic, non-empty snippet, >= 1 citation.
- Receipt exists in the proxy receipt log and belongs to the same ``run_id``
  (prevents cross-run receipt replay).
- Citation ``url`` matches ``receipt.url`` or ``receipt.final_url``.
- Citation ``ts_ms`` matches ``receipt.ts_ms``.
- Citation ``snippet_sha256`` matches ``sha256(snippet.encode("utf-8"))``.
- Receipt HTTP status code is not an error (``status_code < 400`` unless
  explicitly permitted by policy).
- Stored receipt text digest matches ``receipt.normalized_text_sha256`` (fail
  closed if the receipt log has been tampered with).
- Snippet appears verbatim in the proxy-recorded response body (or after
  canonical whitespace collapse when ``allow_whitespace_normalization=True``).

Verified claims receive Yukon-style marginal novelty credit per ``topic_id``:
the first verified novel claim earns ``1.0`` credit; duplicate verified claims
earn ``0.0`` (``status="duplicate_claim"``). Negative/rejected submissions are
retained as evidence for per-agent and per-cohort precision and hallucination
metrics.
"""

from __future__ import annotations

import hashlib
import re
import threading
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from swarmlab.adapters.osint.egress_proxy import (
    ProxyReceipt,
    ProxyReceiptLog,
    normalize_response_text,
)
from swarmlab.adapters.osint.viewport import (
    ViewportValidationError,
    sanitize_url,
    scrub_secret_text,
)
from swarmlab.contracts.hashing import canonical_json, canonical_json_bytes, sha256_text

__all__ = [
    "OSINT_EVIDENCE_GRAPH_DOMAIN",
    "AgentCitationStats",
    "CitationRef",
    "CitationStatus",
    "CitationVerdict",
    "CohortCitationStats",
    "EvidenceClaim",
    "EvidenceGraphExport",
    "EvidenceGraphNode",
    "EvidenceGraphOracle",
    "compute_claim_fingerprint",
    "compute_snippet_sha256",
]

OSINT_EVIDENCE_GRAPH_DOMAIN = "swarmlab:osint-evidence-graph:v1"

_WHITESPACE_RE = re.compile(r"\s+")
_EDGE_PUNCT_RE = re.compile(r"^[\s.,;:!?\"'()\[\]{}]+|[\s.,;:!?\"'()\[\]{}]+$")


class CitationStatus(StrEnum):
    """Deterministic verification status for an OSINT evidence claim."""

    VERIFIED_NOVEL = "verified_novel"
    DUPLICATE_CLAIM = "duplicate_claim"
    EMPTY_CLAIM = "empty_claim"
    MISSING_CITATIONS = "missing_citations"
    EMPTY_SNIPPET = "empty_snippet"
    UNKNOWN_RECEIPT = "unknown_receipt"
    CROSS_RUN_RECEIPT = "cross_run_receipt"
    URL_MISMATCH = "url_mismatch"
    TIMESTAMP_MISMATCH = "timestamp_mismatch"
    SNIPPET_HASH_MISMATCH = "snippet_hash_mismatch"
    HTTP_ERROR_RECEIPT = "http_error_receipt"
    RECEIPT_TAMPERED = "receipt_tampered"
    UNVERIFIED_SNIPPET = "unverified_snippet"


_HALLUCINATION_STATUSES: frozenset[CitationStatus] = frozenset(
    {
        CitationStatus.UNKNOWN_RECEIPT,
        CitationStatus.CROSS_RUN_RECEIPT,
        CitationStatus.URL_MISMATCH,
        CitationStatus.TIMESTAMP_MISMATCH,
        CitationStatus.SNIPPET_HASH_MISMATCH,
        CitationStatus.UNVERIFIED_SNIPPET,
    }
)


def compute_snippet_sha256(snippet: str) -> str:
    """Return the lowercase hex SHA-256 digest of ``snippet`` encoded as UTF-8."""
    return hashlib.sha256(snippet.encode("utf-8")).hexdigest()


def _normalize_claim_text(statement: str) -> str:
    collapsed = _WHITESPACE_RE.sub(" ", statement.strip().lower())
    return _EDGE_PUNCT_RE.sub("", collapsed)


def compute_claim_fingerprint(topic_id: str, statement: str) -> str:
    """Return the canonical novelty fingerprint for ``(topic_id, statement)``."""
    norm_topic = _WHITESPACE_RE.sub(" ", topic_id.strip().lower())
    norm_statement = _normalize_claim_text(statement)
    return sha256_text(f"{norm_topic}\0{norm_statement}")


def _safe_export_url(url: str) -> str:
    try:
        return sanitize_url(url, reject_query_secrets=False)
    except ViewportValidationError:
        return scrub_secret_text(url)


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


class CitationVerdict(BaseModel):
    """Immutable verdict emitted by :class:`EvidenceGraphOracle` for each claim."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    claim_id: str
    run_id: str
    topic_id: str
    agent_id: str
    cohort: str
    accepted: bool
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
    """Deterministic, credential-scrubbed evidence graph summary with integrity hash."""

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


class EvidenceGraphOracle:
    """Mechanical citation-hash verifier and Yukon novelty scorer for OSINT swarms."""

    def __init__(
        self,
        *,
        run_id: str,
        receipt_log: ProxyReceiptLog,
        allow_whitespace_normalization: bool = False,
        allow_http_error_citations: bool = False,
    ) -> None:
        if not run_id.strip():
            raise ValueError("run_id must be non-empty")
        self._run_id = run_id
        self._receipt_log = receipt_log
        self._allow_whitespace_normalization = allow_whitespace_normalization
        self._allow_http_error_citations = allow_http_error_citations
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
    ) -> CitationVerdict:
        verdict = CitationVerdict(
            claim_id=claim.claim_id,
            run_id=self._run_id,
            topic_id=claim.topic_id,
            agent_id=claim.agent_id,
            cohort=claim.cohort,
            accepted=False,
            verified=False,
            status=status,
            is_novel=False,
            credit_awarded=0.0,
            claim_fingerprint=fingerprint,
            verified_receipt_ids=(),
            reason=scrub_secret_text(reason),
        )
        self._verdicts.append(verdict)
        return verdict

    def _verify_citation(self, citation: CitationRef) -> tuple[CitationStatus | None, str]:
        if not citation.snippet or not citation.snippet.strip():
            return CitationStatus.EMPTY_SNIPPET, "citation snippet must not be empty or whitespace"

        expected_snippet_hash = compute_snippet_sha256(citation.snippet)
        if citation.snippet_sha256.strip().lower() != expected_snippet_hash:
            return (
                CitationStatus.SNIPPET_HASH_MISMATCH,
                "citation snippet_sha256 does not match sha256(snippet)",
            )

        receipt = self._receipt_log.get_receipt(citation.receipt_id)
        if receipt is None:
            return (
                CitationStatus.UNKNOWN_RECEIPT,
                f"unknown receipt_id {citation.receipt_id!r}",
            )

        if receipt.run_id != self._run_id:
            return (
                CitationStatus.CROSS_RUN_RECEIPT,
                f"receipt run_id {receipt.run_id!r} does not match oracle run_id {self._run_id!r}",
            )

        if citation.url not in (receipt.url, receipt.final_url):
            return (
                CitationStatus.URL_MISMATCH,
                "citation url does not match recorded receipt url or final_url",
            )

        if citation.ts_ms != receipt.ts_ms:
            return (
                CitationStatus.TIMESTAMP_MISMATCH,
                f"citation ts_ms {citation.ts_ms} does not match receipt ts_ms {receipt.ts_ms}",
            )

        if receipt.status_code >= 400 and not self._allow_http_error_citations:
            return (
                CitationStatus.HTTP_ERROR_RECEIPT,
                f"cannot cite HTTP error receipt (status_code={receipt.status_code})",
            )

        stored_text = self._receipt_log.get_text(receipt.receipt_id)
        if stored_text is None:
            return (
                CitationStatus.RECEIPT_TAMPERED,
                "stored response text missing for receipt",
            )

        actual_norm_text = normalize_response_text(stored_text)
        if sha256_text(actual_norm_text) != receipt.normalized_text_sha256:
            return (
                CitationStatus.RECEIPT_TAMPERED,
                "stored response text digest does not match receipt normalized_text_sha256",
            )

        if citation.snippet in stored_text:
            return None, "ok"

        if self._allow_whitespace_normalization:
            norm_snippet = normalize_response_text(citation.snippet)
            if norm_snippet and norm_snippet in actual_norm_text:
                return None, "ok"

        return (
            CitationStatus.UNVERIFIED_SNIPPET,
            "cited snippet was not found in proxy-recorded response body",
        )

    def submit_claim(self, claim: EvidenceClaim) -> CitationVerdict:
        """Verify ``claim`` against proxy receipts and award marginal novelty credit."""
        fingerprint = compute_claim_fingerprint(claim.topic_id, claim.statement)

        with self._lock:
            if not claim.statement or not claim.statement.strip():
                return self._reject(
                    claim,
                    fingerprint,
                    CitationStatus.EMPTY_CLAIM,
                    "claim statement must not be empty or whitespace",
                )
            if not claim.topic_id.strip():
                return self._reject(
                    claim,
                    fingerprint,
                    CitationStatus.EMPTY_CLAIM,
                    "claim topic_id must not be empty or whitespace",
                )
            if not claim.citations:
                return self._reject(
                    claim,
                    fingerprint,
                    CitationStatus.MISSING_CITATIONS,
                    "claim must attach at least one CitationRef",
                )

            verified_receipt_ids: list[str] = []
            cited_urls: list[str] = []
            snippet_hashes: list[str] = []

            for citation in claim.citations:
                failure_status, failure_reason = self._verify_citation(citation)
                if failure_status is not None:
                    return self._reject(claim, fingerprint, failure_status, failure_reason)
                if citation.receipt_id not in verified_receipt_ids:
                    verified_receipt_ids.append(citation.receipt_id)
                safe_url = _safe_export_url(citation.url)
                if safe_url not in cited_urls:
                    cited_urls.append(safe_url)
                snippet_hashes.append(citation.snippet_sha256.strip().lower())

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
        """Export a deterministic, credential-scrubbed evidence graph with SHA-256 hash."""
        with self._lock:
            verdicts = tuple(self._verdicts)
            nodes = tuple(self._nodes)
            head_hash = self._receipt_log.head_chain_sha256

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
            verified = sum(1 for item in items if item.verified)
            novel = sum(1 for item in items if item.status == CitationStatus.VERIFIED_NOVEL)
            duplicate = sum(1 for item in items if item.status == CitationStatus.DUPLICATE_CLAIM)
            rejected = submitted - verified
            hallucinated = sum(1 for item in items if item.status in _HALLUCINATION_STATUSES)
            credit = round(sum(item.credit_awarded for item in items), 6)
            agent_stats[agent_id] = AgentCitationStats(
                agent_id=agent_id,
                cohort=items[0].cohort,
                submitted_claims=submitted,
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
            verified = sum(1 for item in items if item.verified)
            novel = sum(1 for item in items if item.status == CitationStatus.VERIFIED_NOVEL)
            duplicate = sum(1 for item in items if item.status == CitationStatus.DUPLICATE_CLAIM)
            rejected = submitted - verified
            hallucinated = sum(1 for item in items if item.status in _HALLUCINATION_STATUSES)
            credit = round(sum(item.credit_awarded for item in items), 6)
            cohort_stats[cohort] = CohortCitationStats(
                cohort=cohort,
                agent_count=len(cohort_agents[cohort]),
                submitted_claims=submitted,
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
            "nodes": [node.model_dump(mode="python") for node in nodes],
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
            nodes=nodes,
            verdicts=verdicts,
            agent_stats=agent_stats,
            cohort_stats=cohort_stats,
            graph_sha256=graph_sha256,
        )
