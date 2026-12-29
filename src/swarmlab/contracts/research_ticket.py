"""Bounded public-page jobs and runner statements (not Witness receipts)."""

import re
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from swarmlab.contracts.hashing import canonical_sha256
from swarmlab.core.srps_harness_rsi import (
    lint_research_ticket_rules,
    validate_research_receipt_outcome,
)


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)


type Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
type Kind = Literal["research", "scrape"]
type Name = Annotated[str, Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_-]{0,63}$")]


class ResearchTicket(_Frozen):
    kind: Kind
    objective: str = Field(min_length=1, max_length=4096, pattern=r"\S")
    allowed_urls: tuple[Annotated[str, Field(max_length=4096)], ...] = Field(max_length=100)
    allowed_domains: tuple[Annotated[str, Field(max_length=253)], ...] = Field(
        default=(), max_length=100
    )
    max_fetches: int = Field(ge=1, le=100)
    max_budget_usd: float = Field(gt=0)
    max_agents: int = Field(ge=1)
    output_mode: Literal["markdown_brief", "structured_records"]
    required_fields: tuple[Name, ...] | None = Field(default=None, max_length=64)
    min_records: int | None = Field(default=None, ge=0, le=100)
    min_verified_citations: int | None = Field(default=None, ge=0, le=100)
    allow_followup_tickets: bool = False


class ResearchLint(_Frozen):
    errors: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.errors


_LABEL = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
_HOST = rf"(?:{_LABEL}\.)+(?![0-9]+(?:[:/?]|$)){_LABEL}"
_START = rf"https?://{_HOST}(?::(?:80|443))?(?:[/?][^\s#\\]*)?"


def lint_research_ticket(ticket: ResearchTicket) -> ResearchLint:
    """Accept only literal DNS names. No public suffix database or wildcard expansion."""
    # Compare default ports, empty paths and empty queries as the proxy will.
    starts: set[tuple[str, str, str]] = set()
    for url in ticket.allowed_urls:
        scheme, _, rest = url.partition("://")
        host, _, path = rest.partition("?")[0].partition("/")
        query = rest.partition("?")[2]
        starts.add(
            (
                scheme,
                host.removesuffix(":443" if scheme == "https" else ":80"),
                path + ("?" + query if query else ""),
            )
        )
    errors = lint_research_ticket_rules(
        kind=ticket.kind,
        output_mode=ticket.output_mode,
        has_urls=bool(ticket.allowed_urls),
        all_urls_valid=all(re.fullmatch(_START, url) for url in ticket.allowed_urls),
        all_domains_valid=all(re.fullmatch(_HOST, domain) for domain in ticket.allowed_domains),
        unique_starts=len(starts),
        max_fetches=ticket.max_fetches,
        min_verified_citations=ticket.min_verified_citations,
        required_fields=ticket.required_fields,
        min_records=ticket.min_records,
    )
    return ResearchLint(errors=errors)


class SkippedLink(_Frozen):
    url_sha256: Digest
    reason: str = Field(max_length=64)


class ResearchReceipt(_Frozen):
    kind: Kind
    run_id: str
    ticket_sha256: Digest
    passed: bool
    error: str | None
    artifact_sha256: Digest | None
    head_chain_sha256: Digest | None
    citation_verdict: Literal["not_checked", "failed", "QUOTE_ATTESTED_ONLY"]
    quote_attested: int = Field(ge=0)
    claim_truth_checked: Literal[False] = False
    schema_verdict: Literal["not_checked", "failed", "passed"]
    fetches: int = Field(ge=0)
    spend_usd: float = Field(ge=0)
    held_usd: float = Field(ge=0)
    skipped_links: tuple[SkippedLink, ...] = Field(default=(), max_length=100)
    omitted_skips: int = Field(default=0, ge=0)
    cut_pages: tuple[Digest, ...] = Field(default=(), max_length=100)
    draft_followups: tuple[ResearchTicket, ...] = Field(default=(), max_length=3)

    @model_validator(mode="after")
    def _check_outcome(self) -> Self:
        err = validate_research_receipt_outcome(
            kind=self.kind,
            passed=self.passed,
            has_error=self.error is not None and (self.passed or bool(self.error)),
            has_artifact=bool(self.artifact_sha256),
            has_head_chain=bool(self.head_chain_sha256),
            fetches=self.fetches,
            quote_attested=self.quote_attested,
            claim_truth_checked=self.claim_truth_checked,
            citation_verdict=self.citation_verdict,
            schema_verdict=self.schema_verdict,
            has_followups=bool(self.draft_followups),
        )
        if err is not None:
            raise ValueError(err)
        return self

    @property
    def content_sha256(self) -> str:
        return canonical_sha256(self)
