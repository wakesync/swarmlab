"""Bounded public-page jobs and runner statements (not Witness receipts)."""

import re
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from swarmlab.contracts.hashing import canonical_sha256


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
    errors: list[str] = []
    if not ticket.allowed_urls:
        errors.append("missing_urls")
    if any(not re.fullmatch(_START, url) for url in ticket.allowed_urls):
        errors.append("invalid_url")
    if any(not re.fullmatch(_HOST, domain) for domain in ticket.allowed_domains):
        errors.append("invalid_domain")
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
    if len(starts) > ticket.max_fetches:
        errors.append("fetch_limit")
    if ticket.kind == "research":
        if ticket.output_mode != "markdown_brief":
            errors.append("research_mode")
        if not ticket.min_verified_citations:
            errors.append("citation_minimum")
        if ticket.required_fields is not None or ticket.min_records is not None:
            errors.append("scrape_fields")
    else:
        if ticket.output_mode != "structured_records":
            errors.append("scrape_mode")
        if not ticket.min_records:
            errors.append("record_minimum")
        if not ticket.required_fields or len(set(ticket.required_fields)) != len(
            ticket.required_fields
        ):
            errors.append("invalid_fields")
        if ticket.min_verified_citations is not None:
            errors.append("research_fields")
    return ResearchLint(errors=tuple(sorted(errors)))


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
        if self.passed:
            if (
                self.error is not None
                or not self.artifact_sha256
                or not self.head_chain_sha256
                or not self.fetches
                or not self.quote_attested
                or self.citation_verdict != "QUOTE_ATTESTED_ONLY"
                or self.schema_verdict != ("passed" if self.kind == "scrape" else "not_checked")
            ):
                raise ValueError("incomplete evidence for passed job")
        elif not self.error or self.artifact_sha256 or self.draft_followups:
            raise ValueError("failed job needs an error and cannot publish")
        return self

    @property
    def content_sha256(self) -> str:
        return canonical_sha256(self)
