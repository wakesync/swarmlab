"""Aggregate paired evaluation outcomes without publishing prompts or model replies."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from decimal import Decimal
from typing import Self, cast
from urllib.parse import urlsplit

from pydantic import Field, field_validator, model_validator

from ._eval_bounded import (
    MAX_DECIMAL_COST_USD,
    MAX_LATENCY_MS,
    MAX_SEED,
    MAX_TOKEN_COUNT,
    MIN_SEED,
    require_clean_text,
    require_finite_decimal,
    require_strict_int,
)
from .eval_client import StrictRecord as _Score
from .eval_suite import MAX_TASKS, CohortEvalResult, EvalTaskOutcome, PairedABEvalResult

_MAX_URL_CHARS = 2048
MAX_LABEL_CHARS = 256
MAX_CATEGORIES = MAX_TASKS
MAX_TOTAL_TOKENS = MAX_TASKS * MAX_TOKEN_COUNT
MAX_TOTAL_COST_USD = MAX_DECIMAL_COST_USD * MAX_TASKS
MAX_SCORECARD_MARKDOWN_BYTES = 4 * 1024 * 1024
_EXACT_MCNEMAR_MAX_N = 1022


class EvalMetrics(_Score):
    task_count: int = Field(ge=1, le=MAX_TASKS)
    pass_rate: float = Field(ge=0, le=1)
    refusal_rate: float = Field(ge=0, le=1)
    error_rate: float = Field(ge=0, le=1)
    anti_vacuity_fail_rate: float = Field(ge=0, le=1)
    p50_latency_ms: float | None = Field(ge=0, le=MAX_LATENCY_MS)
    p95_latency_ms: float | None = Field(ge=0, le=MAX_LATENCY_MS)
    total_prompt_tokens: int = Field(ge=0, le=MAX_TOTAL_TOKENS)
    total_completion_tokens: int = Field(ge=0, le=MAX_TOTAL_TOKENS)
    total_cost_usd: Decimal | None = Field(ge=0, le=MAX_TOTAL_COST_USD)

    @field_validator("total_cost_usd")
    @classmethod
    def validate_total_cost(cls, value: Decimal | None) -> Decimal | None:
        if value is None:
            return None
        return require_finite_decimal(
            "total_cost_usd", value, low=Decimal(0), high=MAX_TOTAL_COST_USD
        )

    @model_validator(mode="after")
    def validate_latency_order(self) -> Self:
        if (self.p50_latency_ms is None) != (self.p95_latency_ms is None):
            raise ValueError("latency percentiles must both be present or absent")
        if (
            self.p50_latency_ms is not None
            and self.p95_latency_ms is not None
            and self.p50_latency_ms > self.p95_latency_ms
        ):
            raise ValueError("p50_latency_ms cannot exceed p95_latency_ms")
        return self


class CategoryMetrics(EvalMetrics):
    category: str = Field(min_length=1, max_length=MAX_LABEL_CHARS)

    @field_validator("category")
    @classmethod
    def validate_category(cls, value: str) -> str:
        return require_clean_text(
            "category",
            value,
            min_chars=1,
            max_chars=MAX_LABEL_CHARS,
            max_bytes=MAX_LABEL_CHARS * 4,
            allow_nul=False,
        )


class CohortScorecard(EvalMetrics):
    model_id: str = Field(min_length=1, max_length=MAX_LABEL_CHARS)
    per_category: tuple[CategoryMetrics, ...] = Field(min_length=1, max_length=MAX_CATEGORIES)

    @field_validator("model_id")
    @classmethod
    def validate_model_id(cls, value: str) -> str:
        return require_clean_text(
            "model_id",
            value,
            min_chars=1,
            max_chars=MAX_LABEL_CHARS,
            max_bytes=MAX_LABEL_CHARS * 4,
            allow_nul=False,
        )

    @model_validator(mode="after")
    def validate_categories(self) -> Self:
        if len({c.category for c in self.per_category}) != len(self.per_category):
            raise ValueError("duplicate category in scorecard")
        if sum(c.task_count for c in self.per_category) != self.task_count:
            raise ValueError("category task counts do not match cohort task_count")
        return self


class PairedMetrics(_Score):
    pass_rate_delta: float = Field(ge=-1, le=1)
    refusal_rate_delta: float = Field(ge=-1, le=1)
    both_passed: int = Field(ge=0, le=MAX_TASKS)
    primary_only_passed: int = Field(ge=0, le=MAX_TASKS)
    baseline_only_passed: int = Field(ge=0, le=MAX_TASKS)
    neither_passed: int = Field(ge=0, le=MAX_TASKS)
    mcnemar_p_value: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def validate_totals(self) -> Self:
        total = (
            self.both_passed
            + self.primary_only_passed
            + self.baseline_only_passed
            + self.neither_passed
        )
        if not 1 <= total <= MAX_TASKS:
            raise ValueError("invalid paired task total")
        expected_delta = (self.primary_only_passed - self.baseline_only_passed) / total
        if not math.isclose(self.pass_rate_delta, expected_delta, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError("pass_rate_delta does not match paired counts")
        expected_p = _mcnemar(self.primary_only_passed, self.baseline_only_passed)
        if not math.isclose(self.mcnemar_p_value, expected_p, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError("mcnemar_p_value does not match paired counts")
        return self


def _https_url(value: str | None) -> str | None:
    if value is None:
        return None
    if type(value) is not str:
        raise ValueError("expected an HTTPS replay URL")
    if len(value) > _MAX_URL_CHARS:
        raise ValueError("oversize replay URL")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("expected an HTTPS replay URL") from None
    try:
        url = urlsplit(value)
        port = url.port
    except ValueError:
        raise ValueError("expected an HTTPS replay URL") from None
    if (
        not value.startswith("https://")
        or not url.hostname
        or url.username is not None
        or port == 0
        or any(c.isspace() or ord(c) < 32 or ord(c) == 127 or c in '<>\\`"' for c in value)
    ):
        raise ValueError("expected an HTTPS replay URL")
    return value


class EvalScorecard(_Score):
    suite_id: str = Field(min_length=1, max_length=MAX_LABEL_CHARS)
    suite_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    base_seed: int = Field(ge=MIN_SEED, le=MAX_SEED)
    primary: CohortScorecard
    baseline: CohortScorecard | None
    paired: PairedMetrics | None
    replay_url: str | None = None

    @field_validator("suite_id")
    @classmethod
    def validate_suite_id(cls, value: str) -> str:
        return require_clean_text(
            "suite_id",
            value,
            min_chars=1,
            max_chars=MAX_LABEL_CHARS,
            max_bytes=MAX_LABEL_CHARS * 4,
            allow_nul=False,
        )

    @field_validator("replay_url")
    @classmethod
    def validate_replay_url(cls, value: str | None) -> str | None:
        return _https_url(value)

    @model_validator(mode="after")
    def validate_cohorts(self) -> Self:
        if (self.baseline is None) != (self.paired is None):
            raise ValueError("baseline and paired metrics must both be present or absent")
        if self.baseline is not None and self.paired is not None:
            paired_total = (
                self.paired.both_passed
                + self.paired.primary_only_passed
                + self.paired.baseline_only_passed
                + self.paired.neither_passed
            )
            if (
                self.primary.task_count != self.baseline.task_count
                or paired_total != self.primary.task_count
            ):
                raise ValueError("cohort and paired task counts do not match")
        return self


def _metrics(rows: tuple[EvalTaskOutcome, ...]) -> EvalMetrics:
    # Use every assigned task for rates, but never invent latency or billing data.
    count = len(rows)
    latencies = sorted(o.latency_ms for o in rows if o.latency_ms is not None)
    costs = [o.cost_usd for o in rows if o.cost_usd is not None]

    def percentile(q: float) -> float | None:
        return latencies[math.ceil(q * len(latencies)) - 1] if latencies else None

    return EvalMetrics(
        task_count=count,
        pass_rate=sum(o.passed for o in rows) / count,
        refusal_rate=sum(o.refused for o in rows) / count,
        error_rate=sum(o.error_kind is not None for o in rows) / count,
        anti_vacuity_fail_rate=sum(o.anti_vacuity_failed for o in rows) / count,
        p50_latency_ms=percentile(0.5),
        p95_latency_ms=percentile(0.95),
        total_prompt_tokens=sum(o.prompt_tokens for o in rows),
        total_completion_tokens=sum(o.completion_tokens for o in rows),
        total_cost_usd=sum(costs, Decimal(0)) if len(costs) == count else None,
    )


def _cohort(group: CohortEvalResult) -> CohortScorecard:
    buckets: defaultdict[str, list[EvalTaskOutcome]] = defaultdict(list)
    for o in group.outcomes:
        buckets[o.category].append(o)
    return CohortScorecard(
        **_metrics(group.outcomes).model_dump(),
        model_id=group.model_id,
        per_category=tuple(
            CategoryMetrics(category=k, **_metrics(tuple(v)).model_dump())
            for k, v in sorted(buckets.items())
        ),
    )


def _mcnemar(primary_only: int, baseline_only: int) -> float:
    require_strict_int("primary_only", primary_only, 0, MAX_TASKS)
    require_strict_int("baseline_only", baseline_only, 0, MAX_TASKS)
    n = primary_only + baseline_only
    if abs(primary_only - baseline_only) <= 1:
        return 1.0
    k_max = min(primary_only, baseline_only)
    if n <= _EXACT_MCNEMAR_MAX_N:
        tail = sum(math.comb(n, k) for k in range(k_max + 1))
        return min(1.0, (2 * tail) / (1 << n))
    # Avoid float(1 << n) OverflowError for large discordant counts (> 1022).
    log_n_fact = math.lgamma(n + 1)
    log_denom = n * math.log(2.0)
    log_terms = [
        log_n_fact - math.lgamma(k + 1) - math.lgamma(n - k + 1) - log_denom
        for k in range(k_max + 1)
    ]
    max_log = max(log_terms)
    log_two_sided = (
        max_log + math.log(sum(math.exp(term - max_log) for term in log_terms)) + math.log(2.0)
    )
    if log_two_sided >= 0.0:
        return 1.0
    value = math.exp(log_two_sided)
    if not math.isfinite(value):
        return 1.0
    return min(1.0, max(0.0, value))


def build_eval_scorecard(
    run: PairedABEvalResult, *, replay_url: str | None = None
) -> EvalScorecard:
    if not isinstance(cast(object, run), PairedABEvalResult):
        raise ValueError("expected PairedABEvalResult")
    # model_copy skips validation, so never score a record that was not checked again.
    run = PairedABEvalResult.model_validate(run.model_dump(warnings=False))
    primary = _cohort(run.primary)
    baseline = _cohort(run.baseline) if run.baseline else None
    paired = None
    if baseline:
        pairs = run.pairs
        both = sum(o.primary_passed and o.baseline_passed for o in pairs)
        p = sum(o.primary_passed and not o.baseline_passed for o in pairs)
        b = sum(o.baseline_passed and not o.primary_passed for o in pairs)
        paired = PairedMetrics(
            pass_rate_delta=(p - b) / len(pairs),
            refusal_rate_delta=primary.refusal_rate - baseline.refusal_rate,
            both_passed=both,
            primary_only_passed=p,
            baseline_only_passed=b,
            neither_passed=len(pairs) - both - p - b,
            mcnemar_p_value=_mcnemar(p, b),
        )
    return EvalScorecard(
        suite_id=run.suite_id,
        suite_sha256=run.suite_sha256,
        base_seed=run.base_seed,
        primary=primary,
        baseline=baseline,
        paired=paired,
        replay_url=replay_url,
    )


def _label(text: str) -> str:
    cleaned = require_clean_text("label", text, max_chars=MAX_LABEL_CHARS, allow_nul=False)
    return re.sub(r"[^\w. /-]", "_", " ".join(cleaned.split()))


def _metric_row(name: str, row: EvalMetrics) -> str:
    def ms(v: float | None) -> str:
        return "n/a" if v is None else f"{v:.1f}"

    cost = "unknown" if row.total_cost_usd is None else f"{row.total_cost_usd:.6f}"
    return (
        f"| {_label(name)} | {row.task_count} | {row.pass_rate:.1%} | {row.refusal_rate:.1%} | {row.error_rate:.1%} | "
        f"{row.anti_vacuity_fail_rate:.1%} | {ms(row.p50_latency_ms)} | {ms(row.p95_latency_ms)} | {row.total_prompt_tokens} | {row.total_completion_tokens} | {cost} |"
    )


def render_scorecard_markdown(scorecard: EvalScorecard, *, replay_url: str | None = None) -> str:
    if not isinstance(cast(object, scorecard), EvalScorecard):
        raise ValueError("expected EvalScorecard")
    scorecard = EvalScorecard.model_validate(scorecard.model_dump(warnings=False))
    url = _https_url(replay_url if replay_url is not None else scorecard.replay_url)
    lines = [
        f"# Eval scorecard: {_label(scorecard.suite_id)}",
        "",
        f"Suite SHA-256: `{_label(scorecard.suite_sha256)}`",
        f"Base seed: {scorecard.base_seed}",
    ]
    for label, group in (("Primary", scorecard.primary), ("Baseline", scorecard.baseline)):
        if group is None:
            continue
        lines += [
            "",
            f"## {label}: {_label(group.model_id)}",
            "",
            "| Category | Tasks | Pass | Refusal | Error | Vacuous | p50 ms | p95 ms | Input tokens | Output tokens | USD |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            _metric_row("All", group),
        ]
        lines.extend(_metric_row(row.category, row) for row in group.per_category)
    if (paired := scorecard.paired) is not None:
        lines += [
            "",
            "## Paired comparison (primary minus baseline)",
            "",
            f"- Pass rate delta: {100 * paired.pass_rate_delta:+.1f} percentage points",
            f"- Refusal rate delta: {100 * paired.refusal_rate_delta:+.1f} percentage points",
            f"- Both passed: {paired.both_passed}; primary only: {paired.primary_only_passed}; baseline only: {paired.baseline_only_passed}; neither: {paired.neither_passed}",
            f"- Exact two-sided McNemar p-value: {paired.mcnemar_p_value:.6g}",
        ]
    if url:
        lines += ["", f"Replay: <{url}>"]
    rendered = "\n".join(lines) + "\n"
    if len(rendered.encode("utf-8")) > MAX_SCORECARD_MARKDOWN_BYTES:
        raise ValueError("oversize scorecard markdown")
    return rendered
