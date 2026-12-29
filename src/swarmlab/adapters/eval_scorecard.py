"""Aggregate paired evaluation outcomes without publishing prompts or model replies."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from decimal import Decimal
from urllib.parse import urlsplit

from pydantic import Field, field_validator

from .eval_client import StrictRecord as _Score
from .eval_suite import CohortEvalResult, EvalTaskOutcome, PairedABEvalResult

_MAX_URL_CHARS = 2048


class EvalMetrics(_Score):
    task_count: int = Field(ge=1)
    pass_rate: float = Field(ge=0, le=1)
    refusal_rate: float = Field(ge=0, le=1)
    error_rate: float = Field(ge=0, le=1)
    anti_vacuity_fail_rate: float = Field(ge=0, le=1)
    p50_latency_ms: float | None = Field(ge=0)
    p95_latency_ms: float | None = Field(ge=0)
    total_prompt_tokens: int = Field(ge=0)
    total_completion_tokens: int = Field(ge=0)
    total_cost_usd: Decimal | None = Field(ge=0)


class CategoryMetrics(EvalMetrics):
    category: str


class CohortScorecard(EvalMetrics):
    model_id: str
    per_category: tuple[CategoryMetrics, ...]


class PairedMetrics(_Score):
    pass_rate_delta: float = Field(ge=-1, le=1)
    refusal_rate_delta: float = Field(ge=-1, le=1)
    both_passed: int = Field(ge=0)
    primary_only_passed: int = Field(ge=0)
    baseline_only_passed: int = Field(ge=0)
    neither_passed: int = Field(ge=0)
    mcnemar_p_value: float = Field(ge=0, le=1)


def _https_url(value: str | None) -> str | None:
    if value is None:
        return None
    if len(value) > _MAX_URL_CHARS:
        raise ValueError("oversize replay URL")
    url = urlsplit(value)
    if (
        not value.startswith("https://")
        or not url.hostname
        or url.username is not None
        or url.port == 0
        or any(c.isspace() or ord(c) < 32 or ord(c) == 127 or c in '<>\\`"' for c in value)
    ):
        raise ValueError("expected an HTTPS replay URL")
    return value


class EvalScorecard(_Score):
    suite_id: str
    suite_sha256: str
    base_seed: int
    primary: CohortScorecard
    baseline: CohortScorecard | None
    paired: PairedMetrics | None
    replay_url: str | None = None

    @field_validator("replay_url")
    @classmethod
    def validate_replay_url(cls, value: str | None) -> str | None:
        return _https_url(value)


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
    n = primary_only + baseline_only
    tail = sum(math.comb(n, k) for k in range(min(primary_only, baseline_only) + 1))
    return min(1.0, (2 * tail) / (1 << n))


def build_eval_scorecard(
    run: PairedABEvalResult, *, replay_url: str | None = None
) -> EvalScorecard:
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
    return re.sub(r"[^\w. /-]", "_", " ".join(text.split()))


def _metric_row(name: str, row: EvalMetrics) -> str:
    def ms(v: float | None) -> str:
        return "n/a" if v is None else f"{v:.1f}"

    cost = "unknown" if row.total_cost_usd is None else f"{row.total_cost_usd:.6f}"
    return (
        f"| {_label(name)} | {row.task_count} | {row.pass_rate:.1%} | {row.refusal_rate:.1%} | {row.error_rate:.1%} | "
        f"{row.anti_vacuity_fail_rate:.1%} | {ms(row.p50_latency_ms)} | {ms(row.p95_latency_ms)} | {row.total_prompt_tokens} | {row.total_completion_tokens} | {cost} |"
    )


def render_scorecard_markdown(scorecard: EvalScorecard, *, replay_url: str | None = None) -> str:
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
    return "\n".join(lines) + "\n"
