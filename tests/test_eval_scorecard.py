import math
from decimal import Decimal

import pytest
from pydantic import ValidationError

from swarmlab.adapters.eval_scorecard import (
    EvalScorecard,
    build_eval_scorecard,
    render_scorecard_markdown,
)
from swarmlab.adapters.eval_suite import (
    Cohort,
    CohortEvalResult,
    EvalTaskOutcome,
    PairedABEvalResult,
)


def _group(cohort: Cohort, passed: tuple[bool, ...]) -> CohortEvalResult:
    rows = tuple(
        EvalTaskOutcome(
            task_id=f"task-{i}",
            seed=i,
            category="math" if i < 2 else "format",
            cohort_id=cohort,
            model_id=cohort,
            passed=win,
            refused=not win and i == 1,
            refusal_rule_id="content_filter" if not win and i == 1 else None,
            latency_ms=i + 1,
            prompt_tokens=2,
            completion_tokens=1,
            cost_usd=Decimal("0.000003"),
        )
        for i, win in enumerate(passed)
    )
    return CohortEvalResult(cohort_id=cohort, model_id=cohort, outcomes=rows)


def _run(p: tuple[bool, ...], b: tuple[bool, ...] | None) -> PairedABEvalResult:
    return PairedABEvalResult(
        suite_id="demo",
        suite_sha256="a" * 64,
        base_seed=1,
        primary=_group("primary", p),
        baseline=_group("baseline", b) if b else None,
    )


def test_known_exact_binomial_and_scorecard_roundtrip() -> None:
    result = _run((True,) * 7 + (False, False), (True,) + (False,) * 6 + (True, False))
    card = build_eval_scorecard(result, replay_url="https://example.com/replay")
    assert card.paired and card.baseline
    assert (
        card.paired.both_passed,
        card.paired.primary_only_passed,
        card.paired.baseline_only_passed,
        card.paired.neither_passed,
    ) == (1, 6, 1, 1)
    assert card.paired.mcnemar_p_value == 0.125  # 2*(1+7)/128
    assert math.isclose(card.paired.pass_rate_delta, 5 / 9)
    assert math.isclose(card.paired.refusal_rate_delta, -1 / 9)
    assert (card.primary.p50_latency_ms, card.primary.p95_latency_ms) == (5, 9)
    assert (
        card.primary.total_prompt_tokens,
        card.primary.total_completion_tokens,
        card.primary.total_cost_usd,
    ) == (18, 9, Decimal("0.000027"))
    assert [(c.category, c.task_count) for c in card.primary.per_category] == [
        ("format", 7),
        ("math", 2),
    ]
    assert EvalScorecard.model_validate_json(card.model_dump_json()) == card
    report = render_scorecard_markdown(card)
    for text in (
        "## Primary",
        "## Baseline",
        "p-value: 0.125",
        "0.000027",
        "Replay: <https://example.com/replay>",
        "| math |",
    ):
        assert text in report


def test_single_cohort_unknowns_and_errors() -> None:
    run = _run((False, False), None)
    one, two = run.primary.outcomes
    rows = (
        one.model_copy(update={"error_kind": "exchange", "cost_usd": None, "latency_ms": None}),
        two.model_copy(
            update={"anti_vacuity_failed": True, "refused": False, "refusal_rule_id": None}
        ),
    )
    card = build_eval_scorecard(
        run.model_copy(update={"primary": run.primary.model_copy(update={"outcomes": rows})})
    )
    assert (
        card.primary.error_rate,
        card.primary.anti_vacuity_fail_rate,
        card.primary.p95_latency_ms,
    ) == (0.5, 0.5, 2)
    assert card.primary.total_cost_usd is None and card.paired is None
    assert "unknown" in render_scorecard_markdown(
        card
    ) and "Baseline" not in render_scorecard_markdown(card)


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com",
        "https:///abc",
        "https://example.com/\n# fake",
        "https://example.com/>bad",
        "https://user:pass@example.com/",
    ],
)
def test_reject_unsafe_replay_url(url: str) -> None:
    run = _run((True,), (True,))
    card = build_eval_scorecard(run)
    assert card.paired and card.paired.mcnemar_p_value == 1
    with pytest.raises(ValidationError):
        build_eval_scorecard(run, replay_url=url)
    with pytest.raises(ValueError):
        render_scorecard_markdown(card, replay_url=url)


def test_mismatched_pairs_rejected() -> None:
    with pytest.raises(ValidationError):
        _run((True, False), (True,))
