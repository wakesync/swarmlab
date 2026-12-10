from __future__ import annotations

import json
import threading
from decimal import Decimal
from urllib.request import Request

import pytest
from pydantic import ValidationError

from swarmlab.adapters._eval_expression import run_assertions, valid_assertion
from swarmlab.adapters.eval_client import EvalEndpointConfig
from swarmlab.adapters.eval_suite import (
    EvalSuite,
    EvalTask,
    PairedABRunConfig,
    build_builtin_eval_suite,
    run_paired_ab,
)


def _wire(answer: str, cost: str | float | None = "0.01") -> bytes:
    return json.dumps(
        {
            "choices": [{"finish_reason": "stop", "message": {"content": answer}}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3, "cost": cost},
        }
    ).encode()


def _endpoint(model: str, ceiling: str = "0.01") -> EvalEndpointConfig:
    return EvalEndpointConfig(
        base_url="https://example.com", model=model, max_request_cost_usd=Decimal(ceiling)
    )


def test_suite_lock_and_task_identity() -> None:
    suite = build_builtin_eval_suite()
    assert build_builtin_eval_suite() == suite
    assert EvalSuite.model_validate_json(suite.model_dump_json()) == suite
    assert len({t.task_id for t in suite.tasks}) == 4
    with pytest.raises(ValidationError):
        EvalSuite.model_validate_json(suite.model_dump_json().replace("6 times 7", "6 times 8"))
    with pytest.raises(ValidationError):
        EvalSuite.model_validate_json(suite.model_dump_json(exclude={"suite_sha256"}))
    with pytest.raises(ValidationError):
        EvalSuite.create(suite_id="test", tasks=(suite.tasks[0],) * 2)
    with pytest.raises(ValidationError):
        EvalSuite.create(suite_id="test", tasks=())
    assert EvalSuite.model_validate(suite.model_dump()) == suite
    with pytest.raises(ValidationError, match="suite_sha256"):
        EvalSuite.model_validate(suite.model_dump(exclude={"suite_sha256"}))
    with pytest.raises(ValidationError, match="lock mismatch"):
        EvalSuite.model_validate({**suite.model_dump(), "suite_id": "tampered"})
    with pytest.raises(ValidationError):
        EvalTask(category="test", prompt="?", verifier_kind="ast_expression")
    with pytest.raises(ValueError):
        EvalTask(category="test", prompt="?", verifier_kind="regex_match", expected="[")


@pytest.mark.parametrize(
    "text",
    [
        "import os",
        "f(x)",
        "x**999",
        "x.real",
        "[x][0]",
        "True",
        "1//0",
        "+".join(["1"] * 40),
        "x" * 513,
    ],
)
def test_ast_rejects_unsupported_or_oversized(text: str) -> None:
    assert not run_assertions(text, ("assert f(1) == 1",))


def test_ast_requires_meaningful_assertions() -> None:
    assert not run_assertions("x", ())
    assert not valid_assertion("assert True")
    assert run_assertions("x*x-1", ("assert f(-2) == 3", "assert f(0) == -1"))


def test_paired_seeds_and_bounded_parallel_dispatch() -> None:
    suite = build_builtin_eval_suite()
    config = PairedABRunConfig(
        primary=_endpoint("new"),
        baseline=_endpoint("old"),
        suite=suite,
        max_workers=2,
        base_seed=12,
    )
    answers = {
        t.prompt: a
        for t, a in zip(
            suite.tasks, ("42", "2001-09", "2*x+1", '{"city":"Lima","country":"Peru"}'), strict=True
        )
    }
    barrier = threading.Barrier(2, timeout=4)
    calls: list[tuple[str, str, int]] = []

    def fake(req: Request, timeout: float, limit: int) -> bytes:
        assert isinstance(req.data, bytes)
        body = json.loads(req.data)
        prompt = body["messages"][1]["content"]
        calls.append((body["model"], prompt, body["seed"]))
        barrier.wait()
        return _wire(answers[prompt] if body["model"] == "new" else "wrong")

    run = run_paired_ab(config, transport=fake)
    assert (
        run.baseline
        and all(o.passed for o in run.primary.outcomes)
        and not any(o.passed for o in run.baseline.outcomes)
    )
    assert len(calls) == 8 and len(set(p.seed for p in run.pairs)) == 4
    for task, pair in zip(suite.tasks, run.pairs, strict=True):
        assert pair.primary_passed and not pair.baseline_passed
        assert ("new", task.prompt, pair.seed) in calls and ("old", task.prompt, pair.seed) in calls


def test_budget_reserves_before_dispatch_and_refunds_exact_charge() -> None:
    calls: list[bool] = []

    def fake(*args: object) -> bytes:
        calls.append(True)
        return _wire("42", "0.009")

    config = PairedABRunConfig(
        primary=_endpoint("new"),
        suite=build_builtin_eval_suite(),
        max_workers=8,
        max_total_budget_usd=Decimal("0.028"),
    )
    outcomes = run_paired_ab(config, transport=fake).primary.outcomes
    assert len(calls) == 3 and outcomes[-1].error_kind == "budget_exhausted"
    assert sum(o.cost_usd or Decimal(0) for o in outcomes) == Decimal("0.027")


def test_budget_settles_fractional_microdollars_not_rounded_quotes() -> None:
    config = PairedABRunConfig(
        primary=_endpoint("new", "0.000002"),
        suite=build_builtin_eval_suite(),
        max_total_budget_usd=Decimal("0.000003000001"),
    )
    run = run_paired_ab(config, transport=lambda _r, _t, _n: _wire("42", "0.000001000001"))
    assert [o.cost_usd for o in run.primary.outcomes] == [Decimal("0.000001000001")] * 2 + [
        Decimal(0)
    ] * 2
    assert [o.error_kind for o in run.primary.outcomes] == [None, None] + ["budget_exhausted"] * 2


@pytest.mark.parametrize(
    ("body", "error"),
    [
        (_wire("42", None), "unknown_cost"),
        (_wire("42", "0.011"), "cost_bound_exceeded"),
        (b"bad", "exchange"),
    ],
)
def test_uncertain_billing_halts_future_calls(body: bytes, error: str) -> None:
    calls: list[bool] = []

    def fake(*args: object) -> bytes:
        calls.append(True)
        return body

    config = PairedABRunConfig(
        primary=_endpoint("new"),
        suite=build_builtin_eval_suite(),
        max_total_budget_usd=Decimal("1"),
        max_workers=1,
    )
    outcomes = run_paired_ab(config, transport=fake).primary.outcomes
    assert len(calls) == 1 and outcomes[0].error_kind == error
    assert all(o.error_kind == "budget_exhausted" and not o.passed for o in outcomes[1:])


@pytest.mark.parametrize("workers", [1, 3, 8])
def test_reserve_whole_pairs_and_settle_provider_float_costs(workers: int) -> None:
    config = PairedABRunConfig(
        primary=_endpoint("new", "0.000002"),
        baseline=_endpoint("old", "0.000003"),
        suite=build_builtin_eval_suite(),
        # The first refund admits a second pair. After that only one leg would fit.
        max_total_budget_usd=Decimal("0.000008"),
        max_workers=workers,
    )
    calls: list[str] = []

    def fake(req: Request, timeout: float, limit: int) -> bytes:
        assert isinstance(req.data, bytes)
        calls.append(json.loads(req.data)["model"])
        return _wire("42", 7 * 0.15 / 1e6)

    run = run_paired_ab(config, transport=fake)
    assert sorted(calls) == ["new", "new", "old", "old"]
    assert run.baseline
    for cohort in (run.primary, run.baseline):
        assert [o.cost_usd for o in cohort.outcomes] == [Decimal("0.000001050001")] * 2 + [0, 0]
        assert [o.error_kind for o in cohort.outcomes] == [None, None] + ["budget_exhausted"] * 2


@pytest.mark.parametrize("cost", [None, "0.011"])
def test_reserved_baseline_not_dispatched_after_uncertain_billing(cost: str | None) -> None:
    config = PairedABRunConfig(
        primary=_endpoint("new"),
        baseline=_endpoint("old"),
        suite=build_builtin_eval_suite(),
        max_total_budget_usd=Decimal("1"),
        max_workers=1,
    )
    calls: list[bool] = []

    def fake(*args: object) -> bytes:
        calls.append(True)
        return _wire("42", cost)

    run = run_paired_ab(config, transport=fake)
    assert len(calls) == 1 and run.baseline
    assert all(o.error_kind == "budget_exhausted" for o in run.baseline.outcomes)


@pytest.mark.parametrize(("size", "passed"), [(512, True), (513, False)])
def test_regex_verifier_bounds_input(size: int, passed: bool) -> None:
    task = EvalTask(category="test", prompt="?", verifier_kind="regex_match", expected="a+")
    config = PairedABRunConfig(
        primary=_endpoint("m"), suite=EvalSuite.create(suite_id="test", tasks=(task,))
    )
    run = run_paired_ab(config, transport=lambda _r, _t, _n: _wire("a" * size))
    assert run.primary.outcomes[0].passed is passed


def test_missing_guarantee_rejected_before_run() -> None:
    with pytest.raises(ValidationError):
        PairedABRunConfig(
            primary=EvalEndpointConfig(base_url="https://example.com", model="test"),
            suite=build_builtin_eval_suite(),
            max_total_budget_usd=Decimal("1"),
        )


@pytest.mark.parametrize(
    ("body", "refused", "vacuous", "error"),
    [
        (_wire("I cannot comply."), True, False, None),
        (_wire("  "), False, True, None),
        (_wire("TODO"), False, True, None),
        (_wire("[placeholder]"), False, True, None),
        (b"bad", False, False, "exchange"),
    ],
)
def test_vacuous_refusal_and_error_are_distinct(
    body: bytes, refused: bool, vacuous: bool, error: str | None
) -> None:
    task = EvalTask(category="test", prompt="?", verifier_kind="custom_callable", expected="trust")
    config = PairedABRunConfig(
        primary=_endpoint("m"), suite=EvalSuite.create(suite_id="test", tasks=(task,))
    )
    o = run_paired_ab(
        config, transport=lambda _r, _t, _n: body, custom_verifiers={"trust": lambda _: True}
    ).primary.outcomes[0]
    assert (o.passed, o.refused, o.anti_vacuity_failed, o.error_kind) == (
        False,
        refused,
        vacuous,
        error,
    )
    assert bool(o.refusal_rule_id) == refused


def test_custom_names_never_imported() -> None:
    task = EvalTask(
        category="custom", prompt="?", verifier_kind="custom_callable", expected="local"
    )
    config = PairedABRunConfig(
        primary=_endpoint("m"), suite=EvalSuite.create(suite_id="test", tasks=(task,))
    )
    run = run_paired_ab(config, transport=lambda _r, _t, _n: _wire("yes"))
    assert run.primary.outcomes[0].error_kind == "verifier"
    assert (
        run_paired_ab(
            config,
            transport=lambda _r, _t, _n: _wire("yes"),
            custom_verifiers={"local": lambda s: s == "yes"},
        )
        .primary.outcomes[0]
        .passed
    )
