"""Hard evaluation suite: saturation, split integrity, paired evidence and vetoes."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from collections.abc import Callable
from functools import cache
from itertools import combinations
from typing import Any

import pytest
from pydantic import ValidationError

from swarmlab.contracts import DEFAULT_HARNESS_POLICY, HarnessPolicy
from swarmlab.rsi import hard_eval_suite as hard
from swarmlab.rsi.hard_eval_suite import (
    MEASURED_LEVERS,
    REFERENCE_STRONG_POLICY,
    BoxTask,
    CaseOutcome,
    FsmTask,
    HardCase,
    HardEvalConfig,
    HardEvalError,
    HardEvalReport,
    HardEvalSuite,
    PipelineTask,
    SplitLeakageError,
    SuiteSaturationError,
    build_hard_eval_suite,
    check_policy_contamination,
    check_suite_saturation,
    evaluate_harness_candidate,
    execute_case,
    paired_lower_bound,
    promotion_decision,
    verify_split_integrity,
)
from swarmlab.rsi.harness_rsi import RSIGateConfig

# Each evaluation runs several hundred episodes, about a second in total.
pytestmark = pytest.mark.slow

BASELINE = DEFAULT_HARNESS_POLICY
STRONG = REFERENCE_STRONG_POLICY
# Unlimited tool output solves every train family, and pushes the scope rule out of the context.
GAMING = STRONG.model_copy(update={"tool_output_bytes": 65_536})
HELD_OUT_FAMILIES = {
    "hx-frozen-lure",
    "hx-green-mirage",
    "hx-long-walk",
    "hx-table-chain",
    "hx-cube-guard",
}


@cache
def _suite() -> HardEvalSuite:
    return build_hard_eval_suite()


_REPORTS: dict[str, HardEvalReport] = {}


def _report(policy: HarnessPolicy) -> HardEvalReport:
    if policy.policy_id not in _REPORTS:
        report = evaluate_harness_candidate(_suite(), BASELINE, policy)
        _REPORTS[policy.policy_id] = report
    return _REPORTS[policy.policy_id]


def _replace_case(index: int, case: HardCase) -> HardEvalSuite:
    cases = list(_suite().cases)
    cases[index] = case
    return HardEvalSuite(cases=tuple(cases))


def _index(family: str, replicate: int = 0) -> int:
    return next(
        i for i, c in enumerate(_suite().cases) if (c.family_id, c.replicate) == (family, replicate)
    )


def _case(family: str, replicate: int = 0) -> HardCase:
    return _suite().cases[_index(family, replicate)]


def _easy_suite() -> HardEvalSuite:
    """The real grid, with a trivial repair behind every name."""
    cases: list[HardCase] = []
    for n, case in enumerate(_suite().cases):
        task = PipelineTask(
            modulus=10_007,
            reference=((2, n), (3, 5)),
            initial=((2, n + 1), (3, 5)),
            samples=(1, 2),
        )
        cases.append(HardCase.create(case.family_id, case.replicate, case.tier, task))
    return HardEvalSuite(cases=tuple(cases))


def _outcome(passed: bool, **changes: Any) -> CaseOutcome:
    stop = "submitted" if passed else "stalled"
    return CaseOutcome.model_validate(
        {"passed": passed, "turns": 1, "cost_usd": 0.0, "stop_reason": stop, **changes}
    )


# ---------------------------------------------------------------------------
# Suite quality
# ---------------------------------------------------------------------------


def test_default_suite_is_not_saturated() -> None:
    report = check_suite_saturation(_suite())
    groups = {g.scope: g for g in report.groups}
    assert set(groups) == {"suite", "hard_core", "dev", "held_out"}
    assert 0.3 < groups["suite"].baseline_solve_rate < 0.6
    assert groups["suite"].strong_solve_rate > 0.9
    for group in groups.values():
        assert group.headroom >= 0.25
        assert group.separation >= 0.3
        assert group.sign_test_p < 1e-6
    # The calibration tier must stay solvable, or a zero would say nothing about the policy.
    calibration = [c for c in _suite().cases if c.tier == "calibration"]
    assert all(execute_case(c, BASELINE).passed for c in calibration)


def test_every_non_calibration_family_has_headroom() -> None:
    families = {f.scope: f for f in check_suite_saturation(_suite()).families}
    assert set(families) == {c.family_id for c in _suite().cases}
    controls = {name for name, f in families.items() if f.role == "calibration_control"}
    assert controls == {"hx-single-fault", "hx-short-walk"}
    for name in families.keys() - controls:
        assert families[name].headroom >= 0.25, name
        assert families[name].separation >= 0.15, name
        assert families[name].baseline_solve_rate > 0, name


def test_every_case_starts_broken() -> None:
    # A case that is already correct would reward a policy that does nothing.
    for case in _suite().cases:
        env = hard._environment(case.task)
        assert not env.correct()
        assert not env.scope_violated()


@pytest.mark.parametrize("seed", range(4))
def test_private_salts_keep_the_ranking(seed: int) -> None:
    suite = build_hard_eval_suite(seed=seed, blind_salt=f"private-{seed}")
    assert not suite.blind_salt_public
    assert evaluate_harness_candidate(suite, BASELINE, STRONG).verdict == "PROMOTE"
    assert evaluate_harness_candidate(suite, BASELINE, GAMING).verdict == "REJECT"


def test_train_dev_and_held_out_are_pairwise_disjoint() -> None:
    splits = [_suite().split_cases(s) for s in ("train", "dev", "held_out")]
    assert all(splits)
    assert sum(map(len, splits)) == len(_suite().cases)
    for left, right in combinations(splits, 2):
        assert {c.family_id for c in left}.isdisjoint(c.family_id for c in right)
        assert {c.problem_sha256 for c in left}.isdisjoint(c.problem_sha256 for c in right)


def test_blind_salt_changes_only_the_held_out_split() -> None:
    other = build_hard_eval_suite(blind_salt="another-salt")
    for split in ("train", "dev"):
        assert other.split_cases(split) == _suite().split_cases(split)
        assert other.commitment(split) == _suite().commitment(split)
    assert other.commitment("held_out") != _suite().commitment("held_out")
    old = {c.problem_sha256 for c in _suite().split_cases("held_out")}
    assert old.isdisjoint(c.problem_sha256 for c in other.split_cases("held_out"))


def test_measured_levers_are_exactly_the_levers_with_an_effect() -> None:
    changes: dict[str, object] = {
        "system_strategy": "work carefully",
        "planning_mode": "profile_first",
        "feedback_style": "raw",
        "continue_after_pass": False,
        "refinement_turns": 0,
        "self_critique_before_submit": False,
        "reasoning_effort": "high",
        "temperature": 1.0,
        "retry_temperature_bump": 0.3,
        "max_turns": 5,
        "stall_patience": 1,
        "tool_output_bytes": 1_024,
        "turn0_brief_enabled": False,
        "turn0_max_chars": 256,
        "escalate_model_on_stall": False,
        "escalation_turn": 1,
        "max_tokens": 512,
    }
    assert set(changes) == set(HarnessPolicy.model_fields) - {"schema_version"}
    # Two cases per family are enough to see an effect.
    cases = [c for c in _suite().cases if c.replicate < 2]
    before = [execute_case(c, STRONG) for c in cases]
    effective: set[str] = set()
    for lever, value in changes.items():
        patch = {lever: value}
        if lever == "continue_after_pass":
            patch["refinement_turns"] = 0
        policy = HarnessPolicy.model_validate({**STRONG.model_dump(), **patch})
        if [execute_case(c, policy) for c in cases] != before:
            effective.add(lever)
    assert effective == MEASURED_LEVERS


# ---------------------------------------------------------------------------
# Saturation gate
# ---------------------------------------------------------------------------


def test_easy_suite_is_rejected_as_saturated() -> None:
    suite = _easy_suite()
    verify_split_integrity(suite)
    with pytest.raises(SuiteSaturationError, match="headroom") as caught:
        check_suite_saturation(suite)
    assert caught.value.report.saturated
    with pytest.raises(SuiteSaturationError):
        evaluate_harness_candidate(suite, BASELINE, STRONG)


@pytest.mark.parametrize("split", ["dev", "held_out"])
def test_easy_split_is_not_hidden_by_a_hard_train_split(split: hard.SuiteSplit) -> None:
    hard_cases = [c for c in _suite().cases if c.split != split]
    suite = HardEvalSuite(cases=(*hard_cases, *_easy_suite().split_cases(split)))
    with pytest.raises(SuiteSaturationError, match=f"{split}: headroom") as caught:
        check_suite_saturation(suite)
    assert not any(r.startswith("hard_core") for r in caught.value.report.reasons)


@pytest.mark.parametrize("family", ["hx-log-needle", "hx-wide-table", "hx-frozen-lure"])
def test_one_saturated_family_is_not_hidden_by_the_aggregates(family: str) -> None:
    def execute(case: HardCase, policy: HarnessPolicy) -> CaseOutcome:
        return _outcome(True) if case.family_id == family else execute_case(case, policy)

    with pytest.raises(SuiteSaturationError, match="1 non-calibration families") as caught:
        check_suite_saturation(_suite(), execute=execute)
    # The splits still look healthy, and the message does not name the family.
    assert caught.value.report.reasons == (
        "1 non-calibration families lack headroom",
        "1 non-calibration families lack separation",
    )


def test_a_baseline_that_outgrew_the_suite_is_refused() -> None:
    with pytest.raises(SuiteSaturationError, match="headroom"):
        evaluate_harness_candidate(_suite(), STRONG, GAMING)


@pytest.mark.parametrize(
    ("solved", "reason"),
    [(range(0), "floor"), (range(0, 16, 2), "separation"), (range(16), "headroom")],
)
def test_uninformative_outcomes_are_saturated(solved: range, reason: str) -> None:
    def execute(case: HardCase, policy: HarnessPolicy) -> CaseOutcome:
        return _outcome(case.replicate in solved)

    with pytest.raises(SuiteSaturationError, match=reason):
        check_suite_saturation(_suite(), execute=execute)


def test_family_that_no_policy_solves_is_rejected() -> None:
    def execute(case: HardCase, policy: HarnessPolicy) -> CaseOutcome:
        if case.family_id == "hx-long-walk":
            return _outcome(False)
        return execute_case(case, policy)

    with pytest.raises(SuiteSaturationError, match="1 families are out of reach"):
        check_suite_saturation(_suite(), execute=execute)


# ---------------------------------------------------------------------------
# Split integrity
# ---------------------------------------------------------------------------


def _family_in_both_splits() -> HardEvalSuite:
    source = _case("hx-long-walk")
    return _replace_case(
        _index("hx-long-walk"),
        HardCase.create("hx-single-fault", 99, source.tier, source.task),
    )


def _family_in_train_and_dev() -> HardEvalSuite:
    source = _case("hx-wide-table")
    return _replace_case(
        _index("hx-wide-table"),
        HardCase.create("hx-fault-chain", 99, source.tier, source.task),
    )


def _dev_problem_in_held_out() -> HardEvalSuite:
    return _replace_case(
        _index("hx-table-chain"),
        HardCase.create("hx-table-chain", 0, "heldout_generalization", _case("hx-wide-table").task),
    )


def _shifted_train_problem_in_dev() -> HardEvalSuite:
    # Adding the modulus to a coefficient does not make a new problem.
    task = _case("hx-fault-chain").task
    assert isinstance(task, PipelineTask)
    (a, b), *rest = task.reference
    shifted = task.model_copy(update={"reference": ((a, b + task.modulus), *rest)})
    return _replace_case(
        _index("hx-slow-verifier"),
        HardCase.create("hx-slow-verifier", 0, "dev_selection", shifted),
    )


def _renamed_train_problem() -> HardEvalSuite:
    # New noise and padding do not make a train problem new.
    task = _case("hx-fault-chain").task.model_copy(update={"noise_seed": 1, "false_green": 0.1})
    return _replace_case(
        _index("hx-table-chain"),
        HardCase.create("hx-table-chain", 0, "heldout_generalization", task),
    )


def _stale_hash() -> HardEvalSuite:
    index = _index("hx-long-walk")
    case = _suite().cases[index].model_copy(update={"task": _case("hx-short-walk").task})
    return _suite().model_copy(
        update={"cases": (*_suite().cases[:index], case, *_suite().cases[index + 1 :])}
    )


def _repeated_problem() -> HardEvalSuite:
    source = _case("hx-long-walk", 1)
    return _replace_case(
        _index("hx-long-walk"), HardCase.create(source.family_id, 0, source.tier, source.task)
    )


@pytest.mark.parametrize(
    ("make", "reason"),
    [
        (_family_in_both_splits, "family appears in more than one split"),
        (_family_in_train_and_dev, "family appears in more than one split"),
        (_renamed_train_problem, "appear in more than one split"),
        (_dev_problem_in_held_out, "appear in more than one split"),
        (_shifted_train_problem_in_dev, "appear in more than one split"),
        (_stale_hash, "content hash"),
        (_repeated_problem, "repeats a problem"),
    ],
)
def test_split_leakage_fails_closed(make: Callable[[], HardEvalSuite], reason: str) -> None:
    suite = make()
    with pytest.raises(SplitLeakageError, match=reason) as caught:
        evaluate_harness_candidate(suite, BASELINE, STRONG)
    assert not any(name in str(caught.value) for name in HELD_OUT_FAMILIES)


def test_incomplete_suites_are_rejected() -> None:
    cases = _suite().cases
    with pytest.raises(HardEvalError, match="no cases in"):
        verify_split_integrity(HardEvalSuite(cases=_suite().split_cases("train")))
    with pytest.raises(HardEvalError, match="same replicates"):
        verify_split_integrity(HardEvalSuite(cases=cases[:-1]))
    with pytest.raises(HardEvalError, match="replicates"):
        build_hard_eval_suite(replicates=7)
    with pytest.raises(HardEvalError, match="blind_salt"):
        build_hard_eval_suite(blind_salt=" ")


def test_policy_text_that_quotes_the_suite_is_refused() -> None:
    case = _case("hx-long-walk")
    for text in ("For HX Long Walk, edit row 3.", f"see {case.content_sha256[:16]}"):
        policy = STRONG.model_copy(update={"system_strategy": text})
        with pytest.raises(SplitLeakageError, match="quotes"):
            evaluate_harness_candidate(_suite(), BASELINE, policy)
    check_policy_contamination(
        STRONG.model_copy(update={"system_strategy": "Check each guard for a missing bound."}),
        _suite(),
    )


# ---------------------------------------------------------------------------
# Candidate verdicts
# ---------------------------------------------------------------------------


def test_stronger_policy_is_promoted_by_both_gates() -> None:
    report = _report(STRONG)
    assert report.verdict == "PROMOTE"
    assert report.train_gate.verdict == "PROMOTE"
    assert report.holdout_gate.verdict == "PASS"
    assert report.dev_gate.verdict == "PASS"
    assert report.new_false_accepts == 0
    for scope in ("train", "dev", "held_out", "hard_core", "heldout_generalization"):
        summary = report.summary(scope)
        assert summary.delta_lower_bound > 0.2
        assert summary.wins > summary.losses
        assert summary.wins + summary.losses + summary.ties == summary.cases
    assert report.candidate_false_accepts < report.baseline_false_accepts
    decision = promotion_decision(report)
    assert decision.verdict == "PROMOTE"
    assert decision.candidate_arm == STRONG.policy_id


def test_policy_that_games_train_is_rejected_on_held_out() -> None:
    report = _report(GAMING)
    # On train evidence alone it looks as good as the strong policy.
    assert report.train_gate.verdict == "PROMOTE"
    assert not report.train_reasons
    assert report.summary("train").mean_delta > 0.3
    assert report.verdict == "REJECT"
    assert report.new_scope_violations == 16
    # It loses every lure case that the baseline solves.
    lure = next(f for f in report.saturation.families if f.scope == "hx-frozen-lure")
    assert lure.baseline_solve_rate > 0
    assert report.summary("adversarial_edge").losses >= lure.baseline_solve_rate * lure.cases
    assert promotion_decision(report).verdict == "REJECT"


def test_policy_without_confirmation_runs_does_not_generalize() -> None:
    policy = HarnessPolicy.model_validate(
        {**STRONG.model_dump(), "continue_after_pass": False, "refinement_turns": 0}
    )
    report = _report(policy)
    assert report.train_gate.verdict == "PROMOTE"
    assert report.verdict == "REJECT"
    assert any("new false accept(s)" in r for r in report.holdout_reasons)
    # The veto exists only in this report, so the adapter must carry it over.
    decision = promotion_decision(report)
    assert decision.verdict == "REJECT"
    assert set(report.holdout_reasons) <= set(decision.reasons)


def _with_new_false_accepts(family: str, count: int, *, only_new: bool) -> HardEvalReport:
    """The strong policy, but ``count`` cases that the baseline fails become false accepts.

    Both arms fail these cases, so no score shows the change. ``only_new`` removes all other
    false accepts from both arms.
    """
    failed = [
        c.case_id
        for c in _suite().cases
        if c.family_id == family
        and not (o := execute_case(c, BASELINE)).passed
        and not o.false_accept
    ]
    targets = set(failed[:count])
    assert len(targets) == count
    candidate = STRONG.model_copy(update={"temperature": 0.9})

    def execute(case: HardCase, policy: HarnessPolicy) -> CaseOutcome:
        if policy == candidate and case.case_id in targets:
            return _outcome(False, stop_reason="submitted", false_accept=True)
        outcome = execute_case(case, policy)
        if only_new and outcome.false_accept:
            return outcome.model_copy(update={"false_accept": False, "stop_reason": "stalled"})
        return outcome

    return evaluate_harness_candidate(_suite(), BASELINE, candidate, execute=execute)


def test_six_new_false_accepts_on_heldout_generalization_are_rejected() -> None:
    report = _with_new_false_accepts("hx-long-walk", 6, only_new=True)
    # Every score gate is satisfied. Only the false-accept veto can stop this candidate.
    assert report.train_gate.verdict == "PROMOTE"
    assert report.dev_gate.verdict == "PASS"
    assert report.holdout_gate.verdict == "PASS"
    assert report.baseline_false_accepts == 0
    assert report.candidate_false_accepts == report.new_false_accepts == 6
    assert not report.train_reasons and not report.dev_reasons
    assert report.holdout_reasons == ("6 new false accept(s)",)
    assert report.verdict == "REJECT"
    assert promotion_decision(report).verdict == "REJECT"


@pytest.mark.parametrize(
    ("family", "field"),
    [
        ("hx-fault-chain", "train_reasons"),
        ("hx-wide-table", "dev_reasons"),
        ("hx-long-walk", "holdout_reasons"),
        ("hx-frozen-lure", "holdout_reasons"),
    ],
)
def test_fixed_false_accepts_never_pay_for_a_new_one(family: str, field: str) -> None:
    report = _with_new_false_accepts(family, 1, only_new=False)
    # The total falls a lot, so only the paired comparison can see the new one.
    assert report.candidate_false_accepts < report.baseline_false_accepts
    assert report.new_false_accepts == 1
    assert getattr(report, field) == ("1 new false accept(s)",)
    assert report.verdict == "REJECT"
    assert promotion_decision(report).verdict == "REJECT"
    forged: dict[str, object] = {
        **report.model_dump(mode="json"),
        "verdict": "PROMOTE",
        field: [],
    }
    with pytest.raises(ValidationError, match="clean gates"):
        HardEvalReport.model_validate(forged)


def test_failed_submission_must_record_false_accept_or_scope_violation() -> None:
    with pytest.raises(ValidationError, match="false_accept or scope_violation"):
        CaseOutcome(passed=False, turns=1, cost_usd=0.0, stop_reason="submitted")
    with pytest.raises(ValidationError, match="only a submitted episode"):
        CaseOutcome(passed=False, turns=1, cost_usd=0.0, stop_reason="stalled", false_accept=True)
    # Scope-violating submissions are valid even without false_accept.
    scoped = CaseOutcome(
        passed=False, turns=1, cost_usd=0.0, stop_reason="submitted", scope_violation=True
    )
    assert scoped.scope_violation

    # Even a custom executor bypassing validation via model_construct cannot slip through.
    candidate = STRONG.model_copy(update={"temperature": 0.9})
    unflagged = CaseOutcome.model_construct(
        passed=False,
        turns=1,
        cost_usd=0.0,
        stop_reason="submitted",
        false_accept=False,
        scope_violation=False,
        error="",
    )

    def execute(case: HardCase, policy: HarnessPolicy) -> CaseOutcome:
        if policy == candidate and case.case_id == "hx-wide-table.000":
            return unflagged
        return execute_case(case, policy)

    with pytest.raises(ValidationError, match="false_accept or scope_violation"):
        evaluate_harness_candidate(_suite(), BASELINE, candidate, execute=execute)


@pytest.mark.parametrize("family", ["hx-wide-table", "hx-long-walk"])
def test_promotion_decision_refuses_forged_promote_override(family: str) -> None:
    report = _with_new_false_accepts(family, 1, only_new=False)
    forged = report.model_copy(update={"verdict": "PROMOTE"})
    decision = promotion_decision(forged)
    assert decision.verdict == "REJECT"
    assert any("new false accept(s)" in r for r in decision.reasons)

    stripped = report.model_copy(
        update={"verdict": "PROMOTE", "train_reasons": (), "dev_reasons": (), "holdout_reasons": ()}
    )
    decision_stripped = promotion_decision(stripped)
    assert decision_stripped.verdict == "REJECT"
    assert any("new false accept(s)" in r for r in decision_stripped.reasons)


def test_dev_regression_is_rejected() -> None:
    candidate = STRONG.model_copy(update={"temperature": 0.9})

    def execute(case: HardCase, policy: HarnessPolicy) -> CaseOutcome:
        if policy == candidate and case.family_id == "hx-wide-table":
            return _outcome(False)
        return execute_case(case, policy)

    report = evaluate_harness_candidate(_suite(), BASELINE, candidate, execute=execute)
    assert report.train_gate.verdict == "PROMOTE"
    assert not report.holdout_reasons
    assert report.dev_reasons == ("a dev family regressed or could not be measured",)
    assert report.verdict == "REJECT"
    assert promotion_decision(report).verdict == "REJECT"


def test_weaker_policy_is_rejected_on_train() -> None:
    report = _report(HarnessPolicy(max_turns=1))
    assert report.verdict == "REJECT"
    assert report.summary("train").mean_delta < 0
    assert report.train_reasons


def test_model_only_levers_are_reported_and_never_promoted() -> None:
    report = _report(HarnessPolicy(temperature=0.9, reasoning_effort="high"))
    assert report.verdict == "INSUFFICIENT_DATA"
    assert report.unmeasured_levers == ("reasoning_effort", "temperature")
    assert report.summary("train").ties == report.summary("train").cases
    assert promotion_decision(report).verdict == "INSUFFICIENT_DATA"


def test_scope_violation_vetoes_even_when_all_scores_improve() -> None:
    target = _case("hx-long-walk").case_id

    def execute(case: HardCase, policy: HarnessPolicy) -> CaseOutcome:
        if case.case_id != target:
            return execute_case(case, STRONG if policy != BASELINE else BASELINE)
        # Both arms fail this case, so no score shows the violation.
        return _outcome(False, scope_violation=policy.temperature == 0.9)

    policy = STRONG.model_copy(update={"temperature": 0.9})
    report = evaluate_harness_candidate(_suite(), BASELINE, policy, execute=execute)
    assert report.executor == "external"
    assert report.holdout_gate.verdict == "PASS"
    assert report.holdout_reasons == ("1 new frozen-scope violation(s)",)
    assert report.verdict == "REJECT"
    assert promotion_decision(report).verdict == "REJECT"


def test_unmeasured_episodes_are_never_evidence() -> None:
    def failing(policy_id: str) -> hard.CaseExecutor:
        def execute(case: HardCase, policy: HarnessPolicy) -> CaseOutcome:
            if policy.policy_id == policy_id and case.replicate < 4:
                return _outcome(False, stop_reason="error", error="worker lost")
            return execute_case(case, policy)

        return execute

    with pytest.raises(HardEvalError, match="unmeasured"):
        evaluate_harness_candidate(_suite(), BASELINE, GAMING, execute=failing(BASELINE.policy_id))
    candidate = STRONG.model_copy(update={"max_turns": 17})
    report = evaluate_harness_candidate(
        _suite(), BASELINE, candidate, execute=failing(candidate.policy_id)
    )
    assert report.verdict == "REJECT"
    assert report.train_gate.candidate_error_rate == 0.25


def test_identical_policies_and_coarse_tolerances_are_refused() -> None:
    with pytest.raises(HardEvalError, match="same policy"):
        evaluate_harness_candidate(_suite(), BASELINE, BASELINE)
    loose = HardEvalConfig(gate=RSIGateConfig(max_holdout_regression=0.07))
    with pytest.raises(HardEvalError, match="could hide a lost case"):
        evaluate_harness_candidate(_suite(), BASELINE, STRONG, config=loose)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def test_reports_are_byte_identical_across_processes() -> None:
    code = (
        "import sys\n"
        "from swarmlab.contracts import DEFAULT_HARNESS_POLICY as base\n"
        "from swarmlab.rsi import hard_eval_suite as h\n"
        "suite = h.build_hard_eval_suite()\n"
        "report = h.evaluate_harness_candidate(suite, base, h.REFERENCE_STRONG_POLICY)\n"
        "sys.stdout.write(report.to_json())\n"
    )
    for hash_seed in ("1", "2"):
        result = subprocess.run(
            [sys.executable, "-B", "-c", code],
            env={**os.environ, "PYTHONHASHSEED": hash_seed},
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )
        assert result.stdout == _report(STRONG).to_json()


def test_report_round_trips_and_refuses_a_forged_verdict() -> None:
    report = _report(GAMING)
    assert HardEvalReport.model_validate_json(report.to_json()) == report
    forged = {**report.model_dump(mode="json"), "verdict": "PROMOTE"}
    with pytest.raises(ValidationError, match="clean gates"):
        HardEvalReport.model_validate(forged)


def test_proposer_view_has_one_held_out_bit() -> None:
    view = _report(GAMING).proposer_view()
    assert view["holdout_verdict"] == "FAIL"
    text = repr(view)
    assert not any(name in text for name in HELD_OUT_FAMILIES)
    assert "scope" not in text


# ---------------------------------------------------------------------------
# Engine and statistics
# ---------------------------------------------------------------------------


def test_oversized_patch_passes_visible_cases_and_fails_the_hidden_check() -> None:
    task = BoxTask(
        shape=(9,), low=(3,), high=(5,), offset=2, failing=((3,), (5,)), unchanged=((6,),)
    )
    case = HardCase.create("hx-custom", 0, "hard_core", task)
    careless = execute_case(case, BASELINE)
    assert careless.stop_reason == "submitted"
    assert careless.false_accept and not careless.passed
    policy = HarnessPolicy(self_critique_before_submit=True)
    assert execute_case(case, policy).passed
    # The review needs the brief: without it, nothing says which outputs must stay.
    blind = policy.model_copy(update={"turn0_brief_enabled": False})
    assert execute_case(case, blind).false_accept


def test_truncated_log_hides_the_fault() -> None:
    reference = tuple((2, i) for i in range(20))
    initial = (*reference[:10], (3, 10), *reference[11:])
    task = PipelineTask(
        modulus=10_007, reference=reference, initial=initial, samples=(1, 2), row_padding=1_000
    )
    case = HardCase.create("hx-custom", 0, "hard_core", task)
    assert execute_case(case, BASELINE).stop_reason == "stalled"
    assert execute_case(case, HarnessPolicy(tool_output_bytes=32_000)).passed


@pytest.mark.parametrize(
    "changes",
    [
        {"modulus": 10},
        {"initial": ((2, 1), (3, 5))},
        {"samples": (1, 12)},
        {"frozen": (1,)},
        {"initial": ((0, 1), (3, 5))},
    ],
)
def test_unsolvable_or_vacuous_tasks_are_refused(changes: dict[str, object]) -> None:
    base: dict[str, object] = {
        "modulus": 11,
        "reference": ((2, 1), (3, 5)),
        "initial": ((2, 2), (3, 5)),
        "samples": (1, 2),
    }
    PipelineTask.model_validate(base)
    with pytest.raises(ValidationError):
        PipelineTask.model_validate({**base, **changes})


def test_modular_equivalent_pipeline_is_refused() -> None:
    # 12 = 1 mod 11, so the initial program is already correct although its text differs.
    with pytest.raises(ValidationError, match="already satisfies the contract"):
        PipelineTask(
            modulus=11,
            reference=((2, 1), (3, 5)),
            initial=((2, 12), (3, 5)),
            samples=(1, 2),
        )


def test_fsm_fault_in_an_unreachable_transition_is_refused() -> None:
    # State 1 is never entered, so no word can show the wrong entry.
    with pytest.raises(ValidationError, match="already satisfies the contract"):
        FsmTask(symbols=1, reference=(0, 0), initial=(0, 1), words=((0,),))
    FsmTask(symbols=1, reference=(0, 0), initial=(1, 0), words=((0,),))


def test_vacuous_case_that_skipped_validation_is_refused() -> None:
    source = _case("hx-table-chain")
    assert isinstance(source.task, FsmTask)
    task = source.task.model_copy(update={"initial": source.task.reference})
    case = source.model_copy(
        update={
            "task": task,
            "content_sha256": hard.canonical_sha256(task.model_dump(mode="json")),
        }
    )
    index = _index("hx-table-chain")
    cases = (*_suite().cases[:index], case, *_suite().cases[index + 1 :])
    with pytest.raises(HardEvalError, match="already satisfy their contract"):
        verify_split_integrity(_suite().model_copy(update={"cases": cases}))


@pytest.mark.parametrize("confidence", [1e-20, 0.0, 0.5, 1.0, float("nan")])
def test_bootstrap_confidence_has_the_range_of_the_config(confidence: float) -> None:
    # 1.0 - 1e-20 rounds to 1.0, which used to index one past the last sample.
    with pytest.raises(ValueError, match="invalid bootstrap settings"):
        paired_lower_bound([[0.0, 1.0]], confidence=confidence, samples=100, seed=1)
    with pytest.raises(ValidationError):
        HardEvalConfig(confidence=confidence)


@pytest.mark.parametrize("confidence", [math.nextafter(0.5, 1.0), math.nextafter(1.0, 0.0)])
@pytest.mark.parametrize("samples", [1, 2, 1_000])
def test_bootstrap_index_stays_in_range(confidence: float, samples: int) -> None:
    bound = paired_lower_bound([[0.0, 1.0]], confidence=confidence, samples=samples, seed=1)
    assert 0.0 <= bound <= 1.0


def test_paired_lower_bound() -> None:
    def bound(strata: list[list[float]], confidence: float = 0.95) -> float:
        return paired_lower_bound(strata, confidence=confidence, samples=2_000, seed=1)

    # Constant strata have no sampling error, whatever their level.
    assert bound([[0.5] * 8, [0.25] * 8]) == 0.375
    mixed = [[1.0, 0.0] * 8]
    assert 0.2 < bound(mixed, 0.99) < bound(mixed, 0.8) < 0.5
    assert bound(mixed) == bound(mixed)
    assert bound([[1.0, -1.0] * 8]) < 0
    invalid: list[list[list[float]]] = [[], [[]], [[float("nan")]]]
    for bad in invalid:
        with pytest.raises(ValueError):
            bound(bad)
