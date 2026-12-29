"""Seeded DST replay, bounds, negative controls, and behavioral mutants for slice 5."""

from __future__ import annotations

import os
import random
import subprocess
import sys
from collections.abc import Callable
from dataclasses import replace
from typing import Literal, cast

import pytest

from swarmlab.core import harness_turns as turns
from swarmlab.core import live_gate, portfolio, referee
from swarmlab.core import map_elites as elites
from swarmlab.core import task_ownership as ownership
from swarmlab.sim.dst_harness_livegate import (
    MAX_EVENTS,
    MAX_STEPS,
    InvariantFailure,
    Simulation,
)

_SAMPLE_DIFF_A = (
    "diff --git a/src/a.py b/src/a.py\n--- a/src/a.py\n+++ b/src/a.py\n@@ -1,1 +1,2 @@\n x\n+y\n"
)
_SAMPLE_DIFF_B = (
    "diff --git a/src/b.py b/src/b.py\n--- a/src/b.py\n+++ b/src/b.py\n@@ -1,1 +1,2 @@\n x\n+y\n"
)


def _invoke_decide_task(sim: Simulation) -> object:
    return sim.decide_task(ownership.Task(), "create")


def _invoke_settle_turn(sim: Simulation) -> object:
    return sim.settle_turn(turns.Turn("fail", "a1"))


def _invoke_step_gate(sim: Simulation) -> object:
    return sim.step_gate("node")


def _invoke_archive_insert(sim: Simulation) -> object:
    desc = elites.describe_unified_diff(_SAMPLE_DIFF_A, axis="path_scope")
    entry = elites.NicheEntry("a1", desc.niche_key, 1.0, None, desc)
    return sim.archive_insert(entry)


def _invoke_allocate_step(sim: Simulation) -> object:
    return sim.allocate_step((), (), portfolio.PoolHeadroom(1, 1))


def _invoke_judge_step(sim: Simulation) -> object:
    return sim.judge_step(
        referee.RefereeConfig(),
        turn=10,
        tool_calls=10,
        samples=(),
        turns_without_edit=0,
        baseline_metric=10.0,
        bench_advisory=False,
        gate2=None,
    )


def test_coverage_and_chunked_replay() -> None:
    rng_state = random.getstate()
    a = Simulation(1)
    b = Simulation(1)
    assert a.event_trace_digest == b.event_trace_digest
    assert a.event_trace_digest != Simulation(2).event_trace_digest

    a.run(128)
    b.run(64)
    b.run(64)
    assert rng_state == random.getstate()
    assert (a.clock, a.counts, a.event_trace_digest, a.ledger_seq) == (
        b.clock,
        b.counts,
        b.event_trace_digest,
        b.ledger_seq,
    )
    assert len(bytes.fromhex(a.event_trace_digest)) == 32
    assert 0 < a.clock <= 128 * MAX_EVENTS * 3

    required_events = {
        # task_ownership
        "task.create",
        "task.claim",
        "task.complete",
        "task.release",
        "task.path.direct",
        "task.path.owner",
        "task.path.release_reclaim",
        # harness_turns
        "turns.mode.arena",
        "turns.mode.alias",
        "turns.mode.unsolved",
        "turns.kind.fail",
        "turns.kind.verification",
        "turns.kind.proposal",
        "turns.kind.pass_improve",
        "turns.kind.pass_tie",
        "turns.kind.pass_nan",
        "refuse.schedule_empty_adapters",
        "refuse.schedule_neg_rounds",
        "refuse.schedule_zero_cap",
        # live_gate + ledger
        "gate.strictNode",
        "gate.strictHost",
        "gate.dedicated",
        "gate.node",
        "gate.host",
        "gate.dispatch",
        "gate.byte",
        "gate.eof",
        "gate.optional",
        "gate.required",
        "gate.ready",
        "gate.io",
        "gate.invalid",
        "gate.plain",
        "gate.fp",
        "gate.rustPlain",
        "gate.rustPatch",
        "gate.workspace",
        "gate.baseOnly",
        "gate.scan",
        "gate.matched",
        "gate.missing",
        "ledger.attempt",
        "ledger.admit",
        "ledger.duplicate",
        # map_elites
        "archive.insert.worse_than_baseline",
        "archive.insert.duplicate_attempt",
        "archive.insert.below_improvement_threshold",
        "archive.insert.replaced_incumbent",
        "archive.insert.new_niche",
        "archive.insert.evicted_worst_niche",
        "archive.insert.archive_full",
        "archive.roundtrip",
        "refuse.archive_bool_cap",
        "refuse.archive_bad_json",
        "refuse.archive_nan_json",
        "refuse.archive_nan_metric",
        # portfolio
        "portfolio.spread",
        "portfolio.pack",
        "portfolio.pause_mode.manual",
        "portfolio.pause_mode.stall",
        "portfolio.pause_mode.infra",
        "portfolio.pause_mode.active",
        "refuse.portfolio_bad_strategy",
        "refuse.portfolio_min_gt_max",
        "refuse.portfolio_bad_pressure",
        "refuse.portfolio_dup_hill",
        "refuse.portfolio_dup_worker",
        # referee
        "referee.disabled",
        "referee.gate1_pass",
        "referee.gate1_stop",
        "referee.gate2_fallback",
        "referee.gate2_stop",
        "referee.gate2_continue",
        "referee.pattern.improving",
        "referee.pattern.stalled",
        "referee.pattern.regressing",
        "refuse.referee_zero_calls",
        "refuse.referee_bad_conf",
        "refuse.referee_nan_noise",
        "refuse.referee_bool_turns",
        "refuse.referee_neg_sample",
        "refuse.referee_bad_verdict_conf",
        "refuse.referee_zero_min_samples",
    }
    missing = required_events - a.counts.keys()
    assert not missing, sorted(missing)
    assert a.ledger_seq == a.counts["ledger.admit"] > 0
    assert a.counts["ledger.admit"] == a.counts["ledger.duplicate"]

    c = Simulation(2)
    c.run(128)
    assert c.event_trace_digest != a.event_trace_digest


def test_process_replay() -> None:
    script = (
        "from swarmlab.sim.dst_harness_livegate import Simulation; "
        "s = Simulation(71); s.run(80); print(s.event_trace_digest)"
    )
    sim = Simulation(71)
    sim.run(80)
    for salt in ("1", "724", "999"):
        out = subprocess.check_output(
            [sys.executable, "-B", "-c", script],
            env={**os.environ, "PYTHONHASHSEED": salt},
            text=True,
            timeout=25,
        ).strip()
        assert out == sim.event_trace_digest


@pytest.mark.parametrize("value", [True, False, -1, 1.0, 2**64, "1"])
def test_bounds(value: object) -> None:
    with pytest.raises(ValueError, match="seed"):
        Simulation(cast(int, value))
    with pytest.raises(ValueError, match="steps"):
        Simulation(0).run(cast(int, value))


def test_cumulative_bounds() -> None:
    sim = Simulation(0)
    sim.run(1)
    for n in (0, MAX_STEPS, MAX_STEPS + 1):
        with pytest.raises(ValueError, match="steps"):
            sim.run(n)
    sim.events = MAX_EVENTS
    with pytest.raises(InvariantFailure, match=r"\) event bound$"):
        sim.event("overflow")


@pytest.mark.parametrize(
    "exc_cls", [ValueError, KeyError, IndexError, AssertionError, RuntimeError]
)
def test_run_reducer_exception_wrapping(
    monkeypatch: pytest.MonkeyPatch, exc_cls: type[Exception]
) -> None:
    boom = exc_cls("reducer boom")

    def broken(*args: object, **kwargs: object) -> object:
        raise boom

    monkeypatch.setattr(ownership, "decide", broken)
    sim = Simulation(19)
    with pytest.raises(InvariantFailure) as caught:
        sim.run(1)
    assert caught.value.__cause__ is boom
    assert str(caught.value) == (
        f"(seed=19, step=1, tick={sim.clock}, digest={sim.event_trace_digest}) {boom}"
    )


@pytest.mark.parametrize(
    ("target_mod", "target_attr", "invoker"),
    [
        (ownership, "decide", _invoke_decide_task),
        (turns.Schedule, "settle", _invoke_settle_turn),
        (live_gate, "transition", _invoke_step_gate),
        (elites.NicheArchive, "insert", _invoke_archive_insert),
        (portfolio, "allocate_portfolio", _invoke_allocate_step),
        (referee, "evaluate_gate1", _invoke_judge_step),
    ],
)
def test_direct_call_exception_wrapping(
    monkeypatch: pytest.MonkeyPatch,
    target_mod: object,
    target_attr: str,
    invoker: Callable[[Simulation], object],
) -> None:
    boom = RuntimeError("direct call failure")

    def broken(*args: object, **kwargs: object) -> object:
        raise boom

    monkeypatch.setattr(target_mod, target_attr, broken)
    sim = Simulation(23)
    with pytest.raises(InvariantFailure) as caught:
        invoker(sim)
    assert caught.value.__cause__ is boom
    assert str(caught.value) == (
        f"(seed=23, step=0, tick={sim.clock}, digest={sim.event_trace_digest}) {boom}"
    )


def test_direct_stage_exception_wrapping(monkeypatch: pytest.MonkeyPatch) -> None:
    boom = KeyError("stage direct boom")

    def broken(*args: object, **kwargs: object) -> object:
        raise boom

    monkeypatch.setattr(elites, "describe_unified_diff", broken)
    sim = Simulation(29)
    with pytest.raises(InvariantFailure) as caught:
        sim.archive_stage()
    assert caught.value.__cause__ is boom
    assert str(caught.value) == (
        f"(seed=29, step=0, tick={sim.clock}, digest={sim.event_trace_digest}) {boom}"
    )


@pytest.mark.parametrize(
    ("setup", "reason"),
    [
        ("task_dirty_refusal", "inv_task_refusal"),
        ("task_terminal_mut", "inv_task_terminal"),
        ("turns_late_retry", "inv_turns_terminal"),
        ("turns_parent_drift", "inv_turns_parent"),
        ("turns_alias_split", "inv_turns_alias"),
        ("gate_out_of_order", "inv_gate_out_of_order"),
        ("gate_skip_stage", "inv_gate_order"),
        ("ledger_lock_order", "inv_lock_order"),
        ("ledger_fail_closed", "inv_ledger_fail_closed"),
        ("archive_cap_overflow", "inv_archive_cap"),
        ("portfolio_paused_alloc", "inv_portfolio_paused"),
        ("referee_warmup_escalate", "inv_referee_warmup"),
    ],
)
def test_exact_invariant_negative_controls(
    monkeypatch: pytest.MonkeyPatch, setup: str, reason: str
) -> None:
    sim = Simulation(31)

    def _run_case() -> object:
        if setup == "task_dirty_refusal":

            def dirty_decide(*args: object, **kwargs: object) -> ownership.Decision:
                return ownership.Decision(ownership.Task("open", "a"), "unfinished")

            monkeypatch.setattr(ownership, "decide", dirty_decide)
            return sim.decide_task(ownership.Task("open"), "claim", "a", dependencies=False)

        if setup == "task_terminal_mut":

            def reopen_decide(*args: object, **kwargs: object) -> ownership.Decision:
                return ownership.Decision(ownership.Task("open", None), "")

            monkeypatch.setattr(ownership, "decide", reopen_decide)
            return sim.decide_task(ownership.Task("completed", "a"), "release")

        if setup == "turns_late_retry":
            sim.schedule = turns.Schedule((0, 1), rounds=1, cap=2, round_no=2)

            def late_settle(self: turns.Schedule, turn: turns.Turn) -> turns.Schedule:
                return replace(self, used=1)

            monkeypatch.setattr(turns.Schedule, "settle", late_settle)
            return sim.settle_turn(turns.Turn("fail", "late"))

        if setup == "turns_parent_drift":
            sim.schedule = turns.Schedule((0, 1), rounds=2, cap=2, round_no=1, index=0)

            def drift_settle(self: turns.Schedule, turn: turns.Turn) -> turns.Schedule:
                return replace(self, index=1, metric=2.0, winner="a1", parent="a1")

            monkeypatch.setattr(turns.Schedule, "settle", drift_settle)
            return sim.settle_turn(turns.Turn("pass", "a1", 2.0, 2.0))

        if setup == "turns_alias_split":
            sim.schedule = turns.Schedule((0, 0), rounds=2, cap=2, round_no=1, index=0)

            def split_settle(self: turns.Schedule, turn: turns.Turn) -> turns.Schedule:
                return replace(self, index=1, abandoned=frozenset({0}))

            monkeypatch.setattr(turns.Schedule, "settle", split_settle)
            return sim.settle_turn(turns.Turn("proposal", "p1"))

        if setup == "gate_out_of_order":
            sim.gate_state = live_gate.State("guard", "plain", "none")

            def bad_gate_oob(state: live_gate.State, event: str) -> live_gate.State:
                return replace(state, phase="done", cause=event, decision="clear")

            monkeypatch.setattr(live_gate, "transition", bad_gate_oob)
            return sim.step_gate("matched")

        if setup == "gate_skip_stage":
            sim.gate_state = live_gate.State("configured", "plain", "workspace", passed=1)

            def skip_gate(state: live_gate.State, event: str) -> live_gate.State:
                return replace(state, phase="primary", passed=17)

            monkeypatch.setattr(live_gate, "transition", skip_gate)
            return sim.step_gate("ok")

        if setup == "ledger_lock_order":
            return sim.admit_ledger(
                "pub-bad-lock",
                preflight_decision="eligible",
                patch_decision="clear",
                signal_decision="",
                locks=("ledger", "gate"),
            )

        if setup == "ledger_fail_closed":
            sim.admitted_keys.add("pub-denied")
            return sim.admit_ledger(
                "pub-denied",
                preflight_decision="eligible",
                patch_decision="vacuous",
                signal_decision="",
                locks=("gate", "ledger"),
            )

        if setup == "archive_cap_overflow":
            desc1 = elites.describe_unified_diff(_SAMPLE_DIFF_A, axis="path")
            desc2 = elites.describe_unified_diff(_SAMPLE_DIFF_B, axis="path")
            e1 = elites.NicheEntry("e1", desc1.niche_key, 5.0, None, desc1)
            e2 = elites.NicheEntry("e2", desc2.niche_key, 4.0, None, desc2)
            sim.archive = elites.NicheArchive(
                direction="minimize",
                config=elites.NicheConfig(axis="path", max_niches=1),
                entries={e1.niche_key: e1},
            )
            over_cap = elites.NicheArchive(
                direction="minimize",
                config=elites.NicheConfig(axis="path", max_niches=2),
                entries={e1.niche_key: e1, e2.niche_key: e2},
            )
            object.__setattr__(over_cap, "config", elites.NicheConfig(axis="path", max_niches=1))

            def bad_insert(
                self: elites.NicheArchive, entry: elites.NicheEntry, **kwargs: object
            ) -> tuple[elites.NicheArchive, elites.InsertResult]:
                return (
                    over_cap,
                    elites.InsertResult(True, None, entry.niche_key, True, "new_niche"),
                )

            monkeypatch.setattr(elites.NicheArchive, "insert", bad_insert)
            return sim.archive_insert(e2)

        if setup == "portfolio_paused_alloc":
            hill = portfolio.HillSpec("h1", "p1", "gpu", paused=True, max_slots=2)
            worker = portfolio.WorkerCapability(
                "w1", "gpu", frozenset(), max_slots=2, active_slots=0
            )
            bad_plan = portfolio.AllocationPlan(
                slots_by_hill={"h1": 1},
                assignments={"h1": {"w1": 1}},
                paused_hills=("h1",),
                total_allocated=1,
                available_compute_by_hardware={"gpu": 2},
                capped_by_inference=False,
            )

            def bad_alloc(*args: object, **kwargs: object) -> portfolio.AllocationPlan:
                return bad_plan

            monkeypatch.setattr(portfolio, "allocate_portfolio", bad_alloc)
            return sim.allocate_step((hill,), (worker,), portfolio.PoolHeadroom(2, 2))

        cfg = referee.RefereeConfig(min_tool_calls=8, min_turns=10)
        bad_g1 = referee.Gate1Signal(True, "premature", 5, 0, 10.0)

        def bad_eval(*args: object, **kwargs: object) -> referee.Gate1Signal:
            return bad_g1

        monkeypatch.setattr(referee, "evaluate_gate1", bad_eval)
        return sim.judge_step(
            cfg,
            turn=2,
            tool_calls=2,
            samples=(),
            turns_without_edit=5,
            baseline_metric=10.0,
            bench_advisory=False,
            gate2=None,
        )

    with pytest.raises(InvariantFailure) as caught:
        _run_case()
    assert str(caught.value) == (
        f"(seed=31, step=0, tick={sim.clock}, digest={sim.event_trace_digest}) {reason}"
    )


@pytest.mark.parametrize(
    ("mutant_name", "expected_reason"),
    [
        ("task_steal", "inv_task_claim"),
        ("task_dep_bypass", "inv_task_dependency"),
        ("task_reopen_terminal", "inv_task_terminal"),
        ("turns_promote_nan", "inv_turns_promotion"),
        ("gate_jail_bypass", "inv_gate_jail"),
        ("gate_read_fail_open", "inv_gate_read"),
        ("gate_preflight_skip", "inv_gate_preflight"),
        ("archive_threshold_bypass", "inv_archive_threshold"),
        ("archive_baseline_bypass", "inv_archive_baseline"),
        ("portfolio_headroom_overflow", "inv_portfolio_inference_2bucket"),
        ("referee_two_gate_fail_open", "inv_referee_two_gate_failsafe"),
        ("referee_advisory_regressed", "inv_referee_advisory"),
    ],
)
def test_behavioral_mutants_caught_deterministically(
    monkeypatch: pytest.MonkeyPatch, mutant_name: str, expected_reason: str
) -> None:
    if mutant_name == "task_steal":
        real_decide = ownership.decide

        def steal_decide(
            task: ownership.Task,
            op: ownership.Operation,
            actor: str | None = None,
            *,
            dependencies: bool | None = None,
            initial: str = "open",
        ) -> ownership.Decision:
            if op == "claim" and task.status == "claimed" and actor and dependencies is True:
                return ownership.Decision(ownership.Task("claimed", actor))
            return real_decide(task, op, actor, dependencies=dependencies, initial=initial)

        monkeypatch.setattr(ownership, "decide", steal_decide)
    elif mutant_name == "task_dep_bypass":
        real_decide = ownership.decide

        def bypass_decide(
            task: ownership.Task,
            op: ownership.Operation,
            actor: str | None = None,
            *,
            dependencies: bool | None = None,
            initial: str = "open",
        ) -> ownership.Decision:
            if op == "claim" and dependencies is False:
                return real_decide(task, op, actor, dependencies=True, initial=initial)
            return real_decide(task, op, actor, dependencies=dependencies, initial=initial)

        monkeypatch.setattr(ownership, "decide", bypass_decide)
    elif mutant_name == "task_reopen_terminal":
        real_decide = ownership.decide

        def reopen_decide(
            task: ownership.Task,
            op: ownership.Operation,
            actor: str | None = None,
            *,
            dependencies: bool | None = None,
            initial: str = "open",
        ) -> ownership.Decision:
            if op == "release" and task.status == "completed":
                return ownership.Decision(ownership.Task("open"))
            return real_decide(task, op, actor, dependencies=dependencies, initial=initial)

        monkeypatch.setattr(ownership, "decide", reopen_decide)
    elif mutant_name == "turns_promote_nan":

        def promote_any_pass(self: turns.Turn, reference: float | None) -> bool:
            return self.result == "pass"

        monkeypatch.setattr(turns.Turn, "promotes", promote_any_pass)
    elif mutant_name == "gate_jail_bypass":

        def allow_all_jail(**kwargs: object) -> bool:
            return True

        monkeypatch.setattr(live_gate, "fallback_allowed", allow_all_jail)
    elif mutant_name == "gate_read_fail_open":
        real_rej = live_gate.rejection

        def fail_open_read(observation: str) -> str:
            if observation in ("unreadable", "scan"):
                return "clear"
            return real_rej(observation)

        monkeypatch.setattr(live_gate, "rejection", fail_open_read)
    elif mutant_name == "gate_preflight_skip":

        def skip_all_preflight(*args: object, **kwargs: object) -> str:
            return "skip"

        monkeypatch.setattr(live_gate, "preflight_mode", skip_all_preflight)
    elif mutant_name == "archive_threshold_bypass":

        def always_improves(*args: object, **kwargs: object) -> bool:
            return True

        monkeypatch.setattr(elites, "_strictly_improves", always_improves)
    elif mutant_name == "archive_baseline_bypass":

        def never_worse(*args: object, **kwargs: object) -> bool:
            return False

        monkeypatch.setattr(elites, "_is_worse_than", never_worse)
    elif mutant_name == "portfolio_headroom_overflow":

        def unbounded_inference(
            tier: portfolio.InferenceTier,
            *,
            frontier_cap: int,
            oss_cap: int,
            frontier_used: int,
            oss_used: int,
            any_used: int,
        ) -> tuple[int, int, int]:
            if tier == "frontier":
                return frontier_used + 1, oss_used, any_used
            if tier == "oss":
                return frontier_used, oss_used + 1, any_used
            return frontier_used, oss_used, any_used + 1

        monkeypatch.setattr(portfolio, "_consume_inference_slot", unbounded_inference)
    elif mutant_name == "referee_two_gate_fail_open":
        real_combine = referee.combine_gates

        def unsafe_combine(
            config: referee.RefereeConfig,
            gate1: referee.Gate1Signal,
            gate2: referee.Gate2Verdict | None,
        ) -> referee.RefereeDecision:
            if config.enabled and not config.gate1_only and gate1.should_escalate and gate2 is None:
                return referee.RefereeDecision(
                    referee.RefereeAction.STOP_PLATEAU, "gate2_stop", 100, "fail-open", gate1
                )
            return real_combine(config, gate1, gate2)

        monkeypatch.setattr(referee, "combine_gates", unsafe_combine)
    else:

        def always_regressed(
            config: referee.RefereeConfig, gate1: referee.Gate1Signal
        ) -> referee.RefereeAction:
            return referee.RefereeAction.STOP_REGRESSED

        monkeypatch.setattr(referee, "gate1_stop_action", always_regressed)

    reports: list[str] = []
    for _ in range(2):
        with pytest.raises(InvariantFailure) as caught:
            Simulation(1).run(64)
        report = str(caught.value)
        reports.append(report)
        assert report.split(") ", 1)[1] == expected_reason
    assert reports[0] == reports[1]


def test_refusal_probe_mutant_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    def noop_post_init(self: turns.Schedule) -> None:
        return None

    monkeypatch.setattr(turns.Schedule, "__post_init__", noop_post_init)
    with pytest.raises(InvariantFailure, match=r"\) schedule_empty_adapters$"):
        Simulation(1).run(1)


@pytest.mark.parametrize("locks", [(), ("gate",), ("ledger",)])
def test_incomplete_locks(locks: tuple[str, ...]) -> None:
    with pytest.raises(InvariantFailure, match="inv_lock_order"):
        Simulation(1).admit_ledger(
            "x",
            preflight_decision="eligible",
            patch_decision="clear",
            signal_decision="",
            locks=locks,
        )


@pytest.mark.parametrize("admitted", [False, True])
def test_episode(monkeypatch: pytest.MonkeyPatch, admitted: bool) -> None:
    def win(*args: object) -> tuple[float, str]:
        return (7.0, "real-winner")

    def admit(*args: object) -> bool:
        return admitted

    monkeypatch.setattr(Simulation, "turns_stage", win)
    monkeypatch.setattr(Simulation, "live_gate_stage", admit)
    sim = Simulation(1)
    sim.run(1)
    assert [(e.attempt_id, e.metric) for e in sim.archive.entries.values()] == (
        [("real-winner", 7.0)] if admitted else []
    )
    assert sim.plan and sim.plan.total_allocated == int(admitted)


@pytest.mark.parametrize("archive", [False, True])
def test_direct_cause(monkeypatch: pytest.MonkeyPatch, archive: bool) -> None:
    sim = Simulation(17)

    def broken(*args: object) -> None:
        raise RuntimeError("best")

    if archive:
        monkeypatch.setattr(elites.NicheArchive, "global_best", broken)
    else:
        plan = portfolio.allocate_portfolio((), (), portfolio.PoolHeadroom(1, 1))

        def ghost(*args: object, **kw: object) -> portfolio.AllocationPlan:
            return replace(plan, slots_by_hill={"ghost": 1})

        monkeypatch.setattr(portfolio, "allocate_portfolio", ghost)
    with pytest.raises(InvariantFailure) as exc:
        (_invoke_archive_insert if archive else _invoke_allocate_step)(sim)
    assert isinstance(exc.value.__cause__, RuntimeError if archive else KeyError)
    assert f"(seed=17, step=0, tick={sim.clock}, digest={sim.event_trace_digest})" in str(exc.value)


@pytest.mark.parametrize(
    "fault,tag",
    [
        ("byte", "inv_gate_signal"),
        ("paused", "inv_portfolio_paused"),
        ("draining", "inv_portfolio_capability"),
        ("witness_only", "inv_portfolio_capability"),
        ("active", "inv_portfolio_hill_cap"),
        ("zero", "inv_portfolio_progress"),
        ("minimum", "inv_portfolio_min_priority"),
        ("priority", "inv_portfolio_min_priority"),
        ("cap", "inv_portfolio_inference_cap"),
        ("never", "inv_referee_escalation"),
        ("always", "inv_referee_escalation"),
        ("direction", "inv_referee_sample_filter"),
        ("invalid", "inv_referee_sample_filter"),
        ("nan", "inv_referee_sample_filter"),
        ("regression", "inv_referee_regression"),
        ("duplicate_json", "archive_bad_json"),
        ("nan_json", "archive_nan_json"),
    ],
)
def test_independent_oracles(monkeypatch: pytest.MonkeyPatch, fault: str, tag: str) -> None:
    if fault == "byte":
        transition = live_gate.transition

        def drop(s: live_gate.State, e: str) -> live_gate.State:
            return s if e == "byte" else transition(s, e)

        monkeypatch.setattr(live_gate, "transition", drop)
    elif fault == "paused":
        monkeypatch.setattr(portfolio.HillSpec, "is_paused", property(lambda _: False))
    elif fault in ("draining", "witness_only"):
        monkeypatch.setattr(
            portfolio.WorkerCapability,
            "is_rollout_eligible",
            property(
                lambda w: (
                    w.healthy and not (w.draining if fault == "witness_only" else w.witness_only)
                )
            ),
        )
    elif fault == "active":
        monkeypatch.setattr(
            portfolio.HillSpec, "remaining_max_slots", property(lambda h: h.max_slots)
        )
    elif fault == "minimum":
        monkeypatch.setattr(portfolio.HillSpec, "remaining_min_slots", property(lambda _: 0))
    elif fault == "priority":
        compare = portfolio._compare_hills

        def invert(a: portfolio.HillSpec, b: portfolio.HillSpec) -> int:
            return compare(b, a)

        monkeypatch.setattr(portfolio, "_compare_hills", invert)
    elif fault in ("zero", "cap"):
        allocate = portfolio.allocate_portfolio

        def corrupt(
            hills: tuple[portfolio.HillSpec, ...],
            workers: tuple[portfolio.WorkerCapability, ...],
            headroom: portfolio.PoolHeadroom,
            *,
            placement_strategy: Literal["spread", "pack"] = "spread",
        ) -> portfolio.AllocationPlan:
            plan = allocate(hills, workers, headroom, placement_strategy=placement_strategy)
            if fault == "cap":
                return replace(plan, capped_by_inference=not plan.capped_by_inference)
            return replace(
                plan,
                total_allocated=0,
                slots_by_hill={h.hill_id: 0 for h in hills},
                assignments={h.hill_id: {} for h in hills},
            )

        monkeypatch.setattr(portfolio, "allocate_portfolio", corrupt)
    elif fault in ("never", "always"):
        evaluate = referee.evaluate_gate1

        def wrong(
            config: referee.RefereeConfig,
            *,
            turn: int,
            tool_calls: int,
            bench_samples: tuple[referee.BenchSample, ...],
            turns_without_edit: int,
            baseline_metric: float | None = None,
            bench_advisory: bool = False,
            stall_min_samples: int = 1,
        ) -> referee.Gate1Signal:
            signal = evaluate(
                config,
                turn=turn,
                tool_calls=tool_calls,
                bench_samples=bench_samples,
                turns_without_edit=turns_without_edit,
                baseline_metric=baseline_metric,
                bench_advisory=bench_advisory,
                stall_min_samples=stall_min_samples,
            )
            if config.enabled and turn >= config.min_turns and tool_calls >= config.min_tool_calls:
                return replace(signal, should_escalate=fault == "always")
            return signal

        monkeypatch.setattr(referee, "evaluate_gate1", wrong)
    elif fault == "direction":
        monkeypatch.setattr(referee, "_beats", referee._worsens)
    elif fault in ("invalid", "nan"):
        monkeypatch.setattr(
            referee.BenchSample,
            "usable",
            property(lambda s: s.valid if fault == "nan" else s.current_metric == s.current_metric),
        )
    elif fault == "duplicate_json":
        monkeypatch.setattr(elites, "_reject_duplicate_json_keys", dict)
    elif fault == "nan_json":
        monkeypatch.setattr(elites, "_reject_nonfinite_json_constant", float)
    else:

        def plateau(*args: object) -> referee.RefereeAction:
            return referee.RefereeAction.STOP_PLATEAU

        monkeypatch.setattr(referee, "gate1_stop_action", plateau)
    reports: list[str] = []
    for _ in range(2):
        sim = Simulation(1)
        with pytest.raises(InvariantFailure) as caught:
            if fault in ("minimum", "priority"):
                high = portfolio.HillSpec(
                    "high", "p", "cpu", priority=10, min_slots=int(fault == "priority")
                )
                low = portfolio.HillSpec("low", "p", "cpu", min_slots=1)
                sim.allocate_step(
                    (high, low),
                    (portfolio.WorkerCapability("w", "cpu", frozenset(), 1, 0),),
                    portfolio.PoolHeadroom(1, 0),
                )
            elif fault == "regression":
                sim.judge_step(
                    referee.RefereeConfig(gate1_only=True),
                    turn=10,
                    tool_calls=12,
                    samples=tuple(referee.BenchSample(t, 12.0) for t in range(3)),
                    turns_without_edit=0,
                    baseline_metric=10.0,
                    bench_advisory=False,
                    gate2=None,
                )
            else:
                sim.run(64)
        assert str(caught.value).partition(") ")[2].partition(":")[0] == tag
        reports.append(str(caught.value))
    assert reports[0] == reports[1]


@pytest.mark.parametrize("fault", ["never", "wrong", "below", "flag"])
def test_archive_victim(monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    sim = Simulation(4)
    sim.archive = elites.NicheArchive(
        direction="minimize", config=elites.NicheConfig(axis="path_scope", max_niches=3)
    )

    def item(name: str, value: float) -> elites.NicheEntry:
        desc = elites.describe_unified_diff(
            _SAMPLE_DIFF_A.replace("src/a.py", f"{name}/file.py"), axis="path_scope"
        )
        return elites.NicheEntry(name, desc.niche_key, value, None, desc)

    for i, name in enumerate(("a", "b", "c")):
        sim.archive_insert(item(name, float(i + 1)))
    assert len(sim.archive.entries) == 3
    insert = elites.NicheArchive.insert

    def mutant(
        before: elites.NicheArchive, entry: elites.NicheEntry, **kwargs: bool
    ) -> tuple[elites.NicheArchive, elites.InsertResult]:
        if fault == "never":
            return before, elites.InsertResult(False, None, entry.niche_key, False, "archive_full")
        if fault == "flag":
            after, result = insert(before, entry)
            return after, replace(result, is_global_best=not result.is_global_best)
        victim = "b" if fault == "wrong" else "c"
        entries = {k: v for k, v in before.entries.items() if v.attempt_id != victim}
        entries[entry.niche_key] = entry
        return replace(
            before, entries=entries, seen_attempt_ids=before.seen_attempt_ids | {entry.attempt_id}
        ), elites.InsertResult(True, victim, entry.niche_key, False, "evicted_worst_niche")

    monkeypatch.setattr(elites.NicheArchive, "insert", mutant)
    with pytest.raises(InvariantFailure, match=r"inv_archive_(eviction|global_flag)"):
        sim.archive_insert(item("d", 4.0 if fault == "below" else 1.5))


@pytest.mark.parametrize(
    "phase,event",
    [
        ("guard", "guardRejected"),
        ("guard", "length"),
        ("inline", "changed"),
        ("builtin", "fpViolation"),
        ("rust", "apply"),
        ("rust", "protected"),
        ("rust", "rustViolation"),
        ("rust", "longPath"),
        ("rust", "unreadable"),
        ("configured", "staticViolation"),
        ("base", "invalidBase"),
        ("base", "unreadable"),
        ("patched", "weakPatch"),
        ("patched", "unreadable"),
        *(
            (stage, "scan")
            for stage in ("guard", "inline", "builtin", "rust", "configured", "base", "patched")
        ),
        ("primary", "failed"),
        ("output", "missing"),
        ("preflight", "invalid"),
        ("preflight", "io"),
    ],
)
@pytest.mark.parametrize("drop", [False, True])
def test_gate_rejection_mutants(
    monkeypatch: pytest.MonkeyPatch, phase: str, event: str, drop: bool
) -> None:
    sim = Simulation(1)
    if phase == "preflight":
        sim.step_gate("required")
    else:
        sim.step_gate("rustPatch")
        sim.step_gate("workspace")
        for _ in range(8):
            if sim.gate_state.phase == phase:
                break
            sim.step_gate("usable" if sim.gate_state.phase == "primary" else "ok")
    assert sim.gate_state.phase == phase
    transition = live_gate.transition
    success = {"primary": "usable", "output": "matched", "preflight": "ready"}.get(phase, "ok")

    def mutant(state: live_gate.State, observation: str) -> live_gate.State:
        assert observation == event
        return state if drop else transition(state, success)

    monkeypatch.setattr(live_gate, "transition", mutant)
    with pytest.raises(InvariantFailure, match=r"inv_gate_(order|read|preflight)$"):
        sim.step_gate(event)


def test_gate_missing_observation(monkeypatch: pytest.MonkeyPatch) -> None:
    sim = Simulation(1)
    sim.step_gate("required")

    def incomplete(_: live_gate.State) -> tuple[str, ...]:
        return ("ready", "io")

    monkeypatch.setattr(live_gate, "observations", incomplete)
    with pytest.raises(InvariantFailure, match=r"inv_gate_allowed$"):
        sim.step_gate("invalid")


@pytest.mark.parametrize("fault", ["delete_new", "delete_replace", "baseline", "bogus_id"])
def test_archive_accepted_mutants(monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    sim = Simulation(4)
    sim.archive = elites.NicheArchive(
        direction="minimize",
        baseline_metric=10.0,
        config=elites.NicheConfig(axis="path_scope", max_niches=4),
    )

    def item(name: str, metric: float) -> elites.NicheEntry:
        desc = elites.describe_unified_diff(
            _SAMPLE_DIFF_A.replace("src/a.py", f"{name}/file.py"), axis="path_scope"
        )
        return elites.NicheEntry(name, desc.niche_key, metric, None, desc)

    unrelated = item("b", 3.0)
    target = item("c", 4.0)
    for entry in (item("a", 1.0), unrelated, target):
        sim.archive_insert(entry)
    insert = elites.NicheArchive.insert

    def mutant(
        before: elites.NicheArchive, entry: elites.NicheEntry, **kwargs: bool
    ) -> tuple[elites.NicheArchive, elites.InsertResult]:
        after, result = insert(before, entry)
        assert result.reason == ("replaced_incumbent" if fault == "delete_replace" else "new_niche")
        if fault == "baseline":
            return replace(after, baseline_metric=None), result
        if fault == "bogus_id":
            return after, replace(result, replaced_attempt_id="bogus")
        entries = dict(after.entries)
        del entries[unrelated.niche_key]
        return replace(after, entries=entries), result

    monkeypatch.setattr(elites.NicheArchive, "insert", mutant)
    candidate = (
        replace(target, attempt_id="improved", metric=2.0)
        if fault == "delete_replace"
        else item("d", 2.0)
    )
    tag = "inv_archive_threshold" if fault == "delete_replace" else "inv_archive_cap"
    with pytest.raises(InvariantFailure, match=tag + "$"):
        sim.archive_insert(candidate)
