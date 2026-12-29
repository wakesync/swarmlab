"""Seeded DST replay, bounds, negative controls, and behavioral mutants for slice 5."""

from __future__ import annotations

import os
import random
import subprocess
import sys
from collections.abc import Callable
from dataclasses import replace
from typing import cast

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
