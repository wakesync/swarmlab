"""Exhaustive Quint relation parity, Rust ITF replay, and mutant rejection."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from swarmlab.core.adapter_subreaper import (
    AdapterSubreaperState,
    Event,
    Lifecycle,
    check_invariants,
)
from swarmlab.core.itf import replay_itf_trace

SPEC = Path(__file__).resolve().parents[1] / "specs/quint/adapter_subreaper_lifecycle.qnt"


def _simulate(*args: str, spec: Path = SPEC, steps: int = 40) -> int:
    quint = shutil.which("quint") or shutil.which(str(Path.home() / ".npm-global/bin/quint"))
    assert quint, "Quint not installed"
    return subprocess.run(
        [
            quint,
            "run",
            str(spec),
            "--backend=rust",
            "--n-threads=1",
            "--seed=35",
            f"--max-steps={steps}",
            "--verbosity=0",
            *args,
        ],
        timeout=90,
        check=False,
    ).returncode


def test_exhaustive_bidirectional_quint_parity(tmp_path: Path) -> None:
    """Expand both graphs independently to a fixed point, comparing every enabled edge."""
    machine = Lifecycle()
    pending = [machine.initial()]
    seen: set[AdapterSubreaperState] = set()
    expected: dict[str, dict[Event, object]] = {}
    while pending:
        state = pending.pop()
        if state in seen:
            continue
        seen.add(state)
        assert all(check_invariants(state).values()), state
        edges: dict[Event, object] = {}
        for event in machine.actions(state):
            target = machine.step(state, event)
            if target is not state:
                edges[event] = machine.project(target)["s"]
                pending.append(target)
        expected[json.dumps(machine.project(state)["s"], sort_keys=True)] = edges

    # One frontier per ITF step. Refused events are stutters and add no edges.
    oracle = tmp_path / SPEC.name
    oracle.write_text(
        SPEC.read_text().rsplit("}", 1)[0]
        + """
  var frontier: Set[State]
  var visited: Set[State]
  val rows = frontier.map(x => {source:x, edges:relation(x,"none").filter(e => e.result.accepted)})
  var batch: Set[{source:State, edges:Set[{event:Event,result:{accepted:bool,post:State}}]}]
  action start = all {s'=empty, frontier'=Set(empty), visited'=Set(empty), batch'=Set()}
  action explore = {
    val nextStates = rows.map(r => r.edges.map(e => e.result.post)).flatten()
    all {s'=s, batch'=rows, frontier'=nextStates.exclude(visited), visited'=visited.union(nextStates)}
  }
}
"""
    )
    out = tmp_path / "rows.json"
    assert (
        _simulate(
            "--init=start",
            "--step=explore",
            "--max-samples=1",
            f"--out-itf={out}",
            spec=oracle,
            steps=16,
        )
        == 0
    )
    states = json.loads(
        out.read_text(), object_hook=lambda d: int(d["#bigint"]) if "#bigint" in d else d
    )["states"]
    assert states[-1]["frontier"]["#set"] == []
    for frame in states:
        for row in frame["batch"]["#set"]:
            source = json.dumps(row["source"], sort_keys=True)
            actual = {
                (e["event"]["op"], e["event"]["arg"]): e["result"]["post"]
                for e in row["edges"]["#set"]
            }
            assert len(actual) == len(row["edges"]["#set"])
            assert expected.pop(source) == actual, source
    assert not expected
    assert len(seen) == 1139
    assert any(s.record == "Sboot" and s.outcome == "cancelled" for s in seen)
    assert any(
        s.record == "Xnonzero" and s.outcome == "timeout" and not s.supervisor_stop for s in seen
    )
    assert any(s.phase == "settled" and s.outcome == "ok" and s.drained for s in seen)
    assert any(
        s.phase == "settled" and s.outcome == "spawn_error" and not s.c_write_created for s in seen
    )
    assert any(s.phase == "settled" and s.auto_reaped and s.outcome == "nonzero" for s in seen)
    assert any(s.phase == "settled" and s.auto_reaped and s.outcome == "signaled" for s in seen)
    assert any(
        s.phase == "settled" and s.auto_reaped and s.outcome == "protocol_error" for s in seen
    )
    assert any(s.phase == "draining" and s.descendants == 2 and s.competing_signal for s in seen)
    assert any(s.phase == "settled" and s.competing_signal and s.drained for s in seen)
    assert any(
        s.phase == "settled" and s.outcome == "cleanup_timeout" and s.record == "C" for s in seen
    )
    assert any(
        s.phase == "settled" and s.outcome == "subreaper_error" and s.record == "R" for s in seen
    )
    assert any(s.phase == "settled" and s.outcome == "timeout" for s in seen)
    assert any(s.phase == "settled" and s.outcome == "cancelled" for s in seen)


def test_seeded_itf_replay(tmp_path: Path) -> None:
    """Replay 500 Rust-generated ITF traces through the pure Python reducer."""
    assert (
        _simulate(
            "--max-samples=500",
            "--n-traces=500",
            f"--out-itf={tmp_path}/trace_{{seq}}.json",
        )
        == 0
    )
    traces = sorted(tmp_path.glob("*.json"))
    assert len(traces) == 500
    machine = Lifecycle()
    visited: list[AdapterSubreaperState] = []

    def _visit(state: AdapterSubreaperState) -> None:
        assert all(check_invariants(state).values()), state
        visited.append(state)

    for path in traces:
        replay_itf_trace(machine, path.read_text(encoding="utf-8"), visit=_visit)

    assert len(visited) == 20500
    assert any(s.phase == "settled" and s.outcome == "ok" and s.drained for s in visited)
    assert any(
        s.phase == "settled" and s.outcome == "spawn_error" and not s.c_write_created
        for s in visited
    )
    assert any(s.phase == "settled" and s.auto_reaped and s.outcome == "nonzero" for s in visited)
    assert any(
        s.phase == "settled" and s.auto_reaped and s.outcome == "protocol_error" for s in visited
    )
    assert any(s.phase == "settled" and s.competing_signal and s.drained for s in visited)
    assert any(
        s.phase == "settled" and s.outcome == "cleanup_timeout" and s.record == "C" for s in visited
    )
    assert any(
        s.phase == "settled" and s.outcome == "subreaper_error" and s.record == "R" for s in visited
    )
    assert any(s.phase == "settled" and s.outcome == "timeout" for s in visited)
    assert any(s.phase == "settled" and s.outcome == "cancelled" for s in visited)


@pytest.mark.parametrize(
    ("fault_step", "target_inv"),
    [
        ("buggyDoubleCloseStep", "inv_no_double_close"),
        ("buggyPipeLeakStep", "inv_pipes_closed_on_settle"),
        ("buggyMaskExitStep", "inv_exit_status_preserved"),
        ("buggyStopMaskStep", "inv_exit_status_preserved"),
        ("buggyLateStopRecordStep", "inv_exit_status_preserved"),
        ("buggyBootCancelSpawnStep", "inv_boot_cancel_prevents_spawn"),
        ("buggyEarlyDrainStep", "inv_drained_requires_empty_tree"),
        ("buggyStalePgidStep", "inv_no_stale_pgid_signal"),
        ("buggyCleanupIgnoreStep", "inv_cleanup_timeout_fails_closed"),
        ("buggySubreaperSpawnStep", "inv_subreaper_gates_spawn"),
    ],
)
def test_quint_mutants_rejected(tmp_path: Path, fault_step: str, target_inv: str) -> None:
    """Every Quint dropped-guard counterexample must be rejected by ITF replay."""
    trace_path = tmp_path / f"{fault_step}.json"
    assert (
        _simulate(
            "--max-samples=2000",
            f"--step={fault_step}",
            f"--invariant={target_inv}",
            f"--out-itf={trace_path}",
        )
        == 1
    )
    valid: list[AdapterSubreaperState] = []
    with pytest.raises(ValueError, match="step "):
        replay_itf_trace(Lifecycle(), trace_path.read_text(encoding="utf-8"), visit=valid.append)
    assert len(valid) >= 2


@pytest.mark.parametrize(
    ("fault", "target_inv"),
    [
        ("double_close", "inv_no_double_close"),
        ("pipe_leak", "inv_pipes_closed_on_settle"),
        ("mask_exit", "inv_exit_status_preserved"),
        ("stop_mask", "inv_exit_status_preserved"),
        ("retroactive_stop", "inv_exit_status_preserved"),
        ("boot_cancel_spawn", "inv_boot_cancel_prevents_spawn"),
        ("early_drain", "inv_drained_requires_empty_tree"),
        ("stale_pgid", "inv_no_stale_pgid_signal"),
        ("cleanup_ignore", "inv_cleanup_timeout_fails_closed"),
        ("subreaper_spawn", "inv_subreaper_gates_spawn"),
    ],
)
def test_python_reducer_mutants_killed(fault: str, target_inv: str) -> None:
    """Broken reducer variants must violate the formal invariant suite."""

    class Broken(Lifecycle):
        def step(self, state: AdapterSubreaperState, action: Event) -> AdapterSubreaperState:
            op, arg = action
            if fault == "double_close" and op == "close_parent_write" and state.phase == "settled":
                return replace(state, p_write_closed=state.p_write_closed + 1)
            if (
                fault == "pipe_leak"
                and op == "settle_spawn_fail"
                and state.phase == "spawn_failed"
                and not state.p_write_open
                and state.p_read_open
            ):
                return replace(state, phase="settled", outcome="spawn_error")
            if (
                fault == "mask_exit"
                and op == "settle"
                and arg == "auto_reaped"
                and state.phase == "reported"
                and state.record == "Xnonzero"
                and not state.p_write_open
                and not state.c_write_open
                and state.p_read_open
            ):
                return replace(
                    state,
                    phase="settled",
                    p_read_open=False,
                    p_read_closed=state.p_read_closed + 1,
                    auto_reaped=True,
                    outcome="ok",
                )
            if op == "drain_complete" and fault in ("stop_mask", "retroactive_stop"):
                report = super().step(state, action)
                if report is not state:
                    if fault == "stop_mask" and report.record == "Szero":
                        return replace(report, record="X0")
                    if fault == "retroactive_stop" and state.parent_stop != "none":
                        return replace(report, record="S" + state.target_exit)
                return report
            if fault == "boot_cancel_spawn" and op == "stop" and state.phase == "boot":
                stopped = super().step(state, action)
                if stopped.record == "Sboot":
                    return replace(
                        state,
                        phase="running",
                        leader="alive",
                        record="Sboot",
                        parent_stop=stopped.parent_stop,
                        supervisor_stop=True,
                    )
            if (
                fault == "early_drain"
                and op == "drain_complete"
                and state.phase == "draining"
                and state.leader == "reaped"
                and state.descendants > 0
                and state.c_write_open
            ):
                # Drop only the empty-tree guard. Settlement still follows the real report.
                report = super().step(replace(state, descendants=0), action)
                return replace(report, descendants=state.descendants)
            if fault == "stale_pgid" and op == "signal_group" and state.phase == "draining":
                # Attempt killpg without checking ownership of the leader first.
                return replace(state, stale_pgid_signal=state.leader == "reaped")
            if (
                fault == "cleanup_ignore"
                and op == "settle"
                and state.phase == "reported"
                and state.parent_stop == "none"
                and state.record == "C"
                and not state.p_write_open
                and not state.c_write_open
                and state.p_read_open
            ):
                return replace(
                    state,
                    phase="settled",
                    p_read_open=False,
                    p_read_closed=state.p_read_closed + 1,
                    outcome="nonzero",
                )
            if (
                fault == "subreaper_spawn"
                and op == "subreaper_fail"
                and state.phase == "boot"
                and state.c_write_open
            ):
                return replace(state, phase="running", record="R", leader="alive")
            return super().step(state, action)

    machine = Broken()
    pending = [machine.initial()]
    seen: set[AdapterSubreaperState] = set()
    violated = False
    while pending and not violated:
        cur = pending.pop()
        if cur in seen:
            continue
        seen.add(cur)
        failures = {name for name, ok in check_invariants(cur).items() if not ok}
        if failures:
            assert failures == {target_inv}, cur
            violated = True
            break
        for ev in machine.actions(cur):
            pending.append(machine.step(cur, ev))
    assert violated, f"mutant {fault} was not caught"
