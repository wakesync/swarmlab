"""Relation equality in both directions, seeded ITF replay and faults for both sandbox models."""

import json
import re
import shutil
import subprocess
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field, replace
from itertools import batched
from pathlib import Path
from typing import Protocol, cast

import pytest

from swarmlab.core.itf import StateMachine, replay_itf_trace
from swarmlab.core.sandbox_witness import (
    MUTANT_RUNS,
    RUNS,
    Attempt,
    Run,
    attempt_step,
    execution_step,
)

SPECS = Path(__file__).resolve().parents[1] / "specs/quint"
type Event = tuple[str, str]
# Whether the event was accepted, and the state after it. An accepted event may change nothing.
type Outcome[S] = tuple[bool, S]


def plain(*ops: str) -> list[Event]:
    return [(op, "") for op in ops]


class AttemptMachine:
    events: tuple[Event, ...] = (
        *(("begin", n) for n in "012"),
        *(("ok", patch) for patch in "ab"),
        *plain("ok", "scan", "hostile", "policy", "raised"),
        *(
            (op, place)
            for op in dict.fromkeys((*RUNS, *MUTANT_RUNS, "falseAccept"))
            for place in ("strong", "weak")
        ),
    )

    def initial(self) -> Attempt:
        return Attempt("a")

    def actions(self, state: Attempt) -> Iterable[Event]:
        return self.events

    def outcome(self, state: Attempt, action: Event) -> Outcome[Attempt]:
        try:
            return True, attempt_step(state, *action)
        except ValueError:
            return False, state

    def step(self, state: Attempt, action: Event) -> Attempt:
        return self.outcome(state, action)[1]

    def project(self, state: Attempt) -> dict[str, object]:
        return {"s": asdict(state)}

    def invariants(self, s: Attempt) -> dict[str, bool]:
        before = {"static": 0, "bind": 1, "apply": 3, "primary": 7, "mutant": 15, "judge": 15}
        fixed = {
            "scan": "error",
            "raised": "error",
            "mismatch": "error",
            "hostile": "rejected_hostile",
            "policy": "rejected_vacuous",
        }
        refusal = "rejected_vacuous" if s.mutant == "accepted" else "error"
        judged: dict[str, tuple[str, ...]] = {
            "zero": ("pass", refusal) if s.refused else ("pass",),
            "timeout": ("timeout",),
        }
        judged["falseAccept"] = ("rejected_vacuous",)
        return {
            "inv_order": before.get(s.phase, s.passed) == s.passed
            and (s.phase != "mutant" or s.primary == "zero")
            and (s.cause != "ok" or s.passed == 31),
            "inv_verdict": (s.phase == "done") == bool(s.verdict)
            and fixed.get(s.cause, s.verdict) == s.verdict
            and (s.cause != "ok" or s.verdict in judged.get(s.primary, ("fail",))),
            "inv_patch_bound": not (s.primary or s.phase == "primary") or s.applied == s.patch,
            "inv_pass_complete": s.verdict != "pass"
            or (s.primary == "zero" and not s.refused and s.held == s.mutants),
            "inv_mutant_conclusive": s.refused == (s.mutant not in ("", "proven")),
            "inv_evidence": s.evidence == ("limited" if s.verdict == "pass" else "untested"),
        }


@dataclass(frozen=True)
class World:
    """What is really there. Transcribed by hand: the production code cannot know it."""

    leader: str = "none"
    child: bool = False
    escaped: bool = False
    box: bool = False
    late: bool = False
    hit: bool = False
    stray: bool = False
    signals: int = 0
    removals: int = 0


@dataclass(frozen=True)
class Scene:
    host: Run = field(default_factory=lambda: Run(docker=False, todo="choose"))
    world: World = field(default_factory=World)


class ExecutionMachine:
    events: tuple[Event, ...] = (
        ("choose", "local"),
        ("choose", "docker"),
        *(("reaped", code) for code in ("zero", "nonzero", "unknown")),
        *plain("fork", "escape", "boxEnds", "spawned", "cut", "exit", "deadline", "raised"),
        *plain("signalled", "removed", "kept"),
    )

    def initial(self) -> Scene:
        return Scene()

    def actions(self, state: Scene) -> Iterable[Event]:
        return self.events

    def step(self, state: Scene, action: Event) -> Scene:
        return self.outcome(state, action)[1]

    def outcome(self, state: Scene, action: Event) -> Outcome[Scene]:
        op, value = action
        run, w = state.host, state.world
        around = {
            "fork": (w.leader == "running" and not w.child, {"child": True}),
            "escape": (w.child, {"child": False, "escaped": True}),
            "boxEnds": (w.box, {"box": False}),
        }
        if op in around:
            possible, change = around[op]
            return possible, replace(state, world=replace(w, **change)) if possible else state
        if op == "choose":
            possible = run.todo == "choose"
            return possible, Scene(Run(docker=value == "docker"), w) if possible else state
        try:
            after = execution_step(run, op, value)
        except ValueError:
            return False, state
        w = replace(
            w,
            hit=w.hit or op == "raised",
            late=w.late or op == "deadline",
            signals=w.signals + (run.todo == "signal"),
            removals=w.removals + (run.todo == "remove"),
        )
        if op == "spawned":
            w = replace(w, leader="running", box=run.docker)
        elif op == "exit":
            w = replace(w, leader="zombie")
        elif op == "signalled" and w.leader == "reaped":
            w = replace(w, stray=True)
        elif op == "signalled":
            w = replace(w, leader="zombie", child=False)
        elif op == "reaped":
            w = replace(
                w, leader="reaped", box=w.box and (run.cause != "exit" or value == "unknown")
            )
        elif op == "removed":
            w = replace(w, box=False)
        return True, Scene(after, w)

    def project(self, state: Scene) -> dict[str, object]:
        return {"s": asdict(state)}

    def invariants(self, s: Scene) -> dict[str, bool]:
        r, w = s.host, s.world
        back = r.todo == "return"
        cleaned = w.signals > 0 and (w.removals > 0 or not r.docker)
        return {
            "inv_group_stopped": not back or (w.leader == "reaped" and not w.child),
            "inv_signal_before_reap": not w.stray,
            "inv_container_gone": not (back and w.box),
            "inv_outcome_known": not back or r.code != "unknown" or w.late,
            "inv_timeout_sticky": not back or (r.cause == "deadline") == w.late,
            "inv_cut_not_success": not (back and r.cut) or r.outcome == "nonzero",
            "inv_cancel_no_result": not (back and w.hit),
            "inv_cleanup_bounded": max(w.signals, w.removals) <= 2
            and (r.todo != "raise" or w.leader == "none" or cleaned),
        }


MACHINES = {"witness_attempt": AttemptMachine(), "sandbox_execution": ExecutionMachine()}


class Machine(StateMachine[object, Event], Protocol):
    def outcome(self, state: object, action: Event) -> Outcome[object]: ...
    def invariants(self, s: object) -> dict[str, bool]: ...


type Edges = dict[object, dict[Event, Outcome[object]]]


def machine_of(model: str) -> Machine:
    return cast(Machine, MACHINES[model])


def simulate(spec: Path, *args: str, steps: int = 40) -> int:
    quint = shutil.which("quint") or shutil.which(str(Path.home() / ".npm-global/bin/quint"))
    assert quint, "Quint not installed"
    command = [quint, "run", str(spec), "--backend=rust", "--n-threads=1", "--seed=35"]
    return subprocess.run(
        [*command, f"--max-steps={steps}", "--verbosity=0", *args], timeout=90, check=False
    ).returncode


def literal(value: object) -> str:
    if isinstance(value, dict):
        items = cast(dict[str, object], value).items()
        return "{" + ",".join(f"{key}: {literal(item)}" for key, item in items) + "}"
    return json.dumps(value)


def edges_of(machine: Machine, state: object) -> dict[Event, Outcome[object]]:
    return {event: machine.outcome(state, event) for event in machine.actions(state)}


def explore(machine: Machine) -> Edges:
    edges: Edges = {}
    pending = [machine.initial()]
    while pending:
        state = pending.pop()
        if state not in edges:
            edges[state] = edges_of(machine, state)
            pending.extend(post for _, post in edges[state].values())
    return edges


def mismatches(tmp_path: Path, model: str, edges: Edges) -> list[tuple[object, Event]]:
    """Events whose acceptance or post-state differs from the model's own relation."""
    machine = machine_of(model)
    spec = SPECS / f"{model}.qnt"
    head, tail = spec.read_text().rsplit("}", 1)
    state_type = "Attempt" if model == "witness_attempt" else "State"
    found: list[tuple[object, Event]] = []
    # Evaluate in small chunks to keep Quint small.
    for index, chunk in enumerate(batched(edges.items(), 100)):
        sources = ",".join(literal(machine.project(state)["s"]) for state, _ in chunk)
        oracle = tmp_path / spec.name
        oracle.write_text(
            f"""{head}
  var rows: List[Set[{{ event: Event, result: {{ accepted: bool, post: {state_type} }} }}]]
  action exportRows = all {{
    s' = empty,
    rows' = [{sources}].foldl([], (acc, x) => acc.append(relation(x, "none")))
  }}
  action hold = all {{ s' = s, rows' = rows }}
}}{tail}"""
        )
        path = tmp_path / f"rows{index}.json"
        export = ("--init=exportRows", "--step=hold", "--max-samples=1", f"--out-itf={path}")
        assert simulate(oracle, *export, steps=1) == 0
        rows = json.loads(
            path.read_text(), object_hook=lambda d: int(d["#bigint"]) if "#bigint" in d else d
        )["states"][0]["rows"]
        for (state, targets), row in zip(chunk, rows, strict=True):
            actual = {(r["event"]["op"], r["event"]["v"]): r["result"] for r in row["#set"]}
            assert len(actual) == len(row["#set"])
            assert actual.keys() == targets.keys()
            found.extend(
                (state, event)
                for event, (accepted, post) in targets.items()
                if actual[event] != {"accepted": accepted, "post": machine.project(post)["s"]}
            )
    return found


def reachable(tmp_path: Path, spec: Path, bug: str) -> list[object]:
    """Every state that the model reaches with ``bug``, computed by Quint."""
    head, tail = spec.read_text().rsplit("}", 1)
    state_type = "Attempt" if spec.stem == "witness_attempt" else "State"
    oracle = tmp_path / spec.name
    oracle.write_text(
        f"""{head}
  type Search = {{ seen: Set[{state_type}], next: Set[{state_type}] }}
  var found: Search
  pure def widen(x: Search): Search = {{
    val more = x.next.map(a => events.map(e => outcome(a, e, "{bug}").post)).flatten().exclude(x.seen)
    {{ seen: x.seen.union(more), next: more }}
  }}
  action search = all {{
    s' = empty,
    found' = range(0, 40).foldl({{ seen: Set(empty), next: Set(empty) }}, (x, i) => widen(x))
  }}
  action hold = all {{ s' = s, found' = found }}
}}{tail}"""
    )
    path = tmp_path / "found.json"
    export = ("--init=search", "--step=hold", "--max-samples=1", f"--out-itf={path}")
    assert simulate(oracle, *export, steps=1) == 0
    found = json.loads(
        path.read_text(), object_hook=lambda d: int(d["#bigint"]) if "#bigint" in d else d
    )["states"][0]["found"]
    assert found["next"] == {"#set": []}  # nothing new: the search is complete
    if spec.stem == "witness_attempt":
        return [Attempt(**x) for x in found["seen"]["#set"]]
    return [Scene(Run(**x["host"]), World(**x["world"])) for x in found["seen"]["#set"]]


@pytest.mark.parametrize("model", MACHINES)
def test_relation_parity(tmp_path: Path, model: str) -> None:
    machine = machine_of(model)
    edges = explore(machine)
    for state in edges:
        checks = machine.invariants(state)
        assert all(checks.values()), (state, checks)
    print(f"{model}: {len(edges)} states, {sum(map(len, edges.values()))} edges")
    assert mismatches(tmp_path, model, edges) == []
    assert set(reachable(tmp_path, SPECS / f"{model}.qnt", "none")) == set(edges)


@pytest.mark.parametrize(
    ("model", "name", "event", "end"),
    [
        ("witness_attempt", "attempt_step", "scan", "phase='done'"),
        ("sandbox_execution", "execution_step", "cut", "todo='return'"),
    ],
)
def test_parity_sees_an_accepted_event_that_changes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str, name: str, event: str, end: str
) -> None:
    machine = machine_of(model)
    state = next(state for state in explore(machine) if end in repr(state))
    good = edges_of(machine, state)
    real = cast(Callable[..., object], globals()[name])

    def lenient(source: object, op: str, value: str = "") -> object:
        try:
            return real(source, op, value)
        except ValueError:
            if op != event:
                raise
            return source

    monkeypatch.setitem(globals(), name, lenient)
    bad = edges_of(machine, state)
    assert {e: post for e, (_, post) in bad.items()} == {e: post for e, (_, post) in good.items()}
    assert mismatches(tmp_path, model, {state: good}) == []
    assert mismatches(tmp_path, model, {state: bad}) == [(state, (event, ""))]


@pytest.mark.parametrize("model", MACHINES)
def test_replay(tmp_path: Path, model: str) -> None:
    out = f"--out-itf={tmp_path}/trace_{{seq}}.json"
    assert simulate(SPECS / f"{model}.qnt", "--max-samples=100", "--n-traces=100", out) == 0
    traces = sorted(tmp_path.glob("trace_*.json"))
    assert len(traces) == 100
    machine = machine_of(model)
    states: list[object] = []
    for path in traces:
        replay_itf_trace(machine, path.read_text(), visit=states.append)
    assert len(states) == 4100
    print(f"{model}: {len(set(states))} distinct states in 4100")


FAULTS = {
    "witness_attempt": {
        "skipBind": "inv_order",
        "scanHostile": "inv_verdict",
        "otherPatch": "inv_patch_bound",
        "skipMutants": "inv_pass_complete",
        "ignoreRefusal": "inv_pass_complete",
        "countCut": "inv_mutant_conclusive",
        "unchallenged": "inv_evidence",
        "countInconclusive": "inv_mutant_conclusive",
        "blameCheckerFailure": "inv_verdict",
        "unsignedOracle": "inv_evidence",
    },
    "sandbox_execution": {
        "leaderOnly": "inv_group_stopped",
        "reapFirst": "inv_signal_before_reap",
        "ignoreKept": "inv_container_gone",
        "unknownReturns": "inv_outcome_known",
        "lateExit": "inv_timeout_sticky",
        "cutPasses": "inv_cut_not_success",
        "cancelReturns": "inv_cancel_no_result",
        "cancelSkips": "inv_cleanup_bounded",
    },
}


@pytest.mark.parametrize(
    ("model", "fault"), [(model, fault) for model, faults in FAULTS.items() for fault in faults]
)
def test_fault_breaks_only_its_invariant_and_is_rejected_by_the_reducer(
    tmp_path: Path, model: str, fault: str
) -> None:
    path = tmp_path / "fault.json"
    args = ("--max-samples=2000", f"--step={fault}")
    target = FAULTS[model][fault]
    spec = SPECS / f"{model}.qnt"
    assert simulate(spec, *args, f"--invariant={target}", f"--out-itf={path}") == 1
    # Also beyond the first violation, the fault breaks nothing but its own invariant.
    broken = {
        name
        for state in reachable(tmp_path, spec, fault)
        for name, holds in machine_of(model).invariants(state).items()
        if not holds
    }
    assert broken == {target}
    valid: list[object] = []
    machine = machine_of(model)
    with pytest.raises(ValueError, match=r"step \d+: "):
        replay_itf_trace(machine, path.read_text(), visit=valid.append)
    assert valid


def test_every_fault_and_invariant_is_covered() -> None:
    for model, faults in FAULTS.items():
        text = (SPECS / f"{model}.qnt").read_text()
        actions = set(re.findall(r"^  action (\w+) = protocol\(", text, re.MULTILINE)) - {"step"}
        assert actions == set(faults)
        invariants = set(re.findall(r"^  val (inv_\w+)", text, re.MULTILINE))
        assert invariants == set(faults.values())
        machine = machine_of(model)
        assert invariants == set(machine.invariants(machine.initial()))


def test_unexpected_events_raise() -> None:
    with pytest.raises(ValueError):
        attempt_step(Attempt("a"), "ok")
    with pytest.raises(ValueError):
        execution_step(Run(docker=True), "exit")
