"""Evaluate complete bounded relations and replay serialized operations."""

import json
import subprocess
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from itertools import batched
from pathlib import Path

import pytest

from swarmlab.core.itf import replay_itf_trace
from swarmlab.core.task_ownership import Task, decide

type Fields = dict[str, str | int | bool]


@dataclass(frozen=True)
class Frame[S]:
    before: S
    op: str
    accepted: bool
    state: S


@dataclass(frozen=True)
class Model[S]:
    name: str
    start: S
    fields: Callable[[S], Fields]
    inputs: Callable[[S], Iterable[str]]
    apply: Callable[[S, str], tuple[bool, S]]

    def initial(self) -> Frame[S]:
        return Frame(self.start, "", False, self.start)

    def actions(self, state: Frame[S]) -> Iterable[str]:
        return self.inputs(state.state)

    def step(self, state: Frame[S], action: str) -> Frame[S]:
        return Frame(state.state, action, *self.apply(state.state, action))

    def project(self, state: Frame[S]) -> dict[str, object]:
        return {
            "before": self.fields(state.before),
            "op": state.op,
            "accepted": state.accepted,
            "s": self.fields(state.state),
        }

    @property
    def spec(self) -> Path:
        return Path(__file__).resolve().parents[1] / "specs/quint" / f"{self.name}.qnt"

    def run(self, path: Path, *args: str, spec: Path | None = None, steps: int = 40) -> int:
        return subprocess.run(
            [
                "quint",
                "run",
                str(spec or self.spec),
                "--backend=rust",
                "--n-threads=1",
                "--seed=35",
                f"--max-steps={steps}",
                "--verbosity=0",
                f"--out-itf={path}",
                *args,
            ],
            timeout=90,
            check=False,
        ).returncode

    def parity(self, tmp_path: Path) -> tuple[int, int]:
        pending = [self.start]
        states: dict[S, dict[str, object]] = {}
        while pending:
            state = pending.pop()
            if state in states:
                continue
            edges: dict[str, object] = {}
            for op in self.inputs(state):
                ok, target = self.apply(state, op)
                edges[op] = {"event": op, "ok": ok, "post": self.fields(target)}
                pending.append(target)
            states[state] = edges
        oracle = tmp_path / self.spec.name
        path = tmp_path / "rows.json"
        for batch in batched(states, 32):
            records = ",".join(
                "{" + ",".join(f"{k}:{json.dumps(v)}" for k, v in self.fields(x).items()) + "}"
                for x in batch
            )
            oracle.write_text(
                self.spec.read_text().rsplit("}", 1)[0]
                + """\n  var rows: List[Set[Edge]]
  action exportRows = all {init, rows'=[SOURCES].foldl([], (acc,x)=>acc.append(relation(x,"")))}
  action hold = all {s'=s,before'=before,accepted'=accepted,op'=op,rows'=rows}
}
""".replace("SOURCES", records)
            )
            assert (
                self.run(
                    path,
                    "--init=exportRows",
                    "--step=hold",
                    "--max-samples=1",
                    spec=oracle,
                    steps=1,
                )
                == 0
            )
            rows = json.loads(
                path.read_text(), object_hook=lambda d: int(d["#bigint"]) if "#bigint" in d else d
            )["states"][0]["rows"]
            for src, row in zip(batch, rows, strict=True):
                actual = {e["event"]: e for e in row["#set"]}
                assert len(actual) == len(row["#set"])
                assert json.dumps(actual, sort_keys=True) == json.dumps(
                    states[src], sort_keys=True
                ), src
        return len(states), sum(map(len, states.values()))

    def replay(self, tmp_path: Path) -> None:
        assert self.run(tmp_path / "trace_{seq}.json", "--max-samples=100", "--n-traces=100") == 0
        paths = list(tmp_path.glob("trace_*.json"))
        assert len(paths) == 100
        seen: list[Frame[S]] = []
        for path in paths:
            replay_itf_trace(self, path.read_text(), visit=seen.append)
        assert len(seen) == 4100

    def reject(self, tmp_path: Path, fault: str, inv: str) -> None:
        path = tmp_path / "fault.json"
        assert (
            self.run(path, "--max-samples=2000", f"--step={fault}", f"--invariant=inv_{inv}") == 1
        )
        text = path.read_text()
        final = len(json.loads(text)["states"]) - 1
        with pytest.raises(ValueError, match=rf"step {final}:"):
            replay_itf_trace(self, text)


@dataclass(frozen=True)
class Board:
    task: Task = field(default_factory=Task)
    dep: str = "missing"


def inputs(_: Board) -> Iterable[str]:
    return (
        "open",
        "claimed",
        "blocked",
        "completed",
        "claimA",
        "claimB",
        "finishA",
        "finishB",
        "release",
        "addDep",
        "finishDep",
    )


def apply(x: Board, e: str) -> tuple[bool, Board]:
    if e in ("addDep", "finishDep"):
        dep = decide(Task(x.dep), "create" if e == "addDep" else "complete", "a", dependencies=True)
        return not dep.reason, replace(x, dep=dep.task.status)
    if e in ("open", "claimed", "blocked", "completed"):
        result = decide(x.task, "create", initial=e)
    elif e == "release":
        result = decide(x.task, "release")
    else:
        result = decide(
            x.task,
            "claim" if e.startswith("claim") else "complete",
            e[-1].lower(),
            dependencies=x.dep == "completed",
        )
    return not result.reason, replace(x, task=result.task)


def fields(x: Board) -> Fields:
    return {
        "status": x.task.status,
        "owner": x.task.owner or "",
        "dep": "done" if x.dep == "completed" else x.dep,
    }


MODEL = Model("task_ownership", Board(), fields, inputs, apply)


def test_parity(tmp_path: Path) -> None:
    print(MODEL.parity(tmp_path))


def test_replay(tmp_path: Path) -> None:
    MODEL.replay(tmp_path)


@pytest.mark.parametrize(
    ("fault", "inv"),
    [
        ("overwrite", "create"),
        ("steal", "claim"),
        ("foreign", "complete"),
        ("bypass", "dependency"),
        ("reopen", "release"),
        ("dirtyDenial", "refusal"),
    ],
)
def test_fault(tmp_path: Path, fault: str, inv: str) -> None:
    MODEL.reject(tmp_path, fault, inv)
