"""Real seeded traces, with coverage measured on the files actually replayed."""

import json
import shutil
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import pytest

from swarmlab.core.itf import load_itf_trace, replay_itf_trace
from swarmlab.core.rlvr_session import Lifecycle, Session


def test_quint_parity(tmp_path: Path) -> None:
    spec = Path(__file__).resolve().parents[1] / "specs/quint/rlvr_session_lifecycle.qnt"
    quint = shutil.which("quint") or shutil.which(str(Path.home() / ".npm-global/bin/quint"))
    assert quint, "Quint not installed"
    subprocess.run(
        [
            quint,
            "run",
            str(spec),
            "--backend=rust",
            "--n-threads=1",
            "--seed=35",
            "--max-samples=100",
            "--max-steps=40",
            "--n-traces=100",
            f"--out-itf={tmp_path}/trace_{{seq}}.json",
            "--verbosity=0",
        ],
        check=True,
        timeout=90,
    )
    paths = sorted(tmp_path.glob("*.json"))
    assert len(paths) == 100
    seen: set[str] = set()
    machine = Lifecycle()
    for path in paths:
        text = path.read_text()
        replay_itf_trace(machine, text, visit=lambda state: parity(machine, state))
        rows = json.loads(text)["states"]
        assert len(rows) == 41
        for row in rows:
            s = row["s"]
            phases = {env["phase"] for _, env in s["env"]["#map"]}
            if "scored" in phases:
                seen.add("scored")
            if s["status"] == "serving" and s["closing"]["#set"] and "scoring" in phases:
                seen.add("closeDuringScore")
            if s["status"] == "stopping" and phases & {"creating", "created"}:
                seen.add("stopDuringCreate")
            if s["status"] == "stopped":
                seen.add("stopped")
    assert seen == {"scored", "closeDuringScore", "stopDuringCreate", "stopped"}
    broken = json.loads(paths[0].read_text())
    broken["states"][2]["s"]["slots"]["#map"][0][1] = {"#bigint": "99"}
    with pytest.raises(ValueError, match="step 2: s"):
        replay_itf_trace(Lifecycle(), json.dumps(broken))


def test_nested_values() -> None:
    def decode(value: object) -> object:
        return load_itf_trace(json.dumps({"vars": ["x"], "states": [{"x": value}]}))[0]["x"]

    assert decode({"#set": [{"#tup": [1, {"a": True}]}, 2]}) == decode(
        {"#set": [2, {"#tup": [{"#bigint": "1"}, {"a": True}]}]}
    )
    assert decode(True) != decode(1)
    for bad in ({"#map": [[1, 2], [1, 3]]}, {"#bigint": "1.2"}, {"#unknown": [1]}):
        with pytest.raises(ValueError):
            decode(bad)


NODES = frozenset({1, 2})
type Action = tuple[str, int]


@dataclass(frozen=True)
class Server:
    """Independent Quint representation: retain both nodes and the registry."""

    status: str
    registry: int
    closing: frozenset[int]
    slots: dict[int, int]
    phase: dict[int, str]
    witness: dict[int, int]

    @classmethod
    def read(cls, machine: Lifecycle, state: Session) -> "Server":
        s = cast(dict[str, Any], machine.project(state)["s"])
        env = dict[int, dict[str, Any]](s["env"]["#map"])
        return cls(
            s["status"],
            s["registryOwner"],
            frozenset(s["closing"]["#set"]),
            dict(s["slots"]["#map"]),
            {n: e["phase"] for n, e in env.items()},
            {n: e["witness"] for n, e in env.items()},
        )

    def fixed(self) -> dict[Action, "Server"]:
        pending = {n for n in NODES if self.phase[n] in ("creating", "created")}
        live = {n for n in NODES if self.phase[n] in ("active", "scoring", "scored")}
        active = {n for n in live - self.closing if self.phase[n] != "scored"}
        free = self.registry == 0
        serving = self.status == "serving"
        stopped = self.status == "stopped"

        def grade(n: int) -> bool:
            return self.witness[n] == 3 - n or self.slots[3 - n] == 0

        invariants = {
            "inv_no_slot_deadlock": not serving
            or frozenset(active) != NODES
            or any(map(grade, active)),
            "inv_no_stranded_session_on_shutdown": not stopped or not live,
            "inv_shutdown_drained": not stopped
            or (not pending and not self.closing and not any(self.slots.values())),
            "inv_no_lock_order_inversion": all(
                self.phase[n] != "scoring" or self.registry != n for n in self.closing
            ),
            "inv_capacity_bounds": all(
                0 <= self.slots[n] <= 1
                and self.slots[n]
                == int(self.phase[n] != "idle") + sum(w == n for w in self.witness.values())
                and (self.phase[n] != "scoring" or self.witness[n] == 3 - n)
                for n in NODES
            ),
        }
        assert all(invariants.values()), invariants
        out: dict[Action, Server] = {("idle", 0): self}
        if free and serving:
            out["stop", 0] = replace(self, status="stopping", closing=frozenset(live))
        if free and self.status == "stopping" and not self.closing and not pending:
            out["stopped", 0] = replace(self, status="stopped")
        for n in NODES:
            peer = 3 - n
            p, w = self.phase[n], self.witness[n]
            busy = p == "scoring"
            released = self.slots.copy()
            if w:
                released[w] -= 1
            drop = replace(
                self,
                registry=0,
                closing=self.closing - {n},
                phase=self.phase | {n: "idle"},
                witness=self.witness | {n: 0},
                slots=released | {n: released[n] - 1},
            )
            if serving and free and self.slots[n] == self.slots[peer] == 0:
                for op, phase in [("reset", "creating"), ("fast", "active")]:
                    out[op, n] = replace(
                        self,
                        phase=self.phase | {n: phase},
                        witness=self.witness | {n: peer},
                        slots={n: 1, peer: 1},
                    )
            if p == "creating":
                out["create", n] = replace(self, phase=self.phase | {n: "created"})
            if free and p == "created":
                out["handoff", n] = (
                    replace(self, phase=self.phase | {n: "active"}) if serving else drop
                )
            if free and n in pending:
                out["fail", n] = drop
            if free and n in active and not busy and grade(n):
                out["score", n] = replace(
                    self,
                    phase=self.phase | {n: "scoring"},
                    witness=self.witness | {n: peer},
                    slots=self.slots if w else self.slots | {peer: self.slots[peer] + 1},
                )
            if busy:
                out["finish", n] = replace(
                    self,
                    phase=self.phase | {n: "scored"},
                    witness=self.witness | {n: 0},
                    slots=released,
                )
            if free and n in live - self.closing:
                out["close", n] = replace(self, closing=self.closing | {n})
            if n in self.closing and not busy and (free or self.registry == n):
                out["drain", n] = drop
        return out


def parity(machine: Lifecycle, state: Session) -> set[Session]:
    expected = Server.read(machine, state).fixed()
    successors = {a: machine.step(state, a) for a in machine.actions(state)}
    actual = {a: Server.read(machine, t) for a, t in successors.items()}
    assert actual == expected, f"transition mismatch at {state}: {actual.keys() ^ expected.keys()}"
    return set(successors.values())


def explore(machine: Lifecycle) -> None:
    todo = {machine.initial()}
    seen: set[Session] = set()
    while todo:
        state = todo.pop()
        seen.add(state)
        todo.update(parity(machine, state) - seen)


def test_exhaustive_parity() -> None:
    explore(Lifecycle())


class EarlyStopped(Lifecycle):
    def actions(self, state: Session) -> Iterable[Action]:
        yield from super().actions(state)
        if state.status == "stopping" and state.owner:
            yield "stopped", 0


class OverReset(Lifecycle):
    def actions(self, state: Session) -> Iterable[Action]:
        yield from super().actions(state)
        if state.status == "stopping" or state.owner:
            yield "reset", 1


@pytest.mark.parametrize("machine", [EarlyStopped(), OverReset()])
def test_reject_extra_actions(machine: Lifecycle) -> None:
    with pytest.raises(AssertionError, match="transition mismatch"):
        explore(machine)
