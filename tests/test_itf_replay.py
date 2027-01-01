"""Real seeded traces, with coverage measured on the files actually replayed."""

import json
import re
import shutil
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import pytest

from swarmlab.cluster.fleet_runner import FleetTask, NodePool, NodeState
from swarmlab.contracts import ProblemSpec
from swarmlab.contracts.ledger_db import LedgerUnavailableError
from swarmlab.core.itf import load_itf_trace, replay_itf_trace
from swarmlab.core.rlvr_session import Lifecycle, Session
from swarmlab.harness.live_agent import RepoSource
from swarmlab.rlvr import RLVREnvError, RLVREnvServer, env_server
from test_live_agent_and_rlvr import FakeWorker
from test_live_agent_and_rlvr import problem as problem
from test_live_agent_and_rlvr import repo as repo
from test_live_agent_and_rlvr import workers as workers

SPEC = Path(__file__).resolve().parents[1] / "specs/quint/rlvr_session_lifecycle.qnt"


def quint_bin() -> str:
    quint = shutil.which("quint") or shutil.which(str(Path.home() / ".npm-global/bin/quint"))
    assert quint, "Quint not installed"
    return quint


def test_quint_parity(tmp_path: Path) -> None:
    subprocess.run(
        [
            quint_bin(),
            "run",
            str(SPEC),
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


def faults(row: dict[str, Any]) -> set[str]:
    """What is wrong in one trace state. Three of these break the same invariant."""
    state = json.loads(
        json.dumps(row["s"]), object_hook=lambda d: int(d["#bigint"]) if "#bigint" in d else d
    )
    slots = dict[int, int](state["slots"]["#map"])
    env = dict[int, dict[str, Any]](state["env"]["#map"])
    owners = {
        n: int(env[n]["phase"] != "idle") + sum(e["witness"] == n for e in env.values())
        for n in slots
    }
    found: set[str] = set()
    if state["status"] == "stopped" and any(e["phase"] != "idle" for e in env.values()):
        found.add("stopped with an owner")
    if any(slots[n] > owners[n] for n in slots):
        found.add("slot without an owner")
    if any(count > 1 for count in slots.values()):
        found.add("counter above one")
    if any(e["phase"] == "scoring" and not slots[3 - n] for n, e in env.items()):
        found.add("scoring without the peer slot")
    return found


@pytest.mark.parametrize(
    ("step", "invariant", "fault"),
    [
        ("buggyStopStep", "inv_shutdown_drained", "stopped with an owner"),
        ("buggyLeakStep", "inv_capacity_bounds", "slot without an owner"),
        ("buggyOverbookStep", "inv_capacity_bounds", "counter above one"),
        ("buggySelfGradeStep", "inv_capacity_bounds", "scoring without the peer slot"),
    ],
)
def test_control_violates_only_its_invariant(
    tmp_path: Path, step: str, invariant: str, fault: str
) -> None:
    """All five invariants are checked, and the reducer refuses the faulty last step."""
    declared = re.findall(r"\bval (inv_\w+)", SPEC.read_text())
    assert len(declared) == 5
    path = tmp_path / "fault.json"
    proc = subprocess.run(
        [
            quint_bin(),
            "run",
            str(SPEC),
            "--backend=rust",
            "--n-threads=1",
            "--seed=35",
            "--max-samples=2000",
            "--max-steps=40",
            f"--step={step}",
            f"--out-itf={path}",
            "--invariants",
            *declared,
        ],
        text=True,
        capture_output=True,
        check=False,
        timeout=90,
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    found = re.findall(r"^\s*\N{CROSS MARK} (\w+)$", proc.stdout, re.MULTILINE)
    assert found == [invariant]
    rows = json.loads(path.read_text())["states"]
    last = len(rows) - 1
    assert [faults(row) for row in rows] == [set[str]()] * last + [{fault}]
    valid: list[Session] = []
    with pytest.raises(ValueError, match=f"step {last}: "):
        replay_itf_trace(Lifecycle(), path.read_text(), visit=valid.append)
    assert len(valid) == last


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


# -- what the reducer does not decide: the daemons behind its two logical slots ----


def pool_server(
    root: Path, problem: ProblemSpec, workers: list[FakeWorker], mode: str
) -> tuple[RLVREnvServer, NodePool]:
    pool = NodePool(
        [w.url for w in (workers[:1] if mode == "same-node" else workers)],
        witness_host=workers[1].node if mode == "dedicated" else None,
    )
    server = RLVREnvServer(
        {"toy": FleetTask(problem, RepoSource.from_problem(problem))},
        pool,
        root / "ledger",
        port=0,
        allow_same_node_witness=mode == "same-node",
        witness_timeout_s=2,
    )
    return server, pool


type Look = tuple[str, list[tuple[int, int]], tuple[int, int]]


@pytest.mark.parametrize("mode", ["pair", "dedicated", "same-node"])
def test_logical_slots_enclose_pool_bookings(
    tmp_path: Path,
    problem: ProblemSpec,
    workers: list[FakeWorker],
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """Without a stop, the reducer takes the same path in every mode. Only NodePool differs."""
    server, pool = pool_server(tmp_path, problem, workers, mode)
    seen: list[Look] = []

    def look(event: str) -> None:
        witnesses = sum(n.witness_inflight for n in pool.nodes)
        booked = sum(n.inflight for n in pool.nodes) - witnesses, witnesses
        seen.append((event, [r.state.slots for r in server._reservations], booked))

    acquire, release = pool.acquire_research, pool.release

    def asked(**kwargs: Any) -> Any:
        look("ask")
        return acquire(**kwargs)

    def released(node: NodeState, *, failed: bool = False, witness: bool = False) -> None:
        look("free witness" if witness else "free work")
        release(node, failed=failed, witness=witness)

    def verified(body: dict[str, Any], envelope: dict[str, Any]) -> None:
        look("verify")

    monkeypatch.setattr(pool, "acquire_research", asked)
    monkeypatch.setattr(pool, "release", released)
    for worker in workers:
        worker.on_verify = verified
    with server:
        eid = cast(str, server.reset("toy")["env_id"])
        look("reset")
        action = {"tool": "write_file", "args": {"path": "value.txt", "content": "5\n"}}
        server.step(eid, action)
        assert server.score(eid)["verdict"] == "pass"
        look("scored")
        server.close(eid)
        look("closed")
    lane = 0 if mode == "same-node" else 1
    expected: list[Look] = [
        ("ask", [(1, 1)], (0, 0)),
        ("reset", [(1, 1)], (1, 1 if mode == "pair" else 0)),
        ("verify", [(1, 1)], (1, lane)),
        ("free witness", [(1, 1)], (1, lane)),
        ("scored", [(1, 0)], (1, 0)),
        ("free work", [(1, 0)], (1, 0)),
        ("closed", [], (0, 0)),
    ]
    assert seen == [row for row in expected if lane or row[0] != "free witness"]


def test_registry_outlasts_logical_slots_when_stop_refuses_handoff(
    tmp_path: Path, problem: ProblemSpec, workers: list[FakeWorker], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Handoff drops the logical slots first. The registry entry covers the pool cleanup."""
    server, pool = pool_server(tmp_path, problem, workers, "pair")
    seen: list[tuple[str, list[tuple[int, int]], str, tuple[int, int]]] = []

    def look(event: str) -> None:
        witnesses = sum(n.witness_inflight for n in pool.nodes)
        booked = sum(n.inflight for n in pool.nodes) - witnesses, witnesses
        slots = [r.state.slots for r in server._reservations]
        seen.append((event, slots, server._server.state.status, booked))

    build, cleanup, release = server._build_env, server._release_session, pool.release

    def built(*args: Any) -> Any:
        result = build(*args)
        server.stop()
        look("stopped before handoff")
        return result

    def cleaned(*args: Any) -> bool:
        look("cleanup")
        return cleanup(*args)

    def released(node: NodeState, *, failed: bool = False, witness: bool = False) -> None:
        look("free witness" if witness else "free work")
        release(node, failed=failed, witness=witness)

    monkeypatch.setattr(server, "_build_env", built)
    monkeypatch.setattr(server, "_release_session", cleaned)
    monkeypatch.setattr(pool, "release", released)
    server.start()
    with pytest.raises(RLVREnvError) as refused:
        server.reset("toy")
    look("end")
    assert refused.value.status == 503
    assert seen == [
        ("stopped before handoff", [(1, 1)], "stopping", (1, 1)),
        ("cleanup", [(0, 0)], "stopping", (1, 1)),
        ("free work", [(0, 0)], "stopping", (1, 1)),
        ("free witness", [(0, 0)], "stopping", (0, 1)),
        ("end", [], "stopped", (0, 0)),
    ]
    assert not server._envs and not any(w.sessions for w in workers)


@pytest.mark.parametrize(("mode", "witnesses"), [("pair", 1), ("dedicated", 0)])
def test_retryable_score_keeps_the_logical_witness_only(
    tmp_path: Path,
    problem: ProblemSpec,
    workers: list[FakeWorker],
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    witnesses: int,
) -> None:
    """Until the retry, the reducer holds both slots, but a dedicated lane is free for others."""
    server, pool = pool_server(tmp_path, problem, workers, mode)

    def unavailable(*args: Any, **kwargs: Any) -> None:
        raise LedgerUnavailableError("ledger_unavailable")

    with server:
        eid = cast(str, server.reset("toy")["env_id"])
        action = {"tool": "write_file", "args": {"path": "value.txt", "content": "5\n"}}
        server.step(eid, action)
        with monkeypatch.context() as patch:
            patch.setattr(env_server, "record_live_attempt", unavailable)
            with pytest.raises(RLVREnvError) as error:
                server.score(eid)
        (slot,) = server._reservations
        assert error.value.status == 503 and slot.state.phase == "scoring"
        assert slot.state.slots == (1, 1)
        assert sum(n.witness_inflight for n in pool.nodes) == witnesses
        assert server.score(eid)["verdict"] == "pass" and slot.state.slots == (1, 0)
        assert [(n.inflight, n.witness_inflight) for n in pool.nodes].count((1, 0)) == 1
        assert sum(n.inflight for n in pool.nodes) == 1
    assert all(not n.inflight and not n.bookings for n in pool.nodes)


def test_pool_alone_limits_reservations_that_share_daemons(
    tmp_path: Path, problem: ProblemSpec, workers: list[FakeWorker]
) -> None:
    """The model has one owner of two one-slot nodes. The server runs one model per reservation."""
    server, pool = pool_server(tmp_path, problem, workers, "pair")
    with server:
        first, _ = (cast(str, server.reset("toy")["env_id"]) for _ in range(2))
        assert [r.state.slots for r in server._reservations] == [(1, 1), (1, 1)]
        assert [(n.inflight, n.witness_inflight) for n in pool.nodes] == [(2, 1), (2, 1)]
        # Each daemon has free work slots, but its only verify slot is booked.
        server._witness_timeout_s = 0
        with pytest.raises(RLVREnvError) as refused:
            server.reset("toy")
        assert refused.value.status == 503 and len(server._reservations) == 2
        server._witness_timeout_s = 2
        server.close(first)
        server.reset("toy")
    assert not server._reservations and server._server.state.status == "stopped"
    assert all(not n.inflight and not n.bookings for n in pool.nodes)
