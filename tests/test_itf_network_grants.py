"""Compare both directions against Quint's own complete successor sets."""

import json
import subprocess
from pathlib import Path
from typing import Any, cast

import pytest

from swarmlab.core.itf import replay_itf_trace
from swarmlab.core.network_grants import Lifecycle, Slot, State

SPEC = Path("specs/quint/v2_network_grants.qnt")


def run(spec: Path, out: Path, count: int) -> None:
    subprocess.run(
        [
            "quint",
            "run",
            str(spec),
            "--backend=rust",
            "--n-threads=1",
            "--seed=35",
            f"--max-samples={count}",
            "--max-steps=40",
            f"--n-traces={count}",
            f"--out-itf={out}/trace_{{seq}}.json",
            "--verbosity=0",
        ],
        check=True,
        timeout=120,
    )


def decode(row: dict[str, Any]) -> State:
    def fields(r: dict[str, Any]) -> dict[str, Any]:
        return {
            k: int(cast(dict[str, str], v)["#bigint"]) if isinstance(v, dict) else v
            for k, v in r.items()
        }

    data = fields({k: v for k, v in row.items() if k not in ("a", "b")})
    now = data.pop("now")
    for i in ("a", "b"):
        t = fields(row[i])
        data[i] = Slot(
            **t,
            now=now,
            previous=t["generation"] - 1,
            sandbox=i if t["token"] else "",
            owners=int(t["grant"] == "bound"),
            uses=int(t["grant"] == "consumed"),
        )
    return State(**data)


def invariants(z: State) -> dict[str, bool]:
    taps = (z.a, z.b)
    return {
        "restart": all(t.phase == "quarantined" or t.now >= t.release + 60 for t in taps),
        "install": all(t.phase != "active" or t.rules for t in taps),
        "bind": z.cx <= z.x <= 1 and z.cy <= z.y <= 1 and (not z.a.token or z.a.token != z.b.token),
        "egress": not z.allowed or z.tap(z.actor).live(z.lookup),
        "reuse": z.a.generation == z.allocA and z.b.generation == z.allocB,
    }


def test_graph(tmp_path: Path) -> None:
    # Export one BFS layer per ITF row. Stop only after an empty frontier.
    spec = tmp_path / SPEC.name
    model = SPEC.read_text().split("  action init")[0].replace("  var s: State", "")
    spec.write_text(
        model
        + """  var seen: Set[State]
  var edges: Set[{src: State, targets: Set[State]}]
  pure def expand(xs: Set[State]): Set[{src: State, targets: Set[State]}] = xs.map(x => {src:x,targets:moves(x)})
  action init = all {seen' = Set(start), edges' = expand(Set(start))}
  action step = {
    val fresh = edges.map(e => e.targets).flatten().exclude(seen)
    all {seen' = seen.union(fresh), edges' = expand(fresh)}
  }
}"""
    )
    run(spec, tmp_path, 1)
    rows = json.loads(next(tmp_path.glob("*.json")).read_text())["states"]
    assert not rows[-1]["edges"]["#set"]
    machine = Lifecycle()
    checked: set[State] = set()
    for row in rows:
        for edge in row["edges"]["#set"]:
            s = decode(edge["src"])
            checked.add(s)
            assert all(invariants(s).values())
            actual = {machine.step(s, a) for a in machine.actions(s)}
            expected = {decode(t) for t in edge["targets"]["#set"]}
            assert actual == expected
    assert State() in checked and any(s.a.generation == 2 for s in checked)


def test_traces(tmp_path: Path) -> None:
    run(SPEC, tmp_path, 100)
    files = list(tmp_path.glob("*.json"))
    assert len(files) == 100
    states: set[State] = set()
    for path in files:
        replay_itf_trace(Lifecycle(), path.read_text(), visit=states.add)
    taps = [t for z in states for t in (z.a, z.b)]
    assert any(t.phase == "active" for t in taps)
    assert any(t.generation == 2 for t in taps)
    assert any(t.phase == "free" and t.release >= 0 for t in taps)
    assert any(z.event == "failed" and z.tap(z.actor).phase == "quarantined" for z in states)
    assert any(
        z.event == "restart"
        and z.actor
        and z.tap(z.actor).phase == "quarantined"
        and z.tap(z.actor).release == z.tap(z.actor).now
        for z in states
    )
    assert any(
        z.actor
        and z.tap(z.actor).phase == "active"
        and z.tap(z.actor).grant == "revoked"
        and not z.allowed
        and z.lookup == z.tap(z.actor).generation
        for z in states
    )
    assert any(z.event == "duplicate" and z.tap(z.actor).phase == "free" for z in states)


class MissingReservation(Lifecycle):
    def reserved(self, z: State, token: str) -> bool:
        return False


def test_mutants(monkeypatch: pytest.MonkeyPatch) -> None:
    machine = Lifecycle()
    pending = machine.step(State(), ("a", "x"))
    active = machine.step(pending, ("a", "install"))
    duplicate = MissingReservation().step(active, ("b", "x"))
    assert not invariants(duplicate)["bind"]
    consumed = machine.step(active, ("a", "consume"))
    assert not invariants(MissingReservation().step(consumed, ("b", "x")))["bind"]
    with pytest.raises(ValueError):
        machine.step(consumed, ("a", "consume"))
    # Replay the normal protocol with one changed guard or side effect per mutant.
    restarted = machine.step(active, ("", "restart"))

    with monkeypatch.context() as patch:

        def early(t: Slot) -> bool:
            return True

        patch.setattr(Slot, "reusable", early)
        assert not invariants(machine.step(restarted, ("a", "free")))["restart"]
    with monkeypatch.context() as patch:

        def ignore_failure(t: Slot, success: bool) -> str:
            return "active"

        patch.setattr(Slot, "install_phase", ignore_failure)
        assert not invariants(machine.step(pending, ("a", "fail")))["install"]
    live = Slot.live
    with monkeypatch.context() as patch:

        def ignore_generation(t: Slot, generation: int) -> bool:
            return live(t, t.generation)

        patch.setattr(Slot, "live", ignore_generation)
        unchecked = machine.step(active, ("a", "stale"))
    assert not invariants(unchecked)["egress"]
    freed = machine.step(machine.step(restarted, ("", "tick")), ("a", "free"))
    with monkeypatch.context() as patch:

        def recycle(t: Slot) -> int:
            return t.generation or 1

        patch.setattr(Slot, "next_generation", recycle)
        assert not invariants(machine.step(freed, ("a", "y")))["reuse"]
