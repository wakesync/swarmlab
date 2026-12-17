"""Real seeded traces, with coverage measured on the files actually replayed."""

import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from swarmlab.core.itf import replay_itf_trace
from swarmlab.core.witness_pool import Lifecycle, Pool


def test_quint_parity(tmp_path: Path) -> None:
    spec = Path(__file__).resolve().parents[1] / "specs/quint/worker_witness_pool.qnt"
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
            if s["quarantine"]["#set"] and s["event"] in ("dirty", "bootFailVm"):
                seen.add(s["event"])
            if s["free"]["#set"] and s["event"] in ("sweep", "bootFailNoVm"):
                seen.add(s["event"])
            if len(s["live"]["#set"]) == 2:
                seen.add("two")
    assert seen == {"dirty", "bootFailVm", "sweep", "two", "bootFailNoVm"}


type Action = tuple[str, int]


def parity(machine: Lifecycle, state: Pool) -> set[Pool]:
    # Independent transcription of the fixed Quint guards and effects.
    expected: dict[Action, Pool] = {("idle", 0): state}
    boot, live, q = state.boot, state.live, state.quarantine
    free = frozenset({1, 2}) - boot - live - q
    assert not boot & live and not free & (boot | live)
    assert not q & (boot | live | free)
    assert free | boot | live | q == {1, 2}
    assert 0 <= len(boot) + len(live) <= 2
    assert state.free == free
    for p in free:
        expected["reserve", p] = replace(state, boot=boot | {p}, event="reserve")
    for p in boot:
        expected["activate", p] = replace(state, boot=boot - {p}, live=live | {p}, event="activate")
    for p in boot | live:
        for op in ("bootFailNoVm", "bootFailVm") if p in boot else ("close", "timeout", "dirty"):
            dirty = op in ("bootFailVm", "dirty")
            expected[op, p] = Pool((1, 2), boot - {p}, live - {p}, q | {p} if dirty else q, op)
    for p in q:
        assert state.sweep(p, empty=False) == state
        expected["sweep", p] = replace(state, quarantine=q - {p}, event="sweep")
    actual = {a: machine.step(state, a) for a in machine.actions(state)}
    assert actual == expected
    for (op, p), after in actual.items():
        assert op != "wrong"
        delta = (
            1
            if op == "reserve"
            else -1
            if op in ("bootFailNoVm", "bootFailVm", "close", "timeout", "dirty")
            else 0
        )
        assert len(after.busy) == len(state.busy) + delta
        if delta == -1:
            with pytest.raises(ValueError):
                after.release(p, clean=True)
    return set(actual.values())


def explore(machine: Lifecycle) -> None:
    pending = {machine.initial()}
    seen: set[Pool] = set()
    while pending:
        s = pending.pop()
        seen.add(s)
        pending.update(parity(machine, s) - seen)
    assert len(seen) > 16


def test_exhaustive_parity() -> None:
    explore(Lifecycle())


class Leak(Lifecycle):
    def step(self, state: Pool, action: Action) -> Pool:
        result = super().step(state, action)
        return replace(result, quarantine=state.quarantine) if action[0] == "dirty" else result


class WrongShape(Lifecycle):
    def step(self, state: Pool, action: Action) -> Pool:
        return super().step(state, ("reserve", action[1]) if action[0] == "wrong" else action)


@pytest.mark.parametrize("machine", [Leak(), WrongShape()])
def test_mutants(machine: Lifecycle) -> None:
    with pytest.raises(AssertionError):
        explore(machine)
