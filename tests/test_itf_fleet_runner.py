"""Independent transcription of the Quint relation, plus actual Rust ITF traces."""

import json
import re
import shutil
import subprocess
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from typing import Any, cast

import pytest

from swarmlab.core.fleet_runner import Fleet, Lifecycle
from swarmlab.core.itf import replay_itf_trace


def expected(s: Fleet) -> set[Fleet]:
    verifying = s.work in {"verifying_async", "verifying_sync"}
    cancellable = verifying or s.work in {"queued", "waiting_admission", "committing"}
    pending = cancellable or s.work == "uncertain"
    ordinary = s.reason in {"signal", "budget", "replaced"}
    owned = s.begun or not s.replaced
    assert not s.late or s.begun
    assert s.receipts <= 1
    assert s.work not in {"cancelled", "dropped", "cut", "ended"} or (
        s.receipts == 0 and s.usage == 1
    )
    assert s.visible == (2 if s.receipts else 0)
    assert s.held == (s.work in {"committing", "uncertain"})
    assert not s.fatal or (s.reason == "strict_jail_error" and s.code == 2)
    assert s.reader_closed <= 1
    result: set[Fleet] = set()
    if s.pipe_open:
        if s.reader_owner == "none":
            result.update(replace(s, reader_owner=o) for o in ("dispatcher", "cleanup"))
        else:
            result.update((s, replace(s, pipe_open=False, reader_closed=1)))
    else:
        assert s.reader_closed == 1 and s.reader_owner != "none"
    if s.phase == "stopped":
        assert not pending
        return result | {s}
    if s.phase == "running" and s.work == "idle":
        result.update(replace(s, work=w, usage=1) for w in ("queued", "verifying_sync"))
    if s.work == "queued":
        result.add(replace(s, work="verifying_async"))
    if s.work == "waiting_admission":
        result.update(replace(s, work=w) for w in ("verifying_async", "infrastructure_timeout"))
    if verifying:
        result.update(
            replace(s, work=w) for w in ("waiting_admission", "ended" if owned else "dropped")
        )
        if owned:
            result.add(replace(s, work="committing", held=True))
        if not s.begun and not s.replaced:
            result.add(replace(s, begun=True))
    if s.work == "committing":
        late = 2 if s.expired else int(s.replaced)
        landed = replace(s, visible=2, receipts=s.receipts + 1, grace=ordinary, late=late)
        if owned:
            result.add(replace(landed, work="published", held=False))
            result.add(replace(landed, work="uncertain"))
        else:
            result.add(replace(s, work="dropped", held=False))
        result.add(replace(s, work="infrastructure_error", held=False))
    if s.work == "uncertain":
        result.add(replace(s, work="published", held=False))
    if s.phase == "running":
        result.add(replace(s, phase="draining_normal"))
    if s.reason == "none":
        result.update(replace(s, phase="draining_stop", reason=r) for r in ("signal", "budget"))
    else:
        result.add(s)
    if not s.replaced:
        phase = s.phase if s.phase == "escalated" else "draining_stop"
        reason = s.reason if s.fatal else "replaced"
        result.add(replace(s, replaced=True, phase=phase, reason=reason))
    elif s.phase == "draining_stop" and not s.expired:
        cut = cancellable and s.work != "committing"
        result.add(
            replace(s, expired=True, work=("cut" if s.begun else "dropped") if cut else s.work)
        )
    if not s.fatal:
        result.add(
            replace(
                s,
                fatal=True,
                overridden=ordinary,
                reason="strict_jail_error",
                code=2,
                phase=s.phase if s.phase == "escalated" else "draining_stop",
            )
        )
    if s.phase == "draining_stop":
        after = replace(s, work="cancelled", held=False) if cancellable else s
        result.add(replace(after, phase="escalated"))
    if s.phase != "running" and not pending:
        result.add(replace(s, phase="stopped"))
    return result


def parity(machine: Lifecycle, state: Fleet) -> set[Fleet]:
    actual = {machine.step(state, a) for a in machine.actions(state)}
    assert actual == expected(state)
    return actual


def explore(machine: Lifecycle) -> None:
    todo = {machine.initial()}
    seen: set[Fleet] = set()
    while todo:
        state = todo.pop()
        seen.add(state)
        todo.update(parity(machine, state) - seen)
    assert any(s.phase == "stopped" and s.grace for s in seen)


def test_exhaustive() -> None:
    explore(Lifecycle())


@pytest.mark.parametrize("fault", ["mask", "late", "double", "lost", "split", "duplicated"])
def test_mutant(fault: str) -> None:
    class Broken(Lifecycle):
        def step(self, state: Fleet, action: str) -> Fleet:
            after = super().step(state, action)
            if fault == "mask" and after.overridden:
                return replace(after, reason=state.reason, code=0)
            if fault == "late" and after.work == "cancelled":
                return replace(after, receipts=1, visible=2)
            if fault == "lost" and action == "committing":
                return replace(after, held=False)
            if fault == "split" and action == "published":
                return replace(after, visible=1)
            if fault == "duplicated" and action == "lookup":
                return replace(after, receipts=after.receipts + 1)
            if fault == "double" and action == "close":
                return replace(after, reader_closed=2)
            return after

    with pytest.raises(AssertionError):
        explore(Broken())


SPEC = Path(__file__).resolve().parents[1] / "specs/quint/fleet_runner_lifecycle.qnt"


def simulate(*args: str, spec: Path = SPEC) -> subprocess.CompletedProcess[str]:
    quint = shutil.which("quint") or shutil.which(str(Path.home() / ".npm-global/bin/quint"))
    assert quint
    return subprocess.run(
        [
            quint,
            "run",
            str(spec),
            "--backend=rust",
            "--n-threads=1",
            "--seed=35",
            "--max-steps=40",
            *args,
        ],
        text=True,
        capture_output=True,
        check=False,
        timeout=90,
    )


def number(d: dict[str, Any]) -> Any:
    return int(d["#bigint"]) if "#bigint" in d else d


def test_relation(tmp_path: Path) -> None:
    """Compare all enabled successors, not just the sampled edge."""
    oracle = tmp_path / SPEC.name
    oracle.write_text(
        SPEC.read_text().rsplit("}", 1)[0]
        + """
  var edges: Set[Fleet]
  action exportInit = all { init, edges' = Set() }
  action exportStep = all { step, edges' = successors }
}
"""
    )
    simulate(
        "--init=exportInit",
        "--step=exportStep",
        "--max-samples=40",
        "--n-traces=40",
        f"--out-itf={tmp_path}/edges_{{seq}}.json",
        spec=oracle,
    ).check_returncode()
    files = list(tmp_path.glob("edges_*.json"))
    assert len(files) == 40
    machine = Lifecycle()

    for path in files:
        trace = cast(
            list[dict[str, Any]], json.loads(path.read_text(), object_hook=number)["states"]
        )
        state = machine.initial()
        for source, target in pairwise(trace):
            assert machine.project(state)["s"] == source["s"]
            actual = parity(machine, state)
            assert actual == {Fleet(**s) for s in target["edges"]["#set"]}
            state = next(s for s in actual if machine.project(s)["s"] == target["s"])


@pytest.mark.parametrize("fault", ["lateReplacedStep", "lateReplyStep"])
def test_replaced_mutants(tmp_path: Path, fault: str) -> None:
    path = tmp_path / "fault.json"
    invariants = re.findall(r"val (inv_\w+)", SPEC.read_text())
    assert len(invariants) == 8
    proc = simulate(
        "--max-samples=2000",
        f"--step={fault}",
        f"--out-itf={path}",
        "--verbosity=1",
        "--invariants",
        *invariants,
    )
    assert proc.returncode == 1 and "[violation]" in proc.stdout, proc.stderr
    assert re.findall(r"^\s*\N{CROSS MARK} (\w+)$", proc.stdout, re.MULTILINE) == [
        "inv_no_publish_after_cancel"
    ]
    good: list[Fleet] = []
    with pytest.raises(ValueError, match="step "):
        replay_itf_trace(Lifecycle(), path.read_text(), visit=good.append)
    assert len(good) + 1 == len(json.loads(path.read_text())["states"])
    assert good[-1].replaced and good[-1].begun == (fault == "lateReplyStep")


@pytest.mark.parametrize(
    ("step", "owner", "closed"),
    [("buggyUnownedCloseStep", "none", 1), ("buggyUncountedCloseStep", "dispatcher", 0)],
)
def test_reader_accounted(tmp_path: Path, step: str, owner: str, closed: int) -> None:
    path = tmp_path / "fault.json"
    invariants = re.findall(r"\bval (inv_\w+)", SPEC.read_text())
    assert len(set(invariants)) == 8
    proc = simulate(
        "--max-samples=2000",
        f"--step={step}",
        f"--out-itf={path}",
        "--verbosity=1",
        "--invariants",
        *invariants,
    )
    assert proc.returncode == 1 and "[violation]" in proc.stdout, proc.stderr
    assert re.findall(r"^\s*\N{CROSS MARK} (\w+)$", proc.stdout, re.MULTILINE) == [
        "inv_reader_accounted"
    ]
    text = path.read_text()
    rows = json.loads(text, object_hook=number)["states"]
    last = len(rows) - 1
    good: list[Fleet] = []
    with pytest.raises(ValueError, match=f"^step {last}: "):
        replay_itf_trace(Lifecycle(), text, visit=good.append)
    assert len(good) == last > 0
    assert all(s.pipe_open and s.reader_closed == 0 for s in good)
    assert good[-1].reader_owner == owner
    assert Fleet(**rows[-1]["s"]) == replace(good[-1], pipe_open=False, reader_closed=closed)


def test_replay(tmp_path: Path) -> None:
    simulate(
        "--max-samples=300",
        "--n-traces=300",
        f"--out-itf={tmp_path}/trace_{{seq}}.json",
        "--verbosity=0",
    ).check_returncode()
    paths = list(tmp_path.glob("*.json"))
    assert len(paths) == 300
    machine = Lifecycle()
    seen: list[Fleet] = []

    def visit(s: Fleet) -> None:
        parity(machine, s)
        seen.append(s)

    edges: set[tuple[Fleet, Fleet]] = set()
    for path in paths:
        start = len(seen)
        replay_itf_trace(machine, path.read_text(), visit=visit)
        edges.update(pairwise(seen[start:]))
    assert len(seen) == 12300
    assert any(
        a.replaced and not a.begun and a.work != b.work and b.work == "dropped" for a, b in edges
    )
    assert any(a.begun and not a.expired and b.work == "cut" for a, b in edges)
    assert any(
        a.begun and a.expired and a.work == "committing" and b.work == "cancelled" for a, b in edges
    )
    assert {b.late for a, b in edges if a.work == "committing" and b.work == "published"} == {
        0,
        1,
        2,
    }
    assert any(s.work == "waiting_admission" for s in seen)
    assert any(s.phase == "draining_normal" and s.work == "queued" for s in seen)
    assert any(s.grace for s in seen)
    assert any(s.phase == "escalated" and s.work == "cancelled" for s in seen)
    assert any(s.work == "uncertain" for s in seen)
    assert any(s.work == "infrastructure_error" for s in seen)
    assert any(s.work == "ended" and s.phase == "stopped" for s in seen)
    assert any(s.overridden for s in seen)
    assert any(s.reader_owner == "cleanup" and not s.pipe_open for s in seen)


@pytest.mark.parametrize("helper", ["reason_after", "claim_reader"])
def test_last_writer_mutant(helper: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def last_writer(old: str, requested: str, *args: str) -> str:
        return requested

    monkeypatch.setattr(f"swarmlab.core.fleet_runner.{helper}", last_writer)
    with pytest.raises(AssertionError):
        explore(Lifecycle())
