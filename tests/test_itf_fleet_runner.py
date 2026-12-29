"""Independent transcription of the Quint relation, plus actual Rust ITF traces."""

import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from swarmlab.core.fleet_runner import Fleet, Lifecycle
from swarmlab.core.itf import replay_itf_trace


def expected(s: Fleet) -> set[Fleet]:
    verifying = s.work in {"verifying_async", "verifying_sync"}
    cancellable = verifying or s.work in {"queued", "waiting_admission", "committing"}
    pending = cancellable or s.work == "uncertain"
    ordinary = s.reason in {"signal", "budget"}
    assert s.receipts <= 1
    assert s.work not in {"cancelled", "ended"} or (s.receipts == 0 and s.usage == 1)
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
        result.update(replace(s, work=w) for w in ("waiting_admission", "ended"))
        result.add(replace(s, work="committing", held=True))
    if s.work == "committing":
        landed = replace(s, visible=2, receipts=s.receipts + 1, grace=ordinary)
        result.add(replace(landed, work="published", held=False))
        result.add(replace(landed, work="uncertain"))
        result.add(replace(s, work="infrastructure_error", held=False))
    if s.work == "uncertain":
        result.add(replace(s, work="published", held=False))
    if s.phase == "running":
        result.add(replace(s, phase="draining_normal"))
    if s.reason == "none":
        result.update(replace(s, phase="draining_stop", reason=r) for r in ("signal", "budget"))
    else:
        result.add(s)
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


def test_replay(tmp_path: Path) -> None:
    spec = Path(__file__).resolve().parents[1] / "specs/quint/fleet_runner_lifecycle.qnt"
    quint = shutil.which("quint") or shutil.which(str(Path.home() / ".npm-global/bin/quint"))
    assert quint
    subprocess.run(
        [
            quint,
            "run",
            str(spec),
            "--backend=rust",
            "--n-threads=1",
            "--seed=35",
            "--max-samples=300",
            "--max-steps=40",
            "--n-traces=300",
            f"--out-itf={tmp_path}/trace_{{seq}}.json",
            "--verbosity=0",
        ],
        check=True,
        timeout=90,
    )
    paths = list(tmp_path.glob("*.json"))
    assert len(paths) == 300
    machine = Lifecycle()
    seen: list[Fleet] = []

    def visit(s: Fleet) -> None:
        parity(machine, s)
        seen.append(s)

    for path in paths:
        replay_itf_trace(machine, path.read_text(), visit=visit)
    assert len(seen) == 12300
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
