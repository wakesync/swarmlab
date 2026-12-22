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
    pending = verifying or s.work in {"queued", "waiting_relay"}
    ordinary = s.reason in {"signal", "budget"}
    assert s.receipts <= 1
    assert s.work != "cancelled" or (s.receipts == 0 and s.usage == 1 and s.spool == "none")
    assert s.work != "infrastructure_timeout" or (s.spool == "recoverable" and s.receipts == 0)
    assert s.work != "waiting_relay" or s.spool == "owned"
    assert s.work != "recovered" or (s.receipts == 1 and s.spool == "none")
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
    if s.spool == "recoverable":
        if s.work == "published":
            result.add(replace(s, spool="none"))
        else:
            assert s.work == "infrastructure_timeout"
            result.add(replace(s, work="recovered", spool="none", receipts=s.receipts + 1))
    if s.phase == "stopped":
        assert not pending
        return result | {s}
    if s.phase == "running" and s.work == "idle":
        result.update(replace(s, work=w, usage=1) for w in ("queued", "verifying_sync"))
    if s.work == "queued":
        result.add(replace(s, work="verifying_async"))
    if verifying:
        result.add(replace(s, work="waiting_relay", spool="owned"))
    if s.work == "waiting_relay":
        result.add(replace(s, work="infrastructure_timeout", spool="recoverable"))
        result.add(
            replace(s, work="published", spool="none", receipts=s.receipts + 1, grace=ordinary)
        )
        result.add(
            replace(
                s,
                work="published",
                spool="recoverable",
                receipts=s.receipts + 1,
                grace=ordinary,
            )
        )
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
        result.add(
            replace(
                s,
                phase="escalated",
                work="cancelled" if pending else s.work,
                spool="none" if pending else s.spool,
            )
        )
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
    assert any(s.work == "infrastructure_timeout" and s.spool == "recoverable" for s in seen)
    assert any(s.work == "recovered" and s.receipts == 1 and s.spool == "none" for s in seen)
    assert any(s.work == "published" and s.spool == "recoverable" for s in seen)


def test_exhaustive() -> None:
    explore(Lifecycle())


@pytest.mark.parametrize(
    "fault", ["mask", "late", "double", "timeout_drop", "cancel_recover", "dup_recover"]
)
def test_mutant(fault: str) -> None:
    class Broken(Lifecycle):
        def step(self, state: Fleet, action: str) -> Fleet:
            after = super().step(state, action)
            if fault == "mask" and after.overridden:
                return replace(after, reason=state.reason, code=0)
            if fault == "late" and after.work == "cancelled":
                return replace(after, receipts=1)
            if fault == "double" and action == "close":
                return replace(after, reader_closed=2)
            if fault == "timeout_drop" and action == "infrastructure_timeout":
                return replace(after, spool="none")
            if fault == "cancel_recover" and action == "force" and state.work == "waiting_relay":
                return replace(after, spool="recoverable")
            if fault == "dup_recover" and action == "recover" and state.work == "published":
                return replace(after, receipts=after.receipts + 1)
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
            "--max-samples=100",
            "--max-steps=40",
            "--n-traces=100",
            f"--out-itf={tmp_path}/trace_{{seq}}.json",
            "--verbosity=0",
        ],
        check=True,
        timeout=90,
    )
    paths = list(tmp_path.glob("*.json"))
    assert len(paths) == 100
    machine = Lifecycle()
    seen: list[Fleet] = []

    def visit(s: Fleet) -> None:
        parity(machine, s)
        seen.append(s)

    for path in paths:
        replay_itf_trace(machine, path.read_text(), visit=visit)
    assert len(seen) == 4100
    assert any(s.phase == "draining_normal" and s.work == "queued" for s in seen)
    assert any(s.grace for s in seen)
    assert any(s.phase == "escalated" and s.work == "cancelled" for s in seen)
    assert any(s.overridden for s in seen)
    assert any(s.reader_owner == "cleanup" and not s.pipe_open for s in seen)
    assert any(s.work == "infrastructure_timeout" and s.spool == "recoverable" for s in seen)
    assert any(s.work == "recovered" and s.receipts == 1 for s in seen)
    assert any(s.work == "published" and s.spool == "recoverable" for s in seen)


@pytest.mark.parametrize("helper", ["reason_after", "claim_reader"])
def test_last_writer_mutant(helper: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def last_writer(old: str, requested: str, *args: str) -> str:
        return requested

    monkeypatch.setattr(f"swarmlab.core.fleet_runner.{helper}", last_writer)
    with pytest.raises(AssertionError):
        explore(Lifecycle())
