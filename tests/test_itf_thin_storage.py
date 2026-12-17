"""Independent bounded relation plus actual Quint trace replay."""

import shutil
import subprocess
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest

from swarmlab.core.itf import replay_itf_trace
from swarmlab.core.thin_storage import Device, Lifecycle, Model, State


def expected_steps(m: Model) -> Iterator[Model]:
    s = m.pool
    yield Model(s, not m.high, recovering=m.recovering)
    if m.high:
        yield Model(s, True, "rejected", m.recovering)
    if not m.high and s.next_id == 1:
        yield Model(State(2, (Device(1),)), False, "allocated")
    if not s.devices:
        return
    b, *children = s.devices
    if children:
        yield Model(
            State(
                s.next_id,
                (
                    b,
                    *(
                        replace(c, phase="tearing_down") if c.phase in ("creating", "active") else c
                        for c in children
                    ),
                ),
            ),
            m.high,
            "restart",
            True,
        )
    if b.phase == "ready" and not m.high and s.next_id <= 3:
        for g in {"a", "b"} - {c.owner for c in children}:
            yield Model(
                State(
                    s.next_id + 1, (replace(b, refs=b.refs + 1), *children, Device(s.next_id, 1, g))
                ),
                False,
                "allocated",
                m.recovering,
            )
    if b.phase == "creating":
        yield Model(s.update(replace(b, phase="ready")), m.high)
    if not b.refs and b.phase in ("creating", "ready"):
        yield Model(s.update(replace(b, phase="deleting")), m.high)
    if b.phase == "deleting":
        yield Model(State(s.next_id), m.high)
    for d in children:

        def changed(new: Device) -> Model:
            return Model(s.update(new), m.high, recovering=m.recovering)

        if d.phase == "creating":
            yield changed(replace(d, phase="active") if d.mapped else replace(d, mapped=True))
        if d.phase == "active" and not d.mounted:
            yield changed(replace(d, mounted=True))
        if d.mounted:
            yield changed(replace(d, mounted=False))
        if d.phase not in ("tearing_down", "quarantined"):
            yield changed(replace(d, phase="tearing_down"))
        else:
            if d.phase == "tearing_down" and d.mapped:
                yield changed(replace(d, phase="quarantined"))
            if d.mapped and not d.mounted:
                yield changed(replace(d, mapped=False))
            if not d.mapped and not d.mounted:
                yield Model(
                    State(
                        s.next_id, (replace(b, refs=b.refs - 1), *(c for c in children if c != d))
                    ),
                    m.high,
                    "reconciled"
                    if m.recovering and len(children) == 1
                    else "cleared"
                    if d.phase == "quarantined"
                    else "",
                    m.recovering and len(children) > 1,
                )


def check(m: Model) -> None:
    s = m.pool
    children = [c for c in s.devices if c.parent]
    assert len({c.owner for c in children if c.owner}) == len(children)
    assert not children or any(d.id == 1 and d.phase == "ready" for d in s.devices)
    assert all(not c.mounted or c.mapped for c in children)
    assert not (m.high and m.event == "allocated")
    assert len({c.id for c in s.devices if c.id < s.next_id}) == len(s.devices)
    assert sum(c.refs for c in s.devices) == len(children)


def test_exhaustive() -> None:
    machine = Lifecycle()
    todo = [machine.initial()]
    seen: set[Model] = set()
    while todo:
        m = todo.pop()
        if m in seen:
            continue
        seen.add(m)
        check(m)
        actual = {machine.step(m, a) for a in machine.actions(m)}
        expected = set(expected_steps(m))
        assert actual == expected
        for n in actual:
            for d in m.pool.devices:
                if not any(x.id == d.id for x in n.pool.devices):
                    assert not (d.mapped or d.mounted or d.refs)
        todo.extend(actual - seen)
    assert len(seen) > 500


@pytest.mark.parametrize(
    ("before", "after", "op", "i", "owner", "high"),
    [
        ("any(d.owner == owner for d in s.devices)", "False", "snap", 1, "a", False),
        ("not d.refs and d.phase", "d.phase", "teardown", 1, "", False),
        ("not (d.mapped or d.mounted or d.refs)", "not d.refs", "delete", 2, "", False),
        ("if high or not", "if not", "snap", 1, "b", True),
        (
            'new = replace(d, phase="quarantined")',
            's = replace(s,next_id=s.next_id-1); new = replace(d, phase="quarantined")',
            "busy",
            2,
            "",
            False,
        ),
        ("refs=base.refs + 1", "refs=base.refs", "snap", 1, "b", False),
    ],
)
def test_transition_mutants(
    before: str, after: str, op: str, i: int, owner: str, high: bool
) -> None:
    import inspect

    from swarmlab.core import thin_storage as core

    source = inspect.getsource(core.advance)
    assert source.count(before) == 1
    scope = vars(core).copy()
    exec(source.replace(before, after), scope)
    pool = State(
        3, (Device(1, phase="ready", refs=1), Device(2, 1, "a", "tearing_down", True, True))
    )
    mutant = scope["advance"](pool, op, i, owner, high)
    assert Model(mutant, high, "allocated" if op == "snap" else "") not in set(
        expected_steps(Model(pool, high))
    )
    if op in ("snap", "delete", "teardown") and before != "refs=base.refs + 1":
        with pytest.raises(ValueError):
            core.advance(pool, op, i, owner, high)
    else:
        assert core.advance(pool, op, i, owner, high) != mutant


def test_traces(tmp_path: Path) -> None:
    quint = shutil.which("quint") or str(Path.home() / ".npm-global/bin/quint")
    subprocess.run(
        [
            quint,
            "run",
            "specs/quint/dm_thin_storage.qnt",
            "--backend=rust",
            "--n-threads=1",
            "--seed=36",
            "--max-samples=100",
            "--max-steps=40",
            "--n-traces=100",
            f"--out-itf={tmp_path}/trace_{{seq}}.json",
            "--verbosity=0",
        ],
        check=True,
        timeout=90,
    )
    seen: set[str] = set()

    def visit(m: Model) -> None:
        check(m)
        seen.add(m.event)
        seen.update(d.phase for d in m.pool.devices)

    paths = list(tmp_path.glob("*.json"))
    assert len(paths) == 100
    for path in paths:
        replay_itf_trace(Lifecycle(), path.read_text(), visit=visit)
    assert {"active", "quarantined", "cleared", "rejected", "restart", "reconciled"} <= seen


def test_two_mapped_restart() -> None:
    machine = Lifecycle()
    m = machine.initial()
    for action in [
        ("base", 0, ""),
        ("finish", 1, ""),
        ("snap", 1, "a"),
        ("map", 2, ""),
        ("finish", 2, ""),
        ("snap", 1, "b"),
        ("map", 3, ""),
        ("finish", 3, ""),
        ("restart", 0, ""),
        ("unmap", 2, ""),
        ("delete", 2, ""),
        ("unmap", 3, ""),
    ]:
        assert action in machine.actions(m)
        m = machine.step(m, action)
    assert m.recovering
    m = machine.step(m, ("delete", 3, ""))
    assert not m.recovering and m.event == "reconciled"
