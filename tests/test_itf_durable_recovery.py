"""Quint, an independent relation, the core and the real journal, compared step by step."""

import json
import random
import re
import shutil
import subprocess
from collections.abc import Callable, Iterable, Iterator
from contextlib import suppress
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import pytest

from swarmlab.cluster import resume
from swarmlab.cluster.recovery_bundle import export_checkpoint, recover
from swarmlab.cluster.resume import RoundJournal
from swarmlab.cluster.workspace_replay import WorkspaceOracle
from swarmlab.core import durable_recovery as core
from swarmlab.core.itf import Snapshot, replay_itf_trace
from swarmlab.telemetry.checkpoint import digest
from swarmlab.telemetry.schema import EventKind
from test_preemptible_resume import config, forge, prepare

SPEC = Path(__file__).resolve().parents[1] / "specs/quint/durable_recovery.qnt"
type Label = tuple[str, str, int]


@dataclass(frozen=True)
class Slot:
    kind: str = "none"
    ceiling: int = 0
    cost: int = 0

    @property
    def spent(self) -> int:
        return self.cost if self.kind in ("staged", "terminal") else 0

    @property
    def held(self) -> int:
        return self.ceiling if self.kind == "reserved" else 0


@dataclass(frozen=True)
class Disk:
    round: int = 0
    spent: int = 0
    losses: int = 0
    posts: int = 0
    rows: int = 0
    a: Slot = Slot()
    b: Slot = Slot()
    pauses: int = 0
    paused: bool = False
    sku: str = "A"
    mixed: bool = False


@dataclass(frozen=True)
class View:
    disk: Disk = Disk()
    up: bool = True
    sealing: bool = False
    mark: str = "none"
    pub: Disk = Disk()
    rel: str = "none"
    source: str = "log"


@dataclass(frozen=True)
class Bounds:
    cap: int = 2
    rounds: int = 2
    pauses: int = 1
    bundles: bool = True


FULL = Bounds()


def totals(d: Disk) -> dict[str, object]:
    return {
        "round": d.round,
        "spent": d.spent + d.a.spent + d.b.spent,
        "reserved": d.a.held + d.b.held,
        "losses": d.losses + d.pauses,
        "posts": d.posts,
        "pauses": d.pauses,
        "paused": d.paused,
        "sku": d.sku,
        "mixed": d.mixed,
    }


def summary(d: Disk) -> tuple[object, ...]:
    """What a manifest's summary digest covers. A reservation of zero does not show."""
    return totals(d), *(s.kind in ("staged", "terminal") for s in (d.a, d.b))


def relation(v: View, b: Bounds) -> dict[Label, View]:
    """Transcribed from the spec by hand. It must not use the core."""
    v = replace(v, source="log")  # Only a restore comes from a bundle.
    d, out = v.disk, dict[Label, View]()
    moved = {"none": "none", "equal": "ahead", "restored": "ahead", "ahead": "ahead"}

    def log(label: Label, after: Disk) -> None:
        out[label] = replace(v, disk=after, sealing=False, rel=moved.get(v.rel, "forked"))

    slots = {"a": d.a, "b": d.b}
    live = v.up and not v.sealing
    if live and not d.paused and d.round < b.rounds:
        left = b.cap - d.spent - sum(s.spent + s.held for s in slots.values())
        for agent, s in slots.items():
            if s.kind == "none":
                for n in range(left + 1):
                    log(("reserve", agent, n), replace(d, **{agent: Slot("reserved", n)}))
            for n in range(s.ceiling + 1):
                if s.kind == "reserved":
                    log(("stage", agent, n), replace(d, **{agent: Slot("staged", s.ceiling, n)}))
                if s.kind in ("none", "reserved"):
                    after = Slot("terminal", s.ceiling, n)
                    log(("terminal", agent, n), replace(d, **{agent: after}))
        if d.pauses < b.pauses:
            log(("pause", "", 0), replace(d, pauses=d.pauses + 1, paused=True))
        if all(s.kind in ("staged", "terminal") for s in slots.values()):
            out["begin", "", 0] = replace(v, sealing=True)
    if live and d.paused:
        log(("resume", "", 0), replace(d, paused=False))
        other = "B" if d.sku == "A" else "A"
        log(("mixed", "", 0), replace(d, paused=False, sku=other, mixed=True))
    if v.up and v.sealing:
        new = sum(s.kind == "staged" for s in slots.values())
        spent = d.spent + d.a.spent + d.b.spent
        after = Disk(d.round + 1, spent, d.losses + d.pauses, d.posts + new, d.rows + new)
        log(("commit", "", 0), replace(after, sku=d.sku, mixed=d.mixed))
        out["abort", "", 0] = replace(v, sealing=False)
    if v.up:
        out["crash", "", 0] = replace(v, up=False)
    else:
        out["reopen", "", 0] = replace(v, up=True, sealing=False)
    if b.bundles and live and v.mark in ("none", "good") and v.rel not in ("behind", "forked"):
        out["export", "", 0] = replace(v, mark="good", pub=d, rel="equal")
    if b.bundles and not v.up and v.mark == "good":
        restored = replace(v, up=True, sealing=False, rel="restored")
        out["restore", "", 0] = replace(restored, disk=v.pub, source="latest")
        rel = "restored" if v.pub == Disk() else "behind"
        out["older", "", 0] = replace(restored, disk=Disk(), rel=rel, source="older")
        out["damage", "", 0] = replace(v, mark="damaged")
        if summary(v.pub) != summary(Disk()):
            out["cut", "", 0] = replace(v, mark="cut")
    return out


def live_totals(r: core.Round) -> dict[str, object]:
    row = asdict(r)
    del row["slots"]
    return {"round": row.pop("index"), **row}


# --- The core as a state machine: a log of facts, folded live and again on reopen.
type Log = tuple[core.Fact | None, ...]  # None is one board row


def split(log: Log) -> tuple[list[core.Fact], list[core.Fact]]:
    """What the journal reads back: last barrier, last replacement, any mix, then the tail."""
    facts = [f for f in log if f is not None]
    last = max((i for i, f in enumerate(facts) if isinstance(f, core.Barrier)), default=-1)
    sealed = [*facts[max(last, 0) : last + 1]]
    sealed += [f for f in facts if isinstance(f, core.Resumed)][-1:]
    sealed += [f for f in facts if isinstance(f, core.Mixed)][:1]
    return sealed, facts[last + 1 :]


def read(log: Log) -> Disk:
    """Read a log without the core's fold."""
    d = Disk(rows=log.count(None))
    for f in log:
        match f:
            case core.Reserved(agent, ceiling):
                d = replace(d, **{agent: Slot("reserved", ceiling)})
            case core.Settled(agent, kind, cost):
                old = d.a if agent == "a" else d.b
                d = replace(d, **{agent: Slot(kind, old.ceiling, cost)})
            case core.Barrier(index, posts, spent, losses):
                d = Disk(index + 1, spent, losses, posts, d.rows, sku=d.sku, mixed=d.mixed)
            case core.Paused():
                d = replace(d, pauses=d.pauses + 1, paused=True)
            case core.Resumed(sku):
                d = replace(d, paused=False, sku=sku)
            case core.Mixed():
                d = replace(d, mixed=True)
            case None:
                pass
    return d


START = core.Round("A")


@dataclass(frozen=True)
class Live:
    log: Log = ()
    state: core.Round = START
    up: bool = True
    sealing: bool = False
    mark: str = "none"
    pub: Log = ()
    rel: str = "none"
    source: str = "log"

    def view(self) -> View:
        disk, pub = read(self.log), read(self.pub)
        return View(disk, self.up, self.sealing, self.mark, pub, self.rel, self.source)


class Machine:
    def __init__(self, bounds: Bounds = FULL) -> None:
        self.bounds = bounds
        self.rules = core.Rules(frozenset("ab"), bounds.cap, True, bounds.pauses)

    def initial(self) -> Live:
        return Live()

    def successors(self, x: Live) -> Iterator[tuple[Label, Live]]:
        ops = "begin commit abort pause resume mixed crash reopen export restore older damage cut"
        labels: list[Label] = [(op, "", 0) for op in ops.split()]
        amounts = range(-1, self.bounds.cap + 2)  # One outside the relation on each side
        labels += [
            (o, a, n) for o in ("reserve", "stage", "terminal") for a in "ab" for n in amounts
        ]
        for label in labels:
            if (after := self.attempt(x, label)) is not None:
                yield label, after

    def actions(self, state: Live) -> Iterable[Live]:
        return [after for _, after in self.successors(state)]

    def step(self, state: Live, action: Live) -> Live:
        return action

    def attempt(self, x: Live, label: Label) -> Live | None:
        op, agent, n = label
        x = replace(x, source={"restore": "latest", "older": "older"}.get(op, "log"))
        r = x.state
        requests: dict[str, core.Request] = {
            "reserve": core.Reserve(r.index, agent, n),
            "stage": core.Stage(r.index, agent, n, r.sku, r.losses),
            "terminal": core.Terminal(r.index, agent, "refused", n),
            "begin": core.Seal(),
            "commit": core.Seal(),
            "pause": core.Pause(),
            "resume": core.Replace(r.sku, False),
            "mixed": core.Replace("B" if r.sku == "A" else "A", True),
        }
        if op in requests:
            if not x.up or x.sealing != (op == "commit") or r.index == self.bounds.rounds:
                return None
            try:
                facts = core.admit(r, requests[op], self.rules)
            except ValueError:
                return None
            if op == "begin":
                return replace(x, sealing=True)
            if not facts:
                return None
            staged = sum(s.kind == "staged" for s in r.slots.values())
            rows = (None,) * staged if op == "commit" else ()
            for fact in facts:
                r = core.apply(r, fact)
            rel = {"equal": "ahead", "restored": "ahead", "behind": "forked"}.get(x.rel, x.rel)
            return replace(x, log=(*x.log, *rows, *facts), state=r, sealing=False, rel=rel)
        if op == "crash" and x.up:
            return replace(x, up=False)
        if (op == "abort" and x.up and x.sealing) or (op == "reopen" and not x.up):
            return self.load(x, x.log, x.rel)
        if not self.bounds.bundles:
            return None
        if op == "export" and x.up and not x.sealing and x.mark in ("none", "good"):
            stale = x.rel in ("behind", "forked")
            return None if stale else replace(x, mark="good", pub=x.log, rel="equal")
        if x.up or x.mark != "good":
            return None
        if op == "restore":
            return self.load(x, x.pub, "restored")
        if op == "older":
            return self.load(x, (), "behind" if x.pub else "restored")
        if op == "damage" or (op == "cut" and summary(read(x.pub)) != summary(Disk())):
            return replace(x, mark="damaged" if op == "damage" else op)
        return None

    def load(self, x: Live, log: Log, rel: str) -> Live:
        state = core.rebuild("A", *split(log))
        return replace(x, log=log, state=state, up=True, sealing=False, rel=rel)

    def project(self, state: Live) -> Snapshot:
        return {"s": {**snapshot(state.view()), "cache": live_totals(state.state)}}


def snapshot(v: View) -> dict[str, object]:
    """The spec's variable. In correct runs the ghosts follow from the disk."""

    def slots(d: Disk) -> dict[str, object]:
        return {"#map": [["a", asdict(d.a)], ["b", asdict(d.b)]]}

    def shown(d: Disk) -> dict[str, object]:
        row = {k: x for k, x in asdict(d).items() if k not in ("a", "b")}
        return {**row, "slots": slots(d)}

    def truth(d: Disk) -> dict[str, object]:
        return {"slots": slots(d), "turns": d.posts, "moved": d.mixed}

    return {
        "disk": shown(v.disk),
        "cache": totals(v.disk),
        "truth": truth(v.disk),
        "up": v.up,
        "sealing": v.sealing,
        "pub": {"mark": v.mark, "disk": shown(v.pub), "truth": truth(v.pub)},
        "rel": v.rel,
        "source": v.source,
        "lost": False,
    }


# --- Quint: every edge both ways at small bounds, then sampled traces at the full ones.
KINDS = ("none", "reserved", "staged", "terminal")
MARKS = ("none", "good", "damaged", "cut")
RELS = ("none", "equal", "restored", "ahead", "behind", "forked")
SOURCES = ("log", "latest", "older")
# One BFS layer per ITF row, with each state packed into integers.
EXPORT = """
  pure def ix(v: str, l: List[str]): int = l.indices().filter(i => l[i] == v).fold(0, (n, i) => n + i)
  pure def bit(v: bool): int = if (v) 1 else 0
  pure def cs(x: Slot): int = (ix(x.kind, ["none", "reserved", "staged", "terminal"]) * 4 + x.ceiling) * 4 + x.cost
  pure def cd(d: Disk): int = (((((((((d.round * 4 + d.spent) * 4 + d.losses) * 8 + d.posts) * 8 + d.rows) * 64
    + cs(d.slots.get("a"))) * 64 + cs(d.slots.get("b"))) * 4 + d.pauses) * 2 + bit(d.paused)) * 2 + bit(d.sku == "B")) * 2 + bit(d.mixed)
  pure def cc(k: Cache): int = (((((((k.round * 4 + k.spent) * 4 + k.reserved) * 4 + k.losses) * 8 + k.posts) * 4
    + k.pauses) * 2 + bit(k.paused)) * 2 + bit(k.sku == "B")) * 2 + bit(k.mixed)
  pure def ct(t: Truth): int = ((cs(t.slots.get("a")) * 64 + cs(t.slots.get("b"))) * 8 + t.turns) * 2 + bit(t.moved)
  pure def code(x: State): List[int] = [cd(x.disk), cc(x.cache), ct(x.truth),
    ((((bit(x.up) * 2 + bit(x.sealing)) * 4 + ix(x.pub.mark, ["none", "good", "damaged", "cut"])) * 6
      + ix(x.rel, ["none", "equal", "restored", "ahead", "behind", "forked"])) * 3
      + ix(x.source, ["log", "latest", "older"])) * 2 + bit(x.lost),
    cd(x.pub.disk), ct(x.pub.truth)]
  type Row = { at: List[int], to: Set[List[int]] }
  var todo: Set[State]
  var seen: Set[State]
  var rows: Set[Row]
  action start = all { s' = START, todo' = Set(START), seen' = Set(START), rows' = Set() }
  action layer = {
    val edges = todo.map(x => (x, succ(x, BOUNDS)))
    val fresh = edges.map(((x, ys)) => ys).flatten().exclude(seen)
    all { s' = s, rows' = edges.map(((x, ys)) => { at: code(x), to: ys.map(code) }),
      todo' = fresh, seen' = seen.union(fresh) }
  }
}
"""


def pack(*parts: tuple[int, int]) -> int:
    n = 0
    for value, size in parts:
        assert 0 <= value < size
        n = n * size + value
    return n


def encode(v: View) -> tuple[int, ...]:
    def slot(s: Slot) -> tuple[int, int]:
        return pack((KINDS.index(s.kind), 4), (s.ceiling, 4), (s.cost, 4)), 64

    def flags(d: Disk) -> tuple[tuple[int, int], ...]:
        return (d.pauses, 4), (int(d.paused), 2), (int(d.sku == "B"), 2), (int(d.mixed), 2)

    def disk(d: Disk) -> int:
        head = (d.round, 4), (d.spent, 4), (d.losses, 4), (d.posts, 8), (d.rows, 8)
        return pack(*head, slot(d.a), slot(d.b), *flags(d))

    def cache(d: Disk) -> int:
        spent, reserved = d.spent + d.a.spent + d.b.spent, d.a.held + d.b.held
        head = (d.round, 4), (spent, 4), (reserved, 4), (d.losses + d.pauses, 4), (d.posts, 8)
        return pack(*head, *flags(d))

    def truth(d: Disk) -> int:
        return pack(slot(d.a), slot(d.b), (d.posts, 8), (int(d.mixed), 2))

    mode = pack(
        (int(v.up), 2),
        (int(v.sealing), 2),
        (MARKS.index(v.mark), 4),
        (RELS.index(v.rel), 6),
        (SOURCES.index(v.source), 3),
        (0, 2),
    )
    return disk(v.disk), cache(v.disk), truth(v.disk), mode, disk(v.pub), truth(v.pub)


def quint(spec: Path, out: Path, *args: str) -> subprocess.CompletedProcess[str]:
    program = shutil.which("quint") or shutil.which(str(Path.home() / ".npm-global/bin/quint"))
    assert program
    command = [program, "run", str(spec), "--backend=rust", "--n-threads=1", "--seed=35"]
    return subprocess.run(
        [*command, f"--out-itf={out}", "--verbosity=0", *args],
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )


def explore(bounds: Bounds, visit: Callable[[View], None]) -> tuple[int, int]:
    """Visit every reachable state of the relation. Return the counts of states and layers."""
    seen = {View()}
    layer, depth = seen, 0
    while layer:
        for v in layer:
            visit(v)
        layer = {after for v in layer for after in relation(v, bounds).values()} - seen
        seen |= layer
        depth += 1
    return len(seen), depth


SMALL = [
    (Bounds(cap=1, rounds=1, bundles=False), 804),
    (Bounds(cap=0, rounds=1, pauses=0), 3318),
]


@pytest.mark.parametrize(("bounds", "states"), SMALL)
def test_quint_relation_matches_every_edge(tmp_path: Path, bounds: Bounds, states: int) -> None:
    want: dict[tuple[int, ...], set[tuple[int, ...]]] = {}

    def visit(v: View) -> None:
        want[encode(v)] = {encode(after) for after in relation(v, bounds).values()}

    count, depth = explore(bounds, visit)
    assert count == states == len(want)
    literal = f"{{ cap: {bounds.cap}, rounds: {bounds.rounds}, pauses: {bounds.pauses}, bundles: {json.dumps(bounds.bundles)} }}"
    spec = tmp_path / SPEC.name
    spec.write_text(SPEC.read_text().rstrip()[:-1] + EXPORT.replace("BOUNDS", literal))
    out = tmp_path / "graph.json"
    hide = ("--hide", "seen", "todo", "s")
    limits = ("--max-samples=1", f"--max-steps={depth}")
    done = quint(spec, out, "--init=start", "--step=layer", *limits, *hide)
    assert done.returncode == 0, done.stdout + done.stderr

    def key(row: list[dict[str, str]]) -> tuple[int, ...]:
        return tuple(int(n["#bigint"]) for n in row)

    got = {
        key(row["at"]): {key(after) for after in row["to"]["#set"]}
        for state in json.loads(out.read_text())["states"]
        for row in state["rows"]["#set"]
    }
    assert got == want


@pytest.mark.parametrize(
    ("bounds", "states"),
    [
        *SMALL,
        (Bounds(bundles=False), 29958),
    ],
)
def test_core_matches_every_edge(bounds: Bounds, states: int) -> None:
    machine = Machine(bounds)
    seen = {View()}
    todo = [machine.initial()]
    while todo:
        x = todo.pop()
        v = x.view()
        assert live_totals(x.state) == totals(v.disk)
        assert v.source != "latest" or (v.mark == "good" and v.disk == v.pub)
        assert v.source != "older" or v.disk == Disk()
        after = dict(machine.successors(x))
        assert {label: y.view() for label, y in after.items()} == relation(v, bounds)
        for y in after.values():
            if y.view() not in seen:
                seen.add(y.view())
                todo.append(y)
    assert len(seen) == states


@pytest.mark.parametrize("amount", [-1, 0])
def test_admission_refuses_a_negative_amount(amount: int) -> None:
    rules = core.Rules(frozenset("ab"), 2, True, 1)
    held = core.apply(START, core.Reserved("a", 1))
    cases: list[tuple[core.Round, core.Request]] = [
        (START, core.Reserve(0, "a", amount)),
        (START, core.Terminal(0, "a", "refused", amount)),
        (held, core.Terminal(0, "a", "refused", amount)),
        (held, core.Stage(0, "a", amount, "A", 0)),
        (held, core.Stage(0, "a", amount, "A", 0, repeat=True)),
    ]
    for state, request in cases:
        if amount < 0:
            with pytest.raises(ValueError, match="negative amount"):
                core.admit(state, request, rules)
        else:
            core.admit(state, request, rules)


def test_replay(tmp_path: Path) -> None:
    done = quint(
        SPEC, tmp_path / "trace_{seq}.json", "--max-samples=100", "--n-traces=100", "--max-steps=40"
    )
    assert done.returncode == 0, done.stdout + done.stderr
    traces = sorted(tmp_path.glob("trace_*.json"))
    assert len(traces) == 100
    seen: list[View] = []
    for path in traces:
        replay_itf_trace(Machine(), path.read_text(), visit=lambda x: seen.append(x.view()))
    assert len(seen) == 4100
    assert any(v.disk.round == 2 for v in seen)
    assert any(v.rel == "restored" and v.disk != Disk() for v in seen)
    assert {v.mark for v in seen} == set(MARKS) and {v.rel for v in seen} == set(RELS)
    assert {v.source for v in seen} == set(SOURCES)


def test_faults_are_rejected(tmp_path: Path) -> None:
    faults = re.findall(r"action (\w+Step) =", SPEC.read_text())
    assert len(faults) == 11
    for fault in faults:
        rejects(tmp_path, fault)


def rejects(tmp_path: Path, fault: str) -> None:
    out = tmp_path / f"{fault}.json"
    names = [line.split()[1] for line in SPEC.read_text().splitlines() if " val inv_" in line]
    limits = ("--max-samples=2000", "--max-steps=40", f"--step={fault}")
    assert quint(SPEC, out, *limits, "--invariants", *names).returncode == 1
    valid: list[Live] = []
    with pytest.raises(ValueError, match="step "):
        replay_itf_trace(Machine(), out.read_text(), visit=valid.append)
    assert len(valid) >= 2


# --- The real journal and real bundles along seeded walks of the same relation.
class Host:
    """Performs model labels on files. begin..commit is one ``seal`` call."""

    def __init__(self, root: Path) -> None:
        self.root, self.count = root, 0
        oracle = WorkspaceOracle(path="work/answer", expected_sha256=digest(b"0\n"))
        changes = {"agents": ("a", "b"), "budget_cap_micro": 2, "oracle": oracle}
        self.path, self.bundle, self.genesis = self.fresh(), root / "bundle", root / "genesis"
        self.journal = RoundJournal(self.path, config().model_copy(update=changes))
        export_checkpoint(self.journal, self.genesis)
        self.published = self.journal.events()

    def fresh(self) -> Path:
        self.count += 1
        return self.root / f"journal-{self.count}"

    def disk(self) -> Disk:
        rows = [e for e in self.journal.events() if e.kind is not EventKind.ORACLE_VERDICT]
        facts = [None if e.kind is EventKind.BOARD_POST else resume._fact(e) for e in rows[1:]]
        posts = [e.kind is EventKind.BOARD_POST for e in rows[1:]]
        return read(tuple(f for f, post in zip(facts, posts, strict=True) if f or post))

    def interrupted_seal(self) -> None:
        emit = self.journal._emit

        def stop(tick: int, kind: EventKind, payload: dict[str, Any], agent: Any = None) -> None:
            emit(tick, kind, payload, agent)
            if payload.get("phase") == "round_checkpoint":
                raise RuntimeError("interrupted")

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(self.journal, "_emit", stop)
            with pytest.raises(RuntimeError, match="interrupted"):
                self.journal.seal()

    def restore(self, bundle: Path) -> None:
        self.path = self.fresh()
        recover(bundle, destination=self.path)
        self.journal = RoundJournal(self.path)

    def refused_bundle(self) -> None:
        with pytest.raises(ValueError):
            recover(self.bundle, destination=self.root / "refused")
        assert not (self.root / "refused").exists()

    def perform(self, label: Label, before: View) -> None:
        op, agent, n = label
        j, r, sku = self.journal, before.disk.round, before.disk.sku
        match op:
            case "reserve":
                j.reserve(r, agent, n)
            case "stage":
                j.stage(*prepare(j, agent, n))
            case "terminal":
                j.terminal(r, agent, "refused", n)
            case "commit":
                j.seal()
            case "abort":
                self.interrupted_seal()
            case "pause":
                j.pause("old", "lost")
            case "resume":
                assert j.replace("new", sku, digest(b"m"))
            case "mixed":
                other = "B" if sku == "A" else "A"
                assert not j.replace("new", other, digest(b"m"))
                assert j.replace("new", other, digest(b"m"), allow_mixed_sku=True)
            case "crash":
                if before.sealing:
                    self.interrupted_seal()
                j.close()
            case "reopen":
                self.journal = RoundJournal(self.path)
            case "export":
                export_checkpoint(j, self.bundle)
                self.published = j.events()
            case "restore" | "older":
                self.restore(self.bundle if op == "restore" else self.genesis)
            case "damage":
                manifest = json.loads((self.bundle / "manifest.json").read_text())
                chunk = self.bundle / "chunks" / (manifest["chunks"][0] + ".ndjson.gz")
                chunk.write_bytes(chunk.read_bytes()[:-1])
                self.refused_bundle()
            case "cut":
                summary = json.loads((self.bundle / "manifest.json").read_text())["summary_sha256"]
                forge(self.bundle, self.published[:1], summary)
                self.refused_bundle()
            case _:
                assert op == "begin"

    def refuse(self, v: View, allowed: Iterable[Label]) -> None:
        """Every request outside the relation leaves the log as it is."""
        events = self.journal.events()
        requests: list[Label] = [("commit", "", 0), ("pause", "", 0), ("resume", "", 0)]
        requests += [
            (o, a, n) for o in ("reserve", "stage", "terminal") for a in "ab" for n in range(4)
        ]
        for label in set(requests) - set(allowed):
            if label != ("commit", "", 0) or ("begin", "", 0) not in allowed:
                with suppress(ValueError):  # Exact repeats return, the rest raises.
                    self.perform(label, v)
                assert self.journal.events() == events, label
        if v.mark == "good" and events[: len(self.published)] != self.published:
            with pytest.raises(ValueError, match=r"rewind|fork"):
                export_checkpoint(self.journal, self.bundle)


@pytest.mark.parametrize("seed", range(24))
def test_journal_and_bundles_follow_the_relation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seed: int
) -> None:
    monkeypatch.setattr(resume, "MAX_PAUSES_PER_ROUND", FULL.pauses)
    rng, host, v = random.Random(seed), Host(tmp_path), View()
    for _ in range(50):
        edges = relation(v, FULL)
        if v.up and not v.sealing and v.disk.round < FULL.rounds:
            host.refuse(v, edges)
        op = rng.choice(sorted({label[0] for label in edges}))
        label = rng.choice(sorted(label for label in edges if label[0] == op))
        host.perform(label, v)
        v = edges[label]
        if v.up:
            expected = totals(v.disk)
            del expected["pauses"], expected["mixed"]
            names = "round_idx spent_micro reserved_micro losses board_seq_watermark paused gpu_sku"
            summary = host.journal.summary()
            assert [summary[name] for name in names.split()] == list(expected.values()), label
            assert (summary["tier"] == "execution_exact_mixed_sku") == v.disk.mixed
            assert host.disk() == v.disk, label
    host.journal.close()
