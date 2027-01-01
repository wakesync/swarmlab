"""Snapshot ledger: Quint relation, replay, faults, and crash images of the real store.

Machine asks the production reducer for every ledger decision of SnapshotStore. Files, leases,
the verifier and the restart are written here a second time, apart from the spec.
"""

import json
import re
import shutil
import subprocess
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from swarmlab.core import snapshot_tiers as core
from swarmlab.core.itf import replay_itf_trace
from swarmlab.core.snapshot_tiers import Refusal, Row, Tier
from swarmlab.sandbox import snapshot_tiers as tiers
from swarmlab.sandbox.checkpoint import LocalCheckpointEngine

SPEC = Path(__file__).resolve().parents[1] / "specs/quint/snapshot_tiers_lifecycle.qnt"
QUOTA = core.Quota(capacity=60, attempt=34, tenant=34, scratch=1)
DEVICES = {Tier.L1: 0, Tier.L2: 1, Tier.L3: 0}
TOTAL = (50, 30)
INVARIANTS = (
    "inv_capacity",
    "inv_private_quota",
    "inv_device_reserve",
    "inv_lease_count",
    "inv_reader_files",
    "inv_pins",
    "inv_committed_files",
    "inv_fenced_base",
    "inv_eviction_helps",
    "inv_no_silent_loss",
    "inv_recovered",
)
WITNESSES = (
    "evictedToFit",
    "evictedToMove",
    "demoted",
    "staleCopy",
    "deltaPublished",
    "crashedMidDelete",
    "crashedMidMove",
    "crashedMidEviction",
    "recoveredLive",
    "hollowFence",
    "fencedWhileWriting",
    "removalRetried",
    "rowLeftBehind",
)
FAULTS = {
    "overcommit": "inv_capacity",
    "overdraw": "inv_private_quota",
    "overfill": "inv_device_reserve",
    "keepCount": "inv_lease_count",
    "moveRead": "inv_reader_files",
    "pull": "inv_pins",
    "undoBlind": "inv_reader_files",
    "commitFirst": "inv_committed_files",
    "eraseFirst": "inv_committed_files",
    "admitFenced": "inv_fenced_base",
    "publishFenced": "inv_fenced_base",
    "greedy": "inv_eviction_helps",
    "dropMove": "inv_no_silent_loss",
    "sweepNames": "inv_recovered",
    "keepMarked": "inv_recovered",
}


@dataclass(frozen=True)
class Job:
    key: str
    tier: Tier
    parent: str = ""
    charge: int = 0
    pin: str = ""


JOBS = {
    "base": Job("base", Tier.L3, charge=12),
    "first": Job("a", Tier.L1, charge=14),
    "delta": Job("b", Tier.L1, "a", 15, "a"),
    "based": Job("b", Tier.L1, "base", 17, "base"),
    "full": Job("b", Tier.L1, charge=23),
    "wide": Job("b", Tier.L1, charge=26),
    "moveA": Job("a", Tier.L2, pin="a"),
    "moveB": Job("b", Tier.L2, pin="b"),
}
KEYS = {"Base": "base", "A": "a", "B": "b"}
VERBS = ("reap", "discard", "read", "verify", "fence")
ON_KEY = {verb + name: (verb, key) for verb in VERBS for name, key in KEYS.items()}
OPS = (
    *JOBS,
    *ON_KEY,
    *("reserve", "abandon", "write", "rename", "commit", "fail", "done", "lost", "settle"),
    *("erase", "forget", "abort", "confirm", "unread", "purge", "clean", "sweep", "crash"),
)

type Files = frozenset[tuple[str, str]]


@dataclass(frozen=True)
class World:
    rows: frozenset[tuple[str, Row]] = frozenset()
    files: Files = frozenset()
    reader: str = ""
    view: Files = frozenset()
    job: str = ""
    phase: str = ""
    lock: str = ""
    victim: str = ""


def put(w: World, rows: core.Ledger, **changes: Any) -> World:
    # The bookkeeping that only orders evictions is not part of the model.
    plain = {k: replace(row, touched=0, cache_owner="") for k, row in rows.items()}
    return replace(w, rows=frozenset(plain.items()), **changes)


def idle(w: World, rows: core.Ledger, **changes: Any) -> World:
    return put(w, rows, **{"job": "", "phase": "", "lock": "", "victim": "", **changes})


def usable(rows: core.Ledger, k: str) -> bool:
    while k:
        row = rows.get(k)
        if row is None or row.fenced or row.staging or row.deleting:
            return False
        k = row.parent
    return True


def leased(row: Row, token: str) -> Row:
    return replace(row, leases=row.leases | {token}, mappings=row.mappings + 1)


def released(rows: core.Ledger, k: str, token: str) -> core.Ledger:
    if k not in rows or token not in rows[k].leases:
        return rows
    row = rows[k]
    return {**rows, k: replace(row, leases=row.leases - {token}, mappings=row.mappings - 1)}


def target(rows: core.Ledger, job: Job) -> Row:
    """The row that checkpoint.py hands to the store."""
    if job.tier == Tier.L2 and job.key in rows:
        return replace(rows[job.key], tier=job.tier)
    owner = "" if job.tier == Tier.L3 else "t"
    return Row(owner, owner, job.tier, "", job.parent, job.charge, 0, fenced=job.tier != Tier.L3)


def begin(w: World, rows: core.Ledger, op: str) -> World | None:
    job = JOBS[op]
    if w.job or (job.pin and not usable(rows, job.pin)):
        return None
    if job.tier == Tier.L2 and (rows[job.key].tier != Tier.L1 or core.mapped(rows, job.key)):
        return None
    # Private generations have random names, a pristine one is asked for by name.
    if job.tier == Tier.L1 and job.key in rows:
        return None
    if job.pin:
        rows = {**rows, job.pin: leased(rows[job.pin], "w")}
    return put(w, rows, job=op, phase="ready")


def reserve(w: World, rows: core.Ledger, job: Job) -> World | None:
    new = target(rows, job)
    lease = (job.pin, "w") if job.pin else None
    move = job.key in rows
    if not w.lock:
        if core.admit(rows, job.key, new, "", lease):
            return None
        if new.tenant and not move:
            size = new.charge
            if not core.within_quota(rows, new.tenant, new.attempt, size, QUOTA):
                return None
    device = DEVICES[job.tier]
    used = sum(rows[k].charge for t, k in w.files if k in rows and DEVICES[Tier(t[:2])] == device)
    room = core.Room(TOTAL[device] - used, TOTAL[device], device, DEVICES)
    bases = core.evictable(rows, new.tenant, new.parent)
    victim = core.make_room(rows, new.charge, room, QUOTA, bases, move=move)
    if isinstance(victim, Refusal):
        return None
    if victim:
        marked = core.condemn(rows, victim, attested=False)
        assert not isinstance(marked, Refusal)
        return put(w, marked, lock="evict", victim=victim)
    return put(w, core.reserve(rows, job.key, new, lease), phase="reserved", lock="")


def write(w: World, rows: core.Ledger, op: str, job: Job) -> World | None:
    """The steps of one writer, one file operation or save at a time."""
    k, stage, dest = job.key, (f"{job.tier}.new", job.key), (str(job.tier), job.key)
    match op, w.phase:
        case "reserve", "ready":
            return reserve(w, rows, job)
        case "abandon", "ready":
            return idle(w, released(rows, job.pin, "w"))
        case "write", "reserved":
            return put(w, rows, phase="staged", files=w.files | {stage})
        case "rename", "staged":
            return put(w, rows, phase="renamed", files=w.files - {stage} | {dest})
        case "commit", "renamed":
            after = core.publish(rows, k, target(rows, job))
            return None if isinstance(after, Refusal) else put(w, after, phase="committed")
        case "done", "committed":
            old = {("L1", k)} if job.tier == Tier.L2 else set[tuple[str, str]]()
            return idle(w, rows, files=w.files - old)
        case "lost", "reserved" | "staged" | "renamed":
            return idle(w, rows, files=w.files - {stage})
        case "fail", "reserved" | "staged" | "renamed" | "committed":
            undo = core.undo(rows, k, job.tier)
            if undo is None:
                return idle(w, rows, files=w.files - {stage})
            files = w.files - {stage, dest}
            if undo.everywhere:
                files -= {(str(t), k) for t in Tier}
            return put(w, rows, lock="undo", files=files)
        case _:
            return None


def on_key(w: World, rows: core.Ledger, verb: str, k: str) -> World | None:
    if k not in rows:
        return None
    row = rows[k]
    if verb in ("reap", "discard"):
        if row.fenced != (verb == "discard"):
            return None
        marked = core.condemn(rows, k, attested=verb == "discard")
        return None if isinstance(marked, Refusal) else put(w, marked, lock="reap", victim=k)
    if verb == "fence":
        busy = row.fenced or row.staging or row.deleting
        return None if busy else put(w, {**rows, k: replace(row, fenced=True)})
    if verb == "verify":
        ready = row.fenced and not (row.staging or row.deleting)
        ready = ready and (not row.parent or usable(rows, row.parent))
    else:
        ready = usable(rows, k)
    if w.reader or not ready:
        return None
    chain = {(rows[i].tier, i) for i in (k, row.parent) if i}
    return put(w, {**rows, k: leased(row, "r")}, reader=k, view=w.files & chain)


def confirm(w: World, rows: core.Ledger) -> World | None:
    row = rows.get(w.reader)
    if row is None or not row.fenced or (row.parent and not usable(rows, row.parent)):
        return None
    if len(w.view) < 1 + bool(row.parent):
        return None
    rows = released({**rows, w.reader: replace(row, fenced=False)}, w.reader, "r")
    return put(w, rows, reader="", view=frozenset())


def restart(w: World, rows: core.Ledger, op: str) -> World | None:
    """LocalCheckpointEngine.reconcile: delete marked files, save, sweep."""
    match op, w.lock:
        case "purge", "down" | "":
            if w.job:
                return None
            gone = {(t, k) for t, k in w.files if t in DEVICES and k in rows and rows[k].deleting}
            return put(w, rows, lock="purged", files=w.files - gone)
        case "clean", "purged":
            alive = {"r"} if w.reader else set[str]()
            kept = {
                k: replace(row, moving=False, leases=held, mappings=len(held))
                for k, row in rows.items()
                if not (row.staging or row.deleting)
                for held in [row.leases & alive]
            }
            return put(w, kept, lock="saved")
        case "sweep", "saved":
            names = {(t, k): "a" * 64 if t in DEVICES else "stage-" + "a" * 64 for t, k in w.files}
            live = frozenset(
                f
                for f, name in names.items()
                if not core.orphaned({"a" * 64: rows[f[1]]} if f[1] in rows else {}, f[0][:2], name)
            )
            return put(w, rows, lock="", files=live)
        case _:
            return None


def transact(w: World, rows: core.Ledger, op: str) -> World | None:
    """Removal and rollback: files first, then the row, each saved on its own."""
    evicting = w.lock in ("evict", "emptied", "evicted")
    match op, w.lock:
        case "erase", "reap" | "evict":
            gone = {(str(t), w.victim) for t in Tier}
            return put(w, rows, files=w.files - gone, lock="emptied" if evicting else "reaped")
        case "forget", "reaped" | "emptied":
            rows = core.forget(rows, w.victim)
            return put(w, rows, lock="evicted" if evicting else "", victim="")
        case "settle", "undo":
            undo = core.undo(rows, JOBS[w.job].key, JOBS[w.job].tier)
            assert undo
            return idle(w, undo.rows)
        case "abort", "reap" | "reaped":
            return put(w, rows, lock="", victim="")
        case "abort", "undo":
            return idle(w, rows)
        case "abort", "evict" | "emptied" | "evicted":
            return idle(w, released(rows, JOBS[w.job].pin, "w"))
        case "reserve", "evicted":
            return reserve(w, rows, JOBS[w.job])
        case _:
            return None


class Machine:
    def initial(self) -> World:
        return World()

    def edge(self, w: World, op: str) -> World | None:
        rows = dict(w.rows)
        if op == "crash":
            if w.lock == "down":
                return None
            return idle(w, rows, reader="", view=frozenset(), lock="down")
        if op in ("purge", "clean", "sweep"):
            return restart(w, rows, op)
        if w.lock:
            return transact(w, rows, op)
        if op in JOBS:
            return begin(w, rows, op)
        if op in ON_KEY:
            return on_key(w, rows, *ON_KEY[op])
        if op == "confirm":
            return confirm(w, rows)
        if op == "unread":
            if not w.reader:
                return None
            return put(w, released(rows, w.reader, "r"), reader="", view=frozenset())
        return write(w, rows, op, JOBS[w.job]) if w.job else None

    def edges(self, w: World) -> dict[str, World]:
        return {op: post for op in OPS if (post := self.edge(w, op)) is not None}


def project(w: World) -> dict[str, object]:
    return {
        "rows": {
            "#map": [
                [
                    k,
                    dict(
                        tier=str(row.tier),
                        parent=row.parent,
                        charge=row.charge,
                        mappings=row.mappings,
                        leases={"#set": sorted(row.leases)},
                        staging=row.staging,
                        moving=row.moving,
                        deleting=row.deleting,
                        fenced=row.fenced,
                    ),
                ]
                for k, row in sorted(w.rows, key=lambda item: item[0])
            ]
        },
        "files": {"#set": [{"#tup": [str(t), k]} for t, k in sorted(w.files)]},
        "reader": w.reader,
        "view": {"#set": [{"#tup": [str(t), k]} for t, k in sorted(w.view)]},
        "job": w.job,
        "phase": w.phase,
        "lock": w.lock,
        "victim": w.victim,
    }


@dataclass(frozen=True)
class Frame:
    s: World = World()
    before: World = World()
    op: str = ""


class Replay:
    """The trace variables: the state, the one before it and the event between them."""

    machine = Machine()

    def initial(self) -> Frame:
        return Frame()

    def actions(self, state: Frame) -> Iterable[tuple[str, World]]:
        return self.machine.edges(state.s).items()

    def step(self, state: Frame, action: tuple[str, World]) -> Frame:
        return Frame(action[1], state.s, action[0])

    def project(self, state: Frame) -> dict[str, object]:
        return {"s": project(state.s), "before": project(state.before), "op": state.op}


def quint(*args: str, spec: Path = SPEC, steps: int = 40) -> subprocess.CompletedProcess[str]:
    path = shutil.which("quint") or shutil.which(str(Path.home() / ".npm-global/bin/quint"))
    assert path, "Quint not installed"
    command = [path, "run", str(spec), "--backend=rust", "--n-threads=1", "--seed=35"]
    return subprocess.run(
        [*command, f"--max-steps={steps}", *args],
        text=True,
        capture_output=True,
        timeout=90,
        check=False,
    )


def canonical(value: object) -> object:
    """ITF without an order of sets and maps, and with plain integers."""
    if isinstance(value, list):
        return [canonical(item) for item in cast(list[object], value)]
    if not isinstance(value, dict):
        return value
    fields = cast(dict[str, Any], value)
    if "#bigint" in fields:
        return int(fields["#bigint"])
    result = {k: canonical(v) for k, v in fields.items() if k != "#meta"}
    for tag in ("#set", "#map"):
        if tag in result:
            result[tag] = sorted(cast(list[object], result[tag]), key=json.dumps)
    return result


def charged(rows: core.Ledger) -> int:
    return sum(row.charge * (2 if row.moving else 1) for row in rows.values())


def stored(files: Files, rows: core.Ledger, cold: bool) -> int:
    return sum(rows[k].charge for t, k in files if k in rows and t.startswith("L2") == cold)


def invariants(frame: Frame) -> dict[str, bool]:
    """The properties of the spec, written a second time."""
    rows, before = dict(frame.s.rows), dict(frame.before.rows)
    files, reader, op, lock = frame.s.files, frame.s.reader, frame.op, frame.s.lock
    job = JOBS.get(frame.s.job)
    base_usable = helps = True
    if job and not lock and op in ("reserve", "commit") and rows[job.key].parent:
        base_usable = not before[rows[job.key].parent].fenced
    if job and lock == "evict" and op == "reserve":
        cold = job.tier == Tier.L2
        rest = core.forget(rows, "base")
        need = rows[job.key].charge if cold else job.charge
        waiting = sum(r.charge for r in rest.values() if (r.moving if cold else r.staging))
        helps = charged(rest) + need <= (47 if cold else 42)
        helps &= stored(files, rest, cold) + waiting + need <= (23 if cold else 39)
    return {
        "inv_capacity": charged(rows) <= (47 if any(r.moving for r in rows.values()) else 42),
        "inv_private_quota": sum(r.charge for r in rows.values() if r.tenant) <= 34,
        "inv_device_reserve": stored(files, rows, False) <= 39 and stored(files, rows, True) <= 23,
        "inv_lease_count": all(r.mappings == len(r.leases) for r in rows.values()),
        "inv_reader_files": frame.s.view <= files,
        "inv_pins": not any(r.deleting and r.leases for r in rows.values())
        and all(
            r.parent in rows and not rows[r.parent].deleting and not rows[r.parent].staging
            for r in rows.values()
            if r.parent
        ),
        "inv_committed_files": all(
            r.staging or r.deleting or r.fenced or (r.tier, k) in files for k, r in rows.items()
        ),
        "inv_fenced_base": base_usable,
        "inv_eviction_helps": helps,
        "inv_no_silent_loss": all(
            k in rows or r.staging or r.deleting or (r.fenced and op == "settle")
            for k, r in before.items()
        ),
        "inv_recovered": op != "sweep"
        or (
            not any(r.staging or r.moving or r.deleting for r in rows.values())
            and (bool(reader) or not any(r.leases for r in rows.values()))
            and all(k in rows and rows[k].tier == t for t, k in files)
        ),
    }


def test_every_reachable_edge() -> None:
    """The bounded instance is small enough to check the reducer everywhere."""
    machine = Machine()
    states = reachable()
    edges = Counter[str]()
    for state in states:
        for op, post in machine.edges(state).items():
            checks = invariants(Frame(post, state, op))
            assert all(checks.values()), (op, state, checks)
            edges[op] += 1
    assert set(edges) == set(OPS)
    assert len(states) > 30000
    print(len(states), sum(edges.values()))


def reachable() -> list[World]:
    machine = Machine()
    queue = [machine.initial()]
    seen = set(queue)
    for state in queue:
        new = [post for post in machine.edges(state).values() if post not in seen]
        queue += dict.fromkeys(new)
        seen.update(new)
        assert len(queue) < 50_000, "the reducer no longer keeps this instance finite"
    return queue


def test_parity_and_replay(tmp_path: Path) -> None:
    """Both directions: each Quint successor is a reducer successor and the other way round."""
    oracle = tmp_path / SPEC.name
    oracle.write_text(
        SPEC.read_text().rsplit("}", 1)[0]
        + """
  var successors: Set[Edge]
  action start = all { init, successors' = relation(empty, "") }
  action walk = {
    nondet luck = 1.to(8).oneOf()
    val edges = relation(s, "")
    val likely = edges.filter(e => weight(e.op) >= luck)
    nondet edge = (if (likely == Set()) edges else likely).oneOf()
    all { s' = edge.s, before' = s, op' = edge.op, successors' = relation(edge.s, "") }
  }
}
"""
    )
    traces = f"--out-itf={tmp_path}/trace_{{seq}}.json"
    args = ("--init=start", "--step=walk", "--max-samples=300", "--n-traces=300", "--verbosity=0")
    assert quint(*args, traces, spec=oracle).returncode == 0
    paths = sorted(tmp_path.glob("trace_*.json"))
    assert len(paths) == 300

    machine = Machine()
    checked: set[World] = set()
    edges = Counter[str]()
    for path in paths:
        trace = json.loads(path.read_text())
        successors = [state.pop("successors")["#set"] for state in trace["states"]]
        trace["vars"].remove("successors")
        frames: list[Frame] = []
        replay_itf_trace(Replay(), json.dumps(trace), visit=frames.append)
        assert len(frames) == 41
        for frame, found in zip(frames, successors, strict=True):
            if frame.s in checked:
                continue
            checked.add(frame.s)
            actual = {edge["op"]: canonical(edge["s"]) for edge in found}
            assert len(actual) == len(found)
            expected = {op: canonical(project(post)) for op, post in machine.edges(frame.s).items()}
            assert actual == expected, frame.s
            edges.update(expected.keys())
    print(len(checked), sum(edges.values()))
    assert set(edges) == set(OPS)
    assert len(checked) > 1200


def test_invariants_and_witnesses() -> None:
    source = SPEC.read_text()
    assert set(re.findall(r"\bval (inv_\w+)", source)) == set(INVARIANTS) == set(FAULTS.values())
    proc = quint(
        *("--max-samples=2000", "--verbosity=1"),
        *("--invariants", *INVARIANTS, "--witnesses", *WITNESSES),
    )
    assert proc.returncode == 0 and "[ok] No violation found" in proc.stdout, proc.stdout
    seen = re.findall(r"^(\w+) was witnessed in [1-9]\d* trace", proc.stdout, re.MULTILINE)
    assert set(seen) == set(WITNESSES), proc.stdout


@pytest.mark.parametrize(("fault", "invariant"), FAULTS.items())
def test_fault(tmp_path: Path, fault: str, invariant: str) -> None:
    """A dropped guard breaks exactly its invariant, and the reducer refuses that last step."""
    path = tmp_path / "fault.json"
    args = ("--max-samples=2000", f"--step={fault}", f"--out-itf={path}", "--verbosity=1")
    proc = quint(*args, "--invariants", *INVARIANTS)
    assert proc.returncode == 1, proc.stdout
    broken = re.findall(r"^\s*\N{CROSS MARK} (\w+)$", proc.stdout, re.MULTILINE)
    assert broken == [invariant], proc.stdout
    with pytest.raises(ValueError, match=r"step \d+:"):
        replay_itf_trace(Replay(), path.read_text())


UNIT = 4096
NAMES = {"base": "c" * 64, "a": "a" * 64, "b": "b" * 64}
SHORT = {name: key for key, name in NAMES.items()}
FILES = {"mem": b"m", "vmstate": b"v", "work": b"w", "manifest": b'{"base":""}'}
EDGES = ("pre-write", "mid-write", "pre-rename", "pre-commit", "post-rename")
# Where the model stands when the store reaches a fault point of stage().
REACHED = {
    "pre-write": (),
    "mid-write": ("write",),
    "pre-rename": ("write",),
    "pre-commit": ("write", "rename"),
    "post-rename": ("write", "rename", "commit"),
}
ORIGINAL_STAT = Path.stat


class Cut(Exception):
    pass


type Image = tuple[bytes, frozenset[str]]


class Rig:
    """One real store and the model, stepped together. Every save and file step is an image."""

    def __init__(self, path: Path, patch: pytest.MonkeyPatch) -> None:
        self.path = path
        self.model = Machine()
        self.world = World()
        self.cut = ""
        self.images: list[Image] = []
        self.notes: list[tuple[object, object]] = []
        patch.setattr(Path, "stat", self.stat)
        patch.setattr(shutil, "disk_usage", self.usage)
        self.store = self.open(path, initialize=True)
        save, rmtree = self.store.save, shutil.rmtree

        def saved() -> None:
            save()
            self.note()

        def removed(target: Path) -> None:
            rmtree(target)
            if target.is_relative_to(self.path):
                self.image()

        patch.setattr(self.store, "save", saved)
        patch.setattr(shutil, "rmtree", removed)
        self.remove_tree: Callable[[Path], object] = rmtree

    @staticmethod
    def stat(path: Path, *, follow_symlinks: bool = True) -> Any:
        found = ORIGINAL_STAT(path, follow_symlinks=follow_symlinks)
        if path.name != "cold":
            return found
        return tiers.os.stat_result((*found[:2], found.st_dev + 1, *found[3:]))

    def usage(self, root: Path) -> SimpleNamespace:
        cold = root.name == "cold"
        names = [
            p.name[-64:]
            for _, p in self.directories(self.path)
            if (p.parent.name == "cold") == cold
        ]
        used = sum(self.store.entries[n].charge for n in names if n in self.store.entries)
        total = TOTAL[cold] * UNIT
        return SimpleNamespace(total=total, free=total - used)

    def open(self, path: Path, *, initialize: bool) -> tiers.SnapshotStore:
        for name in ("store", "zram"):
            (path / name).mkdir(mode=0o700, parents=True, exist_ok=True)
        return tiers.SnapshotStore(
            path / "store",
            tiers.Limits(60 * UNIT, 34 * UNIT, 34 * UNIT, UNIT, UNIT, UNIT),
            b"k" * 32,
            verify_volatile=lambda _: True,
            initialize=initialize,
            zram=path / "zram",
            verify_zram=lambda _: True,
            fault=self.fault,
        )

    @staticmethod
    def directories(path: Path) -> list[tuple[str, Path]]:
        roots = {"L1": path / "store/hot", "L2": path / "zram/cold", "L3": path / "store/pristine"}
        return [(tier, item) for tier, root in roots.items() for item in root.iterdir()]

    def image(self) -> None:
        names = frozenset(str(p.relative_to(self.path)) for _, p in self.directories(self.path))
        self.images.append(((self.path / "store/ledger").read_bytes(), names))

    def fault(self, edge: str) -> None:
        self.note()
        if edge == self.cut:
            raise Cut(edge)

    def view(self, store: tiers.SnapshotStore, path: Path) -> tuple[object, object]:
        """A store's saved ledger and directories in the words of the model."""
        raw = json.loads((path / "store/ledger").read_bytes()[32:])
        rows = {
            SHORT[k]: replace(
                tiers.Entry(**entry).row(),
                digest="",
                parent=SHORT.get(entry["parent"], ""),
                charge=entry["charge"] // UNIT,
                touched=0,
                cache_owner="",
            )
            for k, entry in raw.items()
        }
        files = {
            (tier + (".new" if p.name.startswith("stage-") else ""), SHORT[p.name[-64:]])
            for tier, p in self.directories(path)
        }
        return rows, files

    def note(self) -> None:
        self.image()
        found = self.view(self.store, self.path)
        if not self.notes or self.notes[-1] != found:
            self.notes.append(found)

    def recover(self, image: Image, path: Path) -> tuple[object, object]:
        """A new process finds this disk: open the engine, which reconciles the store."""
        store = self.open(path, initialize=True)
        (path / "store/ledger").write_bytes(image[0])
        for name in image[1]:
            (path / name).mkdir(0o700)
        LocalCheckpointEngine(store)
        found = self.view(store, path)
        self.remove_tree(path)
        return found

    def follow(self, ops: Iterable[str]) -> list[World]:
        """Take model steps. Each must be allowed."""
        states = [self.world]
        for op in ops:
            post = self.model.edge(self.world, op)
            assert post is not None, (op, self.world)
            self.world = post
            states.append(post)
        return states

    def enabled(self, op: str) -> bool:
        return self.model.edge(self.world, op) is not None

    def lease(self, k: str, token: str, *, end: bool = False) -> None:
        """What checkpoint.py does for a reader or a writer. The owner is a dead process."""
        with self.store.transaction():
            entry = self.store.entries.get(NAMES[k])
            if entry is None or (end and token not in entry.leases):
                return
            if end:
                del entry.leases[token]
            else:
                entry.leases[token] = "0:gone:0"
            entry.mappings += -1 if end else 1
            self.store.save()

    def write(self, op: str, cut: str) -> tuple[str, list[World]]:
        job = JOBS[op]
        states = self.follow([op])
        if job.pin:
            self.lease(job.pin, "w")
        new = target(dict(self.world.rows), job)
        entry = tiers.Entry(
            new.tenant,
            new.attempt,
            new.tier,
            "",
            NAMES.get(new.parent, ""),
            new.charge * UNIT,
            len(self.notes),
            fenced=new.fenced,
        )
        self.cut = cut
        try:
            lease = (NAMES[job.pin], "w") if job.pin else None
            self.store.stage(NAMES[job.key], entry, FILES, release_lease=lease)
            outcome = "ok"
        except (Cut, tiers.CheckpointError) as exc:
            outcome = type(exc).__name__ + (":" + str(exc) if isinstance(exc, Cut) else "")
            if job.pin:
                self.lease(job.pin, "w", end=True)
        finally:
            self.cut = ""
        self.note()
        if not self.enabled("reserve"):
            states += self.follow(["abandon"])
            return "refused:" + outcome, states
        states += self.follow(["reserve"])
        if self.world.lock == "evict":
            if cut == "mid-delete":
                return "evicting:" + outcome, states + self.follow(["abort"])
            states += self.follow(["erase", "forget", "reserve"])
            outcome = "evicted:" + outcome
        if cut in REACHED:
            states += self.follow([*REACHED[cut], "fail"])
            return outcome, states + (self.follow(["settle"]) if self.world.lock else [])
        return outcome, states + self.follow(["write", "rename", "commit", "done"])

    def remove(self, op: str, cut: str) -> tuple[str, list[World]]:
        verb, k = ON_KEY[op]
        allowed = self.enabled(op)
        self.cut = cut
        try:
            with self.store.transaction():
                fenced = NAMES[k] in self.store.entries and self.store.entries[NAMES[k]].fenced
                if fenced != (verb == "discard"):
                    return "other", []
                self.store.remove(NAMES[k], attested=verb == "discard")
            outcome = "ok"
        except (Cut, tiers.CheckpointError) as exc:
            outcome = type(exc).__name__
        finally:
            self.cut = ""
        self.note()
        if not allowed:
            return "refused:" + outcome, [self.world]
        ends = ["abort"] if cut == "mid-delete" else ["erase", "forget"]
        return outcome, self.follow([op, *ends])

    def mark(self, op: str) -> tuple[str, list[World]]:
        """Leases and fences, which checkpoint.py writes itself."""
        states = self.follow([op])
        if op == "unread":
            self.lease(states[0].reader, "r", end=True)
        elif op == "confirm" or op.startswith("fence"):
            k = states[0].reader if op == "confirm" else ON_KEY[op][1]
            with self.store.transaction():
                entry = self.store.entries[NAMES[k]]
                entry.fenced = op != "confirm"
                if op == "confirm":
                    del entry.leases["r"]
                    entry.mappings -= 1
                self.store.save()
        else:
            self.lease(ON_KEY[op][1], "r")
        return "ok", states

    def act(self, op: str, cut: str) -> str:
        """One call on the store and on the model: same disk after each step, same recovery."""
        self.images.clear()
        self.notes.clear()
        self.note()
        if op in JOBS:
            outcome, states = self.write(op, cut)
        elif op.startswith(("reap", "discard")):
            outcome, states = self.remove(op, cut)
        else:
            outcome, states = self.mark(op)
        if not states:
            return outcome
        assert outcome.startswith("refused:") == outcome.endswith("Error"), (op, cut, outcome)
        # Files are gone but the row is not: visible to a crash, not to a later save.
        saved = [w for w in states if w.lock not in ("reaped", "emptied", "undo")]
        expected = [(dict(w.rows), set(w.files)) for w in saved]
        expected = [e for i, e in enumerate(expected) if not i or e != expected[i - 1]]
        assert self.notes == expected, (op, cut, outcome)
        recovered = [self.restarted(w) for w in states]
        for image in dict.fromkeys(self.images):
            assert self.recover(image, self.path / "crash") in recovered, (op, cut, outcome)
        return outcome

    def restarted(self, world: World) -> tuple[object, object]:
        for op in ("crash", "purge", "clean", "sweep"):
            if op != "crash" or world.lock != "down":
                post = self.model.edge(world, op)
                assert post is not None
                world = post
        return dict(world.rows), set(world.files)


@pytest.fixture
def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Rig:
    # Snapshot contents are not part of the model, so every generation reads well.
    def load(*_: object) -> tuple[None, int]:
        return None, 0

    monkeypatch.setattr(LocalCheckpointEngine, "_load", load)
    return Rig(tmp_path, monkeypatch)


SCRIPTS = {
    "chain": "base first verifyA confirm delta verifyB confirm moveB reapA reapB moveB! moveA reapB reapA",
    "evict": "base first verifyA confirm delta verifyB confirm reapBase",
    "evict_cut": "base first verifyA confirm delta:mid-delete reapBase delta",
    "evict_move": "base full verifyB confirm moveB base moveB!",
    "no_evict": "base wide verifyB confirm moveB reapB reapBase",
    "no_room": "first verifyA confirm full delta discardB reapA full base based!",
    "based": "base based fenceBase discardB discardBase base based reapBase",
    "fenced_base": "base fenceBase based! verifyBase confirm based discardB",
    "reader": "first verifyA moveA! confirm readA moveA! reapA unread moveA readA reapA unread reapA",
    "stale_copy": "first verifyA confirm moveA:post-rename readA unread reapA",
    "removals": "first verifyA confirm reapA:mid-delete reapA full discardB:mid-delete discardB",
    "pristine": "base base reapBase:mid-delete base reapBase base fenceBase base",
    **{
        f"cut_{edge}": f"first:{edge} first verifyA confirm delta:{edge} moveA:{edge} base:{edge}"
        for edge in EDGES
    },
}


def play(rig: Rig, script: str) -> list[str]:
    outcomes: list[str] = []
    for item in SCRIPTS[script].split():
        op, _, cut = item.partition(":")
        # A step with "!" is one that checkpoint.py does not even hand to the store.
        if op.endswith("!"):
            assert not rig.enabled(op[:-1]), item
            continue
        outcomes.append(f"{item}={rig.act(op, cut)}")
    return outcomes


@pytest.mark.parametrize("script", SCRIPTS)
def test_store_follows_model(rig: Rig, script: str) -> None:
    print(play(rig, script))


def row(tier: str = "L1", parent: str = "", **changes: Any) -> Row:
    return Row("t", "t", tier, changes.pop("digest", "d"), parent, 1, 0, **changes)


REFUSALS: dict[str, tuple[Callable[[], object], type[Exception], str]] = {
    "gone": (
        lambda: core.admit({}, "a", row("L2"), "", None),
        tiers.IntegrityError,
        "demotion source disappeared",
    ),
    "exists": (lambda: core.admit({"a": row()}, "a", row(), "", None), tiers.PinInUseError, "a"),
    "changed": (
        lambda: core.admit({"a": row()}, "a", row("L2", digest="x"), "", None),
        tiers.PinInUseError,
        "a",
    ),
    "no_parent": (lambda: core.admit({}, "a", row(parent="p"), "d", None), KeyError, "'p'"),
    "other_parent": (
        lambda: core.admit({"p": row()}, "a", row(parent="p"), "x", None),
        tiers.IntegrityError,
        "parent unavailable",
    ),
    "grandparent": (
        lambda: core.admit(
            {"g": row(fenced=True), "p": row(parent="g")}, "a", row(parent="p"), "d", None
        ),
        tiers.IntegrityError,
        "parent unavailable",
    ),
    "room": (
        lambda: core.make_room({}, 99, core.Room(0, 9, 0, DEVICES), QUOTA, [], move=False),
        tiers.QuotaExceededError,
        "host or filesystem reserve",
    ),
    "parent_fenced": (
        lambda: core.publish({"p": row(fenced=True), "a": row(parent="p")}, "a", row()),
        tiers.IntegrityError,
        "parent fenced",
    ),
    "not_moving": (
        lambda: core.publish({"a": row()}, "a", row("L2")),
        tiers.IntegrityError,
        "move invalidated",
    ),
    "read": (
        lambda: core.publish({"a": row(moving=True, mappings=1)}, "a", row("L2")),
        tiers.PinInUseError,
        "a",
    ),
    "fenced": (
        lambda: core.condemn({"a": row(fenced=True)}, "a", attested=False),
        tiers.PinInUseError,
        "a",
    ),
    "unknown": (lambda: core.condemn({}, "a", attested=False), KeyError, "'a'"),
    "artifact": (
        lambda: core.orphaned({}, "L1", "junk"),
        tiers.IntegrityError,
        "unexpected artifact",
    ),
}


@pytest.mark.parametrize("name", REFUSALS)
def test_refusal_texts(name: str) -> None:
    decide, error, text = REFUSALS[name]
    with pytest.raises(error) as caught:
        tiers.accept(decide())
    assert type(caught.value) is error and str(caught.value) == text


def test_private_quotas_are_separate() -> None:
    """The model has one tenant with one attempt, so these limits are checked here."""
    quota = core.Quota(capacity=100, attempt=5, tenant=8, scratch=1)
    rows = {
        "a": replace(row(), charge=4),
        "b": replace(row(), attempt="u", charge=3),
        "c": replace(row(), tenant="other", charge=50),
    }
    assert core.within_quota(rows, "t", "t", 1, quota)
    assert not core.within_quota(rows, "t", "t", 2, quota)
    assert not core.within_quota(rows, "t", "new", 2, quota)
    assert core.within_quota(rows, "t", "", 1, quota)
    alone = {"a": rows["a"]}
    assert core.within_quota(alone, "t", "", 4, quota)
    assert not core.within_quota(alone, "t", "t", 2, quota)
    assert core.within_quota(alone, "t", "new", 2, quota)


def test_undo_keeps_what_was_published() -> None:
    source = row()
    moving = {"a": replace(source, moving=True)}
    assert core.undo(moving, "a", "L2") == core.Undo({"a": source}, everywhere=False)
    staging = {"a": row(staging=True, fenced=True)}
    assert core.undo(staging, "a", "L1") == core.Undo({}, everywhere=False)
    fenced = {"a": row(fenced=True)}
    assert core.undo(fenced, "a", "L1") == core.Undo({}, everywhere=True)
    assert core.undo({**fenced, "b": row(parent="a")}, "a", "L1") is None
    assert core.undo({"a": source}, "a", "L1") is None
    assert core.undo({"a": row("L2")}, "a", "L2") is None
    assert core.undo({}, "a", "L1") is None


def test_eviction_order_and_pending_writes() -> None:
    def base(owner: str, touched: int, **changes: Any) -> Row:
        return replace(row("L3"), cache_owner=owner, touched=touched, **changes)

    rows = {
        "young": base("t", 5),
        "old": base("t", 2),
        "foreign": base("other", 1),
        "leased": base("t", 0, mappings=1),
        "fenced": base("t", 0, fenced=True),
        "parent": base("t", 0),
        "child": row(parent="parent"),
    }
    assert core.evictable(rows, "t", "") == ["old", "young", "foreign"]
    assert core.evictable(rows, "t", "old") == ["young", "foreign"]

    def ask(rows: core.Ledger, tier: Tier, free: int) -> str | Refusal:
        room = core.Room(free, 50, DEVICES[tier], DEVICES)
        return core.make_room(rows, 5, room, QUOTA, [], move=tier == Tier.L2)

    # 5 new, 1 scratch and a fifth of 50. A write in flight needs its space as well.
    moving = {"a": replace(row(), charge=7, moving=True)}
    staging = {"a": replace(row(), charge=7, staging=True)}
    assert ask({}, Tier.L1, 16) == "" and ask({}, Tier.L1, 15) != ""
    assert ask(staging, Tier.L1, 23) == "" and ask(staging, Tier.L1, 22) != ""
    assert ask(moving, Tier.L2, 23) == "" and ask(moving, Tier.L2, 22) != ""
    assert ask(moving, Tier.L1, 16) == "" and ask(staging, Tier.L2, 16) == ""
