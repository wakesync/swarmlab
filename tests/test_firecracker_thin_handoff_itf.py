"""Thin handoff: independent relation, Quint traces, and the real session on fake commands."""

import json
import os
import random
import re
import shutil
import stat
import subprocess
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from swarmlab.core.firecracker_thin_handoff import (
    GUESTS,
    Handoff,
    HandoffError,
    Lifecycle,
    Model,
    advance,
    retirement,
)
from swarmlab.core.itf import replay_itf_trace
from swarmlab.core.thin_storage import ThinPressure
from swarmlab.sandbox import firecracker as fc
from swarmlab.sandbox import thin_storage as thin
from test_thin_storage import STATUS, Env, Kernel
from test_thin_storage import env as env

SPEC = Path(__file__).resolve().parents[1] / "specs/quint/firecracker_thin_handoff.qnt"
OPEN = ("fresh", "staging", "staged", "allowed", "booted")
RETIRING = ("tearing_down", "quarantined")
ABSENT = ("absent", "", False)

ACTIONS = {
    *("launch", "snapshot", "rolledBack", "unacknowledged", "stuck", "unbound", "allow"),
    *("boot", "open", "exit", "close", "abandon", "retire", "refuse", "unmap", "delete"),
    *("denied", "restart", "restartKilled"),
}

type Guest = tuple[str, int, str, bool, bool]  # phase, disk, vmm, policy, drive
type Disk = tuple[str, str, bool]  # phase, owner, mapped


@dataclass(frozen=True)
class View:
    guests: tuple[Guest, ...]
    disks: tuple[Disk, ...]
    pending: frozenset[int]
    cursor: int
    event: str

    def attached(self, i: int) -> bool:
        return any(g[1] == i and g[2] == "attached" for g in self.guests)

    def guest(self, n: int, g: Guest, event: str) -> "View":
        guests = tuple(g if k == n else old for k, old in enumerate(self.guests))
        return replace(self, guests=guests, event=event)

    def disk(self, i: int, d: Disk, event: str) -> "View":
        disks = tuple(d if k == i else old for k, old in enumerate(self.disks, 2))
        return replace(self, disks=disks, event=event)


def view(m: Model) -> View:
    by_id = {d.id: d for d in m.pool.devices}
    disks = [by_id.get(i) for i in (2, 3)]
    return View(
        tuple((g.handoff.phase, g.handoff.disk, g.vmm, g.policy, g.drive) for g in m.guests),
        tuple((d.phase, d.owner, d.mapped) if d else ABSENT for d in disks),
        m.pending,
        m.pool.next_id,
        m.event,
    )


def expected(v: View) -> Iterator[View]:
    """The fixed Quint relation, transcribed without the reducer or the pool code."""
    for n, (phase, disk, vmm, policy, drive) in enumerate(v.guests):
        name = "ab"[n]
        if phase == "fresh" and vmm == "none":
            yield v.guest(n, (phase, disk, "running", policy, drive), "launch")
        if phase == "fresh" and vmm == "running":
            yield v.guest(n, ("staging", 0, vmm, policy, drive), "denied")
        if (
            phase == "fresh"
            and vmm == "running"
            and v.cursor < 4
            and all(d[1] != name for d in v.disks)
        ):
            for event, left in (
                ("snapshot", ("active", name, True)),
                ("rolledBack", ABSENT),
                ("unacknowledged", ("tearing_down", name, False)),
                ("stuck", ("quarantined", name, True)),
                ("unbound", ("active", name, True)),
            ):
                after = replace(v.disk(v.cursor, left, event), cursor=v.cursor + 1)
                failed: Guest = ("staging", 0, vmm, policy, drive)
                staged: Guest = ("staged", v.cursor, vmm, policy, drive)
                after = after.guest(n, staged if event == "snapshot" else failed, event)
                if event == "unbound":
                    after = replace(after, pending=v.pending | {v.cursor})
                yield after
        if phase == "staged" and vmm == "running":
            yield v.guest(n, ("allowed", disk, vmm, True, drive), "allow")
        if phase == "allowed":
            yield v.guest(n, ("booted", disk, vmm, policy, True), "boot")
        if drive and vmm == "running" and v.disks[disk - 2][2]:
            yield v.guest(n, (phase, disk, "attached", policy, drive), "open")
        if vmm in ("running", "attached"):
            yield v.guest(n, (phase, disk, "dead", policy, drive), "exit")
        if phase in OPEN and vmm != "none":
            queue = v.pending | {disk} if disk else v.pending
            closed = v.guest(n, ("closed", disk, "dead", policy, drive), "close")
            yield replace(closed, pending=queue)
            unsure = v.guest(n, ("uncertain", disk, vmm, policy, drive), "abandon")
            yield replace(unsure, pending=queue)
    for i, (phase, owner, mapped) in enumerate(v.disks, 2):
        if i in v.pending:
            after = v.disk(i, ("tearing_down", owner, mapped), "retire")
            yield replace(after, pending=v.pending - {i})
        if phase in RETIRING and mapped:
            yield v.disk(i, ("quarantined", owner, True), "refuse")
            if not v.attached(i):
                yield v.disk(i, (phase, owner, False), "unmap")
        if phase in RETIRING and not mapped:
            yield v.disk(i, ABSENT, "delete")
    if any(g[2] != "none" for g in v.guests):
        for event in ("restart", "restartKilled"):
            guests = tuple(
                g
                if g[2] == "none"
                else (
                    "lost" if g[0] in OPEN else g[0],
                    g[1],
                    "dead" if event == "restartKilled" else g[2],
                    *g[3:],
                )
                for g in v.guests
            )
            disks = tuple(("tearing_down", *d[1:]) if d[0] == "active" else d for d in v.disks)
            yield View(guests, disks, frozenset(), v.cursor, event)


def check(v: View) -> None:
    bound = [g for g in v.guests if g[1]]
    for i, (phase, _, mapped) in enumerate(v.disks, 2):
        holders = [g for g in bound if g[1] == i and (g[0] in OPEN or g[2] == "attached")]
        assert len(holders) <= 1
        assert mapped or not v.attached(i)
        if phase == "active":
            assert i in v.pending or any(g[0] in OPEN for g in holders)
        assert (phase == "absent" and not v.attached(i)) or i < v.cursor
    for phase, disk, vmm, policy, drive in v.guests:
        if phase in OPEN and disk:
            assert v.disks[disk - 2][0] == "active" and v.disks[disk - 2][2]
        assert policy or not (drive or vmm == "attached")
        assert phase != "closed" or vmm in ("none", "dead")


def parity(machine: Lifecycle, m: Model) -> set[Model]:
    v = view(m)
    check(v)
    assert m.pool.get(1).refs == sum(d != ABSENT for d in v.disks)
    after = {machine.step(m, a) for a in machine.actions(m)}
    views = {view(n) for n in after}
    assert views == set(expected(v)) and len(views) == len(after)
    return after


def test_exhaustive() -> None:
    machine = Lifecycle()
    # No guard reads the event, so one representative per state suffices.
    todo = {machine.initial()}
    seen: set[Model] = set()
    while todo:
        m = todo.pop()
        seen.add(m)
        todo |= {replace(n, event="") for n in parity(machine, m)} - seen
    assert len(seen) == 37034


def simulate(out: Path, *args: str) -> tuple[int, list[Path]]:
    quint = shutil.which("quint") or shutil.which(str(Path.home() / ".npm-global/bin/quint"))
    assert quint, "Quint not installed"
    command = [quint, "run", str(SPEC), "--backend=rust", "--n-threads=1", "--seed=35"]
    command += ["--max-steps=40", f"--out-itf={out}/trace_{{seq}}.json", "--verbosity=0", *args]
    code = subprocess.run(command, capture_output=True, timeout=90).returncode
    return code, sorted(out.glob("*.json"))


def test_replay(tmp_path: Path) -> None:
    code, paths = simulate(tmp_path, "--max-samples=300", "--n-traces=300")
    assert code == 0 and len(paths) == 300
    machine = Lifecycle()
    seen: list[str] = []

    def visit(m: Model) -> None:
        parity(machine, m)
        seen.append(m.event)

    for path in paths:
        replay_itf_trace(machine, path.read_text(), visit=visit)
    assert len(seen) == 300 * 41
    assert set(seen) == {"", *ACTIONS}


def from_row(row: dict[str, Any]) -> View:
    s = row["s"]
    guests, disks = dict(s["guests"]["#map"]), [d for _, d in s["disks"]["#map"]]
    return View(
        tuple(
            (g["phase"], int(g["disk"]["#bigint"]), g["vmm"], g["policy"], g["drive"])
            for g in (guests["a"], guests["b"])
        ),
        tuple((d["phase"], d["owner"], d["mapped"]) for d in disks),
        frozenset(int(i["#bigint"]) for i in s["pending"]["#set"]),
        int(s["cursor"]["#bigint"]),
        s["event"],
    )


FAULTS = re.findall(r"action (buggy\w+)", SPEC.read_text(encoding="utf-8"))


@pytest.mark.parametrize("fault", FAULTS)
def test_fault_rejected_at_first_bad_edge(fault: str, tmp_path: Path) -> None:
    invariants = re.findall(r"val (inv_\w+)", SPEC.read_text(encoding="utf-8"))
    code, paths = simulate(
        tmp_path, "--max-samples=2000", f"--step={fault}", "--invariants", *invariants
    )
    assert code == 1 and len(paths) == 1
    text = paths[0].read_text()
    rows = [from_row(row) for row in json.loads(text)["states"]]
    with pytest.raises(AssertionError):
        check(rows[-1])
    bad = next(n for n in range(1, len(rows)) if rows[n] not in set(expected(rows[n - 1])))
    with pytest.raises(ValueError, match=rf"^step {bad}: "):
        replay_itf_trace(Lifecycle(), text)


def test_fault_list() -> None:
    assert len(FAULTS) == 9


def test_witnesses_name_their_own_event() -> None:
    """The runs at the end of the spec: no credit for an unrelated guest or disk."""
    quint = shutil.which("quint") or shutil.which(str(Path.home() / ".npm-global/bin/quint"))
    assert quint, "Quint not installed"
    result = subprocess.run(
        [quint, "test", str(SPEC), "--match=^witness", "--max-samples=1", "--seed=35"],
        capture_output=True,
        text=True,
        timeout=90,
        env=dict(os.environ, NO_COLOR="1"),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert re.search(r"^\s*4 passing", result.stdout, re.MULTILINE), result.stdout


def test_reducer_edges() -> None:
    fresh = Handoff()
    for op in ("bind", "allow", "unknown"):
        with pytest.raises(HandoffError):
            advance(fresh, op, 2)
    staging = advance(fresh, "stage")
    for op in ("stage", "bind", "allow", "boot"):
        with pytest.raises(HandoffError):
            advance(staging, op)
    assert retirement(advance(staging, "close")) is None
    assert advance(fresh, "boot") == fresh and retirement(advance(fresh, "close")) is None
    staged = advance(advance(fresh, "stage"), "bind", 2)
    assert retirement(staged) is None
    for first, second in (("close", "abandon"), ("abandon", "close")):
        closed = advance(staged, first)
        assert retirement(closed) == 2 and advance(closed, second) == closed
        with pytest.raises(HandoffError):
            advance(closed, "boot")


WORK = "/drives/work"


def interrupted_bind(h: Handoff, op: str, disk: int = 0) -> Handoff:
    if op == "bind":
        raise KeyboardInterrupt
    return advance(h, op, disk)


class OpenKernel(Kernel):
    """Refuses to remove a mapper that a VMM holds open, as dmsetup does without --force."""

    def __init__(self) -> None:
        super().__init__()
        self.open: set[int] = set()
        self.nodes: dict[Path, int] = {}
        self.removals: list[int] = []

    def __call__(self, args: list[str]) -> str:
        if args[1] == "remove":
            assert args[2:] == [args[-1]], "never forced or deferred"
            i = int(args[-1].split("-")[-1])
            left = [node for node, disk in self.nodes.items() if disk == i and node.exists()]
            assert not left, "the jail node goes before the mapper"
            self.removals.append(i)
            if i in self.open:
                self.history.append(args)
                raise OSError(16, "busy")
        return super().__call__(args)


class Host:
    """Real sessions and a real pool. Only the VMM, cgroup files and dmsetup are fake."""

    def __init__(self, env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
        old, _, image, self.node = env
        old.close()
        self.monkeypatch = monkeypatch
        self.root = image.parent
        self.image = image
        self.kernel = OpenKernel()
        self.pool = thin.DmThinPool(
            thin.ThinPoolConfig("test", self.root / "host-journal"), self.kernel, initialize=True
        )
        assert self.pool.import_base(image) == 1
        self.vms: dict[int, fc.FirecrackerInteractiveSession] = {}
        clock = Mock()
        clock.monotonic.side_effect = iter(range(10**9)).__next__
        monkeypatch.setattr(fc, "time", clock)
        self.policy = Mock()
        monkeypatch.setattr(fc.subprocess, "run", self.policy)
        monkeypatch.setattr(fc.FirecrackerInteractiveSession, "validate_thin_policy", Mock())
        monkeypatch.setattr(fc.FirecrackerInteractiveSession, "stage_readonly", Mock())
        monkeypatch.setattr(
            fc.FirecrackerInteractiveSession, "_rpc", Mock(side_effect=OSError("no guest"))
        )
        self.api = Mock()

        def api(vm: fc.FirecrackerInteractiveSession, *args: object) -> None:
            self.api(vm.vm_id, *args)

        monkeypatch.setattr(fc.FirecrackerInteractiveSession, "api", api)
        nodes, original = self.kernel.nodes, Path.lstat

        def expose(src: Path, dst: Path, uid: int, gid: int) -> None:
            # A real directory entry. Only its type and device number are fake.
            dst.touch()
            nodes[dst] = int(src.name.split("-")[-1])

        def lstat(path: Path) -> os.stat_result:
            entry = original(path)
            if path in nodes:
                return Mock(st_mode=stat.S_IFBLK | 0o600, st_rdev=os.makedev(253, nodes[path]))
            return entry

        self.node.side_effect = expose
        monkeypatch.setattr(Path, "lstat", lstat)

    def launch(self, n: int = 0) -> fc.FirecrackerInteractiveSession:
        true = Path("/bin/true")
        vm = fc.FirecrackerInteractiveSession(
            *(GUESTS[n], self.root, true, self.image, self.image, 1, 128, None),
            jailer=true,
            jailer_uid=9876,
            jailer_gid=9876,
            cgroup_root=self.root / "cg",
        )
        vm.run_dir.mkdir(parents=True, exist_ok=True)
        assert vm.cgroup_dir
        vm.cgroup_dir.mkdir(parents=True, exist_ok=True)
        self.populate(vm, True)
        vm._vmm_pid = 42
        self.vms[n] = vm
        return vm

    def populate(self, vm: fc.FirecrackerInteractiveSession, alive: bool) -> None:
        # No cgroup.kill file here, so killing a populated cgroup fails.
        assert vm.cgroup_dir
        (vm.cgroup_dir / "cgroup.events").write_text(f"populated {int(alive)}\n")
        (vm.cgroup_dir / "cgroup.procs").write_text("42\n" if alive else "")

    def gone(self, vm: fc.FirecrackerInteractiveSession) -> None:
        assert vm.cgroup_dir
        shutil.rmtree(vm.cgroup_dir, ignore_errors=True)
        self.kernel.open.discard(vm._thin.disk)

    def reopen(self) -> None:
        self.pool.close()
        self.pool = thin.DmThinPool(self.pool.config, self.kernel)

    def stage(self, n: int, fault: str = "") -> None:
        vm = self.vms[n]
        self.kernel.fail = {"rolledBack": "create", "unacknowledged": "message"}.get(fault, "")
        staged = self.node.side_effect
        if fault == "stuck":
            self.node.side_effect, self.kernel.busy = OSError("node"), True
        if fault == "denied":
            self.kernel.status = STATUS.replace("2/100", "85/100")
        try:
            if fault == "unbound":
                with self.monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
                    patch.setattr(fc, "advance", interrupted_bind)
                    vm.stage_work_disk_thin(self.pool, 1)
            elif fault:
                with pytest.raises(ThinPressure if fault == "denied" else OSError):
                    vm.stage_work_disk_thin(self.pool, 1)
            else:
                assert vm.stage_work_disk_thin(self.pool, 1) == vm.run_dir / "work.ext4"
        finally:
            self.node.side_effect, self.kernel.fail, self.kernel.busy = staged, "", False
            self.kernel.status = STATUS

    def allow(self, n: int) -> None:
        vm = self.vms[n]
        vm.allow_thin_disk(vm.run_dir / "work.ext4")
        command = [str(fc.THIN_POLICY), str(vm.cgroup_dir), "253", str(vm._thin.disk)]
        assert self.policy.call_args.args[0] == command

    def open(self, n: int) -> int:
        """What the VMM does with its last drive request: resolve the path inside its jail."""
        vm = self.vms[n]
        drives = [c.args for c in self.api.call_args_list if c.args[:3:2] == (GUESTS[n], WORK)]
        entry = (vm.run_dir / drives[-1][3]["path_on_host"]).lstat()
        assert stat.S_ISBLK(entry.st_mode)
        device = [str(os.major(entry.st_rdev)), str(os.minor(entry.st_rdev))]
        grants = [c.args[0][1:] for c in self.policy.call_args_list]
        assert [str(vm.cgroup_dir), *device] in grants, "denied by the device policy"
        self.kernel.open.add(os.minor(entry.st_rdev))
        return os.minor(entry.st_rdev)


@pytest.fixture
def host(env: Env, monkeypatch: pytest.MonkeyPatch) -> Iterator[Host]:
    h = Host(env, monkeypatch)
    yield h
    h.pool.close()


WEIGHTS = {
    **{"restart": 1, "restartKilled": 1, "exit": 1, "close": 2, "abandon": 2, "sweep": 3},
    **{"snapshot": 20, "allow": 20, "boot": 20, "open": 20, "launch": 6},
    **dict.fromkeys(("rolledBack", "unacknowledged", "stuck", "unbound", "denied"), 4),
}

WALKS = 100

type Step = tuple[str, int]


def plan(seed: int) -> Iterator[tuple[Step, list[Step], Model]]:
    """A weighted walk through the model: host step, the model steps it covers, new state."""
    rng = random.Random(seed)
    machine = Lifecycle()
    m = machine.initial()
    unacknowledged: set[int] = set()
    for _ in range(16):
        choices = [a for a in machine.actions(m) if a[0] not in ("retire", "refuse", "unmap")]
        choices = [a for a in choices if a[0] != "delete"]
        if m.pending or any(d.phase in RETIRING for d in m.pool.devices):
            choices.append(("sweep", 0))
        if all(op.startswith("restart") for op, _ in choices):
            return  # Both guests are finished, more restarts show nothing new.
        step = rng.choices(choices, [WEIGHTS.get(op, 1) for op, _ in choices])[0]
        if step[0] == "unacknowledged":
            unacknowledged.add(m.pool.next_id)
        done = [step] if step[0] != "sweep" else []
        for action in done:
            m = machine.step(m, action)
        if step[0] in ("sweep", "restart", "restartKilled"):
            # One full maintenance pass. An unacknowledged create stays for the operator.
            for i in sorted(m.pending):
                m = machine.step(m, ("retire", i))
                done.append(("retire", i))
            for d in m.pool.devices:
                if d.phase in RETIRING and d.id not in unacknowledged:
                    for op in ("refuse",) if view(m).attached(d.id) else ("unmap", "delete"):
                        m = machine.step(m, (op, d.id))
                        done.append((op, d.id))
        yield step, done, m


def test_walks_reach_every_action() -> None:
    counts = Counter(op for seed in range(WALKS) for _, done, _ in plan(seed) for op, _ in done)
    print(dict(counts))
    assert set(counts) == ACTIONS
    assert min(counts.values()) >= 10
    assert min(counts[op] for op in ("snapshot", "allow", "boot", "open", "abandon")) >= 30


@pytest.mark.parametrize("seed", range(WALKS))
def test_session_and_pool_follow_the_model(host: Host, seed: int) -> None:
    for (op, n), _, m in plan(seed):
        vm = host.vms.get(n)
        match op:
            case "sweep":
                host.pool.sweep()
            case "restart" | "restartKilled":
                if op == "restartKilled":
                    host.kernel.open.clear()
                host.vms.clear()
                host.reopen()
            case "launch":
                host.launch(n)
            case "open":
                assert host.open(n) == m.guests[n].handoff.disk
            case "snapshot":
                host.stage(n)
            case "rolledBack" | "unacknowledged" | "stuck" | "unbound" | "denied":
                host.stage(n, op)
            case "exit":
                host.kernel.open.discard(m.guests[n].handoff.disk)
                if vm is not None:
                    host.populate(vm, False)
            case "allow":
                host.allow(n)
            case "boot":
                assert vm is not None
                vm.boot()
            case _:
                assert vm is not None
                if op == "close":
                    host.gone(vm)
                vm.close()
                assert vm.teardown_clean == (op == "close")
        assert host.pool.state == m.pool and host.pool._pending == m.pending
        attached = {g.handoff.disk for g in m.guests if g.vmm == "attached"}
        assert host.kernel.open == attached
        for k, session in host.vms.items():
            assert session._thin == m.guests[k].handoff
            refuse_disabled(host, session)


def refuse_disabled(host: Host, vm: fc.FirecrackerInteractiveSession) -> None:
    before = (host.pool.state, len(host.kernel.history), host.api.call_count)
    calls, handoff = host.policy.call_count, vm._thin
    if handoff.phase != "fresh":
        with pytest.raises(RuntimeError):
            vm.stage_work_disk_thin(host.pool, 1)
    if handoff.phase != "staged":
        with pytest.raises(HandoffError):
            vm.allow_thin_disk(vm.run_dir / "work.ext4")
    for other in host.kernel.nodes:
        if other != vm.run_dir / "work.ext4":
            with pytest.raises(RuntimeError):
                vm.allow_thin_disk(other)
    if handoff.phase not in ("fresh", "allowed"):
        with pytest.raises(HandoffError):
            vm.boot()
    assert before == (host.pool.state, len(host.kernel.history), host.api.call_count)
    assert calls == host.policy.call_count and vm._thin == handoff


@pytest.mark.parametrize("fault", ["denied", "rolledBack", "unacknowledged", "stuck", "unbound"])
def test_failed_stage_can_only_close(host: Host, fault: str) -> None:
    vm = host.launch()
    enqueue = Mock(wraps=host.pool.enqueue_retirement)
    host.pool.enqueue_retirement = enqueue
    host.stage(0, fault)
    assert vm._thin == Handoff("staging") and vm._thin_pool is None
    with pytest.raises(HandoffError, match="boot refused while staging"):
        vm.boot()
    refuse_disabled(host, vm)
    host.api.assert_not_called()
    host.policy.assert_not_called()
    vm.close()
    vm.close()
    assert vm._thin == Handoff("uncertain")
    assert [c.args for c in enqueue.call_args_list] == ([(2,)] if fault == "unbound" else [])
    host.pool.sweep()
    host.pool.sweep()
    left = [d.id for d in host.pool.state.devices if d.parent]
    assert left == ([2] if fault == "unacknowledged" else [])
    deleted = [args for args in host.kernel.history if args[-1] == "delete 2"]
    assert len(deleted) == (fault in ("rolledBack", "stuck", "unbound"))
    # A new session starts over, with a fresh ID unless none was spent.
    host.launch(1)
    host.stage(1)
    assert host.vms[1]._thin.disk == (2 if fault == "denied" else 3)


def test_failed_policy_blocks_boot(host: Host) -> None:
    vm = host.launch()
    host.stage(0)
    host.policy.side_effect = subprocess.CalledProcessError(1, "policy")
    with pytest.raises(subprocess.CalledProcessError):
        host.allow(0)
    with pytest.raises(HandoffError, match="boot refused while staged"):
        vm.boot()
    host.api.assert_not_called()
    vm.close()
    assert host.pool._pending == {2}


def test_failed_kill_queues_but_never_frees_an_open_device(host: Host) -> None:
    vm = host.launch()
    host.stage(0)
    host.allow(0)
    vm.boot()
    assert host.open(0) == 2
    enqueue = Mock(wraps=host.pool.enqueue_retirement)
    host.pool.enqueue_retirement = enqueue
    vm.close()
    vm.close()
    enqueue.assert_called_once_with(2)
    assert vm._thin == Handoff("uncertain", 2) and not vm.teardown_clean and vm.jail_dir.exists()
    for _ in range(2):
        assert host.pool.sweep() == ()
        assert 2 in host.kernel.ids and "swl-test-2" in host.kernel.maps
    # Restart loses the session. The survivor keeps its ID, the next guest gets another one.
    host.reopen()
    assert host.pool.state.get(2).phase == "quarantined" and "swl-test-2" in host.kernel.maps
    host.launch(1)
    host.stage(1)
    assert host.vms[1]._thin.disk == 3
    host.kernel.open.clear()
    assert host.pool.sweep() == (2,) and host.kernel.ids == {1, 3}


def test_two_sessions_never_share_a_device(host: Host) -> None:
    a, b = host.launch(0), host.launch(1)
    host.stage(0)
    host.stage(1)
    assert (a._thin.disk, b._thin.disk) == (2, 3)
    for vm, other in ((a, b), (b, a)):
        for path in (other.run_dir / "work.ext4", vm.run_dir / "other.ext4", Path("work.ext4")):
            with pytest.raises(RuntimeError, match="limited to this session"):
                vm.allow_thin_disk(path)
        assert vm._thin.phase == "staged"
    host.policy.assert_not_called()
    host.allow(0)
    host.allow(1)
    assert [c.args[0][1:] for c in host.policy.call_args_list] == [
        [str(a.cgroup_dir), "253", "2"],
        [str(b.cgroup_dir), "253", "3"],
    ]
    b.boot()
    a.boot()
    requests = [c.args for c in host.api.call_args_list if c.args[2] == WORK]
    assert [(r[0], r[1], r[3]["path_on_host"]) for r in requests] == [
        ("b", "PUT", "work.ext4"),
        ("a", "PUT", "work.ext4"),
    ]
    assert (host.open(0), host.open(1)) == (2, 3)
    host.gone(b)
    a.close()
    b.close()
    assert not a.teardown_clean and b.teardown_clean
    assert host.pool.sweep() == (3,) and host.kernel.ids == {1, 2}


def test_jail_node_is_unlinked_before_the_mapper_goes(host: Host) -> None:
    vm = host.launch()
    host.stage(0)
    host.allow(0)
    vm.boot()
    vm.close()
    node = vm.run_dir / "work.ext4"
    assert not vm.teardown_clean and node.exists() and host.kernel.removals == [1]
    # The VMM lives but has not opened the device: OpenKernel checks the order.
    assert host.pool.sweep() == (2,)
    assert host.kernel.removals == [1, 2] and not node.exists()
    with pytest.raises(FileNotFoundError):
        host.open(0)


@pytest.mark.parametrize("error", [RuntimeError("late"), KeyboardInterrupt()])
@pytest.mark.parametrize("where", ["bind", "publication"])
def test_failure_after_the_snapshot_queues_it(
    host: Host, monkeypatch: pytest.MonkeyPatch, where: str, error: BaseException
) -> None:
    vm = host.launch()

    def bind(h: Handoff, op: str, disk: int = 0) -> Handoff:
        if op == "bind":
            raise error
        return advance(h, op, disk)

    def publish(session: object, name: str, value: object) -> None:
        if name == "_thin" and isinstance(value, Handoff) and value.phase == "staged":
            raise error
        object.__setattr__(session, name, value)

    with monkeypatch.context() as patch:
        if where == "bind":
            patch.setattr(fc, "advance", bind)
        else:
            patch.setattr(fc.FirecrackerInteractiveSession, "__setattr__", publish)
        with pytest.raises(type(error)):
            vm.stage_work_disk_thin(host.pool, 1)
    assert host.pool.state.get(2).phase == "active" and host.pool._pending == {2}
    host.gone(vm)
    vm.close()
    assert host.pool._pending == {2}
    assert host.pool.sweep() == (2,) and host.kernel.ids == {1}


def test_restart_before_the_queue_is_swept(host: Host) -> None:
    vm = host.launch()
    host.stage(0)
    vm.close()
    assert host.pool._pending == {2} and host.pool.state.get(2).phase == "active"
    host.reopen()
    assert host.kernel.ids == {1} and host.pool.state.next_id == 3


@pytest.mark.parametrize("error", [RuntimeError("kill"), KeyboardInterrupt()])
def test_exception_inside_close_still_queues(
    host: Host, monkeypatch: pytest.MonkeyPatch, error: BaseException
) -> None:
    vm = host.launch()
    host.stage(0)
    closed = Mock()
    vm._on_close = closed
    monkeypatch.setattr(vm, "_kill_vmm", Mock(side_effect=error))
    with pytest.raises(type(error)):
        vm.close()
    vm.close()
    assert vm._thin == Handoff("uncertain", 2) and host.pool._pending == {2}
    closed.assert_called_once_with(False)


def test_bridge_failure_still_queues(host: Host) -> None:
    vm = host.launch()
    host.stage(0)
    bridge = Mock()
    bridge.close.side_effect = RuntimeError("bridge")
    vm._bridge = bridge
    host.gone(vm)
    with pytest.raises(RuntimeError, match="bridge"):
        vm.close()
    assert vm._thin == Handoff("closed", 2) and host.pool._pending == {2}


def test_session_without_thin_disk_boots_and_closes(host: Host) -> None:
    vm = host.launch()
    vm.boot()
    assert host.api.call_args.args[2] == "/actions" and vm._thin == Handoff()
    vm.close()
    assert not host.pool._pending
