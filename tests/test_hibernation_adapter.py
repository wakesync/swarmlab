"""Offline protocol tests, including the real session snapshot load request."""

import hashlib
import json
import os
import shutil
import socket
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from swarmlab.cluster.hibernation import GuestAdapter, GuestReadiness
from swarmlab.sandbox import firecracker as fc
from swarmlab.sandbox import hibernation_adapter as h
from swarmlab.sandbox.firecracker import FirecrackerInteractiveSession as VM

ROOT = Path(__file__).resolve().parents[1]


class Rig:
    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch):
        self.root = root
        self.monkeypatch = monkeypatch
        self.policy = h.Admission(True, True, False, False, False)
        self.fail = ""
        self.clock = time.time_ns() // 1000000 - 60000
        self.calls: list[str] = []
        self.release = Mock()
        self.ioctl = Mock()
        monkeypatch.setattr(h, "reseed_guest_crng_ioctl", self.ioctl)
        self.api = Mock(side_effect=self.request)
        self.empty = True
        self.path = root / "art" / "firecracker-bin"
        self.path.parent.mkdir()
        self.path.write_bytes(b"build")
        self.path.chmod(0o755)
        digest = hashlib.sha256(b"build").hexdigest()
        self.manifest = h.Manifest(digest, digest, digest, "v1", "agent1", "a" * 64)
        self.vm = self.make("vm-1234")
        self.vm.run_dir.mkdir(parents=True)
        self.vm.run_dir.chmod(0o755)
        self.vm.jail_dir.chmod(0o700)
        self.vm.jail_dir.parent.chmod(0o755)
        (self.vm.run_dir / "work.ext4").write_bytes(bytes(1 << 20))
        self.target = self.make("vm-5678")
        self.allocate = Mock(side_effect=self.unlaunched)
        self.adapter: GuestAdapter[VM] = h.FirecrackerHibernationAdapter(
            self.manifest, lambda _: self.policy, self.allocate, GuestReadiness
        )
        monkeypatch.setattr(h, "is_memory_backed_fs", Mock(return_value=True))
        monkeypatch.setattr(h, "reclaim_vm", self.reclaim)

    def unlaunched(self, _: VM) -> VM:
        return self.target

    def make(self, name: str) -> VM:
        vm = VM(
            name,
            self.root,
            self.path,
            self.path,
            self.path,
            1,
            1,
            None,
            work_mib=1,
            snapshot_memory=True,
            jailer=self.path,
            jailer_uid=os.geteuid() + 1,
            jailer_gid=os.getegid() + 1,
            cgroup_root=self.root / "cg",
            on_close=self.release,
            artifact_digest="build",
        )
        vm.jailer_uid = os.geteuid() if name == "vm-1234" else os.geteuid() + 1
        vm.jailer_gid = os.getegid()
        if name == "vm-1234":
            assert vm.cgroup_dir
            vm.cgroup_dir.mkdir(parents=True)
            (vm.cgroup_dir / "cgroup.events").write_text("populated 1")

        def launch() -> None:
            vm.jailer_uid = os.geteuid()
            vm.run_dir.mkdir(mode=0o755)

        self.monkeypatch.setattr(vm, "launch", launch)
        self.monkeypatch.setattr(vm, "stage_readonly", Mock())
        self.monkeypatch.setattr(vm, "api", self.api)
        self.monkeypatch.setattr(vm, "_exchange", self.exchange)
        return vm

    def reclaim(self, *args: Any, **kwargs: Any) -> bool:
        cg = self.vm.cgroup_dir
        assert cg
        if not self.empty:
            return False
        (cg / "cgroup.events").unlink()
        cg.rmdir()
        return True

    def request(self, method: str, path: str, body: dict[str, Any]) -> None:
        if self.fail == path:
            raise TimeoutError
        if path == "/snapshot/create":
            assert method == "PUT" and body["snapshot_type"] == "Full"
            (self.vm.run_dir / body["mem_file_path"]).write_bytes(bytes(1 << 20))
            (self.vm.run_dir / body["snapshot_path"]).write_bytes(b"state")
        if path == "/snapshot/load":
            assert method == "PUT" and body["resume_vm"] is False
            assert (self.target.run_dir / "vmstate").read_bytes() == b"state"

    def exchange(self, req: dict[str, Any], timeout: float, *, control: bool) -> bytes:
        action = req["action"]
        self.calls.append(action)
        assert control == (action != "bridge_probe")
        if action == self.fail:
            raise TimeoutError(req)
        reply: dict[str, Any] = {"nonce": req["nonce"], "ok": True}
        if action in ("hold_barrier", "idle_barrier"):
            reply.update(drained=True, synced=self.fail != "sync", bridge_closed=True)
        elif action == "set_clock":
            if self.fail != "clock":
                self.clock = req["unix_ms"]
            reply.update(privileged=True)
        elif action == "barrier_clock":
            reply.update(unix_ms=self.clock)
        elif action == "reseed_crng":
            assert len(bytes.fromhex(req["seed_hex"])) >= 32
            reply = h.privileged_guest_reseed(req)
            if self.fail == "write":
                reply["ioctl"] = "write"
            if self.fail == "nonce":
                reply["nonce"] = "wrong"
        elif action == "bridge_probe":
            reply.update(
                fresh_bridge=self.fail != "old", guest_uid=0 if self.fail == "root" else 1000
            )
        elif action == "rebind":
            reply.update(old_closed=self.fail != "stale", fresh_bridge=True)
        else:
            reply.update(fresh_bridge=True)
        return json.dumps(reply).encode()

    def capture(self) -> h.Image:
        a = self.adapter
        assert a.idle_barrier(self.vm)
        a.pause(self.vm)
        return a.seal(self.vm, 1)

    def restore(self) -> VM:
        image = self.capture()
        assert self.adapter.teardown(self.vm)
        vm = self.adapter.new_jail(self.vm)
        self.adapter.load_paused(vm, image)
        return vm


@pytest.fixture
def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Rig:
    root = tmp_path / "base"
    root.mkdir(mode=0o700)
    return Rig(root, monkeypatch)


def test_full(rig: Rig) -> None:
    vm = rig.restore()
    assert vm.guest_fenced
    assert rig.adapter.resume_ready(vm) == GuestReadiness(True, True, True)
    assert not vm.guest_fenced
    assert rig.calls == [
        "idle_barrier",
        "hold_barrier",
        "set_clock",
        "barrier_clock",
        "reseed_crng",
        "rebind",
        "bridge_probe",
    ]
    assert [c.args[1] for c in rig.api.call_args_list] == [
        "/vm",
        "/snapshot/create",
        "/snapshot/load",
        "/vm",
    ]


@pytest.mark.parametrize(
    "flag", ["networked", "ticketed", "witness", "idle", "interactive_cpu", "thin", "helper"]
)
def test_refuse(rig: Rig, flag: str) -> None:
    if flag == "thin":
        rig.vm.thin_work = True
    elif flag == "helper":
        rig.adapter = h.FirecrackerHibernationAdapter(
            replace(rig.manifest, privileged_reseed_helper=None),
            lambda _: rig.policy,
            lambda _: rig.target,
            GuestReadiness,
        )
    else:
        rig.policy = replace(rig.policy, **{flag: not getattr(rig.policy, flag)})
    assert not rig.adapter.idle_barrier(rig.vm)
    assert not rig.calls


@pytest.mark.parametrize(
    "fault",
    [
        "set_clock",
        "old",
        "root",
        "clock",
        "nonce",
        "write",
        "stale",
        "bridge_probe",
        "reseed_crng",
        "short",
    ],
)
def test_readiness(rig: Rig, fault: str, caplog: pytest.LogCaptureFixture) -> None:
    vm = rig.restore()
    rig.fail = fault

    def random_bytes(n: int) -> bytes:
        return b"X" * (31 if n == 64 and fault == "short" else n)

    rig.monkeypatch.setattr(os, "urandom", random_bytes)
    assert rig.adapter.resume_ready(vm) == GuestReadiness(False, False, False)
    assert vm.guest_fenced and "58" * 32 not in caplog.text


@pytest.mark.parametrize(
    "key",
    ["vsock", "kernel", "rootfs", "firecracker", "privileged_reseed_helper", "epoch", "disk_epoch"],
)
def test_drift(rig: Rig, key: str) -> None:
    img = rig.capture()
    assert rig.adapter.teardown(rig.vm)
    vm = rig.adapter.new_jail(rig.vm)
    if "epoch" in key:
        img = replace(img, **{key: 2})
    else:
        img = replace(img, layout=img.layout.replace(key, "../drift"))
    with pytest.raises(RuntimeError):
        rig.adapter.load_paused(vm, img)
    assert not vm.run_dir.exists()


@pytest.mark.parametrize("fault", ["sync", "idle_barrier"])
def test_barrier(rig: Rig, fault: str) -> None:
    rig.fail = fault
    assert not rig.adapter.idle_barrier(rig.vm)
    rig.api.assert_not_called()


def test_rollback(rig: Rig) -> None:
    rig.capture()
    rig.adapter.resume(rig.vm)
    rig.api.assert_called_with("PATCH", "/vm", {"state": "Resumed"})
    assert rig.adapter.idle_barrier(rig.vm)
    rig.adapter.pause(rig.vm)
    with pytest.raises(RuntimeError):
        rig.adapter.seal(rig.vm, 1)


@pytest.mark.parametrize("fault", ["/vm", "rejected", "rebind", "bridge_probe"])
def test_failed_rollback_refuses_wake(rig: Rig, fault: str) -> None:
    rig.capture()
    error: type[Exception] = TimeoutError
    if fault == "rejected":
        rig.api.side_effect = error = fc.FirecrackerAPIError
    rig.fail = fault
    with pytest.raises(error):
        rig.adapter.resume(rig.vm)
    rig.api.assert_called_with("PATCH", "/vm", {"state": "Resumed"})
    assert rig.adapter.teardown(rig.vm) and rig.vm.teardown_clean
    with pytest.raises(RuntimeError, match="unsafe hibernation transition"):
        rig.adapter.new_jail(rig.vm)
    rig.allocate.assert_not_called()


@pytest.mark.parametrize("attr,value", [("thin_work", True), ("vcpus", 2)])
def test_refused_rollback_keeps_wake(rig: Rig, attr: str, value: object) -> None:
    image = rig.capture()
    before = getattr(rig.vm, attr)
    setattr(rig.vm, attr, value)
    rig.api.reset_mock()
    with pytest.raises(RuntimeError, match="unsafe hibernation transition"):
        rig.adapter.resume(rig.vm)
    rig.api.assert_not_called()
    setattr(rig.vm, attr, before)
    assert rig.adapter.teardown(rig.vm)
    vm = rig.adapter.new_jail(rig.vm)
    rig.adapter.load_paused(vm, image)
    assert rig.adapter.resume_ready(vm) == GuestReadiness(True, True, True)


def test_uncertain(rig: Rig) -> None:
    rig.fail = "/snapshot/create"
    with pytest.raises(TimeoutError):
        rig.capture()
    with pytest.raises(RuntimeError):
        rig.adapter.resume(rig.vm)
    assert [p.name for p in rig.vm.run_dir.iterdir()] == ["work.ext4"]


def test_reclaim_fences_seal(rig: Rig) -> None:
    a = rig.adapter
    assert a.idle_barrier(rig.vm)
    a.pause(rig.vm)
    rig.empty = False
    assert not a.teardown(rig.vm)
    rig.release.assert_not_called()
    with pytest.raises(RuntimeError):
        a.seal(rig.vm, 1)
    rig.empty = True
    assert a.teardown(rig.vm) and a.teardown(rig.vm)
    rig.release.assert_called_once_with(True)


def test_pending_and_intervening_command(rig: Rig) -> None:
    vm = rig.vm
    with ThreadPoolExecutor(1) as pool, vm.guest_lock:
        assert not pool.submit(rig.adapter.idle_barrier, vm).result(timeout=2)
    assert rig.adapter.idle_barrier(vm)
    vm._rpc({"action": "bridge_probe", "nonce": "n"}, 1)
    with pytest.raises(RuntimeError):
        rig.adapter.pause(vm)
    rig.api.assert_not_called()


def test_lost_cgroup_retains_pins(rig: Rig) -> None:
    cg = rig.vm.cgroup_dir
    assert cg
    (cg / "cgroup.events").unlink()
    cg.rmdir()
    reclaim = Mock(return_value=True)
    rig.monkeypatch.setattr(h, "reclaim_vm", reclaim)
    assert not rig.adapter.teardown(rig.vm)
    reclaim.assert_not_called()
    cg.mkdir()
    (cg / "cgroup.events").write_text("populated 0")
    assert not rig.adapter.teardown(rig.vm)
    assert reclaim.call_args.kwargs["require_observed_empty"] is True
    rig.release.assert_not_called()


def test_no_second_wake(rig: Rig) -> None:
    target = rig.restore()
    rig.target = rig.make("vm-9012")
    with pytest.raises(RuntimeError):
        rig.adapter.new_jail(rig.vm)
    rig.fail = "/vm"
    assert rig.adapter.resume_ready(target) == GuestReadiness(False, False, False)
    cg = target.cgroup_dir
    assert cg
    cg.mkdir()
    (cg / "cgroup.events").write_text("populated 0")
    source, rig.vm = rig.vm, target
    assert rig.adapter.teardown(target)
    with pytest.raises(RuntimeError):
        rig.adapter.new_jail(source)


def test_ioctl_required(rig: Rig) -> None:
    vm = rig.restore()
    rig.ioctl.side_effect = PermissionError
    assert rig.adapter.resume_ready(vm) == GuestReadiness(False, False, False)
    assert rig.calls[-1] == "reseed_crng"
    rig.ioctl.assert_called_once()


def quint_traces(out: Path, *args: str) -> list[list[dict[str, Any]]]:
    """Simulate the adapter spec with a fixed seed and return the states of each trace."""
    quint = shutil.which("quint") or shutil.which(str(Path.home() / ".npm-global/bin/quint"))
    assert quint, "Quint not installed"
    subprocess.run(
        [
            quint,
            "run",
            "specs/quint/firecracker_hibernation_adapter.qnt",
            "--backend=rust",
            "--n-threads=1",
            "--seed=35",
            f"--out-itf={out}/{{seq}}.itf.json",
            "--verbosity=0",
            *args,
        ],
        cwd=ROOT,
        check=True,
        timeout=90,
    )
    traces = [
        [row["s"] for row in json.loads(path.read_text())["states"]]
        for path in sorted(out.glob("*.itf.json"))
    ]
    for state in (state for trace in traces for state in trace):
        state.update(proofs=set(state["proofs"]["#set"]), wakes=int(state["wakes"]["#bigint"]))
    return traces


def wake_trace(out: Path) -> list[dict[str, Any]]:
    (states,) = quint_traces(out, "--step=wake", "--max-steps=14", "--max-samples=1")
    return states


def test_itf_restore(rig: Rig, tmp_path: Path) -> None:
    states = wake_trace(tmp_path)
    assert [row["phase"] for row in states] == [
        "active",
        "hold",
        "paused",
        "sealed",
        "empty",
        "removed",
        "asleep",
        "new",
        "loaded",
        "set_clock",
        "readback",
        "reseed",
        "rebind",
        "probe",
        "ready",
    ]
    a, v = rig.adapter, rig.vm
    assert a.idle_barrier(v)
    a.pause(v)
    assert v.guest_fenced == states[2]["fenced"]
    image = a.seal(v, 1)
    assert a.teardown(v) == states[6]["released"]
    vm = a.new_jail(v)
    a.load_paused(vm, image)
    assert vm.guest_fenced == states[8]["fenced"]
    assert a.resume_ready(vm) == GuestReadiness(True, True, True)
    aliases = {"barrier_clock": "readback", "reseed_crng": "reseed", "bridge_probe": "probe"}
    assert [aliases.get(x, x) for x in rig.calls[2:]] == [row["phase"] for row in states[9:14]]
    assert not vm.guest_fenced and states[-1]["ready"]


# The adapter call that takes each model edge. Edges inside a call are recorded by Replay.
CALLS = {
    ("active", "active"): "send",
    ("active", "hold"): "pause",
    ("paused", "sealed"): "seal",
    ("paused", "quarantine"): "seal",
    ("paused", "rollback"): "resume",
    ("sealed", "rollback"): "resume",
    ("sealed", "empty"): "teardown",
    ("quarantine", "empty"): "teardown",
    ("loaded", "empty"): "teardown",
    ("new", "asleep"): "teardown",
    ("dead", "dead"): "teardown",
    ("asleep", "new"): "new_jail",
    ("new", "loaded"): "load_paused",
    ("loaded", "set_clock"): "resume_ready",
    ("loaded", "quarantine"): "resume_ready",
}
# The phase that a guest reply proves, by the phase before it.
PROOFS = {
    ("loaded", "set_clock"): "set_clock",
    ("set_clock", "barrier_clock"): "readback",
    ("readback", "reseed_crng"): "reseed",
    ("reseed", "rebind"): "rebind",
    ("rebind", "bridge_probe"): "probe",
    ("rollback", "rebind"): "rollbackBind",
    ("rollbackBind", "bridge_probe"): "rollbackProbe",
}
# The request that times out when the model goes from this phase to quarantine.
FAULTS = {
    "hold": "hold_barrier",
    "paused": "/snapshot/create",
    "rollback": "/vm",
    "rollbackBind": "bridge_probe",
    "loaded": "/vm",
    "set_clock": "barrier_clock",
    "readback": "reseed_crng",
    "reseed": "rebind",
    "rebind": "bridge_probe",
}
INNER = {"hold", "rollback", *PROOFS.values()}


class Replay(Rig):
    """Drive the real adapter along a Quint trace and record a full state at each edge."""

    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch):
        super().__init__(root, monkeypatch)
        self.release.side_effect = self.released_lease
        self.source: VM = self.vm
        self.image: h.Image | None = None
        self.epoch = 0
        self.rows: list[dict[str, Any]] = []
        self.proofs: set[str] = set()
        self.wakes = 0
        self.spawned = True
        self.traffic = self.drained = self.released = self.committed = False
        self.ready = self.rolled = self.uncertain = False

    @property
    def phase(self) -> str:
        return self.rows[-1]["phase"]

    def send(self) -> None:
        self.vm._rpc({"action": "bridge_probe", "nonce": "n"}, 1)

    def refuse_wake(self) -> None:
        # An unused handle: the refusal must not come from the allocator result.
        used, self.target = self.target, self.make("vm-unused")
        with pytest.raises(RuntimeError):
            self.adapter.new_jail(self.source)
        self.target = used

    def record(self, phase: str) -> None:
        vm, cg = self.vm, self.vm.cgroup_dir
        assert cg
        if vm.guest_fenced:
            with pytest.raises(fc.GuestTransportError):
                self.send()
        if self.wakes or phase == "dead":
            self.refuse_wake()
        self.rows.append(
            {
                "phase": phase,
                "fenced": vm.guest_fenced,
                "traffic": self.traffic,
                "ready": self.ready,
                "proofs": set(self.proofs),
                "spawned": self.spawned,
                "empty": self.drained,
                "removed": self.spawned and not cg.exists() and not vm.jail_dir.exists(),
                "released": self.released,
                "wakes": self.wakes,
                "uncertain": self.uncertain,
                "committed": self.committed,
                "rolled": self.rolled,
            }
        )

    def exchange(self, req: dict[str, Any], timeout: float, *, control: bool) -> bytes:
        if req["action"] == "hold_barrier":
            self.traffic = False
            self.record("hold")
            return super().exchange(req, timeout, control=control)
        reply = super().exchange(req, timeout, control=control)
        if self.vm.guest_fenced:
            proof = PROOFS[self.phase, req["action"]]
            self.proofs.add(proof)
            self.record(proof)
        return reply

    def request(self, method: str, path: str, body: dict[str, Any]) -> None:
        if body == {"state": "Resumed"} and self.phase != "loaded":
            self.record("rollback")
        super().request(method, path, body)
        if body == {"state": "Paused"}:
            self.record("paused")

    def reclaim(self, *args: Any, **kwargs: Any) -> bool:
        assert kwargs["require_observed_empty"] is True and super().reclaim(*args, **kwargs)
        self.drained = True
        self.record("empty")
        return True

    def released_lease(self, clean: bool) -> None:
        assert clean
        if self.spawned:
            self.record("removed")
        self.released = self.committed = True
        self.wakes = 0

    def call(self, name: str) -> None:
        a, vm = self.adapter, self.vm
        match name:
            case "send":
                self.send()
                self.traffic = True
                self.record("active")
            case "pause":
                assert a.idle_barrier(vm)
                a.pause(vm)
            case "seal":
                self.epoch += 1
                self.image = a.seal(vm, self.epoch)
                self.record("sealed")
            case "resume":
                a.resume(vm)
                self.rolled = True
                self.record("active")
            case "teardown":
                assert a.teardown(vm)
                self.record("dead" if self.uncertain else "asleep")
            case "new_jail":
                self.target = self.make(f"vm-{len(self.rows):04}")
                self.vm = a.new_jail(self.source)
                self.wakes += 1
                self.spawned = self.drained = self.released = False
                self.record("new")
            case "load_paused":
                assert self.image and vm.cgroup_dir
                a.load_paused(vm, self.image)
                vm.cgroup_dir.mkdir()
                (vm.cgroup_dir / "cgroup.events").write_text("populated 1")
                self.spawned = True
                self.record("loaded")
            case _:
                assert name == "resume_ready"
                ready = a.resume_ready(vm)
                if ready != GuestReadiness(True, True, True):
                    assert ready == GuestReadiness(False, False, False)
                    raise TimeoutError
                self.ready = True
                self.record("ready")

    def run(self, states: list[dict[str, Any]]) -> None:
        phases = [state["phase"] for state in states]
        self.record("active")
        while len(self.rows) < len(states):
            n = end = len(self.rows)
            while end < len(states) and phases[end] in INNER:
                end += 1
            name = CALLS[self.phase, phases[n]]
            if phases[end : end + 1] == ["quarantine"]:
                self.fail = FAULTS[phases[end - 1]]
                with pytest.raises(TimeoutError):
                    self.call(name)
                self.fail = ""
                self.uncertain = True
                with pytest.raises(RuntimeError):
                    self.adapter.resume(self.vm)
                self.record("quarantine")
            else:
                self.call(name)
            # A trace may stop inside a call.
            assert self.rows[: len(states)] == states[: len(self.rows)]
        assert self.rows[: len(states)] == states


# Every phase change the fixed seed reaches: all of the full step except probe>quarantine and
# ready>ready. Those two have no mapping above, so a trace with one of them fails.
EDGES = """
active>active active>hold hold>paused hold>quarantine paused>sealed paused>rollback
paused>quarantine sealed>rollback sealed>empty rollback>rollbackBind rollback>quarantine
rollbackBind>rollbackProbe rollbackBind>quarantine rollbackProbe>active quarantine>empty
empty>removed removed>asleep removed>dead dead>dead asleep>new new>loaded new>asleep
loaded>set_clock loaded>empty loaded>quarantine set_clock>readback set_clock>quarantine
readback>reseed readback>quarantine reseed>rebind reseed>quarantine rebind>probe
rebind>quarantine probe>ready
"""


def test_itf_full_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every state of the wake trace and of 200 traces of the full step, rollbacks included."""
    (tmp_path / "wake").mkdir()
    (tmp_path / "step").mkdir()
    traces = [
        wake_trace(tmp_path / "wake"),
        *quint_traces(tmp_path / "step", "--max-steps=40", "--max-samples=200", "--n-traces=200"),
    ]
    assert len(traces) == 201
    edges: set[str] = set()
    for i, states in enumerate(traces):
        root = tmp_path / f"base{i}"
        root.mkdir(mode=0o700)
        with monkeypatch.context() as mp:
            Replay(root, mp).run(states)
        phases = [state["phase"] for state in states]
        edges.update(f"{a}>{b}" for a, b in pairwise(phases))
    assert edges == set(EDGES.split())


def test_definite_rejection(rig: Rig) -> None:
    v, a = rig.vm, rig.adapter
    assert a.idle_barrier(v)
    v.guest_sequence += 1
    with pytest.raises(RuntimeError):
        a.pause(v)
    a.resume(v)
    assert a.idle_barrier(v)
    a.pause(v)
    from unittest.mock import MagicMock

    client = MagicMock()
    client.getresponse.return_value.__enter__.return_value.status = 400
    rig.monkeypatch.setattr(fc, "_UnixHTTP", Mock(return_value=client))
    rig.api.side_effect = VM.api.__get__(v, VM)
    with pytest.raises(fc.FirecrackerAPIError):
        a.seal(v, 1)
    rig.api.side_effect = rig.request
    a.resume(v)
    assert rig.calls[-2:] == ["rebind", "bridge_probe"] and not v.guest_fenced


@pytest.mark.parametrize(
    "attr,value",
    [
        ("snapshot_memory", False),
        ("jailed", False),
        ("pinned_cpu", 0),
        ("stage_mib", 1),
        ("_bridge", Mock()),
    ],
)
def test_layout_guard(rig: Rig, attr: str, value: object) -> None:
    setattr(rig.vm, attr, value)
    assert not rig.adapter.idle_barrier(rig.vm)


@pytest.mark.parametrize("attr", ["jail_dir", "jailer_uid", "cgroup_dir", "jailed"])
def test_collision_close(rig: Rig, attr: str) -> None:
    rig.capture()
    assert rig.adapter.teardown(rig.vm)
    setattr(rig.target, attr, False if attr == "jailed" else getattr(rig.vm, attr))
    with pytest.raises(RuntimeError):
        rig.adapter.new_jail(rig.vm)
    assert rig.target.closed


def test_fences(rig: Rig) -> None:
    v = rig.vm
    v.guest_fenced = True
    with pytest.raises(fc.GuestTransportError):
        v._rpc({}, 1)
    with pytest.raises(fc.GuestTransportError):
        v.bridge(1234, 5678)


@pytest.mark.parametrize(
    "action,control",
    [("exec", True), ("set_clock", False), ("bridge_probe", True), ("rollback", False)],
)
def test_action_allowlist(rig: Rig, action: str, control: bool) -> None:
    with pytest.raises(ValueError):
        rig.vm.vsock_exchange({"action": action}, 1, control=control)


@pytest.mark.parametrize("control", [True, False])
def test_real_ports(rig: Rig, control: bool) -> None:
    v = rig.vm
    rig.monkeypatch.chdir(v.run_dir)
    v.run_dir = Path(".")
    with socket.socket(socket.AF_UNIX) as server, ThreadPoolExecutor(1) as pool:
        server.bind("vsock.sock")
        server.listen()
        server.settimeout(2)

        def respond() -> bytes:
            conn, _ = server.accept()
            with conn, conn.makefile("rb") as f:
                header = f.readline()
                conn.sendall(b"OK 3\n")
                f.readline()
                conn.sendall(b"{}\n")
                return header

        result = pool.submit(respond)
        VM._exchange(v, {}, 2, control=control)
        assert result.result() == (b"CONNECT 5001\n" if control else b"CONNECT 5000\n")


@pytest.mark.parametrize(
    "kind", ["owner", "mode", "symlink", "ancestor", "jail", "artifact_mode", "artifact_owner"]
)
def test_filesystem_guards(rig: Rig, kind: str) -> None:
    v = rig.vm
    if kind.startswith("artifact"):
        if kind == "artifact_mode":
            rig.path.chmod(0o777)
        else:
            rig.monkeypatch.setattr(os, "geteuid", lambda: os.getuid() + 3)
        assert not rig.adapter.idle_barrier(v)
    elif kind in ("ancestor", "jail"):
        path = rig.root.parent if kind == "ancestor" else v.jail_dir
        mode = path.stat().st_mode
        try:
            path.chmod(0o777)
            with pytest.raises(RuntimeError):
                rig.capture()
        finally:
            path.chmod(mode)
    else:
        d = rig.root / "bad"
        if kind == "symlink":
            d.symlink_to(rig.root)
        else:
            d.mkdir(mode=0o700)
        if kind == "mode":
            d.chmod(0o755)
        with pytest.raises(RuntimeError):
            h._check_dir(d, os.geteuid() + int(kind == "owner"))


@pytest.mark.parametrize("fs", ["tmpfs", "ramfs", "ext4"])
def test_mountinfo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fs: str) -> None:
    monkeypatch.setattr(Path, "read_text", Mock(return_value=f"1 2 3 / / rw - {fs} dev rw"))
    assert fc.is_memory_backed_fs(tmp_path, tmpfs_only=True) == (fs == "tmpfs")


@pytest.mark.parametrize("name", ["mem", "vmstate", "work.ext4", "hardlink"])
def test_seal_inode_size(rig: Rig, name: str) -> None:
    def create(method: str, path: str, body: dict[str, Any]) -> None:
        rig.request(method, path, body)
        if path == "/snapshot/create":
            root = (rig.vm.run_dir / body["snapshot_path"]).parent
            if name == "hardlink":
                os.link(root / "vmstate", rig.root / "link")
            else:
                os.truncate(
                    (rig.vm.run_dir if name == "work.ext4" else root) / name,
                    (300 << 20) if name == "vmstate" else 1,
                )

    rig.api.side_effect = create
    with pytest.raises(RuntimeError):
        rig.capture()


@pytest.mark.parametrize("fault", ["size", "owner", "changed", "oversize"])
def test_descriptor_read_bounds(rig: Rig, fault: str) -> None:
    folder = os.open(rig.root, os.O_DIRECTORY)
    f = Mock()
    f.__enter__ = Mock(return_value=f)
    f.__exit__ = Mock(return_value=False)
    f.read.return_value = b"abc" if fault != "changed" else b"abcd"
    f.fileno.return_value = folder
    rig.monkeypatch.setattr(os, "fdopen", Mock(return_value=f))
    rig.monkeypatch.setattr(os, "open", Mock(return_value=folder))
    rig.monkeypatch.setattr(
        os,
        "fstat",
        Mock(
            return_value=Mock(
                st_mode=0o100600,
                st_uid=os.geteuid() + int(fault == "owner"),
                st_nlink=1,
                st_size=(300 << 20) if fault == "oversize" else 3,
            )
        ),
    )
    try:
        with pytest.raises(RuntimeError):
            h._read(folder, "mem", os.geteuid(), exact_size=4 if fault == "size" else 3)
        if fault == "changed":
            f.read.assert_called_once_with(4)
        else:
            f.read.assert_not_called()
    finally:
        os.close(folder)


def test_load_limit(rig: Rig) -> None:
    image = rig.capture()
    assert rig.adapter.teardown(rig.vm)
    with pytest.raises(RuntimeError):
        rig.adapter.load_paused(
            rig.adapter.new_jail(rig.vm), replace(image, vmstate=bytes((8 << 20) + 1))
        )


def test_retry_close(rig: Rig) -> None:
    close = rig.vm.close
    rig.monkeypatch.setattr(rig.vm, "close", Mock(side_effect=OSError))
    assert not rig.adapter.teardown(rig.vm)
    rig.monkeypatch.setattr(rig.vm, "close", close)
    assert rig.adapter.teardown(rig.vm)


def test_concurrent_close(rig: Rig) -> None:
    entered, done = threading.Event(), threading.Event()

    def blocked(*args: Any, **kwargs: Any) -> bytes:
        entered.set()
        done.wait(5)
        raise fc.GuestTransportError("blocked")

    rig.monkeypatch.setattr(rig.vm, "_exchange", blocked)
    kill = Mock(return_value=False)
    rig.monkeypatch.setattr(rig.vm, "_kill_vmm", kill)
    with ThreadPoolExecutor(2) as pool:
        pool.submit(rig.vm.exec, "sleep")
        assert entered.wait(1)
        try:
            pool.submit(rig.vm.close).result(timeout=1)
        finally:
            done.set()
    kill.assert_called_once()


@pytest.mark.parametrize(
    "fault", ["none", "generation", "jail", "cg", "thin_work", "pinned_cpu", "stage_mib", "jailed"]
)
def test_real_allocator(rig: Rig, fault: str) -> None:
    root = rig.root / "pool"
    root.mkdir(mode=0o700)
    base = os.geteuid() + 10000
    pool = fc.FirecrackerSnapshotPool(
        ramdisk=root, cgroup_root=root / "cg", jailer_uid_base=base, uid_pool_size=2
    )
    rig.vm.jailer_uid = base
    mp = rig.monkeypatch
    mp.setattr(pool, "acquire_namespace_lock", Mock())
    mp.setattr(pool, "_unpin_artifacts", Mock())
    art = fc.PinnedArtifactGeneration(
        root,
        {k: rig.path for k in ("firecracker", "jailer", "kernel", "rootfs")},
        {},
        frozenset(),
        "old" if fault == "generation" else "build",
    )
    mp.setattr(pool, "_pin_artifacts", Mock(return_value=art))
    mp.setattr(fc.uuid, "uuid4", Mock(return_value=Mock(hex="a" * 32)))
    name = "vm-" + "a" * 16
    if fault == "jail":
        (root / "run" / rig.path.name / name).mkdir(parents=True)
    elif fault == "cg":
        (pool.cgroup_root / pool.parent_cgroup / name).mkdir(parents=True)
    elif fault in ("thin_work", "pinned_cpu", "stage_mib", "jailed"):
        setattr(rig.vm, fault, {"pinned_cpu": 0, "jailed": False}.get(fault, True))
    if fault != "none":
        with pytest.raises(RuntimeError):
            pool.allocate_private_restore(rig.vm)
        assert pool.reclaim_quarantined_uids() == 0 and not pool._cleanup_pending
        assert not pool._used_uids and not pool.quarantined_uids
        if fault == "jail":
            assert (root / "run" / rig.path.name / name).is_dir()
        elif fault == "cg":
            assert (pool.cgroup_root / pool.parent_cgroup / name).is_dir()
    else:
        vm = pool.allocate_private_restore(rig.vm)
        assert vm.jailer_uid == base + 1 and vm.chroot_base.is_dir() and vm.snapshot_memory
        vm.close()


def test_lost_launched_cgroup_close(rig: Rig) -> None:
    rig.monkeypatch.setattr(rig.vm, "_proc", Mock())
    rig.reclaim()
    rig.vm.close()
    assert not rig.vm.teardown_clean and not rig.adapter.teardown(rig.vm)


def real_pool(rig: Rig) -> fc.FirecrackerSnapshotPool:
    root = rig.root / "pool"
    root.mkdir(mode=0o700)
    pool = fc.FirecrackerSnapshotPool(
        ramdisk=root, cgroup_root=root / "cg", jailer_uid_base=os.geteuid() + 10000, uid_pool_size=2
    )
    art = fc.PinnedArtifactGeneration(
        root,
        {k: rig.path for k in ("firecracker", "jailer", "kernel", "rootfs")},
        {},
        frozenset(),
        "build",
    )
    mp = rig.monkeypatch
    mp.setattr(pool, "acquire_namespace_lock", Mock())
    mp.setattr(pool, "_unpin_artifacts", Mock())
    mp.setattr(pool, "_pin_artifacts", Mock(return_value=art))
    mp.setattr(pool.artifact_cache, "add_pin", Mock())
    mp.setattr(fc, "validate_socket_path", Mock())
    return pool


@pytest.mark.parametrize(
    "fault", ["timeout", "unclean", "pre_spawn", "early_exit", "pool_first", "adapter_first"]
)
def test_controller_recovery(rig: Rig, fault: str) -> None:
    from swarmlab.cluster.hibernation import HibernationConfig, HibernationController
    from swarmlab.core.hibernation import SessionCapabilities, ThinkPhase
    from test_s5_runtime_wiring import GOOD, Clock, FakeEngine

    pool = real_pool(rig)
    if fault in ("pool_first", "adapter_first"):
        rig.vm = pool.allocate_private_restore(rig.vm)
        rig.vm.jail_dir.mkdir(parents=True)
        cg = rig.vm.cgroup_dir
        assert cg
        cg.mkdir(parents=True)
        (cg / "cgroup.events").write_text("populated 1")
        (cg / "cgroup.procs").write_text("")
        rig.monkeypatch.setattr(h, "reclaim_vm", fc.reclaim_vm)
    host, clock = Mock(), Clock()
    ctl = HibernationController[VM](
        HibernationConfig(wake_wait_s=1),
        active_capacity=1,
        adapter=rig.adapter,
        host=host,
        sampler=lambda now: replace(GOOD, timestamp_ms=now),
        engine=FakeEngine(),
        now_ms=clock,
    )
    try:
        ctl.sample_pressure()
        ctl.register(
            "sid", tenant="tenant", capabilities=SessionCapabilities(), resident_bytes=1 << 20
        )
        ctl.activate("sid", rig.vm)
        if fault in ("pre_spawn", "early_exit"):
            rec = ctl.state.get_attempt("sid")
            assert rec
            clock.now += 10
            assert ctl.think(
                "sid",
                tenant="tenant",
                phase=ThinkPhase.START,
                turn_seq=1,
                lease_epoch=rec.lease_epoch,
                request_id="start",
                expected_wait_ms=60000,
            )["accepted"]
            clock.now += 5000
            ctl.sweep()
            assert ctl.wait_idle() and rig.vm.closed
            if fault == "early_exit":
                rig.target = pool.allocate_private_restore(rig.vm)
            first = rig.target

            def fail() -> None:
                rig.target = rig.make("vm-9012")
                if fault == "early_exit":
                    VM.launch(first)
                raise OSError("Popen")

            rig.monkeypatch.setattr(first, "jailer_argv", Mock(return_value=["/bin/false"]))
            rig.monkeypatch.setattr(first, "launch", fail)
            vm = ctl.begin_op("sid")
            assert first.closed and vm is rig.target and vm is not first
            host.cancel.assert_called_once_with("sid")
            if fault == "early_exit":
                assert first.pre_cgroup_exit and first.teardown_clean
                assert (
                    not first.jail_dir.exists()
                    and first._record_path
                    and not first._record_path.exists()
                )
                assert not pool._used_uids and not pool.quarantined_uids
            assert vm.cgroup_dir
            vm.cgroup_dir.mkdir(parents=True)
            (vm.cgroup_dir / "cgroup.events").write_text("populated 1")
            rig.vm = vm
            ctl.end_op("sid", lost=True)
            assert vm.teardown_clean
            return
        v = ctl.begin_op("sid")
        rig.monkeypatch.setattr(v, "_proc", Mock())
        rig.monkeypatch.setattr(v, "_try_shutdown", Mock(return_value=False))
        if fault in ("pool_first", "adapter_first"):
            cg = v.cgroup_dir
            assert cg

            def fenced() -> bool:
                assert v.guest_fenced
                return False

            rig.monkeypatch.setattr(v, "_kill_vmm", fenced)
            v.close()
            assert v.jailer_uid in pool.quarantined_uids
            ctl.end_op("sid", lost=True)
            host.release.assert_not_called()
            (cg / "cgroup.events").write_text("populated 0")
            remove = os.rmdir

            def rmdir(path: Any, *args: Any, **kwargs: Any) -> None:
                if path == cg:
                    (cg / "cgroup.events").unlink()
                    (cg / "cgroup.procs").unlink()
                remove(path, *args, **kwargs)

            rig.monkeypatch.setattr(os, "rmdir", rmdir)
            if fault == "pool_first":
                assert pool.reclaim_quarantined_uids() == 1 and v.cgroup_reclaimed
            ctl.sweep()
            assert ctl.wait_idle() and v.teardown_clean and not v.jail_dir.exists()
            assert not pool.quarantined_uids and not pool._used_uids
            ctl.sweep()
            host.release.assert_called_once_with("sid")
            return
        rig.monkeypatch.setattr(v, "_exchange", Mock(side_effect=fc.GuestTimeoutError("timeout")))

        def kill() -> bool:
            if fault == "unclean":
                return False
            assert v.cgroup_dir
            (v.cgroup_dir / "cgroup.events").write_text("populated 0\n")
            return True

        rig.monkeypatch.setattr(v, "_kill_vmm", kill)
        rig.monkeypatch.setattr(
            fc,
            "_remove_empty_cgroup",
            Mock(side_effect=rig.reclaim) if fault == "timeout" else Mock(return_value=False),
        )
        with pytest.raises(fc.GuestTimeoutError):
            v.exec("sleep")
        assert v.closed and v.teardown_clean == (fault == "timeout")
        rig.empty = False
        ctl.end_op("sid", lost=True)
        if fault == "unclean":
            host.release.assert_not_called()
        rig.empty = True
        ctl.sweep()
        assert ctl.wait_idle() and v.teardown_clean
        host.release.assert_called_once_with("sid")
    finally:
        ctl.close()


def test_work_symlink_rejected(rig: Rig) -> None:
    work = rig.vm.run_dir / "work.ext4"
    work.rename(rig.root / "work")
    work.symlink_to(rig.root / "work")
    with pytest.raises(OSError):
        rig.capture()
    assert list(rig.vm.run_dir.iterdir()) == [work]


def test_artifact_changed_after_barrier(rig: Rig) -> None:
    assert rig.adapter.idle_barrier(rig.vm)
    rig.path.write_bytes(b"drift")
    with pytest.raises(RuntimeError):
        rig.adapter.pause(rig.vm)
    rig.api.assert_not_called()


def test_real_reclaim_requires_observed_empty_and_removal(rig: Rig) -> None:
    from swarmlab.sandbox.firecracker import reclaim_vm

    rig.monkeypatch.setattr(h, "reclaim_vm", reclaim_vm)
    cg = rig.vm.cgroup_dir
    assert cg
    (cg / "cgroup.procs").write_text("")
    assert not rig.adapter.teardown(rig.vm)
    (cg / "cgroup.events").write_text("populated 0\n")
    # Ordinary directories do not remove cgroup pseudo-files on rmdir.
    assert not rig.adapter.teardown(rig.vm)
    rig.release.assert_not_called()
    remove = os.rmdir

    def rmdir(path: Path) -> None:
        assert path == cg
        (path / "cgroup.procs").unlink()
        (path / "cgroup.events").unlink()
        remove(path)

    with rig.monkeypatch.context() as mp:
        mp.setattr(os, "rmdir", rmdir)
        mp.setattr(rig.vm, "_unlink_staged", Mock())
        import shutil

        mp.setattr(shutil, "rmtree", Mock())
        assert rig.adapter.teardown(rig.vm)
    assert not cg.exists()
    rig.release.assert_called_once_with(True)


@pytest.mark.parametrize("bad_owner", [False, True])
def test_run_directory_permissions(rig: Rig, bad_owner: bool) -> None:
    if not bad_owner:
        rig.vm.run_dir.chmod(0o777)
    with pytest.raises(RuntimeError), h._directory(rig.vm.run_dir, os.geteuid() + int(bad_owner)):
        pytest.fail("unsafe directory accepted")


def test_missing_after_observed_launch(rig: Rig) -> None:
    pool = real_pool(rig)
    vm = pool.allocate_private_restore(rig.vm)
    cg = vm.cgroup_dir
    assert cg
    cg.mkdir(parents=True)
    rig.monkeypatch.setattr(vm, "jailer_argv", Mock(return_value=["/bin/false"]))
    with pytest.raises(RuntimeError, match="API unavailable"):
        vm.launch()
    cg.rmdir()
    vm.close()
    assert not vm.pre_cgroup_exit and not rig.adapter.teardown(vm)
    assert pool.reclaim_quarantined_uids() == 0 and vm.jailer_uid in pool.quarantined_uids


@pytest.mark.parametrize("failed_boot", [False, True])
@pytest.mark.parametrize("unlink", [False, True])
def test_pool_cleanup_retry(rig: Rig, failed_boot: bool, unlink: bool) -> None:
    pool = real_pool(rig)
    mp = rig.monkeypatch
    sessions: list[VM] = []
    unpin = Mock()
    mp.setattr(pool, "_unpin_artifacts", unpin)

    def launch(vm: VM) -> None:
        sessions.append(vm)
        vm.jail_dir.mkdir(parents=True)
        vm._persist_record()
        if failed_boot:
            raise RuntimeError("original boot failure")

    mp.setattr(VM, "launch", launch)
    mp.setattr(VM, "prepare_work_disk", Mock())
    mp.setattr(VM, "boot", Mock())
    mp.setattr(VM, "ready", Mock())
    mp.setattr(VM, "exec", Mock(return_value=Mock(exit_code=0)))
    with mp.context() as fault:
        if unlink:
            original = Path.unlink

            def fail_record(path: Path, *, missing_ok: bool = False) -> None:
                if path == sessions[0]._record_path:
                    raise OSError("record")
                original(path, missing_ok=missing_ok)

            fault.setattr(Path, "unlink", fail_record)
        else:
            fault.setattr(fc.shutil, "rmtree", Mock(side_effect=OSError("jail")))
        if failed_boot:
            with pytest.raises(RuntimeError, match="original boot failure"):
                pool.create(use_snapshot=False)
        else:
            pool.create(use_snapshot=False).close()
    vm = sessions[0]
    assert vm.closed and not vm.teardown_clean
    assert not pool._used_uids and not pool._live_vms and not pool.quarantined_uids
    assert unpin.call_count == 2
    if not failed_boot:
        vm.close()
        assert vm.teardown_clean
    pool.reclaim_quarantined_uids()
    assert (
        vm.teardown_clean
        and not vm.jail_dir.exists()
        and vm._record_path
        and not vm._record_path.exists()
    )
    assert unpin.call_count == 2 and not pool._cleanup_pending


def pinned_vm(rig: Rig, pool: fc.FirecrackerSnapshotPool, *, killed: bool) -> VM:
    """A pool VM on CPU 1 whose cgroup drains during the kill, whatever the kill reports."""
    mp = rig.monkeypatch
    pool.jailer = rig.path

    def launch(vm: VM) -> None:
        cg = vm.cgroup_dir
        assert cg
        vm.jail_dir.mkdir(parents=True)
        cg.mkdir(parents=True)
        (cg / "cgroup.events").write_text("populated 1\n")
        (cg / "cgroup.procs").write_text("")

    def kill(vm: VM) -> bool:
        assert vm.cgroup_dir
        (vm.cgroup_dir / "cgroup.events").write_text("populated 0\n")
        return killed

    remove = os.rmdir

    def rmdir(path: Any, *args: Any, **kwargs: Any) -> None:
        if Path(path).parent == pool.cgroup_root / pool.parent_cgroup:
            for child in Path(path).iterdir():
                child.unlink()
        remove(path, *args, **kwargs)

    mp.setattr(os, "rmdir", rmdir)
    mp.setattr(VM, "launch", launch)
    mp.setattr(VM, "_kill_vmm", kill)
    mp.setattr(VM, "_try_shutdown", Mock(return_value=False))
    for name in ("prepare_work_disk", "boot", "ready"):
        mp.setattr(VM, name, Mock())
    mp.setattr(VM, "exec", Mock(return_value=Mock(exit_code=0)))
    return pool.create(use_snapshot=False, vcpus=1, pinned_cpu=1)


PIN = frozenset({1})


@pytest.mark.parametrize("recover", ["sweep", "close"])
def test_late_drain_keeps_cgroup(rig: Rig, recover: str) -> None:
    pool = real_pool(rig)
    vm = pinned_vm(rig, pool, killed=False)
    cg = vm.cgroup_dir
    assert cg
    vm.close()
    assert cg.is_dir() and not vm.teardown_clean and vm.jailer_uid in pool.quarantined_uids
    assert not pool.take_swept_pins(PIN)
    if recover == "sweep":
        reclaim = Mock(wraps=fc.reclaim_vm)
        rig.monkeypatch.setattr(fc, "reclaim_vm", reclaim)
        assert pool.reclaim_quarantined_uids() == 1
        assert reclaim.call_args.kwargs["timeout"] == 0.0
    else:
        assert fc.reclaim_vm(
            pool.cgroup_root, pool.parent_cgroup, vm.vm_id, require_observed_empty=True
        )
        vm.cgroup_reclaimed = True
        vm.close()
    assert vm.teardown_clean and not cg.exists() and not vm.jail_dir.exists()
    assert not pool.quarantined_uids and not pool._used_uids and not pool._dirty_pins
    assert pool.take_swept_pins(PIN) == PIN
    assert pool.reclaim_quarantined_uids() == 0 and not pool.take_swept_pins(PIN)


@pytest.mark.parametrize("other", ["none", "dirty", "reused"])
def test_cleanup_retry_releases_pin(rig: Rig, other: str) -> None:
    pool = real_pool(rig)
    vm = pinned_vm(rig, pool, killed=True)
    with rig.monkeypatch.context() as mp:
        mp.setattr(fc.shutil, "rmtree", Mock(side_effect=OSError("busy")))
        vm.close()
        assert pool.reclaim_quarantined_uids() == 0
    assert vm.closed and not vm.teardown_clean and not pool.quarantined_uids
    assert pool._pending_cleanup_pins == {vm: 1} and not pool.take_swept_pins(PIN)
    if other == "dirty":
        pool._dirty_pins[7] = PIN
    elif other == "reused":
        # Late cleanup of the old VM says nothing about the CPU's new owner.
        pinned_vm(rig, pool, killed=True)
    pool.reclaim_quarantined_uids()
    assert vm.teardown_clean and not vm.jail_dir.exists()
    assert not pool._cleanup_pending and not pool._pending_cleanup_pins
    assert pool.take_swept_pins(PIN) == (PIN if other == "none" else frozenset())
    pool.reclaim_quarantined_uids()
    assert not pool.take_swept_pins(PIN)


def test_recovered_uid_retains_failed_cleanup(rig: Rig) -> None:
    pool = real_pool(rig)
    vm = pinned_vm(rig, pool, killed=False)
    vm.close()
    assert pool.quarantined_uids == {vm.jailer_uid} and pool._dirty_pins == {vm.jailer_uid: PIN}
    assert fc.reclaim_vm(
        pool.cgroup_root, pool.parent_cgroup, vm.vm_id, require_observed_empty=True
    )
    vm.cgroup_reclaimed = True
    with rig.monkeypatch.context() as mp:
        mp.setattr(fc.shutil, "rmtree", Mock(side_effect=OSError("busy")))
        vm.close()
        assert not pool.quarantined_uids and not pool._quarantined_vms and not pool._dirty_pins
        assert pool.reclaim_quarantined_uids() == 0
    assert not vm.teardown_clean and vm.jail_dir.exists()
    assert pool._cleanup_pending == {vm} and pool._pending_cleanup_pins == {vm: 1}
    assert not pool.take_swept_pins(PIN)
    assert pool.reclaim_quarantined_uids() == 0
    assert vm.teardown_clean and not vm.jail_dir.exists()
    assert not pool._cleanup_pending and not pool._pending_cleanup_pins
    assert pool.take_swept_pins(PIN) == PIN
    vm.close()
    assert pool.reclaim_quarantined_uids() == 0 and not pool.take_swept_pins(PIN)


def test_pending_cleanup_blocks_dirty_sweep(rig: Rig) -> None:
    pool = real_pool(rig)
    vm = pinned_vm(rig, pool, killed=False)
    vm.close()
    holder = rig.make("vm-9012")
    pool._pending_cleanup_pins[holder] = 1
    assert pool.reclaim_quarantined_uids() == 1 and not pool.take_swept_pins(PIN)


@pytest.mark.parametrize("path", ["release", "recover"])
def test_cleanup_callback_at_most_once(rig: Rig, path: str) -> None:
    callback = Mock(side_effect=RuntimeError("callback"))
    rig.vm._on_close = callback if path == "release" else None
    rig.vm.recover_uid = callback
    rig.reclaim()
    rig.vm.cgroup_reclaimed = True
    with rig.monkeypatch.context() as mp:
        mp.setattr(fc.shutil, "rmtree", Mock(side_effect=OSError("busy")))
        with pytest.raises(RuntimeError, match="callback"):
            rig.vm.finish_cleanup()
    rig.vm.finish_cleanup()
    assert rig.vm.teardown_clean
    callback.assert_called_once()


def test_adapter_filesystem_retry(rig: Rig) -> None:
    with rig.monkeypatch.context() as mp:
        mp.setattr(fc.shutil, "rmtree", Mock(side_effect=OSError("busy")))
        assert not rig.adapter.teardown(rig.vm)
        assert rig.vm.cgroup_reclaimed and not rig.vm.teardown_clean
    assert rig.adapter.teardown(rig.vm) and not rig.vm.jail_dir.exists()
    rig.release.assert_called_once_with(True)


def test_disappeared_during_reclaim(rig: Rig) -> None:
    cg = rig.vm.cgroup_dir
    assert cg
    (cg / "cgroup.events").write_text("populated 0")
    (cg / "cgroup.procs").write_text("")
    rig.monkeypatch.setattr(os, "rmdir", Mock(side_effect=FileNotFoundError))
    assert not fc.reclaim_vm(
        rig.vm.cgroup_root, rig.vm.parent_cgroup, rig.vm.vm_id, require_observed_empty=True
    )
