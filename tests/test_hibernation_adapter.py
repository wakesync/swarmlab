"""Offline protocol tests, including the real session snapshot load request."""

import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from swarmlab.cluster.hibernation import GuestAdapter, GuestReadiness
from swarmlab.sandbox import hibernation_adapter as h
from swarmlab.sandbox.firecracker import FirecrackerInteractiveSession as VM


class Rig:
    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch):
        self.root = root
        self.monkeypatch = monkeypatch
        self.policy = h.Admission(True, True, False, False, False)
        self.fail = ""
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
        self.vm.jail_dir.parent.chmod(0o755)
        (self.vm.run_dir / "work.ext4").write_bytes(bytes(1 << 20))
        self.target = self.make("vm-5678")
        self.adapter: GuestAdapter[VM] = h.FirecrackerHibernationAdapter(
            self.manifest, lambda _: self.policy, lambda _: self.target, GuestReadiness
        )
        monkeypatch.setattr(h, "is_memory_backed_fs", Mock(return_value=True))
        monkeypatch.setattr(h, "reclaim_vm", self.reclaim)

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
        assert control == (action not in ("bridge_probe", "rollback"))
        if action == self.fail:
            raise TimeoutError(req)
        reply: dict[str, Any] = {"nonce": req["nonce"], "ok": True}
        if action in ("hold_barrier", "idle_barrier"):
            reply.update(drained=True, synced=self.fail != "sync", bridge_closed=True)
        elif action == "barrier_clock":
            reply.update(unix_ms=0 if self.fail == "clock" else time.time_ns() // 1000000)
        elif action == "reseed_crng":
            assert len(bytes.fromhex(req["seed_hex"])) >= 32
            reply = h.privileged_guest_reseed(req)
            if self.fail == "write":
                reply["ioctl"] = "write"
            if self.fail == "nonce":
                reply["nonce"] = "wrong"
        elif action == "bridge_probe":
            reply.update(fresh_bridge=True, guest_uid=1000)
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
    return Rig(tmp_path, monkeypatch)


def test_full(rig: Rig) -> None:
    vm = rig.restore()
    assert vm.guest_fenced
    assert rig.adapter.resume_ready(vm) == GuestReadiness(True, True, True)
    assert not vm.guest_fenced
    assert rig.calls == [
        "idle_barrier",
        "hold_barrier",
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
    "fault", ["clock", "nonce", "write", "stale", "bridge_probe", "reseed_crng", "short"]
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
    vm._rpc({"action": "rollback", "nonce": "n"}, 1)
    with pytest.raises(RuntimeError):
        rig.adapter.pause(vm)
    rig.api.assert_not_called()


def test_lost_cgroup_retains_pins(rig: Rig) -> None:
    cg = rig.vm.cgroup_dir
    assert cg
    (cg / "cgroup.events").unlink()
    cg.rmdir()
    assert not rig.adapter.teardown(rig.vm)
    rig.release.assert_not_called()


def test_no_second_wake(rig: Rig) -> None:
    rig.restore()
    with pytest.raises(RuntimeError):
        rig.adapter.new_jail(rig.vm)


def test_ioctl_required(rig: Rig) -> None:
    vm = rig.restore()
    rig.ioctl.side_effect = PermissionError
    assert rig.adapter.resume_ready(vm) == GuestReadiness(False, False, False)
    assert rig.calls[-1] == "reseed_crng"
    rig.ioctl.assert_called_once()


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
