"""Private full snapshots. No image is approved by default.

The composition root supplies the reviewed build manifest, session admission facts,
a pool-backed unlaunched handle allocator and the higher layer's readiness constructor.
Port 5001 belongs exclusively to the pinned privileged helper, never the command agent.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from weakref import WeakKeyDictionary

from swarmlab.sandbox.checkpoint import Image
from swarmlab.sandbox.firecracker import FirecrackerInteractiveSession as VM
from swarmlab.sandbox.firecracker import is_memory_backed_fs, reclaim_vm, reseed_guest_crng_ioctl


@dataclass(frozen=True)
class Manifest:
    kernel: str
    rootfs: str
    firecracker: str
    firecracker_version: str
    agent_version: str
    privileged_reseed_helper: str | None


@dataclass(frozen=True)
class Admission:
    interactive_cpu: bool
    idle: bool
    networked: bool
    ticketed: bool
    witness: bool


@dataclass
class _State:
    phase: str = "active"
    sequence: int = -1
    layout: str = ""
    epoch: int = 0
    source: _State | None = None
    wake_pending: bool = False
    sealed: bool = False


def _require(ok: bool) -> None:
    if not ok:
        raise RuntimeError("unsafe hibernation transition")


def _check_dir(path: Path, owner: int, private: bool = True) -> None:
    _require(path.resolve(strict=True) == path and is_memory_backed_fs(path, tmpfs_only=True))
    fd = os.open(path, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
    try:
        st = os.fstat(fd)
        _require(st.st_uid == owner and not st.st_mode & (0o077 if private else 0o022))
    finally:
        os.close(fd)


def _read(path: Path, uid: int) -> bytes:
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as f:
        st = os.fstat(f.fileno())
        _require(
            stat.S_ISREG(st.st_mode) and st.st_uid == uid and st.st_nlink == 1 and st.st_size > 0
        )
        data = f.read()
        _require(len(data) == st.st_size)
        return data


def privileged_guest_reseed(request: dict[str, object]) -> dict[str, object]:
    """Guest-only handler for the reviewed helper's restricted barrier endpoint.

    Never run this in the worker. The guest must dispatch it only after quiescence,
    with its application listener still disabled. No ioctl failure yields an ACK.
    """
    nonce = request.get("nonce")
    seed = request.get("seed_hex")
    if (
        set(request) != {"action", "nonce", "seed_hex"}
        or request["action"] != "reseed_crng"
        or not isinstance(nonce, str)
        or not re.fullmatch("[0-9a-f]{32}", nonce)
        or not isinstance(seed, str)
        or not re.fullmatch("[0-9a-f]{128}", seed)
    ):
        raise ValueError("invalid reseed request")
    reseed_guest_crng_ioctl(bytes.fromhex(seed))
    return {"ok": True, "privileged": True, "ioctl": "RNDADDENTROPY+RNDRESEEDCRNG", "nonce": nonce}


def _control(
    vm: VM, action: str, *, seed: bytes | None = None, app: bool = False
) -> dict[str, object]:
    nonce = os.urandom(16).hex()
    _require(len(nonce) == 32)
    req: dict[str, object] = {"action": action, "nonce": nonce}
    if seed is not None:
        _require(len(seed) >= 32)
        req["seed_hex"] = seed.hex()
    reply: dict[str, object] = json.loads(vm.vsock_exchange(req, 5.0, control=not app))
    _require(reply.pop("ok") is True and reply.pop("nonce") == nonce)
    return reply


def _ack(vm: VM, action: str, *bits: str, app: bool = False) -> None:
    reply = _control(vm, action, app=app)
    _require(all(reply.pop(bit) is True for bit in bits) and not reply)


class FirecrackerHibernationAdapter[R]:
    def __init__(
        self,
        manifest: Manifest,
        admission: Callable[[VM], Admission],
        allocate: Callable[[VM], VM],
        readiness: Callable[[bool, bool, bool], R],
    ):
        self._manifest = manifest
        self._admission = admission
        self._allocate = allocate
        self._ready = readiness
        self._states: WeakKeyDictionary[VM, _State] = WeakKeyDictionary()

    def _layout(self, vm: VM) -> str:
        m = self._manifest
        _require(
            vm.jailed
            and not vm.closed
            and not vm.thin_work
            and vm.pinned_cpu is None
            and not vm.stage_mib
            and not vm.has_gateway
            and vm.guest_cid == 3
            and bool(vm.artifact_digest)
        )
        _require(
            bool(
                m.agent_version
                and m.firecracker_version
                and re.fullmatch("[0-9a-f]{64}", m.privileged_reseed_helper or "")
            )
        )
        for path, digest in (
            (vm.kernel, m.kernel),
            (vm.rootfs, m.rootfs),
            (vm.firecracker, m.firecracker),
        ):
            _require(path.resolve(strict=True) == path)
            with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as f:
                st = os.fstat(f.fileno())
                _require(
                    stat.S_ISREG(st.st_mode)
                    and st.st_uid in (0, os.geteuid())
                    and not st.st_mode & 0o022
                    and hashlib.file_digest(f, "sha256").hexdigest() == digest
                )
        return json.dumps(
            dict(
                build=asdict(m),
                generation=vm.artifact_digest,
                cpu=vm.vcpus,
                smt=False,
                mem=vm.mem_mib,
                work=vm.work_mib,
                drives=["rootfs.ext4", "work.ext4"],
                vsock=[vm.guest_cid, "vsock.sock", 5000, 5001],
            ),
            sort_keys=True,
        )

    def _eligible(self, vm: VM) -> None:
        a = self._admission(vm)
        _require(
            a.interactive_cpu is True
            and a.idle is True
            and a.networked is False
            and a.ticketed is False
            and a.witness is False
        )

    def idle_barrier(self, vm: VM) -> bool:
        # Also used as a lost-idle-hint probe. No persistent guest freeze here:
        # any intervening application command invalidates the proof before pause.
        if not vm.guest_lock.acquire(blocking=False):
            return False
        try:
            s = self._states.setdefault(vm, _State())
            _require(s.phase == "active" and not vm.guest_fenced)
            s.sequence = -1
            self._eligible(vm)
            layout = self._layout(vm)
            _require(not s.layout or layout == s.layout)
            _ack(vm, "idle_barrier", "drained", "synced", "bridge_closed")
            s.layout = layout
            s.sequence = vm.guest_sequence
            return True
        except Exception:
            return False
        finally:
            vm.guest_lock.release()

    def pause(self, vm: VM) -> None:
        with vm.guest_lock:
            s = self._states[vm]
            _require(
                s.phase == "active" and s.sequence == vm.guest_sequence and not vm.guest_fenced
            )
            self._eligible(vm)
            _require(self._layout(vm) == s.layout)
            vm.guest_fenced = True
            s.phase = "uncertain"
            _ack(vm, "hold_barrier", "drained", "synced", "bridge_closed")
            vm.api("PATCH", "/vm", {"state": "Paused"})
            s.phase = "paused"

    def seal(self, vm: VM, epoch: int) -> Image:
        with vm.guest_lock:
            s = self._states[vm]
            _require(s.phase == "paused" and type(epoch) is int and epoch > s.epoch)
            s.phase = "uncertain"
            _require(self._layout(vm) == s.layout)
            _check_dir(vm.chroot_base, os.geteuid(), False)
            _check_dir(vm.jail_dir.parent, os.geteuid(), False)
            _check_dir(vm.run_dir, vm.jailer_uid, False)
            with tempfile.TemporaryDirectory(dir=vm.run_dir) as stage:
                root = Path(stage)
                os.chown(root, vm.jailer_uid, vm.jailer_gid, follow_symlinks=False)
                _check_dir(root, vm.jailer_uid)
                vm.api(
                    "PUT",
                    "/snapshot/create",
                    {
                        "snapshot_type": "Full",
                        "snapshot_path": root.name + "/vmstate",
                        "mem_file_path": root.name + "/mem",
                    },
                )
                _check_dir(root, vm.jailer_uid)
                image = Image(
                    _read(root / "mem", vm.jailer_uid),
                    _read(root / "vmstate", vm.jailer_uid),
                    _read(vm.run_dir / "work.ext4", vm.jailer_uid),
                    epoch,
                    epoch,
                    s.layout,
                )
                _require(
                    len(image.memory) == vm.mem_mib << 20
                    and len(image.work) == vm.work_mib << 20
                    and self._layout(vm) == s.layout
                )
            s.phase = "sealed"
            s.sealed = True
            s.epoch = epoch
            return image

    def resume(self, vm: VM) -> None:
        # Controller invokes this only before its teardown/commit callback.
        with vm.guest_lock:
            s = self._states[vm]
            _require(s.phase in ("paused", "sealed") and self._layout(vm) == s.layout)
            s.phase = "uncertain"
            vm.api("PATCH", "/vm", {"state": "Resumed"})
            _ack(vm, "rollback", "fresh_bridge", app=True)
            self._activate(vm, s)

    @staticmethod
    def _activate(vm: VM, s: _State) -> None:
        s.phase = "active"
        s.sealed = False
        s.source = None
        s.sequence = -1
        vm.guest_fenced = False

    def new_jail(self, template: VM) -> VM:
        with template.guest_lock:
            old = self._states[template]
            _require(old.phase == "dead" and old.sealed and not old.wake_pending)
            vm = self._allocate(template)
            _require(
                vm not in self._states
                and vm.jail_dir != template.jail_dir
                and vm.jailer_uid != template.jailer_uid
                and vm.cgroup_dir is not None
                and vm.cgroup_dir != template.cgroup_dir
            )
            vm.guest_fenced = True
            old.wake_pending = True
            self._states[vm] = _State("new", layout=old.layout, epoch=old.epoch, source=old)
            return vm

    def load_paused(self, vm: VM, image: Image) -> None:
        with vm.guest_lock:
            s = self._states[vm]
            _require(
                s.phase == "new"
                and image.layout == s.layout == self._layout(vm)
                and type(image.epoch) is type(image.disk_epoch) is int
                and image.epoch == image.disk_epoch == s.epoch
                and bool(image.vmstate)
                and len(image.memory) == vm.mem_mib << 20
                and len(image.work) == vm.work_mib << 20
            )
            _check_dir(vm.chroot_base, os.geteuid(), False)
            vm.jail_dir.parent.mkdir(mode=0o755, exist_ok=True)
            _check_dir(vm.jail_dir.parent, os.geteuid(), False)
            vm.jail_dir.mkdir(mode=0o700)
            s.phase = "launching"
            vm.launch()
            _check_dir(vm.run_dir, vm.jailer_uid, False)
            vm.stage_readonly(vm.rootfs, "rootfs.ext4")
            vm.stage_readonly(vm.kernel, "vmlinux")
            for name, data in [
                ("mem", image.memory),
                ("vmstate", image.vmstate),
                ("work.ext4", image.work),
            ]:
                fd = os.open(
                    vm.run_dir / name, os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_WRONLY, 0o600
                )
                with os.fdopen(fd, "wb") as f:
                    f.write(data)
                    f.flush()
                    os.fchown(fd, vm.jailer_uid, vm.jailer_gid)
            vm.load_private_paused()
            s.phase = "loaded"

    def resume_ready(self, vm: VM) -> R:
        with vm.guest_lock:
            s = self._states[vm]
            _require(s.phase == "loaded")
            s.phase = "uncertain"
            # A retry is safe only before the first possible resume.
            s.source = None
            try:
                _require(s.layout == self._layout(vm))
                vm.api("PATCH", "/vm", {"state": "Resumed"})
                clock = _control(vm, "barrier_clock")["unix_ms"]
                _require(type(clock) is int and abs(time.time_ns() // 1_000_000 - clock) <= 5000)
                reply = _control(vm, "reseed_crng", seed=os.urandom(64))
                _require(
                    reply.pop("privileged") is True
                    and reply == {"ioctl": "RNDADDENTROPY+RNDRESEEDCRNG"}
                )
                _ack(vm, "rebind", "old_closed", "fresh_bridge")
                probe = _control(vm, "bridge_probe", app=True)
                _require(probe.pop("fresh_bridge") is True and probe == {"guest_uid": 1000})
            except Exception:
                # Never chain a transport or decoder exception containing the seed.
                return self._ready(False, False, False)
            self._activate(vm, s)
            vm.guest_uid = 1000
            return self._ready(True, True, True)

    def teardown(self, vm: VM) -> bool:
        with vm.guest_lock:
            s = self._states.setdefault(vm, _State())
            if s.phase == "dead":
                return True
            try:
                if s.phase != "new":
                    s.phase = "retiring"
                    vm.guest_fenced = True
                    cg = vm.cgroup_dir
                    if (
                        cg is None
                        or not (cg / "cgroup.events").is_file()
                        or not reclaim_vm(
                            vm.cgroup_root,
                            vm.parent_cgroup,
                            vm.vm_id,
                            timeout=0.5,
                            require_observed_empty=True,
                        )
                        or cg.exists()
                    ):
                        return False
                vm.close()
                if not vm.teardown_clean:
                    return False
                if s.source is not None:
                    s.source.wake_pending = False
                    s.source = None
                s.phase = "dead"
                return True
            except Exception:
                return False
