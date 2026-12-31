"""Exercise kernel effect ordering without host device privileges."""

import base64
import errno
import io
import json
import os
import shutil
import socket
import stat
import subprocess
import sys
import tarfile
import threading
import time
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import Mock

import pytest

from swarmlab.sandbox import thin_storage as thin
from swarmlab.sandbox.firecracker import FirecrackerInteractiveSession

STATUS = "0 4096 thin-pool 4 1/100 2/100 - rw no_discard_passdown queue_if_no_space - 1024"


class Kernel:
    def __init__(self) -> None:
        self.ids: set[int] = set()
        self.maps = {"test": "pool-uuid"}
        self.status = STATUS
        self.busy = False
        self.fail = ""
        self.history: list[list[str]] = []

    def __call__(self, args: list[str]) -> str:
        self.history.append(args)
        op = args[1] if args[0] == "dmsetup" else args[0]
        if op == self.fail:
            raise OSError("injected")
        if op == "status":
            return self.status
        if op == "info":
            return self.maps[args[-1]] + (
                f":253:{args[-1].split('-')[-1]}" if "--separator" in args else ""
            )
        if op == "ls":
            return "\n".join(
                f"{name} (253:{name.split('-')[-1] if name != 'test' else 0})" for name in self.maps
            )
        if op == "message":
            cmd, key, *rest = args[-1].split()
            i = int(key)
            if cmd == "delete":
                assert f"swl-test-{i}" not in self.maps
                self.ids.remove(i)
            else:
                if cmd == "create_snap":
                    assert int(rest[0]) in self.ids and f"swl-test-{rest[0]}" not in self.maps
                else:
                    assert cmd == "create_thin"
                assert i not in self.ids
                self.ids.add(i)
        elif op == "create":
            assert int(args[-1].split()[-1]) in self.ids
            self.maps[args[2]] = args[4]
        elif op == "remove":
            if self.busy:
                raise OSError(16, "busy")
            del self.maps[args[2]]
        else:
            assert op == "dd" and "conv=nocreat,fsync" in args
            return "4096 bytes copied"
        return ""


@pytest.fixture
def env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[thin.DmThinPool, Kernel, Path, Mock]:
    k = Kernel()

    def dev(path: Path) -> int:
        return os.makedev(253, int(path.name.split("-")[-1]))

    entries: dict[Path, int] = {}
    original = Path.lstat

    def jail_stat(path: Path) -> os.stat_result:
        if path in entries and not path.exists():
            return Mock(st_mode=stat.S_IFBLK, st_rdev=entries[path])
        return original(path)

    def stage(src: Path, dst: Path, uid: int, gid: int) -> None:
        entries[dst] = dev(src)

    node = Mock(side_effect=stage)
    monkeypatch.setattr(Path, "lstat", jail_stat)
    monkeypatch.setattr(thin, "block_id", dev)
    monkeypatch.setattr(thin, "expose", node)
    image = tmp_path / "disk"
    image.write_bytes(bytes(4096))
    pool = thin.DmThinPool(thin.ThinPoolConfig("test", tmp_path / "journal"), k, initialize=True)
    return pool, k, image, node


type Env = tuple[thin.DmThinPool, Kernel, Path, Mock]


@pytest.mark.parametrize(
    "status",
    [
        "",
        "0 1 thin-pool Fail",
        STATUS.replace("4096", "+4096"),
        STATUS.replace("2/100", "٢/100"),
        STATUS.replace("rw", "ro"),
        STATUS.replace("1/100", "75/100"),
        STATUS.replace("2/100", "85/100"),
        STATUS.replace("2/100", "0/0"),
        STATUS.replace(" - 1024", " needs_check 1024"),
        STATUS + "\n" + STATUS,
    ],
)
def test_pressure(env: Env, status: str) -> None:
    p, k, image, node = env
    b = p.import_base(image)
    k.status = status
    with pytest.raises(ValueError):
        p.import_base(image)
    with pytest.raises(ValueError):
        p.snapshot(b, "guest", image.parent / "work.ext4", 10, 10)
    assert k.ids == {b}
    node.assert_not_called()


def test_quarantine(env: Env) -> None:
    p, k, image, node = env
    b = p.import_base(image)
    target = image.parent / "work.ext4"
    i = p.snapshot(b, "guest", target, 10, 11)
    node.assert_called_once_with(Path("/dev/mapper/swl-test-2"), target, 10, 11)
    with pytest.raises(ValueError):
        p.release(b)
    k.busy = True
    p.enqueue_retirement(i)
    with pytest.raises(ValueError):
        p.snapshot(b, "guest", image.parent / "other" / "work.ext4", 10, 11)
    with thin.maintenance_budget(0), pytest.raises(TimeoutError):
        p.sweep()
    assert k.ids == {b, i}
    assert not p.sweep()
    assert p.state.get(i).phase == "quarantined" and p.state.get(b).refs == 1
    assert p.sweep() == () and k.ids == {b, i}
    with pytest.raises(ValueError):
        p.snapshot(b, "guest", image.parent / "other" / "work.ext4", 10, 11)
    k.busy = False
    assert p.sweep() == (i,)
    assert p.release(b) and not k.ids


@pytest.mark.parametrize("fail", ["dd", "create", "node"])
def test_partial(env: Env, fail: str) -> None:
    p, k, image, node = env
    if fail == "dd":
        k.fail = fail
        with pytest.raises(OSError):
            p.import_base(image)
        assert not k.ids
    else:
        b = p.import_base(image)
        k.fail = fail
        node.side_effect = OSError("node")
        with pytest.raises(OSError):
            p.snapshot(b, "guest", image.parent / "work.ext4", 10, 11)
        assert k.ids == {b} and p.state.get(b).refs == 0
    assert list(k.maps) == ["test"]


def test_restart(env: Env) -> None:
    p, k, image, _ = env
    b = p.import_base(image)
    target = image.parent / "work.ext4"
    i = p.snapshot(b, "guest", target, 10, 11)
    with pytest.raises(BlockingIOError):
        thin.DmThinPool(p.config, k)
    p.close()
    k.busy = True
    q = thin.DmThinPool(p.config, k)
    assert q.state.get(i).phase == "quarantined" and k.ids == {b, i}
    q.close()
    k.busy = False
    r = thin.DmThinPool(p.config, k)
    assert k.ids == {b} and r.snapshot(b, "guest", target, 10, 11) > i


def test_ambiguous_create(env: Env) -> None:
    p, k, image, _ = env
    k.fail = "message"
    with pytest.raises(OSError):
        p.import_base(image)
    k.fail = ""
    assert p.sweep() == () and p.import_base(image) == 2
    assert not any(a[-1] == "delete 1" for a in k.history)


@pytest.mark.parametrize("dirty", [False, True])
def test_session(env: Env, dirty: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    p, k, image, node = env
    b = p.import_base(image)
    vm = FirecrackerInteractiveSession(
        "testvm",
        image.parent,
        Path("/bin/true"),
        image,
        image,
        1,
        128,
        None,
        jailer=Path("/bin/true"),
        jailer_uid=9876,
        jailer_gid=9876,
        cgroup_root=image.parent / "cg",
    )
    vm.run_dir.mkdir(parents=True)
    assert vm.stage_work_disk_thin(p, b) == vm.run_dir / "work.ext4"
    node.assert_called_once()
    target = vm.run_dir / "work.ext4"
    remove = Mock(return_value=False)
    if dirty:
        assert vm.cgroup_dir
        vm.cgroup_dir.mkdir(parents=True, exist_ok=True)
        (vm.cgroup_dir / "cgroup.events").write_text("populated 0\n")
        (vm.cgroup_dir / "cgroup.procs").write_text("")
        monkeypatch.setattr("swarmlab.sandbox.firecracker._remove_empty_cgroup", remove)
        k.busy = True
        target.touch()
        real_lstat = Path.lstat

        def fake_lstat(path: Path) -> os.stat_result:
            if path == target:
                return Mock(st_mode=stat.S_IFBLK, st_rdev=os.makedev(253, 2))
            return real_lstat(path)

        monkeypatch.setattr(Path, "lstat", fake_lstat)
        k.history.clear()
    vm.close()
    assert vm.teardown_clean != dirty and remove.called == dirty
    assert k.ids == {b, 2} and p.state.get(b).refs == 1
    if not dirty:
        assert p.sweep() == (2,)
    if dirty:
        assert target.exists() and not k.history
        assert not p.sweep() and p.state.get(2).phase == "quarantined"
        k.busy = False
        assert (
            p.sweep() == (2,) and not target.exists() and not p.nodes and p.state.get(b).refs == 0
        )
        assert "swl-test-2" not in k.maps and not any(d.owner for d in p.state.devices)
    assert k.ids == {b}


@pytest.mark.parametrize(
    "field",
    ["refs", "owner", "phase", "id", "next_id", "nodes", "confirmed", "sizes", "unknown", "parent"],
)
def test_invalid_journal(env: Env, field: str) -> None:
    p, k, image, _ = env
    b = p.import_base(image)
    p.snapshot(b, "guest", image.parent / "work.ext4", 10, 11)
    p.snapshot(b, "second", image.parent / "second" / "work.ext4", 10, 11)
    p.close()
    raw = json.loads(p.path.read_text())
    base, child, other = raw["devices"]
    match field:
        case "refs":
            base["refs"] = 0
        case "owner":
            other["owner"] = child["owner"]
        case "phase":
            child["phase"] = "unknown"
        case "id":
            base["id"] = True
        case "next_id":
            raw[field] = 3
        case "nodes":
            raw[field].pop("3")
        case "confirmed":
            raw[field].remove(2)
        case "sizes":
            raw[field]["1"] = 0
        case "unknown":
            raw[field] = 0
        case "parent":
            child[field] = 99
        case _:
            raise AssertionError(field)
    p.path.write_text(json.dumps(raw))
    k.busy = True
    k.history.clear()
    with pytest.raises(ValueError):
        thin.DmThinPool(p.config, k)
    assert not k.history


@pytest.mark.parametrize("missing", [False, True])
def test_bad_mapper(env: Env, missing: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    p, k, image, _ = env
    monkeypatch.undo()
    original = thin.block_id

    def probe(path: Path) -> int:
        return original(image.with_name("missing") if missing else image)

    monkeypatch.setattr(thin, "block_id", probe)
    with pytest.raises((ValueError, FileNotFoundError)):
        p.import_base(image)
    assert not k.ids and not p.state.devices and not any(a[0] == "dd" for a in k.history)


def test_stale_node(env: Env) -> None:
    p, k, image, _ = env
    k.maps["swl-test-1-2"] = "other"
    b = p.import_base(image)
    node = image.parent / "work.ext4"
    i = p.snapshot(b, "guest", node, 10, 11)
    node.write_text("foreign")
    p.close()
    q = thin.DmThinPool(p.config, k)
    assert q.state.get(i).phase == "quarantined" and node.read_text() == "foreign"
    node.unlink()
    assert q.sweep() == (i,)


@pytest.mark.parametrize("absent", [False, True])
def test_unreadable_node_keeps_mapping(
    env: Env, absent: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    p, k, image, _ = env
    b = p.import_base(image)
    node = image.parent / "work.ext4"
    i = p.snapshot(b, "guest", node, 10, 11)
    p.enqueue_retirement(i)
    if absent:
        assert not os.path.lexists(node)
        assert p.sweep() == (i,) and k.ids == {b}
        return
    node.touch()
    path_lstat, os_lstat = Path.lstat, os.lstat

    def block(path: Path) -> os.stat_result:
        if path == node:
            return Mock(st_mode=stat.S_IFBLK, st_rdev=os.makedev(253, i))
        return path_lstat(path)

    def unreadable(path: str | Path) -> os.stat_result:
        if Path(path) == node:
            raise OSError(errno.EIO, "injected")
        return os_lstat(path)

    monkeypatch.setattr(Path, "lstat", block)
    k.history.clear()
    with monkeypatch.context() as patch:
        patch.setattr(os, "lstat", unreadable)
        for _ in range(2):
            assert p.sweep() == ()
            assert node.exists() and p.name(i) in k.maps and k.ids == {b, i}
            assert p.state.get(i).phase == "quarantined" and p.state.get(b).refs == 1
    assert not any(args[1] in ("remove", "message") for args in k.history)
    assert p.sweep() == (i,)
    assert not node.exists() and p.name(i) not in k.maps and k.ids == {b}


def test_integer_boundary(env: Env) -> None:
    p, k, image, _ = env
    p.import_base(image)
    before = p.path.read_bytes()
    with pytest.raises(ValueError):
        p.snapshot(True, "a", image.with_name("work.ext4"), 10, 11)
    with pytest.raises(ValueError):
        thin.advance(p.state, "snap", True, "a")
    with pytest.raises(ValueError):
        thin.advance(p.state, "teardown", True)
    with pytest.raises(ValueError):
        thin.advance(thin.State(True), "base")
    p.sizes[1] = True
    with pytest.raises(ValueError):
        p.save(p.state)
    assert p.path.read_bytes() == before and k.ids == {1}


def test_roundtrip(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    p, _, image, _ = env
    save = p.save

    def checked(state: thin.State) -> None:
        save(state)
        assert p.decode(p.path.read_bytes()) == (p.identity, state, p.confirmed, p.sizes, p.nodes)

    monkeypatch.setattr(p, "save", checked)
    b = p.import_base(image)
    i = p.snapshot(b, "a", image.with_name("work.ext4"), 10, 11)
    assert p.release(i) and p.release(b)


@pytest.mark.parametrize("fifo", [True, False])
def test_regular_journal(env: Env, fifo: bool) -> None:
    p, k, image, _ = env
    p.close()
    saved = p.path.rename(image.with_name("saved"))
    if fifo:
        os.mkfifo(p.path)
    else:
        p.path.symlink_to(saved)
    with pytest.raises((OSError, ValueError)):
        thin.DmThinPool(p.config, k)


@pytest.mark.parametrize("mapper", [True, False])
def test_verify_before_active(env: Env, mapper: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    p, k, image, node = env
    b = p.import_base(image)
    save = Mock(wraps=p.save)
    monkeypatch.setattr(p, "save", save)
    if mapper:
        monkeypatch.setattr(thin, "block_id", Mock(return_value=os.makedev(253, 1)))
    else:
        monkeypatch.setattr(
            Path, "lstat", Mock(return_value=Mock(st_mode=stat.S_IFBLK, st_rdev=os.makedev(253, 1)))
        )
    with pytest.raises(ValueError, match="mismatch"):
        p.snapshot(b, "a", image.with_name("work.ext4"), 10, 11)
    assert node.call_count == int(not mapper)
    assert all(d.phase != "active" for call in save.call_args_list for d in call.args[0].devices)
    assert k.ids == {b} and not p.state.get(b).refs


def test_foreign_sibling(env: Env) -> None:
    p, k, image, _ = env
    b = p.import_base(image)
    for owner in ("a", "b"):
        p.retire(p.snapshot(b, owner, image.parent / owner / "work.ext4", 10, 11))
    k.maps[p.name(2)] = "foreign"
    assert p.sweep() == (3,)
    assert p.state.get(2).phase == "quarantined" and k.ids == {1, 2}


def test_capture_block_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from swarmlab.sandbox.firecracker import FirecrackerSnapshotPool

    vm = Mock(run_dir=tmp_path)
    monkeypatch.setattr(Path, "stat", Mock(return_value=Mock(st_mode=stat.S_IFBLK)))
    with pytest.raises(ValueError, match="block device"):
        FirecrackerSnapshotPool._snapshot(Mock(), vm, "key", "digest")
    vm.api.assert_not_called()


@pytest.mark.parametrize(
    "args",
    [
        ["--thin-pool", "bad/name", "--thin-journal", "/tmp/j", "--thin-base", "1"],
        ["--thin-pool", "test"],
        ["--thin-base", "1"],
        ["--thin-pool", "test", "--thin-journal", "relative", "--thin-base", "1"],
    ],
)
def test_worker_thin_cli_requires_complete_flags(args: list[str]) -> None:
    from swarmlab.cluster import worker_daemon as worker

    with pytest.raises(SystemExit) as exc:
        worker.main(args)
    assert exc.value.code == 2


@pytest.mark.parametrize(
    "mode",
    [
        "copy",
        "identity",
        "size",
        "thin",
        "policy",
        "pressure",
        "offline",
        "nodev",
        "unpack",
        "repo",
        "shutdown",
        "reaper_shutdown",
        "http_shutdown",
        "busy_shutdown",
        "final_error",
        "stall",
        "early_stall",
        "late_stall",
        "waiting_sweep",
        "blocked",
    ],
)
def test_worker_thin_lifecycle(env: Env, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    from swarmlab.cluster import worker_daemon as worker
    from swarmlab.sandbox import firecracker as fc

    p, k, image, node = env
    base = p.import_base(image)
    if mode != "size":
        p.sizes[base] = 512 * 2048
        p.save(p.state)
    root = image.parent
    if mode == "repo":
        p.import_base(image)
    if mode in ("thin", "blocked", "stall"):
        p.snapshot(base, "old", root / "work.ext4", 123, 123)
    p.close()
    if mode == "identity":
        k.maps["test"] = "changed"
    monkeypatch.setattr(FirecrackerInteractiveSession, "validate_thin_policy", Mock())

    def reopen(config: thin.ThinPoolConfig, *, initialize: bool) -> thin.DmThinPool:
        assert not initialize
        return thin.DmThinPool(config, k, initialize=initialize)

    monkeypatch.setattr(worker, "DmThinPool", reopen)
    pool = fc.FirecrackerSnapshotPool(
        root, jailer_bin=Path("/bin/true"), lock_dir=root / "locks", cgroup_root=root / "cg"
    )
    daemon = worker.ClusterWorkerDaemon(
        max_sessions=2,
        port=0,
        token="a" * 40,
        pool=pool,
        thin_config=None if mode == "copy" else (p.config, base),
    )
    try:
        if mode == "nodev":
            vfs = Mock(return_value=Mock(f_flag=os.ST_NODEV))
            monkeypatch.setattr(os, "statvfs", vfs)
            with pytest.raises(RuntimeError, match="nodev"):
                daemon.start()
            vfs.assert_called_with(root / "run")
            return
        if mode in ("identity", "size"):
            with pytest.raises(ValueError, match=r"pool changed|invalid thin work base"):
                daemon.start()
            assert daemon.thin is None and not daemon.thread.is_alive()
            return
        if mode in ("blocked", "stall"):
            daemon.thin_interval = 0.025
        if mode == "reaper_shutdown":
            daemon.idle_seconds = 0.2
        daemon.start()
        if mode in ("reaper_shutdown", "http_shutdown", "busy_shutdown"):
            assert daemon.thin
            guard = daemon.thin[0].guard
            daemon.thin_shutdown_s = 0.2
            http_entered, poll_entered, resume = (
                threading.Event(),
                threading.Event(),
                threading.Event(),
            )
            uid, _ = pool._alloc_uid_gid()
            daemon.pins = worker.Pool((1,)).reserve(1, 1).activate(1)

            def hold(entered: threading.Event) -> dict[str, str]:
                entered.set()
                try:
                    assert resume.wait(4)
                    return {"diff": ""}
                finally:
                    pool._release_uid(uid)
                    daemon.pins = daemon.pins.release(1, clean=True)

            enforcer, busy = Mock(), Mock()
            sid = "b" * 32
            with ThreadPoolExecutor(1) as tickets, socket.socket() as client:
                enforcer.pool = tickets
                if mode == "reaper_shutdown":
                    enforcer.poll.side_effect = lambda: hold(poll_entered)
                    monkeypatch.setattr(daemon, "ticket_enforcer", enforcer)
                elif mode == "http_shutdown":
                    monkeypatch.setattr(daemon, "ticket_enforcer", enforcer)

                    def finish_request(*args: object) -> None:
                        hold(http_entered)

                    monkeypatch.setattr(daemon.server, "finish_request", finish_request)
                    client.connect(("127.0.0.1", daemon.port))
                else:
                    daemon._acquire(verify=False)
                    busy.git_diff.side_effect = lambda: hold(http_entered)
                    daemon.sessions[sid] = worker._Slot(busy, 1, 0)
                    client.settimeout(2)
                    client.connect(("127.0.0.1", daemon.port))
                    client.sendall(
                        (
                            f"POST /v1/sessions/{sid}/diff HTTP/1.0\r\n"
                            f"X-Swarmlab-Worker-Token: {'a' * 40}\r\n\r\n"
                        ).encode()
                    )
                try:
                    assert (poll_entered if mode == "reaper_shutdown" else http_entered).wait(1)
                    idle = Mock()
                    daemon._acquire(verify=False)
                    daemon.sessions["idle"] = worker._Slot(idle, 1, 0)
                    start = time.monotonic()
                    daemon.close()
                    assert time.monotonic() - start < 0.8
                    assert not daemon.wait_closed(0)
                    idle.close.assert_called_once()
                    busy.close.assert_not_called()
                    assert set(daemon.sessions) == ({sid} if mode == "busy_shutdown" else set())
                    assert not daemon.reaper.is_alive()
                    assert not guard.closed and pool._namespace_lock_fd is not None
                    assert pool._uid_lease_fd is not None and uid in pool._used_uids
                    assert daemon.pins.live == {1}
                    enforcer.close.assert_not_called()
                finally:
                    resume.set()
                assert daemon.wait_closed(2)
                assert guard.closed and pool._namespace_lock_fd is None
                assert pool._uid_lease_fd is None and uid not in pool._used_uids
                assert daemon.pins.free == {1}
                if mode == "busy_shutdown":
                    assert b"200 OK" in client.recv(1024)
                    busy.close.assert_called_once()
                    assert not daemon.sessions and not daemon._admitted_sessions
                else:
                    enforcer.close.assert_called_once()
            return
        if mode == "copy":
            assert "thin_pool_enabled" not in daemon._health()
            return
        if mode in ("shutdown", "final_error"):
            first, second = Mock(), Mock()
            if mode == "shutdown":
                first.close.side_effect = RuntimeError("first close")
            for sid, guest in [("first", first), ("second", second)]:
                daemon._acquire(verify=False)
                daemon.sessions[sid] = worker._Slot(guest, 1, 0)
            assert daemon.thin
            guard = daemon.thin[0].guard
            failure = mode == "final_error"
            sweep_final = Mock(
                side_effect=RuntimeError("final sweep") if failure else None,
                wraps=daemon.thin[0].sweep,
            )
            monkeypatch.setattr(daemon.thin[0], "sweep", sweep_final)
            with pytest.raises(RuntimeError, match="final sweep" if failure else "first close"):
                daemon.close()
            sweep_final.assert_called_once()
            second.close.assert_called_once()
            assert guard.closed and not daemon.sessions and daemon.thin is None
            return
        assert daemon.thin and k.ids == {base}
        with pytest.raises(BlockingIOError):
            thin.DmThinPool(p.config, k)
        assert daemon._health()["thin_pool_work_mib"] == 512
        k.status = STATUS.replace("2/100", "85/100")
        daemon._refresh_thin_health()
        assert daemon._health()["thin_pool_high_watermark"] is True
        with pytest.raises(worker._HTTPError, match="watermark") as exc:
            daemon._create(worker._Create())
        assert exc.value.code == 429
        k.status = STATUS
        with pytest.raises(worker._HTTPError, match="work_mib"):
            daemon._create(worker._Create(work_mib=64))
        files = dict.fromkeys(["firecracker", "jailer", "kernel", "rootfs"], Path("/bin/true"))
        monkeypatch.setattr(
            pool, "_pin_artifacts", Mock(return_value=Mock(files=files, digest="a" * 64))
        )
        monkeypatch.setattr(pool, "pending_artifact_stage_mib", Mock(return_value=0))
        reserve = Mock(return_value=(0, 0))
        monkeypatch.setattr(daemon, "_reserve_resources", reserve)

        def launch(vm: FirecrackerInteractiveSession) -> None:
            vm.run_dir.mkdir(parents=True)
            vm._vmm_pid = 42

        monkeypatch.setattr(FirecrackerInteractiveSession, "launch", launch)
        monkeypatch.setattr(fc, "_read_cgroup_procs", Mock(return_value=[42]))
        policy = Mock(side_effect=OSError("policy failed") if mode == "policy" else None)
        monkeypatch.setattr(fc.subprocess, "run", policy)
        boot = Mock()
        monkeypatch.setattr(FirecrackerInteractiveSession, "boot", boot)
        monkeypatch.setattr(FirecrackerInteractiveSession, "ready", Mock())
        monkeypatch.setattr(
            FirecrackerInteractiveSession, "exec", Mock(return_value=Mock(exit_code=0))
        )
        if mode in ("pressure", "offline"):
            monkeypatch.setattr(
                daemon.thin[0],
                "high",
                Mock(side_effect=[False, True if mode == "pressure" else RuntimeError("offline")]),
            )
            with pytest.raises(worker._HTTPError) as denied:
                daemon._create(worker._Create())
            assert denied.value.code == (429 if mode == "pressure" else 503)
            assert k.ids == {base}
            return
        if mode in ("early_stall", "late_stall", "waiting_sweep"):
            storage = daemon.thin[0]
            daemon.urls = frozenset(["https://example.org/repo"])
            warm, cold = [
                worker._Create(repo_url="https://example.org/repo", base_sha=x * 40) for x in "ab"
            ]

            def build_image(*args: object) -> int:
                return storage.import_base(image)

            build = Mock(side_effect=build_image)
            monkeypatch.setattr(daemon, "_build_base", build)
            with daemon._session_workspace(warm):
                pass
            requests = [worker._Create(), warm, cold]
            entered, resume = threading.Event(), threading.Event()

            def wedge() -> None:
                storage.set_maintenance_thread(threading.get_ident())
                with storage.lock:
                    entered.set()
                    assert resume.wait(5)

            def slow(args: list[str]) -> str:
                if args[-1].startswith("create_snap ") and not entered.is_set():
                    entered.set()
                    assert resume.wait(5)
                return k(args)

            waiting = threading.Event()

            def sweep_waiter() -> None:
                storage.set_maintenance_thread(threading.get_ident())
                waiting.set()
                storage.sweep()

            with ThreadPoolExecutor(5) as workers:
                if mode == "waiting_sweep":
                    monkeypatch.setattr(storage, "run", slow)
                    first = workers.submit(storage.snapshot, base, "old", root / "work.ext4", 2, 2)
                    try:
                        assert entered.wait(2)
                        sweep_job = workers.submit(sweep_waiter)
                        assert waiting.wait(2)
                        jobs = [workers.submit(daemon._create, req) for req in requests[:2]]
                        time.sleep(0.8)
                        assert not any(job.done() for job in jobs)
                    finally:
                        resume.set()
                    sweep_job.result()
                    assert all(job.result()["session_id"] for job in jobs)
                    assert storage.release(first.result())
                    return
                if mode == "late_stall":
                    # Model a lease acquired immediately after the advisory check.
                    monkeypatch.setattr(storage, "check_maintenance_progress", Mock())
                stalled = workers.submit(wedge)
                try:
                    assert entered.wait(2)
                    for req in requests:
                        with pytest.raises(worker._HTTPError) as denied:
                            workers.submit(daemon._create, req).result(timeout=1.5)
                        assert denied.value.code == 503
                        assert isinstance(denied.value.__cause__, worker.ThinUnavailable)
                        assert not daemon._admitted_sessions and not daemon._reserved_mem_mib
                        assert len(daemon._bases) == 1
                        assert not next(iter(daemon._bases.values())).pins
                    assert build.call_count == (2 if mode == "late_stall" else 1)
                finally:
                    resume.set()
                    stalled.result()
            return
        if mode == "repo":
            assert k.ids == {base}
            assert daemon._health()["thin_pool_bases"] == 1
            storage = daemon.thin[0]

            def import_repo(*args: object) -> int:
                return storage.import_base(image)

            build = Mock(side_effect=import_repo)
            monkeypatch.setattr(daemon, "_build_base", build)
            monkeypatch.setattr(
                daemon, "_mirror_source", Mock(return_value=("file:///mirror", "a" * 40))
            )
            guest = Mock(side_effect=AssertionError("no git init or transfer"))
            monkeypatch.setattr(FirecrackerInteractiveSession, "exec", guest)
            for _ in range(2):
                daemon._create(worker._Create(repo_path="mirror", work_mib=64))
            build.assert_called_once()
            guest.assert_not_called()
            assert storage.state.get(3).refs == 2
            return
        if mode == "unpack":
            workspace = root / "repo"
            workspace.mkdir()
            (workspace / ".hidden").write_text("hello")
            monkeypatch.setattr(
                daemon, "_workspace", Mock(return_value=nullcontext((workspace, None, "source")))
            )

            def guest_exec(cmd: str, *, rpc_limit: float) -> Mock:
                return Mock(exit_code=int(cmd.startswith("tar ")))

            monkeypatch.setattr(
                FirecrackerInteractiveSession,
                "exec",
                Mock(side_effect=guest_exec),
            )
            with pytest.raises(RuntimeError, match="unpack"):
                daemon._create(worker._Create())
            daemon.thin[0].sweep()
            assert not daemon.sessions and k.ids == {base} and not daemon._admitted_sessions
            return
        if mode == "policy":
            with pytest.raises(OSError, match="policy failed"):
                daemon._create(worker._Create())
            daemon.thin[0].sweep()
            boot.assert_not_called()
            assert k.ids == {base}
            return
        response = daemon._create(worker._Create())
        sid = str(response["session_id"])
        assert (
            reserve.call_args.args[1] == 0
            and not reserve.call_args.kwargs["include_snapshot_cache"]
        )
        assert daemon.sessions[sid].work_mib == 0
        assert policy.call_args.args[0][-2:] == ["253", "3"]
        daemon._refresh_thin_health()
        assert node.call_count == 2 and daemon._health()["thin_pool_active"] == 1
        storage = daemon.thin[0]
        if mode in ("blocked", "stall"):
            entered, resume = threading.Event(), threading.Event()
            sweep = storage.sweep

            def blocked() -> tuple[int, ...]:
                with storage.lock:
                    entered.set()
                    assert resume.wait(3)
                    return sweep()

            calls = Mock(side_effect=blocked)
            monkeypatch.setattr(storage, "sweep", calls)
            assert entered.wait(1)
            if mode == "stall":
                with ThreadPoolExecutor(1) as admissions:
                    with pytest.raises(worker._HTTPError) as unavailable:
                        admissions.submit(daemon._create, worker._Create()).result(timeout=1)
                    assert unavailable.value.code == 503
                    assert isinstance(unavailable.value.__cause__, worker.ThinUnavailable)
                    assert daemon._admitted_sessions == 1
                daemon.thin_shutdown_s = 0.15
                enforcer = Mock()
                monkeypatch.setattr(daemon, "ticket_enforcer", enforcer)
                with ThreadPoolExecutor(1) as executor:
                    try:
                        executor.submit(daemon.close).result(timeout=0.8)
                        assert not daemon.sessions and not daemon._admitted_sessions
                        assert 3 in storage._pending and daemon.maintenance.is_alive()
                        enforcer.close.assert_not_called()
                        assert (
                            pool._namespace_lock_fd is not None and pool._uid_lease_fd is not None
                        )
                        rival = fc.FirecrackerSnapshotPool(
                            root, lock_dir=root / "locks", cgroup_root=root / "cg"
                        )
                        with pytest.raises(RuntimeError, match="namespace is locked"):
                            rival.acquire_namespace_lock()
                        with pytest.raises(BlockingIOError):
                            thin.DmThinPool(p.config, k)
                    finally:
                        resume.set()
                assert daemon.wait_closed(2)
                assert not daemon.maintenance.is_alive() and k.ids == {base}
                assert storage.guard.closed and daemon.thin is None
                assert pool._namespace_lock_fd is None and pool._uid_lease_fd is None
                enforcer.close.assert_called_once()
                thin.DmThinPool(p.config, k).close()
                return
            daemon.sessions[sid].touched = -10000
            reclaim = Mock(wraps=pool.reclaim_quarantined_uids)
            monkeypatch.setattr(pool, "reclaim_quarantined_uids", reclaim)
            daemon.pins = worker.Pool((1,), quarantine=frozenset({1}))
            monkeypatch.setattr(pool, "take_swept_pins", Mock(return_value=[1]))
            tickets = Mock()
            tickets.pool.submit.return_value.result.side_effect = RuntimeError("poll")
            monkeypatch.setattr(daemon, "ticket_enforcer", tickets)
            with ThreadPoolExecutor(1) as executor:
                try:
                    executor.submit(daemon._reap_once).result(timeout=0.75)
                    assert not daemon.sessions and not daemon._admitted_sessions
                    assert not daemon.pins.quarantine and daemon._thin_health()
                    tickets.pool.submit.assert_called_once_with(tickets.poll)
                    reclaim.assert_called_once()
                    assert not resume.wait(0.1) and calls.call_count == 1
                    assert k.ids == {base, 3}
                finally:
                    resume.set()
                executor.submit(daemon.close).result(timeout=2)
            assert not daemon.maintenance.is_alive() and k.ids == {base}
            return
        k.busy = True
        daemon._delete(sid)
        storage.sweep()
        daemon._refresh_thin_health()
        assert daemon._health()["thin_pool_quarantined"] == 1
        with monkeypatch.context() as patch:
            patch.setattr(storage, "dm", Mock(side_effect=OSError))
            daemon._refresh_thin_health()
            patch.setattr(storage, "lock", None)
            assert daemon._thin_health()["thin_pool_offline"]
            assert daemon._thin_health()["thin_pool_high_watermark"]
        k.busy = False
        storage.sweep()
        daemon._refresh_thin_health()
        assert not daemon._thin_health()["thin_pool_offline"]
        assert not daemon._thin_health()["thin_pool_high_watermark"]
        assert k.ids == {base}
        with monkeypatch.context() as patch:
            patch.setattr(os, "fsync", Mock(side_effect=OSError))
            with pytest.raises(OSError):
                storage.save(storage.state)
        for _ in range(2):
            daemon._refresh_thin_health()
            assert storage.failed and daemon._thin_health()["thin_pool_offline"]
            assert daemon._thin_health()["thin_pool_high_watermark"]
    finally:
        daemon.close()
    assert daemon.thin is None


@pytest.mark.parametrize("fault", ["none", "chunk", "host", "deadline", "slow"])
def test_workspace_stream(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    data = os.urandom(512 * 1024)
    (tmp_path / ".hidden").write_bytes(data)
    (tmp_path / "link").symlink_to(".hidden")
    vm = Mock()
    vm.exec.side_effect = [Mock(exit_code=0), Mock(exit_code=1)] if fault == "chunk" else None
    vm.exec.return_value.exit_code = 0
    children: list[subprocess.Popen[bytes] | subprocess.Popen[str]] = []
    launch = subprocess.Popen

    def record(*args: object, **kwargs: object) -> subprocess.Popen[bytes] | subprocess.Popen[str]:
        child = launch(*args, **kwargs)  # type: ignore[call-overload]
        children.append(child)
        return child

    monkeypatch.setattr(subprocess, "Popen", record)
    if fault == "slow":
        from swarmlab.sandbox import firecracker as fc

        clock = Mock()
        clock.monotonic.return_value = 0.0
        monkeypatch.setattr(fc, "time", clock)

        def slow(cmd: str, *, rpc_limit: float) -> Mock:
            assert cmd.startswith("echo ")
            clock.monotonic.return_value += 0.6
            return Mock(exit_code=0)

        vm.exec.side_effect = slow
        with pytest.raises(TimeoutError, match="deadline"):
            FirecrackerInteractiveSession.populate_thin_workspace(vm, tmp_path, timeout_s=1)
        assert vm.exec.call_count == 3
        assert vm.exec.call_args_list[1].kwargs["rpc_limit"] == 0.4
    elif fault == "deadline":
        with pytest.raises(TimeoutError, match="deadline"):
            FirecrackerInteractiveSession.populate_thin_workspace(vm, tmp_path, timeout_s=0)
        vm.exec.assert_not_called()
    elif fault == "none":
        FirecrackerInteractiveSession.populate_thin_workspace(vm, tmp_path)
    else:
        with pytest.raises(RuntimeError, match="transfer" if fault == "chunk" else "unpack"):
            FirecrackerInteractiveSession.populate_thin_workspace(
                vm, tmp_path / "missing" if fault == "host" else tmp_path
            )
    assert len(children) == 1 and children[0].returncode is not None
    archive = bytearray()
    if fault in ("chunk", "slow"):
        assert vm.exec.call_args.args[0].startswith("rm -f /tmp/.stage-")
    assert all("/work/repo/.stage-" not in call.args[0] for call in vm.exec.call_args_list)
    for call in vm.exec.call_args_list:
        cmd = call.args[0]
        assert (
            len(json.dumps({"cmd": cmd, "cwd": "/work/repo", "timeout": 120}).encode() + b"\n")
            <= 65536
        )
        if cmd.startswith("echo "):
            archive.extend(base64.b64decode(cmd.split()[1]))
    if fault == "none":
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            assert tar.getmember("./link").issym()
            hidden = tar.extractfile("./.hidden")
            assert hidden and hidden.read() == data
        assert vm.exec.call_args.args[0].startswith("tar -xzf ")
    elif fault == "chunk":
        assert vm.exec.call_count == 3
    else:
        assert all(call.args[0].startswith(("echo ", "rm -f ")) for call in vm.exec.call_args_list)


@pytest.mark.skipif(
    not shutil.which("cc") or not Path("/usr/include/linux/bpf.h").exists(),
    reason="Linux C toolchain required",
)
def test_policy_cli(tmp_path: Path) -> None:
    binary = tmp_path / "policy"
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-pedantic",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wconversion",
            "scripts/thin_device_policy.c",
            "-o",
            binary,
        ],
        check=True,
    )
    for major, minor in [
        ("", "1"),
        ("-1", "1"),
        ("1", "2x"),
        ("4096", "0"),
        ("1", "1048576"),
        ("1", "9" * 40),
        (" 1", "2"),
    ]:
        assert subprocess.run([binary, tmp_path / "missing", major, minor]).returncode == 2
    assert subprocess.run([binary, tmp_path / "missing", "253", "3"]).returncode == 1


@pytest.mark.parametrize(
    "fault", ["ok", "symlink", "owner", "dir-write", "file-write", "directory", "noexec"]
)
def test_validate_thin_policy(monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    from swarmlab.sandbox.firecracker import THIN_POLICY

    def info(path: Path) -> Mock:
        mode = stat.S_IFREG if path == THIN_POLICY else stat.S_IFDIR
        if path == THIN_POLICY.parent:
            if fault == "symlink":
                mode = stat.S_IFLNK
            if fault == "dir-write":
                mode |= 0o020
        if path == THIN_POLICY:
            if fault == "directory":
                mode = stat.S_IFDIR
            if fault == "file-write":
                mode |= 0o002
        return Mock(st_mode=mode | 0o755, st_uid=int(fault == "owner"))

    with monkeypatch.context() as patch:
        patch.setattr(Path, "lstat", info)
        patch.setattr(os, "access", Mock(return_value=fault != "noexec"))
        if fault == "ok":
            FirecrackerInteractiveSession.validate_thin_policy()
        else:
            with pytest.raises(RuntimeError, match="untrusted"):
                FirecrackerInteractiveSession.validate_thin_policy()


def test_maintenance_backoff() -> None:
    from swarmlab.cluster import worker_daemon as worker

    daemon = Mock(thin_interval=1, thin=(Mock(), 1))
    daemon._thin_status = {}
    daemon.stop_event.wait.side_effect = [False, False, True]
    daemon.stop_event.is_set.return_value = False
    daemon.thin[0].sweep.side_effect = [RuntimeError("fault"), TimeoutError()]
    worker.ClusterWorkerDaemon._maintain_thin(daemon)
    assert [c.args[0] for c in daemon.stop_event.wait.call_args_list] == [1, 2, 1]
    daemon._refresh_thin_health.assert_called_once()


def test_sweep_cursor(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    p, _, image, _ = env
    b = p.import_base(image)
    p.enqueue_retirement(999)
    for owner in ("first", "second"):
        p.enqueue_retirement(p.snapshot(b, owner, image.parent / owner / "work.ext4", 10, 11))
    attempt = Mock(side_effect=TimeoutError)
    monkeypatch.setattr(p, "_release", attempt)
    for _ in range(2):
        with pytest.raises(TimeoutError):
            p.sweep()
    assert not p._pending and [c.args[0] for c in attempt.call_args_list] == [2, 3]


def test_subprocess_shutdown(tmp_path: Path) -> None:
    from swarmlab.sandbox.firecracker import FirecrackerSnapshotPool

    ramdisk = tmp_path / "ramdisk"
    repos = tmp_path / "repos"
    ramdisk.mkdir()
    repos.mkdir()

    script = """
import os, sqlite3, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from swarmlab.cluster import worker_daemon as worker
from swarmlab.cluster.worker_ticket import TicketEnforcer
from swarmlab.sandbox import firecracker

root = Path(sys.argv[1])
ramdisk = root / 'ramdisk'
repos = root / 'repos'
os.environ['SWARMLAB_WORKER_TOKEN'] = 'a' * 40
real_pool = worker.FirecrackerSnapshotPool
real_digest = firecracker._digest
digest_checked = False

def make_pool(*args, **kwargs):
    assert kwargs['ramdisk'] == ramdisk, kwargs
    assert kwargs['rootfs_path'] == ramdisk / 'flashprove-rootfs.ext4', kwargs
    assert kwargs['kernel_path'] == ramdisk / 'vmlinux-6.1.102', kwargs
    return real_pool(
        *args,
        **kwargs,
        firecracker_bin=ramdisk / 'firecracker',
        jailer_bin=ramdisk / 'jailer',
        lock_dir=root / 'locks',
        cgroup_root=root / 'cg',
    )

def guarded_digest(files, config, *, executable_indices=frozenset()):
    global digest_checked
    digest_checked = True
    resolved_root = root.resolve()
    for path in files:
        assert Path(path).resolve(strict=False).is_relative_to(resolved_root), path
    return real_digest(files, config, executable_indices=executable_indices)

class Tickets(TicketEnforcer):
    def __init__(self):
        self.pool = ThreadPoolExecutor(1)
        self.s = SimpleNamespace(db=self.pool.submit(sqlite3.connect, root/'db').result())
    def poll(self):
        (root/'entered').touch()
        while not (root/'resume').exists():
            time.sleep(0.01)
    def close(self):
        super().close()
        (root/'closed').touch()

class Worker(worker.ClusterWorkerDaemon):
    def start(self):
        assert self.pool.ramdisk == ramdisk.resolve()
        assert self.pool.rootfs == ramdisk / 'flashprove-rootfs.ext4'
        assert self.pool.kernel == ramdisk / 'vmlinux-6.1.102'
        assert self.backend.rootfs_path == ramdisk / 'flashprove-rootfs.ext4'
        assert self.repo_root == repos.resolve()
        self.thin_shutdown_s = 0.15
        self.idle_seconds = 0.2
        self.ticket_enforcer = Tickets()
        super().start()
        assert digest_checked
    def close(self):
        super().close()
        (root/'bounded').touch()

with (
    patch.object(worker, 'RAMDISK', root / 'forbidden-default-ramdisk'),
    patch.object(firecracker, '_digest', guarded_digest),
    patch.object(worker, 'FirecrackerSnapshotPool', side_effect=make_pool),
    patch.object(worker, 'ClusterWorkerDaemon', Worker),
):
    raise SystemExit(
        worker.main(['--port', '0', '--ramdisk', str(ramdisk), '--repo-root', str(repos)])
    )
"""
    rival = FirecrackerSnapshotPool(
        ramdisk,
        firecracker_bin=ramdisk / "firecracker",
        kernel_path=ramdisk / "vmlinux-6.1.102",
        rootfs_path=ramdisk / "flashprove-rootfs.ext4",
        jailer_bin=ramdisk / "jailer",
        lock_dir=tmp_path / "locks",
        cgroup_root=tmp_path / "cg",
    )
    with subprocess.Popen(
        [sys.executable, "-c", script, str(tmp_path)], stderr=subprocess.PIPE
    ) as child:

        def marker(name: str) -> None:
            deadline = time.monotonic() + 8
            while not (tmp_path / name).exists():
                assert child.poll() is None, child.communicate()[1]
                assert time.monotonic() < deadline, name
                time.sleep(0.01)

        try:
            marker("entered")
            child.terminate()
            marker("bounded")
            with pytest.raises(subprocess.TimeoutExpired):
                child.wait(0.3)
            assert not (tmp_path / "closed").exists()
            with pytest.raises(RuntimeError, match="namespace is locked"):
                rival.acquire_namespace_lock()
        finally:
            (tmp_path / "resume").touch()
            try:
                _, stderr = child.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                raise
        assert child.returncode == 0 and b"Traceback" not in stderr, stderr
        assert (tmp_path / "closed").exists()
    rival.acquire_namespace_lock()
    rival.close()


@pytest.mark.parametrize("fail", [False, True])
def test_repo_flight(env: Env, monkeypatch: pytest.MonkeyPatch, fail: bool) -> None:
    from swarmlab.cluster import worker_daemon as w

    pool, kernel, image, _ = env
    operator = pool.import_base(image)
    daemon = object.__new__(w.ClusterWorkerDaemon)
    daemon.thin = pool, operator
    daemon._bases = {}
    daemon._base_lock = threading.Lock()
    url = "https://example.org/repo"
    daemon.urls = frozenset([url])
    req = w._Create(repo_url=url, base_sha="a" * 40)
    monkeypatch.setattr(w, "_MAX_REPO_BASES", 1)
    entered, resume = threading.Event(), threading.Event()

    def build(*args: object) -> int:
        entered.set()
        assert resume.wait(5)
        if fail:
            raise RuntimeError("pack failed")
        return pool.import_base(image)

    pack = Mock(side_effect=build)
    monkeypatch.setattr(daemon, "_build_base", pack)

    def use() -> int:
        with daemon._session_workspace(req) as (dest, sha, identity, thin_disk):
            assert dest is None and sha == req.base_sha and identity == url and thin_disk
            return thin_disk[1]

    with ThreadPoolExecutor(4) as executor:
        jobs = [executor.submit(use) for _ in range(4)]
        assert entered.wait(2)
        for _ in range(200):
            with daemon._base_lock:
                if next(iter(daemon._bases.values())).pins == 4:
                    break
            time.sleep(0.005)
        with daemon._base_lock:
            joined = next(iter(daemon._bases.values())).pins
        resume.set()
        assert joined == 4
        for job in jobs:
            if fail:
                with pytest.raises(RuntimeError, match="pack failed"):
                    job.result()
            else:
                assert job.result() == 2
    pack.assert_called_once()
    if fail:
        assert not daemon._bases
        fail = False
    assert use() == 2
    child = pool.snapshot(2, "test", image.parent / "work.ext4", 123, 123)
    req = req.model_copy(update={"work_mib": 64})
    with pytest.raises(w._HTTPError, match="busy"):
        use()
    assert pool.release(child)
    assert use() == 4 and kernel.ids == {operator, 4}
    pool.close()


@pytest.mark.skipif(not Path("/usr/sbin/debugfs").exists(), reason="needs e2fsprogs")
@pytest.mark.parametrize("cleanup_error", [False, True])
def test_pack_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cleanup_error: bool) -> None:
    from swarmlab.cluster import worker_daemon as w

    daemon = object.__new__(w.ClusterWorkerDaemon)
    daemon.pool = w.FirecrackerSnapshotPool(tmp_path)
    daemon._base_lock = threading.Lock()
    daemon.enforce_staging_mount = True
    daemon.max_staging_mib = 32
    daemon.max_staging_files = 2048
    mounted: list[Path] = []
    run = subprocess.run
    remove = w.shutil.rmtree

    def cleanup(path: str, **kwargs: object) -> None:
        if cleanup_error and Path(path).name.startswith("thin-pack-"):
            raise OSError("busy")
        remove(path, **kwargs)  # type: ignore[arg-type]

    def command(args: list[str], **kwargs: object) -> object:
        if Path(args[0]).name == "mount":
            assert "size=64m,nr_inodes=3072" in args[4]
            mounted.append(Path(args[-1]))
            return Mock(returncode=0)
        if Path(args[0]).name == "umount":
            assert mounted.pop() == Path(args[-1])
            return Mock(returncode=0)
        if Path(args[0]).name == "mke2fs":
            assert Path(args[-3]) == mounted[0] / "root"
            assert list(Path(args[-3]).iterdir()) == [mounted[0] / "root/repo"]
            assert not Path(args[-2]).is_relative_to(mounted[0])
        return run(args, **kwargs)  # type: ignore[call-overload]

    monkeypatch.setattr(w.shutil, "rmtree", cleanup)
    monkeypatch.setattr(subprocess, "run", command)
    release = Mock()
    monkeypatch.setattr(daemon, "_reserve_resources", Mock(return_value=(0, 96)))
    monkeypatch.setattr(daemon, "_release_resources", release)
    sha, source = "a" * 40, "file:///mirror"

    def checkout(req: w._Create, dest: Path) -> tuple[str, str]:
        assert req.base_sha == sha and mounted == [dest.parent]
        dest.mkdir()
        (dest / "hello").write_text("cow")
        return sha, source

    monkeypatch.setattr(daemon, "_checkout", checkout)

    def inspect(image: Path) -> int:
        assert image.stat().st_size == 32 << 20
        assert (
            subprocess.check_output(["/usr/sbin/debugfs", "-R", "cat /repo/hello", image]) == b"cow"
        )
        return 2

    pool = Mock()
    pool.high.return_value = False
    pool.maintenance_lock.return_value = threading.Lock()
    pool.import_base.side_effect = inspect
    assert (
        daemon._build_base(pool, w._Create(repo_path="mirror", work_mib=32), (source, sha, 32)) == 2
    )
    release.assert_called_once_with(0, 96)
    assert not mounted and bool(list(tmp_path.iterdir())) == cleanup_error
    assert not daemon.pool._staging


def test_import_does_not_block_cache(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    from swarmlab.cluster import worker_daemon as w

    pool, kernel, image, _ = env
    daemon = object.__new__(w.ClusterWorkerDaemon)
    daemon.thin = pool, pool.import_base(image)
    daemon._bases = {}
    daemon._base_lock = threading.Lock()
    url = "https://example.org/repo"
    daemon.urls = frozenset([url])
    a, b, c = [w._Create(repo_url=url, base_sha=x * 40) for x in "abc"]
    monkeypatch.setattr(w, "_MAX_REPO_BASES", 3)
    assert a.base_sha and b.base_sha and c.base_sha

    def build(*args: object) -> int:
        return pool.import_base(image)

    monkeypatch.setattr(daemon, "_build_base", build)
    with daemon._session_workspace(a):
        pass
    pinned = daemon._session_workspace(b)
    pinned.__enter__()
    entered, resume = threading.Event(), threading.Event()
    inspecting, joined = threading.Event(), threading.Event()

    def slow(args: list[str]) -> str:
        if args[0] == "dd":
            entered.set()
            assert resume.wait(5)
        return kernel(args)

    def use(req: w._Create = c) -> None:
        with daemon._session_workspace(req):
            pass

    monkeypatch.setattr(pool, "run", slow)
    with ThreadPoolExecutor(4) as executor:
        leader = executor.submit(use)
        try:
            assert entered.wait(2)
            flight = daemon._bases[url, c.base_sha, c.work_mib]
            result = flight.result.result
            lock = pool.maintenance_lock
            monkeypatch.setattr(flight.result, "result", lambda: joined.set() or result())
            monkeypatch.setattr(pool, "maintenance_lock", lambda: inspecting.set() or lock())
            eviction = executor.submit(use, w._Create(repo_url=url, base_sha="d" * 40))
            assert inspecting.wait(1)
            waiter = executor.submit(use)
            assert joined.wait(1)
            executor.submit(pinned.__exit__, None, None, None).result(timeout=1)
            assert daemon._bases[url, b.base_sha, b.work_mib].pins == 0
            with pytest.raises(w.ThinUnavailable, match="deadline"):
                eviction.result(timeout=2)
            assert daemon._bases[url, a.base_sha, a.work_mib].retiring is None
        finally:
            resume.set()
        leader.result()
        waiter.result()
    pool.close()


@pytest.mark.parametrize("fault", ["umount", "mirror"])
def test_pack_staging_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    from swarmlab.cluster import worker_daemon as w

    daemon = object.__new__(w.ClusterWorkerDaemon)
    daemon.pool = w.FirecrackerSnapshotPool(tmp_path)
    daemon.enforce_staging_mount = True
    daemon.max_staging_mib = 32
    daemon.max_staging_files = 2048
    monkeypatch.setattr(daemon, "_reserve_resources", Mock(return_value=(0, 96)))
    monkeypatch.setattr(daemon, "_release_resources", Mock())
    mounted: set[Path] = set()
    calls: list[str] = []
    remove = shutil.rmtree
    sha, source = "a" * 40, "file:///mirror"

    def cleanup(path: Path) -> None:
        assert path not in mounted
        remove(path)

    def checkout(req: w._Create, dest: Path) -> tuple[str, str]:
        assert dest.parent in mounted
        dest.mkdir()
        if fault == "mirror":
            mirror = dest.parent / ".mirror-leftover"
            mirror.mkdir()
            (mirror / "config").write_text("private")
        return sha, source

    def command(args: list[str], **kwargs: object) -> object:
        op = Path(args[0]).name
        calls.append(op)
        if op == "mount":
            mounted.add(Path(args[-1]))
        elif op == "mke2fs":
            raise subprocess.CalledProcessError(7, args)
        elif fault == "umount":
            assert ("-l" in args) == (calls.count("umount") == 2)
            raise subprocess.TimeoutExpired(args, 10)
        else:
            mounted.remove(Path(args[-1]))
        return Mock(returncode=0)

    def is_mount(path: Path) -> bool:
        return path in mounted

    monkeypatch.setattr(Path, "is_mount", is_mount)
    monkeypatch.setattr(shutil, "rmtree", cleanup)
    monkeypatch.setattr(daemon, "_checkout", checkout)
    monkeypatch.setattr(subprocess, "run", command)
    pool = Mock()
    req = w._Create(repo_path="mirror", work_mib=32)
    if fault == "umount":
        with pytest.raises(subprocess.CalledProcessError) as error:
            daemon._build_base(pool, req, (source, sha, 32))
        assert error.value.returncode == 7
        assert calls == ["mount", "mke2fs", "umount", "umount"]
        assert next(iter(mounted)).exists()
    else:
        with pytest.raises(w.MirrorError, match="unexpected files"):
            daemon._build_base(pool, req, (source, sha, 32))
        assert calls == ["mount", "umount"]
    pool.import_base.assert_not_called()
    assert not daemon.pool._staging


def test_warm_snapshot_burst(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    from swarmlab.cluster import worker_daemon as w

    pool, kernel, image, _ = env
    daemon = object.__new__(w.ClusterWorkerDaemon)
    daemon.thin = pool, pool.import_base(image)
    daemon._bases = {}
    daemon._base_lock = threading.Lock()
    url = "https://example.org/repo"
    daemon.urls = frozenset([url])
    req = w._Create(repo_url=url, base_sha="a" * 40)

    def build(*args: object) -> int:
        return pool.import_base(image)

    monkeypatch.setattr(daemon, "_build_base", build)
    with daemon._session_workspace(req):
        pass
    admitted = threading.Barrier(10, timeout=5)
    executing = threading.Event()

    def slow(args: list[str]) -> str:
        if args[-1].startswith("create_snap "):
            if not executing.is_set():
                executing.set()
                admitted.wait()
            time.sleep(0.18)
        return kernel(args)

    def create(n: int) -> int:
        with daemon._session_workspace(req) as (_, _, _, disk):
            assert disk
            if n:
                admitted.wait()
            return pool.snapshot(disk[1], str(n), image.parent / str(n) / "work.ext4", 10, 11)

    monkeypatch.setattr(pool, "run", slow)
    with ThreadPoolExecutor(10) as executor:
        jobs = [executor.submit(create, 0)]
        assert executing.wait(2)
        jobs.extend(executor.submit(create, n) for n in range(1, 10))
        assert len({job.result() for job in jobs}) == 10
    pool.close()


def test_lock_lease_and_budget() -> None:
    lock = thin._TrackedRLock()
    with ThreadPoolExecutor(1) as worker, lock:
        lease = lock.lease
        with lock, pytest.raises(RuntimeError):
            worker.submit(lock.release).result()
        assert lock.lease == lease == (threading.get_ident(), 1)
    assert lock.lease == (None, 2)
    with thin.maintenance_budget(1):
        outer = thin._deadline.get()
        with thin.maintenance_budget(10):
            assert thin._deadline.get() == outer


def test_progressing_sweep(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    pool, _, image, _ = env
    base = pool.import_base(image)
    for owner in ("one", "two"):
        pool.retire(pool.snapshot(base, owner, image.parent / owner / "work.ext4", 10, 11))
    first, advance, second, finish = (threading.Event() for _ in range(4))
    release = pool._release
    acquire = pool.lock.acquire

    def step(i: int) -> bool:
        pool.set_maintenance_thread(threading.get_ident())
        (first if i == 2 else second).set()
        assert (advance if i == 2 else finish).wait(3)
        return release(i)

    def contend(blocking: bool = True, timeout: float = -1) -> bool:
        if threading.current_thread() is threading.main_thread():
            advance.set()
            assert second.wait(2)
        return acquire(blocking, timeout)

    monkeypatch.setattr(pool, "_release", step)
    monkeypatch.setattr(pool.lock, "acquire", contend)
    with ThreadPoolExecutor(1) as executor:
        job = executor.submit(pool.sweep)
        try:
            assert first.wait(2)
            pool.check_maintenance_progress(0.05)
        finally:
            finish.set()
        assert job.result() == (2, 3)
    pool.close()


def test_pressure_probe_errors(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    from swarmlab.cluster import worker_daemon as w

    pool, _, _, _ = env
    daemon = object.__new__(w.ClusterWorkerDaemon)
    for error in (TimeoutError(), subprocess.TimeoutExpired("dmsetup", 5), OSError()):
        monkeypatch.setattr(pool, "run", Mock(side_effect=error))
        with pytest.raises(w.ThinUnavailable, match="thin pool unavailable") as caught:
            daemon._check_pressure(pool)
        assert caught.value.__cause__ is error
    pool.close()


def test_sweep_yields_between_devices(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    pool, _, image, _ = env
    base = pool.import_base(image)
    for owner in ("one", "two"):
        pool.enqueue_retirement(
            pool.snapshot(base, owner, image.parent / owner / "work.ext4", 10, 11)
        )
    lock = pool.maintenance_lock
    mid = threading.Event()
    resume = threading.Event()

    @contextmanager
    def step() -> Generator[None]:
        with lock():
            yield
        if pool._last_attempt == 2:
            mid.set()
            assert resume.wait(5)

    monkeypatch.setattr(pool, "maintenance_lock", step)
    with ThreadPoolExecutor(1) as executor:
        job = executor.submit(pool.sweep)
        try:
            assert mid.wait(2)
            with thin.maintenance_budget(1), lock():
                assert pool.release(3)
        finally:
            resume.set()
        assert job.result() == (2,)
    pool.close()


def test_repo_pressure(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    from swarmlab.cluster import worker_daemon as w

    pool, kernel, image, _ = env
    daemon = object.__new__(w.ClusterWorkerDaemon)
    daemon.thin = pool, pool.import_base(image)
    daemon._bases = {}
    daemon._base_lock = threading.Lock()
    url = "https://example.org/repo"
    daemon.urls = frozenset([url])

    def build(*args: object) -> int:
        return pool.import_base(image)

    monkeypatch.setattr(daemon, "_build_base", build)
    limit = 2
    monkeypatch.setattr(pool, "high", lambda: len(kernel.ids) >= limit)
    a, b, c = [w._Create(repo_url=url, base_sha=x * 40) for x in "abc"]
    with pytest.raises(w.ThinPressure), daemon._session_workspace(a):
        pytest.fail("oversized import admitted")
    assert kernel.ids == {1} and not daemon._bases
    limit = 5
    with daemon._session_workspace(a):
        child = pool.snapshot(3, "test", image.parent / "work.ext4", 123, 123)
    with daemon._session_workspace(b):
        with pytest.raises(w.ThinPressure), daemon._session_workspace(c):
            pytest.fail("pinned base evicted")
        assert kernel.ids == {1, 3, child, 5}
    with daemon._session_workspace(c):
        assert kernel.ids == {1, 3, child, 7}
    limit = 4
    with daemon._session_workspace(a):
        assert kernel.ids == {1, 3, child}
    assert pool.release(child)
    pool.close()


def test_stale_pack_mount(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from swarmlab.sandbox import firecracker as fc

    pack = tmp_path / "thin-pack-crashed"
    tree = pack / "tree"
    tree.mkdir(parents=True)
    mounts = Mock(return_value=f"1 2 0:1 / {tree} rw - tmpfs tmpfs rw\n")
    unmount = Mock()
    monkeypatch.setattr(Path, "read_text", mounts)
    monkeypatch.setattr(subprocess, "run", unmount)
    assert fc._detach_staging(pack)
    assert unmount.call_args.args[0][1:] == ["-l", str(tree)]
    mounts.return_value += f"2 3 0:2 / {tree}/other rw - ext4 /dev/test rw\n"
    assert not fc._detach_staging(pack)
    unmount.assert_called_once()


def test_worker_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from http.client import HTTPConnection

    from swarmlab.cluster import worker_daemon as w
    from swarmlab.sandbox import firecracker as fc

    pool = fc.FirecrackerSnapshotPool(
        tmp_path, lock_dir=tmp_path / "locks", cgroup_root=tmp_path / "cg"
    )
    daemon = w.ClusterWorkerDaemon(max_sessions=1, port=0, token="a" * 40, pool=pool)
    stale = tmp_path / "thin-pack-crashed"
    (stale / "tree").mkdir(parents=True)
    (stale / "work.ext4").touch()
    other = tmp_path / "other"
    other.mkdir()
    link = tmp_path / "thin-pack-link"
    link.symlink_to(other)
    monkeypatch.setattr(daemon, "_route", Mock(side_effect=RuntimeError("private failure")))
    daemon.start()
    try:
        assert not stale.exists() and link.is_symlink() and other.is_dir()
        client = HTTPConnection("127.0.0.1", daemon.port, timeout=5)
        client.request("GET", "/health", headers={"X-Swarmlab-Worker-Token": "a" * 40})
        response = client.getresponse()
        assert response.status == 503 and json.loads(response.read()) == {
            "error": "worker operation failed"
        }
        assert "private failure" in caplog.text and "Traceback" in caplog.text
        client.close()
    finally:
        daemon.close()
