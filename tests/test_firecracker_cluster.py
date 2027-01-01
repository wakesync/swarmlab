"""Offline wire-level and adversarial tests. No KVM device, provider key or upstream service needed."""

from __future__ import annotations

import concurrent.futures
import contextlib
import errno
import hashlib
import http.client
import json
import os
import random
import selectors
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any, cast
from unittest.mock import DEFAULT, Mock

import pytest

from swarmlab.cluster import worker_daemon
from swarmlab.cluster.gateway_cli import load_gateway
from swarmlab.cluster.worker_daemon import ClusterWorkerDaemon
from swarmlab.sandbox import firecracker, openswarm
from swarmlab.sandbox.firecracker import (
    FirecrackerBackend,
    FirecrackerInteractiveSession,
    FirecrackerSnapshotPool,
    GuestTimeoutError,
    GuestTransportError,
    reseed_guest_crng_ioctl,
)
from swarmlab.sandbox.protocol import ExecutionBackend, ExecutionRequest

TEST_TOKEN = "0123456789abcdef0123456789abcdef"
SLOT_TOKEN = "slot-token-0123456789abcdef012345"


@pytest.fixture
def root() -> Iterator[Path]:
    # sockaddr_un paths must fit even under long CI worktree names.
    with tempfile.TemporaryDirectory(prefix="fc-") as tmp:
        path = Path(tmp)
        path.chmod(0o700)
        yield path


def executable(path: Path, text: str) -> Path:
    path.write_text(text)
    path.chmod(0o700)
    return path


def harden_tree(path: Path) -> None:
    """Strip group/world write bits so test trees are deterministic under any host umask."""
    for dirpath, dirnames, filenames in os.walk(path, followlinks=False):
        dp = Path(dirpath)
        st = os.lstat(dp)
        os.chmod(dp, stat.S_IMODE(st.st_mode) & ~0o022)
        for name in filenames:
            fp = dp / name
            fst = os.lstat(fp)
            if not stat.S_ISLNK(fst.st_mode):
                os.chmod(fp, stat.S_IMODE(fst.st_mode) & ~0o022)
        for dname in dirnames:
            sub = dp / dname
            dst = os.lstat(sub)
            if not stat.S_ISLNK(dst.st_mode):
                os.chmod(sub, stat.S_IMODE(dst.st_mode) & ~0o022)


RUNNER = """#!/usr/bin/env python3
import json, pathlib, sys, shlex, time
args = sys.argv[1:]
assert args[0] == '--json'
cmd = shlex.split(args[-1]); assert args[-2] == '--'
work = pathlib.Path(args[args.index('--workspace-dir') + 1])
kernel = pathlib.Path(args[args.index('--kernel') + 1])
rootfs = pathlib.Path(args[args.index('--rootfs') + 1])
assert kernel.is_file() and rootfs.is_file()
if (work/'mutate_kernel').exists():
    kernel.write_bytes(b'mutated-mid-run')
if (work/'wait_rotate').exists():
    (work/'runner_started').write_text('1')
    deadline = time.monotonic() + 10
    while not (work/'rotation_done').exists() and time.monotonic() < deadline:
        time.sleep(0.01)
if (work/'oversize').exists():
    sys.stdout.write('x' * ((8 << 20) + 1024))
    sys.stdout.flush()
    sys.exit(0)
if (work/'hang').exists():
    import subprocess
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
    (work/'child_pid').write_text(str(child.pid))
    time.sleep(60)
stdout_text = kernel.read_text() if (work/'echo_kernel').exists() else json.dumps(cmd)
result = dict(run_id='fc-test', node='mock', network_mode='none', guest_uid=1000,
              rootfs_read_only=True, network_interfaces=0, firecracker_rc=0,
              exit_code=7, stdout=stdout_text, stderr='',
              vm_wall_ms=2.5, total_ms=4.0, timed_out=False)
if (work/'drop').exists():
    for field in json.loads((work/'drop').read_text()):
        result.pop(field, None)
if (work/'reject').exists():
    result.update(json.loads((work/'reject').read_text()))
if 'git apply --index' in cmd[-1]:
    assert any(p.read_text().startswith('--- a/') for p in work.glob('tmp*'))
print(json.dumps(result)); sys.exit(7)
"""


def backend(root: Path, *, kill_grace_seconds: float = 240.0) -> FirecrackerBackend:
    kernel, rootfs = root / "kernel", root / "rootfs"
    kernel.touch()
    rootfs.touch()
    kernel.chmod(0o644)
    rootfs.chmod(0o644)
    return FirecrackerBackend(
        executable(root / "runner", RUNNER),
        kernel,
        rootfs,
        kill_grace_seconds=kill_grace_seconds,
    )


def test_runner_retries_transient_text_busy(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spawn = Mock(
        wraps=subprocess.Popen,
        side_effect=[OSError(errno.ETXTBSY, "busy"), OSError(errno.ETXTBSY, "busy"), DEFAULT],
    )
    monkeypatch.setattr(subprocess, "Popen", spawn)
    receipt = backend(root).run_receipt(ExecutionRequest(root, ("true",), 10, {}))
    assert receipt.run_id == "fc-test" and receipt.exit_code == 7
    assert spawn.call_count == 3


@pytest.mark.parametrize(("code", "attempts"), [(errno.ETXTBSY, 6), (errno.EACCES, 1)])
def test_runner_spawn_failure(
    root: Path, monkeypatch: pytest.MonkeyPatch, code: int, attempts: int
) -> None:
    spawn = Mock(side_effect=OSError(code, os.strerror(code)))
    monkeypatch.setattr(subprocess, "Popen", spawn)
    monkeypatch.setattr(firecracker, "time", Mock(monotonic=Mock(return_value=0.0)))
    b = backend(root)
    with pytest.raises(OSError) as caught:
        b.run_receipt(ExecutionRequest(root, ("true",), 10, {}))
    assert caught.value.errno == code
    assert spawn.call_count == attempts
    assert not b.runner_started


def test_runner_contract_and_changed_digest(root: Path) -> None:
    b: ExecutionBackend = backend(root)
    request = ExecutionRequest(
        root, ("echo", "a; b", "x'y"), 10, {"LC_ALL": "C", "PASSWORD": "bad"}
    )
    result = b.run(request)
    assert result.returncode == 7 and not result.timed_out
    assert not b.security_acceptance and not result.security_acceptance
    assert json.loads(result.stdout) == ["env", "LC_ALL=C", *request.command]
    (root / "kernel").write_bytes(b"update")
    assert result.environment_digest != b.run(request).environment_digest
    assert len(result.environment_digest) == 64
    (root / "rootfs").unlink()
    assert not b.is_available()
    with pytest.raises((RuntimeError, FileNotFoundError)):
        b.run(request)


def test_equal_size_same_mtime_artifacts_never_share_digest(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    b = backend(root)
    p = pool(root, monkeypatch)
    try:
        fixed_ns = 1_700_000_000_000_000_000
        b.kernel_path.write_bytes(b"GEN1-SAME-SIZE")
        b.kernel_path.chmod(0o644)
        os.utime(b.kernel_path, ns=(fixed_ns, fixed_ns))
        d1 = b.environment_digest()
        a1 = p.artifact_digest()

        # Overwrite with equal byte length and restore exact same mtime.
        b.kernel_path.write_bytes(b"GEN2-SAME-SIZE")
        b.kernel_path.chmod(0o644)
        os.utime(b.kernel_path, ns=(fixed_ns, fixed_ns))
        d2 = b.environment_digest()
        a2 = p.artifact_digest()

        assert d1 != d2
        assert a1 != a2
    finally:
        p.close()


def test_mid_run_source_rotation_keeps_pinned_generation(root: Path) -> None:
    b = backend(root)
    b.kernel_path.write_bytes(b"GEN1-PINNED")
    b.kernel_path.chmod(0o644)
    digest_gen1 = b.environment_digest()

    work = root / "rotate-work"
    work.mkdir()
    (work / "wait_rotate").write_text("1")
    (work / "echo_kernel").write_text("1")

    def run_task() -> tuple[str, str]:
        out = b.run(ExecutionRequest(work, ("true",), 15, {}))
        return out.stdout, out.environment_digest

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
        fut = ex.submit(run_task)
        deadline = time.monotonic() + 10
        while not (work / "runner_started").exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert (work / "runner_started").exists()

        # Atomically replace source kernel mid-run with a new generation of equal size.
        replacement = root / "kernel.new"
        replacement.write_bytes(b"GEN2-SOURCE")
        replacement.chmod(0o644)
        os.replace(replacement, b.kernel_path)
        (work / "rotation_done").write_text("1")

        executed_bytes, recorded_digest = fut.result(timeout=15)

    assert executed_bytes == "GEN1-PINNED"
    assert recorded_digest == digest_gen1

    # Next run picks up the new generation and records its distinct digest.
    (work / "wait_rotate").unlink()
    out2 = b.run(ExecutionRequest(work, ("true",), 15, {}))
    assert out2.stdout == "GEN2-SOURCE"
    assert out2.environment_digest != digest_gen1
    assert out2.environment_digest == b.environment_digest()


def test_untrusted_writable_artifact_rejected_before_staging(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    b = backend(root)
    b.kernel_path.chmod(0o664)
    with pytest.raises(ValueError, match="group or world writable"):
        b.run(ExecutionRequest(root, ("true",), 5, {}))
    b.kernel_path.chmod(0o644)

    p = pool(root, monkeypatch)
    try:
        p.kernel.chmod(0o664)
        with pytest.raises(ValueError, match="group or world writable"):
            p.create(use_snapshot=False)
    finally:
        p.kernel.chmod(0o644)
        p.close()


@pytest.mark.parametrize(
    "bad",
    [
        {"network_mode": "tap"},
        {"network_interfaces": 1},
        {"firecracker_rc": 1},
        {"rootfs_read_only": 1},
        {"rootfs_read_only": False},
        {"guest_uid": 0},
        {"guest_uid": "1000"},
        {"exit_code": 0},
        {"timed_out": True},
    ],
)
def test_runner_rejects_invalid_receipts(root: Path, bad: dict[str, object]) -> None:
    b = backend(root)
    (root / "reject").write_text(json.dumps(bad))
    with pytest.raises((RuntimeError, ValueError)):
        b.run(ExecutionRequest(root, ("false",), 1, {}))


@pytest.mark.parametrize("missing", ["network_interfaces", "firecracker_rc"])
def test_runner_requires_isolation_receipt_fields(root: Path, missing: str) -> None:
    b = backend(root)
    (root / "drop").write_text(json.dumps([missing]))
    with pytest.raises(ValueError):
        b.run(ExecutionRequest(root, ("false",), 1, {}))


def test_runner_oversized_reply_and_hang_killpg(root: Path) -> None:
    b = backend(root, kill_grace_seconds=0.1)
    work_big = root / "big"
    work_big.mkdir()
    (work_big / "oversize").write_text("1")
    with pytest.raises(RuntimeError, match="too large"):
        b.run(ExecutionRequest(work_big, ("true",), 2, {}))

    work_hang = root / "hang"
    work_hang.mkdir()
    (work_hang / "hang").write_text("1")
    with pytest.raises(RuntimeError, match="terminated"):
        b.run(ExecutionRequest(work_hang, ("true",), 1, {}))
    child_pid = int((work_hang / "child_pid").read_text().strip())
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        try:
            os.kill(child_pid, 0)
            time.sleep(0.05)
        except ProcessLookupError:
            break
    else:
        pytest.fail("killpg did not terminate hung runner child process group")


VM = """#!/usr/bin/env python3
import json, os, pathlib, socketserver, sys, threading, time
from http.server import BaseHTTPRequestHandler
from pathlib import Path
class Vsock(socketserver.StreamRequestHandler):
    def handle(self):
        assert self.rfile.readline() == b'CONNECT 5000\\n'
        mode = Path('vsock_mode').read_text().strip() if Path('vsock_mode').exists() else ''
        if mode == 'bad_handshake':
            self.wfile.write(b'ERR nope\\n')
            return
        self.wfile.write(b'OK 40000\\n')
        req = json.loads(self.rfile.readline()); cmd = req.get('cmd', '')
        with open('execs', 'a') as f:
            f.write(json.dumps(req) + '\\n')
        if req.get('action') == 'shutdown':
            res = {'ok': True}
            self.wfile.write(json.dumps(res).encode() + b'\\n')
            return
        if req.get('action') == 'reseed_crng':
            crng_mode = os.environ.get('SWARMLAB_TEST_CRNG_MODE', 'privileged')
            if crng_mode == 'eperm':
                res = {'ok': False, 'error': 'EPERM', 'privileged': False}
            elif crng_mode == 'unpriv_fallback':
                res = {'ok': True, 'nonce': req.get('nonce', ''), 'privileged': False, 'ioctl': 'write'}
            elif crng_mode == 'legacy':
                res = dict(exit_code=0, stdout='', stderr='', elapsed_ms=0.5)
            else:
                res = {
                    'ok': True,
                    'nonce': req.get('nonce', ''),
                    'privileged': True,
                    'ioctl': 'RNDADDENTROPY+RNDRESEEDCRNG',
                }
            self.wfile.write(json.dumps(res).encode() + b'\\n')
            return
        if cmd == 'HANG_FOREVER':
            time.sleep(30)
            return
        if cmd == 'BAD_HANDSHAKE':
            return
        if cmd == 'OVERSIZED_REPLY':
            self.wfile.write((b'a' * ((8 << 20) + 128)) + b'\\n')
            return
        if cmd == 'NO_NEWLINE':
            self.wfile.write(b'{"exit_code":0,"stdout":"","stderr":"","elapsed_ms":1.0}')
            return
        if cmd == 'TRUNCATED':
            self.wfile.write(b'{"exit_code":0')
            return
        out = ('a.txt\\0' if '--name-only' in cmd else 'diff text') if 'git diff' in cmd else cmd
        res = dict(exit_code=0, stdout=out, stderr='', elapsed_ms=1.5, guest_uid=1000)
        self.wfile.write(json.dumps(res).encode() + b'\\n')
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def do_GET(self):
        if self.path != '/vm/config':
            self.send_error(404); return
        calls = [json.loads(line) for line in Path('calls').read_text().splitlines()]
        config = {'drives': [b for _, p, b in calls if p.startswith('/drives/')],
                  'network-interfaces': [b for _, p, b in calls if p.startswith('/network-interfaces/')]}
        status, payload = 200, json.dumps(config)
        if Path('config-reply').exists():
            status, payload = json.loads(Path('config-reply').read_text())
            if not status: return
        self.send_response(status); self.end_headers()
        self.wfile.write(payload.encode())
    def api(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        with open('calls', 'a') as f:
            f.write(json.dumps([self.command, self.path, body]) + '\\n')
        if self.path == '/snapshot/create':
            for k in ('snapshot_path', 'mem_file_path'):
                Path(body[k]).write_text('valid')
        if self.path == '/snapshot/load' and Path(body['snapshot_path']).read_text() != 'valid':
            self.send_response(400); self.end_headers(); return
        if self.path in ('/actions', '/snapshot/load'):
            s = socketserver.UnixStreamServer('vsock.sock', Vsock)
            threading.Thread(target=s.serve_forever, daemon=True).start()
        self.send_response(204); self.end_headers()
    do_PUT = do_PATCH = api
socketserver.UnixStreamServer(sys.argv[2], Handler).serve_forever()
"""


def fake_launcher(session: FirecrackerInteractiveSession) -> subprocess.Popen[bytes]:
    env = {"PATH": os.defpath}
    if "SWARMLAB_TEST_CRNG_MODE" in os.environ:
        env["SWARMLAB_TEST_CRNG_MODE"] = os.environ["SWARMLAB_TEST_CRNG_MODE"]
    return subprocess.Popen(
        [str(session.firecracker), "--api-sock", "api.sock"],
        cwd=session.run_dir,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
    )


def pool(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    max_cached: int = 4,
    exec_grace_seconds: float = 5.0,
    cgroup_root: Path | None = None,
    lock_dir: Path | None = None,
) -> FirecrackerSnapshotPool:
    b = backend(root)
    executable(
        root / "mke2fs",
        '#!/bin/sh\nset -eu\nfor arg; do last=${current:-}; current=$arg; done\nprintf packed > "$last"\n',
    )
    monkeypatch.setenv("PATH", str(root) + os.pathsep + os.defpath)
    monkeypatch.setattr(firecracker, "HOST_PATH", str(root))
    return FirecrackerSnapshotPool(
        root,
        executable(root / "firecracker", VM),
        b.kernel_path,
        b.rootfs_path,
        max_cached=max_cached,
        jailer_bin=None,
        cgroup_root=cgroup_root if cgroup_root is not None else root / "cgroup",
        lock_dir=lock_dir if lock_dir is not None else root / ".locks",
        launcher=fake_launcher,
        exec_grace_seconds=exec_grace_seconds,
    )


def init_mirror(
    mirror: Path, *, symlink_passwd: bool = False, content: str = "before\n"
) -> tuple[Path, str]:
    mirror.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    mirror.parent.chmod(0o755)
    mirror.mkdir(mode=0o755, parents=True, exist_ok=True)
    mirror.chmod(0o755)
    subprocess.run(["git", "init", "-q", str(mirror)], check=True)
    (mirror / "a.txt").write_text(content)
    if symlink_passwd:
        (mirror / "leak").symlink_to("/etc/passwd")
    subprocess.run(["git", "-C", str(mirror), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(mirror),
            "-c",
            "user.email=t@example.invalid",
            "-c",
            "user.name=test",
            "commit",
            "-qm",
            "initial",
        ],
        check=True,
    )
    sha = subprocess.check_output(
        ["git", "-C", str(mirror), "rev-parse", "HEAD"], text=True
    ).strip()
    bare = mirror.parent / f"{mirror.name}.git"
    subprocess.run(["git", "clone", "-q", "--bare", str(mirror), str(bare)], check=True)
    harden_tree(mirror)
    harden_tree(bare)
    return bare, sha


def test_jailer_fail_closed_and_argv_contract(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    b = backend(root)
    fc = executable(root / "firecracker", "#!/bin/sh\nexit 0\n")
    missing_jailer = root / "no-such-jailer"
    with pytest.raises(RuntimeError, match="jailer binary unavailable"):
        FirecrackerInteractiveSession(
            "vm-test1", root, fc, b.kernel_path, b.rootfs_path, 2, 512, None, jailer=missing_jailer
        )
    fake_jailer = executable(root / "jailer", "#!/bin/sh\nexit 0\n")
    with pytest.raises(RuntimeError, match="distinct from daemon uid"):
        FirecrackerInteractiveSession(
            "vm-test2",
            root,
            fc,
            b.kernel_path,
            b.rootfs_path,
            2,
            512,
            None,
            jailer=fake_jailer,
            jailer_uid=os.geteuid(),
            jailer_gid=os.getegid() or 60000,
        )
    other_uid = 60001 if os.geteuid() != 60001 else 60002
    session = FirecrackerInteractiveSession(
        "vm-test3",
        root,
        fc,
        b.kernel_path,
        b.rootfs_path,
        2,
        1024,
        None,
        work_mib=512,
        jailer=fake_jailer,
        jailer_uid=other_uid,
        jailer_gid=other_uid,
    )

    def fake_tmpfs(flag: bool) -> Callable[[Path], bool]:
        def _check(_p: Path) -> bool:
            return flag

        return _check

    monkeypatch.setattr(firecracker, "is_memory_backed_fs", fake_tmpfs(False))
    session.pinned_cpu = 7
    assert "cpuset.cpus=7" in session.jailer_argv()
    session.pinned_cpu = None
    argv = session.jailer_argv()
    assert argv[0] == str(fake_jailer.resolve())
    assert "--chroot-base-dir" in argv and str(root.resolve()) in argv
    assert "--uid" in argv and str(other_uid) in argv
    assert "--gid" in argv and str(other_uid) in argv
    assert "--cgroup-version" in argv and "2" in argv
    assert "--new-pid-ns" in argv
    assert f"memory.max={(1024 + 512) * 1024 * 1024}" in argv
    assert "pids.max=64" in argv
    assert "cpu.max=200000 100000" in argv
    assert argv[-3:] == ["--", "--api-sock", "api.sock"]
    assert session.run_dir == root.resolve() / "firecracker" / "vm-test3" / "root"

    # On memory-backed tmpfs/ramfs run dirs, memory.max includes work_mib for shmem writes.
    monkeypatch.setattr(firecracker, "is_memory_backed_fs", fake_tmpfs(True))
    assert f"memory.max={(1024 + 512 + 512) * 1024 * 1024}" in session.jailer_argv()
    session.snapshot_memory = True
    tmpfs_argv = session.jailer_argv()
    assert f"memory.max={(2 * 1024 + 512 + 512) * 1024 * 1024}" in tmpfs_argv


def test_snapshot_restore_manifest_reseed_eviction_and_isolation(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = pool(root, monkeypatch, max_cached=2)
    vm = p.create()
    try:
        calls = (vm.run_dir / "calls").read_text()
        assert "/network-interfaces" not in calls and "swarm.mode=vsockd" in calls
        assert '"is_read_only": true' in calls and '"state": "Paused"' in calls
        assert vm.exec("hello").stdout == "hello"
        assert vm.exec("again", "/work", 3).elapsed_ms == 1.5
        assert vm.snapshot_memory
        assert not vm.restored_from_snapshot
        (vm.run_dir / "work.ext4").write_text("changed")

        # Two independent restores must receive distinct host entropy seeds, nonces, and UIDs.
        r1 = p.create()
        r2 = p.create()
        try:
            assert r1.snapshot_memory and r2.snapshot_memory
            assert r1.restored_from_snapshot and r2.restored_from_snapshot
            assert r1.jailer_uid != r2.jailer_uid and r1.jailer_uid != vm.jailer_uid
            assert "/snapshot/load" in (r1.run_dir / "calls").read_text()
            assert (r1.run_dir / "work.ext4").read_text() == "packed"
            assert (r2.run_dir / "work.ext4").read_text() == "packed"
            reseed1 = [
                json.loads(line)
                for line in (r1.run_dir / "execs").read_text().splitlines()
                if json.loads(line).get("action") == "reseed_crng"
            ]
            reseed2 = [
                json.loads(line)
                for line in (r2.run_dir / "execs").read_text().splitlines()
                if json.loads(line).get("action") == "reseed_crng"
            ]
            assert len(reseed1) == 1 and len(reseed2) == 1
            assert len(str(reseed1[0]["seed_hex"])) == 128
            assert reseed1[0]["seed_hex"] != reseed2[0]["seed_hex"]
            assert reseed1[0]["nonce"] != reseed2[0]["nonce"]
        finally:
            r1.close()
            r2.close()

        # Manifest tamper must be caught BEFORE /snapshot/load and fall back to cold boot.
        entry = p.current_snapshot_dir(p.cached()[0])
        assert entry is not None and (entry / "manifest.json").is_file()
        (entry / "vmstate").chmod(0o644)
        (entry / "vmstate").write_text("corrupt")
        (entry / "vmstate").chmod(0o444)
        fallback = p.create()
        try:
            assert not fallback.snapshot_memory
            assert not fallback.restored_from_snapshot
            assert "/snapshot/load" not in (fallback.run_dir / "calls").read_text()
        finally:
            fallback.close()

        # Cold boot without snapshot does not call /snapshot/.
        cold = p.create(use_snapshot=False)
        try:
            assert not cold.snapshot_memory
            assert "/snapshot/" not in (cold.run_dir / "calls").read_text()
        finally:
            cold.close()

        # Different base_sha / checkout_identity produce distinct keys and LRU evicts when > max_cached.
        ws = root / "ws"
        ws.mkdir()
        sha_a = "a" * 40
        sha_b = "b" * 40
        sha_c = "c" * 40
        s_a = p.create(ws, base_sha=sha_a, checkout_identity="file:///repo-a")
        s_a.close()
        time.sleep(0.02)
        s_b = p.create(ws, base_sha=sha_b, checkout_identity="file:///repo-b")
        s_b.close()
        keys_two = set(p.cached())
        assert len(keys_two) == 2
        time.sleep(0.02)
        s_c = p.create(ws, base_sha=sha_c, checkout_identity="file:///repo-b")
        s_c.close()
        keys_after_lru = set(p.cached())
        assert len(keys_after_lru) == 2 and keys_after_lru != keys_two

        # Stale artifact digest eviction: mutate kernel and ensure old snapshots are pruned.
        p.kernel.write_bytes(b"new-kernel-version")
        p.kernel.chmod(0o644)
        evicted = p.evict_snapshots()
        assert evicted == 2 and p.cached() == []
    finally:
        vm.close()
        p.close()
    assert not list((root / "run").iterdir())


def test_restore_rejects_unprivileged_or_eperm_crng_and_falls_back(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Privileged ioctl helper must fail on EPERM and never fall back to /dev/urandom write.
    closed: list[int] = []

    def deny_ioctl(_fd: int, _req: int, _arg: object) -> object:
        raise PermissionError(errno.EPERM, "Operation not permitted")

    with pytest.raises(PermissionError):
        reseed_guest_crng_ioctl(
            b"x" * 64,
            open_fn=lambda _p, _f: 99,
            ioctl_fn=deny_ioctl,
            close_fn=closed.append,
        )
    assert closed == [99]

    p = pool(root, monkeypatch)
    try:
        seed_vm = p.create()
        seed_vm.close()
        assert len(p.cached()) == 1

        # EPERM, unprivileged write fallback, and legacy echo must all fail restore,
        # invalidate the failing snapshot generation, and cold boot.
        for bad_mode in ("eperm", "unpriv_fallback", "legacy"):
            if not p.cached():
                monkeypatch.delenv("SWARMLAB_TEST_CRNG_MODE", raising=False)
                reseed_vm = p.create()
                reseed_vm.close()
                assert len(p.cached()) == 1
            monkeypatch.setenv("SWARMLAB_TEST_CRNG_MODE", bad_mode)
            vm = p.create()
            try:
                assert not vm.restored_from_snapshot
                assert "/snapshot/load" not in (vm.run_dir / "calls").read_text()
                assert p.cached() == []
            finally:
                vm.close()
    finally:
        p.close()


def test_snapshot_concurrent_eviction_and_republish_barrier(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = pool(root, monkeypatch, max_cached=2)
    try:
        initial = p.create()
        initial.close()
        key = p.cached()[0]
        gen1_dir = p.current_snapshot_dir(key)
        assert gen1_dir is not None
        gen1_id = gen1_dir.name

        pinned_barrier = threading.Barrier(2, timeout=10)
        republished_barrier = threading.Barrier(2, timeout=10)
        work_hidden_during_verify: list[bool] = []
        orig_verify = p._verify_snapshot_manifest
        intercepted = False

        def intercepted_verify(
            pin: firecracker._SnapshotPin,
            chroot_root: Path,
            *,
            expected_artifact_digest: str,
            staged_work_sha256: str,
        ) -> bool:
            nonlocal intercepted
            # Restore inputs must keep work.ext4 private until manifest verification succeeds.
            work_hidden_during_verify.append(not (chroot_root / "work.ext4").exists())
            if not intercepted and pin.generation_id == gen1_id:
                intercepted = True
                pinned_barrier.wait()
                republished_barrier.wait()
                # Simulate stale restorer failing verification after replacement is published.
                return False
            return orig_verify(
                pin,
                chroot_root,
                expected_artifact_digest=expected_artifact_digest,
                staged_work_sha256=staged_work_sha256,
            )

        monkeypatch.setattr(p, "_verify_snapshot_manifest", intercepted_verify)

        def stale_restorer() -> FirecrackerInteractiveSession:
            return p.create()

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(stale_restorer)
            pinned_barrier.wait()

            # Evict gen1 while stale restorer holds its pin: directory must NOT be deleted yet.
            p.evict_snapshots(reserve_slots=p.max_cached)
            assert gen1_dir.is_dir()
            assert p.current_snapshot_dir(key) is None

            # Republish a new generation gen2 under the same key.
            repub_vm = p.create()
            try:
                gen2_dir = p.current_snapshot_dir(key)
                assert gen2_dir is not None and gen2_dir.name != gen1_id
                gen2_id = gen2_dir.name
            finally:
                repub_vm.close()

            republished_barrier.wait()
            fallback_vm = fut.result(timeout=15)
            try:
                assert not fallback_vm.restored_from_snapshot
            finally:
                fallback_vm.close()

        # After stale restorer fails and releases pin, gen1 is gone and gen2 survives intact.
        assert not gen1_dir.exists()
        surviving = p.current_snapshot_dir(key)
        assert surviving is not None and surviving.name == gen2_id
        assert work_hidden_during_verify and all(work_hidden_during_verify)

        # Fresh restore succeeds against surviving gen2.
        fresh = p.create()
        try:
            assert fresh.restored_from_snapshot
        finally:
            fresh.close()
    finally:
        p.close()


def test_concurrent_cold_create_writes_single_snapshot(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = pool(root, monkeypatch)
    snap_calls = 0
    orig_snapshot = p._snapshot

    def counting_snapshot(vm: FirecrackerInteractiveSession, key: str, artifact_digest: str) -> str:
        nonlocal snap_calls
        snap_calls += 1
        return orig_snapshot(vm, key, artifact_digest)

    monkeypatch.setattr(p, "_snapshot", counting_snapshot)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(p.create) for _ in range(4)]
        vms = [f.result() for f in futs]
    try:
        assert len(p.cached()) == 1
        assert snap_calls == 1
    finally:
        for vm in vms:
            vm.close()
        p.close()


def test_vsock_adversarial_replies_and_handshake(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = pool(root, monkeypatch, exec_grace_seconds=0.2)
    vm = p.create(use_snapshot=False)
    try:
        with pytest.raises(GuestTransportError):
            vm.exec("OVERSIZED_REPLY")
        with pytest.raises(GuestTransportError):
            vm.exec("NO_NEWLINE")
        with pytest.raises(GuestTransportError):
            vm.exec("TRUNCATED")
        (vm.run_dir / "vsock_mode").write_text("bad_handshake")
        with pytest.raises(GuestTransportError, match="handshake"):
            vm.exec("anything")
        (vm.run_dir / "vsock_mode").unlink()
        # Host timeout kills guest and raises GuestTimeoutError.
        with pytest.raises(GuestTimeoutError):
            vm.exec("HANG_FOREVER", timeout_s=0)
        assert vm._closed
    finally:
        vm.close()
        p.close()


def test_gateway_bridge_destination_is_operator_controlled(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = pool(root, monkeypatch)
    try:
        with socket.socket() as tcp:
            tcp.bind(("127.0.0.1", 0))
            tcp.listen()
            tcp.settimeout(2)
            p.gateway_port = tcp.getsockname()[1]
            vm = p.create(use_snapshot=False, bridge_gateway=True, vsock_port=18900)
            try:
                with socket.socket(socket.AF_UNIX) as guest:
                    guest.settimeout(3)
                    guest.connect(str(vm.run_dir / "vsock.sock_18900"))
                    guest.sendall(b"ping")
                    guest.shutdown(socket.SHUT_WR)
                    with tcp.accept()[0] as server:
                        assert server.recv(8) == b"ping"
                        server.sendall(b"pong")
                    assert guest.recv(8) == b"pong"
            finally:
                vm.close()
    finally:
        p.close()


def api(
    daemon: ClusterWorkerDaemon,
    method: str,
    path: str,
    payload: dict[str, object] | None = None,
    token: str = TEST_TOKEN,
) -> tuple[int, dict[str, object]]:
    with contextlib.closing(
        http.client.HTTPConnection("127.0.0.1", daemon.port, timeout=15)
    ) as conn:
        conn.request(
            method,
            path,
            json.dumps(payload) if payload is not None else None,
            {"X-Swarmlab-Worker-Token": token},
        )
        with conn.getresponse() as res:
            return res.status, cast(dict[str, object], json.loads(res.read()))


def raw_http(daemon: ClusterWorkerDaemon, raw_request: bytes) -> tuple[int, bytes]:
    with socket.create_connection(("127.0.0.1", daemon.port), timeout=5) as sock:
        sock.sendall(raw_request)
        sock.shutdown(socket.SHUT_WR)
        chunks: list[bytes] = []
        while True:
            data = sock.recv(4096)
            if not data:
                break
            chunks.append(data)
    response = b"".join(chunks)
    status_line = response.split(b"\r\n", 1)[0]
    code = int(status_line.split()[1])
    return code, response


def test_worker_token_required_and_main_refuses_missing_short(root: Path) -> None:
    ctor = cast(Callable[..., ClusterWorkerDaemon], ClusterWorkerDaemon)
    with pytest.raises(TypeError):
        ctor(port=0)
    with pytest.raises(ValueError, match="32 bytes"):
        ctor(port=0, token=None)
    for bad in ("", "   ", "short", "x" * 31):
        with pytest.raises(ValueError, match="32 bytes"):
            ClusterWorkerDaemon(port=0, token=bad)
        with pytest.raises(ValueError, match="32 bytes"):
            ClusterWorkerDaemon("0.0.0.0", 0, token=bad, allow_insecure_wildcard=True)

    # Subprocess main() must refuse a missing or short SWARMLAB_WORKER_TOKEN for that reason.
    # A rebuilt environment must name this checkout, or an editable install of another one wins.
    source = Path(__file__).resolve().parents[1] / "src"
    base_env = {"PATH": os.defpath, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(source)}
    probe = "import swarmlab.cluster.worker_daemon as module; print(module.__file__)"
    loaded = subprocess.check_output(
        [sys.executable, "-B", "-c", probe], env=base_env, text=True, timeout=30
    )
    assert Path(loaded.strip()).resolve().is_relative_to(source)
    refusal = "Worker startup failed: SWARMLAB_WORKER_TOKEN must be set and at least 32 bytes."
    for extra_args in ([], ["--allow-insecure-wildcard", "--host", "0.0.0.0"]):
        for env_val in (None, "", "too-short"):
            env = dict(base_env)
            if env_val is not None:
                env["SWARMLAB_WORKER_TOKEN"] = env_val
            res = subprocess.run(
                [sys.executable, "-B", "-m", "swarmlab.cluster.worker_daemon", *extra_args],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert res.returncode == 1, res.stderr
            assert refusal in res.stderr.splitlines()


def test_worker_http_verify_framing_errors_and_symlink_safety(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = pool(root, monkeypatch, exec_grace_seconds=0.2)
    mirror = root / "repos" / "mirror"
    bare, sha = init_mirror(mirror, symlink_passwd=True)
    d = ClusterWorkerDaemon(
        port=0,
        token=TEST_TOKEN,
        pool=p,
        backend=backend(root),
        repo_root=mirror.parent,
        max_sessions=1,
        idle_seconds=30,
        patch_paths=("a.txt",),
    )
    d.start()
    try:
        assert api(d, "GET", "/v1/health", token="no")[0] == 401
        health = api(d, "GET", "/v1/health")[1]
        assert health["jailed_verify"] is False
        assert health["pmu_enabled"] is False
        assert health["verify_slots"] == d.max_sessions
        assert set(health) == {
            "available_verify_slots",
            "active_verify_pins",
            "quarantined_verify_pins",
            "free_verify_slots",
            "verify_pins",
            "host_cpus",
            "exclusive_verify",
            "jailed_verify",
            "pmu_enabled",
            "ok",
            "node",
            "daemon_id",
            "build_sha",
            "vcpus",
            "ram_free_mib",
            "ramdisk_free_mib",
            "active_sessions",
            "active_verifies",
            "verify_slots",
            "max_sessions",
            "snapshots_cached",
            "hardware",
            "tags",
            "max_slots",
            "active_slots",
            "witness_only",
            "draining",
            "host_pressure",
            "storage_health",
            "witness_pubkey_hex",
        }

        # HTTP framing attacks: oversize CL, any Transfer-Encoding, duplicate/non-decimal CL.
        hdr_tok = f"X-Swarmlab-Worker-Token: {TEST_TOKEN}\r\n".encode()
        code, _ = raw_http(
            d,
            b"POST /v1/sessions HTTP/1.1\r\nHost: localhost\r\n"
            + hdr_tok
            + f"Content-Length: {(2 << 20) + 1}\r\n\r\n".encode(),
        )
        assert code == 413
        for bad_hdr in (
            b"Transfer-Encoding: chunked\r\n",
            b"Transfer-Encoding:\r\n",
            b"Transfer-Encoding: identity\r\n",
            b"Content-Length: 2\r\nContent-Length: 2\r\n",
            b"Content-Length: +2\r\n",
            b"Content-Length: -1\r\n",
            b"Content-Length: 1_0\r\n",
            b"Content-Length: \x0b2\r\n",
            b"Content-Length:\r\n",
            b"Content-Length: \xd9\xa2\r\n",
        ):
            code, _ = raw_http(
                d,
                b"POST /v1/sessions HTTP/1.1\r\nHost: localhost\r\n"
                + hdr_tok
                + bad_hdr
                + b"\r\n{}",
            )
            assert code == 400, bad_hdr

        # Tighter caps rejected at validation.
        assert api(d, "POST", "/v1/sessions", {"vcpus": 16})[0] == 400
        assert api(d, "POST", "/v1/sessions", {"mem_mib": 16384})[0] == 400
        assert api(d, "POST", "/v1/sessions", {"work_mib": 8192})[0] == 400
        assert api(d, "POST", "/v1/sessions", {"repo_url": "file:///etc"})[0] == 400
        assert api(d, "POST", "/v1/sessions", {"repo_path": str(root)})[0] == 400
        assert api(d, "POST", "/v1/sessions", {"mem_mib": False})[0] == 400

        # repo_path symlink escape and group/world-writable mirrors are rejected.
        outside = root / "outside"
        outside.mkdir(mode=0o755)
        sym = mirror.parent / "sym-escape"
        sym.symlink_to(outside)
        assert api(d, "POST", "/v1/sessions", {"repo_path": str(sym)})[0] == 400
        writable_mirror = mirror.parent / "writable"
        writable_mirror.mkdir(mode=0o777)
        writable_mirror.chmod(0o777)
        assert api(d, "POST", "/v1/sessions", {"repo_path": str(writable_mirror)})[0] == 400

        # Host checkout preserves repo symlink to /etc/passwd as a symlink, not file contents.
        checkout_dir = root / "check-sym"
        d._checkout(worker_daemon._Repo(repo_path=str(bare), base_sha=sha), checkout_dir)
        assert (checkout_dir / "leak").is_symlink()
        assert os.readlink(checkout_dir / "leak") == "/etc/passwd"

        # Wrong commit from mirror maps to HTTP 502 (not 400).
        wrong_sha = "f" * 40
        assert (
            api(d, "POST", "/v1/sessions", {"repo_path": str(bare), "base_sha": wrong_sha})[0]
            == 502
        )

        # Normal session lifecycle.
        req = {"repo_path": str(bare), "base_sha": sha}
        code, session = api(d, "POST", "/v1/sessions", dict(req))
        assert code == 200, session
        assert set(session) == {
            "node",
            "daemon_id",
            "session_id",
            "boot_ms",
            "guest_cid",
            "restored_from_snapshot",
        }
        address = "/v1/sessions/" + str(session["session_id"])
        assert api(d, "POST", "/v1/sessions", {})[0] == 429
        assert api(d, "POST", "/v1/verify", {"verify_cmd": "true"})[0] == 429
        assert api(d, "POST", address + "/exec", {"cmd": "a"}) == (
            200,
            {"exit_code": 0, "stdout": "a", "stderr": "", "elapsed_ms": 1.5, "guest_uid": 1000},
        )
        # Guest transport error maps to HTTP 502 (not 400).
        assert api(d, "POST", address + "/exec", {"cmd": "TRUNCATED"})[0] == 502
        assert api(d, "POST", address + "/diff", {}) == (
            200,
            {"diff": "diff text", "changed_files": ["a.txt"], "base_sha": sha},
        )
        assert api(d, "DELETE", address) == (200, {"ok": True, "session_id": session["session_id"]})
        assert api(d, "DELETE", address)[0] == 404

        # Exec timeout returns HTTP 504, kills guest, and releases capacity slot.
        code, session2 = api(d, "POST", "/v1/sessions", {"use_snapshot": False})
        assert code == 200
        addr2 = "/v1/sessions/" + str(session2["session_id"])
        assert api(d, "POST", addr2 + "/exec", {"cmd": "HANG_FOREVER", "timeout_s": 1})[0] == 504
        assert api(d, "GET", "/v1/health")[1]["active_sessions"] == 0
        assert not list((root / "run").iterdir())

        # /v1/verify returns daemon-attested fields separate from runner_receipt.
        patch_text = "--- a/a.txt\n+++ b/a.txt\n@@ -1 +1 @@\n-before\n+after\n"
        verify = {
            **req,
            "patch": patch_text,
            "verify_cmd": "false",
        }
        seen: list[object] = []
        real_run = FirecrackerBackend.run_verified_receipt

        def observed(self: FirecrackerBackend, req: object) -> object:
            seen.append(d._health()["active_verifies"])
            return real_run(self, req)  # type: ignore[arg-type]

        monkeypatch.setattr(FirecrackerBackend, "run_verified_receipt", observed)
        code, resp = api(d, "POST", "/v1/verify", dict(verify))
        monkeypatch.setattr(FirecrackerBackend, "run_verified_receipt", real_run)
        # Health exposes in-flight one-shot verifies to other schedulers.
        assert seen == [1] and api(d, "GET", "/v1/health")[1]["active_verifies"] == 0
        assert code == 200, resp
        assert set(resp) == {
            "node",
            "daemon_id",
            "environment_digest",
            "base_sha",
            "patch_sha256",
            "verify_cmd_sha256",
            "security_acceptance",
            "runner_receipt",
        }
        assert len(str(resp["environment_digest"])) == 64
        assert resp["base_sha"] == sha
        assert resp["daemon_id"] == health["daemon_id"] == session["daemon_id"] == d.daemon_id
        assert resp["node"] == health["node"] == session["node"]
        assert resp["patch_sha256"] == hashlib.sha256(patch_text.encode()).hexdigest()
        assert resp["verify_cmd_sha256"] == hashlib.sha256(b"false").hexdigest()
        runner_receipt = cast(dict[str, object], resp["runner_receipt"])
        assert runner_receipt["exit_code"] == 7
        assert runner_receipt["network_interfaces"] == 0
        assert runner_receipt["firecracker_rc"] == 0
        assert (mirror / "a.txt").read_text() == "before\n"
        assert api(d, "POST", "/v1/verify", {**verify, "patch": "malformed"})[0] == 400
    finally:
        d.close()
    assert not list((root / "run").iterdir())


def test_mirror_rejects_group_writable_root_and_pins_against_swap(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = pool(root, monkeypatch)
    repos = root / "repos"
    good_bare, good_sha = init_mirror(repos / "good", content="good-data\n")
    evil_bare, _evil_sha = init_mirror(repos / "evil", content="evil-data\n")

    d = ClusterWorkerDaemon(
        port=0,
        token=TEST_TOKEN,
        pool=p,
        repo_root=repos,
        max_sessions=1,
    )
    d.start()
    try:
        # Group-writable repo_root itself must be rejected.
        repos.chmod(0o775)
        with pytest.raises(ValueError, match="root permissions"):
            d._checkout(
                worker_daemon._Repo(repo_path=str(good_bare), base_sha=good_sha),
                root / "bad-root-dest",
            )
        assert api(d, "POST", "/v1/sessions", {"repo_path": str(good_bare)})[0] == 400
        repos.chmod(0o755)

        # Mocked Git boundary: swap good_bare -> evil_bare right before git fetch runs.
        real_run = cast(Callable[..., subprocess.CompletedProcess[bytes]], subprocess.run)
        fetch_sources: list[str] = []
        swapped = False

        def intercepting_run(
            argv: list[str], *args: object, **kwargs: object
        ) -> subprocess.CompletedProcess[bytes]:
            nonlocal swapped
            if "fetch" in argv and not swapped:
                swapped = True
                fetch_sources.append(argv[-2])
                backup = repos / "good.git.orig"
                os.rename(good_bare, backup)
                os.rename(evil_bare, good_bare)
            return real_run(argv, *args, **kwargs)

        monkeypatch.setattr(worker_daemon.subprocess, "run", intercepting_run)
        dest = root / "pinned-checkout"
        sha_out, _identity = d._checkout(
            worker_daemon._Repo(repo_path=str(good_bare)),
            dest,
        )
        assert swapped
        assert fetch_sources and fetch_sources[0] != good_bare.as_uri()
        assert sha_out == good_sha
        assert (dest / "a.txt").read_text() == "good-data\n"
    finally:
        d.close()


def test_verify_detects_mid_run_artifact_mutation(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = pool(root, monkeypatch)
    mirror = root / "repos" / "mut"
    mirror.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    mirror.parent.chmod(0o755)
    mirror.mkdir(mode=0o755)
    mirror.chmod(0o755)
    subprocess.run(["git", "init", "-q", str(mirror)], check=True)
    (mirror / "mutate_kernel").write_text("1\n")
    subprocess.run(["git", "-C", str(mirror), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(mirror),
            "-c",
            "user.email=t@example.invalid",
            "-c",
            "user.name=test",
            "commit",
            "-qm",
            "initial",
        ],
        check=True,
    )
    harden_tree(mirror)
    sha = subprocess.check_output(
        ["git", "-C", str(mirror), "rev-parse", "HEAD"], text=True
    ).strip()
    d = ClusterWorkerDaemon(
        port=0,
        token=TEST_TOKEN,
        pool=p,
        backend=backend(root),
        repo_root=mirror.parent,
        max_sessions=1,
    )
    d.start()
    try:
        code, _ = api(
            d,
            "POST",
            "/v1/verify",
            {"repo_path": str(mirror), "base_sha": sha, "verify_cmd": "true"},
        )
        # Non-root cannot write 0o444 pinned kernel (502); root mutation triggers verify_intact (503).
        assert code in (502, 503)
    finally:
        d.close()


def test_admission_control_memory_and_ramdisk(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = pool(root, monkeypatch)
    d = ClusterWorkerDaemon(
        port=0,
        token=TEST_TOKEN,
        pool=p,
        max_sessions=4,
        min_host_free_mem_mib=1024,
        min_ramdisk_free_mib=512,
    )
    d.start()

    def fake_statvfs(total: int, free: int) -> Callable[[Path], tuple[int, int]]:
        def _stat(_path: Path) -> tuple[int, int]:
            return total, free

        return _stat

    def fake_tmpfs(flag: bool) -> Callable[[Path], bool]:
        def _check(_path: Path) -> bool:
            return flag

        return _check

    def no_cg(
        *,
        cgroup_root: Path = Path("/sys/fs/cgroup"),
        parent_cgroup: str | None = None,
        proc_cgroup_path: Path = Path("/proc/self/cgroup"),
    ) -> tuple[int | None, int | None]:
        return None, None

    monkeypatch.setattr(worker_daemon, "_is_memory_backed_fs", fake_tmpfs(False))
    monkeypatch.setattr(worker_daemon, "_read_cgroup_mem_mib", no_cg)

    try:
        # Insufficient MemAvailable rejects with 429.
        monkeypatch.setattr(worker_daemon, "_read_meminfo_mib", lambda: (8192, 1500))
        monkeypatch.setattr(worker_daemon, "_statvfs_mib", fake_statvfs(16384, 16384))
        assert api(d, "POST", "/v1/sessions", {"mem_mib": 1024, "use_snapshot": False})[0] == 429

        # Insufficient ramdisk free space (accounting for snapshot cache) rejects with 429.
        monkeypatch.setattr(worker_daemon, "_read_meminfo_mib", lambda: (32768, 24576))
        monkeypatch.setattr(worker_daemon, "_statvfs_mib", fake_statvfs(4096, 1200))
        assert (
            api(
                d,
                "POST",
                "/v1/sessions",
                {"mem_mib": 1024, "work_mib": 512, "use_snapshot": True},
            )[0]
            == 429
        )

        # Active sessions count toward total memory commitment.
        monkeypatch.setattr(worker_daemon, "_read_meminfo_mib", lambda: (4096, 3500))
        monkeypatch.setattr(worker_daemon, "_statvfs_mib", fake_statvfs(16384, 16384))
        code, s1 = api(d, "POST", "/v1/sessions", {"mem_mib": 1536, "use_snapshot": False})
        assert code == 200
        # 1536+256 active + 1536+256 new + 1024 headroom = 4608 > 4096 -> 429.
        assert api(d, "POST", "/v1/sessions", {"mem_mib": 1536, "use_snapshot": False})[0] == 429
        assert api(d, "DELETE", "/v1/sessions/" + str(s1["session_id"]))[0] == 200
    finally:
        d.close()


def test_admission_sequential_partly_resident_simultaneous_and_tmpfs(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = pool(root, monkeypatch)
    d = ClusterWorkerDaemon(
        port=0,
        token=TEST_TOKEN,
        pool=p,
        max_sessions=4,
        min_host_free_mem_mib=512,
        min_ramdisk_free_mib=512,
        mem_overhead_mib=256,
    )
    d.start()

    def fake_statvfs(total: int, free: int) -> Callable[[Path], tuple[int, int]]:
        def _stat(_path: Path) -> tuple[int, int]:
            return total, free

        return _stat

    def fake_tmpfs(flag: bool) -> Callable[[Path], bool]:
        def _check(_path: Path) -> bool:
            return flag

        return _check

    def zero_metric(_self: FirecrackerInteractiveSession) -> int:
        return 0

    def fixed_cg(
        limit: int | None, headroom: int | None
    ) -> Callable[..., tuple[int | None, int | None]]:
        def _cg(
            *,
            cgroup_root: Path = Path("/sys/fs/cgroup"),
            parent_cgroup: str | None = None,
            proc_cgroup_path: Path = Path("/proc/self/cgroup"),
        ) -> tuple[int | None, int | None]:
            return limit, headroom

        return _cg

    monkeypatch.setattr(worker_daemon, "_read_cgroup_mem_mib", fixed_cg(None, None))
    monkeypatch.setattr(worker_daemon, "_is_memory_backed_fs", fake_tmpfs(False))
    monkeypatch.setattr(FirecrackerInteractiveSession, "resident_mem_mib", zero_metric)
    monkeypatch.setattr(FirecrackerInteractiveSession, "work_disk_allocated_mib", zero_metric)

    try:
        # 1. Sequential partly-resident RAM: 5 GiB available on 16 GiB host, two sequential 3 GiB VMs.
        monkeypatch.setattr(worker_daemon, "_read_meminfo_mib", lambda: (16384, 5120))
        monkeypatch.setattr(worker_daemon, "_statvfs_mib", fake_statvfs(16384, 16384))
        c1, s1 = api(d, "POST", "/v1/sessions", {"mem_mib": 3072, "use_snapshot": False})
        assert c1 == 200
        # First VM touched 0 RAM so MemAvailable is still 5120; second 3 GiB must be rejected.
        assert api(d, "POST", "/v1/sessions", {"mem_mib": 3072, "use_snapshot": False})[0] == 429
        assert api(d, "DELETE", "/v1/sessions/" + str(s1["session_id"]))[0] == 200

        # 2. Sequential sparse work disks: 5 GiB free ramdisk, two sequential 3 GiB sparse disks.
        monkeypatch.setattr(worker_daemon, "_read_meminfo_mib", lambda: (32768, 32768))
        monkeypatch.setattr(worker_daemon, "_statvfs_mib", fake_statvfs(16384, 5120))
        c2, s2 = api(
            d, "POST", "/v1/sessions", {"mem_mib": 512, "work_mib": 3072, "use_snapshot": False}
        )
        assert c2 == 200
        assert (
            api(
                d,
                "POST",
                "/v1/sessions",
                {"mem_mib": 512, "work_mib": 3072, "use_snapshot": False},
            )[0]
            == 429
        )
        assert api(d, "DELETE", "/v1/sessions/" + str(s2["session_id"]))[0] == 200

        # 3. Tmpfs ramdisk: work disk bytes must also be deducted from host memory budget.
        monkeypatch.setattr(worker_daemon, "_is_memory_backed_fs", fake_tmpfs(True))
        monkeypatch.setattr(worker_daemon, "_read_meminfo_mib", lambda: (16384, 4096))
        monkeypatch.setattr(worker_daemon, "_statvfs_mib", fake_statvfs(16384, 16384))
        # 2048 mem + 256 overhead + 2048 tmpfs work + 512 headroom = 4864 > 4096 -> 429.
        assert (
            api(
                d,
                "POST",
                "/v1/sessions",
                {"mem_mib": 2048, "work_mib": 2048, "use_snapshot": False},
            )[0]
            == 429
        )
        monkeypatch.setattr(worker_daemon, "_is_memory_backed_fs", fake_tmpfs(False))

        # 4. Cgroup v2 memory ceiling below host total is enforced.
        monkeypatch.setattr(worker_daemon, "_read_meminfo_mib", lambda: (32768, 32768))
        monkeypatch.setattr(worker_daemon, "_read_cgroup_mem_mib", fixed_cg(3072, 2560))
        assert api(d, "POST", "/v1/sessions", {"mem_mib": 2560, "use_snapshot": False})[0] == 429
        monkeypatch.setattr(worker_daemon, "_read_cgroup_mem_mib", fixed_cg(None, None))

        # 5. Simultaneous concurrent admissions against 5 GiB available admit at most one 3 GiB VM.
        monkeypatch.setattr(worker_daemon, "_read_meminfo_mib", lambda: (16384, 5120))
        monkeypatch.setattr(worker_daemon, "_statvfs_mib", fake_statvfs(16384, 16384))
        gate = threading.Event()
        orig_create = cast(Callable[..., FirecrackerInteractiveSession], p.create)

        def delayed_create(*args: object, **kwargs: object) -> FirecrackerInteractiveSession:
            gate.wait(timeout=2)
            return orig_create(*args, **kwargs)

        monkeypatch.setattr(p, "create", delayed_create)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            f1 = ex.submit(api, d, "POST", "/v1/sessions", {"mem_mib": 3072, "use_snapshot": False})
            f2 = ex.submit(api, d, "POST", "/v1/sessions", {"mem_mib": 3072, "use_snapshot": False})
            time.sleep(0.1)
            gate.set()
            results = [f1.result(timeout=15), f2.result(timeout=15)]
        codes = sorted(code for code, _ in results)
        assert codes == [200, 429]
        for code, body in results:
            if code == 200:
                assert api(d, "DELETE", "/v1/sessions/" + str(body["session_id"]))[0] == 200
    finally:
        d.close()


def test_startup_sweep_cleans_orphans(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = pool(root, monkeypatch)
    stale_vm = root / "run" / "vm-stale123"
    stale_vm.mkdir(parents=True)
    stale_checkout = root / "checkout-old"
    stale_checkout.mkdir()
    orphan = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        cwd=stale_vm,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        vmm_start = firecracker._read_proc_starttime(orphan.pid)
        assert vmm_start is not None
        p.records.mkdir(mode=0o700, parents=True, exist_ok=True)
        (p.records / "vm-stale123.json").write_text(
            json.dumps(
                {
                    "version": 1,
                    "owner_id": "dead-daemon-nonce",
                    "owner_pid": 99999999,
                    "owner_starttime": 1,
                    "vm_id": "vm-stale123",
                    "namespace_root": str(p.ramdisk),
                    "jail_dir": str(stale_vm),
                    "run_dir": str(stale_vm / "root"),
                    "cgroup_path": None,
                    "jailer_uid": 60010,
                    "jailer_gid": 60010,
                    "vmm_pid": orphan.pid,
                    "vmm_starttime": vmm_start,
                }
            ),
            encoding="utf-8",
        )
        d = ClusterWorkerDaemon(port=0, token=TEST_TOKEN, pool=p, sweep_on_start=True)
        d.start()
        try:
            assert orphan.wait(timeout=5) != 0
            assert not stale_vm.exists()
            assert not (p.records / "vm-stale123.json").exists()
            assert not stale_checkout.exists()
        finally:
            d.close()
    finally:
        if orphan.poll() is None:
            orphan.kill()
            orphan.wait()


def test_namespace_lock_and_orphan_sweep_safety_zero_signals(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cg_root = root / "cgroup"
    p1 = pool(root, monkeypatch, cgroup_root=cg_root)
    p2 = pool(root, monkeypatch, cgroup_root=cg_root)

    def record_signal(target: list[tuple[int, int]]) -> Callable[[int, int], None]:
        def _kill(pid: int, sig: int) -> None:
            target.append((pid, sig))

        return _kill

    # 1. Second daemon targeting same namespace is blocked by exclusive flock with zero signals.
    signals_sent: list[tuple[int, int]] = []
    d1 = ClusterWorkerDaemon(port=0, token=TEST_TOKEN, pool=p1, sweep_on_start=True)
    d1.start()
    try:
        vm_live = p1.create(use_snapshot=False)
        try:
            with monkeypatch.context() as mp:
                mp.setattr(firecracker.os, "kill", record_signal(signals_sent))
                with pytest.raises(RuntimeError, match="locked by another live daemon"):
                    p2.sweep_orphans()
                with pytest.raises(RuntimeError, match="locked by another live daemon"):
                    p2.create(use_snapshot=False)
            assert signals_sent == []
            assert vm_live.jail_dir.is_dir()
        finally:
            vm_live.close()
    finally:
        d1.close()

    # 2. Stale PID, unrelated cgroup, and live second owner result in ZERO signals or deletions.
    sleeper = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    live_owner_proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        sleeper_start = firecracker._read_proc_starttime(sleeper.pid)
        owner_start = firecracker._read_proc_starttime(live_owner_proc.pid)
        assert sleeper_start is not None and owner_start is not None

        # Raw unrecorded firecracker.pid with live sleeper PID.
        unrecorded_run = root / "run" / "vm-rawpid" / "root"
        unrecorded_run.mkdir(parents=True)
        (unrecorded_run / "firecracker.pid").write_text(str(sleeper.pid))

        # Unrelated sibling cgroup under parent_cgroup (no record) + unrelated external cgroup.
        sibling_cg = cg_root / p2.parent_cgroup / "unrelated-service"
        sibling_cg.mkdir(parents=True)
        (sibling_cg / "cgroup.procs").write_text(f"{sleeper.pid}\n")
        external_cg = cg_root / "other-slice" / "vm-tampered"
        external_cg.mkdir(parents=True)
        (external_cg / "cgroup.procs").write_text(f"{sleeper.pid}\n")

        p2.records.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Record A: stale PID (wrong vmm_starttime).
        (p2.records / "vm-stalepid.json").write_text(
            json.dumps(
                {
                    "version": 1,
                    "owner_id": "dead-1",
                    "owner_pid": 99999999,
                    "owner_starttime": 1,
                    "vm_id": "vm-stalepid",
                    "namespace_root": str(p2.ramdisk),
                    "jail_dir": str(root / "run" / "vm-stalepid"),
                    "run_dir": str(root / "run" / "vm-stalepid" / "root"),
                    "cgroup_path": None,
                    "jailer_uid": 60020,
                    "jailer_gid": 60020,
                    "vmm_pid": sleeper.pid,
                    "vmm_starttime": sleeper_start + 99999,
                }
            )
        )
        # Record B: tampered record pointing to unrelated cgroup.
        tampered_jail = root / "run" / "vm-tampered"
        tampered_jail.mkdir(parents=True)
        (p2.records / "vm-tampered.json").write_text(
            json.dumps(
                {
                    "version": 1,
                    "owner_id": "dead-2",
                    "owner_pid": 99999999,
                    "owner_starttime": 1,
                    "vm_id": "vm-tampered",
                    "namespace_root": str(p2.ramdisk),
                    "jail_dir": str(tampered_jail),
                    "run_dir": str(tampered_jail / "root"),
                    "cgroup_path": str(external_cg),
                    "jailer_uid": 60021,
                    "jailer_gid": 60021,
                    "vmm_pid": sleeper.pid,
                    "vmm_starttime": sleeper_start,
                }
            )
        )
        # Record C: owned by a live second daemon process.
        live_owner_jail = root / "run" / "vm-liveowner"
        live_owner_jail.mkdir(parents=True)
        (p2.records / "vm-liveowner.json").write_text(
            json.dumps(
                {
                    "version": 1,
                    "owner_id": "other-live-daemon",
                    "owner_pid": live_owner_proc.pid,
                    "owner_starttime": owner_start,
                    "vm_id": "vm-liveowner",
                    "namespace_root": str(p2.ramdisk),
                    "jail_dir": str(live_owner_jail),
                    "run_dir": str(live_owner_jail / "root"),
                    "cgroup_path": None,
                    "jailer_uid": 60022,
                    "jailer_gid": 60022,
                    "vmm_pid": sleeper.pid,
                    "vmm_starttime": sleeper_start,
                }
            )
        )

        sweep_kills: list[tuple[int, int]] = []
        with monkeypatch.context() as mp:
            mp.setattr(firecracker.os, "kill", record_signal(sweep_kills))
            p2.sweep_orphans()

        assert sweep_kills == []
        assert sibling_cg.is_dir() and (sibling_cg / "cgroup.procs").is_file()
        assert external_cg.is_dir() and (external_cg / "cgroup.procs").is_file()
        assert tampered_jail.is_dir()
        assert live_owner_jail.is_dir() and (p2.records / "vm-liveowner.json").is_file()
        assert unrecorded_run.is_dir()
        assert sleeper.poll() is None and live_owner_proc.poll() is None
    finally:
        p2.close()
        for proc in (sleeper, live_owner_proc):
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def test_uid_quarantine_on_nonempty_cgroup_teardown(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cg_root = root / "cgroup"
    b = backend(root)
    fc = executable(root / "firecracker", "#!/bin/sh\nexit 0\n")
    fake_jailer = executable(root / "jailer", "#!/bin/sh\nexit 0\n")
    p = FirecrackerSnapshotPool(
        root,
        fc,
        b.kernel_path,
        b.rootfs_path,
        jailer_bin=fake_jailer,
        cgroup_root=cg_root,
        lock_dir=root / ".locks",
    )
    try:
        uid1, gid1 = p._alloc_uid_gid()
        vm_id = "vm-quarantine1"
        cg_dir = cg_root / p.parent_cgroup / vm_id
        cg_dir.mkdir(parents=True)
        # Missing cgroup.kill and populated 1 must quarantine UID without calling raw os.kill.
        (cg_dir / "cgroup.procs").write_text("999999\n")
        (cg_dir / "cgroup.events").write_text("populated 1\nfrozen 0\n")

        kill_calls: list[tuple[int, int]] = []

        def record_kill(pid: int, sig: int) -> None:
            kill_calls.append((pid, sig))

        monkeypatch.setattr(firecracker.os, "kill", record_kill)
        session = FirecrackerInteractiveSession(
            vm_id,
            root / "run",
            fc,
            b.kernel_path,
            b.rootfs_path,
            1,
            256,
            None,
            jailer=fake_jailer,
            jailer_uid=uid1,
            jailer_gid=gid1,
            parent_cgroup=p.parent_cgroup,
            cgroup_root=cg_root,
            on_close=lambda clean: p._release_uid(uid1, clean=clean, cgroup_dir=cg_dir),
        )
        session.close()
        assert kill_calls == []
        assert not session.teardown_clean
        assert uid1 in p.quarantined_uids

        # Subsequent allocation must NOT reuse the quarantined UID.
        uid2, _gid2 = p._alloc_uid_gid()
        assert uid2 != uid1
        p._release_uid(uid2, clean=True)

        # Populated descendant (empty direct cgroup.procs, but populated 1) must NOT reclaim.
        (cg_dir / "cgroup.procs").write_text("")
        (cg_dir / "cgroup.events").write_text("populated 1\nfrozen 0\n")
        assert p.reclaim_quarantined_uids() == 0
        assert uid1 in p.quarantined_uids

        # populated 0 without successful rmdir must NOT reclaim.
        (cg_dir / "cgroup.events").write_text("populated 0\nfrozen 0\n")
        assert p.reclaim_quarantined_uids() == 0
        assert uid1 in p.quarantined_uids

        # Simulate cgroupfs rmdir succeeding once populated 0 is confirmed.
        real_rmdir = os.rmdir

        def cgroupfs_rmdir(path: str | os.PathLike[str]) -> None:
            target = Path(path)
            if target == cg_dir:
                for child in list(target.iterdir()):
                    child.unlink()
            real_rmdir(target)

        monkeypatch.setattr(firecracker.os, "rmdir", cgroupfs_rmdir)
        assert p.reclaim_quarantined_uids() == 1
        assert uid1 not in p.quarantined_uids
        assert not cg_dir.exists()
        uid3, _gid3 = p._alloc_uid_gid()
        assert uid3 == uid1
        p._release_uid(uid3, clean=True)
    finally:
        p.close()


def test_reaper(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    d = ClusterWorkerDaemon(
        port=0, token=TEST_TOKEN, pool=pool(root, monkeypatch), idle_seconds=0.05
    )
    d.start()
    try:
        assert api(d, "POST", "/v1/sessions", {"use_snapshot": False})[0] == 200
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and list((root / "run").iterdir()):
            time.sleep(0.05)
        assert not list((root / "run").iterdir())
        assert api(d, "GET", "/v1/health")[1]["active_sessions"] == 0
    finally:
        d.close()


@pytest.mark.parametrize("host", ["0.0.0.0", "8.8.8.8", "224.0.0.1", "example.invalid"])
def test_private_bind_only(host: str) -> None:
    with pytest.raises(ValueError):
        ClusterWorkerDaemon(host, 0, token=TEST_TOKEN)


def test_gateway_file_and_environment(root: Path) -> None:
    path = root / "gateway.env"
    path.write_text(
        "# host-only\n"
        "SWARMLAB_UPSTREAM_URL=http://127.0.0.1:1\n"
        "SWARMLAB_UPSTREAM_API_KEY='file-secret-key'\n"
        f'SWARMLAB_SLOT_TOKENS_JSON=\'{{"slot-1":"{SLOT_TOKEN}"}}\'\n'
    )
    # World-readable env file is rejected.
    path.chmod(0o644)
    with pytest.raises(ValueError, match="permissions"):
        load_gateway(path, {"SWARMLAB_GATEWAY_PORT": "0"})

    # Symlink env file is rejected.
    sym = root / "gateway-link.env"
    sym.symlink_to(path)
    with pytest.raises(OSError):
        load_gateway(sym, {"SWARMLAB_GATEWAY_PORT": "0"})

    # FIFO with no writer must be rejected immediately without blocking.
    fifo = root / "gateway.fifo"
    os.mkfifo(fifo, 0o600)
    t0 = time.monotonic()
    with pytest.raises(ValueError, match="regular file"):
        load_gateway(fifo, {"SWARMLAB_GATEWAY_PORT": "0"})
    assert time.monotonic() - t0 < 2.0

    # 0600 env file is accepted.
    path.chmod(0o600)
    gateway = load_gateway(
        path, {"SWARMLAB_POOL_API_KEY": "override-secret-key", "SWARMLAB_GATEWAY_PORT": "0"}
    )
    assert "override-secret-key" not in repr(gateway)
    assert gateway.scrub_secret("override-secret-key") != "override-secret-key"
    assert gateway.slot_token("slot-1") == SLOT_TOKEN
    with gateway:
        assert gateway.server_port > 0

    # Non-loopback http upstream is rejected; https is accepted.
    with pytest.raises(ValueError, match="https"):
        load_gateway(
            path,
            {"SWARMLAB_UPSTREAM_URL": "http://10.77.0.1:18900", "SWARMLAB_GATEWAY_PORT": "0"},
        )
    https_gw = load_gateway(
        path,
        {"SWARMLAB_UPSTREAM_URL": "https://api.example.invalid", "SWARMLAB_GATEWAY_PORT": "0"},
    )
    assert https_gw is not None

    # Short slot tokens (<24 chars) and substring overlap with upstream key are rejected.
    with pytest.raises(ValueError, match="24 characters"):
        load_gateway(
            path,
            {
                "SWARMLAB_SLOT_TOKENS_JSON": json.dumps({"slot-1": "too-short"}),
                "SWARMLAB_GATEWAY_PORT": "0",
            },
        )
    with pytest.raises(ValueError, match="overlap"):
        load_gateway(
            path,
            {
                "SWARMLAB_POOL_API_KEY": "secret-pool-key-1234",
                "SWARMLAB_SLOT_TOKENS_JSON": json.dumps(
                    {"slot-1": "prefix-secret-pool-key-1234-suffix"}
                ),
                "SWARMLAB_GATEWAY_PORT": "0",
            },
        )

    with pytest.raises(ValueError):
        load_gateway(path, {"SWARMLAB_GATEWAY_HOST": "0.0.0.0"})
    with pytest.raises(ValueError, match="USD"):
        load_gateway(path, {"SWARMLAB_MAX_BUDGET_USD": "5"})


@pytest.fixture
def gateway_cli(root: Path) -> tuple[list[str], dict[str, str]]:
    env = {
        "PATH": os.defpath,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": os.environ.get(
            "PYTHONPATH", str(Path(__file__).resolve().parents[1] / "src")
        ),
        "SWARMLAB_UPSTREAM_URL": "http://127.0.0.1:1",
        "SWARMLAB_POOL_API_KEY": "sensitive-fixture",
        "SWARMLAB_GATEWAY_PORT": "0",
    }
    command = [
        sys.executable,
        "-B",
        "-m",
        "swarmlab.cluster.gateway_cli",
        "--announce-ready",
        "--env-file",
        str(root / "env"),
    ]
    return command, env


_STARTUP_ERROR = (
    "Gateway startup failed. Check bind address, credentials, slot tokens and upstream settings. "
    "Local USD limits are not supported.\n"
)


def test_gateway_cli_occupied_port(gateway_cli: tuple[list[str], dict[str, str]]) -> None:
    command, env = gateway_cli
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        env["SWARMLAB_GATEWAY_PORT"] = str(listener.getsockname()[1])
        gateway = load_gateway(Path(command[-1]), env)
        with pytest.raises(OSError) as exc:
            gateway.start()
        assert exc.value.errno == errno.EADDRINUSE
        result = subprocess.run(
            [*command, "--announce-port"], env=env, capture_output=True, timeout=30
        )
        assert (result.returncode, result.stdout, result.stderr) == (
            1,
            b"",
            _STARTUP_ERROR.encode(),
        )


@pytest.mark.parametrize("failure", ["selector", "socketpair", "thread"])
def test_gateway_cli_startup_unwinds_listener(
    gateway_cli: tuple[list[str], dict[str, str]],
    failure: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from swarmlab.cluster import gateway_cli as cli
    from swarmlab.cluster.inference_gateway import (
        InferenceGatewayServer,
        _GatewayThreadingHTTPServer,
    )

    command, env = gateway_cli
    gateway = load_gateway(Path(command[-1]), env)

    def load(*args: object) -> InferenceGatewayServer:
        return gateway

    addresses: list[tuple[str, int]] = []
    activate = _GatewayThreadingHTTPServer.server_activate

    def fail(*args: object) -> None:
        raise OSError("sensitive-fixture")

    def inject(server: _GatewayThreadingHTTPServer) -> None:
        activate(server)
        addresses.append(server.socket.getsockname())
        # Inject only after the CLI's independent signal selector is installed.
        if failure == "selector":
            patch.setattr(selectors, "DefaultSelector", fail)
        elif failure == "socketpair":
            patch.setattr(socket, "socketpair", fail)
        else:
            patch.setattr(threading.Thread, "start", fail)

    for via_cli in (False, True):
        with monkeypatch.context() as patch:
            patch.setattr(_GatewayThreadingHTTPServer, "server_activate", inject)
            if via_cli:
                patch.setattr(sys, "argv", [*command[3:], "--announce-port"])
                patch.setattr(cli, "load_gateway", load)
                assert cli.main() == 1
                assert capsys.readouterr() == ("", _STARTUP_ERROR)
            else:
                with pytest.raises(OSError, match="sensitive-fixture"):
                    gateway.start()
            assert gateway._httpd is None and gateway._thread is None
            with socket.socket() as probe:
                probe.bind(addresses.pop())


@pytest.mark.parametrize(
    ("sig", "announce_port"),
    [(signal.SIGTERM, False), (signal.SIGTERM, True), (signal.SIGINT, True)],
)
def test_gateway_cli_signal_and_no_secret_errors(
    gateway_cli: tuple[list[str], dict[str, str]], sig: signal.Signals, announce_port: bool
) -> None:
    command, env = gateway_cli
    if announce_port:
        command.append("--announce-port")
    with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        try:
            assert proc.stdout is not None
            output = b""
            deadline = time.monotonic() + 30
            with selectors.DefaultSelector() as selector:
                selector.register(proc.stdout, selectors.EVENT_READ)
                while output.count(b"\n") < (2 if announce_port else 1):
                    remaining = deadline - time.monotonic()
                    assert remaining > 0 and selector.select(remaining), output
                    chunk = os.read(proc.stdout.fileno(), 4096)
                    assert chunk, output
                    output += chunk
            if announce_port:
                port = int(output.partition(b"\n")[0].removeprefix(b"PORT "))
                assert output == f"PORT {port}\nREADY\n".encode()
                with socket.create_connection(("127.0.0.1", port), timeout=5):
                    pass
            else:
                assert output == b"READY\n"
            proc.send_signal(sig)
            assert proc.communicate(timeout=30) == (b"", b"")
            assert proc.returncode == 0
        finally:
            if proc.poll() is None:
                proc.kill()


def test_gateway_cli_sigterm_before_ready(gateway_cli: tuple[list[str], dict[str, str]]) -> None:
    command, env = gateway_cli
    # Deliver a real signal during startup, without racing interpreter imports.
    startup = """
import signal
from swarmlab.cluster import gateway_cli
load = gateway_cli.load_gateway
def interrupt(*args):
    signal.raise_signal(signal.SIGTERM)
    return load(*args)
gateway_cli.load_gateway = interrupt
raise SystemExit(gateway_cli.main())
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", startup, *command[4:]],
        env=env,
        capture_output=True,
        timeout=30,
    )
    assert (result.returncode, result.stdout, result.stderr) == (0, b"", b"")


# Each script delivers a real SIGTERM at a different pre-READY point, then checks
# from inside the process that no gateway thread survived and the port is closed.
_PRE_READY_EPILOGUE = """
import socket, sys, threading
status = gateway_cli.main()
left = [t.name for t in threading.enumerate() if t is not threading.main_thread()]
assert not left, left
for port in ports:
    try:
        socket.create_connection(("127.0.0.1", port), timeout=1).close()
    except ConnectionRefusedError:
        pass
    else:
        raise AssertionError("gateway still listening")
raise SystemExit(status)
"""

_SIGTERM_AFTER_LISTEN = """
import signal
from swarmlab.cluster import gateway_cli
from swarmlab.cluster.inference_gateway import InferenceGatewayServer
ports = []
start = InferenceGatewayServer.start
def start_then_signal(self):
    start(self)
    ports.append(self.server_port)
    # socketserver binds and listens in its constructor, so the port is live here.
    assert self.server_port > 0 and self._thread.is_alive()
    signal.raise_signal(signal.SIGTERM)
InferenceGatewayServer.start = start_then_signal
"""

_SIGTERM_BEFORE_WAKEUP_FD = """
import signal
from swarmlab.cluster import gateway_cli
ports = []
set_wakeup_fd = signal.set_wakeup_fd
calls = []
def signal_then_set(fd, **kwargs):
    calls.append(fd)
    if len(calls) == 1:
        assert signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL
        signal.raise_signal(signal.SIGTERM)
    return set_wakeup_fd(fd, **kwargs)
signal.set_wakeup_fd = signal_then_set
"""


@pytest.mark.parametrize(
    "prologue",
    [_SIGTERM_AFTER_LISTEN, _SIGTERM_BEFORE_WAKEUP_FD],
    ids=["after-start-listening", "between-handler-and-wakeup-fd"],
)
def test_gateway_cli_sigterm_pre_ready_windows(
    gateway_cli: tuple[list[str], dict[str, str]], prologue: str
) -> None:
    command, env = gateway_cli
    result = subprocess.run(
        [sys.executable, "-B", "-c", prologue + _PRE_READY_EPILOGUE, *command[4:]],
        env=env,
        capture_output=True,
        timeout=30,
    )
    assert (result.returncode, result.stdout, result.stderr) == (0, b"", b"")


def test_gateway_cli_off_main_thread_reports_signal_diagnostic(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from swarmlab.cluster import gateway_cli

    def unreachable(*_args: object) -> None:
        raise AssertionError("gateway must not load off the main thread")

    monkeypatch.setattr(gateway_cli, "load_gateway", unreachable)
    monkeypatch.setattr(sys, "argv", ["gateway_cli", "--announce-ready"])
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    results: list[int] = []
    worker = threading.Thread(target=lambda: results.append(gateway_cli.main()))
    worker.start()
    worker.join(timeout=30)
    assert not worker.is_alive()
    assert results == [2]
    out, err = capsys.readouterr()
    assert out == ""
    assert "main thread" in err
    assert "Gateway startup failed" not in err
    assert {sig: signal.getsignal(sig) for sig in handlers} == handlers


def _bounded_calls(*calls: Callable[[], None]) -> None:
    errors: list[BaseException] = []
    barrier = threading.Barrier(len(calls), timeout=3)

    def run(call: Callable[[], None]) -> None:
        try:
            barrier.wait()
            call()
        except BaseException as error:
            errors.append(error)

    workers = [threading.Thread(target=run, args=(call,), daemon=True) for call in calls]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=5)
        assert not worker.is_alive(), "gateway lifecycle call hung"
    if errors:
        raise errors[0]


def test_inference_gateway_concurrent_shutdown(
    gateway_cli: tuple[list[str], dict[str, str]],
) -> None:
    command, env = gateway_cli
    gateway = load_gateway(Path(command[-1]), env)
    gateway.start()
    httpd = gateway._httpd
    assert httpd is not None
    _bounded_calls(*([httpd.shutdown] * 8))
    _bounded_calls(gateway.stop)
    _bounded_calls(httpd.shutdown)


def _thread_context_switches(native_id: int) -> int:
    status = Path(f"/proc/self/task/{native_id}/status").read_text(encoding="utf-8")
    return sum(
        int(line.split(":", 1)[1])
        for line in status.splitlines()
        if line.startswith(("voluntary_ctxt_switches:", "nonvoluntary_ctxt_switches:"))
    )


@pytest.mark.skipif(not Path("/proc/self/task").is_dir(), reason="needs Linux procfs")
def test_inference_gateway_server_thread_idles_without_polling(root: Path) -> None:
    from swarmlab.cluster.inference_gateway import InferenceGatewayServer

    path = root / "gateway.env"
    path.write_text("SWARMLAB_UPSTREAM_URL=http://127.0.0.1:1\n", encoding="utf-8")
    path.chmod(0o600)
    gateway = load_gateway(path, {"SWARMLAB_POOL_API_KEY": "k", "SWARMLAB_GATEWAY_PORT": "0"})
    assert isinstance(gateway, InferenceGatewayServer)
    gateway.start()
    try:
        thread = gateway._thread
        assert thread is not None and thread.native_id is not None
        # Prove the loop is live before sampling idle wakeups.
        with socket.create_connection(("127.0.0.1", gateway.server_port), timeout=5) as client:
            client.sendall(b"GET / HTTP/1.0\r\n\r\n")
            assert client.recv(1024).startswith(b"HTTP/")
        time.sleep(0.2)
        before = _thread_context_switches(thread.native_id)
        time.sleep(1.0)
        idle_wakeups = _thread_context_switches(thread.native_id) - before
        # poll_interval=0.1 produced ~10 wakeups/s here.
        assert idle_wakeups <= 2, idle_wakeups
    finally:
        started = time.monotonic()
        _bounded_calls(gateway.stop)
        elapsed = time.monotonic() - started
    assert elapsed < 0.5, elapsed
    assert not thread.is_alive()


def test_inference_gateway_shutdown_without_serve_loop_does_not_hang(root: Path) -> None:
    from swarmlab.cluster.inference_gateway import _GatewayThreadingHTTPServer

    path = root / "gateway.env"
    path.write_text("SWARMLAB_UPSTREAM_URL=http://127.0.0.1:1\n", encoding="utf-8")
    path.chmod(0o600)
    gateway = load_gateway(path, {"SWARMLAB_POOL_API_KEY": "k", "SWARMLAB_GATEWAY_PORT": "0"})
    httpd = _GatewayThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler, gateway)
    _bounded_calls(httpd.shutdown)
    _bounded_calls(httpd.serve_forever)
    _bounded_calls(httpd.server_close)
    _bounded_calls(httpd.shutdown)


def test_gateway_cli_invalid_settings(gateway_cli: tuple[list[str], dict[str, str]]) -> None:
    command, env = gateway_cli
    invalid = subprocess.run(
        command,
        env={**env, "SWARMLAB_GATEWAY_HOST": "sensitive-fixture"},
        capture_output=True,
        timeout=30,
    )
    assert invalid.returncode != 0 and b"sensitive-fixture" not in invalid.stderr + invalid.stdout


def test_session_cleanup_on_boot_failure(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = pool(root, monkeypatch)
    executable(p.firecracker, "#!/bin/sh\nexit 1\n")
    d = ClusterWorkerDaemon(port=0, token=TEST_TOKEN, pool=p, max_sessions=1)
    d.start()
    try:
        for _ in range(2):
            assert api(d, "POST", "/v1/sessions", {"use_snapshot": False})[0] == 503
        assert api(d, "GET", "/v1/health")[1]["active_sessions"] == 0
        assert not list((root / "run").iterdir())
    finally:
        d.close()


class _DrainClock:
    def __init__(self, cgroup: Path, *, drain_after: float | None = None) -> None:
        self.cgroup = cgroup
        self.drain_after = drain_after
        self.now = 0.0
        self.killed_at: float | None = None

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        kill = self.cgroup / "cgroup.kill"
        if self.killed_at is None and kill.exists() and kill.read_text() == "1":
            self.killed_at = self.now
        self.now = round(self.now + seconds, 6)
        if (
            self.killed_at is not None
            and self.drain_after is not None
            and self.now >= self.killed_at + self.drain_after
        ):
            (self.cgroup / "cgroup.events").write_text("populated 0\n")


def _simulate_cgroup_rmdir(cg: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real_rmdir = os.rmdir

    def cgroupfs_rmdir(directory: str | os.PathLike[str], *, dir_fd: int | None = None) -> None:
        if Path(directory) == cg:
            assert (cg / "cgroup.events").read_text() == "populated 0\n"
            for control in cg.iterdir():
                control.unlink()
        real_rmdir(directory, dir_fd=dir_fd)

    monkeypatch.setattr(firecracker.os, "rmdir", cgroupfs_rmdir)


@pytest.mark.parametrize("path", ["close", "reclaim", "sweep"])
def test_late_cgroup_drain(root: Path, monkeypatch: pytest.MonkeyPatch, path: str) -> None:
    p = pool(root, monkeypatch)
    try:
        vm_id = "vm-latedrain"
        cg = p.cgroup_root / p.parent_cgroup / vm_id
        cg.mkdir(parents=True)
        (cg / "cgroup.procs").touch()
        (cg / "cgroup.events").write_text("populated 1\n")
        (cg / "cgroup.kill").touch()
        clock = _DrainClock(cg, drain_after=3.0)
        monkeypatch.setattr(firecracker, "time", clock)
        _simulate_cgroup_rmdir(cg, monkeypatch)
        if path == "reclaim":
            assert firecracker.reclaim_vm(p.cgroup_root, p.parent_cgroup, vm_id)
        else:
            uid, gid = p._alloc_uid_gid()
            p.records.mkdir(mode=0o700, exist_ok=True)
            record = p.records / f"{vm_id}.json"
            vm = FirecrackerInteractiveSession(
                vm_id,
                root / "run",
                p.firecracker,
                p.kernel,
                p.rootfs,
                1,
                24576,
                None,
                jailer=executable(root / "jailer", "#!/bin/sh\nexit 0\n"),
                jailer_uid=uid,
                jailer_gid=gid,
                parent_cgroup=p.parent_cgroup,
                cgroup_root=p.cgroup_root,
                record_path=record,
                owner_id=p.owner_id,
                namespace_root=p.ramdisk,
                on_close=lambda clean: p._release_uid(uid, clean=clean, cgroup_dir=cg),
            )
            vm.run_dir.mkdir(parents=True)
            vm._persist_record()
            if path == "sweep":
                orphan = json.loads(record.read_text())
                orphan.update(owner_id="dead-owner", owner_pid=99999999, owner_starttime=1)
                record.write_text(json.dumps(orphan))
            assert record.is_file()
            if path == "close":
                vm.close()
                assert vm.teardown_clean
                assert p._alloc_uid_gid() == (uid, gid)
            else:
                assert p.sweep_orphans() == 1
            assert uid not in p.quarantined_uids
            assert not vm.jail_dir.exists()
            assert not record.exists()
        assert not cg.exists()
        assert clock.killed_at is not None
        assert clock.now - clock.killed_at == 3.0
    finally:
        p.close()


@pytest.mark.parametrize("missing_kill", [False, True])
def test_resident_teardown_retries_only_on_later_sweeps(
    root: Path, monkeypatch: pytest.MonkeyPatch, missing_kill: bool
) -> None:
    p = pool(root, monkeypatch)
    try:
        vm = FirecrackerInteractiveSession(
            "vm-retry",
            root / "run",
            p.firecracker,
            p.kernel,
            p.rootfs,
            1,
            256,
            None,
            jailer=executable(root / "jailer", "#!/bin/sh\nexit 0\n"),
            parent_cgroup=p.parent_cgroup,
            cgroup_root=p.cgroup_root,
        )
        cg = vm.cgroup_dir
        assert cg is not None
        cg.mkdir(parents=True)
        (cg / "cgroup.events").write_text("populated 1\n")
        (cg / "cgroup.procs").touch()
        kill = cg / "cgroup.kill"
        if not missing_kill:
            kill.touch()
        clock = _DrainClock(cg)
        monkeypatch.setattr(firecracker, "time", clock)
        reclaim = Mock(wraps=firecracker.reclaim_vm)
        monkeypatch.setattr(worker_daemon, "reclaim_vm", reclaim)
        adapter = worker_daemon.ResidentOnlyAdapter()
        assert not adapter.teardown(vm)
        reclaim.assert_not_called()
        elapsed = 0.5 if missing_kill else 60.5
        assert clock.now == elapsed
        # A retry must issue the kill even if an earlier write failed.
        kill.write_text("")
        assert not adapter.teardown(vm)
        assert kill.read_text() == "1"
        assert clock.now == elapsed
        (cg / "cgroup.events").write_text("populated 0\n")
        assert not adapter.teardown(vm)  # Ordinary directories still refuse rmdir.
        _simulate_cgroup_rmdir(cg, monkeypatch)
        assert adapter.teardown(vm)
        assert not cg.exists()
    finally:
        p.close()


def test_cgroup_teardown_never_signals_raw_pids_on_kill_failure_or_descendants(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cg_root = root / "cgroup"
    b = backend(root)
    fc = executable(root / "firecracker", "#!/bin/sh\nexit 0\n")
    fake_jailer = executable(root / "jailer", "#!/bin/sh\nexit 0\n")
    p = FirecrackerSnapshotPool(
        root,
        fc,
        b.kernel_path,
        b.rootfs_path,
        jailer_bin=fake_jailer,
        cgroup_root=cg_root,
        lock_dir=root / ".locks",
    )
    kill_calls: list[tuple[int, int]] = []

    def record_kill(pid: int, sig: int) -> None:
        kill_calls.append((pid, sig))

    monkeypatch.setattr(firecracker.os, "kill", record_kill)
    try:
        # Case 1: cgroup.kill exists but write fails (read-only 0o400) -> 0 os.kill, UID quarantined.
        uid1, gid1 = p._alloc_uid_gid()
        vm1 = "vm-killfail1"
        cg1 = cg_root / p.parent_cgroup / vm1
        cg1.mkdir(parents=True)
        (cg1 / "cgroup.procs").write_text("424242\n")
        (cg1 / "cgroup.events").write_text("populated 1\nfrozen 0\n")
        (cg1 / "cgroup.kill").write_text("")
        (cg1 / "cgroup.kill").chmod(0o400)
        s1 = FirecrackerInteractiveSession(
            vm1,
            root / "run",
            fc,
            b.kernel_path,
            b.rootfs_path,
            1,
            256,
            None,
            jailer=fake_jailer,
            jailer_uid=uid1,
            jailer_gid=gid1,
            parent_cgroup=p.parent_cgroup,
            cgroup_root=cg_root,
            on_close=lambda clean: p._release_uid(uid1, clean=clean, cgroup_dir=cg1),
        )
        with monkeypatch.context() as mp:
            mp.setattr(firecracker, "time", _DrainClock(cg1))
            s1.close()
        assert kill_calls == []
        assert not s1.teardown_clean
        assert uid1 in p.quarantined_uids

        # Case 2: direct cgroup.procs empty, but descendant populated (populated 1 in cgroup.events).
        uid2, gid2 = p._alloc_uid_gid()
        vm2 = "vm-descpop1"
        cg2 = cg_root / p.parent_cgroup / vm2
        cg2.mkdir(parents=True)
        (cg2 / "cgroup.procs").write_text("")
        (cg2 / "cgroup.events").write_text("populated 1\nfrozen 0\n")
        (cg2 / "cgroup.kill").write_text("")
        s2 = FirecrackerInteractiveSession(
            vm2,
            root / "run",
            fc,
            b.kernel_path,
            b.rootfs_path,
            1,
            256,
            None,
            jailer=fake_jailer,
            jailer_uid=uid2,
            jailer_gid=gid2,
            parent_cgroup=p.parent_cgroup,
            cgroup_root=cg_root,
            on_close=lambda clean: p._release_uid(uid2, clean=clean, cgroup_dir=cg2),
            record_path=p.records / f"{vm2}.json",
            owner_id=p.owner_id,
            namespace_root=p.ramdisk,
        )
        p.records.mkdir(mode=0o700, exist_ok=True)
        s2.run_dir.mkdir(parents=True)
        s2._persist_record()
        clock = _DrainClock(cg2)
        with monkeypatch.context() as mp:
            mp.setattr(firecracker, "time", clock)
            s2.close()
        assert clock.killed_at is not None
        assert clock.now - clock.killed_at == 60.0
        assert kill_calls == []
        assert not s2.teardown_clean
        assert uid2 in p.quarantined_uids
        assert (p.records / f"{vm2}.json").is_file()
        assert s2.jail_dir.is_dir()

        # Case 3: sweep_orphans on a jailed record with populated descendant never calls os.kill.
        vm3 = "vm-sweeppop1"
        cg3 = cg_root / p.parent_cgroup / vm3
        cg3.mkdir(parents=True)
        (cg3 / "cgroup.procs").write_text("")
        (cg3 / "cgroup.events").write_text("populated 1\nfrozen 0\n")
        p.records.mkdir(mode=0o700, parents=True, exist_ok=True)
        (p.records / f"{vm3}.json").write_text(
            json.dumps(
                {
                    "version": 1,
                    "owner_id": "dead-owner",
                    "owner_pid": 99999999,
                    "owner_starttime": 1,
                    "vm_id": vm3,
                    "namespace_root": str(p.ramdisk),
                    "jail_dir": str(root / "run" / fc.name / vm3),
                    "run_dir": str(root / "run" / fc.name / vm3 / "root"),
                    "cgroup_path": str(cg3),
                    "jailer_uid": 60050,
                    "jailer_gid": 60050,
                    "vmm_pid": 424242,
                    "vmm_starttime": 1,
                }
            ),
            encoding="utf-8",
        )
        with monkeypatch.context() as mp:
            mp.setattr(firecracker, "time", clock)
            p.sweep_orphans()
        assert kill_calls == []
        assert 60050 in p.quarantined_uids
    finally:
        p.close()


def test_copy_git_dir_from_fd_no_fd_leak_and_rejects_alternates(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repos = root / "repos"
    work = repos / "multidir"
    work.mkdir(mode=0o755, parents=True)
    subprocess.run(["git", "init", "-q", str(work)], check=True)
    for idx in range(12):
        sub = work / f"dir_{idx}"
        sub.mkdir()
        (sub / f"file_{idx}.txt").write_text(f"payload-{idx}\n")
        subprocess.run(["git", "-C", str(work), "add", "."], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                str(work),
                "-c",
                "user.email=t@example.invalid",
                "-c",
                "user.name=test",
                "commit",
                "-qm",
                f"commit-{idx}",
            ],
            check=True,
        )
    bare = repos / "multidir.git"
    subprocess.run(["git", "clone", "-q", "--bare", str(work), str(bare)], check=True)
    harden_tree(repos)
    repos.chmod(0o755)

    p = pool(root, monkeypatch)
    d = ClusterWorkerDaemon(port=0, token=TEST_TOKEN, pool=p, repo_root=repos, max_sessions=1)
    d.start()
    try:
        # Warm up once, then establish FD baseline across 20 full mirror copies.
        baseline = len(os.listdir("/proc/self/fd"))
        for i in range(20):
            mfd, _mirror, _mid = d._open_verified_mirror_fd(str(bare))
            dst = root / f"copy-{i}"
            try:
                worker_daemon._copy_git_dir_from_fd(
                    mfd,
                    dst,
                    allowed_uids=worker_daemon._trusted_uids(),
                    max_bytes=16 * 1024 * 1024,
                )
            finally:
                os.close(mfd)
        assert len(os.listdir("/proc/self/fd")) == baseline

        # Rejected symlink, oversized copy, and objects/info/alternates must also leak 0 FDs.
        sym_bare = repos / "sym.git"
        subprocess.run(["git", "clone", "-q", "--bare", str(work), str(sym_bare)], check=True)
        (sym_bare / "objects" / "badlink").symlink_to("/etc/passwd")
        harden_tree(sym_bare)
        mfd, _, _ = d._open_verified_mirror_fd(str(sym_bare))
        try:
            with pytest.raises(worker_daemon.MirrorError):
                worker_daemon._copy_git_dir_from_fd(
                    mfd,
                    root / "copy-sym",
                    allowed_uids=worker_daemon._trusted_uids(),
                    max_bytes=16 * 1024 * 1024,
                )
        finally:
            os.close(mfd)
        assert len(os.listdir("/proc/self/fd")) == baseline

        alt_bare = repos / "alt.git"
        subprocess.run(["git", "clone", "-q", "--bare", str(work), str(alt_bare)], check=True)
        (alt_bare / "objects" / "info").mkdir(parents=True, exist_ok=True)
        (alt_bare / "objects" / "info" / "alternates").write_text("/nonexistent/objects\n")
        harden_tree(alt_bare)
        mfd, _, _ = d._open_verified_mirror_fd(str(alt_bare))
        try:
            with pytest.raises(ValueError, match="alternates"):
                worker_daemon._copy_git_dir_from_fd(
                    mfd,
                    root / "copy-alt",
                    allowed_uids=worker_daemon._trusted_uids(),
                    max_bytes=16 * 1024 * 1024,
                )
        finally:
            os.close(mfd)
        assert len(os.listdir("/proc/self/fd")) == baseline
    finally:
        d.close()


def test_verify_reuses_shared_ramdisk_artifact_cache_and_accounts_admission(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = pool(root, monkeypatch)
    b = backend(root)
    # Give rootfs a measurable 2 MiB payload to prove admission accounting and reuse.
    b.rootfs_path.write_bytes(b"R" * (2 * 1024 * 1024))
    b.rootfs_path.chmod(0o644)
    d = ClusterWorkerDaemon(
        port=0,
        token=TEST_TOKEN,
        pool=p,
        backend=b,
        max_sessions=2,
        min_host_free_mem_mib=100,
        min_ramdisk_free_mib=100,
        mem_overhead_mib=64,
    )
    d.start()
    try:
        assert d.backend.artifact_cache is p.artifact_cache
        pending = d.backend.pending_artifact_stage_mib()
        assert pending == 3

        def no_cg(
            *,
            cgroup_root: Path = Path("/sys/fs/cgroup"),
            parent_cgroup: str | None = None,
            proc_cgroup_path: Path = Path("/proc/self/cgroup"),
        ) -> tuple[int | None, int | None]:
            return None, None

        def is_tmpfs(_p: Path) -> bool:
            return True

        def fake_statvfs(total: int, free: int) -> Callable[[Path], tuple[int, int]]:
            def _stat(_p: Path) -> tuple[int, int]:
                return total, free

            return _stat

        monkeypatch.setattr(worker_daemon, "_read_cgroup_mem_mib", no_cg)
        monkeypatch.setattr(worker_daemon, "_is_memory_backed_fs", is_tmpfs)
        monkeypatch.setattr(worker_daemon, "_read_meminfo_mib", lambda: (4096, 4096))

        # Ramdisk free 614 MiB < work(512) + pending_artifact_stage(3) + min_free(100) = 615 -> 429.
        monkeypatch.setattr(worker_daemon, "_statvfs_mib", fake_statvfs(4096, 614))
        code, _ = api(
            d,
            "POST",
            "/v1/verify",
            {"vcpus": 1, "mem_mib": 256, "verify_cmd": "true"},
        )
        assert code == 429
        assert not p.artifacts_dir.exists() or not list(p.artifacts_dir.iterdir())

        # With sufficient ramdisk free space, /v1/verify stages under pool.artifacts_dir (not /tmp).
        monkeypatch.setattr(worker_daemon, "_statvfs_mib", fake_statvfs(4096, 2048))
        c1, r1 = api(
            d,
            "POST",
            "/v1/verify",
            {"vcpus": 1, "mem_mib": 256, "verify_cmd": "true"},
        )
        assert c1 == 200
        art_dirs = [x for x in p.artifacts_dir.iterdir() if x.is_dir()]
        assert len(art_dirs) == 1
        assert d.backend.pending_artifact_stage_mib() == 0
        assert p.snapshot_disk_usage_mib() >= 2

        # Second verify with different vcpus/mem_mib reuses the exact same staged directory
        # while recording a distinct environment_digest.
        c2, r2 = api(
            d,
            "POST",
            "/v1/verify",
            {"vcpus": 2, "mem_mib": 512, "verify_cmd": "true"},
        )
        assert c2 == 200
        assert [x for x in p.artifacts_dir.iterdir() if x.is_dir()] == art_dirs
        assert r1["environment_digest"] != r2["environment_digest"]
    finally:
        d.close()


def test_git_staging_enforced_before_and_during_writes(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repos = root / "repos"
    repos.mkdir(mode=0o755, parents=True)
    p = pool(root, monkeypatch)
    d = ClusterWorkerDaemon(
        port=0,
        token=TEST_TOKEN,
        pool=p,
        repo_root=repos,
        max_sessions=1,
        max_staging_mib=1,
    )
    d.start()
    try:
        # 1. Oversized mirror copy aborts mid-copy before exceeding max_bytes.
        big_mirror = repos / "bigcopy"
        big_mirror.mkdir(mode=0o755)
        for i in range(5):
            (big_mirror / f"chunk_{i}.bin").write_bytes(b"X" * 300_000)
        harden_tree(repos)
        repos.chmod(0o755)
        dst_mid = root / "mid-copy-dst"
        mfd, _, _ = d._open_verified_mirror_fd(str(big_mirror))
        try:
            with pytest.raises(worker_daemon.MirrorError, match="staging disk budget"):
                worker_daemon._copy_git_dir_from_fd(
                    mfd,
                    dst_mid,
                    allowed_uids=worker_daemon._trusted_uids(),
                    max_bytes=500_000,
                )
        finally:
            os.close(mfd)
        assert worker_daemon._dir_size_bytes(dst_mid) <= 500_000

        # 2. Highly compressible blob (tiny pack, 2 MiB expanded) rejected by ls-tree BEFORE checkout.
        bomb_work = repos / "bomb-work"
        bomb_work.mkdir(mode=0o755)
        subprocess.run(["git", "init", "-q", str(bomb_work)], check=True)
        (bomb_work / "zeros.bin").write_bytes(b"\x00" * (2 * 1024 * 1024))
        subprocess.run(["git", "-C", str(bomb_work), "add", "."], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                str(bomb_work),
                "-c",
                "user.email=t@example.invalid",
                "-c",
                "user.name=test",
                "commit",
                "-qm",
                "bomb",
            ],
            check=True,
        )
        bomb_bare = repos / "bomb.git"
        subprocess.run(["git", "clone", "-q", "--bare", str(bomb_work), str(bomb_bare)], check=True)
        harden_tree(repos)
        repos.chmod(0o755)

        checkout_called = False
        real_run = cast(Callable[..., subprocess.CompletedProcess[bytes]], subprocess.run)

        def spy_run(
            argv: list[str], *args: object, **kwargs: object
        ) -> subprocess.CompletedProcess[bytes]:
            nonlocal checkout_called
            if "checkout" in argv:
                checkout_called = True
            return real_run(argv, *args, **kwargs)

        bomb_dest = root / "bomb-dest"
        with monkeypatch.context() as mp:
            mp.setattr(worker_daemon.subprocess, "run", spy_run)
            with pytest.raises(worker_daemon.MirrorError, match="staging disk budget"):
                d._checkout(worker_daemon._Repo(repo_path=str(bomb_bare)), bomb_dest)
        assert not checkout_called
        assert not (bomb_dest / "zeros.bin").exists()

        # 3. Uncompressible 1.5 MiB blob rejected DURING git fetch by RLIMIT_FSIZE.
        rand_work = repos / "rand-work"
        rand_work.mkdir(mode=0o755)
        subprocess.run(["git", "init", "-q", str(rand_work)], check=True)
        (rand_work / "rand.bin").write_bytes(os.urandom(1_600_000))
        subprocess.run(["git", "-C", str(rand_work), "add", "."], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                str(rand_work),
                "-c",
                "user.email=t@example.invalid",
                "-c",
                "user.name=test",
                "commit",
                "-qm",
                "rand",
            ],
            check=True,
        )
        rand_bare = repos / "rand.git"
        subprocess.run(["git", "clone", "-q", "--bare", str(rand_work), str(rand_bare)], check=True)
        harden_tree(repos)
        repos.chmod(0o755)
        # Allow mirror copy to succeed (2 MiB), then cap git fetch via max_staging_mib=1.
        d2 = ClusterWorkerDaemon(
            port=0,
            token=TEST_TOKEN,
            pool=p,
            repo_root=repos,
            allowed_repo_urls=(),
            max_sessions=1,
            max_staging_mib=1,
        )
        # Direct mirror copy is already bounded at 1 MiB, so mirror copy rejects mid-copy too.
        with pytest.raises(worker_daemon.MirrorError):
            d2._checkout(worker_daemon._Repo(repo_path=str(rand_bare)), root / "rand-dest")
        # Also test git fetch RLIMIT_FSIZE directly by temporarily bypassing mirror copy cap.
        orig_copy = worker_daemon._copy_git_dir_from_fd

        def generous_copy(
            src_fd: int,
            dst_dir: Path,
            *,
            allowed_uids: set[int],
            max_bytes: int,
            max_files: int = 65536,
        ) -> int:
            return orig_copy(
                src_fd,
                dst_dir,
                allowed_uids=allowed_uids,
                max_bytes=10 * 1024 * 1024,
                max_files=max_files,
            )

        with monkeypatch.context() as mp:
            mp.setattr(worker_daemon, "_copy_git_dir_from_fd", generous_copy)
            with pytest.raises(worker_daemon.MirrorError):
                d2._checkout(
                    worker_daemon._Repo(repo_path=str(rand_bare)), root / "rand-fetch-dest"
                )
        d2.server.server_close()
    finally:
        d.close()


def test_hierarchical_cgroup_v2_memory_headroom(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cg_root = root / "cg"
    parent_cg = cg_root / "tenant.slice"
    leaf_cg = parent_cg / "worker.service"
    leaf_cg.mkdir(parents=True)
    proc_cg = root / "proc_cgroup"
    proc_cg.write_text("0::/tenant.slice/worker.service\n", encoding="utf-8")

    # 1. Unlimited leaf (memory.max=max) beneath a nearly full finite parent.
    (parent_cg / "memory.max").write_text(str(4096 * 1024 * 1024), encoding="utf-8")
    (parent_cg / "memory.current").write_text(str(3800 * 1024 * 1024), encoding="utf-8")
    (leaf_cg / "memory.max").write_text("max\n", encoding="utf-8")
    (leaf_cg / "memory.current").write_text(str(50 * 1024 * 1024), encoding="utf-8")
    assert worker_daemon._read_cgroup_mem_mib(
        cgroup_root=cg_root, parent_cgroup="swarmlab-fc", proc_cgroup_path=proc_cg
    ) == (4096, 296)

    # 2. Finite leaf beneath a tighter finite parent (parent has tighter ceiling and headroom).
    (parent_cg / "memory.max").write_text(str(2048 * 1024 * 1024), encoding="utf-8")
    (parent_cg / "memory.current").write_text(str(1800 * 1024 * 1024), encoding="utf-8")
    (leaf_cg / "memory.max").write_text(str(4096 * 1024 * 1024), encoding="utf-8")
    (leaf_cg / "memory.current").write_text(str(100 * 1024 * 1024), encoding="utf-8")
    assert worker_daemon._read_cgroup_mem_mib(
        cgroup_root=cg_root, parent_cgroup="swarmlab-fc", proc_cgroup_path=proc_cg
    ) == (2048, 248)

    # 3. Finite leaf with tighter ceiling, parent with tighter remaining headroom from siblings.
    (parent_cg / "memory.max").write_text(str(4096 * 1024 * 1024), encoding="utf-8")
    (parent_cg / "memory.current").write_text(str(3800 * 1024 * 1024), encoding="utf-8")
    (leaf_cg / "memory.max").write_text(str(2048 * 1024 * 1024), encoding="utf-8")
    (leaf_cg / "memory.current").write_text(str(100 * 1024 * 1024), encoding="utf-8")
    assert worker_daemon._read_cgroup_mem_mib(
        cgroup_root=cg_root, parent_cgroup="swarmlab-fc", proc_cgroup_path=proc_cg
    ) == (2048, 296)

    # 4. Admission enforces unlimited leaf beneath nearly full finite parent via daemon API.
    (parent_cg / "memory.max").write_text(str(4096 * 1024 * 1024), encoding="utf-8")
    (parent_cg / "memory.current").write_text(str(3800 * 1024 * 1024), encoding="utf-8")
    (leaf_cg / "memory.max").write_text("max\n", encoding="utf-8")

    p = pool(root, monkeypatch, cgroup_root=cg_root)
    d = ClusterWorkerDaemon(
        port=0,
        token=TEST_TOKEN,
        pool=p,
        max_sessions=2,
        min_host_free_mem_mib=128,
        min_ramdisk_free_mib=128,
        mem_overhead_mib=64,
    )
    d.start()
    try:
        real_cg = worker_daemon._read_cgroup_mem_mib

        def fake_statvfs_large(_p: Path) -> tuple[int, int]:
            return 16384, 16384

        def not_tmpfs(_p: Path) -> bool:
            return False

        def bound_cg(
            *,
            cgroup_root: Path = cg_root,
            parent_cgroup: str | None = None,
            proc_cgroup_path: Path = proc_cg,
        ) -> tuple[int | None, int | None]:
            return real_cg(
                cgroup_root=cgroup_root,
                parent_cgroup=parent_cgroup,
                proc_cgroup_path=proc_cg,
            )

        monkeypatch.setattr(worker_daemon, "_read_meminfo_mib", lambda: (32768, 32768))
        monkeypatch.setattr(worker_daemon, "_statvfs_mib", fake_statvfs_large)
        monkeypatch.setattr(worker_daemon, "_is_memory_backed_fs", not_tmpfs)
        monkeypatch.setattr(worker_daemon, "_read_cgroup_mem_mib", bound_cg)
        # Needs 512 + 64 + 128 = 704 MiB > 296 MiB parent headroom -> rejected with 429.
        assert api(d, "POST", "/v1/sessions", {"mem_mib": 512, "use_snapshot": False})[0] == 429
    finally:
        d.close()


def test_artifact_generation_gc_on_rotation_and_startup_sweep(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = pool(root, monkeypatch)
    try:
        p.kernel.write_bytes(b"K-GEN-1")
        p.kernel.chmod(0o644)
        vm1 = p.create(use_snapshot=False)
        gen1 = vm1.artifact_digest
        assert gen1 is not None and (p.artifacts_dir / gen1).is_dir()

        # Rotate kernel while vm1 is still live -> gen1 stays pinned, gen2 staged alongside it.
        p.kernel.write_bytes(b"K-GEN-2")
        p.kernel.chmod(0o644)
        vm2 = p.create(use_snapshot=False)
        gen2 = vm2.artifact_digest
        assert gen2 is not None and gen2 != gen1
        assert (p.artifacts_dir / gen1).is_dir()
        assert (p.artifacts_dir / gen2).is_dir()

        # Closing vm1 unpins retired gen1 to zero -> gen1 is removed while live gen2 remains.
        vm1.close()
        assert not (p.artifacts_dir / gen1).exists()
        assert (p.artifacts_dir / gen2).is_dir()

        # Closing vm2 leaves current gen2 cached; rotating to gen3 removes retired gen2 immediately.
        vm2.close()
        assert (p.artifacts_dir / gen2).is_dir()
        p.kernel.write_bytes(b"K-GEN-3")
        p.kernel.chmod(0o644)
        vm3 = p.create(use_snapshot=False)
        gen3 = vm3.artifact_digest
        assert gen3 is not None and gen3 != gen2
        assert not (p.artifacts_dir / gen2).exists()
        assert (p.artifacts_dir / gen3).is_dir()
        vm3.close()

        # Startup sweep cleans stale .stage-* leftovers and retired generations while keeping current.
        stale_stage = p.artifacts_dir / ".stage-deadbeef-12345678"
        stale_stage.mkdir(mode=0o700)
        retired_orphan = p.artifacts_dir / ("a" * 64)
        retired_orphan.mkdir(mode=0o700)
        cleaned = p.sweep_orphans()
        assert cleaned >= 2
        assert not stale_stage.exists()
        assert not retired_orphan.exists()
        assert (p.artifacts_dir / gen3).is_dir()
    finally:
        p.close()


def test_host_namespace_lock_blocks_overlapping_uid_and_cgroup_across_ramdisks(root: Path) -> None:
    rd1 = root / "rd1"
    rd2 = root / "rd2"
    rd3 = root / "rd3"
    shared_locks = root / "host-locks"
    for rd in (rd1, rd2, rd3):
        rd.mkdir(mode=0o755)
    b1 = backend(rd1)
    fc1 = executable(rd1 / "firecracker", VM)
    p1 = FirecrackerSnapshotPool(
        rd1,
        fc1,
        b1.kernel_path,
        b1.rootfs_path,
        jailer_bin=None,
        jailer_uid_base=60000,
        jailer_gid_base=60000,
        uid_pool_size=100,
        parent_cgroup="swarmlab-fc-a",
        lock_dir=shared_locks,
        launcher=fake_launcher,
    )
    # Different ramdisk, SAME parent_cgroup -> must refuse.
    p_same_cg = FirecrackerSnapshotPool(
        rd2,
        fc1,
        b1.kernel_path,
        b1.rootfs_path,
        jailer_bin=None,
        jailer_uid_base=61000,
        jailer_gid_base=61000,
        uid_pool_size=100,
        parent_cgroup="swarmlab-fc-a",
        lock_dir=shared_locks,
        launcher=fake_launcher,
    )
    # Different ramdisk, DIFFERENT parent_cgroup, OVERLAPPING UID range [60050, 60150) -> must refuse.
    p_overlap_uid = FirecrackerSnapshotPool(
        rd2,
        fc1,
        b1.kernel_path,
        b1.rootfs_path,
        jailer_bin=None,
        jailer_uid_base=60050,
        jailer_gid_base=60050,
        uid_pool_size=100,
        parent_cgroup="swarmlab-fc-b",
        lock_dir=shared_locks,
        launcher=fake_launcher,
    )
    # Different ramdisk, DIFFERENT parent_cgroup, DISJOINT UID/GID range [60100, 60200) -> allowed.
    p_disjoint = FirecrackerSnapshotPool(
        rd3,
        fc1,
        b1.kernel_path,
        b1.rootfs_path,
        jailer_bin=None,
        jailer_uid_base=60100,
        jailer_gid_base=60100,
        uid_pool_size=100,
        parent_cgroup="swarmlab-fc-c",
        lock_dir=shared_locks,
        launcher=fake_launcher,
    )
    p1.acquire_namespace_lock()
    try:
        with pytest.raises(RuntimeError, match="parent cgroup is locked"):
            p_same_cg.acquire_namespace_lock()
        with pytest.raises(RuntimeError, match="overlaps"):
            p_overlap_uid.acquire_namespace_lock()
        p_disjoint.acquire_namespace_lock()
        p_disjoint.close()
    finally:
        p1.close()

    # After p1 releases, p_same_cg can acquire cleanly.
    p_same_cg.acquire_namespace_lock()
    p_same_cg.close()


def test_pool_lock_not_held_during_slow_snapshot_or_artifact_pin(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = pool(root, monkeypatch)
    try:
        # 1. Slow snapshot creation must NOT block cached() or teardown of another session.
        vm_other = p.create(use_snapshot=False)
        snap_entered = threading.Event()
        snap_release = threading.Event()
        orig_snapshot = p._snapshot

        def slow_snapshot(vm: FirecrackerInteractiveSession, key: str, artifact_digest: str) -> str:
            snap_entered.set()
            snap_release.wait(timeout=10)
            return orig_snapshot(vm, key, artifact_digest)

        monkeypatch.setattr(p, "_snapshot", slow_snapshot)
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(p.create, use_snapshot=True)
            assert snap_entered.wait(timeout=10)
            t0 = time.monotonic()
            _ = p.cached()
            vm_other.close()
            assert time.monotonic() - t0 < 1.0
            snap_release.set()
            vm_snap = fut.result(timeout=15)
        vm_snap.close()
        assert len(p.cached()) == 1

        # 2. Slow artifact copy/pin must NOT block cached() either.
        p.kernel.write_bytes(b"SLOW-COPY-GEN")
        p.kernel.chmod(0o644)
        copy_entered = threading.Event()
        copy_release = threading.Event()
        orig_copy = firecracker._copy_fd_and_hash

        def slow_copy(src_fd: int, dst: Path, *, mode: int) -> str:
            copy_entered.set()
            copy_release.wait(timeout=10)
            return orig_copy(src_fd, dst, mode=mode)

        monkeypatch.setattr(firecracker, "_copy_fd_and_hash", slow_copy)
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            fut2 = ex.submit(p.create, use_snapshot=False)
            assert copy_entered.wait(timeout=10)
            t1 = time.monotonic()
            _ = p.cached()
            assert time.monotonic() - t1 < 1.0
            copy_release.set()
            vm_new = fut2.result(timeout=15)
        vm_new.close()
    finally:
        p.close()


def test_sweep_orphans_rejects_traversal_jail_dir_and_permissive_records_dir(root: Path) -> None:
    b = backend(root)
    fc = executable(root / "firecracker", "#!/bin/sh\nexit 0\n")
    fake_jailer = executable(root / "jailer", "#!/bin/sh\nexit 0\n")
    p = FirecrackerSnapshotPool(
        root,
        fc,
        b.kernel_path,
        b.rootfs_path,
        jailer_bin=fake_jailer,
        cgroup_root=root / "cgroup",
        lock_dir=root / ".locks",
    )
    try:
        # Permissive records directory (0o755) must be rejected by sweep_orphans.
        p.records.mkdir(mode=0o755, parents=True)
        p.records.chmod(0o755)
        with pytest.raises(RuntimeError, match="records directory permissions"):
            p.sweep_orphans()

        # Tighten records directory to 0o700, then test traversal and symlink jail_dir records.
        p.records.chmod(0o700)
        victim = root / "run" / "victim"
        victim.mkdir(parents=True)
        (victim / "keep.txt").write_text("safe")
        (root / "run" / fc.name).mkdir(parents=True, exist_ok=True)
        traversal_jail = f"{root / 'run' / fc.name}/../victim"
        (p.records / "vm-trav1.json").write_text(
            json.dumps(
                {
                    "version": 1,
                    "owner_id": "dead-owner",
                    "owner_pid": 99999999,
                    "owner_starttime": 1,
                    "vm_id": "vm-trav1",
                    "namespace_root": str(p.ramdisk),
                    "jail_dir": traversal_jail,
                    "run_dir": traversal_jail + "/root",
                    "cgroup_path": str(root / "cgroup" / p.parent_cgroup / "vm-trav1"),
                    "jailer_uid": 60030,
                    "jailer_gid": 60030,
                    "vmm_pid": None,
                    "vmm_starttime": None,
                }
            ),
            encoding="utf-8",
        )
        sym_target = root / "sym-target"
        sym_target.mkdir()
        (sym_target / "keep.txt").write_text("safe")
        sym_jail = root / "run" / fc.name / "vm-sym1"
        sym_jail.symlink_to(sym_target)
        (p.records / "vm-sym1.json").write_text(
            json.dumps(
                {
                    "version": 1,
                    "owner_id": "dead-owner",
                    "owner_pid": 99999999,
                    "owner_starttime": 1,
                    "vm_id": "vm-sym1",
                    "namespace_root": str(p.ramdisk),
                    "jail_dir": str(sym_jail),
                    "run_dir": str(sym_jail / "root"),
                    "cgroup_path": str(root / "cgroup" / p.parent_cgroup / "vm-sym1"),
                    "jailer_uid": 60031,
                    "jailer_gid": 60031,
                    "vmm_pid": None,
                    "vmm_starttime": None,
                }
            ),
            encoding="utf-8",
        )
        p.sweep_orphans()
        assert (victim / "keep.txt").read_text() == "safe"
        assert (sym_target / "keep.txt").read_text() == "safe"
    finally:
        p.close()


def test_reaper_reclaims_quarantined_uids(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cg_root = root / "cgroup"
    p = pool(root, monkeypatch, cgroup_root=cg_root)
    cg_dir = cg_root / p.parent_cgroup / "vm-reapq1"
    cg_dir.mkdir(parents=True)
    (cg_dir / "cgroup.procs").write_text("99999\n")
    (cg_dir / "cgroup.events").write_text("populated 1\nfrozen 0\n")
    p._release_uid(60040, clean=False, cgroup_dir=cg_dir)
    assert 60040 in p.quarantined_uids

    d = ClusterWorkerDaemon(port=0, token=TEST_TOKEN, pool=p, idle_seconds=0.05)
    d.start()
    try:
        assert 60040 in p.quarantined_uids
        real_rmdir = os.rmdir

        def cgroupfs_rmdir(path: str | os.PathLike[str]) -> None:
            target = Path(path)
            if target == cg_dir:
                for child in list(target.iterdir()):
                    child.unlink()
            real_rmdir(target)

        monkeypatch.setattr(firecracker.os, "rmdir", cgroupfs_rmdir)
        (cg_dir / "cgroup.procs").write_text("")
        (cg_dir / "cgroup.events").write_text("populated 0\nfrozen 0\n")

        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and 60040 in p.quarantined_uids:
            time.sleep(0.02)
        assert 60040 not in p.quarantined_uids
    finally:
        d.close()


def test_artifact_cache_atomic_retire_survives_concurrent_repin(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifacts_dir = root / "artifacts"
    cache = firecracker.ArtifactCache(artifacts_dir)
    kernel = root / "vmlinux"
    rootfs = root / "rootfs.ext4"
    kernel.write_bytes(b"kernel-v1")
    rootfs.write_bytes(b"rootfs-v1")
    kernel.chmod(0o644)
    rootfs.chmod(0o644)
    specs = (
        ("kernel", kernel, False, "kernel-vmlinux"),
        ("rootfs", rootfs, False, "rootfs-rootfs.ext4"),
    )

    gen1, _ = cache.pin(specs, ("test-v1",), scope="s")
    digest_d = gen1.digest
    assert gen1.root == artifacts_dir / digest_d

    # Rotate scope "s" to v2 so digest_d is retired while still pinned with count 1.
    kernel.write_bytes(b"kernel-v2")
    rootfs.write_bytes(b"rootfs-v2")
    gen2, _ = cache.pin(specs, ("test-v1",), scope="s")
    assert gen2.digest != digest_d
    cache.unpin(gen2.digest)

    # Roll source artifacts back to v1 so a concurrent pin() will re-pin digest_d.
    kernel.write_bytes(b"kernel-v1")
    rootfs.write_bytes(b"rootfs-v1")

    # Also plant an orphan leftover .retire-* directory to verify sweep_retired cleans it
    # without touching the active trash path currently owned by unpin().
    orphan_retire = artifacts_dir / ".retire-0000000000000000-deadbeef"
    orphan_retire.mkdir(mode=0o700)
    (orphan_retire / "stale.txt").write_text("stale")

    entered_delete = threading.Event()
    allow_delete = threading.Event()
    deleted_trash_paths: list[Path] = []
    real_rmtree = firecracker.shutil.rmtree

    def paused_rmtree(path: str | os.PathLike[str], ignore_errors: bool = False) -> None:
        p_path = Path(path)
        assert p_path != artifacts_dir / digest_d
        if p_path.name.startswith(f".retire-{digest_d}-"):
            deleted_trash_paths.append(p_path)
            entered_delete.set()
            assert allow_delete.wait(timeout=10)
        real_rmtree(path, ignore_errors=ignore_errors)

    monkeypatch.setattr(firecracker.shutil, "rmtree", paused_rmtree)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
        fut = ex.submit(cache.unpin, digest_d)
        assert entered_delete.wait(timeout=10)

        # unpin() has released _lock and renamed the canonical path to .retire-*,
        # but has not deleted the trash directory yet.
        assert len(deleted_trash_paths) == 1
        active_trash = deleted_trash_paths[0]
        assert active_trash.exists()
        assert not (artifacts_dir / digest_d).exists()

        # sweep_retired must clean orphan .retire-* while skipping the active trash path.
        swept = cache.sweep_retired()
        assert swept == 1
        assert not orphan_retire.exists()
        assert active_trash.exists()

        # Concurrently re-pin the SAME digest_d before deferred trash deletion finishes.
        gen_repin, _ = cache.pin(specs, ("test-v1",), scope="s")
        assert gen_repin.digest == digest_d
        assert gen_repin.root == artifacts_dir / digest_d
        gen_repin.verify_intact()

        allow_delete.set()
        fut.result(timeout=10)

    # Deferred trash deletion must only delete the .retire-* path, leaving the re-pinned
    # canonical directory intact and readable.
    assert not active_trash.exists()
    assert gen_repin.root.is_dir()
    gen_repin.verify_intact()
    assert gen_repin.files["kernel"].read_bytes() == b"kernel-v1"
    assert gen_repin.files["rootfs"].read_bytes() == b"rootfs-v1"
    cache.unpin(digest_d)


def test_root_staging_mount_fails_closed_and_charges_nested_tmpfs_memory(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repos = root / "repos"
    repos.mkdir(mode=0o755, parents=True)
    p = pool(root, monkeypatch)

    # (a) Default enforce_staging_mount=None under simulated root must abort before _checkout
    # when mounting the bounded staging tmpfs returns nonzero.
    d = ClusterWorkerDaemon(
        port=0,
        token=TEST_TOKEN,
        pool=p,
        repo_root=repos,
        max_sessions=1,
        max_staging_mib=128,
        min_host_free_mem_mib=100,
        min_ramdisk_free_mib=100,
        mem_overhead_mib=64,
    )
    assert d.enforce_staging_mount is None
    d.start()
    try:
        with monkeypatch.context() as mp:
            mp.setattr(worker_daemon.os, "geteuid", lambda: 0)
            mount_calls: list[list[str]] = []

            def failing_mount(
                argv: list[str], *args: object, **kwargs: object
            ) -> subprocess.CompletedProcess[bytes]:
                mount_calls.append(list(argv))
                return subprocess.CompletedProcess(argv, 1)

            checkout_called = False

            def spy_checkout(req: worker_daemon._Repo, dest: Path) -> tuple[str | None, str | None]:
                nonlocal checkout_called
                checkout_called = True
                dest.mkdir()
                return None, None

            with monkeypatch.context() as mp_mount:
                mp_mount.setattr(worker_daemon.subprocess, "run", failing_mount)
                mp_mount.setattr(d, "_checkout", spy_checkout)
                with (
                    pytest.raises(
                        worker_daemon.MirrorError,
                        match="failed to mount bounded staging filesystem",
                    ),
                    d._workspace(worker_daemon._Repo(repo_path=str(repos / "demo.git"))),
                ):
                    pass
            assert len(mount_calls) == 1
            assert "-t" in mount_calls[0] and "tmpfs" in mount_calls[0]
            assert not checkout_called

            # Explicit test opt-out (enforce_staging_mount=False) skips mount even as root.
            d.enforce_staging_mount = False
            try:
                with monkeypatch.context() as mp_optout:
                    mp_optout.setattr(worker_daemon.subprocess, "run", failing_mount)
                    mp_optout.setattr(d, "_checkout", spy_checkout)
                    with d._workspace(worker_daemon._Repo(repo_path=str(repos / "demo.git"))):
                        pass
                assert len(mount_calls) == 1
                assert checkout_called
            finally:
                d.enforce_staging_mount = None

            # (b) With a disk-backed ramdisk (is_memory_backed_fs -> False) and simulated root,
            # _reserve_resources must still charge the nested staging tmpfs (2 * 128 = 256 MiB)
            # against memory headroom.
            def no_cg(
                *,
                cgroup_root: Path = Path("/sys/fs/cgroup"),
                parent_cgroup: str | None = None,
                proc_cgroup_path: Path = Path("/proc/self/cgroup"),
            ) -> tuple[int | None, int | None]:
                return None, None

            def disk_backed(_path: Path) -> bool:
                return False

            def plenty_disk(_path: Path) -> tuple[int, int]:
                return (10000, 10000)

            mp.setattr(worker_daemon, "_is_memory_backed_fs", disk_backed)
            mp.setattr(worker_daemon, "_read_cgroup_mem_mib", no_cg)
            mp.setattr(worker_daemon, "_statvfs_mib", plenty_disk)
            mp.setattr(worker_daemon, "_read_meminfo_mib", lambda: (4096, 600))

            # Without repo: 256 + 64 + 100 = 420 <= 600 -> allowed.
            mem_no_repo, disk_no_repo = d._reserve_resources(
                256, 256, include_snapshot_cache=False, has_repo=False
            )
            assert mem_no_repo == 320
            d._release_resources(mem_no_repo, disk_no_repo)

            # With repo as simulated root: 256 + 64 + 256 (nested tmpfs) + 100 = 676 > 600 -> 429.
            with pytest.raises(
                worker_daemon._HTTPError, match="insufficient host memory"
            ) as exc_info:
                d._reserve_resources(256, 256, include_snapshot_cache=False, has_repo=True)
            assert exc_info.value.code == 429

            # With 700 MiB available: 676 <= 700 -> allowed, and req_mem includes the 256 MiB staging tmpfs.
            mp.setattr(worker_daemon, "_read_meminfo_mib", lambda: (4096, 700))
            mem_with_repo, disk_with_repo = d._reserve_resources(
                256, 256, include_snapshot_cache=False, has_repo=True
            )
            assert mem_with_repo == 576
            d._release_resources(mem_with_repo, disk_with_repo)
    finally:
        d.close()


def test_copy_git_dir_streams_scandir_without_draining_oversized_directory(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repos = root / "repos"
    huge = repos / "huge"
    huge.mkdir(mode=0o755, parents=True)
    for idx in range(500):
        (huge / f"entry_{idx:04d}.txt").write_text("x")
    harden_tree(repos)
    repos.chmod(0o755)

    p = pool(root, monkeypatch)
    d = ClusterWorkerDaemon(port=0, token=TEST_TOKEN, pool=p, repo_root=repos, max_sessions=1)
    d.start()
    try:
        baseline = len(os.listdir("/proc/self/fd"))
        real_scandir = os.scandir
        yielded = 0

        class _CountingScandir:
            def __init__(self, fd: int) -> None:
                self._inner = real_scandir(fd)

            def __enter__(self) -> _CountingScandir:
                return self

            def __exit__(
                self,
                exc_type: type[BaseException] | None,
                exc_val: BaseException | None,
                exc_tb: object,
            ) -> None:
                self._inner.close()

            def __iter__(self) -> _CountingScandir:
                return self

            def __next__(self) -> os.DirEntry[str]:
                nonlocal yielded
                entry = next(self._inner)
                yielded += 1
                return entry

        def counting_scandir(fd: int) -> _CountingScandir:
            return _CountingScandir(fd)

        monkeypatch.setattr(worker_daemon.os, "scandir", counting_scandir)
        mfd, _, _ = d._open_verified_mirror_fd(str(huge))
        try:
            with pytest.raises(worker_daemon.MirrorError, match="staging file count budget"):
                worker_daemon._copy_git_dir_from_fd(
                    mfd,
                    root / "huge-dst",
                    allowed_uids=worker_daemon._trusted_uids(),
                    max_bytes=16 * 1024 * 1024,
                    max_files=5,
                )
        finally:
            os.close(mfd)
        assert yielded <= 6
        assert len(os.listdir("/proc/self/fd")) == baseline
    finally:
        d.close()


def test_copy_git_dir_rejects_gitfile_commondir_and_nested_alternates(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Create an outside repository that a redirect file would try to escape to.
    outside_work = root / "outside-work"
    outside_work.mkdir(mode=0o755)
    subprocess.run(["git", "init", "-q", str(outside_work)], check=True)
    (outside_work / "secret.txt").write_text("outside-secret\n")
    subprocess.run(["git", "-C", str(outside_work), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(outside_work),
            "-c",
            "user.email=t@example.invalid",
            "-c",
            "user.name=test",
            "commit",
            "-qm",
            "outside",
        ],
        check=True,
    )
    outside_bare = root / "outside.git"
    subprocess.run(
        ["git", "clone", "-q", "--bare", str(outside_work), str(outside_bare)], check=True
    )

    repos = root / "repos"
    repos.mkdir(mode=0o755, parents=True)

    # (a) Mirror root with a regular .git file (gitfile redirecting outside repo_root).
    gitfile_mirror = repos / "gitfile-mirror"
    gitfile_mirror.mkdir(mode=0o755)
    (gitfile_mirror / ".git").write_text(f"gitdir: {outside_bare}\n")

    # (b) Bare mirror containing a top-level commondir file.
    commondir_bare = repos / "commondir.git"
    subprocess.run(
        ["git", "clone", "-q", "--bare", str(outside_work), str(commondir_bare)], check=True
    )
    (commondir_bare / "commondir").write_text(f"{outside_bare}\n")

    # (c) Bare mirror containing a nested worktrees/*/commondir file.
    wt_bare = repos / "wt-commondir.git"
    subprocess.run(["git", "clone", "-q", "--bare", str(outside_work), str(wt_bare)], check=True)
    (wt_bare / "worktrees" / "wt1").mkdir(parents=True)
    (wt_bare / "worktrees" / "wt1" / "commondir").write_text(f"{outside_bare}\n")

    # (d) Bare mirror containing nested .../objects/info/http-alternates.
    nested_alt_bare = repos / "nested-alt.git"
    subprocess.run(
        ["git", "clone", "-q", "--bare", str(outside_work), str(nested_alt_bare)], check=True
    )
    (nested_alt_bare / "modules" / "sub" / "objects" / "info").mkdir(parents=True)
    (nested_alt_bare / "modules" / "sub" / "objects" / "info" / "http-alternates").write_text(
        f"{outside_bare}/objects\n"
    )

    harden_tree(repos)
    repos.chmod(0o755)

    p = pool(root, monkeypatch)
    d = ClusterWorkerDaemon(port=0, token=TEST_TOKEN, pool=p, repo_root=repos, max_sessions=1)
    d.start()
    try:
        fetch_called = False
        real_run = cast(Callable[..., subprocess.CompletedProcess[bytes]], subprocess.run)

        def spy_run(
            argv: list[str], *args: object, **kwargs: object
        ) -> subprocess.CompletedProcess[bytes]:
            nonlocal fetch_called
            if "fetch" in argv:
                fetch_called = True
            return real_run(argv, *args, **kwargs)

        monkeypatch.setattr(worker_daemon.subprocess, "run", spy_run)

        with pytest.raises(ValueError, match=r"\.git"):
            d._checkout(worker_daemon._Repo(repo_path=str(gitfile_mirror)), root / "dst-gitfile")
        with pytest.raises(ValueError, match="commondir"):
            d._checkout(worker_daemon._Repo(repo_path=str(commondir_bare)), root / "dst-commondir")
        with pytest.raises(ValueError, match="commondir"):
            d._checkout(worker_daemon._Repo(repo_path=str(wt_bare)), root / "dst-wt-commondir")
        with pytest.raises(ValueError, match="alternates"):
            d._checkout(
                worker_daemon._Repo(repo_path=str(nested_alt_bare)), root / "dst-nested-alt"
            )
        assert not fetch_called
    finally:
        d.close()


@pytest.mark.parametrize("size", [32, 2048])
def test_legacy_verify_rejects_nondefault_work_before_reservation(
    root: Path, monkeypatch: pytest.MonkeyPatch, size: int
) -> None:
    daemon = ClusterWorkerDaemon(port=0, token=TEST_TOKEN, pool=pool(root, monkeypatch))
    acquired = threading.Event()
    original = daemon._acquire

    def track_acquire(*, verify: bool) -> None:
        acquired.set()
        original(verify=verify)

    monkeypatch.setattr(daemon, "_acquire", track_acquire)
    daemon.start()
    try:
        code, _ = api(daemon, "POST", "/v1/verify", {"verify_cmd": "true", "work_mib": size})
        assert not acquired.is_set()
        assert code == 400
        assert daemon._reserved_mem_mib == daemon._reserved_ramdisk_mib == 0
    finally:
        daemon.close()


def test_reaper_survives_one_failing_vm_close(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    daemon = ClusterWorkerDaemon(
        port=0, token=TEST_TOKEN, pool=pool(root, monkeypatch), max_sessions=2
    )
    daemon.start()
    try:
        for _ in range(2):
            assert api(daemon, "POST", "/v1/sessions", {"use_snapshot": False})[0] == 200
        first, second = daemon.sessions.values()
        close = first.vm.close

        def broken_close() -> None:
            close()
            raise RuntimeError("isolated cleanup failure")

        monkeypatch.setattr(first.vm, "close", broken_close)
        first.touched = second.touched = time.monotonic() - daemon.idle_seconds - 1
        daemon._reap_once()
        assert not daemon.sessions
        assert daemon.capacity.acquire(blocking=False)
        assert daemon.capacity.acquire(blocking=False)
        daemon.capacity.release()
        daemon.capacity.release()
    finally:
        daemon.close()


@pytest.mark.parametrize("jailed", [False, True])
def test_exclusive_verify_admission(
    root: Path, monkeypatch: pytest.MonkeyPatch, jailed: bool
) -> None:
    daemon = ClusterWorkerDaemon(
        port=0,
        token=TEST_TOKEN,
        pool=pool(root, monkeypatch),
        backend=backend(root),
        max_sessions=4,
        jailed_verify=jailed,
        exclusive_verify=True,
    )
    verify: dict[str, object] = {"verify_cmd": "true"}
    busy = (429, {"error": "exclusive verify busy"})
    daemon.start()
    try:
        entered = threading.Event()
        release = threading.Event()

        def fail_reservation(*args: object, **kwargs: object) -> None:
            entered.set()
            release.wait(5)
            raise ValueError("simulated failure")

        for verifying in (True, False):
            entered.clear()
            release.clear()
            with monkeypatch.context() as m, concurrent.futures.ThreadPoolExecutor(1) as executor:
                m.setattr(daemon, "_reserve_resources", fail_reservation)
                pending = executor.submit(
                    api,
                    daemon,
                    "POST",
                    "/v1/verify" if verifying else "/v1/sessions",
                    verify if verifying else {},
                )
                try:
                    assert entered.wait(2)
                    assert api(daemon, "POST", "/v1/verify", verify) == busy
                    if verifying:
                        assert api(daemon, "POST", "/v1/sessions", {}) == (
                            429,
                            {"error": "exclusive verify active"},
                        )
                finally:
                    release.set()
                assert pending.result()[0] == 400
            assert daemon.active_verifies == daemon._admitted_sessions == 0
        code, session = api(daemon, "POST", "/v1/sessions", {"use_snapshot": False})
        assert code == 200, session
        assert api(daemon, "POST", "/v1/verify", verify) == busy
        assert api(daemon, "DELETE", f"/v1/sessions/{session['session_id']}")[0] == 200
        assert api(daemon, "POST", "/v1/verify", verify)[0] == 200
        assert daemon.active_verifies == daemon._admitted_sessions == 0
    finally:
        daemon.close()


@pytest.mark.parametrize("reason", ["delete", "expiry", "timeout", "broken_close"])
def test_exclusive_verify_during_teardown(
    root: Path, monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    daemon = ClusterWorkerDaemon(
        port=0,
        token=TEST_TOKEN,
        pool=pool(root, monkeypatch),
        backend=backend(root),
        max_sessions=3,
        exclusive_verify=True,
    )
    entered, release = threading.Event(), threading.Event()
    verify: dict[str, object] = {"verify_cmd": "true"}
    daemon.start()
    try:
        code, session = api(daemon, "POST", "/v1/sessions", {"use_snapshot": False})
        assert code == 200, session
        sid = str(session["session_id"])
        slot = daemon.sessions[sid]
        close = slot.vm.close

        def blocked_close() -> None:
            entered.set()
            assert release.wait(10)
            close()
            if reason == "broken_close":
                raise RuntimeError("close failed")

        def timeout() -> None:
            raise GuestTimeoutError("timed out")

        def teardown() -> None:
            path = f"/v1/sessions/{sid}"
            if reason == "expiry":
                slot.touched -= daemon.idle_seconds + 1
                daemon._reap_once()
            elif reason == "timeout":
                with pytest.raises(GuestTimeoutError):
                    daemon._route("POST", path + "/diff", b"{}")
            elif reason == "broken_close":
                with pytest.raises(RuntimeError, match="close failed"):
                    daemon._delete(sid)
            else:
                assert api(daemon, "DELETE", path)[0] == 200

        monkeypatch.setattr(slot.vm, "close", blocked_close)
        monkeypatch.setattr(slot.vm, "git_diff", timeout)
        with concurrent.futures.ThreadPoolExecutor(1) as executor:
            pending = executor.submit(teardown)
            try:
                assert entered.wait(3) and not daemon.sessions
                assert api(daemon, "POST", "/v1/verify", verify) == (
                    429,
                    {"error": "exclusive verify busy"},
                )
            finally:
                release.set()
            pending.result()
        assert daemon._admitted_sessions == 0
        assert api(daemon, "POST", "/v1/verify", verify)[0] == 200
    finally:
        daemon.close()


@pytest.mark.parametrize("name", ["mem", "work.ext4"])
def test_warm_restore_reuses_hashes_and_catches_tamper(
    root: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    p = pool(root, monkeypatch)
    try:
        p.create().close()
        p.create().close()
        entry = p.current_snapshot_dir(p.cached()[0])
        assert entry is not None
        with monkeypatch.context() as m:

            def unexpected(*args: object, **kwargs: object) -> str:
                pytest.fail("unexpected repeated hash")

            m.setattr(firecracker, "_hash_fd", unexpected)
            m.setattr(firecracker, "_copy_fd_and_hash", unexpected)
            p.create().close()
        target = entry / name
        before = target.stat()
        target.chmod(0o644)
        target.write_bytes(b"x" * before.st_size)
        os.utime(target, ns=(before.st_atime_ns, before.st_mtime_ns))
        target.chmod(0o444)
        vm = p.create()
        try:
            assert not vm.restored_from_snapshot
        finally:
            vm.close()
    finally:
        p.close()


def test_cached_mirror_admission_and_restore_race(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = pool(root, monkeypatch)
    bare, sha = init_mirror(root / "repos" / "sample")
    daemon = ClusterWorkerDaemon(
        port=0, token=TEST_TOKEN, pool=p, repo_root=bare.parent, max_sessions=1
    )
    daemon.start()
    try:
        req = worker_daemon._Create(repo_path=str(bare), base_sha=sha)
        first = daemon._create(req)
        daemon._delete(str(first["session_id"]))
        with monkeypatch.context() as m:

            def forbidden(*args: object, **kwargs: object) -> None:
                pytest.fail("cached checkout staged a workspace")

            m.setattr(daemon, "_workspace", forbidden)
            for base in (sha, None):
                result = daemon._create(req.model_copy(update={"base_sha": base}))
                assert result["restored_from_snapshot"]
                daemon._delete(str(result["session_id"]))
        real_create = p.create
        attempts: list[bool] = []

        def race(*args: object, **kwargs: object) -> FirecrackerInteractiveSession:
            attempts.append(bool(kwargs.get("restore_only")))
            if kwargs.get("restore_only"):
                raise firecracker.RestoreMiss("evicted")
            return cast(Callable[..., FirecrackerInteractiveSession], real_create)(*args, **kwargs)

        monkeypatch.setattr(p, "create", race)
        fallback = daemon._create(req)
        assert attempts == [True, False]
        assert daemon._reserved_mem_mib == daemon._reserved_ramdisk_mib == 0
        daemon._delete(str(fallback["session_id"]))
    finally:
        daemon.close()


def test_pinned_target_write_invalidates_warm_proof(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = pool(root, monkeypatch)
    p.rootfs.write_bytes(b"trusted-rootfs")
    vm = p.create()
    try:
        target = next(p.artifacts_dir.glob("*/rootfs.ext4"))
        original = target.stat()
        target.chmod(0o600)
        target.write_bytes(b"Z" * original.st_size)
        os.utime(target, ns=(original.st_atime_ns, original.st_mtime_ns))
        target.chmod(0o444)
        with pytest.raises(RuntimeError, match="artifacts changed"):
            p.create()
    finally:
        vm.close()
        p.close()


@pytest.mark.parametrize("code", [errno.EXDEV, errno.EPERM, errno.EACCES])
def test_restore_only_never_copies_readonly(
    root: Path, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    p = pool(root, monkeypatch)
    try:
        p.create().close()
        p.create().close()

        def fail_link(*args: object, **kwargs: object) -> None:
            raise OSError(code, "forced link failure")

        monkeypatch.setattr(os, "link", fail_link)
        with pytest.raises(firecracker.RestoreMiss, match="full admission"):
            p.create(restore_only=True)
    finally:
        p.close()
    assert p.artifact_cache.verified._watch is None


def test_unwatched_source_memo_cannot_be_reused(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = pool(root, monkeypatch)
    try:
        verified = p.artifact_cache.verified
        watch = verified.watch

        def unavailable(path: Path) -> bool:
            return False if str(path).startswith("/proc/self/fd/") else watch(path)

        with monkeypatch.context() as m:
            m.setattr(verified, "watch", unavailable)
            gen = p._pin_artifacts()
            p._unpin_artifacts(gen.digest)
        with pytest.raises(firecracker.RestoreMiss):
            p._pin_artifacts(cached_only=True)
    finally:
        p.close()


def test_witness_topology(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def affinity(pid: int) -> set[int]:
        return set(range(6))

    monkeypatch.setattr(os, "sched_getaffinity", affinity)
    (root / "online").write_text("0-5")
    for cpu in range(6):
        topology = root / f"cpu{cpu}/topology"
        topology.mkdir(parents=True)
        (topology / "thread_siblings_list").write_text(f"{cpu % 3},{cpu % 3 + 3}")
    assert worker_daemon._witness_cores(2, root) == [[0, 3], [1, 4], [2, 5]]
    with pytest.raises(ValueError):
        worker_daemon._witness_cores(3, root)
    last = root / "cpu5/topology/thread_siblings_list"
    last.write_text("5")
    with pytest.raises(ValueError):
        worker_daemon._witness_cores(1, root)
    last.unlink()
    with pytest.raises(OSError):
        worker_daemon._witness_cores(1, root)


def test_witness_pool_admission(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = pool(root, monkeypatch)
    p.jailer = root / "jailer"

    def cores(count: int) -> list[list[int]]:
        assert count == 2
        return [[0, 3], [1, 4], [2, 5]]

    monkeypatch.setattr(worker_daemon, "_witness_cores", cores)
    d = ClusterWorkerDaemon(
        port=0,
        token=TEST_TOKEN,
        pool=p,
        backend=backend(root),
        max_sessions=1,
        jailed_verify=True,
        exclusive_verify=True,
        verify_slots=2,
        max_mem_mib=24576,
        max_timeout_s=14940,
        stage_mib=32768,
    )

    def fail(*args: object, **kwargs: object) -> None:
        assert args == (24576, 32768 + 512)
        assert d._health()["free_verify_slots"] == 0
        with pytest.raises(worker_daemon._HTTPError):
            d._acquire(verify=True)
        with pytest.raises(worker_daemon._HTTPError):
            d._acquire(verify=False)
        raise ValueError("reservation failed")

    monkeypatch.setattr(d, "_reserve_resources", fail)
    try:
        assert d._health()["free_verify_slots"] == 2
        assert d._acquire(verify=True) == 1
        with pytest.raises(ValueError, match="reservation failed"):
            d._verify(
                worker_daemon._Verify(
                    verify_cmd="true", vcpus=1, mem_mib=24576, timeout_s=14940, work_mib=512
                )
            )
        assert d._health()["free_verify_slots"] == 1
        assert d._acquire(verify=True) == 2
    finally:
        d.close()


def _drain_fake_cgroup(cg: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Leave removal to the reaper: disappearance alone cannot release a pin.
    (cg / "cgroup.events").write_text("populated 0\n")
    (cg / "cgroup.procs").write_text("")
    remove = os.rmdir

    def rmdir(path: Path, **kwargs: Any) -> None:
        if path == cg:
            (cg / "cgroup.events").unlink()
            (cg / "cgroup.procs").unlink()
        remove(path, **kwargs)

    monkeypatch.setattr(os, "rmdir", rmdir)
    monkeypatch.setattr(firecracker, "_kill_cgroup", Mock(return_value=True))


@pytest.mark.parametrize("partial", [True, False])
def test_dirty_pin_sweep(root: Path, monkeypatch: pytest.MonkeyPatch, partial: bool) -> None:
    p = pool(root, monkeypatch)
    p.jailer = root / "jailer"

    def cores(count: int) -> list[list[int]]:
        return [[0], [1]]

    monkeypatch.setattr(worker_daemon, "_witness_cores", cores)
    d = ClusterWorkerDaemon(
        port=0,
        token=TEST_TOKEN,
        pool=p,
        backend=backend(root),
        max_sessions=1,
        jailed_verify=True,
        exclusive_verify=True,
        verify_slots=1,
    )
    cg = p.cgroup_root / p.parent_cgroup / "vm-dirty"
    cg.mkdir(parents=True)
    uid, _ = p._alloc_uid_gid()

    class Dirty:
        teardown_clean = False

        def close(self) -> None:
            p._release_uid(uid, clean=False, cgroup_dir=cg, pinned_cpu=1)

    def create(*args: object, **kwargs: object) -> Dirty:
        assert d._health()["active_verify_pins"] == [1]
        if partial:
            Dirty().close()
            raise RuntimeError("partial")
        return Dirty()

    def fail(vm: object) -> None:
        raise RuntimeError("dirty")

    monkeypatch.setattr(p, "create", create)
    monkeypatch.setattr(worker_daemon, "_vm_isolation", fail)

    def resources(*args: object, **kwargs: object) -> tuple[int, int]:
        return (0, 0)

    monkeypatch.setattr(d, "_reserve_resources", resources)
    try:
        with pytest.raises(RuntimeError, match=r"partial|dirty"):
            d._verify(worker_daemon._Verify(verify_cmd="true", vcpus=1))
        d._reap_once()
        assert d._health()["quarantined_verify_pins"] == [1]
        assert d._health()["available_verify_slots"] == 0
        assert uid in p.quarantined_uids
        with pytest.raises(worker_daemon._HTTPError):
            d._acquire(verify=True)
        _drain_fake_cgroup(cg, monkeypatch)
        d._reap_once()
        assert d._health()["quarantined_verify_pins"] == []
        assert d._health()["available_verify_slots"] == 1
        assert uid not in p.quarantined_uids
        assert d._acquire(verify=True) == 1
    finally:
        d.close()


def _pin_daemon(root: Path, monkeypatch: pytest.MonkeyPatch) -> ClusterWorkerDaemon:
    p = pool(root, monkeypatch)
    p.jailer = root / "jailer"
    monkeypatch.setattr(worker_daemon, "_witness_cores", Mock(return_value=[[0], [1], [2]]))
    return ClusterWorkerDaemon(
        port=0,
        token=TEST_TOKEN,
        pool=p,
        backend=backend(root),
        max_sessions=2,
        jailed_verify=True,
        exclusive_verify=True,
        verify_slots=2,
    )


@pytest.mark.parametrize("stage", ["_pin_artifacts", "_alloc_uid_gid"])
def test_pin_prelaunch_failure(root: Path, monkeypatch: pytest.MonkeyPatch, stage: str) -> None:
    d = _pin_daemon(root, monkeypatch)

    def fail() -> None:
        raise RuntimeError(stage)

    monkeypatch.setattr(d.pool, stage, fail)
    monkeypatch.setattr(d, "_reserve_resources", Mock(return_value=(0, 0)))
    try:
        with pytest.raises(RuntimeError, match=stage):
            d._verify(worker_daemon._Verify(verify_cmd="true", vcpus=1))
        assert d._health()["quarantined_verify_pins"] == []
        assert d._health()["available_verify_slots"] == 2
    finally:
        d.close()


@pytest.mark.parametrize(("cpus", "expected"), [("2", [2]), (None, [1, 2]), ("bad", [1, 2])])
def test_restart_orphan_pins(
    root: Path, monkeypatch: pytest.MonkeyPatch, cpus: str | None, expected: list[int]
) -> None:
    d = _pin_daemon(root, monkeypatch)
    p = d.pool
    vm = "vm-sweeppop1"
    cg = p.cgroup_root / p.parent_cgroup / vm
    cg.mkdir(parents=True)
    if cpus is not None:
        (cg / "cpuset.cpus").write_text(cpus)
    p.records.mkdir(mode=0o700, parents=True, exist_ok=True)
    (p.records / f"{vm}.json").write_text(
        json.dumps(
            {
                "version": 1,
                "owner_id": "dead",
                "owner_pid": 99999999,
                "owner_starttime": 1,
                "vm_id": vm,
                "namespace_root": str(p.ramdisk),
                "cgroup_path": str(cg),
                "jailer_uid": 60050,
            }
        )
    )
    monkeypatch.setattr(firecracker, "_kill_cgroup", Mock(return_value=False))
    monkeypatch.setattr(os, "sched_setaffinity", Mock())
    try:
        d.start()
        assert d._health()["quarantined_verify_pins"] == expected
        assert d._health()["available_verify_slots"] == 2 - len(expected)
        (cg / "cpuset.cpus").unlink(missing_ok=True)
        _drain_fake_cgroup(cg, monkeypatch)
        d._reap_once()
        assert d._health()["quarantined_verify_pins"] == []
        assert d._health()["available_verify_slots"] == 2
    finally:
        d.close()


def test_commit_golf_worker_limits(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = pool(root, monkeypatch)
    d = ClusterWorkerDaemon(port=0, token=TEST_TOKEN, pool=p, backend=backend(root))
    try:
        request = worker_daemon._Verify(verify_cmd="true", mem_mib=24576, timeout_s=14940)
        with pytest.raises(worker_daemon._HTTPError, match="mem_mib"):
            d._verify(request)
        with pytest.raises(worker_daemon._HTTPError, match="timeout_s"):
            d._check_limits(worker_daemon._Exec(cmd="true", timeout_s=14940))
        with pytest.raises(ValueError):
            worker_daemon._Verify(verify_cmd="true", timeout_s=18001)
        with pytest.raises(ValueError):
            worker_daemon._Verify(verify_cmd="true", mem_mib=32769)
        with pytest.raises(ValueError):
            ClusterWorkerDaemon(token=TEST_TOKEN, stage_mib=4096)
        with pytest.raises(ValueError):
            ClusterWorkerDaemon(token=TEST_TOKEN, jailed_verify=True, stage_mib=65537)
    finally:
        d.close()


@pytest.mark.parametrize("size", [False, True, 0.0, 32.0, -1, 31, 65537])
def test_session_rejects_invalid_stage_size(root: Path, size: object) -> None:
    with pytest.raises(ValueError, match="stage_mib"):
        FirecrackerInteractiveSession(
            "stage", root, root, root, root, 1, 2048, None, stage_mib=cast(int, size)
        )


@pytest.mark.parametrize("size", [False, 0.0])
def test_pool_rejects_non_integer_zero(
    root: Path, monkeypatch: pytest.MonkeyPatch, size: object
) -> None:
    p = pool(root, monkeypatch)
    with pytest.raises(ValueError, match="stage_mib"):
        p.create(stage_mib=cast(int, size))


def test_stage_requires_jailer_at_startup(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="requires a jailer"):
        ClusterWorkerDaemon(
            token=TEST_TOKEN, pool=pool(root, monkeypatch), jailed_verify=True, stage_mib=32
        )


@pytest.mark.parametrize("stage_mib", [0, 32768])
def test_commit_golf_stage_drive(
    root: Path, monkeypatch: pytest.MonkeyPatch, stage_mib: int
) -> None:
    tool = executable(root / "tool", "#!/bin/sh\nexit 1\n")
    vm = FirecrackerInteractiveSession(
        "stage", root / "runs", tool, tool, tool, 1, 24576, None, jailer=tool, stage_mib=stage_mib
    )
    api_mock = Mock()
    monkeypatch.setattr(vm, "api", api_mock)
    monkeypatch.setattr(vm, "stage_readonly", Mock())
    vm.boot()
    drives = [c.args[2] for c in api_mock.call_args_list if c.args[1].startswith("/drives/")]
    assert [d["drive_id"] for d in drives] == ["rootfs", "work"] + (["stage"] if stage_mib else [])
    if stage_mib:
        assert drives[-1] == {
            "drive_id": "stage",
            "path_on_host": "stage.ext4",
            "is_root_device": False,
            "is_read_only": False,
        }
        vm.run_dir.mkdir(parents=True)
        (vm.run_dir / "stage.ext4").symlink_to(tool)
        with pytest.raises(FileExistsError):
            vm.prepare_stage_disk()
        (vm.run_dir / "stage.ext4").unlink()
        vm.stage_mib = 32
        monkeypatch.setattr(os, "fchown", Mock())
        vm.prepare_stage_disk()
        disk = vm.run_dir / "stage.ext4"
        assert disk.stat().st_size == 32 << 20
        assert stat.S_IMODE(disk.stat().st_mode) == 0o600
        with disk.open("rb") as image:
            image.seek(1024 + 56)
            assert image.read(2) == b"\x53\xef"
        rpc = Mock(return_value=b'{"exit_code":0,"stdout":"","stderr":"","elapsed_ms":1}')
        monkeypatch.setattr(vm, "_rpc", rpc)
        monkeypatch.setattr(vm, "_is_alive", lambda: True)
        vm.ready()
        assert "/dev/vdc /srv/commit-benchmark-stage ext4 rw," in rpc.call_args.args[0]["cmd"]
        monkeypatch.setattr(vm, "_is_alive", lambda: False)
        vm.cgroup_dir = None
        vm.close()
        assert not disk.exists()


KIB, MIB = 1 << 10, 1 << 20


def sparse_image(path: Path, size: int, *extents: tuple[int, bytes]) -> bytes:
    """Write only the extents, leave holes elsewhere, and return the plain content."""
    plain = bytearray(size)
    with path.open("wb") as image:
        for offset, data in extents:
            image.seek(offset)
            image.write(data)
            plain[offset : offset + len(data)] = data
        image.truncate(size)
    path.chmod(0o644)
    # An old mtime, so that a later write shows even within one tick of the file clock.
    os.utime(path, (1, 1))
    assert len(plain) == size
    return bytes(plain)


def allocated(path: Path) -> int:
    return path.stat().st_blocks * 512


def require_holes(root: Path, *, preallocated: bool = False) -> None:
    """Skip where holes are not stored, or not reported as holes."""
    probe = root / "hole-probe"
    sparse_image(probe, 4 * MIB)
    if not preallocated and allocated(probe) >= 4 * MIB:
        pytest.skip("the test file system does not store holes, st_blocks says nothing")
    with probe.open("r+b") as image:
        if preallocated:
            os.posix_fallocate(image.fileno(), 0, 4 * MIB)
        try:
            os.lseek(image.fileno(), 0, os.SEEK_DATA)
        except OSError as exc:
            if exc.errno == errno.ENXIO:
                return
    pytest.skip("the test file system reports holes or preallocated space as data")


def hash_image(path: Path) -> str:
    fd = os.open(path, os.O_RDONLY)
    try:
        return firecracker._hash_fd(fd)
    finally:
        os.close(fd)


def copy_image(src: Path, dst: Path, mode: int = 0o444) -> str:
    fd = os.open(src, os.O_RDONLY)
    try:
        return firecracker._copy_fd_and_hash(fd, dst, mode=mode)
    finally:
        os.close(fd)


def copy_beside(path: Path) -> str:
    return copy_image(path, path.with_name("copy"))


ENTRY_POINTS = pytest.mark.parametrize(
    "use", [firecracker._sha256_file, openswarm._sha256_file_uncached, copy_beside]
)


def assert_same_image(src: Path, dst: Path, plain: bytes) -> None:
    expected = hashlib.sha256(plain).hexdigest()
    assert hash_image(src) == expected
    assert openswarm._sha256_file_uncached(src) == expected
    assert copy_image(src, dst) == expected
    assert dst.stat().st_size == len(plain)
    assert dst.read_bytes() == plain


DATA = b"\x5a" * (64 * KIB)
SPARSE_LAYOUTS: dict[str, tuple[int, tuple[tuple[int, bytes], ...]]] = {
    "leading": (3 * MIB, ((3 * MIB - len(DATA), DATA),)),
    "middle": (3 * MIB, ((0, DATA), (3 * MIB - len(DATA), DATA))),
    "trailing": (3 * MIB + 5, ((0, DATA),)),
    "one-hole": (3 * MIB + 5, ()),
    "many-small": (3 * MIB, tuple((i * 128 * KIB, b"x" * (4 * KIB)) for i in range(24))),
}


@pytest.mark.parametrize("layout", SPARSE_LAYOUTS)
def test_sparse_image_stays_sparse_with_same_bytes(root: Path, layout: str) -> None:
    require_holes(root)
    size, extents = SPARSE_LAYOUTS[layout]
    src, dst = root / "src", root / "dst"
    plain = sparse_image(src, size, *extents)
    assert_same_image(src, dst, plain)
    assert allocated(dst) <= allocated(src) + 32 * KIB


def test_dense_zeros_become_a_hole(root: Path) -> None:
    require_holes(root)
    src, dst = root / "src", root / "dst"
    plain = sparse_image(src, 2 * MIB + 7, (0, DATA + bytes(2 * MIB - len(DATA)) + b"thetail"))
    assert_same_image(src, dst, plain)
    assert allocated(dst) <= 160 * KIB


@pytest.mark.parametrize(
    "size", [0, 1, *(n + d for n in (64 * KIB, MIB, 2 * MIB) for d in (-1, 0, 1))]
)
def test_image_sizes_around_the_chunk_sizes(root: Path, size: int) -> None:
    pattern = bytes(range(1, 252))
    dense = (pattern * (size // len(pattern) + 1))[:size]
    assert_same_image(root / "a", root / "b", sparse_image(root / "a", size, (0, dense)))
    assert_same_image(root / "c", root / "d", sparse_image(root / "c", size))


def test_random_extent_layouts_match_plain_sha256(root: Path) -> None:
    rng = random.Random(20261228)
    for case in range(40):
        size = rng.randrange(1, 3 * MIB)
        extents: list[tuple[int, bytes]] = []
        for _ in range(rng.randrange(6)):
            offset = rng.randrange(size)
            length = min(size - offset, rng.choice([1, 4 * KIB, 70_000, 200_000]))
            extents.append((offset, bytes(length) if rng.random() < 0.3 else rng.randbytes(length)))
        src, dst = root / f"src-{case}", root / f"dst-{case}"
        assert_same_image(src, dst, sparse_image(src, size, *extents))
        src.unlink()
        dst.unlink()


class ExtentMap:
    """Report fixed data extents, whatever the test file system does, and record all reads."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *extents: tuple[int, int]) -> None:
        self.extents = extents
        self.fault: tuple[int, int, int] | None = None
        self.calls = {os.SEEK_DATA: 0, os.SEEK_HOLE: 0}
        self.injected = 0
        self.reads: list[tuple[int, int]] = []
        self.lseek, self.pread = os.lseek, os.pread
        monkeypatch.setattr(os, "lseek", self.seek)
        monkeypatch.setattr(os, "pread", self.read)

    def seek(self, fd: int, offset: int, whence: int) -> int:
        if whence not in self.calls:
            return self.lseek(fd, offset, whence)
        self.calls[whence] += 1
        if self.fault is not None:
            where, after, code = self.fault
            if whence == where and self.calls[whence] > after:
                self.injected += 1
                raise OSError(code, os.strerror(code))
        for start, end in self.extents:
            if offset < end:
                if whence == os.SEEK_DATA:
                    return max(start, offset)
                return end if offset >= start else offset
        if whence == os.SEEK_DATA:
            raise OSError(errno.ENXIO, os.strerror(errno.ENXIO))
        return offset

    def read(self, fd: int, length: int, offset: int) -> bytes:
        data = self.pread(fd, length, offset)
        if data:
            self.reads.append((offset, offset + len(data)))
        return data

    def ranges(self) -> list[tuple[int, int]]:
        """Return the ranges read, with adjacent ones joined."""
        joined: list[tuple[int, int]] = []
        for start, end in self.reads:
            if joined and joined[-1][1] == start:
                start = joined.pop()[0]
            joined.append((start, end))
        return joined


TWO_EXTENTS = ((0, len(DATA)), (2 * MIB, 2 * MIB + len(DATA)))
# Every lookup of a file with two extents: the start, both holes, and the check after each.
FAULTS = pytest.mark.parametrize(
    ("whence", "after"),
    [*((os.SEEK_DATA, n) for n in range(6)), (os.SEEK_HOLE, 0), (os.SEEK_HOLE, 1)],
)


@ENTRY_POINTS
def test_holes_are_not_read(
    root: Path, monkeypatch: pytest.MonkeyPatch, use: Callable[[Path], str]
) -> None:
    src = root / "src"
    plain = sparse_image(src, 3 * MIB, (0, DATA), (2 * MIB, DATA))
    extents = ExtentMap(monkeypatch, *TWO_EXTENTS)
    assert use(src) == hashlib.sha256(plain).hexdigest()
    assert extents.ranges() == list(TWO_EXTENTS)


@ENTRY_POINTS
@pytest.mark.parametrize("length", [4 * KIB, 4 * len(DATA)], ids=["short", "several-chunks"])
def test_zeros_that_appear_in_a_hole_are_read_alone(
    root: Path, monkeypatch: pytest.MonkeyPatch, length: int, use: Callable[[Path], str]
) -> None:
    """Cached zero pages can turn up as data once the hole was used. The rest stays a hole."""
    late = (MIB, MIB + length)

    class LateExtent(ExtentMap):
        def seek(self, fd: int, offset: int, whence: int) -> int:
            try:
                return super().seek(fd, offset, whence)
            finally:
                if whence == os.SEEK_DATA:
                    self.extents = (late,)

    src = root / "src"
    plain = sparse_image(src, 3 * MIB)
    extents = LateExtent(monkeypatch)
    assert use(src) == hashlib.sha256(plain).hexdigest()
    assert extents.ranges() == [late]
    # One lookup for the extent, not one for each of its chunks.
    assert extents.calls[os.SEEK_HOLE] == 1


@ENTRY_POINTS
@pytest.mark.parametrize("layout", SPARSE_LAYOUTS)
def test_file_system_that_reports_only_data(
    root: Path, monkeypatch: pytest.MonkeyPatch, layout: str, use: Callable[[Path], str]
) -> None:
    size, extents = SPARSE_LAYOUTS[layout]
    src = root / "src"
    plain = sparse_image(src, size, *extents)
    reported = ExtentMap(monkeypatch, (0, size))
    assert use(src) == hashlib.sha256(plain).hexdigest()
    assert reported.ranges() == [(0, size)]
    if use is copy_beside:
        assert (root / "copy").read_bytes() == plain


@ENTRY_POINTS
@FAULTS
@pytest.mark.parametrize("code", sorted({errno.EINVAL, errno.EOPNOTSUPP, errno.ENOTSUP}))
def test_unsupported_lookup_is_replaced_by_reading(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    code: int,
    whence: int,
    after: int,
    use: Callable[[Path], str],
) -> None:
    src = root / "src"
    plain = sparse_image(src, 3 * MIB, (0, DATA), (2 * MIB, DATA))
    extents = ExtentMap(monkeypatch, *TWO_EXTENTS)
    extents.fault = (whence, after, code)
    assert use(src) == hashlib.sha256(plain).hexdigest()
    assert extents.injected
    if use is copy_beside:
        assert (root / "copy").read_bytes() == plain


@ENTRY_POINTS
@FAULTS
def test_other_lookup_errors_are_raised(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    whence: int,
    after: int,
    use: Callable[[Path], str],
) -> None:
    src = root / "src"
    sparse_image(src, 3 * MIB, (0, DATA), (2 * MIB, DATA))
    # ENXIO means "no more data" only for SEEK_DATA.
    for code in (errno.EIO, errno.ENXIO) if whence == os.SEEK_HOLE else (errno.EIO,):
        with monkeypatch.context() as patch:
            extents = ExtentMap(patch, *TWO_EXTENTS)
            extents.fault = (whence, after, code)
            with pytest.raises(OSError) as caught:
                use(src)
        assert caught.value.errno == code
        assert extents.injected == 1
    assert not (root / "copy").exists()


@ENTRY_POINTS
def test_file_that_reports_size_zero_is_read(root: Path, use: Callable[[Path], str]) -> None:
    source = Path("/proc/version")
    assert source.stat().st_size == 0
    if use is copy_beside:
        assert copy_image(source, root / "copy") == hashlib.sha256(source.read_bytes()).hexdigest()
        assert (root / "copy").read_bytes() == source.read_bytes()
    else:
        assert use(source) == hashlib.sha256(source.read_bytes()).hexdigest()


def test_unchanged_hole_is_looked_up_once(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    require_holes(root)
    src = root / "src"
    plain = sparse_image(src, 8 * MIB, (0, DATA), (8 * MIB - len(DATA), DATA))
    real, lookups = os.lseek, 0

    def lseek(fd: int, offset: int, whence: int) -> int:
        nonlocal lookups
        lookups += 1
        return real(fd, offset, whence)

    monkeypatch.setattr(os, "lseek", lseek)
    assert hash_image(src) == hashlib.sha256(plain).hexdigest()
    # Both ends of two data extents, one hole and its check. Never one lookup per chunk:
    # over preallocated space each one is a scan.
    assert lookups <= 6


def test_short_writes_are_completed_or_refused(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src, dst = root / "src", root / "dst"
    plain = sparse_image(src, MIB, (8 * KIB, bytes(range(256)) * 300), (MIB - 3, b"end"))
    real, limit = os.write, 1000

    def write(fd: int, data: memoryview) -> int:
        return real(fd, data[:limit]) if limit else 0

    monkeypatch.setattr(os, "write", write)
    assert copy_image(src, dst) == hashlib.sha256(plain).hexdigest()
    assert dst.read_bytes() == plain
    dst.unlink()
    limit = 0
    with pytest.raises(OSError, match="short write"):
        copy_image(src, dst)
    assert not dst.exists()


@pytest.mark.parametrize("full", [False, True])
def test_close_error_leaves_no_copy(
    root: Path, monkeypatch: pytest.MonkeyPatch, full: bool
) -> None:
    src, dst = root / "src", root / "dst"
    sparse_image(src, MIB, (0, DATA))
    real, closed = os.close, list[int]()

    def close(fd: int) -> None:
        real(fd)
        closed.append(fd)
        raise OSError(errno.ENOSPC, "close failed")

    def write(fd: int, data: memoryview) -> int:
        raise OSError(errno.ENOSPC, "write failed")

    with src.open("rb") as source, monkeypatch.context() as patch:
        patch.setattr(os, "close", close)
        if full:
            patch.setattr(os, "write", write)
        with pytest.raises(OSError, match="close failed"):
            firecracker._copy_fd_and_hash(source.fileno(), dst, mode=0o444)
    assert len(closed) == 1
    assert not dst.exists()


@pytest.mark.parametrize("link", [False, True])
def test_copy_never_replaces_or_follows_the_destination(root: Path, link: bool) -> None:
    src, dst, victim = root / "src", root / "dst", root / "victim"
    sparse_image(src, MIB)
    victim.write_bytes(b"keep")
    if link:
        dst.symlink_to(victim)
    else:
        dst.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        copy_image(src, dst)
    assert dst.is_symlink() == link
    assert dst.read_bytes() == victim.read_bytes() == b"keep"


def fill_hole(path: Path) -> None:
    with path.open("r+b") as image:
        image.seek(2 * MIB)
        image.write(b"late")


def grow(path: Path) -> None:
    with path.open("ab") as image:
        image.write(b"late")


def shrink(path: Path) -> None:
    os.truncate(path, 3 * MIB)


def change_inside_hole(
    monkeypatch: pytest.MonkeyPatch,
    path: Path,
    change: Callable[[Path], None],
    *,
    hide_mtime: bool = True,
) -> None:
    """Change the file once, when the reader is inside the hole after ``DATA``."""
    real, pending, hashed = hashlib.sha256, [change], 0

    class Hasher:
        def __init__(self, data: bytes = b"") -> None:
            self.inner = real(data)

        def update(self, data: bytes) -> None:
            nonlocal hashed
            self.inner.update(data)
            hashed += len(data)
            if pending and hashed > len(DATA):
                before = path.stat()
                pending.pop()(path)
                if hide_mtime:
                    # Callers without an identity check must not depend on the mtime.
                    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))

        def hexdigest(self) -> str:
            return self.inner.hexdigest()

    monkeypatch.setattr(hashlib, "sha256", Hasher)


Extents = tuple[tuple[int, bytes], ...]
CHANGES = pytest.mark.parametrize("change", [fill_hole, grow, shrink])
# The hole that changes is the end of the file, or has data behind it.
TAILS = pytest.mark.parametrize("tail", [(), ((4 * MIB - len(DATA), DATA),)], ids=["end", "middle"])


@TAILS
@CHANGES
def test_change_while_hashing_is_never_accepted(
    root: Path, monkeypatch: pytest.MonkeyPatch, change: Callable[[Path], None], tail: Extents
) -> None:
    image = root / "image"
    plain = sparse_image(image, 4 * MIB, (0, DATA), *tail)
    with monkeypatch.context() as patch:
        change_inside_hole(patch, image, change, hide_mtime=False)
        with pytest.raises(RuntimeError, match="changed"):
            firecracker._file_digest(image)

    # These callers have no identity check: either the digest covers the change, or none is given.
    for hash_file in (firecracker._sha256_file, openswarm._sha256_file_uncached):
        sparse_image(image, 4 * MIB, (0, DATA), *tail)
        with monkeypatch.context() as patch:
            change_inside_hole(patch, image, change)
            try:
                digest = hash_file(image)
            except RuntimeError:
                continue
        assert digest == hashlib.sha256(image.read_bytes()).hexdigest()
        assert digest != hashlib.sha256(plain).hexdigest()

    sparse_image(image, 4 * MIB, (0, DATA), *tail)
    cache = firecracker.ArtifactCache(root / "artifacts")
    try:
        generation, _ = cache.pin((("rootfs", image, False, "rootfs"),), ("t",), scope="s")
        generation.verify_intact()
        pinned = generation.files["rootfs"]
        pinned.chmod(0o644)
        with monkeypatch.context() as patch:
            change_inside_hole(patch, pinned, change)
            with pytest.raises(RuntimeError, match="changed"):
                generation.verify_intact()
    finally:
        cache.close()


@TAILS
@CHANGES
def test_change_while_copying_leaves_no_generation(
    root: Path, monkeypatch: pytest.MonkeyPatch, change: Callable[[Path], None], tail: Extents
) -> None:
    image = root / "image"
    sparse_image(image, 4 * MIB, (0, DATA), *tail)
    cache = firecracker.ArtifactCache(root / "artifacts")
    real = firecracker._copy_fd_and_hash

    def copy(src_fd: int, dst: Path, *, mode: int) -> str:
        with monkeypatch.context() as patch:
            change_inside_hole(patch, image, change)
            return real(src_fd, dst, mode=mode)

    monkeypatch.setattr(firecracker, "_copy_fd_and_hash", copy)
    try:
        with pytest.raises(RuntimeError, match="changed"):
            cache.pin((("rootfs", image, False, "rootfs"),), ("t",), scope="s")
    finally:
        cache.close()
    assert not list((root / "artifacts").iterdir())


def write_late(path: Path) -> None:
    with path.open("r+b") as image:
        image.seek(3 * MIB)
        image.write(b"late")


def staging_session(root: Path, image: Path) -> FirecrackerInteractiveSession:
    tool = executable(root / "tool", "#!/bin/sh\n")
    return FirecrackerInteractiveSession(
        "vm-sparse", root / "run", tool, image, image, 1, 512, None, launcher=fake_launcher
    )


def cross_device(*args: object, **kwargs: object) -> None:
    raise OSError(errno.EXDEV, "cross-device link")


LATE_CALLERS = ["hash", "openswarm", "memo", "copy", "verify_intact", "stage_readonly"]


@pytest.mark.parametrize("preallocated", [False, True], ids=["hole", "preallocated"])
@pytest.mark.parametrize("caller", LATE_CALLERS)
def test_late_data_is_refused_when_stat_does_not_change(
    root: Path, monkeypatch: pytest.MonkeyPatch, caller: str, preallocated: bool
) -> None:
    """A write within one tick of the file clock into allocated blocks changes no stat field."""
    require_holes(root, preallocated=preallocated)
    image = root / "image"
    before = hashlib.sha256(sparse_image(image, 4 * MIB, (0, DATA))).hexdigest()
    if preallocated:
        with image.open("r+b") as handle:
            os.posix_fallocate(handle.fileno(), 0, 4 * MIB)
        os.utime(image, (1, 1))
    vm = staging_session(root, image)
    generation = firecracker.PinnedArtifactGeneration(
        root, {"rootfs": image}, {"rootfs": before}, frozenset(), "x"
    )
    callers: dict[str, Callable[[], object]] = {
        "hash": lambda: firecracker._sha256_file(image),
        "openswarm": lambda: openswarm._sha256_file_uncached(image),
        "memo": lambda: openswarm._sha256_file(image),
        "copy": lambda: copy_beside(image),
        "verify_intact": generation.verify_intact,
        "stage_readonly": lambda: vm.stage_readonly(image, "rootfs.ext4"),
    }
    monkeypatch.setattr(os, "link", cross_device)
    openswarm.clear_image_digest_cache()
    real, first = os.fstat, dict[int, os.stat_result]()

    def fstat(fd: int) -> os.stat_result:
        info = real(fd)
        return first.setdefault(info.st_ino, info)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fstat", fstat)
        change_inside_hole(patch, image, write_late)
        with pytest.raises(RuntimeError, match="changed while it was read"):
            callers[caller]()
    with image.open("rb") as handle:
        assert handle.seek(3 * MIB) and handle.read(4) == b"late"
    assert not (root / "copy").exists()
    assert not list(vm.run_dir.iterdir())
    # The memo has the same key as before, and must not have kept the old digest.
    after = hashlib.sha256(image.read_bytes()).hexdigest()
    assert openswarm._sha256_file(image) == after != before
    openswarm.clear_image_digest_cache()


def test_failed_replace_leaves_no_readonly_copy(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image = root / "image"
    sparse_image(image, MIB, (0, DATA))
    vm = staging_session(root, image)

    def replace(src: Path, dst: Path) -> None:
        assert src.exists()
        raise OSError(errno.ENOSPC, "replace failed")

    monkeypatch.setattr(os, "link", cross_device)
    monkeypatch.setattr(os, "replace", replace)
    with pytest.raises(OSError, match="replace failed"):
        vm.stage_readonly(image, "rootfs.ext4")
    assert not list(vm.run_dir.iterdir())


def test_snapshot_that_changes_while_hashed_is_dropped(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = pool(root, monkeypatch)
    try:
        p.create().close()
        key = p.cached()[0]

        def changed(path: Path) -> str:
            raise RuntimeError("file changed while it was read")

        monkeypatch.setattr(p.artifact_cache.verified, "digest", changed)
        vm = p.create()
        try:
            assert not vm.restored_from_snapshot
        finally:
            vm.close()
        assert p.current_snapshot_dir(key) is None
    finally:
        p.close()


def test_wrong_copy_digest_leaves_no_generation(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image = root / "image"
    sparse_image(image, MIB, (0, DATA))
    cache = firecracker.ArtifactCache(root / "artifacts")
    real = firecracker._copy_fd_and_hash

    def copy(src_fd: int, dst: Path, *, mode: int) -> str:
        real(src_fd, dst, mode=mode)
        return "0" * 64

    monkeypatch.setattr(firecracker, "_copy_fd_and_hash", copy)
    try:
        with pytest.raises(RuntimeError, match="changed during pinning"):
            cache.pin((("rootfs", image, False, "rootfs"),), ("t",), scope="s")
    finally:
        cache.close()
    assert not list((root / "artifacts").iterdir())


def test_every_staging_caller_keeps_modes_and_holes(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    require_holes(root)
    image = root / "image"
    plain = sparse_image(image, 4 * MIB, (0, DATA), (2 * MIB, DATA))
    vm = staging_session(root, image)
    digest = hashlib.sha256(plain).hexdigest()
    cache = firecracker.ArtifactCache(root / "artifacts")
    try:
        specs = (("tool", root / "tool", True, "tool"), ("rootfs", image, False, "rootfs"))
        generation, hashes = cache.pin(specs, ("t",), scope="s")
    finally:
        cache.close()
    assert hashes[1] == digest
    monkeypatch.setattr(os, "link", cross_device)
    work, work_digest = vm.stage_work_disk_private(image)
    assert work_digest == digest
    staged = {
        generation.files["rootfs"]: 0o444,
        vm.stage_readonly(image, "rootfs.ext4"): 0o444,
        work: 0o600,
    }
    for path, mode in staged.items():
        assert path.read_bytes() == plain
        assert stat.S_IMODE(path.stat().st_mode) == mode
        assert allocated(path) <= 256 * KIB
    assert stat.S_IMODE(generation.files["tool"].stat().st_mode) == 0o500
    # A guest can still fill the holes. Admission has to count that growth.
    assert vm.handoff_work_disk(work) == vm.run_dir / "work.ext4"
    assert vm.work_disk_allocated_mib() == 0
