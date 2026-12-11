"""Offline wire-level and adversarial tests. No KVM device, provider key or upstream service needed."""

from __future__ import annotations

import concurrent.futures
import contextlib
import errno
import hashlib
import http.client
import json
import os
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import cast

import pytest

from swarmlab.cluster import worker_daemon
from swarmlab.cluster.gateway_cli import load_gateway
from swarmlab.cluster.worker_daemon import ClusterWorkerDaemon
from swarmlab.sandbox import firecracker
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


def test_runner_contract_and_changed_digest(root: Path) -> None:
    b: ExecutionBackend = backend(root)
    request = ExecutionRequest(
        root, ("echo", "a; b", "x'y"), 10, {"LC_ALL": "C", "PASSWORD": "bad"}
    )
    result = b.run(request)
    assert result.returncode == 7 and result.security_acceptance and not result.timed_out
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
        res = dict(exit_code=0, stdout=out, stderr='', elapsed_ms=1.5)
        self.wfile.write(json.dumps(res).encode() + b'\\n')
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args): pass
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
) -> FirecrackerSnapshotPool:
    b = backend(root)
    executable(
        root / "mke2fs",
        '#!/bin/sh\nset -eu\nfor arg; do last=${current:-}; current=$arg; done\nprintf packed > "$last"\n',
    )
    monkeypatch.setenv("PATH", str(root) + os.pathsep + os.defpath)
    return FirecrackerSnapshotPool(
        root,
        executable(root / "firecracker", VM),
        b.kernel_path,
        b.rootfs_path,
        max_cached=max_cached,
        jailer_bin=None,
        cgroup_root=cgroup_root if cgroup_root is not None else root / "cgroup",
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


def test_jailer_fail_closed_and_argv_contract(root: Path) -> None:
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
        jailer=fake_jailer,
        jailer_uid=other_uid,
        jailer_gid=other_uid,
    )
    argv = session.jailer_argv()
    assert argv[0] == str(fake_jailer.resolve())
    assert "--chroot-base-dir" in argv and str(root.resolve()) in argv
    assert "--uid" in argv and str(other_uid) in argv
    assert "--gid" in argv and str(other_uid) in argv
    assert "--cgroup-version" in argv and "2" in argv
    assert "--new-pid-ns" in argv
    assert f"memory.max={(1024 + 256) * 1024 * 1024}" in argv
    assert "pids.max=64" in argv
    assert "cpu.max=200000 100000" in argv
    assert argv[-3:] == ["--", "--api-sock", "api.sock"]
    assert session.run_dir == root.resolve() / "firecracker" / "vm-test3" / "root"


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
        assert not vm.restored_from_snapshot
        (vm.run_dir / "work.ext4").write_text("changed")

        # Two independent restores must receive distinct host entropy seeds, nonces, and UIDs.
        r1 = p.create()
        r2 = p.create()
        try:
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
            assert not fallback.restored_from_snapshot
            assert "/snapshot/load" not in (fallback.run_dir / "calls").read_text()
        finally:
            fallback.close()

        # Cold boot without snapshot does not call /snapshot/.
        cold = p.create(use_snapshot=False)
        try:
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

        # EPERM, unprivileged write fallback, and legacy echo must all fail restore -> cold boot.
        for bad_mode in ("eperm", "unpriv_fallback", "legacy"):
            monkeypatch.setenv("SWARMLAB_TEST_CRNG_MODE", bad_mode)
            vm = p.create()
            try:
                assert not vm.restored_from_snapshot
                assert "/snapshot/load" not in (vm.run_dir / "calls").read_text()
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

    # Subprocess main() must exit non-zero when SWARMLAB_WORKER_TOKEN is missing or short.
    for extra_args in ([], ["--allow-insecure-wildcard", "--host", "0.0.0.0"]):
        for env_val in (None, "", "too-short"):
            env = {"PATH": os.defpath, "PYTHONDONTWRITEBYTECODE": "1"}
            if env_val is not None:
                env["SWARMLAB_WORKER_TOKEN"] = env_val
            res = subprocess.run(
                [sys.executable, "-B", "-m", "swarmlab.cluster.worker_daemon", *extra_args],
                env=env,
                capture_output=True,
                timeout=30,
            )
            assert res.returncode != 0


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
        assert set(health) == {
            "ok",
            "node",
            "vcpus",
            "ram_free_mib",
            "ramdisk_free_mib",
            "active_sessions",
            "max_sessions",
            "snapshots_cached",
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
            {"exit_code": 0, "stdout": "a", "stderr": "", "elapsed_ms": 1.5},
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
        code, resp = api(d, "POST", "/v1/verify", dict(verify))
        assert code == 200, resp
        assert set(resp) == {
            "environment_digest",
            "base_sha",
            "patch_sha256",
            "verify_cmd_sha256",
            "runner_receipt",
        }
        assert len(str(resp["environment_digest"])) == 64
        assert resp["base_sha"] == sha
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

    monkeypatch.setattr(worker_daemon, "_is_memory_backed_fs", fake_tmpfs(False))
    monkeypatch.setattr(worker_daemon, "_read_cgroup_mem_mib", lambda: (None, 0))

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

    monkeypatch.setattr(worker_daemon, "_read_cgroup_mem_mib", lambda: (None, 0))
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
        monkeypatch.setattr(worker_daemon, "_read_cgroup_mem_mib", lambda: (3072, 512))
        assert api(d, "POST", "/v1/sessions", {"mem_mib": 2560, "use_snapshot": False})[0] == 429
        monkeypatch.setattr(worker_daemon, "_read_cgroup_mem_mib", lambda: (None, 0))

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
    )
    try:
        uid1, gid1 = p._alloc_uid_gid()
        vm_id = "vm-quarantine1"
        cg_dir = cg_root / p.parent_cgroup / vm_id
        cg_dir.mkdir(parents=True)
        # Simulate a stubborn unkillable process remaining in the dedicated cgroup.
        (cg_dir / "cgroup.procs").write_text("999999\n")

        def noop_kill(_pid: int, _sig: int) -> None:
            return None

        monkeypatch.setattr(firecracker.os, "kill", noop_kill)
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
        assert not session.teardown_clean
        assert uid1 in p.quarantined_uids

        # Subsequent allocation must NOT reuse the quarantined UID.
        uid2, _gid2 = p._alloc_uid_gid()
        assert uid2 != uid1
        p._release_uid(uid2, clean=True)

        # Once the cgroup drains, reclaim_quarantined_uids releases uid1.
        (cg_dir / "cgroup.procs").write_text("")
        assert p.reclaim_quarantined_uids() == 1
        assert uid1 not in p.quarantined_uids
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


def test_gateway_cli_signal_and_no_secret_errors(root: Path) -> None:
    with socket.socket() as temp:
        temp.bind(("127.0.0.1", 0))
        port = temp.getsockname()[1]
    env = {
        "PATH": os.defpath,
        "PYTHONDONTWRITEBYTECODE": "1",
        "SWARMLAB_UPSTREAM_URL": "http://127.0.0.1:1",
        "SWARMLAB_POOL_API_KEY": "sensitive-fixture",
        "SWARMLAB_GATEWAY_PORT": str(port),
    }
    command = [
        sys.executable,
        "-B",
        "-m",
        "swarmlab.cluster.gateway_cli",
        "--env-file",
        str(root / "env"),
    ]
    with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        try:
            deadline = time.monotonic() + 15
            while True:
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                        break
                except OSError:
                    if time.monotonic() > deadline or proc.poll() is not None:
                        pytest.fail("gateway did not start")
                    time.sleep(0.05)
            proc.terminate()
            assert proc.communicate(timeout=30) == (b"", b"")
            assert proc.returncode == 0
        finally:
            if proc.poll() is None:
                proc.kill()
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
