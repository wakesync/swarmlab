"""Offline wire-level tests. No KVM device, provider key or upstream service needed."""

from __future__ import annotations

import contextlib
import http.client
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pytest

from swarmlab.cluster.gateway_cli import load_gateway
from swarmlab.cluster.worker_daemon import ClusterWorkerDaemon
from swarmlab.sandbox.firecracker import FirecrackerBackend, FirecrackerSnapshotPool
from swarmlab.sandbox.protocol import ExecutionBackend, ExecutionRequest


@pytest.fixture
def root() -> Iterator[Path]:
    # sockaddr_un paths must fit even under long CI worktree names.
    with tempfile.TemporaryDirectory(prefix="fc-") as tmp:
        yield Path(tmp)


def executable(path: Path, text: str) -> Path:
    path.write_text(text)
    path.chmod(0o700)
    return path


RUNNER = """#!/usr/bin/env python3
import json, pathlib, sys, shlex
args = sys.argv[1:]
assert args[0] == '--json'
cmd = shlex.split(args[-1]); assert args[-2] == '--'
work = pathlib.Path(args[args.index('--workspace-dir') + 1])
assert pathlib.Path(args[args.index('--kernel') + 1]).is_file()
assert pathlib.Path(args[args.index('--rootfs') + 1]).is_file()
result = dict(run_id='fc-test', node='mock', network_mode='none', guest_uid=1000,
              rootfs_read_only=True, exit_code=7, stdout=json.dumps(cmd), stderr='',
              vm_wall_ms=2.5, total_ms=4.0, timed_out=False)
if (work/'reject').exists(): result.update(json.loads((work/'reject').read_text()))
if 'git apply --index' in cmd[-1]:
    assert any(p.read_text().startswith('--- a/') for p in work.glob('tmp*'))
print(json.dumps(result)); sys.exit(7)
"""


def backend(root: Path) -> FirecrackerBackend:
    kernel, rootfs = root / "kernel", root / "rootfs"
    kernel.touch()
    rootfs.touch()
    return FirecrackerBackend(executable(root / "runner", RUNNER), kernel, rootfs)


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


VM = """#!/usr/bin/env python3
import json, pathlib, socketserver, sys, threading
from http.server import BaseHTTPRequestHandler
from pathlib import Path
class Vsock(socketserver.StreamRequestHandler):
    def handle(self):
        assert self.rfile.readline() == b'CONNECT 5000\\n'
        self.wfile.write(b'OK 40000\\n')
        req = json.loads(self.rfile.readline()); cmd = req.get('cmd', '')
        if req.get('action') == 'shutdown': res = {'ok':True}
        else:
            out = ('a.txt\\0' if '--name-only' in cmd else 'diff text') if 'git diff' in cmd else cmd
            res = dict(exit_code=0, stdout=out, stderr='', elapsed_ms=1.5)
        self.wfile.write(json.dumps(res).encode()+b'\\n')
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def api(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        with open('calls','a') as f: f.write(json.dumps([self.command,self.path,body])+'\\n')
        if self.path == '/snapshot/create':
            for k in ('snapshot_path','mem_file_path'): Path(body[k]).write_text('valid')
        if self.path == '/snapshot/load' and Path(body['snapshot_path']).read_text() != 'valid':
            self.send_response(400); self.end_headers(); return
        if self.path in ('/actions','/snapshot/load'):
            s = socketserver.UnixStreamServer('vsock.sock',Vsock)
            threading.Thread(target=s.serve_forever,daemon=True).start()
        self.send_response(204); self.end_headers()
    do_PUT = do_PATCH = api
socketserver.UnixStreamServer(sys.argv[2], Handler).serve_forever()
"""


def pool(root: Path, monkeypatch: pytest.MonkeyPatch) -> FirecrackerSnapshotPool:
    b = backend(root)
    executable(
        root / "mke2fs",
        '#!/bin/sh\nset -eu\nfor arg; do last=${current:-}; current=$arg; done\nprintf packed > "$last"\n',
    )
    monkeypatch.setenv("PATH", str(root) + os.pathsep + os.defpath)
    return FirecrackerSnapshotPool(
        root, executable(root / "firecracker", VM), b.kernel_path, b.rootfs_path
    )


def test_snapshot_restore_cold_fallback_and_isolation(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = pool(root, monkeypatch)
    vm = p.create()
    try:
        calls = (vm.run_dir / "calls").read_text()
        assert "/network-interfaces" not in calls and "swarm.mode=vsockd" in calls
        assert '"is_read_only": true' in calls and '"state": "Paused"' in calls
        assert vm.exec("hello").stdout == "hello"
        assert vm.exec("again", "/work", 3).elapsed_ms == 1.5
        assert not vm.restored_from_snapshot
        (vm.run_dir / "work.ext4").write_text("changed")
        other = p.create()
        try:
            assert other.restored_from_snapshot
            assert "/snapshot/load" in (other.run_dir / "calls").read_text()
            assert (other.run_dir / "work.ext4").read_text() == "packed"
        finally:
            other.close()
        entry = p.snapshots / p.cached()[0]
        (entry / "vmstate").write_text("corrupt")
        fallback = p.create()
        try:
            assert not fallback.restored_from_snapshot
        finally:
            fallback.close()
        cold = p.create(use_snapshot=False)
        try:
            assert "/snapshot/" not in (cold.run_dir / "calls").read_text()
        finally:
            cold.close()
    finally:
        vm.close()
    assert not list((root / "run").iterdir())


def test_gateway_bridge_destination_is_operator_controlled(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = pool(root, monkeypatch)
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


def api(
    daemon: ClusterWorkerDaemon,
    method: str,
    path: str,
    payload: dict[str, object] | None = None,
    token: str = "test-only",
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


def test_worker_http(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = pool(root, monkeypatch)
    mirror = root / "repos" / "mirror"
    mirror.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(mirror)], check=True)
    (mirror / "a.txt").write_text("before\n")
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
    bare = mirror.parent / "pinned.git"
    subprocess.run(["git", "clone", "-q", "--bare", str(mirror), str(bare)], check=True)
    d = ClusterWorkerDaemon(
        port=0,
        token="test-only",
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
        assert api(d, "POST", "/v1/sessions", {"repo_url": "file:///etc"})[0] == 400
        assert api(d, "POST", "/v1/sessions", {"repo_path": str(root)})[0] == 400
        assert api(d, "POST", "/v1/sessions", {"mem_mib": False})[0] == 400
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
        assert api(d, "POST", address + "/diff", {}) == (
            200,
            {"diff": "diff text", "changed_files": ["a.txt"], "base_sha": sha},
        )
        assert api(d, "DELETE", address) == (200, {"ok": True, "session_id": session["session_id"]})
        assert api(d, "DELETE", address)[0] == 404
        verify = {
            **req,
            "patch": "--- a/a.txt\n+++ b/a.txt\n@@ -1 +1 @@\n-before\n+after\n",
            "verify_cmd": "false",
        }
        code, receipt = api(d, "POST", "/v1/verify", dict(verify))
        assert code == 200, receipt
        assert receipt["exit_code"] == 7
        assert set(receipt) == {
            "run_id",
            "node",
            "exit_code",
            "stdout",
            "stderr",
            "vm_wall_ms",
            "total_ms",
            "timed_out",
            "network_mode",
            "rootfs_read_only",
            "guest_uid",
        }
        assert (mirror / "a.txt").read_text() == "before\n"
        assert api(d, "POST", "/v1/verify", {**verify, "patch": "malformed"})[0] == 400
    finally:
        d.close()
    assert not list((root / "run").iterdir())


def test_reaper(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    d = ClusterWorkerDaemon(port=0, pool=pool(root, monkeypatch), idle_seconds=0.05)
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
        ClusterWorkerDaemon(host, 0)


def test_gateway_file_and_environment(root: Path) -> None:
    path = root / "gateway.env"
    path.write_text(
        "# host-only\nSWARMLAB_UPSTREAM_URL=http://127.0.0.1:1\nSWARMLAB_UPSTREAM_API_KEY='file-secret'\nSWARMLAB_SLOT_TOKENS_JSON='{\"slot-1\":\"guest-secret\"}'\n"
    )
    gateway = load_gateway(
        path, {"SWARMLAB_POOL_API_KEY": "override-secret", "SWARMLAB_GATEWAY_PORT": "0"}
    )
    assert "override-secret" not in repr(gateway)
    assert gateway.scrub_secret("override-secret") != "override-secret"
    assert gateway.slot_token("slot-1") == "guest-secret"
    with gateway:
        assert gateway.server_port > 0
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
            deadline = time.monotonic() + 8
            while True:
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                        break
                except OSError:
                    if time.monotonic() > deadline or proc.poll() is not None:
                        pytest.fail("gateway did not start")
                    time.sleep(0.05)
            proc.terminate()
            assert proc.communicate(timeout=5) == (b"", b"")
            assert proc.returncode == 0
        finally:
            if proc.poll() is None:
                proc.kill()
    invalid = subprocess.run(
        command,
        env={**env, "SWARMLAB_GATEWAY_HOST": "sensitive-fixture"},
        capture_output=True,
        timeout=5,
    )
    assert invalid.returncode != 0 and b"sensitive-fixture" not in invalid.stderr + invalid.stdout


def test_session_cleanup_on_boot_failure(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = pool(root, monkeypatch)
    executable(p.firecracker, "#!/bin/sh\nexit 1\n")
    d = ClusterWorkerDaemon(port=0, pool=p, max_sessions=1)
    d.start()
    try:
        for _ in range(2):
            assert api(d, "POST", "/v1/sessions", {"use_snapshot": False})[0] == 503
        assert api(d, "GET", "/v1/health")[1]["active_sessions"] == 0
        assert not list((root / "run").iterdir())
    finally:
        d.close()
