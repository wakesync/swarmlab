"""Offline unit and wire-protocol tests for T1-04 guest hibernation tooling.

Covers:
- Port-5001 privileged helper (`scripts/ticket_rootfs/swarm_hibernation_helper.py`)
- Port-5000 vsock agent `bridge_probe` and pause/reopen control socket (`swarm_vsock_agent.py`)
- End-to-end wire compatibility with `FirecrackerHibernationAdapter`
- Pinned SHA-256 manifest generation, verification, and guest file installation
- PID 1 init startup of the hibernation helper (`swarm-guest-init`)
"""

from __future__ import annotations

import ast
import contextlib
import errno
import hashlib
import importlib.util
import json
import os
import shutil
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest

from swarmlab.cluster.hibernation import GuestReadiness
from swarmlab.cluster.worker_daemon import load_hibernation_manifest
from swarmlab.sandbox import hibernation_adapter as adapter_mod
from swarmlab.sandbox.firecracker import FirecrackerInteractiveSession as VM
from swarmlab.sandbox.hibernation_adapter import (
    Admission,
    FirecrackerHibernationAdapter,
    Manifest,
)

ROOT = Path(__file__).resolve().parents[1]
RECIPE_DIR = ROOT / "scripts" / "ticket_rootfs"
HELPER_PATH = RECIPE_DIR / "swarm_hibernation_helper.py"
AGENT_PATH = RECIPE_DIR / "swarm_vsock_agent.py"
INIT_PATH = RECIPE_DIR / "swarm-guest-init"
MANIFEST_SCRIPT = ROOT / "scripts" / "hibernation_manifest.py"

NONCE = "0123456789abcdef0123456789abcdef"
NONCE_2 = "fedcba9876543210fedcba9876543210"
SEED_HEX = "ab" * 64


def _load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = prev
    return module


def _frame(obj: object) -> bytes:
    return (json.dumps(obj) + "\n").encode("utf-8")


def _write_trusted(path: Path, data: bytes, mode: int = 0o644) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    path.chmod(mode)
    return path


# ---------------------------------------------------------------------------
# Port-5001 helper: static surface, wire protocol, guards, and state machine
# ---------------------------------------------------------------------------


def test_helper_has_zero_command_execution_surface() -> None:
    source = HELPER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(HELPER_PATH))
    forbidden_modules = {"subprocess", "shutil", "pty", "popen2", "commands"}
    forbidden_calls = {"system", "popen", "eval", "exec", "spawnv", "execv", "execve"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden_modules
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden_modules
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                assert node.func.id not in forbidden_calls
            elif isinstance(node.func, ast.Attribute):
                assert node.func.attr not in forbidden_calls

    mod = _load_module("_test_hib_helper_surface", HELPER_PATH)
    helper = mod.HibernationHelper()
    for payload in (
        {"cmd": "id"},
        {"action": "exec", "nonce": NONCE, "cmd": "id"},
        {"action": "run", "nonce": NONCE},
        {"action": "shell", "nonce": NONCE},
    ):
        reply = helper.respond(_frame(payload))
        assert reply == {"ok": False, "error": "ValueError"}


def test_helper_main_refuses_non_root(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_module("_test_hib_helper_root", HELPER_PATH)
    monkeypatch.setattr(mod.os, "geteuid", lambda: 1000)
    with pytest.raises(SystemExit, match="root"):
        mod.main()


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"{}",
        b'{"action":"barrier_clock","nonce":"' + NONCE.encode() + b'"}',
        b"x" * 65537 + b"\n",
        b"not-json\n",
        b"[]\n",
        b'"hello"\n',
        b'{"action":"barrier_clock","nonce":"'
        + NONCE.encode()
        + b'","nonce":"'
        + NONCE.encode()
        + b'"}\n',
        b'{"action":"set_clock","nonce":"' + NONCE.encode() + b'","unix_ms":NaN}\n',
        b'{"action":"set_clock","nonce":"' + NONCE.encode() + b'","unix_ms":Infinity}\n',
        _frame({"action": "barrier_clock"}),
        _frame({"action": "barrier_clock", "nonce": "short"}),
        _frame({"action": "barrier_clock", "nonce": "A" * 32}),
        _frame({"action": "barrier_clock", "nonce": "g" * 32}),
        _frame({"action": "barrier_clock", "nonce": NONCE + "\n"}),
        _frame({"action": "barrier_clock", "nonce": 12345}),
        _frame({"action": "barrier_clock", "nonce": NONCE, "extra": 1}),
        _frame({"action": "idle_barrier", "nonce": NONCE, "extra": 1}),
        _frame({"action": "hold_barrier", "nonce": NONCE, "extra": 1}),
        _frame({"action": "rebind", "nonce": NONCE, "extra": 1}),
        _frame({"action": "set_clock", "nonce": NONCE, "unix_ms": 1_700_000_000_000, "extra": 1}),
        _frame({"action": "reseed_crng", "nonce": NONCE, "seed_hex": SEED_HEX, "extra": 1}),
        _frame({"action": "unknown_op", "nonce": NONCE}),
    ],
)
def test_helper_rejects_malformed_oversized_and_bad_nonce_frames(raw: bytes) -> None:
    mod = _load_module("_test_hib_helper_frames", HELPER_PATH)
    helper = mod.HibernationHelper()
    reply = helper.respond(raw)
    assert reply["ok"] is False
    assert set(reply) == {"ok", "error"}


def test_helper_error_replies_never_leak_seed_or_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_module("_test_hib_helper_noleak", HELPER_PATH)
    secret_seed = "deadbeef" * 16
    helper = mod.HibernationHelper()

    # Rejected while bridge is open
    reply_open = helper.respond(
        _frame({"action": "reseed_crng", "nonce": NONCE, "seed_hex": secret_seed})
    )
    assert reply_open == {"ok": False, "error": "RuntimeError"}
    assert secret_seed not in json.dumps(reply_open)

    # Rejected if ioctl fails while held closed
    def fake_ctl_hold(op: str, timeout: float = 3.0) -> dict[str, object]:
        return {"ok": True, "drained": True, "bridge_closed": True}

    monkeypatch.setattr(mod, "_has_uid_processes", lambda target_uid=1000: False)
    monkeypatch.setattr(mod, "_ctl_exchange", fake_ctl_hold)
    monkeypatch.setattr(mod, "_sync_filesystems", lambda: None)

    def boom(seed: bytes) -> None:
        raise OSError(f"ioctl failed for {seed.hex()}")

    monkeypatch.setattr(mod, "_reseed_crng_ioctl", boom)
    assert helper.handle(_frame({"action": "hold_barrier", "nonce": NONCE}))["ok"] is True
    reply_ioctl = helper.respond(
        _frame({"action": "reseed_crng", "nonce": NONCE_2, "seed_hex": secret_seed})
    )
    assert reply_ioctl == {"ok": False, "error": "OSError"}
    assert secret_seed not in json.dumps(reply_ioctl)


def test_helper_full_lifecycle_and_state_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_module("_test_hib_helper_lifecycle", HELPER_PATH)
    ctl_calls: list[str] = []
    sync_calls: list[int] = []
    clock_sets: list[tuple[int, int]] = []
    reseed_calls: list[bytes] = []

    def fake_ctl(op: str, timeout: float = 3.0) -> dict[str, object]:
        ctl_calls.append(op)
        if op in ("idle_barrier", "hold_barrier"):
            return {"ok": True, "drained": True, "bridge_closed": True}
        if op == "rebind":
            return {"ok": True, "old_closed": True, "fresh_bridge": True}
        raise AssertionError(f"unexpected ctl op {op}")

    def fake_settime(cid: int, ns: int) -> None:
        clock_sets.append((cid, ns))

    def fake_gettime(cid: int) -> int:
        return 1_799_000_000_123_456_789

    def fake_reseed(seed: bytes) -> None:
        reseed_calls.append(seed)

    monkeypatch.setattr(mod, "_has_uid_processes", lambda target_uid=1000: False)
    monkeypatch.setattr(mod, "_ctl_exchange", fake_ctl)
    monkeypatch.setattr(mod, "_sync_filesystems", lambda: sync_calls.append(1))
    monkeypatch.setattr(mod.time, "clock_settime_ns", fake_settime)
    monkeypatch.setattr(mod.time, "clock_gettime_ns", fake_gettime)
    monkeypatch.setattr(mod, "_reseed_crng_ioctl", fake_reseed)

    helper = mod.HibernationHelper()

    # While bridge is open: set_clock, reseed_crng, and rebind MUST be rejected.
    for req in (
        {"action": "set_clock", "nonce": NONCE, "unix_ms": 1_799_000_000_000},
        {"action": "reseed_crng", "nonce": NONCE, "seed_hex": SEED_HEX},
        {"action": "rebind", "nonce": NONCE},
    ):
        assert helper.respond(_frame(req)) == {"ok": False, "error": "RuntimeError"}

    # idle_barrier keeps bridge open (not held_closed)
    r_idle = helper.handle(_frame({"action": "idle_barrier", "nonce": NONCE}))
    assert r_idle == {
        "ok": True,
        "nonce": NONCE,
        "drained": True,
        "synced": True,
        "bridge_closed": True,
    }
    assert helper.held_closed is False
    # reseed_crng is STILL rejected after idle_barrier because bridge is open
    assert helper.respond(
        _frame({"action": "reseed_crng", "nonce": NONCE, "seed_hex": SEED_HEX})
    ) == {"ok": False, "error": "RuntimeError"}

    # hold_barrier transitions to held_closed
    r_hold = helper.handle(_frame({"action": "hold_barrier", "nonce": NONCE_2}))
    assert r_hold == {
        "ok": True,
        "nonce": NONCE_2,
        "drained": True,
        "synced": True,
        "bridge_closed": True,
    }
    assert helper.held_closed is True

    # Double hold_barrier or idle_barrier while held closed must fail
    assert helper.respond(_frame({"action": "hold_barrier", "nonce": NONCE})) == {
        "ok": False,
        "error": "RuntimeError",
    }
    assert helper.respond(_frame({"action": "idle_barrier", "nonce": NONCE})) == {
        "ok": False,
        "error": "RuntimeError",
    }

    # set_clock validation while held closed
    for bad_ms in (True, False, 1.5, 999_999_999_999, 5_000_000_000_000, "1799000000000"):
        assert helper.respond(
            _frame({"action": "set_clock", "nonce": NONCE, "unix_ms": bad_ms})
        ) == {"ok": False, "error": "ValueError"}
    r_clk = helper.handle(
        _frame({"action": "set_clock", "nonce": NONCE, "unix_ms": 1_799_000_000_123})
    )
    assert r_clk == {"ok": True, "nonce": NONCE, "privileged": True}
    assert clock_sets == [(time.CLOCK_REALTIME, 1_799_000_000_123 * 1_000_000)]

    # barrier_clock readback
    r_read = helper.handle(_frame({"action": "barrier_clock", "nonce": NONCE_2}))
    assert r_read == {"ok": True, "nonce": NONCE_2, "unix_ms": 1_799_000_000_123}

    # reseed_crng validation + privileged ioctl while held closed
    for bad_seed in ("aa" * 32, "aa" * 65, "AB" * 64, "zz" * 64, SEED_HEX + "\n", 123):
        assert helper.respond(
            _frame({"action": "reseed_crng", "nonce": NONCE, "seed_hex": bad_seed})
        ) == {"ok": False, "error": "ValueError"}
    r_reseed = helper.handle(
        _frame({"action": "reseed_crng", "nonce": NONCE, "seed_hex": SEED_HEX})
    )
    assert r_reseed == {
        "ok": True,
        "nonce": NONCE,
        "privileged": True,
        "ioctl": "RNDADDENTROPY+RNDRESEEDCRNG",
    }
    assert reseed_calls == [bytes.fromhex(SEED_HEX)]

    # rebind reopens bridge and clears held_closed
    r_rebind = helper.handle(_frame({"action": "rebind", "nonce": NONCE_2}))
    assert r_rebind == {
        "ok": True,
        "nonce": NONCE_2,
        "old_closed": True,
        "fresh_bridge": True,
    }
    assert helper.held_closed is False
    assert ctl_calls == ["idle_barrier", "hold_barrier", "rebind"]
    assert len(sync_calls) == 2

    # After rebind, reseed_crng is rejected again because bridge is open
    assert helper.respond(
        _frame({"action": "reseed_crng", "nonce": NONCE, "seed_hex": SEED_HEX})
    ) == {"ok": False, "error": "RuntimeError"}


def test_helper_uid1000_process_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_module("_test_hib_helper_proc", HELPER_PATH)
    proc = tmp_path / "proc"
    (proc / "1").mkdir(parents=True)
    (proc / "1" / "status").write_text("Name:\tinit\nUid:\t0\t0\t0\t0\n", encoding="utf-8")
    (proc / "self").mkdir()
    assert mod._has_uid_processes(1000, proc_dir=proc) is False

    # Any of the 4 UID columns matching 1000 must trigger True
    for idx in range(4):
        uids = ["0", "0", "0", "0"]
        uids[idx] = "1000"
        (proc / "42").mkdir(exist_ok=True)
        (proc / "42" / "status").write_text(
            "Name:\tagent\nUid:\t" + "\t".join(uids) + "\n", encoding="utf-8"
        )
        assert mod._has_uid_processes(1000, proc_dir=proc) is True

    # Malformed Uid line fails closed (True)
    (proc / "42" / "status").write_text("Name:\tbad\nUid:\tnotanint\n", encoding="utf-8")
    assert mod._has_uid_processes(1000, proc_dir=proc) is True

    # Missing /proc fails closed (True)
    assert mod._has_uid_processes(1000, proc_dir=tmp_path / "missing-proc") is True

    # Barriers reject when uid 1000 processes exist before or after drain
    helper = mod.HibernationHelper()
    monkeypatch.setattr(mod, "_has_uid_processes", lambda target_uid=1000: True)
    assert helper.respond(_frame({"action": "idle_barrier", "nonce": NONCE})) == {
        "ok": False,
        "error": "RuntimeError",
    }
    assert helper.respond(_frame({"action": "hold_barrier", "nonce": NONCE})) == {
        "ok": False,
        "error": "RuntimeError",
    }


def test_helper_reseed_ioctl_invokes_rndaddentropy_and_rndreseedcrng(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_module("_test_hib_helper_ioctl", HELPER_PATH)
    calls: list[tuple[int, int, object]] = []
    closed: list[int] = []

    def fake_open(path: str, flags: int) -> int:
        return 99 if path == "/dev/urandom" else -1

    def fake_close(fd: int) -> None:
        closed.append(fd)

    def fake_ioctl(fd: int, req: int, arg: object) -> None:
        calls.append((fd, req, arg))

    monkeypatch.setattr(mod.os, "open", fake_open)
    monkeypatch.setattr(mod.os, "close", fake_close)
    monkeypatch.setattr(mod.fcntl, "ioctl", fake_ioctl)

    seed = bytes(range(64))
    mod._reseed_crng_ioctl(seed)
    assert calls == [
        (99, 0x40085203, struct.pack("ii", 512, 64) + seed),
        (99, 0x5207, 0),
    ]
    assert closed == [99]

    with pytest.raises(ValueError, match="64 bytes"):
        mod._reseed_crng_ioctl(b"short")


def test_helper_ctl_socket_and_so_peercred_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_module("_test_hib_helper_peercred", HELPER_PATH)
    ctl_dir = tmp_path / "ctl"
    ctl_dir.mkdir(mode=0o700)
    ctl_dir.chmod(0o700)
    ctl_sock = ctl_dir / "agent-ctl.sock"

    monkeypatch.setattr(mod, "CTL_DIR", ctl_dir)
    monkeypatch.setattr(mod, "CTL_SOCK", ctl_sock)

    # Regular file in place of socket is rejected
    ctl_sock.write_text("not a socket", encoding="utf-8")
    ctl_sock.chmod(0o600)
    monkeypatch.setattr(mod, "REQUIRED_CTL_UID", os.geteuid())
    with pytest.raises(PermissionError, match="control socket"):
        mod._check_ctl_socket()
    ctl_sock.unlink()

    # Bind real AF_UNIX server socket
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        srv.bind(str(ctl_sock))
        ctl_sock.chmod(0o600)
        srv.listen(2)

        # Group-accessible directory rejected
        ctl_dir.chmod(0o750)
        with pytest.raises(PermissionError, match="control directory"):
            mod._check_ctl_socket()
        ctl_dir.chmod(0o700)

        # Group-accessible socket rejected
        ctl_sock.chmod(0o640)
        with pytest.raises(PermissionError, match="control socket"):
            mod._check_ctl_socket()
        ctl_sock.chmod(0o600)

        # Symlinked control directory rejected
        link_dir = tmp_path / "ctl-link"
        link_dir.symlink_to(ctl_dir)
        monkeypatch.setattr(mod, "CTL_DIR", link_dir)
        with pytest.raises(PermissionError, match="control directory"):
            mod._check_ctl_socket()
        monkeypatch.setattr(mod, "CTL_DIR", ctl_dir)

        # Default REQUIRED_CTL_UID=0 rejects non-root owner (unless test runs as root)
        if os.geteuid() != 0:
            monkeypatch.setattr(mod, "REQUIRED_CTL_UID", 0)
            with pytest.raises(PermissionError, match="control directory"):
                mod._check_ctl_socket()

        # Real SO_PEERCRED check rejects mismatched peer UID
        seen_ops: list[str] = []

        def serve_once() -> None:
            conn, _ = srv.accept()
            with conn:
                conn.settimeout(2.0)
                data = conn.makefile("rb").readline(4097)
                if data:
                    seen_ops.append(json.loads(data)["ctl"])
                    conn.sendall(b'{"ok":true,"drained":true,"bridge_closed":true}\n')

        t_bad = threading.Thread(target=serve_once, daemon=True)
        t_bad.start()
        monkeypatch.setattr(mod, "_check_ctl_socket", lambda: None)
        monkeypatch.setattr(mod, "REQUIRED_CTL_UID", os.geteuid() + 1)
        with pytest.raises(PermissionError, match="peer"):
            mod._ctl_exchange("idle_barrier", timeout=1.0)
        t_bad.join(timeout=2.0)
        assert seen_ops == []

        # Matching SO_PEERCRED UID succeeds cleanly
        t_ok = threading.Thread(target=serve_once, daemon=True)
        t_ok.start()
        monkeypatch.setattr(mod, "REQUIRED_CTL_UID", os.geteuid())
        reply = mod._ctl_exchange("idle_barrier", timeout=1.0)
        t_ok.join(timeout=2.0)
        assert reply == {"ok": True, "drained": True, "bridge_closed": True}
        assert seen_ops == ["idle_barrier"]
    finally:
        srv.close()


# ---------------------------------------------------------------------------
# Port-5000 agent: bridge_probe, SO_PEERCRED ctl socket, pause/reopen sequence
# ---------------------------------------------------------------------------


def test_agent_bridge_probe_validation_and_backwards_compat() -> None:
    agent = _load_module("_test_vsock_agent_probe", AGENT_PATH)
    # 2-arg signature remains compatible with existing ticket tests
    reply = agent.handle(_frame({"action": "bridge_probe", "nonce": NONCE}), {})
    assert reply == {"ok": True, "nonce": NONCE, "fresh_bridge": False, "guest_uid": 1000}

    for bad in (
        {"action": "bridge_probe"},
        {"action": "bridge_probe", "nonce": "short"},
        {"action": "bridge_probe", "nonce": NONCE + "\n"},
        {"action": "bridge_probe", "nonce": NONCE, "extra": True},
    ):
        with pytest.raises(ValueError, match="bridge_probe"):
            agent.handle(_frame(bad), {})
        err = agent.respond(_frame(bad), {})
        assert "error" in err


def _ctl_roundtrip(sock_path: Path, payload: bytes) -> dict[str, Any]:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(2.0)
        sock.connect(str(sock_path))
        if payload:
            sock.sendall(payload)
        raw = sock.makefile("rb").readline(4097)
    return cast(dict[str, Any], json.loads(raw))


def _tcp_roundtrip(port: int, payload: bytes) -> dict[str, Any]:
    with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
        sock.settimeout(2.0)
        sock.sendall(payload)
        # The agent clears in_flight after sending the reply but before close.
        # Wait for EOF so a subsequent barrier cannot race handler cleanup.
        with sock.makefile("rb") as stream:
            raw = stream.readline(65537)
            assert stream.read(1) == b""
    return cast(dict[str, Any], json.loads(raw))


def _seed_guest_python3(tree: Path) -> Path:
    """Seed an executable /usr/bin/python3 inside a mock rootfs tree."""
    return _write_trusted(tree / "usr" / "bin" / "python3", b"#!/bin/sh\nexit 0\n", 0o755)


def test_agent_ctl_socket_so_peercred_and_pause_reopen_sequence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = _load_module("_test_vsock_agent_seq", AGENT_PATH)
    ctl_dir = tmp_path / "ctl"
    ctl_sock = ctl_dir / "agent-ctl.sock"
    monkeypatch.setattr(agent, "CTL_DIR", ctl_dir)
    monkeypatch.setattr(agent, "CTL_SOCK", ctl_sock)

    # Pick an ephemeral loopback port to simulate vsock port 5000 close/rebind
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe_sock:
        probe_sock.bind(("127.0.0.1", 0))
        test_port = probe_sock.getsockname()[1]

    opened_sockets: list[socket.socket] = []

    def open_tcp_listener() -> socket.socket:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", test_port))
        srv.listen(8)
        opened_sockets.append(srv)
        return srv

    state = agent._BridgeState()
    stop = threading.Event()
    ctl_ready = threading.Event()

    # Start with mismatched REQUIRED_CTL_UID to verify real SO_PEERCRED unauthorized reply
    monkeypatch.setattr(agent, "REQUIRED_CTL_UID", os.geteuid() + 1)
    ctl_thread = threading.Thread(
        target=agent._serve_ctl, args=(state, ctl_ready), kwargs={"stop": stop}, daemon=True
    )
    loop_thread = threading.Thread(
        target=agent._serve_loop,
        args=({"PATH": "/usr/bin:/bin"}, state, open_tcp_listener),
        kwargs={"stop": stop},
        daemon=True,
    )
    ctl_thread.start()
    assert ctl_ready.wait(2.0)
    loop_thread.start()

    try:
        # Wait briefly for TCP listener to accept connections
        deadline = time.monotonic() + 2.0
        while True:
            try:
                initial = _tcp_roundtrip(
                    test_port, _frame({"action": "bridge_probe", "nonce": NONCE})
                )
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.01)

        assert initial == {
            "ok": True,
            "nonce": NONCE,
            "fresh_bridge": False,
            "guest_uid": 1000,
        }

        # SO_PEERCRED rejection precedes request reads. Do not race the peer close.
        unauth = _ctl_roundtrip(ctl_sock, b"")
        assert unauth == {"ok": False, "error": "unauthorized"}

        # Now authorize current test euid on control socket
        monkeypatch.setattr(agent, "REQUIRED_CTL_UID", os.geteuid())

        # Malformed control requests rejected
        assert _ctl_roundtrip(ctl_sock, _frame({"ctl": "exec"})) == {
            "ok": False,
            "error": "ValueError",
        }
        assert _ctl_roundtrip(ctl_sock, _frame({"ctl": "rebind", "extra": 1})) == {
            "ok": False,
            "error": "ValueError",
        }

        # Busy guard rejects barriers when a command is in flight
        with state.lock:
            state.in_flight = True
        try:
            assert _ctl_roundtrip(ctl_sock, _frame({"ctl": "idle_barrier"})) == {
                "ok": False,
                "error": "busy",
            }
            assert _ctl_roundtrip(ctl_sock, _frame({"ctl": "hold_barrier"})) == {
                "ok": False,
                "error": "busy",
            }
        finally:
            with state.lock:
                state.in_flight = False

        # rebind before hold_barrier fails closed
        assert _ctl_roundtrip(ctl_sock, _frame({"ctl": "rebind"})) == {
            "ok": False,
            "error": "old_not_closed",
        }

        # 1. idle_barrier keeps the listener bound (never closes/reopens port 5000)
        assert len(opened_sockets) == 1
        initial_fd = opened_sockets[0].fileno()
        assert _ctl_roundtrip(ctl_sock, _frame({"ctl": "idle_barrier"})) == {
            "ok": True,
            "drained": True,
            "bridge_closed": True,
        }
        assert len(opened_sockets) == 1
        assert opened_sockets[0].fileno() == initial_fd
        after_idle = _tcp_roundtrip(test_port, _frame({"action": "bridge_probe", "nonce": NONCE_2}))
        assert after_idle == {
            "ok": True,
            "nonce": NONCE_2,
            "fresh_bridge": False,
            "guest_uid": 1000,
        }

        # 2. hold_barrier closes the listener and refuses new connections on port 5000
        assert _ctl_roundtrip(ctl_sock, _frame({"ctl": "hold_barrier"})) == {
            "ok": True,
            "drained": True,
            "bridge_closed": True,
        }
        with pytest.raises(OSError):
            _tcp_roundtrip(test_port, _frame({"action": "bridge_probe", "nonce": NONCE}))

        # Double hold_barrier / idle_barrier while held closed fails
        assert _ctl_roundtrip(ctl_sock, _frame({"ctl": "hold_barrier"})) == {
            "ok": False,
            "error": "not_active",
        }
        assert _ctl_roundtrip(ctl_sock, _frame({"ctl": "idle_barrier"})) == {
            "ok": False,
            "error": "not_active",
        }

        # 3. rebind opens a fresh listener and flips fresh_bridge=True
        assert _ctl_roundtrip(ctl_sock, _frame({"ctl": "rebind"})) == {
            "ok": True,
            "old_closed": True,
            "fresh_bridge": True,
        }
        assert len(opened_sockets) == 2
        after_rebind = _tcp_roundtrip(test_port, _frame({"action": "bridge_probe", "nonce": NONCE}))
        assert after_rebind == {
            "ok": True,
            "nonce": NONCE,
            "fresh_bridge": True,
            "guest_uid": 1000,
        }
    finally:
        stop.set()
        with contextlib.suppress(OSError):
            os.write(state.wake_w, b"x")
        ctl_thread.join(timeout=2.0)
        loop_thread.join(timeout=2.0)
        state.close()


# ---------------------------------------------------------------------------
# End-to-end wire compatibility: FirecrackerHibernationAdapter <-> Helper + Agent
# ---------------------------------------------------------------------------


def test_helper_and_agent_match_firecracker_hibernation_adapter_wire_protocol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    helper_mod = _load_module("_test_e2e_helper", HELPER_PATH)
    agent_mod = _load_module("_test_e2e_agent", AGENT_PATH)

    ctl_dir = tmp_path / "ctl"
    ctl_sock = ctl_dir / "agent-ctl.sock"
    for mod in (helper_mod, agent_mod):
        monkeypatch.setattr(mod, "CTL_DIR", ctl_dir)
        monkeypatch.setattr(mod, "CTL_SOCK", ctl_sock)
        monkeypatch.setattr(mod, "REQUIRED_CTL_UID", os.geteuid())

    clock_ms = [time.time_ns() // 1_000_000 - 60_000]
    reseed_seeds: list[bytes] = []

    def fake_settime_e2e(cid: int, ns: int) -> None:
        clock_ms[0] = ns // 1_000_000

    def fake_gettime_e2e(cid: int) -> int:
        return clock_ms[0] * 1_000_000

    def fake_reseed_e2e(seed: bytes) -> None:
        reseed_seeds.append(seed)

    monkeypatch.setattr(helper_mod, "_has_uid_processes", lambda target_uid=1000: False)
    monkeypatch.setattr(helper_mod, "_sync_filesystems", lambda: None)
    monkeypatch.setattr(helper_mod.time, "clock_settime_ns", fake_settime_e2e)
    monkeypatch.setattr(helper_mod.time, "clock_gettime_ns", fake_gettime_e2e)
    monkeypatch.setattr(helper_mod, "_reseed_crng_ioctl", fake_reseed_e2e)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe_sock:
        probe_sock.bind(("127.0.0.1", 0))
        app_port = probe_sock.getsockname()[1]

    def open_tcp_listener() -> socket.socket:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", app_port))
        srv.listen(8)
        return srv

    state = agent_mod._BridgeState()
    stop = threading.Event()
    ctl_ready = threading.Event()
    ctl_thread = threading.Thread(
        target=agent_mod._serve_ctl, args=(state, ctl_ready), kwargs={"stop": stop}, daemon=True
    )
    loop_thread = threading.Thread(
        target=agent_mod._serve_loop,
        args=({"PATH": "/usr/bin:/bin"}, state, open_tcp_listener),
        kwargs={"stop": stop},
        daemon=True,
    )
    ctl_thread.start()
    assert ctl_ready.wait(2.0)
    loop_thread.start()

    helper = helper_mod.HibernationHelper()

    try:
        # Ensure app listener is accepting connections before starting adapter cycle
        deadline = time.monotonic() + 2.0
        while True:
            try:
                _tcp_roundtrip(app_port, _frame({"action": "bridge_probe", "nonce": NONCE}))
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.01)

        base = tmp_path / "base"
        base.mkdir(mode=0o700)
        art = base / "art" / "artifact"
        _write_trusted(art, b"pinned-artifact", 0o755)
        digest = hashlib.sha256(b"pinned-artifact").hexdigest()
        helper_digest = hashlib.sha256(HELPER_PATH.read_bytes()).hexdigest()
        manifest = Manifest(
            kernel=digest,
            rootfs=digest,
            firecracker=digest,
            firecracker_version="v1.18.0",
            agent_version="swarm-vsock-agent-hibernation-v1",
            privileged_reseed_helper=helper_digest,
        )

        def make_vm(name: str) -> VM:
            vm = VM(
                name,
                base,
                art,
                art,
                art,
                1,
                1,
                None,
                work_mib=1,
                snapshot_memory=True,
                jailer=art,
                jailer_uid=os.geteuid() + 1,
                jailer_gid=os.getegid() + 1,
                cgroup_root=base / "cg",
                on_close=Mock(),
                artifact_digest="gen1",
            )
            vm.jailer_uid = os.geteuid() if name == "vm-1" else os.geteuid() + 1
            vm.jailer_gid = os.getegid()
            if name == "vm-1":
                vm.run_dir.mkdir(parents=True)
                vm.run_dir.chmod(0o755)
                vm.jail_dir.chmod(0o700)
                vm.jail_dir.parent.chmod(0o755)
                (vm.run_dir / "work.ext4").write_bytes(bytes(1 << 20))
                assert vm.cgroup_dir is not None
                vm.cgroup_dir.mkdir(parents=True)
                (vm.cgroup_dir / "cgroup.events").write_text("populated 1")

            def fake_launch() -> None:
                vm.jailer_uid = os.geteuid()
                vm.run_dir.mkdir(mode=0o755)

            def fake_api(method: str, path: str, body: dict[str, Any]) -> None:
                if path == "/snapshot/create":
                    (vm.run_dir / body["mem_file_path"]).write_bytes(bytes(1 << 20))
                    (vm.run_dir / body["snapshot_path"]).write_bytes(b"vmstate")

            def real_guest_exchange(req: dict[str, Any], timeout: float, *, control: bool) -> bytes:
                raw = _frame(req)
                if control:
                    # Port 5001: real HibernationHelper
                    return _frame(helper.respond(raw))
                # Port 5000: real swarm_vsock_agent over TCP loopback
                return _frame(_tcp_roundtrip(app_port, raw))

            monkeypatch.setattr(vm, "launch", fake_launch)
            monkeypatch.setattr(vm, "stage_readonly", Mock())
            monkeypatch.setattr(vm, "api", fake_api)
            monkeypatch.setattr(vm, "_exchange", real_guest_exchange)
            return vm

        src_vm = make_vm("vm-1")
        dst_vm = make_vm("vm-2")

        def fake_reclaim(*args: Any, **kwargs: Any) -> bool:
            cg = src_vm.cgroup_dir
            assert cg is not None
            (cg / "cgroup.events").unlink()
            cg.rmdir()
            return True

        monkeypatch.setattr(adapter_mod, "is_memory_backed_fs", Mock(return_value=True))
        monkeypatch.setattr(adapter_mod, "reclaim_vm", fake_reclaim)

        adapter = FirecrackerHibernationAdapter(
            manifest,
            lambda _: Admission(True, True, False, False, False),
            lambda _: dst_vm,
            GuestReadiness,
        )

        assert adapter.idle_barrier(src_vm) is True
        adapter.pause(src_vm)
        assert helper.held_closed is True
        image = adapter.seal(src_vm, 1)
        assert adapter.teardown(src_vm) is True
        woken = adapter.new_jail(src_vm)
        adapter.load_paused(woken, image)
        readiness = adapter.resume_ready(woken)

        assert readiness == GuestReadiness(True, True, True)
        assert helper.held_closed is False
        assert len(reseed_seeds) == 1 and len(reseed_seeds[0]) == 64
        assert abs(time.time_ns() // 1_000_000 - clock_ms[0]) <= 5000
    finally:
        stop.set()
        with contextlib.suppress(OSError):
            os.write(state.wake_w, b"x")
        ctl_thread.join(timeout=2.0)
        loop_thread.join(timeout=2.0)
        state.close()


# ---------------------------------------------------------------------------
# Manifest SHA-256 generation, verification, guest installer & init startup
# ---------------------------------------------------------------------------


def _find_e2fs_tool(name: str) -> str:
    tool = shutil.which(name, path=os.environ.get("PATH", "") + ":/usr/sbin:/sbin")
    if tool is None:
        pytest.skip(f"{name} (e2fsprogs) required for real ext4 tests")
    return tool


def _build_ext4_rootfs(
    tmp_path: Path,
    name: str = "rootfs.ext4",
    *,
    helper_bytes: bytes | None = None,
    helper_mode: int = 0o700,
    helper_uid: int = 0,
    helper_gid: int = 0,
    helper_symlink_target: str | None = None,
    sbin_symlink_target: str | None = None,
    parent_uid: int = 0,
    size_mib: int = 2,
) -> Path:
    """Create a real ext4 image without root using mke2fs + debugfs."""
    mke2fs = _find_e2fs_tool("mke2fs")
    debugfs = _find_e2fs_tool("debugfs")
    tree = tmp_path / f"{name}.tree"
    tree.mkdir(parents=True, exist_ok=True)
    usr_dir = tree / "usr"
    local_dir = usr_dir / "local"
    sbin_dir = local_dir / "sbin"
    local_dir.mkdir(parents=True, exist_ok=True)
    usr_dir.chmod(0o755)
    local_dir.chmod(0o755)

    if sbin_symlink_target is not None:
        sbin_dir.symlink_to(sbin_symlink_target)
    else:
        sbin_dir.mkdir(parents=True, exist_ok=True)
        sbin_dir.chmod(0o755)
        helper_dst = sbin_dir / "swarm-hibernation-helper"
        if helper_symlink_target is not None:
            helper_dst.symlink_to(helper_symlink_target)
        elif helper_bytes is not None:
            helper_dst.write_bytes(helper_bytes)
            helper_dst.chmod(helper_mode)

    img = tmp_path / name
    subprocess.run(
        [mke2fs, "-q", "-t", "ext4", "-d", str(tree), str(img), f"{size_mib}M"],
        check=True,
        capture_output=True,
        timeout=30,
    )
    cmds = [
        f"set_inode_field /usr uid {parent_uid}",
        "set_inode_field /usr gid 0",
        f"set_inode_field /usr/local uid {parent_uid}",
        "set_inode_field /usr/local gid 0",
    ]
    if sbin_symlink_target is None:
        cmds.extend(
            [
                f"set_inode_field /usr/local/sbin uid {parent_uid}",
                "set_inode_field /usr/local/sbin gid 0",
            ]
        )
        if helper_bytes is not None and helper_symlink_target is None:
            cmds.extend(
                [
                    f"set_inode_field /usr/local/sbin/swarm-hibernation-helper uid {helper_uid}",
                    f"set_inode_field /usr/local/sbin/swarm-hibernation-helper gid {helper_gid}",
                ]
            )
    subprocess.run(
        [debugfs, "-w", str(img)],
        input="\n".join(cmds) + "\n",
        text=True,
        capture_output=True,
        check=True,
        timeout=30,
    )
    img.chmod(0o444)
    return img


def test_manifest_generate_write_load_verify_roundtrip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mod = _load_module("_test_hib_manifest", MANIFEST_SCRIPT)
    helper_bytes = HELPER_PATH.read_bytes()
    kernel = _write_trusted(tmp_path / "vmlinux", b"fake-kernel-image", 0o444)
    rootfs = _build_ext4_rootfs(tmp_path, "rootfs.ext4", helper_bytes=helper_bytes)
    firecracker = _write_trusted(tmp_path / "firecracker", b"fake-fc-binary", 0o755)
    manifest_path = tmp_path / "hibernation-manifest.json"

    # Default build_manifest inspects the ext4 rootfs helper automatically
    built = mod.build_manifest(
        kernel=kernel,
        rootfs=rootfs,
        firecracker=firecracker,
        firecracker_version="v1.18.0",
        helper=HELPER_PATH,
    )
    assert isinstance(built, Manifest)
    assert built.kernel == hashlib.sha256(b"fake-kernel-image").hexdigest()
    assert built.rootfs == hashlib.sha256(rootfs.read_bytes()).hexdigest()
    assert built.firecracker == hashlib.sha256(b"fake-fc-binary").hexdigest()
    assert built.privileged_reseed_helper == hashlib.sha256(helper_bytes).hexdigest()
    assert built.firecracker_version == "v1.18.0"
    assert built.agent_version == mod.DEFAULT_AGENT_VERSION

    written = mod.write_manifest(built, manifest_path)
    assert written == manifest_path
    assert (manifest_path.stat().st_mode & 0o777) == 0o600

    # Must round-trip identically through worker_daemon.load_hibernation_manifest
    loaded = load_hibernation_manifest(manifest_path)
    assert loaded == built

    # verify_manifest inspects the embedded rootfs helper by default
    verified, errors = mod.verify_manifest(
        manifest_path=manifest_path,
        kernel=kernel,
        rootfs=rootfs,
        firecracker=firecracker,
        helper=HELPER_PATH,
    )
    assert errors == []
    assert verified == built

    # CLI generate + verify round-trip (default rootfs helper inspection enabled)
    cli_out = tmp_path / "cli-manifest.json"
    rc_gen = mod.main(
        [
            "generate",
            "--kernel",
            str(kernel),
            "--rootfs",
            str(rootfs),
            "--firecracker",
            str(firecracker),
            "--helper",
            str(HELPER_PATH),
            "--firecracker-version",
            "v1.18.0",
            "--out",
            str(cli_out),
        ]
    )
    assert rc_gen == 0
    assert cli_out.read_bytes() == manifest_path.read_bytes()
    capsys.readouterr()

    rc_ver = mod.main(
        [
            "verify",
            "--manifest",
            str(cli_out),
            "--kernel",
            str(kernel),
            "--rootfs",
            str(rootfs),
            "--firecracker",
            str(firecracker),
            "--helper",
            str(HELPER_PATH),
        ]
    )
    assert rc_ver == 0
    ver_out = json.loads(capsys.readouterr().out)
    assert ver_out["ok"] is True
    assert ver_out["rootfs_helper_inspected"] is True

    # Explicit opt-out works for offline non-ext4 fixtures and surfaces in output
    fake_rootfs = _write_trusted(tmp_path / "offline-rootfs.bin", b"offline-fixture", 0o444)
    offline_out = tmp_path / "offline-manifest.json"
    rc_offline_gen = mod.main(
        [
            "generate",
            "--kernel",
            str(kernel),
            "--rootfs",
            str(fake_rootfs),
            "--firecracker",
            str(firecracker),
            "--helper",
            str(HELPER_PATH),
            "--firecracker-version",
            "v1.18.0",
            "--skip-rootfs-helper-inspection",
            "--out",
            str(offline_out),
        ]
    )
    assert rc_offline_gen == 0
    capsys.readouterr()
    rc_offline_ver = mod.main(
        [
            "verify",
            "--manifest",
            str(offline_out),
            "--kernel",
            str(kernel),
            "--rootfs",
            str(fake_rootfs),
            "--firecracker",
            str(firecracker),
            "--helper",
            str(HELPER_PATH),
            "--skip-rootfs-helper-inspection",
        ]
    )
    assert rc_offline_ver == 0
    offline_out_json = json.loads(capsys.readouterr().out)
    assert offline_out_json["ok"] is True
    assert offline_out_json["rootfs_helper_inspected"] is False


def test_manifest_verify_fails_closed_on_tamper_and_unsafe_paths(tmp_path: Path) -> None:
    mod = _load_module("_test_hib_manifest_fail", MANIFEST_SCRIPT)
    helper_bytes = b"#!/usr/bin/python3 -IS\nprint('v1')\n"
    kernel = _write_trusted(tmp_path / "vmlinux", b"kernel-v1", 0o644)
    rootfs = _build_ext4_rootfs(tmp_path, "rootfs.ext4", helper_bytes=helper_bytes)
    rootfs_orig = rootfs.read_bytes()
    firecracker = _write_trusted(tmp_path / "firecracker", b"fc-v1", 0o755)
    helper = _write_trusted(tmp_path / "helper.py", helper_bytes, 0o700)
    manifest_path = tmp_path / "manifest.json"

    built = mod.build_manifest(
        kernel=kernel,
        rootfs=rootfs,
        firecracker=firecracker,
        firecracker_version="v1.18.0",
        helper=helper,
    )
    mod.write_manifest(built, manifest_path)

    # Tampered rootfs fails closed
    rootfs.chmod(0o644)
    rootfs.write_bytes(b"rootfs-tampered")
    _, errs = mod.verify_manifest(
        manifest_path=manifest_path,
        kernel=kernel,
        rootfs=rootfs,
        firecracker=firecracker,
        helper=helper,
    )
    assert any("rootfs digest mismatch" in err for err in errs)
    assert (
        mod.main(
            [
                "verify",
                "--manifest",
                str(manifest_path),
                "--kernel",
                str(kernel),
                "--rootfs",
                str(rootfs),
                "--firecracker",
                str(firecracker),
                "--helper",
                str(helper),
            ]
        )
        == 1
    )
    rootfs.write_bytes(rootfs_orig)
    rootfs.chmod(0o444)

    # Tampered helper fails closed
    helper.write_bytes(b"print('tampered')\n")
    _, errs = mod.verify_manifest(
        manifest_path=manifest_path,
        kernel=kernel,
        rootfs=rootfs,
        firecracker=firecracker,
        helper=helper,
    )
    assert any("privileged_reseed_helper digest mismatch" in err for err in errs)
    helper.write_bytes(helper_bytes)

    # Group-writable kernel artifact rejected
    kernel.chmod(0o664)
    _, errs = mod.verify_manifest(
        manifest_path=manifest_path,
        kernel=kernel,
        rootfs=rootfs,
        firecracker=firecracker,
    )
    assert any("writable" in err for err in errs)
    kernel.chmod(0o644)

    # Symlinked artifact rejected
    link_kernel = tmp_path / "vmlinux-link"
    link_kernel.symlink_to(kernel)
    _, errs = mod.verify_manifest(
        manifest_path=manifest_path,
        kernel=link_kernel,
        rootfs=rootfs,
        firecracker=firecracker,
    )
    assert any("symlink" in err for err in errs)

    # Symlinked manifest rejected
    link_manifest = tmp_path / "manifest-link.json"
    link_manifest.symlink_to(manifest_path)
    _, errs = mod.verify_manifest(
        manifest_path=link_manifest,
        kernel=kernel,
        rootfs=rootfs,
        firecracker=firecracker,
    )
    assert any("symlink" in err for err in errs)

    # Extra key in manifest JSON rejected
    bad_manifest = tmp_path / "bad-manifest.json"
    data = mod.manifest_to_dict(built)
    data["extra"] = "nope"
    _write_trusted(bad_manifest, json.dumps(data).encode("utf-8"), 0o600)
    parsed, errs = mod.verify_manifest(
        manifest_path=bad_manifest,
        kernel=kernel,
        rootfs=rootfs,
        firecracker=firecracker,
    )
    assert parsed is None and errs


def test_install_guest_files_and_symlink_rejection(tmp_path: Path) -> None:
    mod = _load_module("_test_hib_install", MANIFEST_SCRIPT)
    tree = tmp_path / "rootfs-tree"
    tree.mkdir()
    _seed_guest_python3(tree)

    digests = mod.install_guest_files(tree)
    assert set(digests) == {
        mod.GUEST_HELPER_RELPATH,
        mod.GUEST_AGENT_RELPATH,
        mod.GUEST_INIT_RELPATH,
    }
    helper_dst = tree / mod.GUEST_HELPER_RELPATH
    agent_dst = tree / mod.GUEST_AGENT_RELPATH
    init_dst = tree / mod.GUEST_INIT_RELPATH
    assert (helper_dst.stat().st_mode & 0o777) == 0o700
    assert (agent_dst.stat().st_mode & 0o777) == 0o755
    assert (init_dst.stat().st_mode & 0o777) == 0o755
    assert digests[mod.GUEST_HELPER_RELPATH] == hashlib.sha256(HELPER_PATH.read_bytes()).hexdigest()
    assert digests[mod.GUEST_AGENT_RELPATH] == hashlib.sha256(AGENT_PATH.read_bytes()).hexdigest()
    assert digests[mod.GUEST_INIT_RELPATH] == hashlib.sha256(INIT_PATH.read_bytes()).hexdigest()

    # Symlinked destination directory inside tree is rejected
    bad_tree = tmp_path / "bad-tree"
    _seed_guest_python3(bad_tree)
    (bad_tree / "usr" / "local").mkdir(parents=True)
    escape = tmp_path / "escape"
    escape.mkdir()
    (bad_tree / "usr" / "local" / "sbin").symlink_to(escape)
    with pytest.raises(ValueError, match="symlink"):
        mod.install_guest_files(bad_tree)


def _prepare_init_harness(
    tmp_path: Path,
    *,
    helper_script: str | None = None,
    helper_mode: int = 0o700,
    helper_symlink: Path | None = None,
    agent_script: str,
) -> tuple[Path, Path, Path]:
    tools = tmp_path / "bin"
    tools.mkdir()
    log = tmp_path / "calls.log"
    for name in ("mount", "umount", "hostname", "ip", "chown", "chmod", "ln", "sync"):
        stub = tools / name
        stub.write_text(f'#!/bin/sh\necho "{name} $*" >>{log}\n', encoding="utf-8")
        stub.chmod(0o755)
    for name in ("mkdir", "cat", "sleep", "rm", "kill"):
        (tools / name).symlink_to(f"/usr/bin/{name}")

    # Stub python3 that logs reboot -c calls, and executes real Python for helper/agent files.
    py_stub = tools / "python3"
    py_stub.write_text(
        f"""#!/usr/bin/bash
for arg in "$@"; do
  if [ "$arg" = "-c" ]; then
    echo "python3 $*" >>"{log}"
    exit 0
  fi
done
exec /usr/bin/python3 "$@"
""",
        encoding="utf-8",
    )
    py_stub.chmod(0o755)

    helper_bin = tmp_path / "usr" / "local" / "sbin" / "swarm-hibernation-helper"
    if helper_symlink is not None:
        helper_bin.parent.mkdir(parents=True, exist_ok=True)
        helper_bin.symlink_to(helper_symlink)
    elif helper_script is not None:
        helper_bin.parent.mkdir(parents=True, exist_ok=True)
        helper_bin.write_text(helper_script, encoding="utf-8")
        helper_bin.chmod(helper_mode)

    agent_bin = tmp_path / "usr" / "local" / "bin" / "swarm-vsock-agent"
    agent_bin.parent.mkdir(parents=True, exist_ok=True)
    agent_bin.write_text(agent_script, encoding="utf-8")
    agent_bin.chmod(0o755)

    for sub in ("proc", "dev", "run"):
        (tmp_path / sub).mkdir(parents=True, exist_ok=True)
    (tmp_path / "proc" / "cmdline").write_text("ro quiet swarm.mode=vsockd\n", encoding="utf-8")
    console = tmp_path / "dev" / "console"
    console.write_text("", encoding="utf-8")

    text = INIT_PATH.read_text(encoding="utf-8")
    text = text.replace("/usr/local/sbin/swarm-hibernation-helper", str(helper_bin))
    text = text.replace("/usr/local/bin/swarm-vsock-agent", str(agent_bin))
    text = text.replace("/usr/bin/python3", str(py_stub))
    for prefix in ("/proc/", "/dev/", "/run/", "/srv/"):
        text = text.replace(prefix, f"{tmp_path}{prefix}")
    lines = [
        f"export PATH={tools}" if line.startswith("export PATH=") else line
        for line in text.splitlines()
        if "sysrq" not in line
    ]
    script = tmp_path / "init"
    script.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return script, log, console


def test_guest_init_starts_hibernation_helper_when_present(tmp_path: Path) -> None:
    ready_path = tmp_path / "run" / "swarm-hibernation" / "helper.ready"
    log_path = tmp_path / "calls.log"
    helper_py = f"""
import signal, sys, time
from pathlib import Path
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
with Path({str(log_path)!r}).open("a", encoding="utf-8") as f:
    f.write("helper-started\\n")
Path({str(ready_path)!r}).write_text("ready\\n", encoding="utf-8")
time.sleep(10)
"""
    agent_py = f"""
from pathlib import Path
ready = Path({str(ready_path)!r}).is_file()
with Path({str(log_path)!r}).open("a", encoding="utf-8") as f:
    f.write(f"agent-started ready={{'yes' if ready else 'no'}}\\n")
"""
    script, log, _ = _prepare_init_harness(tmp_path, helper_script=helper_py, agent_script=agent_py)
    subprocess.run(["/usr/bin/bash", str(script)], timeout=15, check=False, capture_output=True)
    calls = log.read_text(encoding="utf-8").splitlines()
    assert f"chmod 0700 {tmp_path}/run/swarm-hibernation" in calls
    assert "helper-started" in calls
    assert "agent-started ready=yes" in calls
    assert calls.index("helper-started") < calls.index("agent-started ready=yes")


# ---------------------------------------------------------------------------
# Review R2 regression tests (Opus 5.6 + GPT-6.3-Astra P1/P2 findings)
# ---------------------------------------------------------------------------


def test_opus_p1_1_isolated_system_python_blocks_hostile_sitecustomize(tmp_path: Path) -> None:
    # 1. Verify shebangs and swarm-guest-init use /usr/bin/python3 -I -S (never env/venv)
    assert HELPER_PATH.read_text(encoding="utf-8").splitlines()[0] == "#!/usr/bin/python3 -IS"
    assert AGENT_PATH.read_text(encoding="utf-8").splitlines()[0] == "#!/usr/bin/python3 -IS"
    init_text = INIT_PATH.read_text(encoding="utf-8")
    assert "/usr/bin/python3 -I -S -c 'import ctypes; ctypes.CDLL(None).reboot(0x01234567)'" in (
        init_text
    )
    assert "/usr/bin/python3 -I -S /usr/local/sbin/swarm-hibernation-helper" in init_text
    assert "/usr/bin/python3 -I -S /usr/local/bin/swarm-vsock-agent" in init_text
    assert "/opt/swarmlab-venv" not in init_text
    assert "env python3" not in HELPER_PATH.read_text(encoding="utf-8")
    assert "env python3" not in AGENT_PATH.read_text(encoding="utf-8")

    # 2. Construct hostile sitecustomize.py in simulated /work/repo/src + simulated venv
    work_src = tmp_path / "work" / "repo" / "src"
    work_src.mkdir(parents=True)
    marker = tmp_path / "pwned.marker"
    (work_src / "sitecustomize.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('pwned', encoding='utf-8')\n",
        encoding="utf-8",
    )

    fake_venv_bin = tmp_path / "fake-venv" / "bin"
    fake_venv_bin.mkdir(parents=True)
    fake_venv_py = fake_venv_bin / "python3"
    fake_venv_py.write_text(
        f'#!/bin/sh\nPYTHONPATH={work_src} exec /usr/bin/python3 "$@"\n',
        encoding="utf-8",
    )
    fake_venv_py.chmod(0o755)

    hostile_env = {
        "PATH": f"{fake_venv_bin}:/usr/bin:/bin",
        "PYTHONPATH": str(work_src),
        "PYTHONSTARTUP": str(work_src / "sitecustomize.py"),
    }

    # Positive control: without -I -S, hostile sitecustomize.py IS executed
    ctrl = subprocess.run(
        ["/usr/bin/python3", "-c", "pass"],
        env=hostile_env,
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    assert ctrl.returncode == 0
    assert marker.exists()
    marker.unlink()

    # Fix check A: /usr/bin/python3 -I -S ignores PYTHONPATH, site, and venv PATH
    iso = subprocess.run(
        [
            "/usr/bin/python3",
            "-I",
            "-S",
            "-c",
            "import ctypes, sys; assert sys.flags.isolated == 1 and sys.flags.no_site == 1",
        ],
        env=hostile_env,
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    assert iso.returncode == 0
    assert not marker.exists()

    # Fix check B: executing via #!/usr/bin/python3 -IS shebang ignores hostile sitecustomize.py
    probe = tmp_path / "probe_shebang.py"
    probe.write_text(
        "#!/usr/bin/python3 -IS\nimport sys\nprint(sys.flags.isolated, sys.flags.no_site)\n",
        encoding="utf-8",
    )
    probe.chmod(0o755)
    shebang_run = subprocess.run(
        [str(probe)],
        env=hostile_env,
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    assert shebang_run.stdout.strip() == "1 1"
    assert not marker.exists()

    # Fix check C: both guest scripts import cleanly under /usr/bin/python3 -I -S with zero venv
    for script_path in (HELPER_PATH, AGENT_PATH):
        check_import = subprocess.run(
            [
                "/usr/bin/python3",
                "-I",
                "-S",
                "-B",
                "-c",
                (
                    "import importlib.util, sys; "
                    f"spec = importlib.util.spec_from_file_location('m', {str(script_path)!r}); "
                    "mod = importlib.util.module_from_spec(spec); "
                    "spec.loader.exec_module(mod); "
                    "assert sys.flags.isolated == 1 and sys.flags.no_site == 1"
                ),
            ],
            env=hostile_env,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        assert check_import.returncode == 0
        assert not marker.exists()


def test_opus_p1_2_uid_guard_blocks_prctl_name_injection_and_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_module("_test_hib_helper_proc_r2", HELPER_PATH)
    proc = tmp_path / "proc"
    (proc / "1").mkdir(parents=True)
    (proc / "1" / "status").write_bytes(b"Name:\tinit\nUid:\t0\t0\t0\t0\n")
    assert mod._has_uid_processes(1000, proc_dir=proc) is False

    # Control-char injection via prctl(PR_SET_NAME) attempting to spoof an earlier Uid: 0 line
    for injected_sep in (b"\r", b"\x0c", b"\x0b", b"\x1c", b"\x1d", b"\x1e"):
        (proc / "99").mkdir(exist_ok=True)
        (proc / "99" / "status").write_bytes(
            b"Name:\tx" + injected_sep + b"Uid: 0 0 0 0\nUid:\t1000\t1000\t1000\t1000\n"
        )
        assert mod._has_uid_processes(1000, proc_dir=proc) is True

    # Missing Uid: line fails closed
    (proc / "99" / "status").write_bytes(b"Name:\tnouid\nState:\tS (sleeping)\n")
    assert mod._has_uid_processes(1000, proc_dir=proc) is True

    # Duplicate Uid: lines fail closed
    (proc / "99" / "status").write_bytes(b"Name:\tdup\nUid:\t0\t0\t0\t0\nUid:\t0\t0\t0\t0\n")
    assert mod._has_uid_processes(1000, proc_dir=proc) is True

    # Too few or too many integers on Uid: line fail closed
    (proc / "99" / "status").write_bytes(b"Name:\tshort\nUid:\t0\t0\t0\n")
    assert mod._has_uid_processes(1000, proc_dir=proc) is True
    (proc / "99" / "status").write_bytes(b"Name:\tlong\nUid:\t0\t0\t0\t0\t0\n")
    assert mod._has_uid_processes(1000, proc_dir=proc) is True

    # Empty /proc (zero readable PIDs) fails closed
    empty_proc = tmp_path / "empty-proc"
    empty_proc.mkdir()
    assert mod._has_uid_processes(1000, proc_dir=empty_proc) is True

    # Clean up PID 99 and verify EACCES/EIO fails closed while ENOENT/ESRCH is ignored
    (proc / "99" / "status").unlink()
    (proc / "99").rmdir()
    (proc / "77").mkdir()

    orig_read_bytes = Path.read_bytes

    def fake_read_eacces(self: Path) -> bytes:
        if self == proc / "77" / "status":
            raise PermissionError(errno.EACCES, "denied", str(self))
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", fake_read_eacces)
    assert mod._has_uid_processes(1000, proc_dir=proc) is True

    def fake_read_eio(self: Path) -> bytes:
        if self == proc / "77" / "status":
            raise OSError(errno.EIO, "io error", str(self))
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", fake_read_eio)
    assert mod._has_uid_processes(1000, proc_dir=proc) is True

    for ignored_errno in (errno.ENOENT, errno.ESRCH):

        def fake_read_vanished(self: Path, err: int = ignored_errno) -> bytes:
            if self == proc / "77" / "status":
                raise OSError(err, "vanished", str(self))
            return orig_read_bytes(self)

        monkeypatch.setattr(Path, "read_bytes", fake_read_vanished)
        assert mod._has_uid_processes(1000, proc_dir=proc) is False


def test_astra_p1_1_and_opus_p2_1_p2_2_barrier_state_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    helper_mod = _load_module("_test_r2_recovery_helper", HELPER_PATH)
    agent_mod = _load_module("_test_r2_recovery_agent", AGENT_PATH)

    ctl_dir = tmp_path / "ctl"
    ctl_sock = ctl_dir / "agent-ctl.sock"
    for mod in (helper_mod, agent_mod):
        monkeypatch.setattr(mod, "CTL_DIR", ctl_dir)
        monkeypatch.setattr(mod, "CTL_SOCK", ctl_sock)
        monkeypatch.setattr(mod, "REQUIRED_CTL_UID", os.geteuid())

    monkeypatch.setattr(helper_mod, "_has_uid_processes", lambda target_uid=1000: False)
    sync_fail = [False]

    def fake_sync() -> None:
        if sync_fail[0]:
            raise OSError("disk sync failed")

    monkeypatch.setattr(helper_mod, "_sync_filesystems", fake_sync)
    monkeypatch.setattr(helper_mod, "_reseed_crng_ioctl", Mock())
    monkeypatch.setattr(helper_mod.time, "clock_settime_ns", Mock())

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe_sock:
        probe_sock.bind(("127.0.0.1", 0))
        app_port = probe_sock.getsockname()[1]

    fail_next_open = [False]

    def open_tcp_listener() -> socket.socket:
        if fail_next_open[0]:
            fail_next_open[0] = False
            raise OSError(errno.EADDRINUSE, "simulated reopen failure")
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", app_port))
        srv.listen(8)
        return srv

    state = agent_mod._BridgeState()
    stop = threading.Event()
    ctl_ready = threading.Event()
    ctl_thread = threading.Thread(
        target=agent_mod._serve_ctl, args=(state, ctl_ready), kwargs={"stop": stop}, daemon=True
    )
    loop_thread = threading.Thread(
        target=agent_mod._serve_loop,
        args=({"PATH": "/usr/bin:/bin"}, state, open_tcp_listener),
        kwargs={"stop": stop},
        daemon=True,
    )
    ctl_thread.start()
    assert ctl_ready.wait(2.0)
    loop_thread.start()

    try:
        deadline = time.monotonic() + 2.0
        while True:
            try:
                _tcp_roundtrip(app_port, _frame({"action": "bridge_probe", "nonce": NONCE}))
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.01)

        helper = helper_mod.HibernationHelper()
        real_ctl = helper_mod._ctl_exchange

        # Scenario 1: Dropped rebind ack (agent actually opened port 5000, helper lost reply)
        assert helper.handle(_frame({"action": "hold_barrier", "nonce": NONCE}))["ok"] is True
        assert helper.state == "held_closed"

        def drop_rebind_ack(op: str, timeout: float = 3.0) -> dict[str, object]:
            res = real_ctl(op, timeout=timeout)
            if op == "rebind":
                raise TimeoutError("simulated dropped rebind ack")
            return res

        monkeypatch.setattr(helper_mod, "_ctl_exchange", drop_rebind_ack)
        assert helper.respond(_frame({"action": "rebind", "nonce": NONCE_2})) == {
            "ok": False,
            "error": "TimeoutError",
        }
        # Port 5000 IS open on the agent now; helper MUST be in uncertain and MUST refuse
        # reseed_crng and set_clock!
        assert (
            _tcp_roundtrip(app_port, _frame({"action": "bridge_probe", "nonce": NONCE}))[
                "fresh_bridge"
            ]
            is True
        )
        assert helper.state == "uncertain"
        assert helper.held_closed is False
        assert helper.respond(
            _frame({"action": "reseed_crng", "nonce": NONCE, "seed_hex": SEED_HEX})
        ) == {"ok": False, "error": "RuntimeError"}
        assert helper.respond(
            _frame({"action": "set_clock", "nonce": NONCE, "unix_ms": 1_799_000_000_000})
        ) == {"ok": False, "error": "RuntimeError"}

        # Retry rebind after control link recovers -> reconciles via status cleanly
        monkeypatch.setattr(helper_mod, "_ctl_exchange", real_ctl)
        assert helper.handle(_frame({"action": "rebind", "nonce": NONCE_2})) == {
            "ok": True,
            "nonce": NONCE_2,
            "old_closed": True,
            "fresh_bridge": True,
        }
        assert helper.state == "open"

        # Scenario 2: Failed reopen during rebind (open_listener raises OSError)
        assert helper.handle(_frame({"action": "hold_barrier", "nonce": NONCE}))["ok"] is True
        fail_next_open[0] = True
        assert helper.respond(_frame({"action": "rebind", "nonce": NONCE_2})) == {
            "ok": False,
            "error": "RuntimeError",
        }
        assert helper.state == "uncertain"
        assert helper.held_closed is False
        # Agent is NOT wedged: status shows held_closed=True, listener_open=False
        st = _ctl_roundtrip(ctl_sock, _frame({"ctl": "status"}))
        assert st["held_closed"] is True and st["listener_open"] is False
        # Retrying rebind recovers cleanly
        assert helper.handle(_frame({"action": "rebind", "nonce": NONCE_2})) == {
            "ok": True,
            "nonce": NONCE_2,
            "old_closed": True,
            "fresh_bridge": True,
        }
        assert helper.state == "open"
        assert (
            _tcp_roundtrip(app_port, _frame({"action": "bridge_probe", "nonce": NONCE}))[
                "fresh_bridge"
            ]
            is True
        )

        # Scenario 3: Dropped ack on hold_barrier -> helper uncertain -> retry recovers cleanly
        def drop_hold_ack(op: str, timeout: float = 3.0) -> dict[str, object]:
            res = real_ctl(op, timeout=timeout)
            if op == "hold_barrier":
                raise TimeoutError("simulated dropped hold_barrier ack")
            return res

        monkeypatch.setattr(helper_mod, "_ctl_exchange", drop_hold_ack)
        assert helper.respond(_frame({"action": "hold_barrier", "nonce": NONCE})) == {
            "ok": False,
            "error": "TimeoutError",
        }
        assert helper.state == "uncertain"
        assert helper.respond(
            _frame({"action": "reseed_crng", "nonce": NONCE, "seed_hex": SEED_HEX})
        ) == {"ok": False, "error": "RuntimeError"}

        monkeypatch.setattr(helper_mod, "_ctl_exchange", real_ctl)
        assert helper.handle(_frame({"action": "hold_barrier", "nonce": NONCE_2}))["ok"] is True
        assert helper.state == "held_closed"
        assert (
            helper.handle(_frame({"action": "reseed_crng", "nonce": NONCE, "seed_hex": SEED_HEX}))[
                "ok"
            ]
            is True
        )
        assert helper.handle(_frame({"action": "rebind", "nonce": NONCE_2}))["ok"] is True
        assert helper.state == "open"

        # Scenario 4: Post-hold sync failure leaves helper uncertain (never held_closed)
        sync_fail[0] = True
        assert helper.respond(_frame({"action": "hold_barrier", "nonce": NONCE})) == {
            "ok": False,
            "error": "OSError",
        }
        assert helper.state == "uncertain"
        assert helper.respond(
            _frame({"action": "reseed_crng", "nonce": NONCE, "seed_hex": SEED_HEX})
        ) == {"ok": False, "error": "RuntimeError"}
        sync_fail[0] = False
        assert helper.handle(_frame({"action": "rebind", "nonce": NONCE_2}))["ok"] is True
        assert helper.state == "open"
    finally:
        stop.set()
        with contextlib.suppress(OSError):
            os.write(state.wake_w, b"x")
        ctl_thread.join(timeout=2.0)
        loop_thread.join(timeout=2.0)
        state.close()


def test_opus_p2_3_port5001_peer_cid_and_monotonic_read_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_module("_test_r2_peer_and_deadline", HELPER_PATH)
    af_vsock = getattr(socket, "AF_VSOCK", 40)
    monkeypatch.setattr(socket, "AF_VSOCK", af_vsock, raising=False)

    # 1. Peer CID validation strictly requires AF_VSOCK with CID == 2 (host)
    vsock_stub = cast(socket.socket, SimpleNamespace(family=af_vsock))
    inet_stub = cast(socket.socket, SimpleNamespace(family=socket.AF_INET))
    assert mod._is_trusted_peer(vsock_stub, (2, 12345)) is True
    assert mod._is_trusted_peer(vsock_stub, (1, 12345)) is False
    assert mod._is_trusted_peer(vsock_stub, (3, 12345)) is False
    assert mod._is_trusted_peer(vsock_stub, (0, 12345)) is False
    assert mod._is_trusted_peer(vsock_stub, (True, 12345)) is False
    assert mod._is_trusted_peer(inet_stub, ("127.0.0.1", 12345)) is False
    assert mod._is_trusted_peer(vsock_stub, "not-a-tuple") is False

    # Default validator rejects non-VSOCK local socketpair connection immediately
    helper = mod.HibernationHelper()
    s_srv, s_cli = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        assert mod._serve_connection(s_srv, ("",), helper) is False
        s_cli.settimeout(1.0)
        assert s_cli.recv(1024) == b""
    finally:
        s_cli.close()

    # Injected test peer_validator permits local AF_INET test server loop
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        port = srv.getsockname()[1]
        srv.listen(4)
        stop = threading.Event()
        t = threading.Thread(
            target=mod._serve_loop,
            args=(srv, helper),
            kwargs={"peer_validator": Mock(return_value=True), "stop": stop},
            daemon=True,
        )
        t.start()
        try:
            reply = _tcp_roundtrip(port, _frame({"action": "barrier_clock", "nonce": NONCE}))
            assert reply["ok"] is True and reply["nonce"] == NONCE
        finally:
            stop.set()
            t.join(timeout=2.0)

    # 2. Slowloris 1-byte drip MUST hit single monotonic total read deadline
    s_srv2, s_cli2 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    drip_stop = threading.Event()

    def slowloris_drip() -> None:
        with contextlib.suppress(OSError):
            for _ in range(40):
                if drip_stop.is_set():
                    break
                s_cli2.sendall(b"{")
                time.sleep(0.04)

    drip_thread = threading.Thread(target=slowloris_drip, daemon=True)
    drip_thread.start()
    start = time.monotonic()
    try:
        with pytest.raises(TimeoutError):
            mod._read_line_with_deadline(s_srv2, max_bytes=65536, timeout=0.2)
        elapsed = time.monotonic() - start
        assert elapsed < 0.6
    finally:
        drip_stop.set()
        s_srv2.close()
        s_cli2.close()
        drip_thread.join(timeout=2.0)


def test_opus_p2_4_guest_init_legacy_and_fail_closed_supervision(tmp_path: Path) -> None:
    # 1. Legacy image (no helper installed) runs agent directly
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    legacy_log = legacy_dir / "calls.log"
    agent_ok = f"""
from pathlib import Path
with Path({str(legacy_log)!r}).open("a", encoding="utf-8") as f:
    f.write("legacy-agent-ran\\n")
"""
    script, log, _ = _prepare_init_harness(legacy_dir, helper_script=None, agent_script=agent_ok)
    done = subprocess.run(
        ["/usr/bin/bash", str(script)], timeout=15, check=False, capture_output=True
    )
    assert done.returncode == 0
    assert "legacy-agent-ran" in log.read_text(encoding="utf-8").splitlines()

    # 2. Helper present but exits early without creating helper.ready -> fail closed, no agent
    early_dir = tmp_path / "early-exit"
    early_dir.mkdir()
    early_log = early_dir / "calls.log"
    script, log, console = _prepare_init_harness(
        early_dir,
        helper_script="import sys\nsys.exit(1)\n",
        agent_script=f"from pathlib import Path\nPath({str(early_log)!r}).open('a').write('AGENT_MUST_NOT_RUN\\n')\n",
    )
    done = subprocess.run(
        ["/usr/bin/bash", str(script)], timeout=15, check=False, capture_output=True
    )
    assert done.returncode != 0
    calls = log.read_text(encoding="utf-8").splitlines()
    assert "AGENT_MUST_NOT_RUN" not in calls
    assert any("reboot" in c for c in calls)
    assert "failed to become ready" in console.read_text(encoding="utf-8")

    # 3. Helper present but hangs without creating helper.ready -> readiness timeout, fail closed
    hang_dir = tmp_path / "hang-ready"
    hang_dir.mkdir()
    hang_log = hang_dir / "calls.log"
    script, log, console = _prepare_init_harness(
        hang_dir,
        helper_script="import signal, sys, time\nsignal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\ntime.sleep(30)\n",
        agent_script=f"from pathlib import Path\nPath({str(hang_log)!r}).open('a').write('AGENT_MUST_NOT_RUN\\n')\n",
    )
    done = subprocess.run(
        ["/usr/bin/bash", str(script)], timeout=15, check=False, capture_output=True
    )
    assert done.returncode != 0
    calls = log.read_text(encoding="utf-8").splitlines()
    assert "AGENT_MUST_NOT_RUN" not in calls
    assert any("reboot" in c for c in calls)
    assert "failed to become ready" in console.read_text(encoding="utf-8")

    # 4. Helper binary is non-executable -> fail closed, no agent
    badmode_dir = tmp_path / "bad-mode"
    badmode_dir.mkdir()
    badmode_log = badmode_dir / "calls.log"
    script, log, console = _prepare_init_harness(
        badmode_dir,
        helper_script="print('hi')\n",
        helper_mode=0o600,
        agent_script=f"from pathlib import Path\nPath({str(badmode_log)!r}).open('a').write('AGENT_MUST_NOT_RUN\\n')\n",
    )
    done = subprocess.run(
        ["/usr/bin/bash", str(script)], timeout=15, check=False, capture_output=True
    )
    assert done.returncode != 0
    assert "AGENT_MUST_NOT_RUN" not in log.read_text(encoding="utf-8")
    assert "invalid hibernation helper binary" in console.read_text(encoding="utf-8")

    # 5. Helper crashes unexpectedly AFTER startup -> init kills agent and powers off promptly
    crash_dir = tmp_path / "midrun-crash"
    crash_dir.mkdir()
    ready_path = crash_dir / "run" / "swarm-hibernation" / "helper.ready"
    crash_log = crash_dir / "calls.log"
    helper_crash = f"""
import sys, time
from pathlib import Path
Path({str(ready_path)!r}).write_text("ready\\n", encoding="utf-8")
time.sleep(0.15)
sys.exit(9)
"""
    agent_long = f"""
import signal, sys, time
from pathlib import Path
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
with Path({str(crash_log)!r}).open("a", encoding="utf-8") as f:
    f.write("agent-started\\n")
time.sleep(15)
"""
    script, log, console = _prepare_init_harness(
        crash_dir, helper_script=helper_crash, agent_script=agent_long
    )
    t0 = time.monotonic()
    done = subprocess.run(
        ["/usr/bin/bash", str(script)], timeout=10, check=False, capture_output=True
    )
    elapsed = time.monotonic() - t0
    assert done.returncode != 0
    assert elapsed < 4.0
    assert "hibernation helper exited unexpectedly" in console.read_text(encoding="utf-8")
    assert any("reboot" in c for c in log.read_text(encoding="utf-8").splitlines())


def test_opus_p2_5_p2_6_and_astra_p2_1_p2_2_manifest_hardening(tmp_path: Path) -> None:
    mod = _load_module("_test_r2_manifest_hardening", MANIFEST_SCRIPT)

    # 1. detect_firecracker_version validates ownership/mode BEFORE executing --version
    exec_marker = tmp_path / "fc-executed"
    fc_bad = _write_trusted(
        tmp_path / "fc-group-writable",
        f"#!/bin/sh\necho ran >{exec_marker}\necho 'Firecracker v1.18.0'\n".encode(),
        0o775,
    )
    with pytest.raises(ValueError, match="writable"):
        mod.detect_firecracker_version(fc_bad)
    assert not exec_marker.exists()

    fc_nonexec = _write_trusted(
        tmp_path / "fc-nonexec",
        f"#!/bin/sh\necho ran >{exec_marker}\necho 'Firecracker v1.18.0'\n".encode(),
        0o644,
    )
    with pytest.raises(ValueError, match="executable"):
        mod.detect_firecracker_version(fc_nonexec)
    assert not exec_marker.exists()

    # Valid firecracker binary executes and parses cleanly
    fc_ok = _write_trusted(
        tmp_path / "fc-ok",
        b"#!/bin/sh\necho 'Firecracker v1.18.0'\n",
        0o755,
    )
    assert mod.detect_firecracker_version(fc_ok) == "v1.18.0"

    # 2. Streaming byte limits on subprocess stdout AND stderr
    fc_noisy_out = _write_trusted(
        tmp_path / "fc-noisy-out",
        b"#!/bin/sh\nhead -c 20000 /dev/zero | tr '\\0' a\n",
        0o755,
    )
    with pytest.raises(ValueError, match="stdout exceeded"):
        mod.detect_firecracker_version(fc_noisy_out)

    fc_noisy_err = _write_trusted(
        tmp_path / "fc-noisy-err",
        b"#!/bin/sh\nhead -c 30000 /dev/zero | tr '\\0' e >&2\necho 'Firecracker v1.18.0'\n",
        0o755,
    )
    with pytest.raises(ValueError, match="stderr exceeded"):
        mod.detect_firecracker_version(fc_noisy_err)

    # 3. Rootfs helper inspection (mandatory by default) rejects missing, non-root,
    # unsafe mode, symlinked helper, symlinked parent dir, and oversized helper
    helper_bytes = b"#!/usr/bin/python3 -IS\nprint('ok')\n"
    helper_file = _write_trusted(tmp_path / "helper.py", helper_bytes, 0o700)
    kernel = _write_trusted(tmp_path / "vmlinux", b"kernel", 0o444)

    img_missing = _build_ext4_rootfs(tmp_path, "missing.ext4", helper_bytes=None)
    with pytest.raises(ValueError, match="missing or unreadable"):
        mod.build_manifest(
            kernel=kernel,
            rootfs=img_missing,
            firecracker=fc_ok,
            firecracker_version="v1.18.0",
            helper=helper_file,
        )

    img_bad_uid = _build_ext4_rootfs(
        tmp_path, "bad-uid.ext4", helper_bytes=helper_bytes, helper_uid=1000
    )
    with pytest.raises(ValueError, match="owned by 0:0"):
        mod.inspect_rootfs_helper(img_bad_uid)

    img_bad_mode = _build_ext4_rootfs(
        tmp_path, "bad-mode.ext4", helper_bytes=helper_bytes, helper_mode=0o755
    )
    with pytest.raises(ValueError, match="unsafe mode"):
        mod.inspect_rootfs_helper(img_bad_mode)

    img_nonexec = _build_ext4_rootfs(
        tmp_path, "nonexec.ext4", helper_bytes=helper_bytes, helper_mode=0o600
    )
    with pytest.raises(ValueError, match="unsafe mode"):
        mod.inspect_rootfs_helper(img_nonexec)

    img_symlink_helper = _build_ext4_rootfs(
        tmp_path, "sym-helper.ext4", helper_symlink_target="/etc/passwd"
    )
    with pytest.raises(ValueError, match="regular file"):
        mod.inspect_rootfs_helper(img_symlink_helper)

    img_symlink_parent = _build_ext4_rootfs(tmp_path, "sym-parent.ext4", sbin_symlink_target="/tmp")
    with pytest.raises(ValueError, match="must be a directory"):
        mod.inspect_rootfs_helper(img_symlink_parent)

    img_oversized = _build_ext4_rootfs(
        tmp_path,
        "oversized.ext4",
        helper_bytes=b"x" * (mod._MAX_HELPER_BYTES + 64),
        size_mib=4,
    )
    with pytest.raises(ValueError, match="invalid size"):
        mod.inspect_rootfs_helper(img_oversized)

    # Embedded digest mismatch vs --helper fails closed on generate
    img_mismatch = _build_ext4_rootfs(
        tmp_path, "mismatch.ext4", helper_bytes=b"#!/usr/bin/python3 -IS\nprint('other')\n"
    )
    with pytest.raises(ValueError, match="does not match"):
        mod.build_manifest(
            kernel=kernel,
            rootfs=img_mismatch,
            firecracker=fc_ok,
            firecracker_version="v1.18.0",
            helper=helper_file,
        )

    # 4. install-guest supports usrmerge trees (sbin -> usr/sbin)
    usrmerge_tree = tmp_path / "usrmerge"
    (usrmerge_tree / "usr" / "sbin").mkdir(parents=True)
    (usrmerge_tree / "sbin").symlink_to("usr/sbin")
    _seed_guest_python3(usrmerge_tree)
    digests = mod.install_guest_files(usrmerge_tree)
    assert set(digests) == {
        mod.GUEST_HELPER_RELPATH,
        mod.GUEST_AGENT_RELPATH,
        mod.GUEST_INIT_USRMERGE_RELPATH,
    }
    assert (usrmerge_tree / mod.GUEST_INIT_USRMERGE_RELPATH).is_file()
    assert ((usrmerge_tree / mod.GUEST_INIT_USRMERGE_RELPATH).stat().st_mode & 0o777) == 0o755

    # Unsafe sbin symlink target is rejected BEFORE touching any file on disk
    bad_usrmerge = tmp_path / "bad-usrmerge"
    _seed_guest_python3(bad_usrmerge)
    (bad_usrmerge / "sbin").symlink_to("/tmp/evil-sbin")
    with pytest.raises(ValueError, match="symlink"):
        mod.install_guest_files(bad_usrmerge)
    assert not (bad_usrmerge / "usr" / "local").exists()
    assert not (bad_usrmerge / "usr" / "sbin").exists()

    # Preflight atomicity: if the 3rd file (init) has bad syntax or symlink dest,
    # ZERO files (helper, agent, init) are created on disk
    atomic_tree = tmp_path / "atomic-preflight"
    _seed_guest_python3(atomic_tree)
    bad_init = _write_trusted(tmp_path / "bad-init.sh", b"if then fi\n", 0o755)
    with pytest.raises(ValueError, match="bash syntax"):
        mod.install_guest_files(atomic_tree, init_src=bad_init)
    assert not (atomic_tree / "usr" / "local").exists()
    assert not (atomic_tree / "sbin").exists()

    atomic_sym_tree = tmp_path / "atomic-sym-dest"
    _seed_guest_python3(atomic_sym_tree)
    (atomic_sym_tree / "sbin").mkdir(parents=True)
    (atomic_sym_tree / "sbin" / "swarm-guest-init").symlink_to("/etc/shadow")
    with pytest.raises(ValueError, match="symlink"):
        mod.install_guest_files(atomic_sym_tree)
    assert not (atomic_sym_tree / "usr" / "local").exists()


def test_control_timeout_cannot_report_stale_closure() -> None:
    agent = _load_module("_test_slow_rebind", AGENT_PATH)
    state = agent._BridgeState()
    stop = threading.Event()
    entered = threading.Event()
    release = threading.Event()
    initial = threading.Event()

    def listener() -> socket.socket:
        if initial.is_set():
            entered.set()
            assert release.wait(5)
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        initial.set()
        return sock

    thread = threading.Thread(
        target=agent._serve_loop, args=({}, state, listener), kwargs={"stop": stop}
    )
    thread.start()
    try:
        assert initial.wait(2)
        assert state.submit_ctl("hold_barrier")["ok"]
        assert state.submit_ctl("rebind", timeout=0.2)["error"] == "timeout"
        assert entered.is_set()
        # The old listener is closed, but a late open is still possible.
        assert state.submit_ctl("status", timeout=0.05)["error"] == "timeout"
        release.set()
        status = state.submit_ctl("status")
        assert status["listener_open"] and not status["held_closed"]
    finally:
        release.set()
        stop.set()
        thread.join(3)
        state.close()


def test_uid_probe_after_vanished_pid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_module("_uid_probe", HELPER_PATH)
    _write_trusted(tmp_path / "1/status", b"Uid:\t0 0 0 0\n")
    (tmp_path / "42").mkdir()  # Parent disappeared; successor not in listing.
    monkeypatch.setattr(mod, "PROC_DIR", tmp_path)
    monkeypatch.setattr(mod.os, "geteuid", lambda: 0)
    probe = Mock(side_effect=[False, True, OSError(errno.EAGAIN, "fork")])
    monkeypatch.setattr(mod, "_atomic_probe_uid_processes", probe)
    assert not mod._has_uid_processes(proc_dir=tmp_path)
    probe.assert_not_called()
    assert mod._has_uid_processes() is False
    assert mod._has_uid_processes() is True
    assert mod._has_uid_processes() is True
    probe.assert_called_with(1000)


def test_uid_probe_drop_and_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_module("_uid_limit", HELPER_PATH)
    system = Mock()
    system.geteuid.return_value = 0
    system.getresuid.return_value = (1000,) * 3
    system.fork.return_value = 123
    system.waitpid.return_value = (123, 0)
    monkeypatch.setattr(mod, "os", system)
    monkeypatch.setattr(mod, "resource", Mock())
    monkeypatch.setattr(mod, "_PRCTL", Mock(return_value=0))
    monkeypatch.setattr(Path, "read_bytes", Mock(return_value=b"CapEff:\t0000000000000000\n"))
    assert mod._rlimit_nproc_probe_child(1000) == 0
    mod.resource.setrlimit.assert_called_once_with(mod.resource.RLIMIT_NPROC, (2, 2))
    system.setgroups.assert_called_once_with([])
    system.setresgid.assert_called_once_with(1000, 1000, 1000)
    system.setresuid.assert_called_once_with(1000, 1000, 1000)
    system.fork.side_effect = BlockingIOError(errno.EAGAIN, "limit")
    assert mod._rlimit_nproc_probe_child(1000) == 1
    system.fork.side_effect = None
    system.waitpid.return_value = (123, signal.SIGKILL)
    assert mod._atomic_probe_uid_processes(1000) is True
    assert mod._atomic_probe_uid_processes(1000, timeout=0) is True
    system.kill.assert_called_once_with(123, signal.SIGKILL)
    system.waitpid.assert_called_with(123, 0)


@pytest.mark.skipif(os.getuid() == 0, reason="root is exempt from RLIMIT_NPROC")
def test_live_uid_probe_counts_unprivileged_parent() -> None:
    # Change only the disposable subprocess limit. Its parent already occupies
    # the other slot, so distinguish a real kernel refusal from a probe error.
    result = subprocess.run(
        [
            sys.executable,
            "-IS",
            "-c",
            "import os, runpy, sys; probe = runpy.run_path(sys.argv[1])['_rlimit_nproc_probe_child']; sys.exit(probe(os.getuid()))",
            str(HELPER_PATH),
        ],
        timeout=5,
        check=False,
    )
    assert result.returncode == 1


@pytest.mark.parametrize("target", ["python3.12", "/usr/bin/python3.12", "../local/bin/python3"])
def test_install_requires_guest_python(tmp_path: Path, target: str) -> None:
    mod = _load_module("_guest_python", MANIFEST_SCRIPT)
    (tmp_path / "usr/sbin").mkdir(parents=True)
    (tmp_path / "sbin").symlink_to("usr/sbin")
    _write_trusted(tmp_path / "usr/local/bin/python3", b"python", 0o755)
    before = set(tmp_path.rglob("*"))
    with pytest.raises(ValueError, match="/usr/bin/python3"):
        mod.install_guest_files(tmp_path)
    assert set(tmp_path.rglob("*")) == before
    _write_trusted(tmp_path / "usr/bin/python3.12", b"python", 0o755)
    (tmp_path / "usr/bin/python3").symlink_to(target)
    assert len(mod.install_guest_files(tmp_path)) == 3


@pytest.mark.parametrize(
    "target", ["../../../outside", "/bin/sh", "python3", "nonexec", ".", "nonexec/../other"]
)
def test_install_rejects_invalid_python(tmp_path: Path, target: str) -> None:
    mod = _load_module("_invalid_python", MANIFEST_SCRIPT)
    root = tmp_path / "tree"
    _write_trusted(tmp_path / "outside", b"python", 0o755)
    _write_trusted(root / "usr/bin/nonexec", b"python")
    _write_trusted(root / "usr/bin/other", b"python", 0o755)
    (root / "usr/bin/python3").symlink_to(target)
    with pytest.raises(ValueError, match="/usr/bin/python3"):
        mod.install_guest_files(root)
    assert not (root / "usr/local").exists()


@pytest.mark.parametrize("elapsed", [4, 6])
def test_shared_request_deadline(monkeypatch: pytest.MonkeyPatch, elapsed: int) -> None:
    mod = _load_module("_request_deadline", HELPER_PATH)
    monkeypatch.setattr(mod, "time", SimpleNamespace(monotonic=Mock(side_effect=[0, 1, elapsed])))
    read = Mock(return_value=b"{}\n")
    write = Mock()
    monkeypatch.setattr(mod, "_read_line_with_deadline", read)
    monkeypatch.setattr(mod, "_write_all_with_deadline", write)
    server, client = socket.socketpair()
    with client:
        ok = mod._serve_connection(
            server,
            None,
            mod.HibernationHelper(),
            peer_validator=Mock(return_value=True),
            request_timeout=5,
        )
    assert read.call_args.kwargs["timeout"] == 4
    assert ok is (elapsed < 5)
    if ok:
        assert write.call_args.kwargs["timeout"] == 1
    else:
        write.assert_not_called()
