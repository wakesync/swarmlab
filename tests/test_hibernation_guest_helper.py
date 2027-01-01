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
import hashlib
import importlib.util
import json
import os
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import ModuleType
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
        sock.sendall(payload)
        raw = sock.makefile("rb").readline(4097)
    return cast(dict[str, Any], json.loads(raw))


def _tcp_roundtrip(port: int, payload: bytes) -> dict[str, Any]:
    with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
        sock.settimeout(2.0)
        sock.sendall(payload)
        raw = sock.makefile("rb").readline(65537)
    return cast(dict[str, Any], json.loads(raw))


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

    def open_tcp_listener() -> socket.socket:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", test_port))
        srv.listen(8)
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

        # Non-matching SO_PEERCRED peer is rejected
        unauth = _ctl_roundtrip(ctl_sock, _frame({"ctl": "idle_barrier"}))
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

        # 1. idle_barrier closes and immediately reopens the listener
        assert _ctl_roundtrip(ctl_sock, _frame({"ctl": "idle_barrier"})) == {
            "ok": True,
            "drained": True,
            "bridge_closed": True,
        }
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


def test_manifest_generate_write_load_verify_roundtrip(tmp_path: Path) -> None:
    mod = _load_module("_test_hib_manifest", MANIFEST_SCRIPT)
    kernel = _write_trusted(tmp_path / "vmlinux", b"fake-kernel-image", 0o444)
    rootfs = _write_trusted(tmp_path / "rootfs.ext4", b"fake-rootfs-image", 0o444)
    firecracker = _write_trusted(tmp_path / "firecracker", b"fake-fc-binary", 0o755)
    manifest_path = tmp_path / "hibernation-manifest.json"

    built = mod.build_manifest(
        kernel=kernel,
        rootfs=rootfs,
        firecracker=firecracker,
        firecracker_version="v1.18.0",
        helper=HELPER_PATH,
    )
    assert isinstance(built, Manifest)
    assert built.kernel == hashlib.sha256(b"fake-kernel-image").hexdigest()
    assert built.rootfs == hashlib.sha256(b"fake-rootfs-image").hexdigest()
    assert built.firecracker == hashlib.sha256(b"fake-fc-binary").hexdigest()
    assert built.privileged_reseed_helper == hashlib.sha256(HELPER_PATH.read_bytes()).hexdigest()
    assert built.firecracker_version == "v1.18.0"
    assert built.agent_version == mod.DEFAULT_AGENT_VERSION

    written = mod.write_manifest(built, manifest_path)
    assert written == manifest_path
    assert (manifest_path.stat().st_mode & 0o777) == 0o600

    # Must round-trip identically through worker_daemon.load_hibernation_manifest
    loaded = load_hibernation_manifest(manifest_path)
    assert loaded == built

    # verify_manifest passes cleanly
    verified, errors = mod.verify_manifest(
        manifest_path=manifest_path,
        kernel=kernel,
        rootfs=rootfs,
        firecracker=firecracker,
        helper=HELPER_PATH,
    )
    assert errors == []
    assert verified == built

    # CLI generate + verify round-trip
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


def test_manifest_verify_fails_closed_on_tamper_and_unsafe_paths(tmp_path: Path) -> None:
    mod = _load_module("_test_hib_manifest_fail", MANIFEST_SCRIPT)
    kernel = _write_trusted(tmp_path / "vmlinux", b"kernel-v1", 0o644)
    rootfs = _write_trusted(tmp_path / "rootfs.ext4", b"rootfs-v1", 0o644)
    firecracker = _write_trusted(tmp_path / "firecracker", b"fc-v1", 0o755)
    helper = _write_trusted(tmp_path / "helper.py", b"print('v1')\n", 0o700)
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
    rootfs.write_bytes(b"rootfs-v1")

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
    helper.write_bytes(b"print('v1')\n")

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
    (bad_tree / "usr" / "local").mkdir(parents=True)
    escape = tmp_path / "escape"
    escape.mkdir()
    (bad_tree / "usr" / "local" / "sbin").symlink_to(escape)
    with pytest.raises(ValueError, match="symlink"):
        mod.install_guest_files(bad_tree)


def test_guest_init_starts_hibernation_helper_when_present(tmp_path: Path) -> None:
    tools = tmp_path / "bin"
    tools.mkdir()
    log = tmp_path / "calls.log"
    for name in ("mount", "umount", "hostname", "ip", "chown", "chmod", "ln", "python3", "sync"):
        stub = tools / name
        stub.write_text(f'#!/bin/sh\necho "{name} $*" >>{log}\n', encoding="utf-8")
        stub.chmod(0o755)
    for name in ("mkdir", "cat", "sleep"):
        (tools / name).symlink_to(f"/usr/bin/{name}")

    helper_bin = tmp_path / "usr" / "local" / "sbin" / "swarm-hibernation-helper"
    helper_bin.parent.mkdir(parents=True)
    ready_path = tmp_path / "run" / "swarm-hibernation" / "helper.ready"
    helper_bin.write_text(
        f'#!/bin/sh\necho "helper-started" >>{log}\nprintf "ready\\n" >"{ready_path}"\n',
        encoding="utf-8",
    )
    helper_bin.chmod(0o700)

    agent_stub = tools / "swarm-vsock-agent"
    agent_stub.write_text(
        f'#!/bin/sh\necho "agent-started ready=$(test -f {ready_path} && echo yes || echo no)" >>{log}\n',
        encoding="utf-8",
    )
    agent_stub.chmod(0o755)

    for sub in ("proc", "dev", "run"):
        (tmp_path / sub).mkdir(parents=True)
    (tmp_path / "proc" / "cmdline").write_text("ro quiet swarm.mode=vsockd\n", encoding="utf-8")

    text = INIT_PATH.read_text(encoding="utf-8")
    text = text.replace("/usr/local/sbin/swarm-hibernation-helper", str(helper_bin))
    for prefix in ("/proc/", "/dev/", "/run/", "/srv/"):
        text = text.replace(prefix, f"{tmp_path}{prefix}")
    lines = [
        f"export PATH={tools}" if line.startswith("export PATH=") else line
        for line in text.splitlines()
        if "sysrq" not in line
    ]
    script = tmp_path / "init"
    script.write_text("\n".join(lines) + "\n", encoding="utf-8")

    subprocess.run(["/usr/bin/bash", str(script)], timeout=15, check=False, capture_output=True)
    calls = log.read_text(encoding="utf-8").splitlines()
    assert f"chmod 0700 {tmp_path}/run/swarm-hibernation" in calls
    assert "helper-started" in calls
    assert "agent-started ready=yes" in calls
    assert calls.index("helper-started") < calls.index("agent-started ready=yes")
