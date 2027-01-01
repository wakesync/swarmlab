#!/usr/bin/python3 -IS
"""Guest command server: one JSON request and one JSON reply per connection.

It speaks the protocol of ``FirecrackerInteractiveSession`` in
``src/swarmlab/sandbox/firecracker.py``. It runs as root only so it can drop each
command to uid 1000, answer warm-snapshot CRNG reseeds, and cooperate with the
separate privileged hibernation helper on port 5001 via a root-only Unix socket.
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import json
import os
import re
import select
import signal
import socket
import struct
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO, cast

PORT = 5000
MAX_REQUEST = 65536
# Two streams at six JSON bytes per character stay under the host's 8 MiB reply cap.
MAX_STREAM = 640 * 1024
# Only formal PID 1 opts in. The host still enforces the configured worker ceiling.
MAX_TIMEOUT = 18000 if os.environ.get("SWARMLAB_FORMAL_GUEST") == "1" else 3600
# Same text as TRUNCATION_MARKER in src/swarmlab/sandbox/protocol.py.
TRUNCATION_MARKER = "swarm-vsock-agent: output truncated"
ENV_FILE = Path("/etc/swarmlab-guest.env")
CTL_DIR = Path("/run/swarm-hibernation")
CTL_SOCK = CTL_DIR / "agent-ctl.sock"
REQUIRED_CTL_UID = 0
DROP = ("setpriv", "--reuid=1000", "--regid=1000", "--init-groups", "--no-new-privs")
NONCE_RE = re.compile(r"^[0-9a-f]{32}\Z")
SEED_HEX_RE = re.compile(r"^[0-9a-f]{128}\Z")
_SO_PEERCRED = getattr(socket, "SO_PEERCRED", 17)
_CTL_OPS = frozenset({"idle_barrier", "hold_barrier", "rebind", "status"})


def _read_line_with_deadline(
    conn: socket.socket,
    *,
    max_bytes: int,
    timeout: float,
) -> bytes:
    """Read one newline-terminated frame within a single monotonic total deadline."""
    deadline = time.monotonic() + timeout
    buf = bytearray()
    while len(buf) <= max_bytes:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("read deadline exceeded")
        conn.settimeout(remaining)
        chunk = conn.recv(min(4096, max_bytes + 1 - len(buf)))
        if not chunk:
            break
        nl = chunk.find(b"\n")
        if nl != -1:
            buf.extend(chunk[: nl + 1])
            break
        buf.extend(chunk)
    return bytes(buf)


def _write_all_with_deadline(conn: socket.socket, data: bytes, *, timeout: float) -> None:
    """Send all bytes within a single monotonic total deadline."""
    deadline = time.monotonic() + timeout
    view = memoryview(data)
    sent = 0
    while sent < len(view):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("write deadline exceeded")
        conn.settimeout(remaining)
        written = conn.send(view[sent:])
        if written <= 0:
            raise OSError("short socket write")
        sent += written


def guest_env(path: Path = ENV_FILE) -> dict[str, str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return dict(line.split("=", 1) for line in lines if line)


def _stream(file: BinaryIO) -> tuple[str, bool]:
    file.seek(0)
    data = file.read(MAX_STREAM + 1)
    return data[:MAX_STREAM].decode("utf-8", "replace"), len(data) > MAX_STREAM


def reap(drop: tuple[str, ...], env: dict[str, str]) -> None:
    """Kill every process of the dropped user, including those that left the session.

    ``kill -1`` reaches only what uid 1000 may signal, so this root agent survives.
    Without ``drop`` it would hit the caller's own processes, so then do nothing.
    """
    if drop:
        # It exits nonzero when nothing was left to kill.
        subprocess.run(
            [*drop, "bash", "-c", "kill -KILL -1"],
            cwd="/",
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )


def _measure_process_uid(pid: int) -> int | None:
    """Measure the verifier process UID from ``/proc/<pid>/status`` before reaping.

    Requires uniform real, effective, saved, and filesystem UIDs so partial
    privilege drops or setuid escalations never pass as an unprivileged UID.
    """
    try:
        raw = Path(f"/proc/{pid}/status").read_bytes()
    except OSError:
        return None
    uid_lines = [line for line in raw.split(b"\n") if line.startswith(b"Uid:")]
    if len(uid_lines) != 1:
        return None
    uid_line = uid_lines[0]
    if not uid_line.startswith((b"Uid:\t", b"Uid: ")):
        return None
    parts = uid_line[4:].split()
    if len(parts) != 4:
        return None
    uids: list[int] = []
    for part in parts:
        if not part.isascii() or not part.isdigit():
            return None
        uids.append(int(part))
    if len(set(uids)) != 1:
        return None
    return uids[0]


def _wait_unreaped(proc: subprocess.Popen[bytes], timeout: float) -> bool:
    """Wait up to ``timeout`` seconds for ``proc`` to exit without reaping its zombie."""
    pidfd_open = getattr(os, "pidfd_open", None)
    if callable(pidfd_open):
        try:
            pidfd = cast(int, pidfd_open(proc.pid))
        except OSError:
            pidfd = -1
        if pidfd >= 0:
            try:
                ready, _, _ = select.select([pidfd], [], [], timeout)
                return bool(ready)
            finally:
                os.close(pidfd)
    deadline = time.monotonic() + timeout
    while True:
        info = os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG)
        if info is not None:
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(0.01, remaining))


def run_command(
    cmd: str, cwd: str, timeout: float, env: dict[str, str], drop: tuple[str, ...] = DROP
) -> dict[str, object]:
    start = time.monotonic()
    guest_uid: int | None = None
    # Files, not pipes: a surviving background child cannot block the reply.
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(
            [*drop, "bash", "-c", cmd],
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=err,
            start_new_session=True,
        )
        if _wait_unreaped(proc, timeout):
            guest_uid = _measure_process_uid(proc.pid)
            code = proc.wait()
        else:
            guest_uid = _measure_process_uid(proc.pid)
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            with contextlib.suppress(OSError):
                os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT)
            if guest_uid is None:
                guest_uid = _measure_process_uid(proc.pid)
            proc.wait()
            reap(drop, env)
            code = 124
        stdout, cut_out = _stream(out)
        stderr, cut_err = _stream(err)
    if cut_out or cut_err:
        # Never let a truncated result look like a pass. The marker keeps it from
        # looking like an ordinary failure too.
        code = code or 1
        stderr += f"\n{TRUNCATION_MARKER}\n"
    return {
        "exit_code": code,
        "stdout": stdout,
        "stderr": stderr,
        "elapsed_ms": round((time.monotonic() - start) * 1000, 2),
        "guest_uid": guest_uid,
    }


def reseed(seed_hex: str, nonce: str) -> dict[str, object]:
    if not SEED_HEX_RE.fullmatch(seed_hex) or not NONCE_RE.fullmatch(nonce):
        raise ValueError("invalid reseed request")
    seed = bytes.fromhex(seed_hex)
    fd = os.open("/dev/urandom", os.O_WRONLY)
    try:
        fcntl.ioctl(fd, 0x40085203, struct.pack("ii", len(seed) * 8, len(seed)) + seed)
        fcntl.ioctl(fd, 0x5207, 0)
    finally:
        os.close(fd)
    return {
        "ok": True,
        "privileged": True,
        "nonce": nonce,
        "ioctl": "RNDADDENTROPY+RNDRESEEDCRNG",
    }


def _open_vsock_listener() -> socket.socket:
    last_err: OSError | None = None
    for _ in range(20):
        sock = socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM)
        try:
            with contextlib.suppress(OSError):
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((socket.VMADDR_CID_ANY, PORT))
            sock.listen(8)
            return sock
        except OSError as exc:
            sock.close()
            last_err = exc
            if exc.errno != errno.EADDRINUSE:
                raise
            time.sleep(0.01)
    assert last_err is not None
    raise last_err


class _BridgeState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.in_flight = False
        self.held_closed = False
        self.fresh_bridge = False
        self.pending: tuple[str, threading.Event, dict[str, object]] | None = None
        self.wake_r, self.wake_w = os.pipe()
        os.set_blocking(self.wake_r, False)
        self._closed = False

    def close(self) -> None:
        with self.lock:
            if self._closed:
                return
            self._closed = True
        for fd in (self.wake_r, self.wake_w):
            with contextlib.suppress(OSError):
                os.close(fd)

    def _clear_pending(self, done: threading.Event) -> None:
        if self.pending is not None and self.pending[1] is done:
            self.pending = None

    def submit_ctl(self, op: str, timeout: float = 2.5) -> dict[str, object]:
        # Queue status behind any timed-out transition still running in the
        # listener thread. A cached snapshot could falsely attest closure.
        done = threading.Event()
        result: dict[str, object] = {}
        with self.lock:
            if self._closed:
                return {"ok": False, "error": "closed"}
            if op in ("idle_barrier", "hold_barrier") and self.in_flight:
                return {"ok": False, "error": "busy"}
            if self.pending is not None:
                return {"ok": False, "error": "ctl_busy"}
            self.pending = (op, done, result)
            os.write(self.wake_w, b"1")
        if not done.wait(timeout):
            with self.lock:
                self._clear_pending(done)
            return {"ok": False, "error": "timeout"}
        return result


def _handle_ctl_conn(conn: socket.socket, state: _BridgeState) -> None:
    cred = conn.getsockopt(socket.SOL_SOCKET, _SO_PEERCRED, struct.calcsize("3i"))
    _, peer_uid, _ = struct.unpack("3i", cred)
    if peer_uid != REQUIRED_CTL_UID:
        _write_all_with_deadline(conn, b'{"ok":false,"error":"unauthorized"}\n', timeout=3.0)
        return
    raw = _read_line_with_deadline(conn, max_bytes=4096, timeout=3.0)
    reply: dict[str, object]
    try:
        if not raw or len(raw) > 4096 or not raw.endswith(b"\n"):
            raise ValueError("bad control request")
        parsed: object = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("invalid control keys")
        ctl_req = cast(dict[str, object], parsed)
        if set(ctl_req) != {"ctl"}:
            raise ValueError("invalid control keys")
        op = ctl_req["ctl"]
        if not isinstance(op, str) or op not in _CTL_OPS:
            raise ValueError("unsupported control op")
        reply = state.submit_ctl(op)
    except Exception as exc:
        reply = {"ok": False, "error": type(exc).__name__}
    _write_all_with_deadline(conn, json.dumps(reply).encode("utf-8") + b"\n", timeout=3.0)


def _serve_ctl(
    state: _BridgeState,
    ready: threading.Event,
    *,
    stop: threading.Event | None = None,
) -> None:
    if CTL_DIR.is_symlink():
        raise RuntimeError("hibernation control directory must not be a symlink")
    CTL_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(CTL_DIR, 0o700)
    with contextlib.suppress(FileNotFoundError):
        CTL_SOCK.unlink()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as srv:
        srv.bind(str(CTL_SOCK))
        os.chmod(CTL_SOCK, 0o600)
        srv.listen(4)
        if stop is not None:
            srv.settimeout(0.2)
        ready.set()
        while stop is None or not stop.is_set():
            try:
                conn, _ = srv.accept()
            except TimeoutError:
                continue
            with conn, contextlib.suppress(OSError, TimeoutError):
                _handle_ctl_conn(conn, state)


def _apply_ctl_op(
    op: str,
    state: _BridgeState,
    server: socket.socket | None,
    open_listener: Callable[[], socket.socket],
) -> tuple[socket.socket | None, dict[str, object]]:
    try:
        if op == "status":
            with state.lock:
                return server, {
                    "ok": True,
                    "held_closed": state.held_closed,
                    "listener_open": server is not None,
                    "fresh_bridge": state.fresh_bridge,
                    "in_flight": state.in_flight,
                }
        if op == "idle_barrier":
            # Keep port 5000 bound throughout idle_barrier so uid 1000 can never
            # race to claim the port during a close/reopen window. Single-threaded
            # dispatch guarantees zero commands are in flight here.
            with state.lock:
                if state.in_flight:
                    return server, {"ok": False, "error": "busy"}
                if server is None or state.held_closed:
                    return server, {"ok": False, "error": "not_active"}
            return server, {"ok": True, "drained": True, "bridge_closed": True}
        if op == "hold_barrier":
            with state.lock:
                if state.in_flight:
                    return server, {"ok": False, "error": "busy"}
                if server is None and state.held_closed:
                    return server, {"ok": False, "error": "not_active"}
                if server is None:
                    # Self-heal any unexpected (server=None, held_closed=False) state.
                    state.held_closed = True
                    state.fresh_bridge = False
                    return None, {"ok": True, "drained": True, "bridge_closed": True}
            try:
                server.close()
            finally:
                server = None
                with state.lock:
                    state.held_closed = True
                    state.fresh_bridge = False
            return server, {"ok": True, "drained": True, "bridge_closed": True}
        if op == "rebind":
            with state.lock:
                if server is not None or not state.held_closed:
                    return server, {"ok": False, "error": "old_not_closed"}
            new_server = open_listener()
            server = new_server
            with state.lock:
                state.held_closed = False
                state.fresh_bridge = True
            return server, {"ok": True, "old_closed": True, "fresh_bridge": True}
        return server, {"ok": False, "error": "unknown_op"}
    except Exception as exc:
        with state.lock:
            if server is None:
                state.held_closed = True
        return server, {"ok": False, "error": type(exc).__name__}


def handle(raw: bytes, env: dict[str, str], state: _BridgeState | None = None) -> dict[str, object]:
    if len(raw) > MAX_REQUEST or not raw.endswith(b"\n"):
        raise ValueError("oversized or truncated request")
    parsed: object = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("expected a JSON object")
    request = cast(dict[str, object], parsed)
    action = request.get("action")
    if action == "bridge_probe":
        if set(request) != {"action", "nonce"}:
            raise ValueError("invalid bridge_probe request")
        nonce = request["nonce"]
        if not isinstance(nonce, str) or not NONCE_RE.fullmatch(nonce):
            raise ValueError("invalid bridge_probe nonce")
        fresh = False
        if state is not None:
            with state.lock:
                fresh = state.fresh_bridge and not state.held_closed
        return {
            "ok": True,
            "nonce": nonce,
            "fresh_bridge": fresh,
            "guest_uid": 1000,
        }
    if action == "reseed_crng":
        return reseed(str(request["seed_hex"]), str(request["nonce"]))
    cmd, cwd, timeout = request["cmd"], request.get("cwd", "/work"), request.get("timeout", 120)
    if not isinstance(cmd, str) or not isinstance(cwd, str):
        raise ValueError("invalid command request")
    # The range test also rejects NaN, infinity and integers too large for a float.
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, int | float)
        or not 0 < timeout <= MAX_TIMEOUT
    ):
        raise ValueError("invalid timeout")
    return run_command(cmd, cwd, timeout, env)


def respond(
    raw: bytes, env: dict[str, str], state: _BridgeState | None = None
) -> dict[str, object]:
    """Answer one request. A bad one must never stop the server."""
    try:
        return handle(raw, env, state)
    except (OSError, ValueError, KeyError, RecursionError, subprocess.SubprocessError) as exc:
        # Not a valid command reply, so the host reports a transport error.
        return {"error": f"{type(exc).__name__}: {exc}"}


def _serve_loop(
    env: dict[str, str],
    state: _BridgeState,
    open_listener: Callable[[], socket.socket],
    *,
    stop: threading.Event | None = None,
) -> None:
    server: socket.socket | None = open_listener()
    try:
        while stop is None or not stop.is_set():
            watch: list[int | socket.socket] = [state.wake_r]
            if server is not None:
                watch.append(server)
            timeout = 0.2 if stop is not None else None
            readable, _, _ = select.select(watch, [], [], timeout)
            if state.wake_r in readable:
                with contextlib.suppress(BlockingIOError):
                    while os.read(state.wake_r, 64):
                        pass
                with state.lock:
                    req = state.pending
                    state.pending = None
                if req is not None:
                    op, done, result = req
                    try:
                        server, outcome = _apply_ctl_op(op, state, server, open_listener)
                        result.update(outcome)
                    finally:
                        done.set()
                continue

            if server is not None and server in readable:
                conn, _ = server.accept()
                with conn, contextlib.suppress(OSError, TimeoutError):
                    with state.lock:
                        state.in_flight = True
                    try:
                        raw = _read_line_with_deadline(conn, max_bytes=MAX_REQUEST, timeout=10.0)
                        reply = respond(raw, env, state)
                        payload = json.dumps(reply).encode("utf-8") + b"\n"
                        _write_all_with_deadline(conn, payload, timeout=30.0)
                    finally:
                        with state.lock:
                            state.in_flight = False
    finally:
        if server is not None:
            server.close()


def main() -> None:
    env = guest_env()
    state = _BridgeState()
    try:
        ctl_ready = threading.Event()
        ctl_thread = threading.Thread(
            target=_serve_ctl, args=(state, ctl_ready), name="hibernation-ctl", daemon=True
        )
        ctl_thread.start()
        if not ctl_ready.wait(2.0):
            raise RuntimeError("hibernation control socket failed to bind")
        _serve_loop(env, state, _open_vsock_listener)
    finally:
        state.close()


if __name__ == "__main__":
    main()
