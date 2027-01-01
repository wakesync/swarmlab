#!/usr/bin/python3 -IS
"""Privileged Firecracker guest hibernation control helper (vsock port 5001).

Strictly separated from the command agent (port 5000). Has zero command
execution capability and zero subprocess imports. Speaks the exact nonce-bound
fail-closed barrier protocol expected by FirecrackerHibernationAdapter:
  - idle_barrier
  - hold_barrier
  - set_clock
  - barrier_clock
  - reseed_crng (RNDADDENTROPY + RNDRESEEDCRNG ioctls only, only while quiesced)
  - rebind
"""

from __future__ import annotations

import contextlib
import ctypes
import errno
import fcntl
import json
import os
import re
import resource
import signal
import socket
import stat
import struct
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal, cast

PORT = 5001
MAX_REQUEST = 65536
HOST_VSOCK_CID = getattr(socket, "VMADDR_CID_HOST", 2)
REQUEST_TIMEOUT = 5.0
CTL_EXCHANGE_TIMEOUT = 3.0
CTL_DIR = Path("/run/swarm-hibernation")
CTL_SOCK = CTL_DIR / "agent-ctl.sock"
READY_FILE = CTL_DIR / "helper.ready"
WORK_DIR = Path("/work")
PROC_DIR = Path("/proc")
REQUIRED_CTL_UID = 0

NONCE_RE = re.compile(r"^[0-9a-f]{32}\Z")
SEED_HEX_RE = re.compile(r"^[0-9a-f]{128}\Z")
_RNDADDENTROPY = 0x40085203
_RNDRESEEDCRNG = 0x5207
_SO_PEERCRED = getattr(socket, "SO_PEERCRED", 17)
_PR_SET_DUMPABLE = 4
_ATOMIC_PROBE_TIMEOUT = 2.0
_MIN_UNIX_MS = 1_000_000_000_000
_MAX_UNIX_MS = 4_102_444_800_000

HelperState = Literal["open", "held_closed", "uncertain"]
PeerValidator = Callable[[socket.socket, object], bool]


def _load_libc() -> ctypes.CDLL | None:
    try:
        return ctypes.CDLL("libc.so.6", use_errno=True)
    except OSError:
        return None


_LIBC: ctypes.CDLL | None = _load_libc()
_SYNCFS = getattr(_LIBC, "syncfs", None) if _LIBC is not None else None
if _SYNCFS is not None:
    _SYNCFS.argtypes = [ctypes.c_int]
    _SYNCFS.restype = ctypes.c_int
_PRCTL = getattr(_LIBC, "prctl", None) if _LIBC is not None else None
if _PRCTL is not None:
    _PRCTL.argtypes = [
        ctypes.c_int,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_ulong,
    ]
    _PRCTL.restype = ctypes.c_int


def _reject_constant(token: str) -> object:
    raise ValueError(f"non-standard JSON constant: {token}")


def _unique_object_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _parse_json_object(raw: bytes, *, max_bytes: int) -> dict[str, object]:
    if not raw or len(raw) > max_bytes or not raw.endswith(b"\n"):
        raise ValueError("oversized or truncated request")
    parsed: object = json.loads(
        raw.decode("utf-8"),
        parse_constant=_reject_constant,
        object_pairs_hook=_unique_object_pairs,
    )
    if not isinstance(parsed, dict):
        raise ValueError("expected JSON object")
    return cast(dict[str, object], parsed)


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


def _is_trusted_peer(conn: socket.socket, peer: object) -> bool:
    """Require AF_VSOCK peer CID == VMADDR_CID_HOST (2) on port 5001."""
    af_vsock = getattr(socket, "AF_VSOCK", -1)
    if af_vsock < 0 or conn.family != af_vsock:
        return False
    if not isinstance(peer, tuple):
        return False
    address = cast(tuple[object, ...], peer)
    if len(address) != 2:
        return False
    peer_cid = address[0]
    return type(peer_cid) is int and peer_cid == HOST_VSOCK_CID


def _scan_proc_uid_processes(target_uid: int, root: Path) -> bool:
    """Scan /proc/<pid>/status bytes for any UID field matching target_uid (fail-closed)."""
    try:
        entries = os.listdir(root)
    except OSError:
        return True
    seen_pid = False
    for name in entries:
        if not name.isascii() or not name.isdigit():
            continue
        status_path = root / name / "status"
        try:
            raw = status_path.read_bytes()
        except OSError as exc:
            if exc.errno in (errno.ENOENT, errno.ESRCH):
                continue
            return True
        seen_pid = True
        # Split strictly on LF (b"\n"); never use splitlines(), which splits on
        # CR/FF/VT/NEL that an attacker can embed via prctl(PR_SET_NAME).
        uid_lines = [line for line in raw.split(b"\n") if line.startswith(b"Uid:")]
        if len(uid_lines) != 1:
            return True
        uid_line = uid_lines[0]
        if not uid_line.startswith((b"Uid:\t", b"Uid: ")):
            return True
        parts = uid_line[4:].split()
        if len(parts) != 4:
            return True
        for part in parts:
            if not part.isascii() or not part.isdigit():
                return True
            try:
                if int(part) == target_uid:
                    return True
            except ValueError:
                return True
    return not seen_pid


def _rlimit_nproc_probe_child(target_uid: int) -> int:
    """Check the Linux real-UID task counter, not a snapshot of PID names.

    kill(-1, 0) can return success even if every candidate denied permission
    (kernel/signal.c: kill_something_info counts EPERM candidates too).
    Instead allow exactly this probe and one child. Linux charges a new task
    before it can run and releases it on teardown, so a fork-and-exit chain
    always occupies at least one additional slot. Any fork failure means busy.
    """
    resource.setrlimit(resource.RLIMIT_NPROC, (2, 2))
    if os.geteuid() == 0:
        os.setgroups([])
        os.setresgid(target_uid, target_uid, target_uid)
        os.setresuid(target_uid, target_uid, target_uid)
    if target_uid <= 0 or os.getresuid() != (target_uid,) * 3:
        return 2
    if _PRCTL is None or _PRCTL(_PR_SET_DUMPABLE, 0, 0, 0, 0) != 0:
        return 2
    # CAP_SYS_ADMIN and CAP_SYS_RESOURCE would bypass RLIMIT_NPROC.
    if b"CapEff:\t0000000000000000" not in Path("/proc/self/status").read_bytes().split(b"\n"):
        return 2
    try:
        pid = os.fork()
    except BlockingIOError:
        return 1
    if pid == 0:
        os._exit(0)
    return 0 if os.waitpid(pid, 0) == (pid, 0) else 2


def _atomic_probe_uid_processes(target_uid: int, *, timeout: float = _ATOMIC_PROBE_TIMEOUT) -> bool:
    """Only a clean exit from the isolated, privilege-dropped probe means idle."""
    deadline = time.monotonic() + timeout
    pid = os.fork()
    if pid == 0:
        code = 2
        try:
            code = _rlimit_nproc_probe_child(target_uid)
        finally:
            os._exit(code)
    while time.monotonic() < deadline:
        waited, status = os.waitpid(pid, os.WNOHANG)
        if waited:
            return waited != pid or status != 0
        time.sleep(0.002)
    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, signal.SIGKILL)
    os.waitpid(pid, 0)
    return True


def _has_uid_processes(target_uid: int = 1000, *, proc_dir: Path | None = None) -> bool:
    """Check all four UID fields, then confirm a negative live scan in the kernel."""
    if _scan_proc_uid_processes(target_uid, PROC_DIR if proc_dir is None else proc_dir):
        return True
    if proc_dir is not None:
        return False
    if os.geteuid() != 0:
        return True
    try:
        return _atomic_probe_uid_processes(target_uid) is not False
    except OSError:
        return True


def _sync_filesystems() -> None:
    """Flush all dirty buffers and metadata to virtio-blk devices."""
    os.sync()
    if WORK_DIR.is_dir():
        fd = os.open(str(WORK_DIR), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            if _SYNCFS is not None and _SYNCFS(fd) != 0:
                raise OSError(ctypes.get_errno(), "syncfs failed")
            os.fsync(fd)
        finally:
            os.close(fd)
    os.sync()


def _reseed_crng_ioctl(seed: bytes) -> None:
    """Inject entropy and force immediate kernel CRNG reseed via privileged ioctls."""
    if len(seed) != 64:
        raise ValueError("CRNG seed must be 64 bytes")
    fd = os.open("/dev/urandom", os.O_WRONLY)
    try:
        fcntl.ioctl(fd, _RNDADDENTROPY, struct.pack("ii", len(seed) * 8, len(seed)) + seed)
        fcntl.ioctl(fd, _RNDRESEEDCRNG, 0)
    finally:
        os.close(fd)


def _check_ctl_socket() -> None:
    dir_st = CTL_DIR.lstat()
    if (
        not stat.S_ISDIR(dir_st.st_mode)
        or dir_st.st_uid != REQUIRED_CTL_UID
        or (dir_st.st_mode & 0o077) != 0
    ):
        raise PermissionError("untrusted control directory")
    sock_st = CTL_SOCK.lstat()
    if (
        not stat.S_ISSOCK(sock_st.st_mode)
        or sock_st.st_uid != REQUIRED_CTL_UID
        or (sock_st.st_mode & 0o077) != 0
    ):
        raise PermissionError("untrusted control socket")


def _ctl_exchange(op: str, timeout: float = CTL_EXCHANGE_TIMEOUT) -> dict[str, object]:
    _check_ctl_socket()
    deadline = time.monotonic() + timeout
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("control exchange deadline exceeded")
        sock.settimeout(remaining)
        sock.connect(str(CTL_SOCK))
        cred = sock.getsockopt(socket.SOL_SOCKET, _SO_PEERCRED, struct.calcsize("3i"))
        _, peer_uid, _ = struct.unpack("3i", cred)
        if peer_uid != REQUIRED_CTL_UID:
            raise PermissionError("untrusted agent control peer")
        payload = (json.dumps({"ctl": op}) + "\n").encode("utf-8")
        _write_all_with_deadline(sock, payload, timeout=max(0.0, deadline - time.monotonic()))
        raw = _read_line_with_deadline(
            sock, max_bytes=4096, timeout=max(0.0, deadline - time.monotonic())
        )
        if not raw or len(raw) > 4096 or not raw.endswith(b"\n"):
            raise RuntimeError("truncated agent control reply")
        parsed = _parse_json_object(raw, max_bytes=4096)
        if parsed.get("ok") is not True:
            raise RuntimeError(f"agent control rejected {op}")
        return parsed


class HibernationHelper:
    """Single-threaded fail-closed barrier state machine on vsock port 5001."""

    def __init__(self) -> None:
        self._state: HelperState = "open"
        self._rebind_pending = False

    @property
    def state(self) -> HelperState:
        return self._state

    @property
    def held_closed(self) -> bool:
        return self._state == "held_closed"

    def _query_agent_status(self) -> tuple[bool, bool, bool, bool]:
        status = _ctl_exchange("status")
        listener_open = status.get("listener_open")
        held_closed = status.get("held_closed")
        fresh_bridge = status.get("fresh_bridge")
        in_flight = status.get("in_flight")
        if (
            type(listener_open) is not bool
            or type(held_closed) is not bool
            or type(fresh_bridge) is not bool
            or type(in_flight) is not bool
        ):
            raise RuntimeError("invalid agent status reply")
        return listener_open, held_closed, fresh_bridge, in_flight

    def handle(self, raw: bytes) -> dict[str, object]:
        req = _parse_json_object(raw, max_bytes=MAX_REQUEST)
        action = req.get("action")
        nonce = req.get("nonce")
        if (
            not isinstance(action, str)
            or not isinstance(nonce, str)
            or not NONCE_RE.fullmatch(nonce)
        ):
            raise ValueError("invalid action or nonce")

        if action == "idle_barrier":
            if set(req) != {"action", "nonce"}:
                raise ValueError("unexpected keys for idle_barrier")
            if self._state == "held_closed":
                raise RuntimeError("bridge already held closed")
            if _has_uid_processes(1000):
                raise RuntimeError("uid 1000 processes present")
            if self._state == "uncertain":
                listener_open, agent_held_closed, _, in_flight = self._query_agent_status()
                if agent_held_closed or not listener_open:
                    raise RuntimeError("bridge already held closed")
                if in_flight:
                    raise RuntimeError("agent busy")
            ctl = _ctl_exchange("idle_barrier")
            if ctl.get("drained") is not True or ctl.get("bridge_closed") is not True:
                raise RuntimeError("agent idle_barrier incomplete")
            if _has_uid_processes(1000):
                raise RuntimeError("uid 1000 processes present after drain")
            _sync_filesystems()
            self._state = "open"
            return {
                "ok": True,
                "nonce": nonce,
                "drained": True,
                "synced": True,
                "bridge_closed": True,
            }

        if action == "hold_barrier":
            if set(req) != {"action", "nonce"}:
                raise ValueError("unexpected keys for hold_barrier")
            if self._state == "held_closed":
                raise RuntimeError("bridge already held closed")
            if _has_uid_processes(1000):
                raise RuntimeError("uid 1000 processes present")
            was_uncertain = self._state == "uncertain"
            # Transition to uncertain before IPC so a timeout or lost ack never
            # misrepresents the listener state.
            self._state = "uncertain"
            self._rebind_pending = False
            already_closed = False
            if was_uncertain:
                listener_open, agent_held_closed, _, in_flight = self._query_agent_status()
                if in_flight:
                    raise RuntimeError("agent busy")
                if agent_held_closed and not listener_open:
                    already_closed = True
                elif not (listener_open and not agent_held_closed):
                    raise RuntimeError("inconsistent agent state")
            if not already_closed:
                ctl = _ctl_exchange("hold_barrier")
                if ctl.get("drained") is not True or ctl.get("bridge_closed") is not True:
                    raise RuntimeError("agent hold_barrier incomplete")
            if _has_uid_processes(1000):
                raise RuntimeError("uid 1000 processes present after hold")
            _sync_filesystems()
            self._state = "held_closed"
            return {
                "ok": True,
                "nonce": nonce,
                "drained": True,
                "synced": True,
                "bridge_closed": True,
            }

        if action == "set_clock":
            if set(req) != {"action", "nonce", "unix_ms"}:
                raise ValueError("unexpected keys for set_clock")
            if self._state != "held_closed":
                raise RuntimeError("set_clock requires held-closed barrier")
            unix_ms = req["unix_ms"]
            if type(unix_ms) is not int or not (_MIN_UNIX_MS <= unix_ms <= _MAX_UNIX_MS):
                raise ValueError("invalid unix_ms")
            time.clock_settime_ns(time.CLOCK_REALTIME, unix_ms * 1_000_000)
            return {"ok": True, "nonce": nonce, "privileged": True}

        if action == "barrier_clock":
            if set(req) != {"action", "nonce"}:
                raise ValueError("unexpected keys for barrier_clock")
            now_ms = time.clock_gettime_ns(time.CLOCK_REALTIME) // 1_000_000
            return {"ok": True, "nonce": nonce, "unix_ms": now_ms}

        if action == "reseed_crng":
            if set(req) != {"action", "nonce", "seed_hex"}:
                raise ValueError("unexpected keys for reseed_crng")
            if self._state != "held_closed":
                raise RuntimeError("reseed_crng requires application listener disabled")
            seed_hex = req["seed_hex"]
            if not isinstance(seed_hex, str) or not SEED_HEX_RE.fullmatch(seed_hex):
                raise ValueError("invalid seed_hex")
            _reseed_crng_ioctl(bytes.fromhex(seed_hex))
            return {
                "ok": True,
                "nonce": nonce,
                "privileged": True,
                "ioctl": "RNDADDENTROPY+RNDRESEEDCRNG",
            }

        if action == "rebind":
            if set(req) != {"action", "nonce"}:
                raise ValueError("unexpected keys for rebind")
            if self._state == "open":
                raise RuntimeError("rebind requires prior hold_barrier")
            was_uncertain = self._state == "uncertain"
            # Clear held_closed BEFORE issuing rebind so a dropped ack or
            # timeout can never leave reseed_crng or set_clock permitted while
            # port 5000 may already be open.
            self._state = "uncertain"
            if was_uncertain:
                listener_open, agent_held_closed, fresh_bridge, _ = self._query_agent_status()
                if listener_open and not agent_held_closed:
                    self._state = "open"
                    if self._rebind_pending and fresh_bridge:
                        return {
                            "ok": True,
                            "nonce": nonce,
                            "old_closed": True,
                            "fresh_bridge": True,
                        }
                    raise RuntimeError("rebind requires prior hold_barrier")
                if not (agent_held_closed and not listener_open):
                    raise RuntimeError("inconsistent agent state")
            self._rebind_pending = True
            ctl = _ctl_exchange("rebind")
            if ctl.get("old_closed") is not True or ctl.get("fresh_bridge") is not True:
                raise RuntimeError("agent rebind incomplete")
            self._state = "open"
            return {
                "ok": True,
                "nonce": nonce,
                "old_closed": True,
                "fresh_bridge": True,
            }

        raise ValueError(f"unsupported action: {action}")

    def respond(self, raw: bytes) -> dict[str, object]:
        try:
            return self.handle(raw)
        except Exception as exc:
            # Never echo request payload or seed material in error replies.
            return {"ok": False, "error": type(exc).__name__}


def _serve_connection(
    conn: socket.socket,
    peer: object,
    helper: HibernationHelper,
    *,
    peer_validator: PeerValidator = _is_trusted_peer,
    request_timeout: float = REQUEST_TIMEOUT,
) -> bool:
    """Handle one port-5001 connection with a shared monotonic socket I/O budget.

    Withholds the reply if the budget expires before write; helper.respond()
    enforces its own internal timeouts.
    """
    with conn, contextlib.suppress(OSError, TimeoutError):
        if not peer_validator(conn, peer):
            return False
        deadline = time.monotonic() + request_timeout
        raw = _read_line_with_deadline(
            conn, max_bytes=MAX_REQUEST, timeout=max(0.0, deadline - time.monotonic())
        )
        reply = helper.respond(raw)
        payload = json.dumps(reply).encode("utf-8") + b"\n"
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("request deadline exceeded before reply write")
        _write_all_with_deadline(conn, payload, timeout=remaining)
        return True
    return False


def _serve_loop(
    server: socket.socket,
    helper: HibernationHelper,
    *,
    peer_validator: PeerValidator = _is_trusted_peer,
    request_timeout: float = REQUEST_TIMEOUT,
    stop: threading.Event | None = None,
) -> None:
    if stop is not None:
        server.settimeout(0.1)
    while stop is None or not stop.is_set():
        try:
            conn, peer = server.accept()
        except TimeoutError:
            continue
        _serve_connection(
            conn,
            peer,
            helper,
            peer_validator=peer_validator,
            request_timeout=request_timeout,
        )


def main() -> None:
    if os.geteuid() != 0:
        raise SystemExit("swarm-hibernation-helper must run as root")
    os.umask(0o077)
    if CTL_DIR.is_symlink():
        raise SystemExit("swarm-hibernation-helper control directory must not be a symlink")
    CTL_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(CTL_DIR, 0o700)
    helper = HibernationHelper()
    with socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM) as server:
        with contextlib.suppress(OSError):
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((socket.VMADDR_CID_ANY, PORT))
        server.listen(8)
        READY_FILE.write_text("ready\n", encoding="utf-8")
        os.chmod(READY_FILE, 0o600)
        _serve_loop(server, helper)


if __name__ == "__main__":
    main()
