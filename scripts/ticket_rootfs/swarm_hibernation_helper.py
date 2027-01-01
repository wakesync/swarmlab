#!/usr/bin/env python3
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
import fcntl
import json
import os
import re
import socket
import stat
import struct
import time
from pathlib import Path
from typing import cast

PORT = 5001
MAX_REQUEST = 65536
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
_MIN_UNIX_MS = 1_000_000_000_000
_MAX_UNIX_MS = 4_102_444_800_000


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


def _has_uid_processes(target_uid: int = 1000, *, proc_dir: Path | None = None) -> bool:
    """Return True if any live process in /proc carries target_uid."""
    root = PROC_DIR if proc_dir is None else proc_dir
    try:
        entries = os.listdir(root)
    except OSError:
        return True
    for name in entries:
        if not name.isdigit():
            continue
        try:
            status = (root / name / "status").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for line in status.splitlines():
            if line.startswith("Uid:"):
                parts = line.split()[1:]
                if len(parts) < 4:
                    return True
                for part in parts[:4]:
                    try:
                        if int(part) == target_uid:
                            return True
                    except ValueError:
                        return True
                break
    return False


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


def _ctl_exchange(op: str, timeout: float = 3.0) -> dict[str, object]:
    _check_ctl_socket()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        sock.connect(str(CTL_SOCK))
        cred = sock.getsockopt(socket.SOL_SOCKET, _SO_PEERCRED, struct.calcsize("3i"))
        _, peer_uid, _ = struct.unpack("3i", cred)
        if peer_uid != REQUIRED_CTL_UID:
            raise PermissionError("untrusted agent control peer")
        sock.sendall((json.dumps({"ctl": op}) + "\n").encode("utf-8"))
        with sock.makefile("rb") as stream:
            raw = stream.readline(4097)
        if not raw or len(raw) > 4096 or not raw.endswith(b"\n"):
            raise RuntimeError("truncated agent control reply")
        parsed = _parse_json_object(raw, max_bytes=4096)
        if parsed.get("ok") is not True:
            raise RuntimeError(f"agent control rejected {op}")
        return parsed


class HibernationHelper:
    """Single-threaded fail-closed barrier state machine on vsock port 5001."""

    def __init__(self) -> None:
        self._held_closed = False

    @property
    def held_closed(self) -> bool:
        return self._held_closed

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
            if self._held_closed:
                raise RuntimeError("bridge already held closed")
            if _has_uid_processes(1000):
                raise RuntimeError("uid 1000 processes present")
            ctl = _ctl_exchange("idle_barrier")
            if ctl.get("drained") is not True or ctl.get("bridge_closed") is not True:
                raise RuntimeError("agent idle_barrier incomplete")
            if _has_uid_processes(1000):
                raise RuntimeError("uid 1000 processes present after drain")
            _sync_filesystems()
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
            if self._held_closed:
                raise RuntimeError("bridge already held closed")
            if _has_uid_processes(1000):
                raise RuntimeError("uid 1000 processes present")
            ctl = _ctl_exchange("hold_barrier")
            if ctl.get("drained") is not True or ctl.get("bridge_closed") is not True:
                raise RuntimeError("agent hold_barrier incomplete")
            self._held_closed = True
            if _has_uid_processes(1000):
                raise RuntimeError("uid 1000 processes present after hold")
            _sync_filesystems()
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
            if not self._held_closed:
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
            if not self._held_closed:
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
            if not self._held_closed:
                raise RuntimeError("rebind requires prior hold_barrier")
            ctl = _ctl_exchange("rebind")
            if ctl.get("old_closed") is not True or ctl.get("fresh_bridge") is not True:
                raise RuntimeError("agent rebind incomplete")
            self._held_closed = False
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
        while True:
            conn, _ = server.accept()
            with conn, contextlib.suppress(OSError):
                conn.settimeout(5.0)
                with conn.makefile("rb") as stream:
                    raw = stream.readline(MAX_REQUEST + 1)
                reply = helper.respond(raw)
                conn.settimeout(5.0)
                conn.sendall(json.dumps(reply).encode("utf-8") + b"\n")


if __name__ == "__main__":
    main()
