#!/usr/bin/env python3
"""Guest command server: one JSON request and one JSON reply per connection.

It speaks the protocol of ``FirecrackerInteractiveSession`` in
``src/swarmlab/sandbox/firecracker.py``. It runs as root only so it can drop each
command to uid 1000 and reseed the kernel random generator after a restore.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import signal
import socket
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from typing import BinaryIO, cast

PORT = 5000
MAX_REQUEST = 65536
# Two streams at six JSON bytes per character stay under the host's 8 MiB reply cap.
MAX_STREAM = 640 * 1024
# The longest command the worker daemon accepts is 1800 seconds.
MAX_TIMEOUT = 3600
# Same text as TRUNCATION_MARKER in src/swarmlab/sandbox/protocol.py.
TRUNCATION_MARKER = "swarm-vsock-agent: output truncated"
ENV_FILE = Path("/etc/swarmlab-guest.env")
DROP = ("setpriv", "--reuid=1000", "--regid=1000", "--init-groups", "--no-new-privs")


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


def run_command(
    cmd: str, cwd: str, timeout: float, env: dict[str, str], drop: tuple[str, ...] = DROP
) -> dict[str, object]:
    start = time.monotonic()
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
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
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
    }


def reseed(seed_hex: str, nonce: str) -> dict[str, object]:
    if not re.fullmatch(r"[0-9a-f]{128}", seed_hex) or not re.fullmatch(r"[0-9a-f]{32}", nonce):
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


def handle(raw: bytes, env: dict[str, str]) -> dict[str, object]:
    if len(raw) > MAX_REQUEST or not raw.endswith(b"\n"):
        raise ValueError("oversized or truncated request")
    parsed: object = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("expected a JSON object")
    request = cast(dict[str, object], parsed)
    if request.get("action") == "reseed_crng":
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


def respond(raw: bytes, env: dict[str, str]) -> dict[str, object]:
    """Answer one request. A bad one must never stop the server."""
    try:
        return handle(raw, env)
    except (OSError, ValueError, KeyError, RecursionError, subprocess.SubprocessError) as exc:
        # Not a valid command reply, so the host reports a transport error.
        return {"error": f"{type(exc).__name__}: {exc}"}


def main() -> None:
    env = guest_env()
    with socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM) as server:
        server.bind((socket.VMADDR_CID_ANY, PORT))
        server.listen(8)
        while True:
            conn, _ = server.accept()
            with conn, contextlib.suppress(OSError):
                conn.settimeout(10)
                with conn.makefile("rb") as stream:
                    raw = stream.readline(MAX_REQUEST + 1)
                reply = respond(raw, env)
                conn.settimeout(30)
                conn.sendall(json.dumps(reply).encode() + b"\n")


if __name__ == "__main__":
    main()
