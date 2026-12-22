#!/usr/bin/env python3
"""Prove, from inside the guest, that ticket checks can run there offline.

Run it as the agent user. It prints one PASS or FAIL line per property and exits
nonzero if any fails.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path


def loopback() -> bool:
    with socket.create_server(("127.0.0.1", 0)) as server:

        def echo() -> None:
            conn, _ = server.accept()
            with conn:
                conn.sendall(conn.recv(16))

        thread = threading.Thread(target=echo, daemon=True)
        thread.start()
        host = ("localhost", server.getsockname()[1])
        with socket.create_connection(host, timeout=5) as client:
            client.sendall(b"ping")
            ok = client.recv(16) == b"ping"
        thread.join(5)
        return ok


def only_loopback() -> bool:
    # Tunnel templates such as sit0 exist in some kernels but are never up.
    up = [
        p.name
        for p in Path("/sys/class/net").iterdir()
        if (p / "flags").is_file() and int((p / "flags").read_text(), 16) & 1
    ]
    return up == ["lo"]


def no_egress() -> bool:
    try:
        socket.create_connection(("1.1.1.1", 443), timeout=3).close()
    except OSError:
        return True
    return False


def read_only_root() -> bool:
    return bool(os.statvfs("/").f_flag & os.ST_RDONLY)


def tool(*args: str) -> Callable[[], bool]:
    def run() -> bool:
        with tempfile.TemporaryDirectory() as cwd:
            Path(cwd, "test_ok.py").write_text("def test_ok() -> None:\n    assert True\n")
            done = subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=120)
        if done.returncode:
            print((done.stdout + done.stderr)[-500:])
        return done.returncode == 0

    return run


def main() -> int:
    py = "/opt/swarmlab-venv/bin/python"
    checks: tuple[tuple[str, Callable[[], bool]], ...] = (
        ("uid 1000", lambda: os.getuid() == 1000),
        ("python 3.12", lambda: sys.version_info[:2] == (3, 12)),
        ("read-only root", read_only_root),
        ("only lo is up", only_loopback),
        ("loopback", loopback),
        ("no egress", no_egress),
        ("pytest", tool(py, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_ok.py")),
        ("ruff", tool(py, "-m", "ruff", "check", "--no-cache", ".")),
        ("pyright", tool(py, "-m", "pyright", "--pythonpath", py, "test_ok.py")),
        ("locked imports", tool(py, "-c", "import cedarpy, hypothesis, pydantic, yaml")),
        ("quint", tool("quint", "--version")),
        ("git", tool("git", "--version")),
    )
    failed = False
    for name, check in checks:
        try:
            ok = check()
        except (OSError, subprocess.SubprocessError) as exc:
            print(type(exc).__name__, exc)
            ok = False
        print("PASS" if ok else "FAIL", name, flush=True)
        failed |= not ok
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
