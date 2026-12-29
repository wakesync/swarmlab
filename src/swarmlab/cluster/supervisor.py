"""Local trusted single-process verifier, not systemd/cgroup containment.

Only the operator supplies argv. The verifier receives a normalized request on
stdin and must not fork. Unconfirmed process death blocks supervisor restart.
Mask sleep.target on production hosts: BOOTTIME counts suspend but the watchdog
cannot run while suspended. Use a private directory
and the same UID for the supervisor and journal writer in this local profile.
"""

import ctypes
import errno
import fcntl
import hmac
import json
import os
import secrets
import signal
import socket
import socketserver
import sqlite3
import stat
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any

from swarmlab.contracts.ticket import digest, request_digest, require
from swarmlab.core import ticket_issuer_outbox as protocol

from .redemption import DOMAIN, packed, sha

Data = dict[str, Any]
Position = tuple[int, str]


_SETPRIV_PATHS = ("/usr/bin/setpriv", "/bin/setpriv")


@cache
def _resolve_setpriv() -> str:
    # Never search the supervisor's inherited PATH, even for the capability probe.
    seen: set[str] = set()
    for candidate in _SETPRIV_PATHS if sys.platform == "linux" else ():
        try:
            path = os.path.realpath(candidate, strict=True)
            if path not in _SETPRIV_PATHS or path in seen:
                continue
            seen.add(path)
            info = os.stat(path)
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_uid != 0
                or info.st_mode & (stat.S_IWGRP | stat.S_IWOTH)
                or not os.access(path, os.X_OK)
            ):
                continue
            probe = subprocess.run(
                [path, "--pdeathsig", "KILL", "--", "/bin/true"],
                env={},
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=3,
            )
            if probe.returncode == 0:
                return path
        except (OSError, subprocess.TimeoutExpired):
            continue
    raise FileNotFoundError("supervisor requires trusted util-linux setpriv with --pdeathsig")


def bt() -> int:
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME) // 1_000_000


def mac(key: bytes, data: Data) -> str:
    return hmac.digest(key, packed(data), "sha256").hex()


def identity(pid: int) -> str | None:
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()
    except FileNotFoundError:
        return None
    return None if fields[0] == "Z" else fields[19]


def teardown(pid: int, ticks: str):
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.pidfd_open(pid, 0)
    if fd < 0:
        if ctypes.get_errno() == errno.ESRCH:
            return
        raise OSError(ctypes.get_errno(), "pidfd_open")
    try:
        if identity(pid) == ticks:
            if libc.pidfd_send_signal(fd, signal.SIGKILL, None, 0):
                if ctypes.get_errno() == errno.ESRCH:
                    return
                raise OSError(ctypes.get_errno(), "pidfd_send_signal")
            for _ in range(100):
                if identity(pid) != ticks:
                    return
                time.sleep(0.01)
            raise RuntimeError("unconfirmed teardown")
    finally:
        os.close(fd)


class SupervisorServer(socketserver.UnixStreamServer):
    def __init__(
        self,
        path: Path,
        db: Path,
        inc: str,
        key: bytes,
        argv: tuple[str, ...],
        enforcement_lead_s: float = 2,
        *,
        allow_unverified_host_for_tests: bool = False,
    ):
        if not allow_unverified_host_for_tests:
            power = Path("/sys/power/state")
            if power.exists() and power.read_text().strip():
                require(Path("/etc/systemd/system/sleep.target").resolve() == Path("/dev/null"))
        self.lead = int(enforcement_lead_s * 1000)
        require(self.lead > 0 and len(key) >= 32 and argv)
        # An ignored or handled SIGCHLD lets a child be reaped behind the watcher's back.
        require(signal.getsignal(signal.SIGCHLD) == signal.SIG_DFL)
        self.setpriv = _resolve_setpriv()
        self.key, self.argv = key, argv
        self.lock = threading.RLock()
        self.lease = db.open("a+b")
        fcntl.flock(self.lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.db = sqlite3.connect(db, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.sql = self.db.execute
        require(self.sql("PRAGMA journal_mode=WAL").fetchone()[0] == "wal")
        self.sql("PRAGMA synchronous=FULL")
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS children(exec PRIMARY KEY,pid,ticks,boot);
        CREATE TABLE IF NOT EXISTS sup_meta(sup_boot,fence,ready,cp_lsn,cp_chain,inc);
        CREATE TABLE IF NOT EXISTS creates(exec PRIMARY KEY,ticket_id UNIQUE,epoch,
            launch_digest,state,fate,deadline_bt_ms,kill_bt_ms,started_bt_ms,stopped_bt_ms,
            overrun_ms,code);
        """)
        boot = secrets.token_hex(16)
        with self.db:
            if not self.sql("SELECT 1 FROM sup_meta").fetchone():
                self.sql(
                    "INSERT INTO sup_meta VALUES(?,0,0,0,?,?)",
                    (boot, sha(DOMAIN + inc.encode()), inc),
                )
            require(self.meta()["inc"] == inc)
            self.sql("UPDATE sup_meta SET sup_boot=?, ready=0", (boot,))
            self.sql(
                "UPDATE creates SET state='failed',fate='never_started' WHERE state='intent_recorded'"
            )
        self.host_boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        with self.db:
            for row in self.sql("SELECT * FROM creates WHERE state='running'").fetchall():
                child = self.sql("SELECT * FROM children WHERE exec=?", (row["exec"],)).fetchone()
                require(child is not None)
                if protocol.needs_teardown(
                    row["state"], child["boot"] == self.host_boot, bool(child["ticks"])
                ):
                    teardown(child["pid"], child["ticks"])
            self.sql(
                "UPDATE creates SET state='gone',fate='ambiguous_maybe_ran' "
                "WHERE state IN ('spawn_armed','running')"
            )
        self.active: dict[str, subprocess.Popen[bytes]] = {}
        self.path = path
        path.unlink(missing_ok=True)
        super().__init__(str(path), Handler)
        path.chmod(0o600)
        with self.db:
            self.sql("UPDATE sup_meta SET ready=1")

    def meta(self) -> Data:
        return dict(self.sql("SELECT * FROM sup_meta").fetchone())

    def dispatch(self, q: Data) -> Data:
        with self.lock:
            m = self.meta()
            op = q["op"]
            cp = [m["cp_lsn"], m["cp_chain"]]
            if op == "STATUS":
                return dict(m, cp=cp)
            epoch = q["epoch"]
            head: list[Any] = q["head"]
            require(type(q["anchor"]) is list and type(head) is list)
            verdict = protocol.supervise(
                op,
                m["ready"],
                q["boot"] == m["sup_boot"],
                epoch,
                m["fence"],
                tuple(q["anchor"]),
                (cp[0], cp[1]),
                tuple(head),
            )
            if verdict == "stale":
                return dict(error="STALE_ANCHOR", cp=cp)
            require(verdict == "apply")
            x = q.get("exec", "")
            with self.db:
                if head != cp or epoch != m["fence"]:
                    self.sql("UPDATE sup_meta SET fence=?,cp_lsn=?,cp_chain=?", (epoch, *head))
                if op == "CREATE":
                    r = q["request"]
                    launch = dict(
                        epoch=epoch,
                        exec=x,
                        ticket=r["ticket"],
                        manifest=r["manifest"],
                        request=request_digest(r),
                    )
                    require(digest("launch", launch) == q["launch_digest"])
                    recorded = self.sql(
                        "SELECT 1 FROM creates WHERE exec=? OR ticket_id=?", (x, r["ticket"])
                    ).fetchone()
                    require(
                        protocol.may_create(
                            bool(recorded), bool(self.active), q["commit_pos"][0], head[0]
                        )
                    )
                    deadline = q["deadline"]
                    self.sql(
                        "INSERT INTO creates VALUES(?,?,?,?,'intent_recorded',NULL,?,?,NULL,NULL,0,NULL)",
                        (x, r["ticket"], epoch, q["launch_digest"], deadline, deadline - self.lead),
                    )
            if op == "FENCE":
                inventory = [dict(row) for row in self.sql("SELECT * FROM creates")]
                return dict(
                    op="FENCE_ACK", epoch=epoch, boot=q["boot"], cp=head, inventory=inventory
                )
            if op == "CHECKPOINT":
                return dict(cp=head)
            if op == "CREATE":
                self.spawn(q)
            elif op == "STOP" and x in self.active:
                self.active[x].kill()
            elif op == "ADOPT":
                with self.db:
                    self.sql("UPDATE creates SET epoch=? WHERE exec=?", (epoch, x))
            else:
                require(op in ("WAIT", "STOP"))
            return dict(self.sql("SELECT * FROM creates WHERE exec=?", (x,)).fetchone())

    def _launcher(self, parent_pid: int) -> tuple[str, ...]:
        # Check for reparenting after arming PDEATHSIG, before exec.
        return (
            self.setpriv,
            "--pdeathsig",
            "KILL",
            "--",
            "/bin/sh",
            "-c",
            'test "$PPID" = "$0" || exit 127; exec "$@"',
            str(parent_pid),
        )

    def spawn(self, q: Data):
        x, kill = q["exec"], q["deadline"] - self.lead
        if not protocol.may_spawn(bt(), kill):
            with self.db:
                self.sql(
                    "UPDATE creates SET state='failed',fate='never_started' WHERE exec=?", (x,)
                )
            return
        with self.db:
            self.sql("UPDATE creates SET state='spawn_armed' WHERE exec=?", (x,))
        # Linux binds PDEATHSIG to the spawning thread: keep dispatch on the
        # long-lived serve_forever thread.
        launcher = self._launcher(os.getpid())

        start = bt()
        try:
            require(protocol.may_spawn(start, kill))
            p = subprocess.Popen(
                launcher + self.argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env={},
                start_new_session=True,
            )
        except (OSError, ValueError):
            with self.db:
                self.sql(
                    "UPDATE creates SET state='failed',fate='never_started' WHERE exec=?", (x,)
                )
            return
        self.active[x] = p

        def watch():
            timeout = False
            data = packed(q["request"])
            while True:
                remaining = kill - bt()
                if remaining <= 0:
                    timeout = True
                    p.kill()
                    p.wait()
                    break
                try:
                    p.communicate(data, timeout=min(0.1, remaining / 1000))
                    break
                except subprocess.TimeoutExpired:
                    data = None
            end = bt()
            over = max(0, end - q["deadline"])
            fate = protocol.child_fate(timeout, over, p.returncode)
            with self.lock, self.db:
                self.sql(
                    "UPDATE creates SET state='exited',fate=?,stopped_bt_ms=?,overrun_ms=?,code=? WHERE exec=?",
                    (fate, end, over, p.returncode, x),
                )
                del self.active[x]

        # Only watch() reaps p (SIGCHLD is default). Until it starts, even an exited child still
        # owns p.pid (as a zombie, recorded as no ticks), so these are never a reused PID's ticks.
        try:
            ticks = identity(p.pid)
        finally:
            threading.Thread(target=watch, daemon=True).start()
        with self.db:
            self.sql("INSERT INTO children VALUES(?,?,?,?)", (x, p.pid, ticks, self.host_boot))
            self.sql("UPDATE creates SET state='running',started_bt_ms=? WHERE exec=?", (start, x))

    def server_close(self):
        super().server_close()
        with self.lock:
            require(not self.active)
            self.db.close()
            self.lease.close()
            self.path.unlink(missing_ok=True)


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        server = self.server
        assert isinstance(server, SupervisorServer)
        sock: socket.socket = self.request
        sock.settimeout(5)
        creds = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
        require(struct.unpack("3i", creds)[1] == os.getuid())
        q = json.loads(self.rfile.readline(65536))
        require(hmac.compare_digest(q.pop("mac"), mac(server.key, q)))
        try:
            reply = server.dispatch(q)
        except (ValueError, sqlite3.Error, KeyError, TypeError):
            reply = {"error": "refused"}
        reply["challenge"] = q["challenge"]
        reply["mac"] = mac(server.key, reply)
        self.wfile.write(packed(reply) + b"\n")


class SupervisorClient:
    def __init__(self, path: Path, key: bytes):
        self.path, self.key = path, key
        status = self.rpc(op="STATUS")
        require(status["ready"])
        self.boot, self.floor = status["sup_boot"], status["fence"]
        self.cp: Position = (status["cp"][0], status["cp"][1])
        self.inventory: list[Data] = []
        self.prefix: Callable[[Position], None]
        self.current: Callable[[], Position]

    def rpc(self, **q: Any) -> Data:
        q["challenge"] = secrets.token_hex(16)
        q["mac"] = mac(self.key, q)
        with socket.socket(socket.AF_UNIX) as sock:
            sock.settimeout(10)
            sock.connect(str(self.path))
            sock.sendall(packed(q) + b"\n")
            with sock.makefile("rb") as stream:
                reply = json.loads(stream.readline())
        require(hmac.compare_digest(reply.pop("mac"), mac(self.key, reply)))
        require(reply["challenge"] == q["challenge"])
        return reply

    def call(self, op: str, epoch: int, head: Position, **kw: Any) -> Data:
        # Match the issuer channel: one attempt and at most three stale-anchor retries.
        for _ in range(4):
            self.prefix(self.cp)
            if head[0] < self.cp[0]:
                head = self.current()
            reply = self.rpc(op=op, epoch=epoch, head=head, anchor=self.cp, boot=self.boot, **kw)
            if reply.get("error") != "STALE_ANCHOR":
                require("error" not in reply)
                self.cp = head
                return reply
            self.cp = (reply["cp"][0], reply["cp"][1])
        raise ValueError("supervisor stale-anchor retry limit exceeded")

    def checkpoint(self, epoch: int, head: Position) -> bool:
        self.prefix(head)
        ack = self.call("CHECKPOINT", epoch, head)
        return ack["cp"] == list(self.cp) and self.cp[0] >= head[0]

    def fence(self, epoch: int, head: Position) -> tuple[int, str]:
        ack = self.call("FENCE", epoch, head)
        require(ack["op"] == "FENCE_ACK" and ack["cp"] == list(self.cp))
        self.inventory = ack["inventory"]
        return ack["epoch"], ack["boot"]
