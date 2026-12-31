import hashlib
import json
import os
import platform
import select
import shutil
import signal
import socket
import sqlite3
import ssl
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from http.client import HTTPMessage
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from swarmlab.cluster import supervisor
from swarmlab.cluster.supervisor import Data, SupervisorServer, identity, teardown
from swarmlab.cluster.worker_daemon import ClusterWorkerDaemon, main
from swarmlab.cluster.worker_ticket import TicketEnforcer, WorkerSocket
from swarmlab.contracts import ticket as t
from test_jobticket_codec import ed, load, seed

TOKEN = "a" * 40


def grant(p: Data):
    return t.encode(p, ed.sign(seed("ticket"), t.ticket_signed_bytes(p)))


def body(p: Data) -> Data:
    r = load("r1") | {"ticket": t.ticket_id(p)}
    digest = t.request_digest(r)
    del r["owner"]
    return dict(ticket=grant(p), request=r, request_digest=digest)


class Issuer(BaseHTTPRequestHandler):
    state: Data

    def respond(self, data: Data):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(data).encode() + self.state.get("suffix", b""))

    def do_GET(self):
        assert self.path == "/swarmlab/node/hw"
        default = dict(status="ok", pin_status="active", hw=self.state.get("hw"))
        self.respond(self.state.get("startup", default))

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.state["hw"] = data["head"]
        results: list[Data] = []
        for wire in data["objects"]:
            tag = wire[:4]
            obj, sig = t.decode(wire, tag)
            key = "receipt" if tag == "sur1" else "evidence"
            assert ed.verify(ed.public_key_from_seed(seed(key)), t.signed_bytes(tag, obj), sig)
            self.state[tag] = obj
            if tag == "sce1" and "expire" in self.state:
                self.state["now"] = self.state["expire"]
            results.append(dict(id=t.digest(tag, obj), status="stored"))
        if "answers" in data:
            self.state["answers"] = data["answers"]
        self.respond(
            dict(
                continuity="ok",
                hw=data["head"],
                fork_quarantined=self.state.get("fork", False),
                results=results,
                queries=self.state.get("queries", []),
            )
        )


@pytest.fixture
def rig(tmp_path: Path):
    Issuer.state = {}
    http = HTTPServer(("127.0.0.1", 0), Issuer)
    p = load("t1")
    c: Data = dict(
        socket=str(tmp_path / "sock"),
        journal=str(tmp_path / "worker.db"),
        hmac="aa" * 32,
        issuer_url=f"http://127.0.0.1:{http.server_port}",
        owner=p["sub"],
        audience=p["aud"],
        revisions=[list(p["work"][k] for k in ("repo", "commit", "workload"))],
        manifest=load("r1")["manifest"],
        ceilings=p["limits"],
        kid=p["kid"],
        public_key=ed.public_key_from_seed(seed("ticket")).hex(),
        start=0,
        cutoff=p["exp"],
        verify_until=p["exp"] + 500,
        receipt_seed=seed("receipt").hex(),
        receipt_kid=load("u1")["kid"],
        evidence_seed=seed("evidence").hex(),
        evidence_kid=load("e1")["kid"],
        ack_key=ed.public_key_from_seed(seed("ack")).hex(),
        ack_kid=load("d1")["kid"],
    )
    sup = SupervisorServer(
        Path(c["socket"]),
        tmp_path / "supervisor.db",
        p["aud"].split(":")[-1],
        bytes.fromhex(c["hmac"]),
        ("/bin/sleep", "0.4"),
        allow_unverified_host_for_tests=True,
    )
    for server in (http, sup):
        threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
    worker = TicketEnforcer(c, lambda: Issuer.state.get("now", p["iat"]))
    daemon = ClusterWorkerDaemon(
        port=0, token=TOKEN, pool=MagicMock(), backend=MagicMock(), ticket_enforcer=worker
    )
    daemon.start()

    def post(data: Data, path: str = "/v1/verify", method: str = "POST"):
        req = urllib.request.Request(
            f"http://127.0.0.1:{daemon.port}" + path,
            json.dumps(data).encode(),
            {"X-Swarmlab-Worker-Token": TOKEN},
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as response:
                return response.status
        except urllib.error.HTTPError as exc:
            return exc.code

    try:
        yield p, worker, sup, post
    finally:
        daemon.close()
        for server in (http, sup):
            server.shutdown()
            server.server_close()


def test_default_legacy_route(monkeypatch: pytest.MonkeyPatch):
    daemon = ClusterWorkerDaemon(port=0, token=TOKEN, pool=MagicMock(), backend=MagicMock())
    try:
        assert daemon.ticket_enforcer is None
        verify = MagicMock(return_value={"ok": True})
        monkeypatch.setattr(daemon, "_verify", verify)
        monkeypatch.setattr(
            "swarmlab.cluster.worker_daemon._Verify.model_validate_json", MagicMock()
        )
        assert daemon._route("POST", "/v1/verify", b"{}") == {"ok": True}
        verify.assert_called_once()
    finally:
        daemon.close()


def test_protected_worker_rejects_gc(rig: Any, monkeypatch: pytest.MonkeyPatch):
    *_, post = rig
    gc = MagicMock(return_value={"ok": True})
    monkeypatch.setattr(ClusterWorkerDaemon, "_gc", gc)
    assert post({}, "/v1/gc") == post({"dry_run": False}, "/v1/gc") == 403
    gc.assert_not_called()


def test_protected(rig: Any):
    p, _, sup, post = rig
    assert post({}, "/v1/sessions") == post({}, "/v1/sessions/x/exec") == 403
    assert post({}, "/v1/verify?x=1") == post({}, "/v1/verify/") == 403
    assert post({}, method="GET") == post({}, method="DELETE") == 403
    valid = body(p)
    for invalid in (
        {},
        valid | {"ticket": valid["ticket"] + "x"},
        valid | {"request_digest": "0" * 64},
        body(p | {"aud": p["aud"].replace("robot", "other")}),
    ):
        assert post(invalid) == 403
    Issuer.state["now"] = p["exp"]
    assert post(valid) == 403
    assert not sup.sql("SELECT * FROM creates").fetchall()
    Issuer.state["now"] = p["iat"]
    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(post, [valid, valid])) == [200, 403]
    assert post(valid) == 403
    assert len(sup.sql("SELECT * FROM creates").fetchall()) == 1
    assert Issuer.state["sce1"]["exec"] == Issuer.state["sur1"]["exec"]
    assert Issuer.state["sur1"]["exit"] == "ok"


def test_timeout(rig: Any):
    p, _, sup, post = rig
    # Allow 1s to spawn, with a child that far outlives the kill.
    sup.argv = ("/bin/sleep", "5")
    sup.lead = 599000
    assert post(body(p)) == 200
    assert Issuer.state["sur1"]["exit"] == "timeout"
    assert Issuer.state["sur1"]["used"]["overrun_ms"] == 0


def test_after_exp(rig: Any):
    p, _, _, post = rig
    Issuer.state["expire"] = p["exp"] + 1
    assert post(body(p)) == 200
    assert Issuer.state["sur1"]["ts"] > p["exp"]


@pytest.mark.parametrize("cut", ["held", "committed", "running", "closing"])
def test_restart(rig: Any, cut: str, monkeypatch: pytest.MonkeyPatch):
    p, worker, sup, _ = rig

    def interrupt(*args: Any, **kwargs: Any):
        raise InterruptedError

    if cut == "held":
        monkeypatch.setattr(worker.s, "commit", interrupt)
        monkeypatch.setattr(worker.s, "release", interrupt)
    elif cut == "committed":
        monkeypatch.setattr(worker, "flush", interrupt)
        monkeypatch.setattr(worker, "finish", interrupt)
    elif cut == "running":
        monkeypatch.setattr(worker, "wait", interrupt)
    else:
        monkeypatch.setattr(worker, "receipt", MagicMock(sign=interrupt))
    with pytest.raises(InterruptedError):
        worker.pool.submit(worker.execute, json.dumps(body(p)).encode()).result()
    replacement = TicketEnforcer(worker.config, worker.clock)
    try:
        replacement.pool.submit(replacement.flush).result()
        if cut == "held":
            assert Issuer.state["snr1"]["reason"] == "released_precommit"
        elif cut == "committed":
            assert Issuer.state["sur1"]["exit"] == "launch_failed"
            assert Issuer.state["sur1"]["used"]["mem_mib"] == 0
        else:
            assert Issuer.state["sur1"]["exit"] in ("ok", "job_error")
        count = len(sup.sql("SELECT * FROM creates").fetchall())
        assert count == int(cut in ("running", "closing"))
        r = load("r1") | {"ticket": t.ticket_id(p)}
        launch = dict(epoch=1, exec="a" * 32, ticket=r["ticket"], manifest=r["manifest"])
        launch["request"] = t.request_digest(r)
        reply = worker.sup.rpc(
            op="CREATE",
            epoch=1,
            boot=worker.sup.boot,
            head=replacement.sup.cp,
            anchor=replacement.sup.cp,
            exec="a" * 32,
            request=r,
            deadline=1,
            commit_pos=replacement.sup.cp,
            launch_digest=t.digest("launch", launch),
        )
        assert reply["error"] == "refused"
    finally:
        replacement.close()


@pytest.mark.parametrize("source", ["issuer", "supervisor"])
def test_rollback(rig: Any, source: str):
    _, worker, sup, _ = rig
    if source == "issuer":
        Issuer.state["hw"] = dict(epoch=1, lsn=100, chain="0" * 64)
    else:
        with sup.lock, sup.db:
            sup.sql("UPDATE sup_meta SET cp_lsn=100")
    with pytest.raises(ValueError):
        TicketEnforcer(worker.config, worker.clock)
    assert worker.retirement.exists()


def test_poll(rig: Any):
    p, worker, _, post = rig
    Issuer.state["queries"] = [dict(q="q1", ticket=grant(p))]
    worker.pool.submit(worker.poll).result()
    assert Issuer.state["answers"][0]["status"] == "not_expired"
    Issuer.state["now"] = p["exp"]
    worker.pool.submit(worker.poll).result()
    assert Issuer.state["snr1"]["reason"] == "expired_unpresented"
    Issuer.state["now"] = p["iat"]
    assert post(body(p)) == 403


def test_quarantine(rig: Any):
    p, worker, sup, post = rig
    Issuer.state["fork"] = True
    assert post(body(p)) == 403
    assert worker.retirement.exists()
    assert not sup.sql("SELECT * FROM creates").fetchall()


@pytest.mark.parametrize("status", [None, "verify-only", "retired"])
def test_rotation(rig: Any, status: str | None):
    _, worker, _, _ = rig
    Issuer.state["startup"] = dict(status="ok", **({"pin_status": status} if status else {}))
    with pytest.raises(ValueError):
        TicketEnforcer(worker.config, worker.clock)
    assert worker.retirement.exists() == (status == "retired")
    if status != "retired":
        Issuer.state.clear()
        TicketEnforcer(worker.config, worker.clock).close()


@pytest.mark.parametrize("lsn", [0, 2])
def test_old_checkpoint(rig: Any, lsn: int):
    _, worker, sup, _ = rig
    with sqlite3.connect(worker.config["journal"]) as db:
        chain = db.execute("SELECT chain FROM journal_chain WHERE lsn=?", (lsn,)).fetchone()[0]
    with sup.lock, sup.db:
        sup.sql("UPDATE sup_meta SET cp_lsn=?,cp_chain=?,fence=?", (lsn, chain, int(lsn > 0)))
    with pytest.raises(ValueError):
        TicketEnforcer(worker.config, worker.clock)
    assert worker.retirement.exists()


@pytest.mark.parametrize("cut", ["normal", "takeover", "tamper", "unavailable"])
def test_pending_checkpoint(rig: Any, monkeypatch: pytest.MonkeyPatch, cut: str):
    _, worker, sup, _ = rig

    def commit():
        s = worker.s
        if cut == "takeover":
            with s.tx("T", "takeover"):
                s.sql("UPDATE writer SET epoch=epoch+1,fence_acked=0,admission_open=0")
        else:
            monkeypatch.setattr(worker.sup, "checkpoint", MagicMock(side_effect=TimeoutError))
            with pytest.raises(TimeoutError), s.tx("N", "pending"):
                pass
        if cut == "tamper":
            s.sql("UPDATE journal_chain SET chain=? WHERE lsn=?", ("0" * 64, s.head()[0]))
        return list(s.head())

    pending = worker.pool.submit(commit).result()
    dispatch = MagicMock(wraps=sup.dispatch)
    monkeypatch.setattr(sup, "dispatch", dispatch)
    if cut == "unavailable":
        monkeypatch.setattr(
            supervisor.SupervisorClient, "checkpoint", MagicMock(return_value=False)
        )
    if cut in ("tamper", "unavailable"):
        with pytest.raises(ValueError):
            TicketEnforcer(worker.config, worker.clock)
        assert worker.retirement.exists() == (cut == "tamper")
        assert sup.meta()["cp_lsn"] == pending[0] - 1
        return
    TicketEnforcer(worker.config, worker.clock).close()
    calls = [c.args[0] for c in dispatch.call_args_list if c.args[0]["op"] != "STATUS"]
    assert calls[0]["op"] == ("FENCE" if cut == "takeover" else "CHECKPOINT")
    assert calls[0]["head"] == calls[1]["anchor"] == pending
    assert not worker.retirement.exists()


def test_lost_create(rig: Any, monkeypatch: pytest.MonkeyPatch):
    p, worker, sup, post = rig
    original = worker.sup.call

    def lost(op: str, *args: Any, **kwargs: Any):
        result = original(op, *args, **kwargs)
        if op == "CREATE":
            with sup.lock, sup.db:
                sup.sql("UPDATE sup_meta SET sup_boot='new'")
            raise TimeoutError
        return result

    monkeypatch.setattr(worker.sup, "call", lost)
    assert post(body(p)) == 503
    worker.pool.submit(worker.poll).result()
    assert Issuer.state["sur1"]["exit"] != "launch_failed"
    assert not worker.dirty


def test_stored_checkpoint_outage(rig: Any, monkeypatch: pytest.MonkeyPatch):
    p, worker, sup, _ = rig
    checkpoint = supervisor.SupervisorClient.checkpoint

    def outage(client: supervisor.SupervisorClient, epoch: int, head: supervisor.Position):
        if "sce1" in Issuer.state:
            raise TimeoutError
        return checkpoint(client, epoch, head)

    def exercise():
        with pytest.raises(TimeoutError):
            worker.execute(json.dumps(body(p)).encode())
        pending = worker.s.head()
        assert pending[0] == sup.meta()["cp_lsn"] + 1
        with pytest.raises(OSError, match="checkpoint pending"), worker.s.tx("N", "cleanup"):
            pytest.fail("cleanup admitted")
        assert worker.s.head() == pending

    with monkeypatch.context() as patch:
        patch.setattr(supervisor.SupervisorClient, "checkpoint", outage)
        worker.pool.submit(exercise).result()
    worker.pool.submit(worker.poll).result()
    assert worker.pool.submit(worker.s.head).result() == worker.sup.cp
    assert not worker.retirement.exists() and not worker.dirty
    assert Issuer.state["sur1"]["exit"] == "launch_failed"
    assert not sup.sql("SELECT * FROM creates").fetchall()


def test_hold_checkpoint_error(rig: Any, monkeypatch: pytest.MonkeyPatch):
    p, worker, _, post = rig
    monkeypatch.setattr(worker.sup, "checkpoint", MagicMock(side_effect=TimeoutError))
    assert post(body(p)) == 503
    worker.pool.submit(worker.poll).result()
    assert Issuer.state["snr1"]["reason"] == "released_precommit"
    assert not worker.dirty


def test_issuer_reply_size(rig: Any) -> None:
    _, worker, _, _ = rig
    # A complete JSON object at the limit must not hide a trailing byte.
    data = {"padding": ""}
    data["padding"] = "a" * (worker.relay.MAX_REPLY_BYTES - len(json.dumps(data)))
    Issuer.state["startup"] = data
    assert worker.relay.send("hw") == data
    Issuer.state["suffix"] = b"!"
    with pytest.raises(ValueError, match="issuer reply exceeds byte limit"):
        worker.relay.send("hw")


@pytest.mark.parametrize("stale", [3, 4])
def test_supervisor_stale_anchor_limit(rig: Any, monkeypatch: pytest.MonkeyPatch, stale: int):
    _, worker, _, _ = rig
    client = worker.sup
    reply = dict(error="STALE_ANCHOR", cp=client.cp)
    rpc = MagicMock(side_effect=[reply] * stale + [dict(cp=list(client.cp))])
    monkeypatch.setattr(client, "rpc", rpc)
    result = worker.pool.submit(client.checkpoint, worker.s.epoch, client.cp)
    if stale == 3:
        assert result.result()
    else:
        with pytest.raises(ValueError, match="stale-anchor retry limit"):
            result.result()
    assert rpc.call_count == 4


def test_stale_anchor(rig: Any, monkeypatch: pytest.MonkeyPatch):
    _, worker, _, _ = rig
    lsn, chain = worker.sup.cp
    hw = dict(epoch=1, lsn=lsn, chain=chain)
    send = MagicMock(return_value=dict(continuity="stale_anchor", hw=hw))
    monkeypatch.setattr(worker.relay, "send", send)
    with pytest.raises(ValueError):
        worker.pool.submit(worker.poll).result()
    assert send.call_count == 4


def test_conflict(rig: Any, monkeypatch: pytest.MonkeyPatch):
    _, worker, _, _ = rig
    error = urllib.error.HTTPError("http://localhost", 409, "conflict", HTTPMessage(), None)
    monkeypatch.setattr(worker.relay.http, "open", MagicMock(side_effect=error))
    with pytest.raises(ValueError):
        worker.pool.submit(worker.poll).result()
    assert worker.retirement.exists()


def test_restart_with_surviving_child(tmp_path: Path):
    def start():
        return SupervisorServer(
            tmp_path / "sock",
            tmp_path / "db",
            "inc",
            b"a" * 32,
            ("/bin/true",),
            allow_unverified_host_for_tests=True,
        )

    with subprocess.Popen(["/bin/sleep", "10"]) as child:
        try:
            # Model a survivor independently of the old supervisor's watchdog.
            with start() as old, old.db:
                old.sql("INSERT INTO creates(exec,state) VALUES('x','running')")
                old.sql(
                    "INSERT INTO children VALUES('x',?,?,?)",
                    (child.pid, identity(child.pid), old.host_boot),
                )
            assert child.poll() is None
            with start() as new:
                assert child.wait(timeout=1) == -supervisor.signal.SIGKILL
                assert tuple(new.sql("SELECT state,fate FROM creates").fetchone()) == (
                    "gone",
                    "ambiguous_maybe_ran",
                )
        finally:
            child.kill()


def test_child_identity():
    with subprocess.Popen(["/bin/sleep", "5"]) as child:
        ticks = identity(child.pid)
        assert ticks
        teardown(child.pid, "different")
        assert child.poll() is None
        teardown(child.pid, ticks)
        assert child.wait(timeout=1) < 0


def parent(pid: int) -> int | None:
    try:
        return int(Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()[1])
    except (FileNotFoundError, ProcessLookupError):
        return None


@pytest.fixture
def watchers(monkeypatch: pytest.MonkeyPatch):
    started: list[threading.Thread] = []

    class Watcher(threading.Thread):
        def start(self):
            started.append(self)
            super().start()

    fake = SimpleNamespace(Thread=Watcher, RLock=threading.RLock)
    monkeypatch.setattr(supervisor, "threading", fake)
    return started


def settle(done: Any):
    end = time.monotonic() + 5
    while not done() and time.monotonic() < end:
        time.sleep(0.001)


@pytest.mark.parametrize("argv", ["/bin/cat", "/bin/true"])
def test_child_ticks_before_reap(
    rig: Any, watchers: list[threading.Thread], monkeypatch: pytest.MonkeyPatch, argv: str
):
    p, _, sup, post = rig
    seen: list[tuple[int, bool, bool, str | None]] = []

    def lookup(pid: int) -> str | None:
        late = bool(watchers)
        if late:
            # A running watcher reaps the fast child, so the PID is free for a new owner.
            settle(lambda: parent(pid) != os.getpid())
        elif argv == "/bin/true":
            # Nothing can reap yet: the exited child stays a zombie that still owns the PID.
            settle(lambda: not identity(pid))
        owned = parent(pid) == os.getpid()
        ticks = identity(pid) if owned else "reused"
        seen.append((pid, late, owned, ticks))
        return ticks

    monkeypatch.setattr(supervisor, "identity", lookup)
    monkeypatch.setattr(sup, "argv", (argv,))
    assert post(body(p)) == 200
    with sup.lock:
        child = sup.sql("SELECT * FROM children").fetchone()
        state = sup.sql("SELECT state,fate FROM creates").fetchone()
    assert seen == [(child["pid"], False, True, child["ticks"])] and len(watchers) == 1
    assert bool(child["ticks"]) == (argv == "/bin/cat") and child["boot"] == sup.host_boot
    assert tuple(state) == ("exited", "ok")


def test_child_ticks_error_keeps_watchdog(
    rig: Any, watchers: list[threading.Thread], monkeypatch: pytest.MonkeyPatch
):
    _, _, sup, _ = rig
    monkeypatch.setattr(supervisor, "identity", MagicMock(side_effect=OSError))
    monkeypatch.setattr(sup, "argv", ("/bin/cat",))
    with sup.lock, pytest.raises(OSError):
        sup.spawn(dict(exec="a" * 32, deadline=supervisor.bt() + 60_000, request={}))
    assert len(watchers) == 1
    watchers[0].join(5)
    assert not watchers[0].is_alive() and not sup.active
    assert not sup.sql("SELECT * FROM children").fetchall()


@pytest.fixture
def setpriv_probe(monkeypatch: pytest.MonkeyPatch):
    supervisor._resolve_setpriv.cache_clear()
    monkeypatch.setattr(supervisor, "sys", SimpleNamespace(platform="linux"))
    # Keep the fake filesystem local to the supervisor, not pytest itself.
    fs = MagicMock()
    fs.path.realpath.return_value = "/usr/bin/setpriv"
    fs.stat.return_value = SimpleNamespace(st_uid=0, st_mode=0o100755)
    fs.access.return_value = True
    monkeypatch.setattr(supervisor, "os", fs)
    probe = MagicMock(return_value=subprocess.CompletedProcess([], 0))
    monkeypatch.setattr(subprocess, "run", probe)
    yield fs, probe
    supervisor._resolve_setpriv.cache_clear()


@pytest.mark.parametrize(
    "path,uid,mode",
    [
        ("/tmp/setpriv", 0, 0o100755),
        ("/usr/bin/setpriv", 1000, 0o100755),
        ("/usr/bin/setpriv", 0, 0o100775),
        ("/usr/bin/setpriv", 0, 0o100757),
        ("/usr/bin/setpriv", 0, 0o040755),
        ("/usr/bin/setpriv", 0, 0o100644),
    ],
)
def test_setpriv_rejects_untrusted_target(
    setpriv_probe: tuple[MagicMock, MagicMock], path: str, uid: int, mode: int
):
    fs, probe = setpriv_probe
    fs.path.realpath.return_value = path
    fs.stat.return_value = SimpleNamespace(st_uid=uid, st_mode=mode)
    fs.X_OK = os.X_OK
    fs.access.return_value = bool(mode & 0o111)
    with pytest.raises(FileNotFoundError, match="setpriv"):
        supervisor._resolve_setpriv()
    if mode == 0o100644:
        fs.access.assert_called_once_with(path, os.X_OK)
    probe.assert_not_called()


@pytest.mark.parametrize("timeout", [False, True], ids=["nonzero", "timeout"])
def test_setpriv_probes_usrmerge_aliases_once(
    setpriv_probe: tuple[MagicMock, MagicMock], timeout: bool
):
    fs, probe = setpriv_probe
    if timeout:
        probe.side_effect = subprocess.TimeoutExpired("setpriv", 3)
    else:
        probe.return_value.returncode = 1
    with pytest.raises(FileNotFoundError, match="setpriv"):
        supervisor._resolve_setpriv()
    assert fs.path.realpath.call_count == 2
    probe.assert_called_once()
    assert probe.call_args.kwargs["stdin"] == subprocess.DEVNULL


def test_setpriv_required_before_startup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    supervisor._resolve_setpriv.cache_clear()
    monkeypatch.setattr(supervisor, "_SETPRIV_PATHS", ())
    with pytest.raises(FileNotFoundError, match="setpriv"):
        SupervisorServer(
            tmp_path / "sock",
            tmp_path / "supervisor.db",
            "inc",
            b"a" * 32,
            ("/bin/true",),
            allow_unverified_host_for_tests=True,
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(sys.platform != "linux", reason="Linux parent-death signal")
def test_setpriv_pdeathsig(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PATH", "")
    supervisor._resolve_setpriv.cache_clear()
    try:
        path = supervisor._resolve_setpriv()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    # Only the exec'd child writes readiness. Keep stdout open until it dies.
    helper = """
import os, subprocess, sys
from swarmlab.cluster.supervisor import SupervisorServer
sup = SupervisorServer.__new__(SupervisorServer)
sup.setpriv = sys.argv[1]
child = subprocess.Popen((*sup._launcher(os.getpid()), sys.executable, '-c',
                          'import time; print(1, flush=True); time.sleep(30)'))
child.wait()
"""
    with subprocess.Popen(
        [sys.executable, "-c", helper, path], stdout=subprocess.PIPE, start_new_session=True
    ) as parent:
        try:
            pipe = parent.stdout
            assert pipe is not None
            assert select.select([pipe], [], [], 5)[0] and pipe.readline() == b"1\n"
            parent.kill()
            assert parent.wait(timeout=3) == -signal.SIGKILL
            assert select.select([pipe], [], [], 3)[0] and pipe.read(1) == b""
        finally:
            with suppress(ProcessLookupError):
                os.killpg(parent.pid, signal.SIGKILL)


def test_setpriv_parent_guard(rig: Any, monkeypatch: pytest.MonkeyPatch):
    _, _, sup, _ = rig
    monkeypatch.setenv("PATH", "")
    # A mismatched parent simulates reparenting before setpriv armed PDEATHSIG.
    for pid, expected in [(os.getpid(), 0), (0, 127)]:
        command = (*sup._launcher(pid), "/bin/true")
        assert os.path.isabs(command[0])
        result = subprocess.run(command, env={}, start_new_session=True, timeout=3)
        assert result.returncode == expected


def test_sigchld_must_be_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def fake_getsignal(_sig: int) -> Any:
        return supervisor.signal.SIG_IGN

    monkeypatch.setattr(supervisor.signal, "getsignal", fake_getsignal)
    with pytest.raises(ValueError):
        SupervisorServer(
            tmp_path / "sock",
            tmp_path / "supervisor.db",
            "inc",
            b"a" * 32,
            ("/bin/true",),
            allow_unverified_host_for_tests=True,
        )
    assert not (tmp_path / "supervisor.db").exists()


def test_reaper(caplog: pytest.LogCaptureFixture):
    daemon = MagicMock()
    daemon.idle_seconds = 1
    daemon._reap_once.side_effect = lambda: ClusterWorkerDaemon._reap_once(daemon)
    daemon.stop_event.wait.side_effect = [False, False, False, True]
    submit = daemon.ticket_enforcer.pool.submit
    submit.return_value.result.side_effect = [sqlite3.Error(), TypeError(), None]
    ClusterWorkerDaemon._reap(daemon)
    assert submit.call_count == 3 and "TypeError" in caplog.text and "Error" in caplog.text


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    config = tmp_path / "config"
    config.write_text("{}")
    for mode, reason in [(0o644, "0600"), (0o600, "mTLS")]:
        config.chmod(mode)
        with pytest.raises(SystemExit):
            main(["--require-ticket", "--ticket-config", str(config)])
        assert reason in capsys.readouterr().err


@pytest.mark.parametrize("error", [AttributeError, ValueError])
def test_handshake_deadline(monkeypatch: pytest.MonkeyPatch, error: type[Exception]):
    monkeypatch.setattr(ssl.SSLSocket, "do_handshake", MagicMock(side_effect=error))
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.sslsocket_class = WorkerSocket
    with (
        ctx.wrap_socket(socket.socket(), server_side=True, do_handshake_on_connect=False) as sock,
        pytest.raises(OSError, match="handshake interrupted"),
    ):
        sock.do_handshake()


def _in_socket_wait(task: Path) -> bool:
    try:
        if "State:\tS" not in (task / "status").read_text():
            return False
        wait = (task / "wchan").read_text().strip()
    except OSError:
        wait = "0"
    if wait and wait != "0":
        # Accept compiler suffixes such as do_poll.constprop.0.
        return "poll" in wait or "recv" in wait or wait in {"sk_wait_data", "wait_woken"}

    # Hidden wait channel: rule out a lock wait on known Linux syscall ABIs.
    try:
        syscall = (task / "syscall").read_text().split()
    except OSError:
        return True  # Restricted procfs: rely on the handshake frame.
    # Only 32-bit ABIs have a separate futex_time64 syscall.
    futex = {
        "x86_64": ("202",),
        "aarch64": ("98",),
        "riscv64": ("98",),
        "i386": ("240", "422"),
        "i586": ("240", "422"),
        "i686": ("240", "422"),
        "armv6l": ("240", "422"),
        "armv7l": ("240", "422"),
        "armv8l": ("240", "422"),
    }
    return not syscall or syscall[0] not in ("running", "449", *futex.get(platform.machine(), ()))


@pytest.mark.parametrize(
    "machine,wchan,syscall,expected",
    [
        ("x86_64", "do_poll.constprop.0", "202", True),
        ("x86_64", "futex_wait_queue", "45", False),
        ("x86_64", "0", "202", False),
        ("x86_64", "0", "45", True),
        ("aarch64", "", "98", False),
        ("aarch64", "", "207", True),
        ("riscv64", None, "98", False),
        ("riscv64", None, "207", True),
        ("x86_64", "0", "422", True),
        ("i386", "0", "202", True),
        ("i686", "0", "202", True),
        ("armv7l", "0", "98", True),
        ("aarch64", "0", "422", True),
        ("x86_64", "0", "449", False),
        ("x86_64", "0", "running", False),
        ("x86_64", "0", "", True),
        ("x86_64", "0", None, True),
        *(
            (arch, "0", nr, False)
            for arch in ("i386", "i586", "i686", "armv6l", "armv7l", "armv8l")
            for nr in ("240", "422")
        ),
    ],
)
def test_in_socket_wait(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    machine: str,
    wchan: str | None,
    syscall: str | None,
    expected: bool,
):
    monkeypatch.setattr(platform, "machine", lambda: machine)
    (tmp_path / "status").write_text("State:\tS (sleeping)\n")
    if wchan is not None:
        (tmp_path / "wchan").write_text(wchan)
    if syscall is not None:
        (tmp_path / "syscall").write_text(f"{syscall} 0x1 0x2" if syscall.isdigit() else syscall)
    assert _in_socket_wait(tmp_path) is expected


def test_close_during_tls_handshake(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    errors: list[threading.ExceptHookArgs] = []
    monkeypatch.setattr(threading, "excepthook", errors.append)
    entered = threading.Event()
    handlers: list[threading.Thread] = []

    class ObservedSocket(WorkerSocket):
        def do_handshake(self, block: bool = False) -> None:
            handlers.append(threading.current_thread())
            entered.set()
            super().do_handshake(block)

    worker = MagicMock()
    worker.tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    worker.tls.sslsocket_class = ObservedSocket
    daemon = ClusterWorkerDaemon(
        port=0, token=TOKEN, pool=MagicMock(), backend=MagicMock(), ticket_enforcer=worker
    )
    with socket.socket() as client:
        client.settimeout(3)
        daemon.start()
        try:
            client.connect(("127.0.0.1", daemon.port))
            assert entered.wait(3)
            # The silent peer cannot complete TLS. Wait for the stdlib handshake
            # frame and, on Linux, a sleeping thread in the underlying I/O wait.
            handler = handlers[0]
            assert handler.ident is not None
            deadline = time.monotonic() + 3
            while True:
                frame = sys._current_frames().get(handler.ident)
                if frame and frame.f_code is ssl.SSLSocket.do_handshake.__code__:
                    if sys.platform != "linux":
                        break
                    if _in_socket_wait(Path(f"/proc/self/task/{handler.native_id}")):
                        break
                assert time.monotonic() < deadline, "TLS handler did not block"
                time.sleep(0.005)
            with daemon.lock:
                (sock,) = daemon.handshakes
                assert sock.getpeername() == client.getsockname()
        finally:
            daemon.close()
        handlers[0].join(3)
        assert not handlers[0].is_alive() and not daemon.handshakes
        assert client.recv(1) == b""
    assert not errors
    assert "Traceback" not in capsys.readouterr().err


def test_tls(rig: Any, tmp_path: Path):
    p, worker, _, _ = rig
    assert shutil.which("openssl"), "mTLS coverage requires the openssl CLI"
    cert, key = tmp_path / "cert", tmp_path / "key"
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-subj",
            "/CN=localhost",
            "-addext",
            "subjectAltName=IP:127.0.0.1",
            "-keyout",
            str(key),
            "-out",
            str(cert),
        ],
        check=True,
        capture_output=True,
    )
    ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH, cafile=cert)
    ctx.sslsocket_class = WorkerSocket
    ctx.load_cert_chain(cert, key)
    ctx.verify_mode = ssl.CERT_REQUIRED
    worker.tls = ctx
    daemon = ClusterWorkerDaemon(
        port=0, token=TOKEN, pool=MagicMock(), backend=MagicMock(), ticket_enforcer=worker
    )
    daemon.start()
    client = ssl.create_default_context(cafile=cert)
    req = urllib.request.Request(
        f"https://127.0.0.1:{daemon.port}/v1/verify",
        json.dumps(body(p)).encode(),
        {"X-Swarmlab-Worker-Token": TOKEN},
    )
    with socket.create_connection(("127.0.0.1", daemon.port)):
        try:
            with pytest.raises(OSError):
                urllib.request.urlopen(req, context=client, timeout=3)
            client.load_cert_chain(cert, key)
            worker.config["client_sha256"] = "0" * 64
            with pytest.raises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(req, context=client, timeout=3)
            assert error.value.code == 403
            der = ssl.PEM_cert_to_DER_cert(cert.read_text())
            worker.config["client_sha256"] = hashlib.sha256(der).hexdigest().upper()
            with urllib.request.urlopen(req, context=client, timeout=4) as response:
                assert response.status == 200
        finally:
            daemon.ticket_enforcer = None  # fixture owns worker shutdown
            start = time.monotonic()
            daemon.close()
            assert time.monotonic() - start < 2
