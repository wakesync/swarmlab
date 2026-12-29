"""Single-slot protected verify worker. JSON body: ticket, request (without
owner), request_digest. CLI pins one TLS client certificate hash to one owner.
Local verifier result is the digest of its exit-code record, not guest output.
"""

import json
import secrets
import socket
import sqlite3
import ssl
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from swarmlab.contracts.ticket import (
    MAX,
    decode,
    encode,
    request_digest,
    require,
    signed_bytes,
    ticket_id,
)
from swarmlab.core import ticket_issuer_outbox as protocol

from . import ed25519
from .evidence_outbox import MAX_BATCH, Outbox
from .redemption import DOMAIN, Store, cas, packed, sha
from .supervisor import Data, Position, SupervisorClient, bt
from .ticket_verify import Pin, Policy, admit


class WorkerSocket(ssl.SSLSocket):
    def do_handshake(self, block: bool = False) -> None:
        try:
            super().do_handshake(block)
        except (AttributeError, ValueError) as exc:
            # The handler deadline can close the socket and clear _sslobj.
            raise OSError("TLS handshake interrupted") from exc


class Journal(Store):
    recovering = False
    hold_event = ""

    @contextmanager
    def tx(self, guard: str, event: str):
        if event == "hold":
            event = self.hold_event
        if self.recovering and event in ("release", "sign N"):
            guard = "R"
        with super().tx(guard, event):
            # Under BEGIN IMMEDIATE, never stack cleanup on an unacknowledged commit.
            assert isinstance(self.supervisor, SupervisorClient)
            if not protocol.may_append(self.head(), self.supervisor.cp):
                raise OSError("journal checkpoint pending")
            yield


class Relay:
    MAX_REPLY_BYTES = 1 << 20

    def __init__(self, url: str, tls: ssl.SSLContext | None):
        parts = urlsplit(url)
        require(parts.path == "" and not parts.query and not parts.fragment)
        require(
            (parts.scheme == "https" and tls is not None)
            or (parts.scheme == "http" and parts.hostname in ("127.0.0.1", "::1"))
        )
        self.url = url + "/swarmlab/node/"
        self.http = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            urllib.request.HTTPSHandler(context=tls),
            NoRedirect(),
        )

    def send(self, path: str, body: Data | None = None) -> Data:
        req = urllib.request.Request(
            self.url + path,
            packed(body) if body else None,
            {"Content-Type": "application/json"},
        )
        try:
            with self.http.open(req, timeout=5) as response:
                raw = response.read(self.MAX_REPLY_BYTES + 1)
                if len(raw) > self.MAX_REPLY_BYTES:
                    raise ValueError("issuer reply exceeds byte limit")
                return json.loads(raw)
        except urllib.error.HTTPError as exc:
            if exc.code != 409:
                raise
            return {"continuity": "fork_quarantined"}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def signer(seed: str):
    raw = bytes.fromhex(seed)
    return ed25519.Ed25519KeyPair(raw, ed25519.public_key_from_seed(raw))


class TicketEnforcer:
    def __init__(self, config: Data, clock: Callable[[], int] = lambda: int(time.time())):
        self.dirty = True
        self.config = c = config
        self.clock = clock
        self.owner = c["owner"]
        self.tls: ssl.SSLContext | None = None
        client = None
        if "client_ca" in c:
            self.tls = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH, cafile=c["client_ca"])
            self.tls.sslsocket_class = WorkerSocket
            self.tls.minimum_version = ssl.TLSVersion.TLSv1_3
            self.tls.verify_mode = ssl.CERT_REQUIRED
            self.tls.load_cert_chain(c["cert"], c["key"])
            require(len(bytes.fromhex(c["client_sha256"])) == 32)
            client = ssl.create_default_context(cafile=c["issuer_ca"])
            client.load_cert_chain(c["node_cert"], c["node_key"])
            require(c["issuer_url"].startswith("https://"))
        self.relay = Relay(c["issuer_url"], client)
        self.policy = Policy(
            c["audience"],
            frozenset([self.owner]),
            frozenset(tuple(x) for x in c["revisions"]),
            c["manifest"],
            1,
            c["ceilings"],
        )
        pin = Pin(
            bytes.fromhex(c["public_key"]),
            c["start"],
            c["cutoff"],
            c["verify_until"],
            "active",
            "ticket",
            self.policy,
        )
        self.registry = {("steward-grants", c["kid"]): pin}
        self.receipt = signer(c["receipt_seed"])
        self.retirement = Path(c["journal"] + ".retired")
        self.pool = ThreadPoolExecutor(max_workers=1)
        try:
            self.pool.submit(self.start).result()
        except Exception:
            if hasattr(self, "s"):
                self.pool.submit(self.s.db.close).result()
            self.pool.shutdown()
            raise

    def retire(self):
        self.out.retired = True
        self.retirement.touch()
        raise ValueError("incarnation retired")

    def prefix(self, pos: Position):
        row = self.s.sql("SELECT chain FROM journal_chain WHERE lsn=?", (pos[0],)).fetchone()
        if not row or row[0] != pos[1]:
            self.retire()

    def start(self):
        require(not self.retirement.exists())
        c = self.config
        self.sup = sup = SupervisorClient(Path(c["socket"]), bytes.fromhex(c["hmac"]))
        self.s = s = Journal(
            Path(c["journal"]),
            self.policy.audience.split(":")[-1],
            0,
            sup,
            signer(c["evidence_seed"]),
            c["evidence_kid"],
            self.clock,
        )
        self.out = Outbox(s, {("steward-grants", c["ack_kid"]): bytes.fromhex(c["ack_key"])})
        s.epoch = s.sql("SELECT epoch FROM writer").fetchone()[0]
        sup.prefix = self.prefix
        sup.current = s.head
        self.prefix(sup.cp)
        head = s.head()
        if head != sup.cp:
            # Store.tx commits locally before its RPC. Only one write can be pending.
            n, chain = head
            if n != sup.cp[0] + 1:
                self.retire()
            tx, event = s.sql(
                "SELECT tx_digest,event FROM journal_chain JOIN transitions USING(lsn) WHERE lsn=?",
                (n,),
            ).fetchone() or (None, None)
            if not isinstance(event, str) or not isinstance(tx, str) or len(tx) != 64:
                raise ValueError("invalid pending transaction digest")
            # Verify chain order, not row images: the local writer owns tx_digest.
            expected = sha(
                DOMAIN + bytes.fromhex(sup.cp[1]) + n.to_bytes(8, "big") + bytes.fromhex(tx)
            )
            resume = protocol.resume(head, sup.cp, chain == expected, event, s.epoch, sup.floor)
            if resume == "retire":
                self.retire()
            if resume == "fence":
                require(s.epoch < MAX)
                require(s.sql("SELECT fence_acked FROM writer").fetchone()[0] == 0)
                require(sup.fence(s.epoch, head) == (s.epoch, sup.boot))
                sup.floor = s.epoch
            else:
                require(resume == "checkpoint" and sup.checkpoint(s.epoch, head))
            require(sup.cp == head)
        if not sup.floor == s.epoch < MAX:
            self.retire()
        self.boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        with s.tx("T", "takeover"):
            s.sql(
                "UPDATE writer SET epoch=epoch+1,fence_acked=0,admission_open=0,boot_id=?,sup_boot=?",
                (self.boot_id, sup.boot),
            )
        s.epoch += 1
        ack = sup.fence(s.epoch, s.head())
        with s.tx("I", "install"):
            require(ack == (s.epoch, sup.boot))
            s.sql("UPDATE writer SET fence_acked=1")
        hw = self.relay.send("hw")
        require(hw.get("status") == "ok")
        if hw.get("pin_status") == "retired":
            self.retire()
        require(hw.get("pin_status") == "active")
        try:
            self.out.prefix(hw["hw"])
        finally:
            if self.out.retired:
                self.retire()
        with s.tx("R", "reconcile"):
            s.sql("UPDATE admissions SET owner_epoch=?", (s.epoch,))
        s.recovering = True
        inventory = {i["exec"]: i for i in sup.inventory}
        for i in sup.inventory:
            if i["state"] == "running":
                sup.call("ADOPT", s.epoch, s.head(), exec=i["exec"])
                inventory[i["exec"]] = self.wait(
                    sup.call("STOP", s.epoch, s.head(), exec=i["exec"])
                )
        for row in s.sql(
            "SELECT * FROM admissions WHERE state IN ('held','committed','running','closing')"
        ).fetchall():
            event = s.sql(
                "SELECT event FROM transitions WHERE event LIKE ?", (row["attempt"] + ":%",)
            ).fetchone()
            p, start, *boots = json.loads(event[0][33:])
            if row["state"] == "held":
                s.release(p, row["attempt"])
            else:
                item = inventory.get(row["execution_id"])
                if not item:
                    dispatched = s.sql(
                        "SELECT 1 FROM transitions WHERE event=?", ("dispatch:" + row["attempt"],)
                    ).fetchone()
                    item = {
                        "fate": protocol.missing_child_fate(
                            bool(boots) and row["state"] != "running", bool(dispatched)
                        )
                    }
                self.finish(p, start, item, boots != [self.boot_id])
        for row in s.sql(
            "SELECT ticket_id FROM tombstones WHERE sign_state='pending_sign'"
        ).fetchall():
            s.finish_n(row[0])
        s.recovering = False
        with s.tx("O", "open"):
            s.sql("UPDATE writer SET admission_open=1")
        self.dirty = False

    def ensure_ready(self):
        require(not self.retirement.exists())
        if (
            self.dirty
            or self.s.head() != self.sup.cp
            or self.sup.rpc(op="STATUS")["sup_boot"] != self.sup.boot
        ):
            self.dirty = True
            old = self.s
            try:
                self.start()
            finally:
                if self.s is not old:
                    old.db.close()

    def channel(self, path: str, objects: list[str], **extra: Any) -> Data:
        s = self.s
        retries = 0
        while True:
            require(not self.out.retired and not self.retirement.exists())
            head = s.head()
            require(self.sup.checkpoint(s.epoch, head))
            anchor = self.out.anchor
            body = dict(
                anchor={k: anchor[k] for k in ("lsn", "chain")} if anchor else None,
                head=dict(epoch=s.epoch, lsn=head[0], chain=head[1]),
                objects=objects,
                **extra,
            )
            reply = self.relay.send(path, body)
            if reply["continuity"] == "fork_quarantined":
                self.retire()
            try:
                self.out.prefix(reply["hw"])
            finally:
                if self.out.retired:
                    self.retire()
            if reply["continuity"] == "stale_anchor":
                require(reply["hw"] and retries < 3)
                time.sleep(0.05 * 2**retries)
                retries += 1
                continue
            require(reply["continuity"] == "ok" and reply["hw"] == body["head"])
            if path != "evidence":
                require(type(reply.get("fork_quarantined")) is bool)
                if reply["fork_quarantined"] or any(
                    result["status"] == "fork_quarantined" for result in reply["results"]
                ):
                    self.retire()
            return reply

    def flush(self):
        def send(anchor: Data | None, head: Position, wires: list[str]):
            return self.channel("evidence", wires)

        try:
            return self.out.step(send)
        finally:
            if self.out.retired:
                self.retire()

    def poll(self):
        self.ensure_ready()
        s = self.s
        self.flush()
        for query in self.channel("poll", [])["queries"]:
            p, sig = decode(query["ticket"])
            pin = self.registry[p["iss"], p["kid"]]
            require(ed25519.verify(pin.key, signed_bytes("sjt1", p), sig))
            require(p["aud"] == self.policy.audience and pin.start <= p["iat"] < pin.cutoff)
            require(p["iat"] <= p["nbf"] < p["exp"] <= p["iat"] + 900)
            require(p["kind"] == "verify" and p["profile"] == "fp-verify-v1")
            tid = ticket_id(p)
            if s.sql(
                "SELECT 1 FROM tombstones WHERE ticket_id=? AND sign_state='pending_sign'", (tid,)
            ).fetchone():
                s.finish_n(tid)
            row = s.sql(
                "SELECT wire FROM outbox WHERE ticket_id=? AND kind!='receipt'", (tid,)
            ).fetchone()
            if row:
                self.channel("query-response", [row[0]], answers=[])
            elif s.sql(
                "SELECT 1 FROM admissions WHERE ticket_id=? AND state='held'", (tid,)
            ).fetchone():
                answer = dict(q=query["q"], status="busy", retry_s=1)
                self.channel("query-response", [], answers=[answer])
            elif (now := self.clock()) < p["exp"]:
                answer = dict(q=query["q"], status="not_expired", retry_s=p["exp"] - now)
                self.channel("query-response", [], answers=[answer])
            else:
                self.channel("query-response", [s.release(p)], answers=[])

    def wait(self, item: Data) -> Data:
        while item["state"] == "running":
            time.sleep(0.25)
            item = self.sup.call("WAIT", self.s.epoch, self.s.head(), exec=item["exec"])
        return item

    def finish(self, p: Data, start: int, item: Data, reboot: bool = False):
        s, tid = self.s, ticket_id(p)
        guard = "R" if s.recovering else "N"
        row = s.sql("SELECT * FROM admissions WHERE ticket_id=?", (tid,)).fetchone()
        x = row["execution_id"]
        r = json.loads(row["request"])
        fate = item["fate"]
        unknown = fate == "ambiguous_maybe_ran"
        zero = fate == "never_started"
        with s.tx(guard, "pending_review" if unknown else "closing"):
            sql = "UPDATE admissions SET state='closing' WHERE ticket_id=? AND owner_epoch=? AND state IN ('committed','running','closing')"
            cas(s.sql(sql, (tid, s.epoch)))
        end = item.get("stopped_bt_ms") or bt()
        elapsed = 0 if zero or reboot else max(0, end - start)
        run = 0 if zero or reboot else max(0, end - (item.get("started_bt_ms") or end))
        used = dict(
            vcpus=0 if zero else r["vcpus"],
            mem_mib=0 if zero else r["mem_mib"],
            work_mib=0 if zero else r["work_mib"],
            elapsed_ms=elapsed,
            run_ms=run,
            overrun_ms=item.get("overrun_ms", 0),
            infer_tokens=0,
            infer_unreconciled=0,
            egress_requests=0,
            egress_bytes=0,
        )
        u = dict(
            v=1,
            iss=p["iss"],
            kid=self.config["receipt_kid"],
            ticket=tid,
            node=p["aud"].split(":")[2],
            inc=s.inc,
            ts=self.clock(),
            exec=x,
            kind="verify",
            profile=r["profile"],
            used=used,
            exit="operator_failure" if unknown else "launch_failed" if zero else fate,
            measure="unknown" if unknown or (reboot and not zero) else "complete",
        )
        if fate == "ok":
            u["result"] = sha(packed({"code": item["code"]}))
        wire = encode(u, self.receipt.sign(signed_bytes("sur1", u)), "sur1")
        with s.tx(guard, "finalize"):
            sql = "UPDATE admissions SET state='finalized' WHERE ticket_id=? AND owner_epoch=? AND state='closing'"
            cas(s.sql(sql, (tid, s.epoch)))
            oid = s.queue("receipt", "sur1", u, wire)
            s.sql("INSERT INTO receipts VALUES(?,?,?)", (tid, oid, wire))
        return dict(exit=u["exit"], receipt=wire)

    def execute(self, raw: bytes) -> Data:
        self.ensure_ready()
        try:
            return self.run(raw)
        except Exception:
            if self.dirty and not self.retirement.exists():
                try:
                    self.ensure_ready()
                except Exception:
                    self.dirty = True  # Admission stays closed until reconciliation succeeds.
            raise

    def run(self, raw: bytes) -> Data:
        s = self.s
        require(not self.out.retired and not self.retirement.exists())
        body = json.loads(raw)
        require(set(body) == {"ticket", "request", "request_digest"})
        require("owner" not in body["request"])
        r = body["request"] | {"owner": self.owner}
        require(request_digest(r) == body["request_digest"] and r["patch_sha256"] == sha(b""))

        def check(request: Data):
            return admit(
                body["ticket"], self.registry, self.policy, self.owner, request, self.clock()
            )

        p = check(r)
        attempt, x = secrets.token_hex(16), secrets.token_hex(16)
        start = bt()
        deadline = start + 1000 * min(p["limits"]["runtime_s"], r["timeout_s"])
        pending = s.sql("SELECT count(*) FROM outbox WHERE status='pending'").fetchone()[0]
        require(pending < 8 * MAX_BATCH)
        s.hold_event = attempt + ":" + packed([p, start, self.boot_id]).decode()
        self.dirty = True
        try:
            s.hold(p, r, attempt)
        except Exception:
            self.dirty = bool(
                s.sql("SELECT 1 FROM admissions WHERE attempt=?", (attempt,)).fetchone()
            )
            raise
        try:
            s.commit(p, attempt, x, lambda grant, req: check(req) == grant)
        except Exception:
            if s.sql(
                "SELECT 1 FROM admissions WHERE attempt=? AND state='held'", (attempt,)
            ).fetchone():
                s.release(p, attempt)
            raise
        pos = s.head()
        tid = ticket_id(p)
        oid = s.sql("SELECT id FROM commit_evidence WHERE ticket_id=?", (tid,)).fetchone()[0]
        try:
            for _ in range(8):
                authorized = oid in self.flush()
                if protocol.may_dispatch(
                    s.sql("SELECT state FROM admissions WHERE ticket_id=?", (tid,)).fetchone()[0],
                    authorized,
                ):
                    break
            else:
                raise ValueError("commit not acknowledged")
        except Exception:
            # No CREATE has been dispatched. A lost E response is retried by
            # the outbox, never interpreted as authority to launch later.
            if not self.out.retired and protocol.may_append(s.head(), self.sup.cp):
                self.finish(p, start, {"fate": "never_started"})
            raise
        permit = s.sql(
            "SELECT launch_digest FROM permits WHERE execution_id=? AND epoch=?", (x, s.epoch)
        ).fetchone()
        with s.tx("N", "dispatch:" + attempt):
            pass
        item = self.sup.call(
            "CREATE",
            s.epoch,
            s.head(),
            exec=x,
            request=r,
            deadline=deadline,
            commit_pos=pos,
            launch_digest=permit[0],
        )
        if item["state"] == "running":
            with s.tx("N", "running"):
                sql = "UPDATE admissions SET state='running' WHERE execution_id=? AND owner_epoch=? AND state='committed'"
                cas(s.sql(sql, (x, s.epoch)))
        result = self.finish(p, start, self.wait(item))
        self.dirty = False
        self.flush()
        return result

    def verify(self, raw: bytes, connection: socket.socket) -> Data:
        if self.tls:
            if not isinstance(connection, ssl.SSLSocket):
                raise ValueError("mTLS required")
            require(
                sha(connection.getpeercert(True) or b"") == self.config["client_sha256"].lower()
            )
        try:
            return self.pool.submit(self.execute, raw).result()
        except sqlite3.IntegrityError as exc:
            raise ValueError("duplicate") from exc

    def close(self):
        self.pool.submit(self.s.db.close).result()
        self.pool.shutdown()
