"""Loopback integration, not a claim of VM isolation or public enrollment.

The issuer authorizes a profile, not an MCP attempt. The coordinator here binds
its redemption request to the revealed patch and the usage result to the bundle.
Settlement accounts for work, NOT approval. Only the independent audit votes.
The sample checker is real; VM metadata, hostile runs and usage counters are
fixture data. Never count the unsigned MCP local-process receipt as a vote.
"""

from __future__ import annotations

import json
import shlex
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from threading import Event, Thread
from typing import Any

import pytest

import test_jobticket_e2e_crash as http
from swarmlab.cluster import witness_quorum_audit as audit
from swarmlab.cluster.evidence_outbox import Outbox
from swarmlab.cluster.redemption import Store
from swarmlab.cluster.supervisor import SupervisorClient, SupervisorServer
from swarmlab.cluster.ticket_verify import Pin, admit
from swarmlab.cluster.witness_admission import (
    AdmissionTiming,
    AdmittedWitnessClient,
    WitnessAdmissionError,
    WitnessAdmissionGate,
)
from swarmlab.contracts import Attempt, EvidenceLevel, SandboxKind, Verdict, VerificationReceipt
from swarmlab.contracts.hashing import canonical_sha256, sha256_text
from swarmlab.contracts.ticket import decode, digest, ticket_id
from swarmlab.core.multi_host_witness_quorum import retry_post
from swarmlab.harness.live_agent import RemoteWorkerClient, WorkerError, WorkerProtocolError
from swarmlab.mcp.witness import sample_witness
from test_jobticket_codec import load
from test_jobticket_issuer import OWNER, POLICY, SPEC, T, pub
from test_jobticket_redemption import Signer
from test_mcp_server import GOLOMB, RULER_55, Clock, make_service, ruler_patch, submit
from test_witness_admission import Worker
from test_witness_quorum_audit import DAEMONS, KEYS, ROOTFS, _write_receipts
from witness_signing import seal, sign_receipt

PROBLEM = GOLOMB.verification_problem
COMMAND = shlex.join(PROBLEM.verifier.command)


def open_node(ledger: http.Integration) -> None:
    root = ledger.path.parent
    sup = SupervisorClient(root / "sock", bytes(32))
    e = load("e1")
    store = Store(
        root / "node.db", e["inc"], sup.floor, sup, Signer("evidence"), e["kid"], lambda: ledger.now
    )
    ledger.addCleanup(store.db.close)

    def prefix(pos: tuple[int, str]) -> None:
        row = store.sql("SELECT chain FROM journal_chain WHERE lsn=?", (pos[0],)).fetchone()
        assert row and row[0] == pos[1]

    sup.prefix = prefix
    sup.current = store.head
    out = Outbox(store, {(T["iss"], ledger.ack.kid): pub("ack")})
    out.prefix(ledger.call(http.NODE + "hw")["hw"])
    store.takeover("boot", sup.boot, lambda head: head == sup.cp)
    ledger.s, ledger.out = store, out


@pytest.fixture
def job(tmp_path: Path) -> Iterator[tuple[http.Integration, Attempt]]:
    with closing(make_service(tmp_path, Clock())) as service:
        response = submit(service, ruler_patch(RULER_55))
        assert response["status"] == "verified"
        sub = service.store.find(submission_id=str(response["submission_id"]))
        assert sub and sub.attempt_json
        attempt = Attempt.model_validate_json(sub.attempt_json)
    ledger = http.Integration()
    try:
        ledger.setUp()
        ledger.start()
        ledger.replies = []
        wire = ledger.call("/swarmlab/grants", SPEC, role="agent")["ticket"]
        tid = ticket_id(decode(wire)[0])
        request = load("r1") | dict(ticket=tid, patch_sha256=sha256_text(attempt.patch_diff))
        ledger.now += 2
        pin = Pin(pub("ticket"), 0, T["exp"], T["exp"], "active", "ticket", POLICY)
        pins = {(T["iss"], T["kid"]): pin}
        p = admit(wire, pins, POLICY, OWNER, request, ledger.now)
        root = ledger.path.parent
        server = SupervisorServer(
            root / "sock",
            root / "supervisor.db",
            load("e1")["inc"],
            bytes(32),
            ("/bin/false",),
            allow_unverified_host_for_tests=True,
        )
        thread = Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        ledger.addCleanup(server.server_close)
        ledger.addCleanup(thread.join)
        ledger.addCleanup(server.shutdown)
        open_node(ledger)
        handle = attempt.attempt_id[:32]
        ledger.s.hold(p, request, handle)
        evidence = ledger.s.commit(
            p,
            handle,
            load("e1")["exec"],
            lambda grant, r: admit(wire, pins, POLICY, OWNER, r, ledger.now) == grant,
        )
        assert ledger.out.step(ledger.peer) == {digest("sce1", decode(evidence, "sce1")[0])}
        yield ledger, attempt
    finally:
        # unittest records cleanup errors instead of raising them.
        assert ledger.doCleanups() is True


class Host(Worker):
    """Loopback VM boundary. Keep signed evidence separate from the HTTP envelope."""

    def __init__(self, root: Path, index: int, attempt: Attempt, fault: str):
        super().__init__(f"host-{index}", root, daemon_id=DAEMONS[index])
        self.index = index
        self.attempt = attempt
        self.fault = fault
        self.posts: list[dict[str, Any]] = []
        self.receipts: list[VerificationReceipt] = []
        self.release = Event()
        self.release.set()
        self.busy = int(fault == "busy")

    def route(self, method: str, path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        status, data = super().route(method, path, body)
        if path != "/v1/verify":
            return status, data
        self.posts.append(body)
        if status != 200:
            return status, data
        assert (body["base_sha"], body["patch"], body["verify_cmd"]) == (
            self.attempt.base_sha,
            self.attempt.patch_diff,
            COMMAND,
        )
        local = sample_witness()(PROBLEM, self.attempt)
        assert local.verdict == Verdict.PASS and local.metric_value == 55
        draft = local.model_copy(
            update=dict(
                daemon_id=self.daemon_id,
                environment_digest=self.environment_digest,
                security_acceptance=True,
                sandbox_kind=SandboxKind.OPENSWARM_FIRECRACKER,
                evidence_level=EvidenceLevel.VERIFIED_ORACLE,
                allow_unsandboxed_reason=None,
            )
        )
        self.receipts.append(
            sign_receipt(
                draft,
                PROBLEM,
                self.attempt,
                key=KEYS[self.index],
                nonce=body["request_nonce"],
                run_id=data["runner_receipt"]["run_id"],
            )
        )
        if self.fault == "ambiguous":
            return 503, {"error": "lost response after execution"}
        if self.fault == "drift":
            data["patch_sha256"] = "0" * 64
        return status, data


def replay(root: Path, host: Host) -> VerificationReceipt:
    timings: list[AdmissionTiming] = []
    client = AdmittedWitnessClient(
        RemoteWorkerClient(host.url),
        gate=WitnessAdmissionGate(root / "gate"),
        host=host.node,
        daemon_id=host.daemon_id,
        group="external",
        timeout_s=15,
        on_timing=timings.append,
    )
    a = host.attempt
    result = client.verify(None, a.base_sha, a.patch_diff, COMMAND, timeout_s=15, vcpus=1)
    assert timings[0].retries_429 == int(host.fault == "busy")
    (receipt,) = host.receipts
    assert receipt.run_id == result.run_id
    return receipt


@pytest.mark.parametrize("fault", ["ambiguous", "drift"])
def test_no_resend_after_execution(
    tmp_path: Path, job: tuple[http.Integration, Attempt], fault: str
) -> None:
    ledger, attempt = job
    host = Host(tmp_path, 0, attempt, fault)
    host.start()
    try:
        with pytest.raises(WitnessAdmissionError) as failed:
            replay(tmp_path, host)
        cause = failed.value.__cause__
        assert isinstance(cause, WorkerError)
        if fault == "ambiguous":
            assert cause.status == 503 and "HTTP 503" in str(failed.value)
            assert not isinstance(cause, WorkerProtocolError)
        else:
            assert "Witness result differs from booking" in str(failed.value)
            assert isinstance(cause, WorkerProtocolError)
        assert len(host.posts) == len(host.receipts) == 1
        assert ledger.s.sql("SELECT state FROM admissions").fetchone()[0] == "committed"
    finally:
        host.stop()


def test_external_quorum_and_recovery(
    tmp_path: Path, job: tuple[http.Integration, Attempt]
) -> None:
    ledger, attempt = job
    fleet = {}
    receipts: list[VerificationReceipt] = []
    for i, operator in enumerate(("west", "west", "east")):
        host = Host(tmp_path, i, attempt, "busy" if i == 2 else "")
        fleet[host.daemon_id] = dict(
            host_id=host.node,
            operator_id=operator,
            pubkey_hex=KEYS[i].public_key_hex,
            rootfs_sha256=ROOTFS,
            active=True,
        )
        host.start()
        try:
            receipts.append(replay(tmp_path, host))
            if i == 2:
                first, second = host.posts
                assert first["request_nonce"] != second["request_nonce"]
                assert first | {"request_nonce": second["request_nonce"]} == second
        finally:
            host.stop()
    path = tmp_path / "registry.json"
    path.write_text(json.dumps(fleet))
    path.chmod(0o600)
    registry = audit.load_registry(path)
    bundle = audit.load_bundle(_write_receipts(tmp_path / "bundle", *receipts))
    same = audit.audit(receipts[:2], registry)
    assert same.verdict == "QUORUM_INCOMPLETE" and same.groups[0].votes == 1
    assert not same.excluded and not same.groups[0].refusals
    assert "OPERATOR_COUNTED_ONCE" in same.groups[0].remarks
    forged = seal(receipts[1].model_copy(update={"metric_value": 54.0}))
    tampered = audit.audit([receipts[0], receipts[2], forged], registry)
    assert tampered.verdict == "QUORUM_REFUSED"
    assert "SIGNATURE_INVALID" in tampered.groups[0].refusals
    report = audit.audit(bundle, registry)
    assert report.verdict == "QUORUM_VERIFIED" and report.groups[0].votes == 2
    assert {r.attempt_id for r in bundle} == {attempt.attempt_id}
    tid = ledger.s.sql("SELECT ticket_id FROM admissions").fetchone()[0]
    usage = load("u1") | dict(
        ticket=tid, result=canonical_sha256(sorted(r.receipt_id for r in bundle))
    )
    ledger.now = load("d1")["ts"]
    ledger.s.finalize(usage, Signer("receipt"))
    (pending,) = ledger.out.batch().values()
    assert pending["kind"] == "receipt"

    def lost(
        anchor: dict[str, Any] | None, head: tuple[int, str], objects: list[str]
    ) -> dict[str, Any]:
        assert objects == [pending["wire"]]
        ledger.peer(anchor, head, objects)
        raise TimeoutError

    with pytest.raises(TimeoutError):
        ledger.out.step(lost)
    decision = ledger.replies[-1]["results"][0]["d"]
    ledger.s.db.close()
    old_port = ledger.port
    ledger.restart()
    ledger.start()  # The server binds its issuer once, so recovery needs a new server too.
    assert ledger.port != old_port
    open_node(ledger)
    (retry,) = ledger.out.batch().values()
    assert retry["wire"] == pending["wire"]
    assert not ledger.out.step(ledger.peer)
    assert not ledger.out.batch()
    assert ledger.s.sql("SELECT ack FROM outbox WHERE kind='receipt'").fetchone()[0] == decision
    assert ledger.rows("SELECT state FROM tickets") == [("settled",)]
    assert ledger.s.sql("SELECT state FROM admissions").fetchone()[0] == "settled"
    assert ledger.call(f"/swarmlab/tickets/{tid}/decision")["d"] == decision
    assert not ledger.out.step(ledger.peer)
    assert ledger.replies[-1]["results"] == []


def test_rebook_after_explicit_refusal(
    tmp_path: Path, job: tuple[http.Integration, Attempt]
) -> None:
    """After a 429, explicitly release west, then book east with a fresh nonce.

    The test drives both steps. It does not cover automatic failover between hosts.
    """
    ledger, attempt = job
    west = Host(tmp_path, 0, attempt, "busy")
    east = Host(tmp_path, 2, attempt, "")
    west.start()
    try:
        with (
            WitnessAdmissionGate(tmp_path / "gate").acquire(
                west.node, group="external", timeout_s=5
            ),
            pytest.raises(WorkerError) as refused,
        ):
            RemoteWorkerClient(west.url).verify(
                None, attempt.base_sha, attempt.patch_diff, COMMAND, timeout_s=15, vcpus=1
            )
        error = refused.value
        assert retry_post(error.status, isinstance(error, WorkerProtocolError))
        assert not west.receipts
    finally:
        west.stop()
    east.start()
    try:
        receipt = replay(tmp_path, east)
        assert receipt.daemon_id == east.daemon_id and receipt.attempt_id == attempt.attempt_id
        (before,) = west.posts
        (after,) = east.posts
        assert before["request_nonce"] != after["request_nonce"]
        assert before | {"request_nonce": after["request_nonce"]} == after
        assert ledger.rows("SELECT COUNT(*) FROM tickets") == [(1,)]
        assert ledger.s.sql("SELECT COUNT(*) FROM permits").fetchone()[0] == 1
    finally:
        east.stop()
