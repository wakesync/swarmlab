"""User-facing MCP server prototype: protocol, commit-reveal, screening, scoring, isolation."""

from __future__ import annotations

import http.client
import json
import math
import multiprocessing
import os
import socket
import sqlite3
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from swarmlab.cluster.ed25519 import generate_keypair
from swarmlab.contracts import (
    Attempt,
    EvidenceLevel,
    MetricDirection,
    ProblemSpec,
    Verdict,
    VerificationReceipt,
    compute_receipt_id,
)
from swarmlab.mcp import demo
from swarmlab.mcp.__main__ import main as mcp_main
from swarmlab.mcp.attested import AttestedEval, AttestedEvalImporter, seal_attested_eval
from swarmlab.mcp.demo import Json, StdioClient, items, make_diff, obj
from swarmlab.mcp.models import (
    BountySpec,
    ClaimLeaseArgs,
    CommitPatchArgs,
    GetReceiptArgs,
    LeaderboardArgs,
    Limits,
    ListBountiesArgs,
    McpError,
    SubmitPatchArgs,
)
from swarmlab.mcp.prescreen import commit_hash, screen_patch
from swarmlab.mcp.receipts import KEY_FILE, McpReceipt, log_improvement, verify_receipt
from swarmlab.mcp.server import MAX_MESSAGE_BYTES, McpHttpServer, McpSession
from swarmlab.mcp.service import DATABASE_FILE, BountyService
from swarmlab.mcp.witness import (
    SAMPLE_BOUNTIES,
    SAMPLE_CHECKERS,
    DataOnlyWitness,
    WitnessBackend,
    sample_witness,
)

GOLOMB = SAMPLE_BOUNTIES[0]
SIDON = SAMPLE_BOUNTIES[1]
PATH = GOLOMB.problem.allowed_paths[0]
BASE = GOLOMB.base_files[PATH]
RULER_70 = "0 1 4 13 28 33 47 54 64 70\n"
RULER_55 = "0 1 6 10 23 26 34 41 53 55\n"
NONCE = "n" * 32
FAKE_SECRET = "gh" + "p_" + "A1b2C3d4" * 5


class Clock:
    def __init__(self) -> None:
        self.now = 1_800_000_000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


def make_service(
    path: Path,
    clock: Clock,
    witness: WitnessBackend | None = None,
    limits: Limits | None = None,
    runner_keys: tuple[str, ...] = (),
) -> BountyService:
    return BountyService(
        path / "state",
        SAMPLE_BOUNTIES,
        witness or sample_witness(),
        principal=None,
        limits=limits,
        attested_runner_keys=runner_keys,
        clock=clock,
    )


@pytest.fixture
def service(tmp_path: Path, clock: Clock) -> BountyService:
    return make_service(tmp_path, clock)


def ruler_patch(marks: str) -> str:
    return make_diff(PATH, BASE, marks)


def claim(service: BountyService, who: str = "alice", bounty: BountySpec = GOLOMB) -> str:
    args = ClaimLeaseArgs(bounty_id=bounty.bounty_id, contributor_id=who)
    return str(service.claim_lease(args)["lease_id"])


def commit(service: BountyService, lease: str, patch: str, who: str = "alice") -> Json:
    digest = commit_hash(patch, NONCE, lease, who)
    return service.commit_patch(
        CommitPatchArgs(lease_id=lease, contributor_id=who, commit_hash=digest)
    )


def reveal(
    service: BountyService, lease: str, patch: str, who: str = "alice", nonce: str = NONCE
) -> Json:
    return service.submit_patch(
        SubmitPatchArgs(lease_id=lease, contributor_id=who, patch_diff=patch, nonce=nonce)
    )


def submit(
    service: BountyService, patch: str, who: str = "alice", bounty: BountySpec = GOLOMB
) -> Json:
    lease = claim(service, who, bounty)
    commit(service, lease, patch, who)
    return reveal(service, lease, patch, who)


def refused(code: str, call: Callable[[], object]) -> None:
    with pytest.raises(McpError) as caught:
        call()
    assert caught.value.code == code


# --- protocol -----------------------------------------------------------------


@pytest.mark.slow
def test_stdio_round_trip_and_protocol_errors(tmp_path: Path) -> None:
    with StdioClient(tmp_path / "state") as client:

        def code(line: bytes) -> object:
            client.send_raw(line)
            return obj(client.read()["error"])["code"]

        assert obj(client.request("tools/list")["error"])["code"] == -32002
        assert client.request("ping")["result"] == {}
        assert obj(client.request("initialize")["error"])["code"] == -32602
        hello = client.request("initialize", {"protocolVersion": "1999-01-01"})
        assert obj(hello["result"])["protocolVersion"] == "2025-06-18"
        # A notification gets no reply, so the next line read answers the next request.
        client.notify("notifications/initialized")
        tools = items(obj(client.request("tools/list")["result"])["tools"])
        assert {str(t["name"]) for t in tools} == {
            "swarmlab_list_bounties",
            "swarmlab_claim_lease",
            "swarmlab_commit_patch",
            "swarmlab_submit_patch",
            "swarmlab_get_receipt",
            "swarmlab_leaderboard",
        }
        assert all(obj(t["inputSchema"])["additionalProperties"] is False for t in tools)

        assert code(b"{not json") == -32700
        assert code(b'{"jsonrpc":"2.0","id":1,"id":2,"method":"ping"}') == -32700
        assert code(b"[" * 200_000) == -32700
        assert code(b"[]") == -32600
        assert code(b'{"jsonrpc":"2.0","id":null,"method":"ping"}') == -32600
        assert code(b" " * (MAX_MESSAGE_BYTES + 10) + b"{}") == -32600
        assert obj(client.request("resources/list")["error"])["code"] == -32601
        unknown = client.request("tools/call", {"name": "nope", "arguments": {}})
        assert obj(unknown["error"])["code"] == -32602
        assert client.request("ping")["result"] == {}


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("swarmlab_claim_lease", {"bounty_id": "golomb-ruler-10"}),
        ("swarmlab_claim_lease", {"bounty_id": "golomb-ruler-10", "contributor_id": "a|b|c"}),
        (
            "swarmlab_claim_lease",
            {"bounty_id": "golomb-ruler-10", "contributor_id": "alice", "model_id": "gpt"},
        ),
        ("swarmlab_leaderboard", {"track": "everything"}),
        ("swarmlab_leaderboard", {"track": "open_arena", "limit": "5"}),
        ("swarmlab_leaderboard", {"track": "open_arena", "limit": True}),
        ("swarmlab_get_receipt", {}),
        ("swarmlab_list_bounties", []),
    ],
)
def test_bad_arguments_are_refused(service: BountyService, tool: str, arguments: object) -> None:
    session = McpSession(service, require_initialize=False)
    message = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": tool, "arguments": arguments},
    }
    reply = session.handle(json.dumps(message).encode())
    assert reply is not None
    assert obj(reply["error"])["code"] == -32602


def test_argument_errors_do_not_echo_values(service: BountyService) -> None:
    session = McpSession(service, require_initialize=False)
    arguments = {"bounty_id": "golomb-ruler-10", "contributor_id": FAKE_SECRET + " "}
    message = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "swarmlab_claim_lease", "arguments": arguments},
    }
    assert FAKE_SECRET not in json.dumps(session.handle(json.dumps(message).encode()))


def test_http_bridge_checks_token_host_and_origin(service: BountyService) -> None:
    with pytest.raises(ValueError, match="bearer token"):
        McpHttpServer(("0.0.0.0", 0), service, None)
    ping = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"})
    plain = {"Content-Type": "application/json"}
    token = "t" * 32

    def status(server: McpHttpServer, path: str, headers: dict[str, str]) -> int:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
        try:
            conn.request("POST", path, ping, headers)
            return conn.getresponse().status
        finally:
            conn.close()

    for auth in (None, token):
        with McpHttpServer(("127.0.0.1", 0), service, auth) as server:
            thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
            thread.start()
            try:
                if auth is None:
                    assert status(server, "/mcp", plain) == 200
                    assert status(server, "/other", plain) == 404
                    assert status(server, "/mcp", {**plain, "Host": "evil.example"}) == 403
                    assert (
                        status(server, "/mcp", {**plain, "Origin": "https://evil.example"}) == 403
                    )
                    assert status(server, "/mcp", {"Content-Type": "text/plain"}) == 415
                else:
                    assert status(server, "/mcp", plain) == 401
                    good = {**plain, "Authorization": f"Bearer {token}"}
                    assert status(server, "/mcp", good) == 200
            finally:
                server.shutdown()
                thread.join()


# --- commit-reveal --------------------------------------------------------------


def test_reveal_must_match_the_commitment(service: BountyService) -> None:
    patch = ruler_patch(RULER_55)
    lease = claim(service)
    refused("not_committed", lambda: reveal(service, lease, patch))
    commit(service, lease, patch)
    refused("commitment_mismatch", lambda: reveal(service, lease, patch, nonce="x" * 32))
    refused("commitment_mismatch", lambda: reveal(service, lease, ruler_patch(RULER_70)))
    # A failed reveal does not consume the commitment.
    assert reveal(service, lease, patch)["status"] == "verified"


def test_lease_and_commitment_belong_to_one_contributor(service: BountyService) -> None:
    patch = ruler_patch(RULER_55)
    lease = claim(service)
    commit(service, lease, patch)
    refused("unknown_lease", lambda: commit(service, lease, patch, "mallory"))
    refused("unknown_lease", lambda: reveal(service, lease, patch, "mallory"))
    # Copying the hash itself onto another lease fails too.
    stolen = commit_hash(patch, NONCE, lease, "alice")
    other = claim(service, "mallory")
    args = CommitPatchArgs(lease_id=other, contributor_id="mallory", commit_hash=stolen)
    refused("commitment_reused", lambda: service.commit_patch(args))


def test_duplicate_commit_and_replayed_reveal(service: BountyService) -> None:
    patch = ruler_patch(RULER_55)
    lease = claim(service)
    assert commit(service, lease, patch)["newly_recorded"] is True
    assert commit(service, lease, patch)["newly_recorded"] is False
    refused("already_committed", lambda: commit(service, lease, ruler_patch(RULER_70)))
    first = reveal(service, lease, patch)
    assert reveal(service, lease, patch) == first
    refused("already_committed", lambda: commit(service, lease, patch))
    rows = items(service.leaderboard(LeaderboardArgs(track="open_arena"))["rows"])
    assert [row["verified_passes"] for row in rows] == [1]


def test_expired_lease_is_refused(service: BountyService, clock: Clock) -> None:
    patch = ruler_patch(RULER_55)
    uncommitted, committed = claim(service), claim(service)
    commit(service, committed, patch)
    clock.now += Limits().lease_seconds
    refused("lease_expired", lambda: commit(service, uncommitted, patch))
    refused("lease_expired", lambda: reveal(service, committed, patch))


def test_lease_caps_and_hourly_quota(tmp_path: Path, clock: Clock) -> None:
    limits = Limits(active_leases_per_contributor=1, active_leases_total=2, claims_per_hour=3)
    service = make_service(tmp_path, clock, limits=limits)
    claim(service)
    refused("lease_limit", lambda: claim(service))
    claim(service, "bob")
    refused("server_busy", lambda: claim(service, "carol"))
    refused("lease_limit", lambda: claim(service))
    refused("rate_limited", lambda: claim(service))
    clock.now += 3601
    claim(service)


def test_stranger_cannot_burn_a_submission_quota(tmp_path: Path, clock: Clock) -> None:
    service = make_service(tmp_path, clock, limits=Limits(submissions_per_hour=1))
    patch = ruler_patch(RULER_55)
    lease = claim(service)
    commit(service, lease, patch)
    for _ in range(3):
        refused("unknown_lease", lambda: reveal(service, "lease_" + "0" * 48, patch))
    assert reveal(service, lease, patch)["status"] == "verified"


def test_deposit_ledger_can_refuse(tmp_path: Path, clock: Clock) -> None:
    class Closed:
        def refusal(self, contributor_id: str, action: str) -> str | None:
            return f"{contributor_id} has no deposit for {action}"

    service = BountyService(
        tmp_path / "state",
        SAMPLE_BOUNTIES,
        sample_witness(),
        principal="alice",
        deposits=Closed(),
        clock=clock,
    )
    refused("deposit_required", lambda: claim(service))


# --- screening ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("patch", "reason"),
    [
        (make_diff("verifier/check.py", "a\n", "b\n"), "frozen path"),
        (make_diff("src/other.py", "a\n", "b\n"), "outside allowed paths"),
        (make_diff("../escape.txt", "a\n", "b\n"), "unsafe path"),
        (make_diff("/etc/passwd", "a\n", "b\n"), "unsafe path"),
        ("GIT binary patch\nliteral 4\n", "binary patch"),
        (f"Binary files a/{PATH} and b/{PATH} differ\n", "binary patch"),
        ("just some text\n", "malformed diff"),
        (ruler_patch("0 1\n" * 100_000), "oversized patch"),
        (ruler_patch(f"token = {FAKE_SECRET}\n"), "possible credential"),
    ],
)
def test_prescreen_rejects_before_the_witness(
    tmp_path: Path, clock: Clock, patch: str, reason: str
) -> None:
    def never(problem: ProblemSpec, attempt: Attempt, /) -> VerificationReceipt:
        raise AssertionError("the Witness must not see a screened-out patch")

    service = make_service(tmp_path, clock, witness=never)
    result = submit(service, patch)
    receipt = obj(result["receipt"])
    assert (result["status"], receipt["verdict"]) == ("rejected", "rejected_hostile")
    assert reason in str(receipt["failure_reason"])
    assert result["signature_valid"] is True
    # Rejected patch text, which may hold a credential, is never written to disk.
    for name in (DATABASE_FILE, DATABASE_FILE + "-wal"):
        path = tmp_path / "state" / name
        assert not path.exists() or FAKE_SECRET.encode() not in path.read_bytes()


def test_clean_patch_passes_the_screen() -> None:
    assert screen_patch(ruler_patch(RULER_55), GOLOMB.problem, 256 * 1024).ok


def test_contributor_id_may_not_be_a_credential(service: BountyService) -> None:
    refused("invalid_contributor", lambda: claim(service, FAKE_SECRET))


# --- scoring --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("direction", "a", "b", "c"),
    [(MetricDirection.MINIMIZE, 80.0, 70.0, 55.0), (MetricDirection.MAXIMIZE, 8.0, 9.0, 10.0)],
)
def test_log_improvement_is_additive(
    direction: MetricDirection, a: float, b: float, c: float
) -> None:
    split = log_improvement(direction, a, b) + log_improvement(direction, b, c)
    assert math.isclose(split, log_improvement(direction, a, c), rel_tol=1e-12)
    assert log_improvement(direction, c, a) == 0.0
    for bad in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="finite metrics"):
            log_improvement(direction, a, bad)


def test_splitting_an_improvement_earns_nothing_extra(tmp_path: Path, clock: Clock) -> None:
    def total(name: str, rulers: tuple[str, ...]) -> float:
        service = make_service(tmp_path / name, clock)
        for marks in rulers:
            assert submit(service, ruler_patch(marks))["status"] == "verified"
        rows = items(service.leaderboard(LeaderboardArgs(track="open_arena"))["rows"])
        return float(str(rows[0]["log_improvement_score"]))

    split, whole = total("split", (RULER_70, RULER_55)), total("whole", (RULER_55,))
    assert math.isclose(split, whole, rel_tol=1e-12)
    assert math.isclose(whole, math.log(80 / 55), rel_tol=1e-12)


def test_copies_and_regressions_score_zero(service: BountyService) -> None:
    assert obj(submit(service, ruler_patch(RULER_55))["receipt"])["marginal_delta"] == 25.0
    for who, marks in (("bob", RULER_55), ("carol", RULER_70)):
        receipt = obj(submit(service, ruler_patch(marks), who)["receipt"])
        assert receipt["log_improvement_score"] == 0.0
        assert receipt["verdict"] == ("fail" if who == "bob" else "pass")
        assert receipt["baseline_metric"] == 55.0


def test_maximize_bounty_and_invalid_solution(service: BountyService) -> None:
    path = SIDON.problem.allowed_paths[0]
    base = SIDON.base_files[path]
    better = make_diff(path, base, "1 2 7 11 24 27 35 42 54 56\n")
    receipt = obj(submit(service, better, bounty=SIDON)["receipt"])
    assert receipt["candidate_metric"] == 10.0
    assert math.isclose(float(str(receipt["log_improvement_score"])), math.log(10 / 8))
    bad = submit(service, make_diff(path, base, "1 2 3 4\n"), bounty=SIDON)
    assert (bad["status"], obj(bad["receipt"])["verdict"]) == ("rejected", "fail")
    best = {b["bounty_id"]: b["current_best"] for b in list_bounties(service)}
    assert best == {"golomb-ruler-10": 80.0, "sidon-set-64": 10.0}


def list_bounties(service: BountyService) -> list[Json]:
    return items(service.list_bounties(ListBountiesArgs())["bounties"])


def test_concurrent_identical_results_are_credited_once(service: BountyService) -> None:
    patch = ruler_patch(RULER_55)
    names = [f"worker-{i}" for i in range(6)]
    leases = {who: claim(service, who) for who in names}
    for who, lease in leases.items():
        commit(service, lease, patch, who)

    def go(who: str) -> Json:
        return reveal(service, leases[who], patch, who)

    with ThreadPoolExecutor(6) as pool:
        results = list(pool.map(go, names))
    results = [
        service.get_receipt(GetReceiptArgs(submission_id=str(r["submission_id"]))) for r in results
    ]
    scores = [float(str(obj(r["receipt"])["log_improvement_score"])) for r in results]
    assert sum(score > 0 for score in scores) == 1


# --- Witness boundary -----------------------------------------------------------


def test_witness_crash_is_retried_after_restart(tmp_path: Path, clock: Clock) -> None:
    def broken(problem: ProblemSpec, attempt: Attempt, /) -> VerificationReceipt:
        raise RuntimeError("the Witness host went away")

    first = submit(make_service(tmp_path, clock, witness=broken), ruler_patch(RULER_55))
    assert (first["status"], first["receipt"]) == ("queued", None)
    restarted = make_service(tmp_path, clock)
    assert restarted.recover() == 1
    done = restarted.get_receipt(GetReceiptArgs(submission_id=str(first["submission_id"])))
    assert done["status"] == "verified"
    assert restarted.recover() == 0


def test_repeated_witness_failure_ends_in_an_error_receipt(tmp_path: Path, clock: Clock) -> None:
    def broken(problem: ProblemSpec, attempt: Attempt, /) -> VerificationReceipt:
        raise RuntimeError("still down")

    service = make_service(tmp_path, clock, witness=broken)
    first = submit(service, ruler_patch(RULER_55))
    service.recover()
    service.recover()
    done = service.get_receipt(GetReceiptArgs(submission_id=str(first["submission_id"])))
    assert (done["status"], obj(done["receipt"])["verdict"]) == ("rejected", "error")


@pytest.mark.parametrize(
    "update",
    [
        {"attempt_id": "f" * 64},
        {"problem_id": "sidon-set-64"},
        {"evidence_level": EvidenceLevel.VERIFIED_ORACLE},
        {"security_acceptance": True},
        {"metric_value": 0.0},
        {"metric_value": math.inf},
        {"metrics": {"ruler_length": math.nan}},
    ],
)
def test_untrustworthy_witness_receipt_earns_nothing(
    tmp_path: Path, clock: Clock, update: dict[str, object]
) -> None:
    honest = sample_witness()

    def lying(problem: ProblemSpec, attempt: Attempt, /) -> VerificationReceipt:
        changed = honest(problem, attempt).model_copy(update=update)
        if changed.metric_value == math.inf or math.nan in changed.metrics.values():
            return changed
        return changed.model_copy(update={"receipt_id": compute_receipt_id(changed)})

    service = make_service(tmp_path, clock, witness=lying)
    result = submit(service, ruler_patch(RULER_55))
    assert obj(result["receipt"])["verdict"] == Verdict.ERROR.value
    assert list_bounties(service)[0]["current_best"] == 80.0


def test_receipts_do_not_overstate_the_sandbox(service: BountyService) -> None:
    receipt = obj(submit(service, ruler_patch(RULER_55))["receipt"])
    assert receipt["sandbox_kind"] == "local_process"
    assert receipt["security_acceptance"] is False
    rows = items(service.leaderboard(LeaderboardArgs(track="open_arena"))["rows"])
    assert (rows[0]["frontier_advances"], rows[0]["security_accepted_advances"]) == (1, 0)


# --- receipts and keys ----------------------------------------------------------


def test_receipt_signature_and_tampering(service: BountyService) -> None:
    receipt = obj(submit(service, ruler_patch(RULER_55))["receipt"])
    key = service.public_key_hex
    assert verify_receipt(receipt, key)
    assert not verify_receipt(receipt, generate_keypair().public_key_hex)
    assert not verify_receipt({k: v for k, v in receipt.items() if k != "track"}, key)
    assert not verify_receipt({**receipt, "security_acceptance": "false"}, key)
    assert not verify_receipt(
        {**receipt, "log_improvement_score": str(receipt["log_improvement_score"])}, key
    )
    changes: Json = {
        "receipt_id": "0" * 64,
        "contributor_id": "mallory",
        "candidate_metric": 1.0,
        "log_improvement_score": 9.0,
        "security_acceptance": True,
        "verified_at_utc": "2020-01-01T00:00:00Z",
        "signature_b64": "AAAA",
    }
    for field, value in changes.items():
        assert not verify_receipt({**receipt, field: value}, key), field
    assert not verify_receipt({**receipt, "extra": 1}, key)
    by_id = service.get_receipt(GetReceiptArgs(receipt_id=str(receipt["receipt_id"])))
    assert by_id["receipt"] == receipt


def test_verify_receipt_command(
    service: BountyService, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    receipt = obj(submit(service, ruler_patch(RULER_55))["receipt"])
    path = tmp_path / "receipt.json"
    path.write_text(json.dumps(receipt))
    args = ["--verify-receipt", str(path), "--public-key", service.public_key_hex]
    assert mcp_main(args) == 0
    path.write_text('{"track":"open_arena",' + json.dumps(receipt)[1:])
    assert mcp_main(args) == 1
    path.write_text(json.dumps({**receipt, "contributor_id": "mallory"}))
    assert mcp_main(args) == 1
    assert capsys.readouterr().out.split() == ["valid", "INVALID", "INVALID"]


def test_key_file_is_private_and_bound_to_the_database(tmp_path: Path, clock: Clock) -> None:
    make_service(tmp_path, clock)
    key = tmp_path / "state" / KEY_FILE
    assert key.stat().st_mode & 0o777 == 0o600
    key.chmod(0o644)
    with pytest.raises(ValueError, match="0600"):
        make_service(tmp_path, clock)
    key.unlink()
    with pytest.raises(ValueError, match="does not match"):
        make_service(tmp_path, clock)


# --- leaderboard separation -----------------------------------------------------


def attested_record(model: str = "real-model") -> AttestedEval:
    return AttestedEval(
        record_id="0" * 64,
        model_id=model,
        bounty_id=GOLOMB.bounty_id,
        metric_value=55.0,
        log_improvement_score=math.log(80 / 55),
        evaluated_at_utc="2026-12-24T00:00:00Z",
        runner_public_key_hex="0" * 64,
        signature_b64="",
    )


def test_mcp_submissions_never_reach_attested_evals(service: BountyService) -> None:
    assert submit(service, ruler_patch(RULER_55), "gpt-spoof")["status"] == "verified"
    assert service.leaderboard(LeaderboardArgs(track="attested_evals"))["rows"] == []
    assert service.store.attested_json() == []
    # Even a bug in the server could not write there: its connections are denied.
    for statement in (
        "INSERT INTO attested_evals VALUES ('x', 'y')",
        "DELETE FROM attested_evals",
        "DROP TABLE attested_evals",
    ):
        with pytest.raises(sqlite3.DatabaseError), service.store._tx() as conn:
            conn.execute(statement)


def test_only_attested_runner_keys_can_write_evals(tmp_path: Path, clock: Clock) -> None:
    runner, stranger = generate_keypair(), generate_keypair()
    service = make_service(tmp_path, clock, runner_keys=(runner.public_key_hex,))
    importer = AttestedEvalImporter(service.store, [runner.public_key_hex])
    good = seal_attested_eval(attested_record(), runner)
    edited = good.model_copy(update={"model_id": "other"})
    for bad in (seal_attested_eval(attested_record(), stranger), edited):
        with pytest.raises(McpError, match="attested runner key"):
            importer.add(bad)
    importer.add(good)
    # A row forged directly in the database file is dropped when read.
    with sqlite3.connect(service.store.path) as conn:
        conn.execute("INSERT INTO attested_evals VALUES ('f', ?)", (edited.model_dump_json(),))
    conn.close()
    rows = items(service.leaderboard(LeaderboardArgs(track="attested_evals"))["rows"])
    assert [row["model_id"] for row in rows] == ["real-model"]
    assert service.leaderboard(LeaderboardArgs(track="open_arena"))["rows"] == []
    with pytest.raises(ValueError, match="cannot also be"):
        AttestedEvalImporter(service.store, [service.public_key_hex])


@pytest.mark.slow
def test_demo_passes(capsys: pytest.CaptureFixture[str]) -> None:
    assert demo.main() == 0
    assert "DEMO PASSED" in capsys.readouterr().out


def test_huge_hunk_is_rejected_before_queue(tmp_path: Path, clock: Clock) -> None:
    service = make_service(tmp_path, clock, limits=Limits(max_queued=1))
    patch = ruler_patch(RULER_55)
    bad = patch.replace("@@ -1", "@@ -" + "9" * 5000)
    result = submit(service, bad)
    assert result["status"] == "rejected"
    assert obj(result["receipt"])["verdict"] == Verdict.REJECTED_HOSTILE.value
    assert not service.store.queued()
    assert submit(service, patch)["status"] == "verified"


@pytest.mark.parametrize(
    "prefix",
    [
        b"POST /",
        b"POST /mcp HTTP/1.1\r\nX: ",
        b"POST /mcp HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 100\r\n\r\n",
    ],
)
def test_http_read_deadline(service: BountyService, prefix: bytes) -> None:
    class SingleSlot(McpHttpServer):
        max_connections = 1

    with SingleSlot(("127.0.0.1", 0), service, None, request_timeout_s=0.25) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        try:
            addr = ("127.0.0.1", server.server_address[1])
            with socket.create_connection(addr, timeout=2) as client:
                client.sendall(prefix)
                client.settimeout(0.04)
                for _ in range(20):
                    try:
                        response = client.recv(512)
                    except TimeoutError:
                        client.sendall(b"x")
                    else:
                        assert response.startswith(b"HTTP/1.1 408")
                        break
                else:
                    pytest.fail("read deadline not enforced")
            time.sleep(0.05)
            with socket.create_connection(addr, timeout=2) as client:
                client.sendall(b"GET / HTTP/1.1\r\n\r\n")
                assert client.recv(512).startswith(b"HTTP/1.1 405")
        finally:
            server.shutdown()
            thread.join()


def test_active_worker_survives_retries_and_clock_advance(tmp_path: Path, clock: Clock) -> None:
    entered, release = threading.Event(), threading.Event()
    calls: list[str] = []

    def slow(problem: ProblemSpec, attempt: Attempt, /) -> VerificationReceipt:
        calls.append(attempt.attempt_id)
        entered.set()
        assert release.wait(5)
        return sample_witness()(problem, attempt)

    svc = make_service(tmp_path, clock, slow, Limits(max_queued=1))
    patch = ruler_patch(RULER_55)
    lease = claim(svc)
    commit(svc, lease, patch)
    args = SubmitPatchArgs(lease_id=lease, contributor_id="alice", patch_diff=patch, nonce=NONCE)
    try:
        first = svc.submit_patch(args, background=True)
        assert entered.wait(2)
        clock.now += 301
        claim(svc, "bob")
        refused("queue_full", lambda: submit(svc, patch, "bob"))
        with ThreadPoolExecutor(4) as pool:
            replies = list(pool.map(svc.submit_patch, [args] * 4))
        assert all(
            r["status"] == "running" and r["submission_id"] == first["submission_id"]
            for r in replies
        )
    finally:
        release.set()
        svc.close()
    assert len(calls) == 1
    assert svc.store.current_best()[GOLOMB.bounty_id] == 55


def test_bound_principal(tmp_path: Path) -> None:
    svc = BountyService(tmp_path, SAMPLE_BOUNTIES, sample_witness(), principal="alice")
    for n in range(500):
        refused("unauthorized", lambda n=n: claim(svc, f"invented-{n}"))
    for _ in range(3):
        claim(svc)
    refused("lease_limit", lambda: claim(svc))


def test_priority_before_reveal(service: BountyService) -> None:
    patch = ruler_patch(RULER_55)
    lease = claim(service)
    commit(service, lease, patch)
    bob = submit(service, patch, "bob")
    assert bob["status"] == "pending" and bob["receipt"] is None
    assert obj(reveal(service, lease, patch)["receipt"])["marginal_delta"] == 25
    result = service.get_receipt(GetReceiptArgs(submission_id=str(bob["submission_id"])))
    assert obj(result["receipt"])["log_improvement_score"] == 0


def test_unaccepted_code_never_advances(tmp_path: Path) -> None:
    spec = GOLOMB.model_copy(update={"executes_code": True})
    svc = BountyService(tmp_path, [spec], sample_witness(), principal="alice")
    assert submit(svc, ruler_patch(RULER_55))["status"] == "rejected"
    assert svc.store.current_best()[spec.bounty_id] == 80


@pytest.mark.parametrize("who", ["alice", "bob"])
def test_timed_quorum_noise_and_duplicate_credit(tmp_path: Path, who: str) -> None:
    spec = GOLOMB.model_copy(update={"timed": True, "noise_floor_ratio": 0.02})
    values = iter([79.0, 79.0, 40.0, 75.0, 75.0, 75.0, 70.0, 70.0, 70.0])

    def noisy(problem: ProblemSpec, attempt: Attempt, /) -> VerificationReceipt:
        r = sample_witness()(problem, attempt).model_copy(update={"metric_value": next(values)})
        return r.model_copy(update={"receipt_id": compute_receipt_id(r)})

    svc = BountyService(tmp_path, [spec], noisy, principal=None)
    scores = [
        obj(submit(svc, ruler_patch(RULER_55), name)["receipt"])["marginal_delta"]
        for name in ("alice", who, who)
    ]
    assert scores == [0, 0, 0]
    assert svc.store.current_best()[spec.bounty_id] == 80
    assert next(values) == 75


def offline(problem: ProblemSpec, attempt: Attempt, /) -> VerificationReceipt:
    raise RuntimeError("offline")


def test_recover_running_and_fence(tmp_path: Path, clock: Clock) -> None:
    svc = make_service(tmp_path, clock, offline)
    submit(svc, ruler_patch(RULER_55))
    sub = svc.store.queued()[0]
    assert svc.store.start(sub, "dead", clock(), 1)
    old = svc.store.find(submission_id=sub.submission_id)
    assert old is not None
    clock.now += 2
    restarted = make_service(tmp_path, clock, limits=Limits(max_witness_attempts=4))
    restarted.expire(dispatch=False)
    assert restarted.store.start(restarted.store.queued()[0], "new", clock(), 1)

    def forbidden(best: float, eligible: bool) -> McpReceipt:
        pytest.fail("stale worker signed a result")

    assert (
        restarted.store.finalize(old, "running", GOLOMB, forbidden, None, clock()).worker_id
        == "new"
    )
    clock.now += 2
    assert restarted.recover() == 1
    assert restarted.store.current_best()[GOLOMB.bounty_id] == 55


def test_recover_long_queue(tmp_path: Path, clock: Clock) -> None:
    svc = make_service(tmp_path, clock, offline)
    ids = [submit(svc, ruler_patch(RULER_55 + " " * i + "\n"))["submission_id"] for i in range(3)]
    clock.now += 7200
    restarted = make_service(tmp_path, clock)
    assert restarted.recover() == 3
    for sid in ids:
        assert restarted.get_receipt(GetReceiptArgs(submission_id=str(sid)))["status"] == "verified"


def test_pending_frees_cap(tmp_path: Path, clock: Clock) -> None:
    svc = make_service(tmp_path, clock, limits=Limits(active_leases_per_contributor=1))
    patch = ruler_patch(RULER_55)
    commit(svc, claim(svc), patch)
    r = submit(svc, patch, "bob")
    assert r["status"] == "pending"
    claim(svc, "bob")
    clock.now += 61
    assert (
        svc.get_receipt(GetReceiptArgs(submission_id=str(r["submission_id"])))["status"]
        == "verified"
    )


@pytest.mark.parametrize("background", [True, False])
def test_retry_dispatch(tmp_path: Path, clock: Clock, background: bool) -> None:
    times: list[float] = []

    def flaky(problem: ProblemSpec, attempt: Attempt, /) -> VerificationReceipt:
        times.append(time.monotonic())
        if len(times) < 3:
            raise RuntimeError
        return sample_witness()(problem, attempt)

    svc = make_service(tmp_path, clock, flaky, Limits(retry_delay_ms=20))
    patch = ruler_patch(RULER_55)
    lease = claim(svc)
    commit(svc, lease, patch)
    if background:
        svc.submit_patch(
            SubmitPatchArgs(lease_id=lease, contributor_id="alice", patch_diff=patch, nonce=NONCE),
            background=True,
        )
        svc.close()
        assert times[1] - times[0] >= 0.02 and times[2] - times[1] >= 0.04
    else:
        assert [reveal(svc, lease, patch)["status"] for _ in range(3)] == [
            "queued",
            "queued",
            "verified",
        ]
    assert svc.store.current_best()[GOLOMB.bounty_id] == 55


def test_deadline_and_heartbeat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    release = threading.Event()

    def hung(problem: ProblemSpec, attempt: Attempt, /) -> VerificationReceipt:
        release.wait(5)
        return sample_witness()(problem, attempt)

    svc = BountyService(
        tmp_path, [GOLOMB.model_copy(update={"verification_seconds": 1})], hung, principal=None
    )
    beats: list[float] = []
    original = svc.store.heartbeat

    def flaky(lease: str, worker: str, now: float) -> None:
        beats.append(now)
        if len(beats) == 1:
            raise sqlite3.OperationalError("database is locked")
        original(lease, worker, now)

    monkeypatch.setattr(svc.store, "heartbeat", flaky)
    start = time.monotonic()
    try:
        r = submit(svc, ruler_patch(RULER_55))
        assert time.monotonic() - start < 3 and len(beats) >= 2
        assert obj(r["receipt"])["failure_reason"] == "Witness deadline exceeded"
    finally:
        release.set()
    assert svc.store.current_best()[GOLOMB.bounty_id] == 80


def test_fifth_job_waits_without_expiry(tmp_path: Path, clock: Clock) -> None:
    barrier = threading.Barrier(5)
    release = threading.Event()

    def busy(problem: ProblemSpec, attempt: Attempt, /) -> VerificationReceipt:
        if attempt.contributor_id != "user4":
            barrier.wait(timeout=5)
            release.wait(5)
        return sample_witness()(problem, attempt)

    svc = make_service(tmp_path, clock, busy)
    last: Json = {}
    try:
        for i in range(5):
            who = f"user{i}"
            patch = ruler_patch(RULER_55 if i == 4 else RULER_70)
            lease = claim(svc, who)
            commit(svc, lease, patch, who)
            last = svc.submit_patch(
                SubmitPatchArgs(lease_id=lease, contributor_id=who, patch_diff=patch, nonce=NONCE),
                background=True,
            )
        barrier.wait(timeout=5)
        clock.now += 1801
        query = GetReceiptArgs(submission_id=str(last["submission_id"]))
        assert svc.get_receipt(query)["status"] == "queued"
    finally:
        release.set()
        svc.close()
    assert svc.get_receipt(query)["status"] == "verified"
    assert svc.store.current_best()[GOLOMB.bounty_id] == 55


def crash_mid_witness(path: Path) -> None:
    def crash(problem: ProblemSpec, attempt: Attempt, /) -> VerificationReceipt:
        os._exit(42)

    submit(make_service(path, Clock(), crash), ruler_patch(RULER_55))


@pytest.mark.skipif(os.name != "posix", reason="local PID liveness check")
def test_restart_after_process_death(tmp_path: Path, clock: Clock) -> None:
    child = multiprocessing.get_context("spawn").Process(target=crash_mid_witness, args=(tmp_path,))
    child.start()
    child.join(10)
    if child.is_alive():
        child.kill()
        child.join()
    assert child.exitcode == 42
    restarted = make_service(tmp_path, clock)
    assert restarted.recover() == 1
    assert restarted.store.current_best()[GOLOMB.bounty_id] == 55


def test_pending_before_later_reveal(service: BountyService, clock: Clock) -> None:
    commit(service, claim(service), ruler_patch(RULER_70))
    clock.now += 5
    bob = submit(service, ruler_patch(RULER_55), "bob")
    assert bob["status"] == "pending"
    clock.now += 5
    lease = claim(service, "carol")
    patch = ruler_patch(RULER_70)
    commit(service, lease, patch, "carol")
    clock.now += 55
    later = obj(reveal(service, lease, patch, "carol")["receipt"])
    earlier = obj(
        service.get_receipt(GetReceiptArgs(submission_id=str(bob["submission_id"])))["receipt"]
    )
    assert (earlier["baseline_metric"], earlier["marginal_delta"]) == (80, 25)
    assert (later["baseline_metric"], later["marginal_delta"]) == (55, 0)


def test_same_pid_restart_and_crash_cap(tmp_path: Path, clock: Clock) -> None:
    svc = make_service(tmp_path, clock, offline)
    submit(svc, ruler_patch(RULER_55))
    sub = svc.store.queued()[0]
    assert svc.store.start(sub, f"{os.getpid()}:gone", clock(), 1800)
    peer = make_service(tmp_path, clock)
    peer.expire(dispatch=False)
    retry = peer.store.queued()[0]
    assert retry.witness_attempts == 2
    assert peer.store.start(retry, f"{os.getpid()}:gone2", clock(), 1800)
    assert peer.recover() == peer.recover() == 0
    result = peer.get_receipt(GetReceiptArgs(submission_id=sub.submission_id))
    assert result["status"] == "rejected" and result["signature_valid"]
    assert obj(result["receipt"])["verdict"] == "error"


def test_stale_peer_heartbeat(tmp_path: Path, clock: Clock) -> None:
    svc = make_service(tmp_path, clock, offline)
    submit(svc, ruler_patch(RULER_55))
    sub = svc.store.queued()[0]
    assert svc.store.start(sub, "remote", clock(), 1800)
    clock.now += 100
    svc.store.heartbeat(sub.lease_id, "remote", clock())
    clock.now += 100
    peer = make_service(tmp_path, clock)
    assert peer.recover() == 0
    clock.now += 21
    assert peer.recover() == 1


@pytest.mark.skipif(os.name != "posix", reason="local PID liveness check")
@pytest.mark.parametrize("action", ["claim", "submit", "receipt"])
def test_live_peer_reclaims(tmp_path: Path, clock: Clock, action: str) -> None:
    peer = make_service(tmp_path, clock)
    prior = submit(peer, ruler_patch(RULER_70), "bob")
    lease = claim(peer, "carol")
    patch = ruler_patch(RULER_70)
    child = multiprocessing.get_context("spawn").Process(target=crash_mid_witness, args=(tmp_path,))
    child.start()
    child.join(10)
    if child.is_alive():
        child.kill()
        child.join()
    assert child.exitcode == 42
    if action == "claim":
        claim(peer)
    elif action == "submit":
        commit(peer, lease, patch, "carol")
        reveal(peer, lease, patch, "carol")
    else:
        peer.get_receipt(GetReceiptArgs(submission_id=str(prior["submission_id"])))
    peer.close()
    assert peer.store.current_best()[GOLOMB.bounty_id] == 55


def test_data_only_custom_timeout(tmp_path: Path) -> None:
    spec = GOLOMB.model_copy(update={"verification_seconds": 60})
    svc = BountyService(
        tmp_path, [spec], DataOnlyWitness([spec], SAMPLE_CHECKERS), principal="alice"
    )
    assert submit(svc, ruler_patch(RULER_55))["status"] == "verified"
