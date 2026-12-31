"""User-facing MCP server prototype: protocol, commit-reveal, screening, scoring, isolation."""

from __future__ import annotations

import contextlib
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
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from swarmlab.cluster.ed25519 import generate_keypair
from swarmlab.contracts import (
    Attempt,
    EvidenceLevel,
    MetricDirection,
    ProblemSpec,
    SandboxKind,
    Verdict,
    VerificationReceipt,
    compute_attempt_id,
    compute_receipt_id,
    max_evidence_level,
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
from swarmlab.mcp.receipts import (
    KEY_FILE,
    MAX_RECEIPT_BYTES,
    McpReceipt,
    load_or_create_key,
    log_improvement,
    seal_receipt,
    verify_receipt,
)
from swarmlab.mcp.server import MAX_MESSAGE_BYTES, McpHttpServer, McpSession
from swarmlab.mcp.service import DATABASE_FILE, BountyService
from swarmlab.mcp.store import ClaimResult, Submission
from swarmlab.mcp.witness import (
    SAMPLE_BOUNTIES,
    SAMPLE_CHECKERS,
    DataOnlyWitness,
    WitnessBackend,
    sample_witness,
)
from swarmlab.mcp.witness import main as witness_main
from witness_signing import REJECT_CMD, seal, sign_receipt

GOLOMB = SAMPLE_BOUNTIES[0]
SIDON = SAMPLE_BOUNTIES[1]
PATH = GOLOMB.problem.allowed_paths[0]
BASE = GOLOMB.base_files[PATH]
RULER_70 = "0 1 4 13 28 33 47 54 64 70\n"
RULER_55 = "0 1 6 10 23 26 34 41 53 55\n"
NONCE = "n" * 32
FAKE_SECRET = "gh" + "p_" + "A1b2C3d4" * 5
type Edit = Callable[[VerificationReceipt, ProblemSpec, Attempt], VerificationReceipt]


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


def jailed(level: EvidenceLevel, edit: Edit) -> WitnessBackend:
    """A backend that reports an accepted jail and ``level``. ``edit`` signs, or does not."""

    def verify(problem: ProblemSpec, attempt: Attempt, /) -> VerificationReceipt:
        draft = sample_witness()(problem, attempt).model_copy(
            update={
                "sandbox_kind": SandboxKind.OPENSWARM_FIRECRACKER,
                "security_acceptance": True,
                "allow_unsandboxed_reason": None,
                "evidence_level": level,
            }
        )
        return seal(edit(draft, problem, attempt))

    return verify


def honest_proof(r: VerificationReceipt, p: ProblemSpec, a: Attempt) -> VerificationReceipt:
    return sign_receipt(r, p, a, hostile=(REJECT_CMD,))


def no_proof(r: VerificationReceipt, _p: ProblemSpec, _a: Attempt) -> VerificationReceipt:
    return r


def legacy_proof(r: VerificationReceipt, p: ProblemSpec, a: Attempt) -> VerificationReceipt:
    return sign_receipt(r, p, a, hostile=(REJECT_CMD,), legacy=True)


def raised_label(r: VerificationReceipt, p: ProblemSpec, a: Attempt) -> VerificationReceipt:
    limited = r.model_copy(update={"evidence_level": EvidenceLevel.LIMITED})
    signed = sign_receipt(limited, p, a, hostile=())
    return signed.model_copy(update={"evidence_level": r.evidence_level})


def broken_signature(r: VerificationReceipt, p: ProblemSpec, a: Attempt) -> VerificationReceipt:
    return honest_proof(r, p, a).model_copy(update={"signature_hex": "1" * 128})


def other_patch(r: VerificationReceipt, p: ProblemSpec, a: Attempt) -> VerificationReceipt:
    return honest_proof(r, p, a.model_copy(update={"patch_diff": "another patch"}))


def other_command(r: VerificationReceipt, p: ProblemSpec, a: Attempt) -> VerificationReceipt:
    verifier = p.verifier.model_copy(update={"command": ("true",)})
    return honest_proof(r, p.model_copy(update={"verifier": verifier}), a)


UNPROVEN: list[tuple[Edit, str]] = [
    (no_proof, "no valid proof"),
    (legacy_proof, "no valid proof"),
    (raised_label, "no valid proof"),
    (broken_signature, "no valid proof"),
    (other_patch, "another patch"),
    (other_command, "another patch"),
]
HIGH_LEVELS = [EvidenceLevel.REPLICATED, EvidenceLevel.VERIFIED_ORACLE]


@pytest.mark.parametrize("level", HIGH_LEVELS)
def test_service_signs_a_high_level_only_with_proof(
    tmp_path: Path, clock: Clock, level: EvidenceLevel
) -> None:
    good = make_service(tmp_path / "good", clock, jailed(level, honest_proof))
    receipt = obj(submit(good, ruler_patch(RULER_55))["receipt"])
    assert (receipt["verdict"], receipt["evidence_level"]) == ("pass", int(level))
    assert list_bounties(good)[0]["current_best"] == 55.0
    good.close()
    for index, (edit, reason) in enumerate(UNPROVEN):
        bad = make_service(tmp_path / str(index), clock, jailed(level, edit))
        receipt = obj(submit(bad, ruler_patch(RULER_55))["receipt"])
        assert (receipt["verdict"], receipt["evidence_level"]) == ("error", 0)
        assert receipt["witness_receipt_id"] is None and reason in str(receipt["failure_reason"])
        assert list_bounties(bad)[0]["current_best"] == 80.0
        assert bad.leaderboard(LeaderboardArgs(track="open_arena"))["rows"] == []
        bad.close()


@pytest.mark.parametrize("level", [EvidenceLevel.LIMITED, *HIGH_LEVELS])
def test_a_blank_base_is_no_match(tmp_path: Path, clock: Clock, level: EvidenceLevel) -> None:
    problem = GOLOMB.problem.model_copy(update={"base_sha": " " * 7})
    bounty = GOLOMB.model_copy(update={"problem": problem})

    def witness(p: ProblemSpec, a: Attempt, /) -> VerificationReceipt:
        # The sample backend knows only its own problem, so measure there and sign for this one.
        real = a.model_copy(update={"base_sha": GOLOMB.problem.base_sha})
        real = real.model_copy(update={"attempt_id": compute_attempt_id(real)})
        measured = jailed(level, no_proof)(GOLOMB.problem, real)
        moved = measured.model_copy(
            update={"attempt_id": a.attempt_id, "replayed_from_base_sha": p.base_sha}
        )
        return seal(honest_proof(moved, p, a))

    for bounties, verdict in (([GOLOMB], "pass"), ([bounty], "error")):
        svc = BountyService(tmp_path / verdict, bounties, witness, principal=None, clock=clock)
        receipt = obj(submit(svc, ruler_patch(RULER_55))["receipt"])
        assert receipt["verdict"] == verdict
        if verdict == "error":
            assert receipt["evidence_level"] == 0
            assert "does not match" in str(receipt["failure_reason"])
        svc.close()


def test_limited_witness_needs_no_signature(tmp_path: Path, clock: Clock) -> None:
    svc = make_service(tmp_path, clock, jailed(EvidenceLevel.LIMITED, no_proof))
    receipt = obj(submit(svc, ruler_patch(RULER_55))["receipt"])
    assert (receipt["verdict"], receipt["evidence_level"]) == ("pass", 2)
    svc.close()


@pytest.mark.parametrize("level", HIGH_LEVELS)
@pytest.mark.parametrize("edit", [honest_proof, no_proof, other_patch])
def test_waiting_receipt_is_checked_again_before_it_counts(
    tmp_path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch, level: EvidenceLevel, edit: Edit
) -> None:
    def accept(_r: VerificationReceipt, _a: Attempt, _b: BountySpec) -> None:
        return None

    svc = make_service(tmp_path, clock, jailed(level, edit))
    with monkeypatch.context() as old:
        # A server without the check accepted this receipt and parked it.
        old.setattr(svc, "_witness_problem", accept)
        commit(svc, claim(svc), ruler_patch(RULER_70))
        waiting = submit(svc, ruler_patch(RULER_55), "bob")
        assert state_of(svc, waiting) == "pending"
    clock.now += 61
    svc.expire()
    proven = edit is honest_proof
    assert state_of(svc, waiting) == ("verified" if proven else "rejected")
    assert list_bounties(svc)[0]["current_best"] == (55.0 if proven else 80.0)
    svc.close()


@pytest.mark.parametrize("moved", [False, True])
def test_waiting_attempt_on_another_base_is_refused(
    tmp_path: Path, clock: Clock, moved: bool
) -> None:
    svc = make_service(tmp_path, clock, jailed(EvidenceLevel.VERIFIED_ORACLE, honest_proof))
    commit(svc, claim(svc), ruler_patch(RULER_70))
    waiting = submit(svc, ruler_patch(RULER_55), "bob")
    assert state_of(svc, waiting) == "pending"
    if moved:
        key = (str(waiting["submission_id"]),)
        with contextlib.closing(sqlite3.connect(svc.store.path)) as conn, conn:
            query = "SELECT attempt_json FROM submissions WHERE submission_id = ?"
            stored = json.loads(conn.execute(query, key).fetchone()[0])
            query = "UPDATE submissions SET attempt_json = ? WHERE submission_id = ?"
            conn.execute(query, (json.dumps({**stored, "base_sha": "f" * 40}), *key))
    clock.now += 61
    svc.expire()
    assert state_of(svc, waiting) == ("rejected" if moved else "verified")
    svc.close()


@pytest.mark.parametrize("verdict", [v for v in Verdict if v is not Verdict.PASS])
def test_waiting_receipt_that_did_not_pass_earns_nothing(
    service: BountyService, clock: Clock, verdict: Verdict
) -> None:
    commit(service, claim(service), ruler_patch(RULER_70))
    waiting = submit(service, ruler_patch(RULER_55), "bob")
    ((_, _, raw),) = service.store.pending()
    # The receipt keeps its improving metric, so only the verdict can refuse it.
    parked = VerificationReceipt.model_validate_json(raw).model_copy(
        update={
            "verdict": verdict,
            "evidence_level": EvidenceLevel.UNTESTED,
            "failure_reason": "did not pass",
        }
    )
    parked = parked.model_copy(update={"receipt_id": compute_receipt_id(parked)})
    with contextlib.closing(sqlite3.connect(service.store.path)) as conn, conn:
        conn.execute(
            "UPDATE leases SET pending_json = ? WHERE state = 'pending'",
            (parked.model_dump_json(),),
        )
    clock.now += 61
    service.expire()
    assert state_of(service, waiting) == "rejected"
    receipt = receipt_of(service, waiting)
    assert (receipt["verdict"], receipt["failure_reason"]) == (verdict.value, "did not pass")
    assert receipt["witness_receipt_id"] == parked.receipt_id
    assert (receipt["marginal_delta"], receipt["log_improvement_score"]) == (0, 0)
    assert service.store.current_best()[GOLOMB.bounty_id] == 80
    assert service.leaderboard(LeaderboardArgs(track="open_arena"))["rows"] == []


@pytest.mark.parametrize("column", ["pending_json", "attempt_json"])
@pytest.mark.parametrize("damage", [b"{", b"{}", b"", b'{"secret": "\xff"}', None])
def test_a_damaged_waiting_result_does_not_stop_later_ones(
    service: BountyService, clock: Clock, column: str, damage: bytes | None
) -> None:
    commit(service, claim(service), ruler_patch(RULER_70))
    damaged = submit(service, ruler_patch(RULER_55), "bob")
    later = submit(service, ruler_patch(RULER_70), "carol")
    assert state_of(service, damaged) == state_of(service, later) == "pending"
    table, key = (
        ("leases", "lease_id") if column == "pending_json" else ("submissions", "submission_id")
    )
    row = service.store.find(submission_id=str(damaged["submission_id"]))
    assert row is not None
    with contextlib.closing(sqlite3.connect(service.store.path)) as conn, conn:
        conn.execute(
            f"UPDATE {table} SET {column} = CAST(? AS TEXT) WHERE {key} = ?",
            (damage, getattr(row, key)),
        )
    clock.now += 61
    service.expire()
    assert state_of(service, damaged) == "rejected"
    assert receipt_of(service, damaged)["failure_reason"] == "unreadable stored result"
    assert state_of(service, later) == "verified"
    receipt = receipt_of(service, later)
    assert (receipt["candidate_metric"], receipt["marginal_delta"]) == (70, 10)
    assert service.store.current_best()[GOLOMB.bounty_id] == 70
    assert service.store.pending() == []


def test_a_damaged_queued_attempt_ends_as_an_error(tmp_path: Path, clock: Clock) -> None:
    first = make_service(tmp_path, clock, offline)
    queued = submit(first, ruler_patch(RULER_55))
    assert queued["status"] == "queued"
    first.close()
    with contextlib.closing(sqlite3.connect(first.store.path)) as conn, conn:
        conn.execute("UPDATE submissions SET attempt_json = CAST(x'ff' AS TEXT)")
    service = make_service(tmp_path, clock)
    service.recover()
    assert receipt_of(service, queued)["failure_reason"] == "unreadable stored attempt"
    assert submit(service, ruler_patch(RULER_70), "bob")["status"] == "verified"


@pytest.mark.parametrize("other", ["patch", "submission"])
def test_a_waiting_attempt_of_another_submission_does_not_count(
    service: BountyService, clock: Clock, other: str
) -> None:
    """A receipt and an attempt that fit each other still have to fit the submission."""
    commit(service, claim(service), ruler_patch(RULER_70))
    waiting = submit(service, ruler_patch(RULER_70), "bob")
    ((_, sub, _),) = service.store.pending()
    attempt = Attempt.model_validate_json(sub.attempt_json or "")
    changes: Json = (
        {"patch_diff": ruler_patch(RULER_55)}
        if other == "patch"
        else {"metadata": {"submission_id": "sub_other"}}
    )
    attempt = attempt.model_copy(update=changes)
    attempt = attempt.model_copy(update={"attempt_id": compute_attempt_id(attempt)})
    receipt = sample_witness()(GOLOMB.problem, attempt)
    assert receipt.verdict is Verdict.PASS
    with contextlib.closing(sqlite3.connect(service.store.path)) as conn, conn:
        conn.execute(
            "UPDATE leases SET pending_json = ? WHERE lease_id = ?",
            (receipt.model_dump_json(), sub.lease_id),
        )
        conn.execute(
            "UPDATE submissions SET attempt_json = ? WHERE submission_id = ?",
            (attempt.model_dump_json(), sub.submission_id),
        )
    clock.now += 61
    service.expire()
    assert state_of(service, waiting) == "rejected"
    assert service.store.current_best()[GOLOMB.bounty_id] == 80


def test_a_broken_database_is_no_damaged_row(service: BountyService, clock: Clock) -> None:
    commit(service, claim(service), ruler_patch(RULER_70))
    assert submit(service, ruler_patch(RULER_55), "bob")["status"] == "pending"
    with contextlib.closing(sqlite3.connect(service.store.path)) as conn, conn:
        conn.execute("ALTER TABLE submissions RENAME COLUMN attempt_json TO lost")
    clock.now += 61
    with pytest.raises(sqlite3.OperationalError, match="no such column"):
        service.expire()


def test_every_quorum_sample_needs_its_proof(tmp_path: Path, clock: Clock) -> None:
    spec = GOLOMB.model_copy(update={"timed": True, "min_replicates": 3, "noise_floor_ratio": 0.02})
    for bad_call in (None, 0, 2):
        calls = 0

        def edit(
            r: VerificationReceipt, p: ProblemSpec, a: Attempt, bad: int | None = bad_call
        ) -> VerificationReceipt:
            nonlocal calls
            calls += 1
            return (no_proof if calls - 1 == bad else honest_proof)(r, p, a)

        svc = BountyService(
            tmp_path / str(bad_call),
            [spec],
            jailed(EvidenceLevel.VERIFIED_ORACLE, edit),
            principal=None,
            clock=clock,
        )
        result = submit(svc, ruler_patch(RULER_55), "alice", spec)
        assert result["status"] == ("verified" if bad_call is None else "rejected")
        svc.close()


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
    text = json.dumps(receipt)
    for size, code in ((MAX_RECEIPT_BYTES, 0), (MAX_RECEIPT_BYTES + 1, 1)):
        path.write_text(text.ljust(size))
        assert mcp_main(args) == code


@pytest.mark.parametrize("above", [False, True])
def test_local_check_reads_a_bounded_patch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], above: bool
) -> None:
    path = tmp_path / "my.diff"
    path.write_text("x" * (Limits().max_patch_bytes - 1 + above) + "\n")
    args = ["--bounty", GOLOMB.bounty_id, "--patch"]
    assert witness_main([*args, str(path)]) == 1
    reason = json.loads(capsys.readouterr().out)["failure_reason"]
    assert (reason == "oversized patch") is above
    assert witness_main([*args, "/dev/zero"]) == 1  # Has no end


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
        running = svc.store.find(submission_id=str(first["submission_id"]))
        assert running is not None and running.worker_id is not None
        for step in (100, 100, 101):
            clock.now += step
            assert svc.store.heartbeat_submission(running.submission_id, running.worker_id, clock())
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
        if attempt.contributor_id != "user4" and not release.is_set():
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


# --- red-team Phase 2 closures (P1-3, P1-4, P1-5, P2-1, P2-2) -------------------


def test_p1_3_running_submission_with_heartbeats_survives_301s_and_other_claims(
    tmp_path: Path, clock: Clock
) -> None:
    """P1-3: a running submission exceeding 300s with fresh heartbeats is never expired."""
    svc = make_service(tmp_path, clock, offline, Limits(running_lease_ttl_s=120))
    queued = submit(svc, ruler_patch(RULER_55), "alice")
    assert queued["status"] == "queued"
    sub = svc.store.queued()[0]
    worker = "remote-witness-1"
    assert svc.store.claim_submission(sub, worker, clock(), GOLOMB.verification_seconds) == (
        "started"
    )
    running = svc.store.find(submission_id=sub.submission_id)
    assert running is not None
    assert running.state == "running"
    assert running.worker_id == worker
    assert running.running_lease_expires_at == clock() + GOLOMB.verification_seconds

    # Advance past 300s (to 301s) with regular heartbeats while other users claim leases.
    for step in (60, 60, 60, 60, 60, 1):
        clock.now += step
        assert svc.store.heartbeat_submission(sub.submission_id, worker, clock()) is True
        claim(svc, f"bob-{int(clock.now)}")
        current = svc.store.find(submission_id=sub.submission_id)
        assert current is not None and current.state == "running"

    # Complete with full receipt + frontier credit after 301s.
    assert running.attempt_json is not None
    witnessed = sample_witness()(
        GOLOMB.verification_problem, Attempt.model_validate_json(running.attempt_json)
    )
    finished = svc._finalize(running, "running", Verdict.PASS, witnessed, None)
    assert finished.state == "verified"
    assert finished.receipt is not None
    assert finished.receipt.log_improvement_score > 0
    assert verify_receipt(finished.receipt, svc.public_key_hex)
    assert svc.store.current_best()[GOLOMB.bounty_id] == 55.0

    # Separate submission whose heartbeats stop past running_lease_ttl_s IS reclaimed.
    svc2 = make_service(tmp_path / "stale", clock, offline, Limits(running_lease_ttl_s=90))
    submit(svc2, ruler_patch(RULER_70), "alice")
    stale_sub = svc2.store.queued()[0]
    assert svc2.store.claim_submission(stale_sub, "remote-dead", clock(), 1800) == "started"
    clock.now += 89
    assert svc2.store.heartbeat_submission(stale_sub.submission_id, "remote-dead", clock())
    clock.now += 91
    assert svc2.store.reclaim(
        clock(),
        active_worker_ids=set(),
        bounties={GOLOMB.bounty_id: GOLOMB},
        running_lease_ttl_s=90,
    )


def test_p1_4_four_concurrent_reveals_invoke_witness_once_and_single_quota(
    tmp_path: Path, clock: Clock
) -> None:
    """P1-4: 4 simultaneous reveals of the same committed lease invoke Witness exactly once."""
    barrier = threading.Barrier(4)
    entered, release = threading.Event(), threading.Event()
    calls: list[str] = []
    calls_lock = threading.Lock()

    def slow_once(problem: ProblemSpec, attempt: Attempt, /) -> VerificationReceipt:
        with calls_lock:
            calls.append(attempt.attempt_id)
        entered.set()
        assert release.wait(5)
        return sample_witness()(problem, attempt)

    svc = make_service(tmp_path, clock, slow_once, Limits(workers=1, submissions_per_hour=1))
    patch = ruler_patch(RULER_55)
    lease = claim(svc, "alice")
    commit(svc, lease, patch, "alice")
    args = SubmitPatchArgs(lease_id=lease, contributor_id="alice", patch_diff=patch, nonce=NONCE)

    def race(_: int) -> Json:
        barrier.wait(timeout=5)
        return svc.submit_patch(args)

    with ThreadPoolExecutor(4) as pool:
        futures = [pool.submit(race, i) for i in range(4)]
        assert entered.wait(5)
        # Wait briefly so the 3 losing racers return "running" without deadlocking on workers=1.
        time.sleep(0.05)
        done_early = [f.result(timeout=2) for f in futures if f.done()]
        assert len(done_early) == 3
        assert all(r["status"] == "running" for r in done_early)
        release.set()
        replies = [f.result(timeout=5) for f in futures]

    assert len(calls) == 1
    assert len({str(r["submission_id"]) for r in replies}) == 1
    assert sum(r["status"] == "verified" for r in replies) == 1
    assert svc.store.current_best()[GOLOMB.bounty_id] == 55.0


def test_p1_4_global_witness_concurrency_cap_under_contention(tmp_path: Path, clock: Clock) -> None:
    """P1-4: global Witness concurrency cap holds across sync threads and shared DB peers."""
    active = 0
    peak = 0
    started = 0
    lock = threading.Lock()
    first_two = threading.Barrier(2)
    two_running = threading.Event()

    def bounded_witness(problem: ProblemSpec, attempt: Attempt, /) -> VerificationReceipt:
        nonlocal active, peak, started
        with lock:
            active += 1
            started += 1
            wave = started
            peak = max(peak, active)
            if active == 2:
                two_running.set()
        if wave <= 2:
            first_two.wait(timeout=5)
        time.sleep(0.02)
        try:
            return sample_witness()(problem, attempt)
        finally:
            with lock:
                active -= 1

    limits = Limits(workers=2, max_queued=16)
    svc_a = make_service(tmp_path, clock, bounded_witness, limits)
    svc_b = make_service(tmp_path, clock, bounded_witness, limits)
    patches = [ruler_patch(RULER_55 + " " * i + "\n") for i in range(6)]
    leases: list[tuple[BountyService, str, str, str]] = []
    for i, patch in enumerate(patches):
        who = f"user-{i}"
        svc = svc_a if i % 2 == 0 else svc_b
        lease = claim(svc, who)
        commit(svc, lease, patch, who)
        leases.append((svc, lease, patch, who))

    def run_reveal(item: tuple[BountyService, str, str, str]) -> Json:
        return reveal(item[0], item[1], item[2], item[3])

    try:
        with ThreadPoolExecutor(6) as pool:
            results = list(pool.map(run_reveal, leases))
    finally:
        svc_a.close()
        svc_b.close()

    assert two_running.is_set()
    assert peak == 2
    assert all(r["status"] in ("pending", "verified", "rejected") for r in results)
    settled = [
        svc_a.get_receipt(GetReceiptArgs(submission_id=str(r["submission_id"]))) for r in results
    ]
    assert all(r["status"] in ("verified", "rejected") for r in settled)

    # Also verify claim_next_submission enforces max_running atomically.
    svc_c = make_service(tmp_path / "next", clock, offline, Limits(workers=1))
    submit(svc_c, ruler_patch(RULER_55), "alice")
    submit(svc_c, ruler_patch(RULER_70), "bob")
    first = svc_c.store.claim_next_submission(
        "worker-a", clock(), {GOLOMB.bounty_id: GOLOMB}, max_running=1
    )
    assert first is not None and first.state == "running"
    second = svc_c.store.claim_next_submission(
        "worker-b", clock(), {GOLOMB.bounty_id: GOLOMB}, max_running=1
    )
    assert second is None


def test_p1_4_http_multi_token_contributor_binding_and_lease_cap(
    tmp_path: Path, clock: Clock
) -> None:
    """P1-4: bearer tokens bind each caller to one contributor ID and enforce per-contributor cap."""
    svc = make_service(
        tmp_path,
        clock,
        limits=Limits(active_leases_per_contributor=2, active_leases_total=500),
    )
    alice_tok = "a" * 24
    bob_tok = "b" * 24

    def rpc(server: McpHttpServer, token: str, tool: str, arguments: dict[str, object]) -> Json:
        body = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": tool, "arguments": arguments},
            }
        )
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
        try:
            conn.request(
                "POST",
                "/mcp",
                body,
                {"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
            )
            resp = conn.getresponse()
            assert resp.status == 200
            return obj(obj(json.loads(resp.read()))["result"])
        finally:
            conn.close()

    with McpHttpServer(
        ("127.0.0.1", 0),
        svc,
        None,
        token_contributors={alice_tok: "alice", bob_tok: "bob"},
    ) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        try:
            # Alice cannot invent contributor IDs or impersonate Bob.
            for fake in ("bob", "invented-0", "invented-1"):
                denied = rpc(
                    server,
                    alice_tok,
                    "swarmlab_claim_lease",
                    {"bounty_id": GOLOMB.bounty_id, "contributor_id": fake},
                )
                assert denied["isError"] is True
                assert obj(obj(denied["structuredContent"])["error"])["code"] == "unauthorized"

            # Alice can hold at most 2 active leases; 3rd is refused with lease_limit.
            for _ in range(2):
                ok = rpc(
                    server,
                    alice_tok,
                    "swarmlab_claim_lease",
                    {"bounty_id": GOLOMB.bounty_id, "contributor_id": "alice"},
                )
                assert ok["isError"] is False
            capped = rpc(
                server,
                alice_tok,
                "swarmlab_claim_lease",
                {"bounty_id": GOLOMB.bounty_id, "contributor_id": "alice"},
            )
            assert capped["isError"] is True
            assert obj(obj(capped["structuredContent"])["error"])["code"] == "lease_limit"

            # Bob still has his own independent cap.
            bob_ok = rpc(
                server,
                bob_tok,
                "swarmlab_claim_lease",
                {"bounty_id": GOLOMB.bounty_id, "contributor_id": "bob"},
            )
            assert bob_ok["isError"] is False
        finally:
            server.shutdown()
            thread.join()


def test_p1_5_same_patch_noisy_metrics_credited_at_most_once_and_noise_floor(
    tmp_path: Path, clock: Clock
) -> None:
    """P1-5: resubmitting same patch with 79.0, 78.5, 78.0 earns credit at most once."""
    spec = GOLOMB.model_copy(update={"timed": True, "noise_floor_ratio": 0.01, "min_replicates": 3})
    # Submission 1 quorum median = 79.0 (1.25% > 1% noise floor -> credited once).
    # Subsequent attempts would yield 78.5 and 78.0 if re-run, but dedup blocks extra credit.
    metrics = iter([79.0, 79.0, 79.0, 78.5, 78.5, 78.5, 78.0, 78.0, 78.0])

    def noisy_witness(problem: ProblemSpec, attempt: Attempt, /) -> VerificationReceipt:
        r = sample_witness()(problem, attempt).model_copy(update={"metric_value": next(metrics)})
        return r.model_copy(update={"receipt_id": compute_receipt_id(r)})

    svc = BountyService(tmp_path / "dedup", [spec], noisy_witness, principal=None, clock=clock)
    patch = ruler_patch(RULER_55)
    results = [submit(svc, patch, "alice", spec) for _ in range(3)]
    scores = [float(str(obj(r["receipt"])["log_improvement_score"])) for r in results]

    assert math.isclose(scores[0], math.log(80.0 / 79.0), rel_tol=1e-12)
    assert scores[1] == 0.0
    assert scores[2] == 0.0
    assert svc.store.current_best()[spec.bounty_id] == 79.0

    # Sub-noise-floor improvement (80.0 -> 79.0 with 2% noise floor) earns 0 credit
    # and does not move current_best even with a genuine quorum.
    strict_spec = GOLOMB.model_copy(
        update={"timed": True, "noise_floor_ratio": 0.02, "min_replicates": 3}
    )
    sub_noise = iter([79.0, 78.5, 79.0])

    def sub_noise_witness(problem: ProblemSpec, attempt: Attempt, /) -> VerificationReceipt:
        r = sample_witness()(problem, attempt).model_copy(update={"metric_value": next(sub_noise)})
        return r.model_copy(update={"receipt_id": compute_receipt_id(r)})

    svc2 = BountyService(
        tmp_path / "floor", [strict_spec], sub_noise_witness, principal=None, clock=clock
    )
    res = submit(svc2, patch, "alice", strict_spec)
    receipt = obj(res["receipt"])
    assert receipt["log_improvement_score"] == 0.0
    assert receipt["marginal_delta"] == 0.0
    assert svc2.store.current_best()[strict_spec.bounty_id] == 80.0


def test_p2_1_alice_commits_first_bob_reveals_first_even_with_better_noise(
    tmp_path: Path, clock: Clock
) -> None:
    """P2-1: earliest commitment wins priority even if a later committer reveals first with lower noise."""
    spec = GOLOMB.model_copy(update={"timed": False})
    metrics = iter([78.0, 79.0])

    def ordered_noise(problem: ProblemSpec, attempt: Attempt, /) -> VerificationReceipt:
        r = sample_witness()(problem, attempt).model_copy(update={"metric_value": next(metrics)})
        return r.model_copy(update={"receipt_id": compute_receipt_id(r)})

    svc = BountyService(tmp_path, [spec], ordered_noise, principal=None, clock=clock)
    patch = ruler_patch(RULER_55)

    # Alice commits first at t=0.
    alice_lease = claim(svc, "alice", spec)
    commit(svc, alice_lease, patch, "alice")
    clock.now += 5

    # Bob commits second at t=5 and reveals immediately (Witness returns 78.0).
    bob_lease = claim(svc, "bob", spec)
    commit(svc, bob_lease, patch, "bob")
    bob_res = reveal(svc, bob_lease, patch, "bob")
    assert bob_res["status"] == "pending"
    assert bob_res["receipt"] is None
    assert svc.store.current_best()[spec.bounty_id] == 80.0

    # Alice reveals at t=10 (Witness returns 79.0) -> Alice earns the credit; Bob gets 0.
    clock.now += 5
    alice_res = reveal(svc, alice_lease, patch, "alice")
    alice_receipt = obj(alice_res["receipt"])
    assert alice_res["status"] == "verified"
    assert math.isclose(
        float(str(alice_receipt["log_improvement_score"])), math.log(80.0 / 79.0), rel_tol=1e-12
    )
    assert svc.store.current_best()[spec.bounty_id] == 79.0

    bob_final = svc.get_receipt(GetReceiptArgs(submission_id=str(bob_res["submission_id"])))
    bob_receipt = obj(bob_final["receipt"])
    assert bob_final["status"] == "verified"
    assert bob_receipt["log_improvement_score"] == 0.0
    assert bob_receipt["marginal_delta"] == 0.0


def test_p2_2_unaccepted_sandbox_blocked_at_service_and_store_boundaries(
    tmp_path: Path, clock: Clock
) -> None:
    """P2-2: code-execution bounties require security_acceptance=True to move frontier or credit."""
    code_spec = GOLOMB.model_copy(update={"executes_code": True})

    # 1. Service-level check: security_acceptance=False never moves current_best or awards credit.
    svc = BountyService(
        tmp_path / "svc", [code_spec], sample_witness(), principal=None, clock=clock
    )
    res = submit(svc, ruler_patch(RULER_55), "alice", code_spec)
    assert res["status"] == "rejected"
    assert obj(res["receipt"])["verdict"] == Verdict.ERROR.value
    assert svc.store.current_best()[code_spec.bounty_id] == 80.0
    assert svc.leaderboard(LeaderboardArgs(track="open_arena"))["rows"] == []

    # 2. Direct store-level invariant: finalize() refuses unaccepted PASS receipts on code bounties.
    svc2 = BountyService(tmp_path / "store", [code_spec], offline, principal=None, clock=clock)
    queued = submit(svc2, ruler_patch(RULER_55), "alice", code_spec)
    assert queued["status"] == "queued"
    sub = svc2.store.queued()[0]
    assert svc2.store.claim_submission(sub, "worker-1", clock(), 60) == "started"
    running = svc2.store.find(submission_id=sub.submission_id)
    assert running is not None
    key = load_or_create_key(tmp_path / "store")

    def unaccepted_pass(best: float, eligible: bool) -> McpReceipt:
        return seal_receipt(
            McpReceipt(
                track="open_arena",
                receipt_version=1,
                receipt_id="0" * 64,
                submission_id=running.submission_id,
                bounty_id=code_spec.bounty_id,
                lease_id=running.lease_id,
                contributor_id=running.contributor_id,
                commit_hash=running.commit_hash,
                patch_sha256=running.patch_sha256,
                verdict=Verdict.PASS,
                baseline_metric=best,
                candidate_metric=55.0,
                marginal_delta=25.0 if eligible else 0.0,
                log_improvement_score=math.log(best / 55.0) if eligible else 0.0,
                witness_receipt_id=None,
                sandbox_kind=SandboxKind.LOCAL_PROCESS,
                security_acceptance=False,
                evidence_level=max_evidence_level(Verdict.PASS, SandboxKind.LOCAL_PROCESS, False),
                failure_reason=None,
                verified_at_utc="2026-12-24T00:00:00Z",
                public_key_hex="0" * 64,
                signature_b64="",
            ),
            key,
        )

    refused(
        "sandbox_not_accepted",
        lambda: svc2.store.finalize(running, "running", code_spec, unaccepted_pass, None, clock()),
    )
    assert svc2.store.current_best()[code_spec.bounty_id] == 80.0
    assert svc2.store.open_arena(10) == []

    # 3. Accepted sandbox (Firecracker, security_acceptance=True) DOES advance frontier and credit.
    def accepted_witness(problem: ProblemSpec, attempt: Attempt, /) -> VerificationReceipt:
        base = sample_witness()(problem, attempt)
        updated = base.model_copy(
            update={
                "sandbox_kind": SandboxKind.OPENSWARM_FIRECRACKER,
                "security_acceptance": True,
                "allow_unsandboxed_reason": None,
                "evidence_level": max_evidence_level(
                    base.verdict, SandboxKind.OPENSWARM_FIRECRACKER, True
                ),
            }
        )
        return sign_receipt(updated, problem, attempt, hostile=(REJECT_CMD,))

    svc3 = BountyService(
        tmp_path / "accepted", [code_spec], accepted_witness, principal=None, clock=clock
    )
    accepted_res = submit(svc3, ruler_patch(RULER_55), "alice", code_spec)
    assert accepted_res["status"] == "verified"
    assert obj(accepted_res["receipt"])["security_acceptance"] is True
    assert svc3.store.current_best()[code_spec.bounty_id] == 55.0
    rows = items(svc3.leaderboard(LeaderboardArgs(track="open_arena"))["rows"])
    assert len(rows) == 1
    assert rows[0]["security_accepted_advances"] == 1


# --- R2 review closures (P1-1, P1-2, P2-1, P2-2, P2-3, P2-4) -------------------


def test_r2_p1_1_queued_submission_drains_after_external_worker_releases_slot(
    tmp_path: Path, clock: Clock
) -> None:
    """P1-1: external busy contention does not consume retries and drains once the slot frees."""
    limits = Limits(workers=1, max_witness_attempts=3, retry_delay_ms=10)
    # Use an offline helper service only to enqueue Alice's submission before claiming it
    # under an external worker token that is not in BountyService._active_workers.
    ext = make_service(tmp_path, clock, offline, limits)
    alice_res = submit(ext, ruler_patch(RULER_70), "alice")
    assert alice_res["status"] == "queued"
    alice_sub = ext.store.queued()[0]
    assert (
        ext.store.claim_submission(
            alice_sub, "external-peer:1", clock(), GOLOMB.verification_seconds, max_running=1
        )
        == "started"
    )
    alice_running = ext.store.find(submission_id=alice_sub.submission_id)
    assert alice_running is not None and alice_running.state == "running"

    # Bob's service uses a witness that fails twice then succeeds on attempt 3, proving
    # busy contention consumed zero Witness retry budget.
    bob_calls = 0

    def flaky_bob(problem: ProblemSpec, attempt: Attempt, /) -> VerificationReceipt:
        nonlocal bob_calls
        bob_calls += 1
        if bob_calls < 3:
            raise RuntimeError("transient witness failure")
        return sample_witness()(problem, attempt)

    svc = make_service(tmp_path, clock, flaky_bob, limits)
    try:
        bob_patch = ruler_patch(RULER_55)
        bob_lease = claim(svc, "bob")
        commit(svc, bob_lease, bob_patch, "bob")
        bob_res = svc.submit_patch(
            SubmitPatchArgs(
                lease_id=bob_lease, contributor_id="bob", patch_diff=bob_patch, nonce=NONCE
            ),
            background=True,
        )
        bob_id = str(bob_res["submission_id"])

        # Wait until the background task finishes its busy attempt and yields cleanly.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with svc._schedule_lock:
                if bob_id not in svc._scheduled:
                    break
            time.sleep(0.01)

        bob_waiting = svc.store.find(submission_id=bob_id)
        assert bob_waiting is not None
        assert bob_waiting.state == "queued"
        assert bob_waiting.witness_attempts == 0
        assert bob_calls == 0

        # External worker finishes Alice's submission, freeing the single global slot.
        assert alice_running.attempt_json is not None
        alice_witnessed = sample_witness()(
            GOLOMB.verification_problem, Attempt.model_validate_json(alice_running.attempt_json)
        )
        alice_done = ext._finalize(alice_running, "running", Verdict.PASS, alice_witnessed, None)
        assert alice_done.state == "verified"
        assert svc.store.running_count() == 0

        # Subsequent get_receipt() calls expire(), which dispatches Bob automatically.
        svc.get_receipt(GetReceiptArgs(submission_id=bob_id))
    finally:
        svc.close()
        ext.close()

    bob_final = svc.get_receipt(GetReceiptArgs(submission_id=bob_id))
    assert bob_final["status"] == "verified"
    assert bob_calls == 3
    assert svc.store.current_best()[GOLOMB.bounty_id] == 55.0


def test_r2_p1_2_reclaim_retired_bounty_dead_worker_unblocks_global_slot(
    tmp_path: Path, clock: Clock
) -> None:
    """P1-2: stale running row on a retired bounty is reclaimed so new bounties are not wedged."""
    state_dir = tmp_path / "state"
    limits = Limits(workers=1, running_lease_ttl_s=90)
    golomb_svc = BountyService(
        state_dir, [GOLOMB], offline, principal=None, limits=limits, clock=clock
    )
    try:
        queued = submit(golomb_svc, ruler_patch(RULER_55), "alice", GOLOMB)
        assert queued["status"] == "queued"
        golomb_sub = golomb_svc.store.queued()[0]
        assert (
            golomb_svc.store.claim_submission(
                golomb_sub,
                "remote-dead-golomb",
                clock(),
                GOLOMB.verification_seconds,
                max_running=1,
            )
            == "started"
        )
    finally:
        golomb_svc.close()

    # Service restarts offering ONLY Sidon.
    sidon_svc = BountyService(
        state_dir, [SIDON], sample_witness(), principal=None, limits=limits, clock=clock
    )
    try:
        # Before running_lease_ttl_s elapses, the remote worker is still considered fresh.
        sidon_svc.expire(dispatch=False)
        assert sidon_svc.store.running_count() == 1

        # Advance past running_lease_ttl_s; Sidon submission reclaims the retired Golomb slot.
        clock.now += 91
        sidon_path = SIDON.problem.allowed_paths[0]
        sidon_patch = make_diff(
            sidon_path, SIDON.base_files[sidon_path], "1 2 7 11 24 27 35 42 54 56\n"
        )
        sidon_res = submit(sidon_svc, sidon_patch, "bob", SIDON)
        assert sidon_res["status"] == "verified"
        assert sidon_svc.store.current_best()[SIDON.bounty_id] == 10.0

        reclaimed_golomb = sidon_svc.store.find(submission_id=golomb_sub.submission_id)
        assert reclaimed_golomb is not None
        assert reclaimed_golomb.state == "queued"
        assert reclaimed_golomb.worker_id is None
        assert reclaimed_golomb.witness_attempts == golomb_sub.witness_attempts + 1
    finally:
        sidon_svc.close()


def test_r2_p2_1_expired_local_worker_reclaimed_and_late_finalize_rejected(
    tmp_path: Path, clock: Clock
) -> None:
    """P2-1: expired local worker is reclaimed despite _active_workers and late finalize is rejected."""
    limits = Limits(workers=1, running_lease_ttl_s=60)
    svc = make_service(tmp_path, clock, offline, limits)
    try:
        submit(svc, ruler_patch(RULER_55), "alice")
        sub = svc.store.queued()[0]
        local_worker = f"{os.getpid()}:local-stale-worker"
        assert (
            svc.store.claim_submission(
                sub, local_worker, clock(), GOLOMB.verification_seconds, max_running=1
            )
            == "started"
        )
        running = svc.store.find(submission_id=sub.submission_id)
        assert running is not None and running.worker_id == local_worker

        def forbidden(best: float, eligible: bool) -> McpReceipt:
            pytest.fail("expired worker must never publish a receipt")

        with BountyService._workers_lock:
            BountyService._active_workers.add(local_worker)
        try:
            # While heartbeat is fresh, active local worker is protected from reclaim.
            clock.now += 59
            assert (
                svc.store.reclaim(
                    clock(),
                    active_worker_ids=BountyService._active_workers,
                    bounties=svc._bounties,
                    running_lease_ttl_s=limits.running_lease_ttl_s,
                )
                == []
            )

            # Once heartbeat stops past running_lease_ttl_s:
            clock.now += 2

            # 1. Even BEFORE reclaim() runs, store.finalize() enforces lease validity.
            pre_reclaim = svc.store.finalize(
                running,
                "running",
                GOLOMB,
                forbidden,
                None,
                clock(),
                running_lease_ttl_s=limits.running_lease_ttl_s,
            )
            assert pre_reclaim.state == "running"
            assert pre_reclaim.receipt is None

            # 2. reclaim() reclaims the row even though local_worker is in _active_workers.
            reclaimed = svc.store.reclaim(
                clock(),
                active_worker_ids=BountyService._active_workers,
                bounties=svc._bounties,
                running_lease_ttl_s=limits.running_lease_ttl_s,
            )
            assert len(reclaimed) == 1
            assert reclaimed[0].submission_id == sub.submission_id
            assert reclaimed[0].state == "queued"
            assert reclaimed[0].worker_id is None

            # 3. Late finalize() AFTER reclaim() is also rejected.
            post_reclaim = svc.store.finalize(
                running,
                "running",
                GOLOMB,
                forbidden,
                None,
                clock(),
                running_lease_ttl_s=limits.running_lease_ttl_s,
            )
            assert post_reclaim.state == "queued"
            assert post_reclaim.receipt is None
            assert svc.store.current_best()[GOLOMB.bounty_id] == 80.0
        finally:
            with BountyService._workers_lock:
                BountyService._active_workers.discard(local_worker)
    finally:
        svc.close()


def test_r2_p2_2_claim_submission_exception_cleans_active_workers(
    tmp_path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P2-2: an exception inside claim_submission() never leaks worker IDs in _active_workers."""
    svc = make_service(tmp_path, clock, offline)
    try:
        submit(svc, ruler_patch(RULER_55), "alice")
        sub = svc.store.queued()[0]

        def fail_claim(*args: object, **kwargs: object) -> object:
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(svc.store, "claim_submission", fail_claim)
        with pytest.raises(sqlite3.OperationalError, match="database is locked"):
            svc._run_witness(sub)

        with BountyService._workers_lock:
            assert BountyService._active_workers == set()
            assert BountyService._in_flight_submissions == {}
        assert svc._checking == set()
    finally:
        svc.close()


def test_r2_p2_3_store_finalize_enforces_noise_floor_on_credit_and_frontier(
    tmp_path: Path, clock: Clock
) -> None:
    """P2-3: direct McpStore.finalize() rejects positive credit/frontier advance below noise floor."""
    spec = GOLOMB.model_copy(update={"timed": True, "noise_floor_ratio": 0.02, "min_replicates": 3})
    svc = BountyService(tmp_path / "noise", [spec], offline, principal=None, clock=clock)
    try:
        queued = submit(svc, ruler_patch(RULER_55), "alice", spec)
        assert queued["status"] == "queued"
        sub = svc.store.queued()[0]
        assert svc.store.claim_submission(sub, "worker-noise", clock(), 60) == "started"
        running = svc.store.find(submission_id=sub.submission_id)
        assert running is not None
        key = load_or_create_key(tmp_path / "noise")

        # 80.0 -> 79.0 is 1.25% improvement, below the 2% noise_floor_ratio (1.6 threshold).
        def bogus_credit(best: float, eligible: bool) -> McpReceipt:
            return seal_receipt(
                McpReceipt(
                    track="open_arena",
                    receipt_version=1,
                    receipt_id="0" * 64,
                    submission_id=running.submission_id,
                    bounty_id=spec.bounty_id,
                    lease_id=running.lease_id,
                    contributor_id=running.contributor_id,
                    commit_hash=running.commit_hash,
                    patch_sha256=running.patch_sha256,
                    verdict=Verdict.PASS,
                    baseline_metric=best,
                    candidate_metric=79.0,
                    marginal_delta=1.0 if eligible else 0.0,
                    log_improvement_score=math.log(best / 79.0) if eligible else 0.0,
                    witness_receipt_id=None,
                    sandbox_kind=SandboxKind.LOCAL_PROCESS,
                    security_acceptance=False,
                    evidence_level=max_evidence_level(
                        Verdict.PASS, SandboxKind.LOCAL_PROCESS, False
                    ),
                    failure_reason=None,
                    verified_at_utc="2026-12-24T00:00:00Z",
                    public_key_hex="0" * 64,
                    signature_b64="",
                ),
                key,
            )

        refused(
            "below_noise_floor",
            lambda: svc.store.finalize(running, "running", spec, bogus_credit, None, clock()),
        )
        assert svc.store.current_best()[spec.bounty_id] == 80.0
        assert svc.store.open_arena(10) == []
        still_running = svc.store.find(submission_id=sub.submission_id)
        assert still_running is not None and still_running.state == "running"
        assert still_running.receipt is None
    finally:
        svc.close()


def test_r2_p2_4_run_registered_returns_settled_submission_after_pending(
    tmp_path: Path, clock: Clock
) -> None:
    """P2-4: _run_registered reloads and returns the settled submission when _settle() resolves pending."""
    svc = make_service(tmp_path, clock)
    try:
        alice_lease = claim(svc, "alice")
        commit(svc, alice_lease, ruler_patch(RULER_70), "alice")

        bob_lease = claim(svc, "bob")
        bob_patch = ruler_patch(RULER_55)
        commit(svc, bob_lease, bob_patch, "bob")

        # Expire Alice's commitment right after Bob finishes _verify (when Bob is parked in
        # 'pending'), so Bob's own finally:_settle() transitions Bob from pending -> verified.
        original_settle = svc._settle
        triggered = False

        def expire_then_settle() -> None:
            nonlocal triggered
            if not triggered and svc.store.pending():
                triggered = True
                clock.now += 61
                svc.store.expire(clock())
            original_settle()

        svc._settle = expire_then_settle  # type: ignore[method-assign]
        bob_res = reveal(svc, bob_lease, bob_patch, "bob")
        assert triggered is True
        assert bob_res["status"] == "verified"
        assert bob_res["receipt"] is not None
    finally:
        svc.close()


def test_r2_p2_1_heartbeat_failure_fences_local_worker(
    tmp_path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P2-1: when heartbeat renewal returns False, the running worker is fenced before publishing."""
    entered = threading.Event()
    release = threading.Event()
    beat_rejected = threading.Event()

    def slow_witness(problem: ProblemSpec, attempt: Attempt, /) -> VerificationReceipt:
        entered.set()
        release.wait(5)
        return sample_witness()(problem, attempt)

    spec = GOLOMB.model_copy(update={"verification_seconds": 1})
    svc = BountyService(
        tmp_path,
        [spec],
        slow_witness,
        principal=None,
        limits=Limits(running_lease_ttl_s=1),
        clock=clock,
    )

    def lost_lease_heartbeat(lease: str, worker: str, now: float) -> bool:
        beat_rejected.set()
        return False

    monkeypatch.setattr(svc.store, "heartbeat", lost_lease_heartbeat)
    try:
        patch = ruler_patch(RULER_55)
        lease = claim(svc, "alice", spec)
        commit(svc, lease, patch, "alice")
        args = SubmitPatchArgs(
            lease_id=lease, contributor_id="alice", patch_diff=patch, nonce=NONCE
        )
        res = svc.submit_patch(args, background=True)
        assert entered.wait(2)
        assert beat_rejected.wait(2)
        # Release the witness after fencing; fenced worker must not publish or move frontier.
        release.set()
        svc.close()
        final = svc.store.find(submission_id=str(res["submission_id"]))
        assert final is not None
        assert final.state != "verified"
        assert final.receipt is None
        assert svc.store.current_best()[spec.bounty_id] == 80.0
    finally:
        release.set()
        svc.close()


# --- R3 review closures (Trigger A, Trigger B, stale heartbeat renewal) --------


def test_r3_p1_recover_busy_and_requeued_nonzero_attempt_drains(
    tmp_path: Path, clock: Clock
) -> None:
    """R3 Trigger A: nonzero-attempt rows hitting busy or transient failure in recover() drain cleanly."""
    limits = Limits(workers=1, max_witness_attempts=3, retry_delay_ms=1)
    seed = make_service(tmp_path / "busy", clock, offline, limits)
    try:
        # Both rows fail once synchronously -> queued with witness_attempts == 1.
        submit(seed, ruler_patch(RULER_70), "alice")
        submit(seed, ruler_patch(RULER_55), "bob")
        queued = {s.contributor_id: s for s in seed.store.queued()}
        alice, bob = queued["alice"], queued["bob"]
        assert alice.witness_attempts == 1 and bob.witness_attempts == 1

        # External worker occupies the single global slot while svc.recover() runs.
        assert seed.store.start(alice, "remote-1", clock(), 1800)
        alice_running = seed.store.find(submission_id=alice.submission_id)
        assert alice_running is not None

        svc = make_service(tmp_path / "busy", clock, sample_witness(), limits)
        try:
            svc.recover()
            bob_after_recover = svc.store.find(submission_id=bob.submission_id)
            assert bob_after_recover is not None
            assert bob_after_recover.state == "queued"
            assert bob_after_recover.witness_attempts == 1

            # External worker finishes Alice, freeing the slot; get_receipt() drains Bob.
            seed._finalize(alice_running, "running", Verdict.FAIL, None, "done")
            assert svc.store.running_count() == 0
            svc.get_receipt(GetReceiptArgs(submission_id=bob.submission_id))
        finally:
            svc.close()

        bob_final = svc.get_receipt(GetReceiptArgs(submission_id=bob.submission_id))
        assert bob_final["status"] == "verified"
        assert svc.store.current_best()[GOLOMB.bounty_id] == 55.0
    finally:
        seed.close()

    # Sub-case: recover() fails once and requeues (witness_attempts == 2); next get_receipt() drains.
    seed2 = make_service(tmp_path / "retry", clock, offline, limits)
    try:
        submit(seed2, ruler_patch(RULER_55), "alice")
        sub = seed2.store.queued()[0]
        assert sub.witness_attempts == 1

        calls = 0

        def fail_once_then_pass(problem: ProblemSpec, attempt: Attempt, /) -> VerificationReceipt:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("transient witness hiccup")
            return sample_witness()(problem, attempt)

        svc2 = make_service(tmp_path / "retry", clock, fail_once_then_pass, limits)
        try:
            svc2.recover()
            mid = svc2.store.find(submission_id=sub.submission_id)
            assert mid is not None and mid.state == "queued" and mid.witness_attempts == 2
            svc2.get_receipt(GetReceiptArgs(submission_id=sub.submission_id))
        finally:
            svc2.close()

        done = svc2.get_receipt(GetReceiptArgs(submission_id=sub.submission_id))
        assert done["status"] == "verified"
        assert calls == 2
    finally:
        seed2.close()


def test_r3_p1_non_offering_peer_reclaim_drains_on_offering_peer(
    tmp_path: Path, clock: Clock
) -> None:
    """R3 Trigger B: non-offering peer reclaims dead worker; offering peer drains via get_receipt()."""
    limits = Limits(workers=1, max_witness_attempts=3, retry_delay_ms=1, running_lease_ttl_s=120)
    seed = make_service(tmp_path, clock, offline, limits)
    offering = make_service(tmp_path, clock, sample_witness(), limits)
    other = BountyService(
        tmp_path / "state", [SIDON], offline, principal=None, limits=limits, clock=clock
    )
    try:
        submit(seed, ruler_patch(RULER_55), "bob")
        bob = seed.store.queued()[0]
        assert bob.witness_attempts == 1
        assert seed.store.start(bob, "remote-dead", clock(), 1800)

        # Non-offering peer reclaims the stale running row, bumps witness_attempts -> 2, and skips it.
        clock.now += 121
        other.expire()
        reclaimed = offering.store.find(submission_id=bob.submission_id)
        assert reclaimed is not None
        assert reclaimed.state == "queued"
        assert reclaimed.worker_id is None
        assert reclaimed.witness_attempts == 2

        # Offering peer drains the reclaimed nonzero-attempt row via get_receipt()/expire().
        offering.get_receipt(GetReceiptArgs(submission_id=bob.submission_id))
    finally:
        offering.close()
        other.close()
        seed.close()

    final = offering.get_receipt(GetReceiptArgs(submission_id=bob.submission_id))
    assert final["status"] == "verified"
    assert offering.store.current_best()[GOLOMB.bounty_id] == 55.0


def test_r3_p2_stale_heartbeat_renewal_rejected_before_reclaim(
    tmp_path: Path, clock: Clock
) -> None:
    """R3 P2: renewing heartbeat at/after heartbeat TTL fails before reclaim() and blocks finalize()."""
    limits = Limits(workers=1, running_lease_ttl_s=60)
    svc = make_service(tmp_path / "ttl", clock, offline, limits)
    try:
        submit(svc, ruler_patch(RULER_55), "alice")
        sub = svc.store.queued()[0]
        worker = "remote-stalled"
        assert (
            svc.store.claim_submission(
                sub, worker, clock(), GOLOMB.verification_seconds, max_running=1
            )
            == "started"
        )
        running = svc.store.find(submission_id=sub.submission_id)
        assert running is not None and running.heartbeat_at is not None

        # Strictly before TTL (< 60s): renewal succeeds and refreshes heartbeat_at.
        clock.now += 59
        assert svc.store.heartbeat_submission(running.submission_id, worker, clock()) is True
        refreshed = svc.store.find(submission_id=sub.submission_id)
        assert refreshed is not None and refreshed.heartbeat_at == clock()
        last_valid_beat = refreshed.heartbeat_at

        # At exact TTL boundary (now - heartbeat_at == 60) BEFORE reclaim() and hard expires_at:
        clock.now += 60
        assert svc.store.heartbeat(running.lease_id, worker, clock()) is False
        assert svc.store.heartbeat_submission(running.submission_id, worker, clock()) is False

        # Past TTL boundary (now - heartbeat_at == 65) still BEFORE reclaim() and hard expires_at:
        clock.now += 5
        assert svc.store.heartbeat(running.lease_id, worker, clock()) is False
        assert svc.store.heartbeat_submission(running.submission_id, worker, clock()) is False

        still_stale = svc.store.find(submission_id=sub.submission_id)
        assert still_stale is not None
        assert still_stale.state == "running"
        assert still_stale.heartbeat_at == last_valid_beat

        def forbidden(best: float, eligible: bool) -> McpReceipt:
            pytest.fail("stale worker must never publish a receipt")

        rejected = svc.store.finalize(
            still_stale,
            "running",
            GOLOMB,
            forbidden,
            None,
            clock(),
            running_lease_ttl_s=limits.running_lease_ttl_s,
        )
        assert rejected.state == "running"
        assert rejected.receipt is None
        assert svc.store.current_best()[GOLOMB.bounty_id] == 80.0
    finally:
        svc.close()

    # Short bounty verification_seconds (< running_lease_ttl_s) caps heartbeat freshness too.
    short_spec = GOLOMB.model_copy(update={"verification_seconds": 30})
    svc_short = BountyService(
        tmp_path / "short",
        [short_spec],
        offline,
        principal=None,
        limits=Limits(workers=1, running_lease_ttl_s=120),
        clock=clock,
    )
    try:
        submit(svc_short, ruler_patch(RULER_55), "alice", short_spec)
        short_sub = svc_short.store.queued()[0]
        assert svc_short.store.start(short_sub, "remote-short", clock(), 1800)
        clock.now += 30
        assert svc_short.store.heartbeat(short_sub.lease_id, "remote-short", clock()) is False
        assert (
            svc_short.store.heartbeat_submission(short_sub.submission_id, "remote-short", clock())
            is False
        )
        # Retired bounty view (empty bounties mapping) falls back to running_lease_ttl_s (120s).
        assert (
            svc_short.store.heartbeat(short_sub.lease_id, "remote-short", clock(), bounties={})
            is True
        )
    finally:
        svc_short.close()


# --- R4 review closure (concurrent _dispatch_queued vs sync failure) -----------


def test_r4_p2_concurrent_dispatch_preserves_sync_failed_without_auto_retry(
    tmp_path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R4 P2: concurrent _dispatch_queued must not prune or bypass _sync_failed on sync failure."""
    limits = Limits(workers=2, max_witness_attempts=3, retry_delay_ms=1)

    # Sub-case 1: _dispatch_queued snapshots queued rows while sync submission S is running,
    # overlapping with S failing synchronously, requeuing, and recording _sync_failed[S] = 1.
    entered_barrier = threading.Barrier(2)
    release_witness = threading.Event()
    failure_noted = threading.Event()
    requeue_done = threading.Event()
    sync_done = threading.Event()
    calls = 0
    calls_lock = threading.Lock()

    def fail_first_sync(problem: ProblemSpec, attempt: Attempt, /) -> VerificationReceipt:
        nonlocal calls
        with calls_lock:
            calls += 1
            call_num = calls
        if call_num == 1:
            entered_barrier.wait(timeout=5)
            assert release_witness.wait(timeout=5)
            raise RuntimeError("transient sync witness failure")
        return sample_witness()(problem, attempt)

    svc = make_service(tmp_path / "running_race", clock, fail_first_sync, limits)
    try:
        patch = ruler_patch(RULER_55)
        lease = claim(svc, "alice")
        commit(svc, lease, patch, "alice")
        args = SubmitPatchArgs(
            lease_id=lease, contributor_id="alice", patch_diff=patch, nonce=NONCE
        )

        orig_requeue = svc.store.requeue
        orig_note_failure = svc.store.note_witness_failure
        orig_queued = svc.store.queued
        intercept_queued = False

        def wrapped_note_failure(sub: Submission) -> int:
            tries = orig_note_failure(sub)
            failure_noted.set()
            return tries

        def wrapped_requeue(sub: Submission) -> bool:
            assert svc._schedule_lock.locked()
            owned = orig_requeue(sub)
            requeue_done.set()
            return owned

        def wrapped_queued() -> list[Submission]:
            nonlocal intercept_queued
            rows = orig_queued()
            if intercept_queued:
                intercept_queued = False
                release_witness.set()
                assert failure_noted.wait(timeout=5)
                # Give the sync thread a window to requeue and publish _sync_failed if
                # _dispatch_queued is not holding _schedule_lock across queued() + pruning.
                sync_done.wait(timeout=0.15)
                assert not requeue_done.is_set()
            return rows

        monkeypatch.setattr(svc.store, "note_witness_failure", wrapped_note_failure)
        monkeypatch.setattr(svc.store, "requeue", wrapped_requeue)
        monkeypatch.setattr(svc.store, "queued", wrapped_queued)

        def run_sync() -> Json:
            try:
                return svc.submit_patch(args, background=False)
            finally:
                sync_done.set()

        with ThreadPoolExecutor(2) as pool:
            sync_fut = pool.submit(run_sync)
            # Wait until S is running inside Witness so running_count == 1 < workers == 2.
            entered_barrier.wait(timeout=5)
            intercept_queued = True
            dispatch_fut = pool.submit(svc._dispatch_queued)
            dispatch_fut.result(timeout=5)
            sync_res = sync_fut.result(timeout=5)

        sid = str(sync_res["submission_id"])
        assert sync_res["status"] == "queued"
        assert calls == 1
        with svc._schedule_lock:
            assert svc._sync_failed == {sid: 1}

        # Subsequent expire()/_dispatch_queued() via get_receipt() must not auto-retry S.
        receipt_res = svc.get_receipt(GetReceiptArgs(submission_id=sid))
        assert receipt_res["status"] == "queued"
    finally:
        release_witness.set()
        svc.close()

    assert calls == 1
    row = svc.store.find(submission_id=sid)
    assert row is not None and row.state == "queued" and row.witness_attempts == 1
    with svc._schedule_lock:
        assert svc._sync_failed == {sid: 1}

    # Sub-case 2: _dispatch_queued snapshots S at witness_attempts == 1 while a synchronous
    # caller retry advances S to witness_attempts == 2 and updates _sync_failed[S] = 2.
    retry_barrier = threading.Barrier(2)
    release_claim = threading.Event()
    claim_done = threading.Event()
    retry_sync_done = threading.Event()
    calls2 = 0
    calls2_lock = threading.Lock()

    def fail_twice_sync(problem: ProblemSpec, attempt: Attempt, /) -> VerificationReceipt:
        nonlocal calls2
        with calls2_lock:
            calls2 += 1
            call_num = calls2
        if call_num <= 2:
            raise RuntimeError(f"transient sync failure #{call_num}")
        return sample_witness()(problem, attempt)

    svc2 = make_service(tmp_path / "stale_attempts_race", clock, fail_twice_sync, limits)
    try:
        patch2 = ruler_patch(RULER_55)
        lease2 = claim(svc2, "alice")
        commit(svc2, lease2, patch2, "alice")
        args2 = SubmitPatchArgs(
            lease_id=lease2, contributor_id="alice", patch_diff=patch2, nonce=NONCE
        )
        first = svc2.submit_patch(args2, background=False)
        sid2 = str(first["submission_id"])
        assert first["status"] == "queued"
        assert calls2 == 1
        with svc2._schedule_lock:
            assert svc2._sync_failed == {sid2: 1}

        orig_claim = svc2.store.claim_submission
        orig_queued2 = svc2.store.queued
        intercept_claim = True
        intercept_queued2 = False

        def wrapped_claim(
            sub: Submission,
            worker: str,
            now: float,
            ttl: int,
            *,
            max_running: int | None = None,
        ) -> ClaimResult:
            nonlocal intercept_claim
            if intercept_claim and sub.submission_id == sid2:
                intercept_claim = False
                retry_barrier.wait(timeout=5)
                assert release_claim.wait(timeout=5)
                res = orig_claim(sub, worker, now, ttl, max_running=max_running)
                claim_done.set()
                return res
            return orig_claim(sub, worker, now, ttl, max_running=max_running)

        def wrapped_queued2() -> list[Submission]:
            nonlocal intercept_queued2
            rows = orig_queued2()
            if intercept_queued2:
                intercept_queued2 = False
                release_claim.set()
                assert claim_done.wait(timeout=5)
                retry_sync_done.wait(timeout=0.15)
            return rows

        monkeypatch.setattr(svc2.store, "claim_submission", wrapped_claim)
        monkeypatch.setattr(svc2.store, "queued", wrapped_queued2)

        def run_retry() -> Json:
            try:
                return svc2.submit_patch(args2, background=False)
            finally:
                retry_sync_done.set()

        with ThreadPoolExecutor(2) as pool:
            retry_fut = pool.submit(run_retry)
            # Wait until caller retry is registered in-flight right before claim_submission.
            retry_barrier.wait(timeout=5)
            intercept_queued2 = True
            dispatch_fut2 = pool.submit(svc2._dispatch_queued)
            dispatch_fut2.result(timeout=5)
            retry_res = retry_fut.result(timeout=5)

        assert retry_res["status"] == "queued"
        assert calls2 == 2
        with svc2._schedule_lock:
            assert svc2._sync_failed == {sid2: 2}

        # Subsequent expire()/_dispatch_queued() must still keep S caller-retried.
        after = svc2.get_receipt(GetReceiptArgs(submission_id=sid2))
        assert after["status"] == "queued"
    finally:
        release_claim.set()
        svc2.close()

    assert calls2 == 2
    row2 = svc2.store.find(submission_id=sid2)
    assert row2 is not None and row2.state == "queued" and row2.witness_attempts == 2
    with svc2._schedule_lock:
        assert svc2._sync_failed == {sid2: 2}


# --- P2-TIGER-05: bounds on hanging Witness calls and on pending submissions ----


class HangingWitness:
    """Calls hang until released, one event for each. Entering one passes the deadline."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.now = 0.0
        self.hang = True
        self.threads: list[threading.Thread] = []
        self.release: list[threading.Event] = []
        self.fail = False
        fake = SimpleNamespace(monotonic=lambda: self.now, sleep=time.sleep, time=time.time)
        monkeypatch.setattr("swarmlab.mcp.service.time", fake)

    def __call__(self, problem: ProblemSpec, attempt: Attempt, /) -> VerificationReceipt:
        self.threads.append(threading.current_thread())
        if self.hang:
            event = threading.Event()
            self.release.append(event)
            self.pass_deadline()
            assert event.wait(30)
            if self.fail:
                raise RuntimeError("late failure")
        return sample_witness()(problem, attempt)

    def pass_deadline(self) -> None:
        self.now += 2 * GOLOMB.verification_seconds

    def let_return(self, index: int) -> None:
        self.release[index].set()
        self.threads[index].join(30)
        assert not self.threads[index].is_alive()

    def close(self) -> None:
        for event in self.release:
            event.set()


def drain_pool(service: BountyService) -> None:
    """Wait for the pool's current jobs. Needs workers=1, so that jobs run in order."""
    service._pool.submit(lambda: None).result(30)


def state_of(service: BountyService, result: Json) -> str:
    """Read the row directly: a request could start checks."""
    found = service.store.find(submission_id=str(result["submission_id"]))
    assert found is not None
    return found.state


def submit_background(service: BountyService, patch: str, who: str) -> Json:
    lease = claim(service, who)
    commit(service, lease, patch, who)
    args = SubmitPatchArgs(lease_id=lease, contributor_id=who, patch_diff=patch, nonce=NONCE)
    return service.submit_patch(args, background=True)


def receipt_of(service: BountyService, result: Json) -> Json:
    query = GetReceiptArgs(submission_id=str(result["submission_id"]))
    return obj(service.get_receipt(query)["receipt"])


def test_witness_places_are_bounded_and_come_back(
    tmp_path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    witness = HangingWitness(monkeypatch)
    svc = make_service(tmp_path, clock, witness, Limits(workers=1, max_witness_checks=2))
    try:
        idle = claim(svc, "idle")
        stuck = [submit(svc, ruler_patch(RULER_55), who) for who in ("alice", "bob")]
        for result in stuck:  # The second one is at the limit and still runs.
            assert obj(result["receipt"])["failure_reason"] == "Witness deadline exceeded"

        # One above the limit: it stays queued and no thread is started.
        carol = submit(svc, ruler_patch(RULER_70), "carol")
        assert carol["status"] == "queued" and "places are taken" in str(carol["waiting_reason"])
        assert len(witness.threads) == 2
        row = svc.store.queued()[0]
        assert row.witness_attempts == 0 and svc.store.running_count() == 0

        # Other requests and lease expiry go on.
        clock.now += Limits().lease_seconds
        assert len(list_bounties(svc)) == len(SAMPLE_BOUNTIES)
        refused("lease_expired", lambda: commit(svc, idle, ruler_patch(RULER_70), "idle"))
        assert svc.recover() == 1 and len(witness.threads) == 2

        # A returned call gives its place back, also after an error, and publishes nothing.
        witness.hang = False
        witness.fail = True
        witness.let_return(0)
        assert svc.recover() == 1
        assert receipt_of(svc, carol)["candidate_metric"] == 70
        witness.fail = False
        witness.let_return(1)
        assert [receipt_of(svc, r) for r in stuck] == [obj(r["receipt"]) for r in stuck]
        assert svc.store.current_best()[GOLOMB.bounty_id] == 70
        assert svc._checking == svc._calls == set()
        assert "waiting_reason" not in submit(svc, ruler_patch(RULER_55), "dave")
    finally:
        witness.close()
        svc.close()


def test_next_request_starts_checks_after_a_call_returned(
    tmp_path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    witness = HangingWitness(monkeypatch)
    svc = make_service(tmp_path, clock, witness, Limits(workers=1, max_witness_checks=1))
    try:
        submit(svc, ruler_patch(RULER_55))
        bob = submit(svc, ruler_patch(RULER_70), "bob")
        assert bob["status"] == "queued" and len(witness.threads) == 1
        witness.hang = False
        witness.let_return(0)
        drain_pool(svc)
        assert state_of(svc, bob) == "queued"
        list_bounties(svc)
        drain_pool(svc)
        assert state_of(svc, bob) == "verified"
    finally:
        witness.close()
        svc.close()


def test_request_during_a_deferral_does_not_lose_the_wakeup(
    tmp_path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    witness = HangingWitness(monkeypatch)
    svc = make_service(tmp_path, clock, witness, Limits(workers=1, max_witness_checks=1))
    deferred, go = threading.Event(), threading.Event()
    retry = svc._retry

    def paused(submission: Submission) -> object:
        result = retry(submission)
        deferred.set()
        assert go.wait(30)
        return result

    try:
        submit(svc, ruler_patch(RULER_55))
        witness.hang = False
        monkeypatch.setattr(svc, "_retry", paused)
        bob = submit_background(svc, ruler_patch(RULER_70), "bob")
        assert deferred.wait(30)
        witness.let_return(0)
        list_bounties(svc)  # Skips Bob: he still counts as scheduled.
        assert state_of(svc, bob) == "queued"
        go.set()
        for _ in range(2):  # The deferred job, then the one it schedules.
            drain_pool(svc)
        assert state_of(svc, bob) == "verified"
    finally:
        go.set()
        witness.close()
        svc.close()


def test_capacity_is_read_while_no_job_looks_for_a_worker(
    service: BountyService, monkeypatch: pytest.MonkeyPatch
) -> None:
    held: list[bool] = []

    def full() -> bool:
        held.append(BountyService._workers_lock.locked())
        return False

    monkeypatch.setattr(service, "_full", full)
    assert service._place_free()
    assert held == [True]


def failed_once(service: BountyService, result: Json) -> None:
    """The submission waits for its caller after one synchronous failure."""
    assert [r.witness_attempts for r in service.store.queued()] == [1]
    assert service._sync_failed == {result["submission_id"]: 1}


@pytest.mark.parametrize("path", ["background", "sync"])
def test_old_deferral_does_not_retry_a_newer_failure(
    tmp_path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    witness = HangingWitness(monkeypatch)
    limits = Limits(workers=1, max_witness_checks=1, retry_delay_ms=1)
    svc = make_service(tmp_path, clock, witness, limits)
    deferred, go = threading.Event(), threading.Event()
    run_once, patch = svc._run_witness_once, ruler_patch(RULER_70)

    def paused(submission: Submission, **kwargs: bool) -> object:
        result = run_once(submission, **kwargs)
        assert result[1] == "no_place"
        deferred.set()
        assert go.wait(30)
        return result

    dispatch, dispatched = svc._dispatch_queued, list[str | None]()

    def recorded(only: str | None = None) -> None:
        dispatched.append(only)
        dispatch(only)

    try:
        submit(svc, ruler_patch(RULER_55))
        lease = claim(svc, "bob")
        commit(svc, lease, patch, "bob")
        args = SubmitPatchArgs(lease_id=lease, contributor_id="bob", patch_diff=patch, nonce=NONCE)
        monkeypatch.setattr(svc, "_run_witness_once", paused)
        with ThreadPoolExecutor(1) as pool:
            older = pool.submit(svc.submit_patch, args, background=path == "background")
            try:
                assert deferred.wait(30)
                monkeypatch.setattr(svc, "_run_witness_once", run_once)
                witness.let_return(0)
                monkeypatch.setattr(svc, "_witness", offline)
                newer = reveal(svc, lease, patch, "bob")
                failed_once(svc, newer)
                monkeypatch.setattr(svc, "_dispatch_queued", recorded)
            finally:
                go.set()
            older.result(30)
        for _ in range(3):
            drain_pool(svc)
        failed_once(svc, newer)
        assert dispatched == [newer["submission_id"]]
        # The caller can still retry the failed attempt.
        monkeypatch.setattr(svc, "_witness", sample_witness())
        assert reveal(svc, lease, patch, "bob")["status"] == "verified"
    finally:
        go.set()
        witness.close()
        svc.close()


def test_waiting_job_does_not_retry_a_newer_failure(
    tmp_path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    svc = make_service(tmp_path, clock, offline, Limits(workers=1, retry_delay_ms=1))
    go, patch = threading.Event(), ruler_patch(RULER_70)
    lease = claim(svc, "bob")
    commit(svc, lease, patch, "bob")
    args = SubmitPatchArgs(lease_id=lease, contributor_id="bob", patch_diff=patch, nonce=NONCE)
    try:
        svc._pool.submit(go.wait, 30)
        svc.submit_patch(args, background=True)  # The job is for attempt 0, and has to wait.
        newer = reveal(svc, lease, patch, "bob")
        carol = submit(svc, ruler_patch(RULER_55), "carol")
        del svc._sync_failed[str(carol["submission_id"])]  # As if left by an earlier process.
        go.set()
        for _ in range(3):
            drain_pool(svc)
        failed_once(svc, newer)
        assert state_of(svc, carol) == "rejected"  # The job still starts other queued checks.
    finally:
        go.set()
        svc.close()


@pytest.mark.parametrize("path", ["background", "sync"])
def test_overtaken_check_does_not_retry_a_newer_failure(
    tmp_path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    svc = make_service(tmp_path, clock, offline, Limits(workers=1, retry_delay_ms=1))
    reload, patch = svc._reload, ruler_patch(RULER_70)
    lease = claim(svc, "bob")
    commit(svc, lease, patch, "bob")
    args = SubmitPatchArgs(lease_id=lease, contributor_id="bob", patch_diff=patch, nonce=NONCE)
    replies: list[Json] = []

    def caller_comes_first(submission: Submission) -> Submission:
        if [r.witness_attempts for r in svc.store.queued()] == [1]:  # Just requeued.
            monkeypatch.setattr(svc, "_reload", reload)
            replies.append(reveal(svc, lease, patch, "bob"))
        return reload(submission)

    monkeypatch.setattr(svc, "_reload", caller_comes_first)
    svc.submit_patch(args, background=path == "background")
    for _ in range(3):
        drain_pool(svc)
    assert [r["status"] for r in replies] == ["queued"]
    assert [r.witness_attempts for r in svc.store.queued()] == [2]
    assert svc._sync_failed == {replies[0]["submission_id"]: 2}
    svc.close()


@pytest.mark.parametrize("path", ["background", "sync"])
def test_submit_keeps_a_failure_that_is_newer_than_its_read(
    tmp_path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    svc = make_service(tmp_path, clock, offline, Limits(workers=1, retry_delay_ms=1))
    reload, patch = svc._reload, ruler_patch(RULER_70)
    lease = claim(svc, "bob")
    commit(svc, lease, patch, "bob")
    args = SubmitPatchArgs(lease_id=lease, contributor_id="bob", patch_diff=patch, nonce=NONCE)

    def then_fail(submission: Submission) -> Submission:
        monkeypatch.setattr(svc, "_reload", reload)
        row = reload(submission)
        with monkeypatch.context() as patched:
            # This call had looked for queued work before Bob's row was queued.
            patched.setattr(svc, "expire", lambda: None)
            reveal(svc, lease, patch, "bob")
        return row  # Read before the failure: attempt 0.

    monkeypatch.setattr(svc, "_reload", then_fail)
    bob = svc.submit_patch(args, background=path == "background")
    for _ in range(3):
        drain_pool(svc)
    failed_once(svc, bob)
    svc.close()


@pytest.mark.parametrize("path", ["sync", "background", "recover"])
def test_retry_before_the_failed_call_returns_is_kept(
    tmp_path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    witness = HangingWitness(monkeypatch)
    svc = make_service(tmp_path, clock, offline, Limits(workers=1, max_witness_checks=1))
    run_once, patch = svc._run_witness_once, ruler_patch(RULER_70)
    lease = claim(svc, "bob")
    commit(svc, lease, patch, "bob")
    args = SubmitPatchArgs(lease_id=lease, contributor_id="bob", patch_diff=patch, nonce=NONCE)

    def then_retry(submission: Submission, **kwargs: bool) -> object:
        result = run_once(submission, **kwargs)
        monkeypatch.setattr(svc, "_run_witness_once", run_once)
        assert svc._sync_failed == {submission.submission_id: 1}
        monkeypatch.setattr(svc, "_witness", witness)
        submit(svc, ruler_patch(RULER_55))  # Takes the only place.
        if path == "recover":
            assert svc.recover() == 1
        else:
            assert svc.submit_patch(args, background=path == "background")["status"] == "queued"
        drain_pool(svc)
        assert len(witness.threads) == 1 and svc._sync_failed == {}
        return result

    try:
        monkeypatch.setattr(svc, "_run_witness_once", then_retry)
        bob = svc.submit_patch(args)
        assert bob["status"] == "queued" and svc._sync_failed == {}
        witness.hang = False
        witness.let_return(0)
        list_bounties(svc)
        drain_pool(svc)
        assert state_of(svc, bob) == "verified"
    finally:
        witness.close()
        svc.close()


def test_background_retry_behind_an_older_job_is_kept(
    tmp_path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    svc = make_service(tmp_path, clock, offline, Limits(workers=1))
    go, patch = threading.Event(), ruler_patch(RULER_70)
    lease = claim(svc, "bob")
    commit(svc, lease, patch, "bob")
    args = SubmitPatchArgs(lease_id=lease, contributor_id="bob", patch_diff=patch, nonce=NONCE)
    process, jobs = svc._process, list[int]()

    def counted(submission: Submission) -> None:
        jobs.append(submission.witness_attempts)
        process(submission)

    monkeypatch.setattr(svc, "_process", counted)
    try:
        svc._pool.submit(go.wait, 30)
        svc.submit_patch(args, background=True)
        failed_once(svc, reveal(svc, lease, patch, "bob"))
        monkeypatch.setattr(svc, "_witness", sample_witness())
        bob = svc.submit_patch(args, background=True)
        assert bob["status"] == "queued" and svc._sync_failed == {}
        go.set()
        for _ in range(3):
            drain_pool(svc)
        # The old job ends without a check and starts one job for the new attempt.
        assert state_of(svc, bob) == "verified" and jobs == [0, 1]
    finally:
        go.set()
        svc.close()


def test_one_job_makes_all_background_attempts(
    tmp_path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    svc = make_service(tmp_path, clock, offline, Limits(workers=1, retry_delay_ms=1))
    process, jobs = svc._process, list[int]()

    def counted(submission: Submission) -> None:
        jobs.append(submission.witness_attempts)
        process(submission)

    monkeypatch.setattr(svc, "_process", counted)
    bob = submit_background(svc, ruler_patch(RULER_70), "bob")
    for _ in range(4):
        drain_pool(svc)
    # A new job for each attempt would skip the backoff between them.
    assert state_of(svc, bob) == "rejected" and jobs == [0]
    svc.close()


def test_lost_lease_leaves_no_failure_mark(tmp_path: Path, clock: Clock) -> None:
    peer = make_service(tmp_path, clock)

    def reclaimed(problem: ProblemSpec, attempt: Attempt, /) -> VerificationReceipt:
        clock.now += Limits().running_lease_ttl_s
        peer.expire(dispatch=False)
        raise RuntimeError("offline")

    svc = make_service(tmp_path, clock, reclaimed, Limits(workers=1))
    bob = submit(svc, ruler_patch(RULER_70), "bob")
    assert [r.witness_attempts for r in svc.store.queued()] == [1]
    assert bob["status"] == "queued" and svc._sync_failed == {}
    svc.close()
    peer.close()


def test_recover_keeps_a_failure_that_is_newer_than_its_list(
    tmp_path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    svc = make_service(tmp_path, clock, offline, Limits(workers=1))
    patch, queued = ruler_patch(RULER_70), svc.store.queued
    lease = claim(svc, "bob")
    commit(svc, lease, patch, "bob")
    reveal(svc, lease, patch, "bob")

    def then_fail_again() -> list[Submission]:
        rows = queued()
        monkeypatch.setattr(svc.store, "queued", queued)
        reveal(svc, lease, patch, "bob")
        return rows

    monkeypatch.setattr(svc.store, "queued", then_fail_again)
    assert svc.recover() == 1
    (row,) = queued()
    assert row.witness_attempts == 2 and svc._sync_failed == {row.submission_id: 2}
    svc.close()


def test_deferred_retry_of_a_failed_attempt_can_start_later(
    tmp_path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    witness = HangingWitness(monkeypatch)
    svc = make_service(tmp_path, clock, witness, Limits(workers=1, max_witness_checks=1))
    patch = ruler_patch(RULER_70)
    try:
        monkeypatch.setattr(svc, "_witness", offline)
        lease = claim(svc, "bob")
        commit(svc, lease, patch, "bob")
        failed_once(svc, reveal(svc, lease, patch, "bob"))
        monkeypatch.setattr(svc, "_witness", witness)
        submit(svc, ruler_patch(RULER_55))
        bob = reveal(svc, lease, patch, "bob")
        assert "waiting_reason" in bob and svc._sync_failed == {}
        witness.hang = False
        witness.let_return(0)
        list_bounties(svc)
        drain_pool(svc)
        assert state_of(svc, bob) == "verified"
    finally:
        witness.close()
        svc.close()


def test_busy_retry_of_a_failed_attempt_can_start_later(tmp_path: Path, clock: Clock) -> None:
    svc = make_service(tmp_path, clock, offline, Limits(workers=1))
    patch = ruler_patch(RULER_70)
    lease = claim(svc, "bob")
    commit(svc, lease, patch, "bob")
    failed_once(svc, reveal(svc, lease, patch, "bob"))
    alice = submit(svc, ruler_patch(RULER_55))
    row = svc.store.find(submission_id=str(alice["submission_id"]))
    assert row is not None and svc.store.start(row, "remote", clock(), 1800)
    bob = reveal(svc, lease, patch, "bob")
    assert bob["status"] == "queued" and bob["submission_id"] not in svc._sync_failed
    row = svc.store.find(submission_id=str(alice["submission_id"]))
    assert row is not None
    svc._finalize(row, "running", Verdict.ERROR, None, "remote ended")
    svc._witness = sample_witness()
    list_bounties(svc)
    drain_pool(svc)
    assert state_of(svc, bob) == "verified"
    svc.close()


def test_failed_claim_of_a_retry_leaves_it_to_the_caller(
    tmp_path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    svc = make_service(tmp_path, clock, offline, Limits(workers=1, retry_delay_ms=1))
    patch = ruler_patch(RULER_70)
    lease = claim(svc, "bob")
    commit(svc, lease, patch, "bob")
    bob = reveal(svc, lease, patch, "bob")
    failed_once(svc, bob)

    def locked(*args: object, **kwargs: object) -> ClaimResult:
        raise sqlite3.OperationalError("database is locked")

    with monkeypatch.context() as patched:
        patched.setattr(svc.store, "claim_submission", locked)
        with pytest.raises(sqlite3.OperationalError, match="database is locked"):
            reveal(svc, lease, patch, "bob")
    for _ in range(3):
        svc.get_receipt(GetReceiptArgs(submission_id=str(bob["submission_id"])))
        drain_pool(svc)
    failed_once(svc, bob)
    monkeypatch.setattr(svc, "_witness", sample_witness())
    assert reveal(svc, lease, patch, "bob")["status"] == "verified"
    svc.close()


def test_refused_retry_keeps_a_failure_that_is_newer_than_its_read(
    tmp_path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered, release, requeued = threading.Event(), threading.Event(), threading.Event()

    def fail_when_released(problem: ProblemSpec, attempt: Attempt, /) -> VerificationReceipt:
        entered.set()
        assert release.wait(30)
        raise RuntimeError("offline")

    limits = Limits(workers=1, max_witness_checks=1, retry_delay_ms=1)
    svc = make_service(tmp_path, clock, fail_when_released, limits)
    reload, requeue, patch = svc._reload, svc.store.requeue, ruler_patch(RULER_70)
    lease = claim(svc, "bob")
    commit(svc, lease, patch, "bob")

    def tell(submission: Submission) -> bool:
        owned = requeue(submission)
        requeued.set()
        return owned

    monkeypatch.setattr(svc.store, "requeue", tell)
    with ThreadPoolExecutor(1) as pool:

        def fail_before_the_reload(submission: Submission) -> Submission:
            # The other call has the only place, so this one was refused. Now its check fails.
            monkeypatch.setattr(svc, "_reload", reload)
            release.set()
            assert requeued.wait(30)
            with svc._schedule_lock:  # The mark is written.
                return reload(submission)

        def other_call_starts(submission: Submission) -> Submission:
            monkeypatch.setattr(svc, "_reload", reload)
            row = reload(submission)  # Attempt 0.
            others.append(pool.submit(reveal, svc, lease, patch, "bob"))
            assert entered.wait(30)
            monkeypatch.setattr(svc, "_reload", fail_before_the_reload)
            return row

        others: list[Future[Json]] = []
        monkeypatch.setattr(svc, "_reload", other_call_starts)
        try:
            bob = reveal(svc, lease, patch, "bob")
        finally:
            release.set()
        assert others[0].result(30)["status"] == "queued"
    for _ in range(3):
        drain_pool(svc)
    failed_once(svc, bob)
    svc.close()


def test_single_dispatch_starts_only_that_submission(tmp_path: Path, clock: Clock) -> None:
    svc = make_service(tmp_path, clock, offline, Limits(workers=1))
    for who in ("alice", "bob"):
        submit(svc, ruler_patch(RULER_55), who)
    svc._sync_failed.clear()
    go = threading.Event()
    try:
        svc._pool.submit(go.wait, 30)
        chosen = svc.store.queued()[1].submission_id
        svc._dispatch_queued(chosen)
        assert svc._scheduled == {chosen}
    finally:
        go.set()
        svc.close()


@pytest.mark.parametrize("path", ["background", "sync", "recover"])
def test_place_freed_during_a_deferral_is_not_lost(
    tmp_path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    witness = HangingWitness(monkeypatch)
    svc = make_service(tmp_path, clock, witness, Limits(workers=1, max_witness_checks=1))
    end_check = svc._end_check
    armed = False
    seen: list[tuple[int, int]] = []

    def free_the_place_first(worker: str) -> None:
        nonlocal armed
        if armed:
            # Bob was refused, but still counts as scheduled or in flight.
            armed = False
            witness.let_return(0)
            list_bounties(svc)
            seen.append((len(svc.store.queued()), len(witness.threads)))
        end_check(worker)

    monkeypatch.setattr(svc, "_end_check", free_the_place_first)
    try:
        submit(svc, ruler_patch(RULER_55))
        witness.hang = False
        if path == "recover":
            bob = submit(svc, ruler_patch(RULER_70), "bob")
            armed = True
            assert svc.recover() == 1
        else:
            armed = True
            start = submit_background if path == "background" else submit
            bob = start(svc, ruler_patch(RULER_70), "bob")
        for _ in range(2):  # The deferred job, then the one it schedules.
            drain_pool(svc)
        assert seen == [(1, 1)] and state_of(svc, bob) == "verified"
    finally:
        witness.close()
        svc.close()


def test_next_request_starts_checks_after_a_check_ended(
    tmp_path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    witness = HangingWitness(monkeypatch)
    entered = threading.Event()
    monkeypatch.setattr(witness, "pass_deadline", entered.set)
    svc = make_service(tmp_path, clock, witness, Limits(workers=1, max_witness_checks=1))
    try:
        with ThreadPoolExecutor(1) as pool:
            alice = pool.submit(submit, svc, ruler_patch(RULER_55), "alice")
            assert entered.wait(30)
            witness.hang = False
            bob = submit(svc, ruler_patch(RULER_70), "bob")
            assert bob["status"] == "queued" and "waiting_reason" in bob
            witness.let_return(0)
            assert alice.result(30)["status"] == "verified"
        assert state_of(svc, bob) == "queued"
        list_bounties(svc)
        drain_pool(svc)
        assert state_of(svc, bob) == "verified"
    finally:
        witness.close()
        svc.close()


class HeldWitness:
    """Holds the first call until released. Real time, so no deadline passes."""

    def __init__(self) -> None:
        self.entered, self.release = threading.Event(), threading.Event()

    def __call__(self, problem: ProblemSpec, attempt: Attempt, /) -> VerificationReceipt:
        if not self.entered.is_set():
            self.entered.set()
            assert self.release.wait(60)
        return sample_witness()(problem, attempt)


def test_worker_that_ends_during_the_busy_check_is_not_missed(
    tmp_path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    witness = HeldWitness()
    svc = make_service(tmp_path, clock, witness, Limits(workers=1))
    settled = threading.Event()
    settle, running_workers = svc._settle, svc.store.running_workers

    def settle_and_tell() -> None:
        settle()
        if witness.release.is_set():
            settled.set()

    def end_first() -> set[str]:
        # Alice held the worker when Bob asked. Now she has a receipt, but is still active.
        witness.release.set()
        assert settled.wait(30)
        return running_workers()

    try:
        with ThreadPoolExecutor(1) as pool:
            alice = pool.submit(submit, svc, ruler_patch(RULER_55), "alice")
            assert witness.entered.wait(30)
            monkeypatch.setattr(svc, "_settle", settle_and_tell)
            monkeypatch.setattr(svc.store, "running_workers", end_first)
            assert submit(svc, ruler_patch(RULER_70), "bob")["status"] == "verified"
            assert alice.result(30)["status"] == "verified"
    finally:
        witness.release.set()
        svc.close()


def test_close_does_not_wait_for_a_worker_of_another_database(tmp_path: Path, clock: Clock) -> None:
    witness = HeldWitness()
    other = make_service(tmp_path / "other", clock, witness)
    svc = make_service(tmp_path / "own", clock, offline, Limits(workers=1))
    submit(svc, ruler_patch(RULER_55))
    assert svc.store.start(svc.store.queued()[0], "remote", clock(), 1800)
    try:
        with ThreadPoolExecutor(2) as pool:
            unrelated = pool.submit(submit, other, ruler_patch(RULER_55), "alice")
            assert witness.entered.wait(30)
            bob = submit_background(svc, ruler_patch(RULER_70), "bob")
            try:
                drain_pool(svc)  # Bob's job ends before anything is released.
                pool.submit(svc.close).result(30)
                assert not unrelated.done() and state_of(svc, bob) == "queued"
            finally:
                witness.release.set()
            assert unrelated.result(30)["status"] == "verified"
    finally:
        witness.release.set()
        svc.close()
        other.close()


def test_close_ends_the_wait_for_a_local_worker(
    tmp_path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    witness = HeldWitness()
    svc = make_service(tmp_path, clock, witness, Limits(workers=1))
    waiting = threading.Event()
    running_workers = svc.store.running_workers

    def tell() -> set[str]:
        waiting.set()
        return running_workers()

    monkeypatch.setattr(svc.store, "running_workers", tell)
    try:
        with ThreadPoolExecutor(2) as pool:
            alice = pool.submit(submit, svc, ruler_patch(RULER_55), "alice")
            assert witness.entered.wait(30)
            bob = submit_background(svc, ruler_patch(RULER_70), "bob")
            assert waiting.wait(30)
            try:
                pool.submit(svc.close).result(30)
                assert not alice.done() and state_of(svc, bob) == "queued"
            finally:
                witness.release.set()
            assert alice.result(30)["status"] == "verified"
    finally:
        witness.release.set()
        svc.close()


def test_recover_spends_one_attempt(tmp_path: Path, clock: Clock) -> None:
    limits = Limits(workers=1, max_witness_checks=1)
    first = make_service(tmp_path, clock, offline, limits)
    submit(first, ruler_patch(RULER_55))
    first.close()
    svc = make_service(tmp_path, clock, offline, limits)
    assert svc.recover() == 1
    drain_pool(svc)
    assert [row.witness_attempts for row in svc.store.queued()] == [2]
    svc.close()


def test_recover_retries_only_the_deferred_check(
    tmp_path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = make_service(tmp_path, clock, offline)
    alice = submit(first, ruler_patch(RULER_55))
    bob = submit(first, ruler_patch(RULER_70), "bob")
    first.close()

    def offline_for_alice(problem: ProblemSpec, attempt: Attempt, /) -> VerificationReceipt:
        return (offline if attempt.contributor_id == "alice" else sample_witness())(
            problem, attempt
        )

    limits = Limits(workers=1, max_witness_checks=1, retry_delay_ms=1)
    svc = make_service(tmp_path, clock, offline_for_alice, limits)
    end_check, ended = svc._end_check, list[str]()

    def take_the_place_for_bob(worker: str) -> None:
        end_check(worker)
        ended.append(worker)
        with svc._calls_lock:
            if len(ended) == 1:  # Alice's check has failed. A leftover call fills the service.
                svc._calls.add("leftover")
            else:  # It returns after Bob was refused.
                svc._calls.discard("leftover")

    monkeypatch.setattr(svc, "_end_check", take_the_place_for_bob)
    assert svc.recover() == 2
    for _ in range(2):
        drain_pool(svc)
    assert len(ended) == 3 and state_of(svc, bob) == "verified"
    assert [(r.submission_id, r.witness_attempts) for r in svc.store.queued()] == [
        (alice["submission_id"], 2)
    ]
    svc.close()


@pytest.mark.parametrize("reason", ["no_place", "busy"])
def test_deferred_check_does_not_spin(
    tmp_path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    witness = HangingWitness(monkeypatch)
    svc = make_service(tmp_path, clock, witness, Limits(workers=1, max_witness_checks=1))
    try:
        if reason == "no_place":
            submit(svc, ruler_patch(RULER_55))
        else:
            other = make_service(tmp_path, clock, offline)
            submit(other, ruler_patch(RULER_55))
            assert other.store.start(other.store.queued()[0], "remote", clock(), 1800)
            other.close()
        retry, results = svc._retry, list[object]()

        def counted(submission: Submission) -> object:
            results.append(retry(submission))
            return results[-1]

        monkeypatch.setattr(svc, "_retry", counted)
        bob = submit_background(svc, ruler_patch(RULER_70), "bob")
        for _ in range(3):
            drain_pool(svc)
        assert results == [reason] and state_of(svc, bob) == "queued"
    finally:
        witness.close()
        svc.close()


def test_check_between_calls_holds_its_place(
    tmp_path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    witness = HangingWitness(monkeypatch)
    svc = make_service(tmp_path, clock, witness, Limits(workers=2, max_witness_checks=2))
    registered, go = threading.Event(), threading.Event()
    run_registered = svc._run_registered

    def paused(
        submission: Submission, spec: BountySpec, worker: str, ttl: int, caller_retries: bool
    ) -> Submission:
        registered.set()
        assert go.wait(30)
        return run_registered(submission, spec, worker, ttl, caller_retries)

    try:
        submit(svc, ruler_patch(RULER_55))
        witness.hang = False
        with ThreadPoolExecutor(1) as pool:
            monkeypatch.setattr(svc, "_run_registered", paused)
            carol = pool.submit(submit, svc, ruler_patch(RULER_55), "carol")
            try:
                assert registered.wait(30)
                monkeypatch.setattr(svc, "_run_registered", run_registered)
                bob = submit(svc, ruler_patch(RULER_70), "bob")
                assert bob["status"] == "queued" and len(witness.threads) == 1
            finally:
                go.set()
            assert carol.result(30)["status"] == "verified"
    finally:
        witness.close()
        svc.close()


def test_timed_replicates_share_one_place(tmp_path: Path) -> None:
    spec = GOLOMB.model_copy(update={"timed": True})
    limits = Limits(workers=1, max_witness_checks=1)
    svc = BountyService(tmp_path, [spec], sample_witness(), principal=None, limits=limits)
    for who in ("alice", "bob"):
        assert submit(svc, ruler_patch(RULER_55), who)["status"] in ("verified", "rejected")
    assert not svc.store.queued()
    svc.close()


def test_close_starts_no_checks_behind_a_stuck_call(
    tmp_path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    witness = HangingWitness(monkeypatch)
    entered = threading.Event()
    pass_deadline = witness.pass_deadline

    def first_waits() -> None:
        if entered.is_set():
            pass_deadline()
        entered.set()

    monkeypatch.setattr(witness, "pass_deadline", first_waits)
    svc = make_service(tmp_path, clock, witness, Limits(workers=1, max_witness_checks=4))
    shutdown = svc._pool.shutdown

    def deadline_then_shutdown(wait: bool) -> None:
        pass_deadline()  # close() has started, and the first call still hangs.
        shutdown(wait=wait)

    monkeypatch.setattr(svc._pool, "shutdown", deadline_then_shutdown)
    try:
        for i in range(3):
            submit_background(svc, ruler_patch(RULER_55 + " " * i + "\n"), f"user{i}")
        assert entered.wait(30)
        svc.close()
        assert not svc._place_free()  # Places are left, but recover() must not try again.
        assert len(witness.threads) == 1
        assert len(svc.store.queued()) == 2
        witness.let_return(0)  # Nor does a call that returns after close().
        assert len(witness.threads) == 1 and svc._scheduled == set()
        assert len(svc.store.queued()) == 2
    finally:
        witness.close()
    restarted = make_service(tmp_path, clock)
    assert restarted.recover() == 2 and not restarted.store.queued()
    restarted.close()


def test_waiting_for_a_worker_holds_no_witness_place(
    tmp_path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered, release = threading.Event(), threading.Event()

    def slow(problem: ProblemSpec, attempt: Attempt, /) -> VerificationReceipt:
        entered.set()
        assert release.wait(30)
        return sample_witness()(problem, attempt)

    svc = make_service(tmp_path, clock, slow, Limits(workers=1, max_witness_checks=2))
    claim_submission = svc.store.claim_submission
    busy = 0

    def count_busy(
        sub: Submission, worker: str, now: float, ttl: int, *, max_running: int | None = None
    ) -> ClaimResult:
        nonlocal busy
        outcome = claim_submission(sub, worker, now, ttl, max_running=max_running)
        busy += outcome == "busy"
        if busy == 3:
            release.set()
        return outcome

    monkeypatch.setattr(svc.store, "claim_submission", count_busy)
    try:
        with ThreadPoolExecutor(2) as pool:
            first = pool.submit(submit, svc, ruler_patch(RULER_55), "alice")
            assert entered.wait(30)
            second = pool.submit(submit, svc, ruler_patch(RULER_70), "bob")
            try:
                assert second.result(30)["status"] == "verified"
            finally:
                release.set()
            assert first.result(30)["status"] == "verified"
    finally:
        svc.close()


def test_witness_places_must_cover_the_workers() -> None:
    assert Limits(workers=4, max_witness_checks=4).max_witness_checks == 4
    with pytest.raises(ValueError, match="max_witness_checks must be >= workers"):
        Limits(workers=5, max_witness_checks=4)


def test_pending_submissions_are_bounded_per_bounty(tmp_path: Path, clock: Clock) -> None:
    calls: list[str] = []

    def counted(problem: ProblemSpec, attempt: Attempt, /) -> VerificationReceipt:
        calls.append(attempt.contributor_id)
        return sample_witness()(problem, attempt)

    svc = make_service(tmp_path, clock, counted, Limits(max_waiting_per_bounty=2))
    path = SIDON.problem.allowed_paths[0]
    sidon = make_diff(path, SIDON.base_files[path], "1 2 7 11 24 27 35 42 54 56\n")
    commit(svc, claim(svc, "erin", SIDON), sidon, "erin")
    first, patch = claim(svc), ruler_patch(RULER_70)
    commit(svc, first, patch)
    waiting = [
        submit(svc, ruler_patch(RULER_55 + " " * i + "\n"), who)
        for i, who in enumerate(("bob", "carol"))
    ]
    assert [r["status"] for r in waiting] == ["pending", "pending"]

    # One above the limit: refused before the Witness runs, and nothing is used up.
    late_patch = ruler_patch(RULER_55 + "\n\n")
    late = claim(svc, "dave")
    commit(svc, late, late_patch, "dave")
    for _ in range(2):
        refused("pending_full", lambda: reveal(svc, late, late_patch, "dave"))
    assert calls == ["bob", "carol"]
    # Another bounty has its own limit.
    assert submit(svc, sidon, "frank", SIDON)["status"] == "pending"

    # The others wait for the earliest commitment, so the limit must not refuse it.
    assert obj(reveal(svc, first, patch)["receipt"])["baseline_metric"] == 80
    assert [receipt_of(svc, r)["baseline_metric"] for r in waiting] == [70, 55]
    assert reveal(svc, late, late_patch, "dave")["status"] == "verified"
    svc.close()


def test_queued_and_running_submissions_count_as_waiting(tmp_path: Path, clock: Clock) -> None:
    svc = make_service(tmp_path, clock, offline, Limits(max_waiting_per_bounty=2))
    commit(svc, claim(svc), ruler_patch(RULER_70))
    for who in ("bob", "carol"):
        assert submit(svc, ruler_patch(RULER_55), who)["status"] == "queued"
    assert svc.store.start(svc.store.queued()[0], "remote", clock(), 1800)
    refused("pending_full", lambda: submit(svc, ruler_patch(RULER_55), "dave"))
    svc.close()


def test_queued_or_running_work_is_an_earlier_commitment(tmp_path: Path, clock: Clock) -> None:
    svc = make_service(tmp_path, clock, offline, Limits(max_waiting_per_bounty=1))
    assert submit(svc, ruler_patch(RULER_70))["status"] == "queued"
    refused("pending_full", lambda: submit(svc, ruler_patch(RULER_55), "bob"))
    assert svc.store.start(svc.store.queued()[0], "remote", clock(), 1800)
    refused("pending_full", lambda: submit(svc, ruler_patch(RULER_55), "carol"))
    svc.close()


def test_new_commitments_do_not_extend_a_settling_pass(
    tmp_path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    svc, peer = make_service(tmp_path, clock), make_service(tmp_path, clock)
    monkeypatch.setattr(peer, "_settle", lambda: None)
    commit(peer, claim(peer), ruler_patch(RULER_70))
    waiting = [submit(peer, ruler_patch(RULER_55), "bob")]
    pages: list[list[str]] = []
    pending = svc.store.pending

    def one_more_each_time(*bounds: int) -> list[tuple[int, Submission, str]]:
        if len(pages) < 5:
            patch = ruler_patch(RULER_55 + " " * (len(pages) + 1) + "\n")
            waiting.append(submit(peer, patch, f"late{len(pages)}"))
        rows = pending(*bounds)
        pages.append([sub.submission_id for _, sub, _ in rows])
        return rows

    with monkeypatch.context() as patched:
        patched.setattr(svc.store, "pending", one_more_each_time)
        svc._settle()
    assert pages == [[waiting[0]["submission_id"]], []]
    assert [state_of(svc, r) for r in waiting] == ["pending"] * 3
    clock.now += 61
    svc.expire()
    assert [state_of(svc, r) for r in waiting] == ["verified"] * 3
    svc.close()
    peer.close()


def test_old_database_above_the_pending_limit_drains_in_batches(
    tmp_path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    batch = 16
    old = make_service(tmp_path, clock)
    monkeypatch.setattr(old, "_settle", lambda: None)  # Nothing can settle yet. Saves seconds.
    path = SIDON.problem.allowed_paths[0]
    sidon = [
        make_diff(path, SIDON.base_files[path], "1 2 7 11 24 27 35 42 54 56" + " " * i + "\n")
        for i in range(batch + 1)
    ]
    commit(old, claim(old, "erin", SIDON), sidon[0], "erin")
    commit(old, claim(old), ruler_patch(RULER_70))
    # More than one batch of a bounty that the next server does not know, in front.
    retired = [submit(old, p, f"sidon{i}", SIDON) for i, p in enumerate(sidon)]
    offered = [
        submit(old, ruler_patch(RULER_55 + " " * i + "\n"), f"golomb{i}") for i in range(batch + 1)
    ]
    assert {r["status"] for r in retired + offered} == {"pending"}
    old.close()

    svc = BountyService(
        tmp_path / "state",
        [GOLOMB],
        sample_witness(),
        principal=None,
        limits=Limits(max_waiting_per_bounty=2),
        clock=clock,
    )
    sizes: list[int] = []
    pending = svc.store.pending

    def sized(*after: int) -> list[tuple[int, Submission, str]]:
        rows = pending(*after)
        sizes.append(len(rows))
        return rows

    monkeypatch.setattr(svc.store, "pending", sized)
    clock.now += 61  # Both unrevealed commitments expire.
    svc.expire()
    assert max(sizes) == batch
    with contextlib.closing(sqlite3.connect(svc.store.path)) as conn:
        order = conn.execute("SELECT submission_id FROM receipts ORDER BY rowid").fetchall()
    assert [row[0] for row in order] == [r["submission_id"] for r in offered]
    assert all(receipt_of(svc, r)["verdict"] == "pass" for r in offered)
    left = [svc.store.find(submission_id=str(r["submission_id"])) for r in retired]
    assert {row.state for row in left if row is not None} == {"pending"}
    assert submit(svc, ruler_patch(RULER_70), "new")["status"] == "verified"
    svc.close()
    # The retired rows are kept and finish once their bounty is offered again.
    again = make_service(tmp_path, clock)
    assert all(receipt_of(again, r)["verdict"] == "pass" for r in retired)
    again.close()
