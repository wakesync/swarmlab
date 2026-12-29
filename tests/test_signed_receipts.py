"""Adversarial tests for signed Witness replies, receipt bindings and host separation."""

# ruff: noqa: F811

from __future__ import annotations

import json
import os
import socket
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from runpy import run_path
from typing import Any, cast
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from swarmlab.cluster import ed25519
from swarmlab.cluster import fleet_runner as fleet
from swarmlab.cluster.fleet_runner import NodePool, build_parser, config_from_args
from swarmlab.cluster.live_gate import PatchGuardGate
from swarmlab.cluster.worker_daemon import _load_witness_keypair
from swarmlab.contracts import (
    Attempt,
    EvidenceLevel,
    LedgerIntegrityError,
    LedgerStore,
    MetricDirection,
    ModelInfo,
    ProblemSpec,
    SandboxKind,
    Verdict,
    VerificationReceipt,
    VerifierSpec,
    compute_attempt_id,
    compute_receipt_id,
)
from swarmlab.contracts.fp2 import (
    FP2_FAST,
    FP2_INDEX,
    fp2_extract_timing_samples,
    fp2_invalid_output,
)
from swarmlab.contracts.models import (
    pubkey_is_trusted,
    verify_ed25519_signature,
    verify_receipt_signature,
    witness_receipt_signing_payload,
)
from swarmlab.core.relay import Policy
from swarmlab.harness import live_agent as live
from swarmlab.harness.host_identity import canonical_host_identity, is_same_host
from swarmlab.sandbox.anti_vacuity import AntiVacuityConfig
from swarmlab.sandbox.firecracker import CommandResult
from swarmlab.sandbox.local import LocalProcessBackend
from swarmlab.sandbox.witness import verify_attempt
from test_firecracker_cluster import TEST_TOKEN
from test_fp2_packs import PATHS, pinned_fixture, real_output_data
from test_fp2_packs import attempt as fp2_attempt
from test_fp2_packs import patch as fp2_patch
from test_run1_staging import (
    PATCH,
    _fleet_args,
    _verify,
    jailed_env,  # noqa: F401  # pyright: ignore[reportUnusedImport]
    worker_token,  # noqa: F401  # pyright: ignore[reportUnusedImport]
)
from witness_signing import REJECT_LINE, sign_receipt

KEY = ed25519.keypair_from_seed(b"\x01" * 32)
OTHER = ed25519.keypair_from_seed(b"\x02" * 32)
NONCE = "0" * 32
AGENT = Path(__file__).resolve().parents[1] / "scripts/ticket_rootfs/swarm_vsock_agent.py"

type Tamper = Callable[[dict[str, Any]], object]


def _problem(repo: str = "https://example.invalid/r.git", sha: str = "a" * 40) -> ProblemSpec:
    return ProblemSpec(
        problem_id="signed",
        title="signed",
        description="signed",
        repo_url=repo,
        base_sha=sha,
        allowed_paths=("a.txt",),
        frozen_paths=("frozen.txt",),
        verifier=VerifierSpec(
            command=("python3", "check.py"),
            timeout_seconds=30,
            metric_key="score",
            direction=MetricDirection.MAXIMIZE,
            parse_mode="exit_code",
        ),
    )


def _attempt(problem: ProblemSpec) -> Attempt:
    draft = Attempt(
        attempt_id="0" * 64,
        problem_id=problem.problem_id,
        base_sha=problem.base_sha,
        contributor_id="t",
        model=ModelInfo(family="t", model_name="t"),
        hypothesis="h",
        patch_diff=PATCH,
        changed_paths=("a.txt",),
        created_at=datetime.now(UTC),
    )
    return draft.model_copy(update={"attempt_id": compute_attempt_id(draft)})


def _seal(receipt: VerificationReceipt) -> VerificationReceipt:
    return receipt.model_copy(update={"receipt_id": compute_receipt_id(receipt)})


def _receipt(
    problem: ProblemSpec,
    attempt: Attempt,
    *,
    key: ed25519.Ed25519KeyPair = KEY,
    nonce: str = NONCE,
    run_id: str = "run-1",
    verdict: Verdict = Verdict.PASS,
    hostile: tuple[str, ...] = ("hostile",),
    **extra: Any,
) -> VerificationReceipt:
    passed = verdict is Verdict.PASS
    level = EvidenceLevel.VERIFIED_ORACLE if hostile else EvidenceLevel.LIMITED
    draft = VerificationReceipt(
        receipt_id="0" * 64,
        attempt_id=attempt.attempt_id,
        problem_id=problem.problem_id,
        verdict=verdict,
        metric_value=1.0 if passed else 0.0,
        metrics={"score": 1.0, "other": 2.0} if passed else {},
        evidence_level=level if passed else EvidenceLevel.UNTESTED,
        sandbox_kind=SandboxKind.OPENSWARM_FIRECRACKER,
        security_acceptance=True,
        environment_digest="e" * 64,
        stdout_sha256="1" * 64,
        stderr_sha256="2" * 64,
        duration_seconds=1.0,
        replayed_from_base_sha=problem.base_sha,
        verified_at=datetime.now(UTC),
        failure_reason=None if passed else "verifier exited nonzero",
        **extra,
    )
    return sign_receipt(
        draft, problem, attempt, key=key, nonce=nonce, run_id=run_id, hostile=hostile
    )


def _record(
    root: Path, problem: ProblemSpec, attempt: Attempt, receipt: VerificationReceipt, **kw: Any
) -> live.RecordedAttempt:
    return live.record_live_attempt(root, problem, attempt, receipt, [], "p", {}, **kw)


# -- wire replies against the real daemon ------------------------------------


def _exit(cmd: str) -> int:
    return 42 if "--swarmlab-hostile-v1" in cmd else 0


def _replay(
    env: Any, tamper: Tamper | None = None, **kwargs: Any
) -> tuple[ProblemSpec, Attempt, VerificationReceipt, live.WitnessTrace, str]:
    def stdout(cmd: str) -> str:
        return REJECT_LINE if _exit(cmd) else ""

    daemon, _, bare, sha = env(verify_exit=_exit, verify_stdout=stdout)
    problem = _problem(str(bare), sha)
    attempt = _attempt(problem)
    client = live.RemoteWorkerClient(f"http://127.0.0.1:{daemon.port}", token=TEST_TOKEN)
    if tamper is not None:
        send = client._request

        def request(method: str, path: str, *args: Any, **kw: Any) -> dict[str, object]:
            reply = send(method, path, *args, **kw)
            if path == "/v1/verify":
                tamper(cast(dict[str, Any], reply))
            return reply

        client._request = request
    receipt, trace = live.verify_with_remote_witness(
        problem,
        attempt,
        gate=PatchGuardGate(
            AntiVacuityConfig(hostile_commands=(("hostile", "--swarmlab-hostile-v1"),))
        ),
        witness=client,
        source=live.RepoSource(repo_path=str(bare)),
        session_daemon_id="work",
        session_base_sha=sha,
        shape=live.VMShape(vcpus=1, mem_mib=256),
        **kwargs,
    )
    return problem, attempt, receipt, trace, daemon._witness_keypair.public_key_hex


def test_daemon_reply_yields_a_signed_bound_receipt(jailed_env: Any, tmp_path: Path) -> None:
    problem, attempt, receipt, trace, pubkey = _replay(jailed_env, require_signed_witness=True)
    assert receipt.hostile_attestations and len(receipt.hostile_attestations) == 1
    assert receipt.verdict is Verdict.PASS, receipt
    assert receipt.evidence_level is EvidenceLevel.VERIFIED_ORACLE
    assert receipt.signer_pubkey_hex == pubkey
    assert receipt.patch_sha256 == live.sha256_utf8(PATCH)
    assert receipt.command_sha256 == live.sha256_utf8("python3 check.py")
    assert (receipt.daemon_id, receipt.run_id) == (trace.daemon_id, trace.run_id)
    assert receipt.request_nonce
    assert verify_receipt_signature(receipt, trusted_pubkeys=(pubkey,))
    pins = (pubkey,)
    assert _record(tmp_path, problem, attempt, receipt, trusted_witness_pubkeys=pins).promoted
    assert LedgerStore(tmp_path).load_receipt(receipt.receipt_id) == receipt


def _flip(field: str) -> Tamper:
    def tamper(reply: dict[str, Any]) -> None:
        value = reply[field]
        reply[field] = ("1" if value[0] == "0" else "0") + value[1:]

    return tamper


def _swap_key(reply: dict[str, Any]) -> None:
    reply["signer_pubkey_hex"] = OTHER.public_key_hex


def _strip(reply: dict[str, Any]) -> None:
    for key in ("request_nonce", "signer_pubkey_hex", "signature_hex", "envelope_signature_hex"):
        reply.pop(key)


def _set(**values: object) -> Tamper:
    return lambda reply: reply.update(values)


def _set_run(**values: object) -> Tamper:
    return lambda reply: reply["runner_receipt"].update(values)


@pytest.mark.parametrize(
    ("tamper", "reason"),
    [
        (_flip("signature_hex"), "receipt signature invalid"),
        (_flip("envelope_signature_hex"), "envelope signature invalid"),
        (_flip("environment_digest"), "envelope signature invalid"),
        (_flip("patch_sha256"), "patch digest"),
        (_swap_key, "public key mismatch"),
        (_strip, "request_nonce missing"),
        (_set(problem_id=None), "problem_id mismatch"),
        (_set(signed_metric_value=2.0), "envelope signature invalid"),
        (_set(security_acceptance=False), "envelope signature invalid"),
        (_set_run(exit_code=3), "envelope signature invalid"),
        (_set_run(stdout="forged"), "envelope signature invalid"),
        (_set_run(run_id="forged"), "envelope signature invalid"),
    ],
)
def test_tampered_reply_fails_closed(jailed_env: Any, tamper: Tamper, reason: str) -> None:
    _, _, receipt, trace, _ = _replay(jailed_env, tamper)
    assert receipt.verdict is Verdict.ERROR and not receipt.security_acceptance
    assert receipt.signature_hex is None and receipt.metric_value is None
    assert reason in (trace.attestation_error or "")


def test_unpinned_signer_fails(jailed_env: Any) -> None:
    pins = (OTHER.public_key_hex,)
    _, _, receipt, trace, _ = _replay(jailed_env, trusted_witness_pubkeys=pins)
    assert receipt.verdict is Verdict.ERROR
    assert "not trusted" in (trace.attestation_error or "")


def test_replayed_reply_fails(jailed_env: Any) -> None:
    first: dict[str, Any] = {}

    def replay(reply: dict[str, Any]) -> None:
        if first:
            reply.clear()
            reply.update(first)
        else:
            first.update(json.loads(json.dumps(reply)))

    # The hostile run gets the primary reply again, with its old nonce.
    _, _, receipt, trace, _ = _replay(jailed_env, replay)
    assert receipt.verdict is Verdict.ERROR
    assert "nonce mismatch" in (trace.transport_error or "")


def test_seen_nonce_is_rejected_with_a_valid_signature(jailed_env: Any) -> None:
    daemon, _, bare, sha = jailed_env()
    code, body = _verify(daemon, bare, sha, request_nonce=NONCE)
    assert code == 200, body
    result = live.parse_verify_envelope(body)
    seen: set[str] = set()

    def check(nonce: str = NONCE) -> str | None:
        return live.check_verify_envelope(
            result,
            expected_base_sha=sha,
            patch="",
            verify_cmd="python3 check.py",
            forbidden_daemon_id=None,
            expected_request_nonce=nonce,
            require_signature=True,
            seen_nonces=seen,
        )

    assert check("1" * 32) == "witness request_nonce mismatch"
    assert check() is None
    assert check() == "witness request_nonce replayed"


def test_same_host_replay_is_refused_or_capped(jailed_env: Any) -> None:
    host = socket.gethostname()
    _, _, receipt, _, _ = _replay(jailed_env, session_host=host.upper())
    assert receipt.verdict is Verdict.ERROR and "work session host" in str(receipt.failure_reason)
    _, _, receipt, trace, _ = _replay(jailed_env, session_host=host, allow_same_host_witness=True)
    assert receipt.verdict is Verdict.PASS and not receipt.security_acceptance
    assert receipt.evidence_level is EvidenceLevel.LIMITED and receipt.signature_hex is None
    assert trace.metadata()["same_host_witness_fallback"] is True
    assert not live.is_eligible_receipt(receipt)


@pytest.mark.parametrize(("uid", "status"), [(1000, 200), (None, 502), (0, 502), (1001, 502)])
def test_guest_uid_is_measured(jailed_env: Any, uid: int | None, status: int) -> None:
    reply = CommandResult(exit_code=0, stdout="", stderr="", elapsed_ms=1.0, guest_uid=uid)
    daemon, _, bare, sha = jailed_env(verify_reply=reply)
    code, body = _verify(daemon, bare, sha)
    assert code == status, body
    if status == 200:
        assert cast(dict[str, Any], body["runner_receipt"])["guest_uid"] == uid


@pytest.mark.parametrize("cmd", ["true", "sleep 30"])
def test_guest_agent_reports_the_real_uid(tmp_path: Path, cmd: str) -> None:
    run = cast(Callable[..., dict[str, Any]], run_path(str(AGENT))["run_command"])
    result = run(cmd, str(tmp_path), 0.5, {"PATH": "/usr/bin:/bin"}, ())
    assert result["guest_uid"] == os.getuid()


# -- receipts and the ledger ---------------------------------------------------


@pytest.mark.parametrize(
    "update",
    [
        {"metric_value": 9.0},
        {"patch_sha256": "f" * 64},
        {"command_sha256": "f" * 64},
        {"daemon_id": "other"},
        {"run_id": "other"},
        {"request_nonce": "f" * 32},
        {"problem_id": "other"},
        {"environment_digest": "f" * 64},
        {"stdout_sha256": "f" * 64},
        {"replayed_from_base_sha": "b" * 40},
        {"signature_hex": "0" * 128},
        {"signer_pubkey_hex": OTHER.public_key_hex},
        {"metrics": {"score": 1.0, "other": 3.0}},
        {"metrics": {"score": 1.0}},
        {"timing_samples_s": (0.1, 0.1)},
        {"timing_samples_s": None},
        {"warmup_samples_s": (0.1,)},
        {"warmup_samples_s": None},
        {"security_acceptance": False},
        {"verdict": Verdict.FAIL, "evidence_level": EvidenceLevel.UNTESTED},
        {"verdict": Verdict.ERROR, "evidence_level": EvidenceLevel.UNTESTED},
        {"hostile_attestations": None},
        {"hostile_attestations": ()},
        {"hostile_set_sha256": None},
        {"hostile_set_sha256": "f" * 64},
        {"hostile_set_sha256": None, "hostile_attestations": None},
    ],
)
def test_mutated_receipt_fails_even_with_a_recomputed_id(update: dict[str, object]) -> None:
    problem = _problem()
    receipt = _receipt(
        problem, _attempt(problem), timing_samples_s=(3.0, 1.0), warmup_samples_s=(9.0,)
    )
    assert verify_receipt_signature(receipt) and live.is_eligible_receipt(receipt)
    forged = _seal(receipt.model_copy(update=update))
    assert not verify_receipt_signature(forged) and not live.is_eligible_receipt(forged)


def test_ledger_enforces_signatures_pins_and_nonces(tmp_path: Path) -> None:
    problem = _problem()
    attempt = _attempt(problem)
    good = _receipt(problem, attempt)
    pins = (KEY.public_key_hex,)
    unsigned = _seal(good.model_copy(update={"signature_hex": None, "signer_pubkey_hex": None}))
    forged = _seal(good.model_copy(update={"metric_value": 9.0}))
    for bad in (_receipt(problem, attempt, key=OTHER), forged, unsigned):
        with pytest.raises(LedgerIntegrityError):
            _record(tmp_path, problem, attempt, bad, trusted_witness_pubkeys=pins)
    with pytest.raises(LedgerIntegrityError, match="duplicate request_nonce"):
        _record(tmp_path, problem, attempt, good, additional=[good])
    assert _record(tmp_path, problem, attempt, good, trusted_witness_pubkeys=pins).promoted
    with pytest.raises(LedgerIntegrityError, match="replayed request_nonce"):
        _record(tmp_path, problem, attempt, good, trusted_witness_pubkeys=pins)

    def seed(keys: tuple[str, ...]) -> object:
        floor = EvidenceLevel.LIMITED
        return live.guarded_frontier(
            tmp_path, problem, floor, Policy(), trusted_witness_pubkeys=keys
        )[0]

    assert seed(pins) is not None
    assert seed((OTHER.public_key_hex,)) is None and seed(()) is None


def test_relabelled_exit_code_failure_cannot_promote() -> None:
    problem = _problem()
    attempt = _attempt(problem)
    failed = _receipt(problem, attempt, verdict=Verdict.FAIL)
    assert verify_receipt_signature(failed)
    relabelled = _seal(
        failed.model_copy(
            update={
                "verdict": Verdict.PASS,
                "evidence_level": EvidenceLevel.LIMITED,
                "failure_reason": None,
            }
        )
    )
    assert not verify_receipt_signature(relabelled)
    assert live.measured_candidate(problem, attempt, [relabelled], EvidenceLevel.LIMITED) is None


def test_limited_receipt_cannot_be_inflated(tmp_path: Path) -> None:
    problem = _problem()
    attempt = _attempt(problem)
    limited = _receipt(problem, attempt, hostile=())
    donor = _receipt(problem, attempt, nonce="1" * 32, run_id="run-2")
    pins = (KEY.public_key_hex,)
    floor = EvidenceLevel.VERIFIED_ORACLE
    assert verify_receipt_signature(limited, trusted_pubkeys=pins, require_signed=True)
    policy: dict[str, Any] = {"trusted_witness_pubkeys": pins, "require_signed": True}
    updates: list[dict[str, object]] = [
        {},
        # A real proof from another replay by the same Witness does not transfer.
        {"hostile_attestations": donor.hostile_attestations},
        {
            "hostile_attestations": donor.hostile_attestations,
            "hostile_set_sha256": donor.hostile_set_sha256,
        },
    ]
    for update in updates:
        forged = _seal(limited.model_copy(update={**update, "evidence_level": floor}))
        assert not verify_receipt_signature(forged, trusted_pubkeys=pins, require_signed=True)
        with pytest.raises(LedgerIntegrityError):
            _record(tmp_path / "record", problem, attempt, forged, evidence_floor=floor, **policy)
        # A writer who bypasses publication still cannot move the frontier.
        root = tmp_path / f"raw-{len(update)}"
        store = LedgerStore(root)
        store.save_problem(problem)
        store.save_attempt(attempt)
        store.save_receipt(forged)
        assert live.guarded_frontier(root, problem, floor, Policy(), **policy)[0] is None
    # The proof of one primary cannot be moved to another primary with the same mutants.
    other = _receipt(problem, attempt, nonce="2" * 32, run_id="run-3")
    moved = other.model_copy(update={"hostile_attestations": donor.hostile_attestations})
    assert verify_receipt_signature(other) and not verify_receipt_signature(moved)
    root = tmp_path / "good"
    assert _record(root, problem, attempt, donor, evidence_floor=floor, **policy).promoted
    assert live.guarded_frontier(root, problem, floor, Policy(), **policy)[0] is not None


@pytest.mark.parametrize("pins", [None, (), {}])
def test_required_signatures_need_pinned_keys(tmp_path: Path, pins: Any) -> None:
    problem = _problem()
    attempt = _attempt(problem)
    forged = _receipt(problem, attempt, key=OTHER)  # Valid, but by a key nobody pinned.
    floor = EvidenceLevel.VERIFIED_ORACLE
    policy: dict[str, Any] = {"trusted_witness_pubkeys": pins, "require_signed": True}
    assert not verify_receipt_signature(forged, trusted_pubkeys=pins, require_signed=True)
    assert not live.is_eligible_receipt(forged, floor, **policy)
    with pytest.raises(LedgerIntegrityError, match="pinned"):
        _record(tmp_path, problem, attempt, forged, **policy)
    assert _record(
        tmp_path,
        problem,
        attempt,
        forged,
        require_signed=True,
        allow_unpinned_pubkeys=True,
    ).promoted
    assert live.guarded_frontier(tmp_path, problem, floor, Policy(), **policy)[0] is None
    opted = live.guarded_frontier(
        tmp_path, problem, floor, Policy(), require_signed=True, allow_unpinned_pubkeys=True
    )
    assert opted[0] is not None


def test_int_and_float_metrics_sign_identically() -> None:
    def payload(value: Any) -> bytes:
        return witness_receipt_signing_payload(
            daemon_id="d",
            run_id="r",
            request_nonce=NONCE,
            base_sha="a" * 40,
            patch_sha256="1" * 64,
            command_sha256="2" * 64,
            environment_digest="3" * 64,
            stdout_sha256="4" * 64,
            stderr_sha256="5" * 64,
            security_acceptance=True,
            witness_outcome="pass",
            metric_value=value,
            metrics={"m": value},
            timing_samples_s=(value,),
        )

    assert payload(1) == payload(1.0) and payload(1) != payload(2)
    for bad in (True, "1", float("nan"), 10**400):
        with pytest.raises(ValueError):
            payload(bad)


def test_quorum_needs_distinct_runs() -> None:
    problem = _problem()
    attempt = _attempt(problem)
    first = _receipt(problem, attempt)
    same_run = _receipt(problem, attempt, nonce="1" * 32)
    fresh = _receipt(problem, attempt, nonce="1" * 32, run_id="run-2")
    floor = EvidenceLevel.LIMITED
    assert live.measured_candidate(problem, attempt, [first, same_run], floor) is None
    assert live.measured_candidate(problem, attempt, [first, fresh], floor) is not None


def test_contract_verifier_matches_the_cluster_primitive() -> None:
    """Layer 0 cannot import the cluster module, so hold both copies to one behaviour."""
    message, signature = b"m", KEY.sign(b"m")
    cases = [
        (KEY.public_key, message, signature),
        (OTHER.public_key, message, signature),
        (KEY.public_key, b"n", signature),
        (KEY.public_key, message, signature[:32] + b"\xff" * 32),
        (b"\x01" + b"\x00" * 31, message, signature),
        (KEY.public_key, message, signature[:-1]),
    ]
    results = [verify_ed25519_signature(*case) for case in cases]
    assert results == [ed25519.verify(*case) for case in cases] == [True] + [False] * 5


def test_witness_key_file(tmp_path: Path) -> None:
    path = tmp_path / "key"
    path.write_text("01" * 32 + "\n")
    path.chmod(0o644)
    with pytest.raises(ValueError, match="0600"):
        _load_witness_keypair(None, path)
    path.chmod(0o600)
    assert _load_witness_keypair(None, path) == KEY
    link = tmp_path / "link"
    link.symlink_to(path)
    with pytest.raises(ValueError, match="cannot open"):
        _load_witness_keypair(None, link)
    path.write_text("short")
    with pytest.raises(ValueError, match="64-hex"):
        _load_witness_keypair(None, path)
    assert _load_witness_keypair(None, None) != _load_witness_keypair(None, None)


def test_a_pinned_worker_cannot_impersonate_another_host(jailed_env: Any) -> None:
    pins = {"witness-a": KEY.public_key_hex, "worker-b": OTHER.public_key_hex}
    key_b = OTHER.public_key_hex
    assert not pubkey_is_trusted(key_b, pins, daemon_id="worker-b", node="witness-a")
    assert not pubkey_is_trusted(key_b, pins, daemon_id="worker-b", node="WITNESS-A.")
    assert not pubkey_is_trusted(key_b, pins, daemon_id="witness-a", node="worker-b")
    assert not pubkey_is_trusted(key_b, pins, daemon_id="x", node="unpinned")
    assert pubkey_is_trusted(key_b, pins, daemon_id="x", node="worker-b")
    assert pubkey_is_trusted(KEY.public_key_hex, pins, daemon_id="x", node="witness-a")
    conflict = {"h": KEY.public_key_hex, "H.": key_b}
    assert not pubkey_is_trusted(key_b, conflict, node="h")

    # The same attack over the wire: worker-b holds a pinned key and signs a valid reply.
    daemon, _, bare, sha = jailed_env()
    daemon._witness_keypair = OTHER
    daemon.node, daemon.daemon_id = "witness-a", "worker-b"
    code, body = _verify(daemon, bare, sha, request_nonce=NONCE)
    assert code == 200, body
    reply = live.parse_verify_envelope(body)
    assert (reply.node, reply.daemon_id) == ("witness-a", "worker-b")

    def check(trusted: Any) -> str | None:
        return live.check_verify_envelope(
            reply,
            expected_base_sha=sha,
            patch="",
            verify_cmd="python3 check.py",
            forbidden_daemon_id=None,
            expected_witness_host="witness-a",
            trusted_pubkeys=trusted,
            require_signature=True,
        )

    assert check(pins) == "witness signer public key not trusted"
    assert check({"witness-a": key_b}) is None


@pytest.mark.parametrize("pid", [FP2_FAST, FP2_INDEX])
def test_invalid_fp2_output_is_never_signed_as_a_pass(jailed_env: Any, pid: str) -> None:
    def reply(stdout: str) -> live.RemoteVerifyResult:
        result = CommandResult(
            exit_code=0, stdout=stdout, stderr="", elapsed_ms=1.0, guest_uid=1000
        )
        daemon, _, bare, sha = jailed_env(verify_reply=result)
        code, body = _verify(
            daemon,
            bare,
            sha,
            request_nonce=NONCE,
            problem_id=pid,
            metric_key="verify_wall_s",
            parse_mode="json_stdout",
        )
        assert code == 200, body
        return live.parse_verify_envelope(body)

    def signed_as(result: live.RemoteVerifyResult, outcome: Any, **claims: Any) -> bool:
        assert result.signer_pubkey_hex and result.signature_hex and result.base_sha
        payload = witness_receipt_signing_payload(
            daemon_id=result.daemon_id,
            run_id=result.run_id,
            request_nonce=NONCE,
            base_sha=result.base_sha,
            patch_sha256=result.patch_sha256,
            command_sha256=result.verify_cmd_sha256,
            environment_digest=result.environment_digest,
            stdout_sha256=live.sha256_utf8(result.stdout),
            stderr_sha256=live.sha256_utf8(result.stderr),
            security_acceptance=result.security_acceptance,
            witness_outcome=outcome,
            problem_id=pid,
            **claims,
        )
        key = bytes.fromhex(result.signer_pubkey_hex)
        return verify_ed25519_signature(key, payload, bytes.fromhex(result.signature_hex))

    bad = reply('{"verify_wall_s": 0.001}')
    assert bad.signed_metric_value is None and signed_as(bad, "fail")
    claims = {"metric_value": 0.001, "metrics": {"verify_wall_s": 0.001}}
    assert not signed_as(bad, "pass", **claims) and not signed_as(bad, "pass")
    data = real_output_data(pid)
    good = reply(json.dumps(data))
    assert good.signed_metric_value == data["verify_wall_s"]
    metrics = live.parse_stdout_metrics(good.stdout)
    assert signed_as(good, "pass", metric_value=good.signed_metric_value, metrics=metrics)


# -- host separation -------------------------------------------------------------

_SAME_HOST = [
    ("localhost", "127.0.0.1"),
    ("127.0.0.1", "127.8.9.1"),
    ("localhost", "::1"),
    ("127.0.0.1", "::ffff:127.0.0.1"),
    ("localhost.localdomain", "0.0.0.0"),
    ("::", "[::1]"),
    ("witness-a", "Witness-A."),
    ("10.0.0.5", "::ffff:10.0.0.5"),
    (socket.gethostname(), "127.0.0.1"),
]


@pytest.mark.parametrize(("work", "witness"), _SAME_HOST)
def test_same_host_aliases_are_refused(work: str, witness: str) -> None:
    assert is_same_host(work, witness) and is_same_host(f" {witness} ", work)
    names = {"w:1": work, "w:2": witness}
    pool = _pool(list(names), names=names)
    assert pool.acquire_pair(timeout_s=0) is None and not pool.has_jailed_witness()
    problem = _problem()
    client = Mock(spec=live.RemoteWorkerClient)
    client.health.return_value = _health(witness, "witness")
    receipt, _ = live.verify_with_remote_witness(
        problem,
        _attempt(problem),
        gate=PatchGuardGate(),
        witness=lambda: client,
        source=live.RepoSource(repo_url=problem.repo_url),
        session_daemon_id="work",
        session_base_sha=problem.base_sha,
        session_host=work,
    )
    assert "work session host" in str(receipt.failure_reason)
    client.verify.assert_not_called()


def test_distinct_hosts_stay_distinct() -> None:
    for first, second in (("n0", "n1"), ("10.0.0.1", "10.0.0.2"), ("a.example", "a")):
        assert not is_same_host(first, second)
    assert canonical_host_identity("N0.") == "n0"
    assert is_same_host(None, "n0")  # An unnamed worker proves no separation.


def _health(host: str, daemon: str, pubkey: str | None = None) -> live.WorkerHealth:
    return live.WorkerHealth(
        True,
        host,
        daemon,
        4,
        512,
        512,
        0,
        4,
        (),
        jailed_verify=True,
        witness_pubkey_hex=pubkey,
    )


@pytest.mark.parametrize("swapped", [OTHER.public_key_hex, None])
def test_pool_quarantines_a_midrun_key_swap(swapped: str | None) -> None:
    pool = _pool(["a:1", "b:1"])
    node = pool.nodes[1]
    probe = cast(Mock, node.client).health

    def report(daemon: str, key: str | None) -> bool:
        probe.return_value = _health("b", daemon, key)
        pool.refresh(force=True)
        return node.healthy

    assert report("b:1", KEY.public_key_hex)
    assert pool.has_jailed_witness()
    assert not report("b:1", swapped)
    assert "public key changed" in str(node.last_error)
    assert node.health and node.health.witness_pubkey_hex == KEY.public_key_hex
    assert pool.acquire_pair(timeout_s=0) is None
    # A restarted daemon has a new daemon_id and may bring a new key.
    assert report("b:2", OTHER.public_key_hex)


def test_reservation_uses_the_validated_health_key(
    tmp_path: Path, worker_token: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = _fleet_args(
        tmp_path,
        "--worker",
        "http://10.0.0.2:1",
        "--concurrency",
        "1",
        "--evidence-floor",
        "verified_oracle",
        "--witness-pubkey",
        KEY.public_key_hex,
    )
    runner = fleet.FleetRunner(config_from_args(build_parser().parse_args(args)))
    work, witness = runner.pool.nodes
    good = _health("witness", "witness", KEY.public_key_hex)
    research = replace(_health("research", "research"), jailed_verify=False)
    monkeypatch.setattr(work.client, "health", lambda: research)

    def health() -> live.WorkerHealth:
        # The mutable pool snapshot changes while the validated reply is in flight.
        witness.health = replace(good, witness_pubkey_hex=OTHER.public_key_hex)
        return good

    monkeypatch.setattr(witness.client, "health", health)
    bound: list[str | None] = []

    class Agent:
        witness_reservation: live.WitnessReservation

        def __init__(self, **kwargs: Any) -> None:
            self.witness = kwargs["witness"]

        def run(self, hint: object) -> live.LiveRunOutcome:
            self.witness()
            bound.append(self.witness_reservation.pubkey_hex)
            return live.LiveRunOutcome("no_patch", 1, 0.0, 0, 0)

    monkeypatch.setattr(fleet, "LiveMicroVMAgent", Agent)
    runner.run()
    assert bound == [KEY.public_key_hex]


def _pool(urls: list[str], names: dict[str, str] | None = None, **kwargs: Any) -> NodePool:
    def client(url: str) -> live.RemoteWorkerClient:
        mock = Mock(spec=live.RemoteWorkerClient)
        host = names[url] if names else url.split(":")[0]
        mock.health.return_value = _health(host, url)
        return mock

    pool = NodePool(urls, client_factory=client, **kwargs)
    pool.refresh()
    return pool


@pytest.mark.parametrize("witness_host", [None, "missing"])
def test_same_host_daemon_is_never_a_silent_fallback(witness_host: str | None) -> None:
    pool = _pool(["a:1", "A:2"], witness_host=witness_host)
    assert pool.acquire_pair(timeout_s=0) is None
    assert not pool.has_jailed_witness()
    assert not any(n.inflight for n in pool.nodes)


def test_same_host_fallback_needs_opt_in_and_never_serves_jailed_runs() -> None:
    opted = _pool(["a:1", "a:2"], allow_same_host_witness=True)
    assert opted.acquire_pair(timeout_s=0, require_jailed=True) is None
    pair = opted.acquire_pair(timeout_s=0)
    assert pair and pair[1] and pair[1].node_name == "a"
    assert _pool(["a:1", "b:1"]).acquire_pair(timeout_s=0, require_jailed=True) is not None


def test_cli_policy(tmp_path: Path, worker_token: None) -> None:
    def config(*extra: str) -> Any:
        return config_from_args(build_parser().parse_args(_fleet_args(tmp_path, *extra)))

    assert not config().require_signed_witness and config().trusted_witness_pubkeys is None
    oracle = ("--evidence-floor", "verified_oracle")
    with pytest.raises(ValueError, match="requires --witness-pubkey"):
        config(*oracle)
    dev = config(*oracle, "--allow-unpinned-witness")
    assert dev.require_signed_witness and dev.allow_unpinned_witness_pubkeys
    pinned = config("--witness-pubkey", f"Host={KEY.public_key_hex}")
    assert pinned.trusted_witness_pubkeys == {"host": KEY.public_key_hex}
    assert pinned.require_signed_witness
    # The library default is as strict as the CLI, even against an explicit False.
    strict = replace(
        config(), evidence_floor=EvidenceLevel.VERIFIED_ORACLE, require_signed_witness=False
    )
    assert strict.require_signed_witness
    with pytest.raises(ValueError, match="pinned"):
        fleet.FleetRunner(strict)
    with pytest.raises(ValueError, match="witness-pubkey"):
        config("--witness-pubkey", "nope")
    with pytest.raises(ValueError, match="allow_same_host_witness"):
        config(
            "--allow-same-host-witness",
            "--evidence-floor",
            "verified_oracle",
            "--witness-pubkey",
            KEY.public_key_hex,
        )
    with pytest.raises(ValueError, match="allow_same_host_witness"):
        config("--allow-same-host-witness", "--witness-host", "w")
    with pytest.raises(ValueError, match="trusted_witness_pubkeys"):
        replace(pinned, trusted_witness_pubkeys=())


# -- FP2 repetitions and raw samples -----------------------------------------------


@pytest.mark.parametrize("pid", [FP2_FAST, FP2_INDEX])
def test_bench_reps_must_match_the_command(pid: str) -> None:
    raw = json.dumps(real_output_data(pid))  # Recorded with two repetitions.
    assert not fp2_invalid_output(pid, raw, command="bench --reps 2 --json")
    assert not fp2_invalid_output(pid, raw, command=("bench", "--reps=2"))
    for command in (
        "bench --reps 5",
        "bench --reps",
        "bench --reps x",
        "bench --reps 2 --reps 2",
        "bench --reps \u00b2",
        "bench --reps \u0665",
        "bench --reps=\u0662",
    ):
        assert fp2_invalid_output(pid, raw, command=command), command


@pytest.mark.parametrize("pid", [FP2_FAST, FP2_INDEX])
def test_raw_samples_must_support_the_summary(pid: str) -> None:
    data = real_output_data(pid)
    low, high = cast(float, data["verify_wall_min_s"]), cast(float, data["verify_wall_max_s"])
    good = {**data, "verify_wall_samples_s": [high, low], "verify_warmup_samples_s": [9.0]}
    command = "bench --reps 2 --warmup 1"
    assert not fp2_invalid_output(pid, json.dumps(good), command=command)
    # Execution order survives.
    assert fp2_extract_timing_samples(json.dumps(good)) == ((high, low), (9.0,))
    bad_samples: list[object] = [
        [low],
        [low, high, high],
        [low, low],
        [low, high + 1],
        [low, True],
        [low, -1.0],
        "x",
        [],
    ]
    for samples in bad_samples:
        bad = {**good, "verify_wall_samples_s": samples}
        assert fp2_invalid_output(pid, json.dumps(bad), command=command), samples
    bad_warmups: list[object] = [[], [1.0, 1.0], [0.0], None]
    for warmup in bad_warmups:
        bad = {**good, "verify_warmup_samples_s": warmup}
        assert fp2_invalid_output(pid, json.dumps(bad), command=command), warmup


@pytest.mark.parametrize("reps", [2, 5])
def test_local_witness_checks_the_command_and_keeps_samples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reps: int
) -> None:
    data = real_output_data(FP2_FAST)
    low, high = cast(float, data["verify_wall_min_s"]), cast(float, data["verify_wall_max_s"])
    middle = cast(float, data["verify_wall_s"])
    samples = [high, low] if reps == 2 else [high, low, middle, middle, middle]
    data.update(bench_reps=reps, verify_wall_samples_s=samples, verify_warmup_samples_s=[9.0])
    problem = pinned_fixture(tmp_path, monkeypatch, FP2_FAST, f"print({json.dumps(data)!r})")
    receipt = verify_attempt(
        problem,
        fp2_attempt(problem, fp2_patch(PATHS[FP2_FAST])),
        tmp_path / "repo",
        LocalProcessBackend("trusted fixture"),
    )
    if reps == 5:  # What the frozen command asks for.
        assert receipt.verdict is Verdict.PASS, receipt
        assert receipt.timing_samples_s == tuple(samples)
        assert receipt.warmup_samples_s == (9.0,)
    else:
        assert receipt.verdict is Verdict.REJECTED_VACUOUS
        assert receipt.timing_samples_s is None and receipt.warmup_samples_s is None


def test_receipt_keeps_ordered_samples_and_rejects_inconsistent_ones() -> None:
    problem = _problem()
    base = _receipt(problem, _attempt(problem)).model_dump()
    base["metrics"] = {"verify_wall_s": 2.0, "verify_wall_min_s": 1.0, "verify_wall_max_s": 3.0}
    receipt = VerificationReceipt.model_validate({**base, "timing_samples_s": [3.0, 1.0, 2.0]})
    assert receipt.timing_samples_s == (3.0, 1.0, 2.0)
    bad: list[list[float]] = [[3.0, 1.0, 1.5], [3.0, 2.0, 2.0], [2.0, 1.0, 2.0], [], [float("nan")]]
    for samples in bad:
        with pytest.raises(ValidationError):
            VerificationReceipt.model_validate({**base, "timing_samples_s": samples})


def test_hostile_record_truth_table() -> None:
    from itertools import product

    from swarmlab.contracts.witness_output import hostile_observation
    from witness_signing import ACCEPT_LINE, REJECT_CMD

    records = (
        REJECT_LINE,
        ACCEPT_LINE,
        "",
        REJECT_LINE.rstrip(),
        REJECT_LINE.lower(),
        REJECT_LINE.replace("\n", "\r\n"),
        ACCEPT_LINE.lower(),
        ACCEPT_LINE.replace("\n", "\r\n"),
        "x" + REJECT_LINE,
        REJECT_LINE * 2,
        REJECT_LINE + " ",
    )
    for code, text, err, timeout, cut, clean in product(
        (0, 1, 42, 124, 126, 127, 137, 139, -9),
        records,
        ("", "warning", " \t\n", None),
        (True, False),
        (True, False),
        (True, False),
    ):
        expected = "inconclusive"
        if (err, timeout, cut, clean) == ("", False, False, True):
            if (code, text) == (42, REJECT_LINE):
                expected = "proven"
            if (code, text) == (0, ACCEPT_LINE):
                expected = "accepted"
        assert (
            hostile_observation(
                REJECT_CMD,
                text,
                stderr=err,
                exit_code=code,
                timed_out=timeout,
                truncated=cut,
                clean=clean,
            )
            == expected
        )


def test_hostile_signer_requires_context_and_complete_record() -> None:
    from swarmlab.contracts.witness_output import observe_verifier_output
    from witness_signing import REJECT_CMD

    facts: dict[str, Any] = dict(
        stdout=REJECT_LINE,
        stderr="",
        exit_code=42,
        timed_out=False,
        command=REJECT_CMD,
        hostile=True,
        hostile_set_sha256="1" * 64,
        firecracker_rc=0,
        problem_id="p",
        metric_key=None,
        parse_mode=None,
    )
    assert observe_verifier_output(**facts).outcome == "hostile_rejected_v1"
    for change in (
        dict(stdout=""),
        dict(stderr="cut"),
        dict(exit_code=1),
        dict(timed_out=True),
        dict(command="false"),
        dict(hostile=False),
        dict(hostile_set_sha256=None),
        dict(firecracker_rc=1),
        dict(firecracker_rc=None),
        dict(stderr=None),
    ):
        modified = facts.copy()
        modified.update(change)
        assert observe_verifier_output(**modified).outcome != "hostile_rejected_v1"


def test_signed_hostile_history_needs_positive_proof() -> None:
    from swarmlab.contracts.models import receipt_evidence_supported
    from witness_signing import REJECT_CMD

    problem = _problem()
    attempt = _attempt(problem)
    good = _receipt(problem, attempt, hostile=(REJECT_CMD,))
    assert receipt_evidence_supported(good)
    fields = ("signature_hex", "signer_pubkey_hex", "hostile_set_sha256", "hostile_attestations")
    limited = _seal(
        good.model_copy(update={**dict.fromkeys(fields), "evidence_level": EvidenceLevel.LIMITED})
    )
    assert receipt_evidence_supported(limited)
    assert not receipt_evidence_supported(limited, trusted_pubkeys=(KEY.public_key_hex,))
    assert not receipt_evidence_supported(limited, require_signed=True)
    for field in fields:
        partial = _seal(limited.model_copy(update={field: getattr(good, field)}))
        assert not receipt_evidence_supported(partial), field
    for level in (EvidenceLevel.REPLICATED, EvidenceLevel.VERIFIED_ORACLE):
        unsigned = _seal(
            good.model_copy(
                update=dict(
                    signature_hex=None,
                    signer_pubkey_hex=None,
                    hostile_attestations=None,
                    hostile_set_sha256=None,
                    evidence_level=level,
                )
            )
        )
        assert not receipt_evidence_supported(unsigned) and not live.is_eligible_receipt(unsigned)
        assert live.learning_reward(problem, unsigned) is None
    for changes in (
        dict(legacy=True),
        dict(legacy=True, mutant_stdout=""),
        dict(mutant_stdout=""),
        dict(mutant_stderr="warning"),
    ):
        old = sign_receipt(
            good, problem, attempt, key=KEY, hostile=(REJECT_CMD,), **cast(dict[str, Any], changes)
        )
        assert VerificationReceipt.model_validate_json(old.model_dump_json()) == old
        assert not verify_receipt_signature(old) and not live.is_eligible_receipt(old)
        assert not verify_receipt_signature(
            _seal(old.model_copy(update={"evidence_level": EvidenceLevel.LIMITED}))
        )
        assert live.measured_candidate(problem, attempt, [good, old], EvidenceLevel.LIMITED) is None


def test_hostile_proof_checks_every_committed_command_in_order() -> None:
    from witness_signing import REJECT_CMD

    problem = _problem()
    attempt = _attempt(problem)
    commands = (REJECT_CMD, "check-other --swarmlab-hostile-v1")
    good = _receipt(problem, attempt, hostile=commands)
    donor = _receipt(problem, attempt, hostile=commands, nonce="1" * 32, run_id="run-2")
    assert verify_receipt_signature(good) and verify_receipt_signature(donor)
    assert good.hostile_attestations and donor.hostile_attestations
    first, second = good.hostile_attestations
    for proofs in (
        (second, first),
        (first,),
        (first, first),
        (first, donor.hostile_attestations[1]),
    ):
        forged = _seal(good.model_copy(update={"hostile_attestations": proofs}))
        assert not verify_receipt_signature(forged)

    # Re-sign the second proof so only the cross-run uniqueness check can reject it.
    assert good.daemon_id and good.patch_sha256 and good.request_nonce and good.run_id
    for nonce, run in (
        (first.request_nonce, second.run_id),
        (second.request_nonce, first.run_id),
        (good.request_nonce, second.run_id),
        (second.request_nonce, good.run_id),
    ):
        payload = witness_receipt_signing_payload(
            daemon_id=good.daemon_id,
            run_id=run,
            request_nonce=nonce,
            base_sha=good.replayed_from_base_sha,
            patch_sha256=good.patch_sha256,
            command_sha256=second.command_sha256,
            environment_digest=good.environment_digest,
            stdout_sha256=second.stdout_sha256,
            stderr_sha256=second.stderr_sha256,
            security_acceptance=good.security_acceptance,
            witness_outcome="hostile_rejected_v1",
            problem_id=good.problem_id,
            hostile_set_sha256=good.hostile_set_sha256,
            hostile_parent_nonce=good.request_nonce,
        )
        collision = second.model_copy(
            update=dict(request_nonce=nonce, run_id=run, signature_hex=KEY.sign(payload).hex())
        )
        forged = _seal(good.model_copy(update={"hostile_attestations": (first, collision)}))
        assert not verify_receipt_signature(forged)


def test_daemon_never_signs_rejection_with_stderr(jailed_env: Any) -> None:
    from witness_signing import REJECT_CMD

    daemon, _, bare, sha = jailed_env(
        verify_reply=CommandResult(
            exit_code=42, stdout=REJECT_LINE, stderr="warning", elapsed_ms=1.0, guest_uid=1000
        )
    )
    code, body = _verify(
        daemon,
        bare,
        sha,
        request_nonce=NONCE,
        verify_cmd=REJECT_CMD,
        hostile_set_sha256="a" * 64,
        hostile_parent_nonce="1" * 32,
    )
    assert code == 200
    result = live.parse_verify_envelope(body)
    assert result.signature_hex and result.signer_pubkey_hex
    assert result.exit_code == 42 and result.stdout == REJECT_LINE and result.stderr == "warning"
    payload = witness_receipt_signing_payload(
        daemon_id=result.daemon_id,
        run_id=result.run_id,
        request_nonce=NONCE,
        base_sha=sha,
        patch_sha256=result.patch_sha256,
        command_sha256=result.verify_cmd_sha256,
        environment_digest=result.environment_digest,
        stdout_sha256=live.sha256_utf8(REJECT_LINE),
        stderr_sha256=live.sha256_utf8("warning"),
        security_acceptance=result.security_acceptance,
        witness_outcome="fail",
        hostile_set_sha256="a" * 64,
        hostile_parent_nonce="1" * 32,
    )
    assert verify_ed25519_signature(
        bytes.fromhex(result.signer_pubkey_hex), payload, bytes.fromhex(result.signature_hex)
    )
