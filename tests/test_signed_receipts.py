"""Adversarial tests for signed Witness replies, receipt bindings and host separation."""

# ruff: noqa: F811

from __future__ import annotations

import json
import os
import shlex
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
    verify_ed25519_signature,
    verify_receipt_signature,
    witness_receipt_signing_payload,
)
from swarmlab.core.relay import Policy
from swarmlab.harness import live_agent as live
from swarmlab.sandbox.anti_vacuity import AntiVacuityConfig
from swarmlab.sandbox.firecracker import CommandResult
from test_firecracker_cluster import TEST_TOKEN
from test_fp2_packs import real_output_data
from test_run1_staging import (
    PATCH,
    _fleet_args,
    _verify,
    jailed_env,  # noqa: F401  # pyright: ignore[reportUnusedImport]
    worker_token,  # noqa: F401  # pyright: ignore[reportUnusedImport]
)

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
    metric: float = 1.0,
) -> VerificationReceipt:
    fields: dict[str, Any] = dict(
        daemon_id="d" * 32,
        run_id=run_id,
        request_nonce=nonce,
        patch_sha256=live.sha256_utf8(attempt.patch_diff),
        command_sha256=live.sha256_utf8(shlex.join(problem.verifier.command)),
        environment_digest="e" * 64,
        stdout_sha256="1" * 64,
        stderr_sha256="2" * 64,
        security_acceptance=True,
        problem_id=problem.problem_id,
        metric_value=metric,
    )
    signature = key.sign(witness_receipt_signing_payload(base_sha=problem.base_sha, **fields))
    return _seal(
        VerificationReceipt(
            receipt_id="0" * 64,
            attempt_id=attempt.attempt_id,
            verdict=Verdict.PASS,
            metrics={"score": metric},
            evidence_level=EvidenceLevel.VERIFIED_ORACLE,
            sandbox_kind=SandboxKind.OPENSWARM_FIRECRACKER,
            duration_seconds=1.0,
            replayed_from_base_sha=problem.base_sha,
            verified_at=datetime.now(UTC),
            signature_hex=signature.hex(),
            signer_pubkey_hex=key.public_key_hex,
            **fields,
        )
    )


def _record(
    root: Path, problem: ProblemSpec, attempt: Attempt, receipt: VerificationReceipt, **kw: Any
) -> live.RecordedAttempt:
    return live.record_live_attempt(root, problem, attempt, receipt, [], "p", {}, **kw)


# -- wire replies against the real daemon ------------------------------------


def _exit(cmd: str) -> int:
    return int("hostile" in cmd)


def _replay(
    env: Any, tamper: Tamper | None = None, **kwargs: Any
) -> tuple[ProblemSpec, Attempt, VerificationReceipt, live.WitnessTrace, str]:
    daemon, _, bare, sha = env(verify_exit=_exit)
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
        gate=PatchGuardGate(AntiVacuityConfig(hostile_commands=(("hostile",),))),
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
    ],
)
def test_mutated_receipt_fails_even_with_a_recomputed_id(update: dict[str, object]) -> None:
    problem = _problem()
    receipt = _receipt(problem, _attempt(problem))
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
    failed = _receipt(problem, attempt, metric=0.0)
    assert verify_receipt_signature(failed)
    assert live.measured_candidate(problem, attempt, [failed], EvidenceLevel.LIMITED) is None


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


# -- host separation -------------------------------------------------------------


def _pool(urls: list[str], **kwargs: Any) -> NodePool:
    def client(url: str) -> live.RemoteWorkerClient:
        mock = Mock(spec=live.RemoteWorkerClient)
        host = url.split(":")[0]
        mock.health.return_value = live.WorkerHealth(
            True, host, url, 4, 512, 512, 0, 4, (), jailed_verify=True
        )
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
    assert config("--evidence-floor", "verified_oracle").require_signed_witness
    pinned = config("--witness-pubkey", f"Host={KEY.public_key_hex}")
    assert pinned.trusted_witness_pubkeys == {"host": KEY.public_key_hex}
    with pytest.raises(ValueError, match="witness-pubkey"):
        config("--witness-pubkey", "nope")
    with pytest.raises(ValueError, match="allow_same_host_witness"):
        config("--allow-same-host-witness", "--evidence-floor", "verified_oracle")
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
    for command in ("bench --reps 5", "bench --reps", "bench --reps x", "bench --reps 2 --reps 2"):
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
