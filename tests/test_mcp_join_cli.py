"""Offline unit tests for the read-only Phase 3 Arena Join CLI and Witness receipt verifier."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import threading
import time
import unicodedata
from collections.abc import Iterator
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from swarmlab.cluster import ed25519
from swarmlab.contracts import (
    Attempt,
    CanonicalizationError,
    EvidenceLevel,
    MetricDirection,
    ModelInfo,
    ProblemSpec,
    SandboxKind,
    Verdict,
    VerificationReceipt,
    VerifierSpec,
    canonical_json_bytes,
    compute_attempt_id,
    compute_receipt_id,
)
from swarmlab.contracts.models import (
    HostileAttestation,
    HostTelemetry,
    hostile_set_digest,
    signed_outcome_for,
    witness_receipt_signing_payload,
)
from swarmlab.mcp import join_cli
from swarmlab.telemetry import arena_board_verifier
from swarmlab.telemetry.arena_board_verifier import Pin, verify_board
from witness_signing import sign_receipt

WITNESS_KEY = ed25519.keypair_from_seed(b"\x11" * 32)
OTHER_KEY = ed25519.keypair_from_seed(b"\x22" * 32)
PATCH_TEXT = "--- a/a.txt\n+++ b/a.txt\n@@ -1 +1 @@\n-old\n+new\n"
PATCH_SHA256 = hashlib.sha256(PATCH_TEXT.encode("utf-8")).hexdigest()
COMMAND_SHA256 = hashlib.sha256(b"python3 verify.py").hexdigest()
LOCK_SHA256 = "a" * 64
REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_problem(problem_id: str = "arena-hill-alpha") -> ProblemSpec:
    return ProblemSpec(
        problem_id=problem_id,
        title="Arena hill alpha",
        description="Deterministic benchmark problem",
        repo_url="https://example.invalid/arena.git",
        base_sha="b" * 40,
        allowed_paths=("a.txt",),
        frozen_paths=("frozen.txt",),
        verifier=VerifierSpec(
            command=("python3", "verify.py"),
            timeout_seconds=30,
            metric_key="score",
            direction=MetricDirection.MAXIMIZE,
            parse_mode="json_stdout",
        ),
    )


def _make_attempt(problem: ProblemSpec) -> Attempt:
    draft = Attempt(
        attempt_id="0" * 64,
        problem_id=problem.problem_id,
        base_sha=problem.base_sha,
        contributor_id="contributor-1",
        model=ModelInfo(family="test", model_name="test-model"),
        hypothesis="improve score",
        patch_diff=PATCH_TEXT,
        changed_paths=("a.txt",),
        created_at=datetime(2026, 12, 24, 12, 0, tzinfo=UTC),
    )
    return draft.model_copy(update={"attempt_id": compute_attempt_id(draft)})


def _make_signed_receipt(
    *,
    problem_id: str = "arena-hill-alpha",
    key: ed25519.Ed25519KeyPair = WITNESS_KEY,
    security_acceptance: bool = True,
    sandbox_kind: SandboxKind = SandboxKind.OPENSWARM_FIRECRACKER,
    allow_unsandboxed_reason: str | None = None,
    verdict: Verdict = Verdict.PASS,
    metric_value: float | None = 0.925,
    metrics: dict[str, float] | None = None,
    hostile: tuple[str, ...] = ("false",),
    signed: bool = True,
    nonce: str = "c" * 32,
    run_id: str = "run-join-cli-1",
) -> VerificationReceipt:
    problem = _make_problem(problem_id)
    attempt = _make_attempt(problem)
    level = (
        EvidenceLevel.VERIFIED_ORACLE
        if (verdict is Verdict.PASS and security_acceptance and hostile)
        else (EvidenceLevel.LIMITED if verdict is Verdict.PASS else EvidenceLevel.UNTESTED)
    )
    resolved_metrics = (
        dict(metrics)
        if metrics is not None
        else ({"score": metric_value} if metric_value is not None else {})
    )
    draft = VerificationReceipt(
        receipt_id="0" * 64,
        attempt_id=attempt.attempt_id,
        problem_id=problem.problem_id,
        verdict=verdict,
        metric_value=metric_value,
        metrics=resolved_metrics,
        evidence_level=level,
        sandbox_kind=sandbox_kind,
        security_acceptance=security_acceptance,
        allow_unsandboxed_reason=allow_unsandboxed_reason,
        stdout_sha256="1" * 64,
        stderr_sha256="2" * 64,
        duration_seconds=1.25,
        environment_digest="e" * 64,
        replayed_from_base_sha=problem.base_sha,
        verified_at=datetime(2026, 12, 24, 12, 5, tzinfo=UTC),
        failure_reason=None if verdict is Verdict.PASS else "failed",
    )
    if not signed:
        return draft.model_copy(update={"receipt_id": compute_receipt_id(draft)})
    return sign_receipt(
        draft,
        problem,
        attempt,
        key=key,
        nonce=nonce,
        run_id=run_id,
        hostile=hostile,
    )


def _make_raw_signed_receipt(
    *,
    problem_id: str,
    attempt_id: str = "a" * 64,
    key: ed25519.Ed25519KeyPair = WITNESS_KEY,
    metric_value: float = 0.925,
) -> VerificationReceipt:
    """Build a cryptographically signed receipt even for adversarial problem_id/attempt_id."""
    daemon_id = "witness-test-daemon"
    run_id = "run-raw-1"
    nonce = "d" * 32
    base_sha = "b" * 40
    env_digest = "e" * 64
    stdout_sha = "1" * 64
    stderr_sha = "2" * 64
    metrics = {"score": metric_value}
    outcome = signed_outcome_for(Verdict.PASS)
    assert outcome is not None
    payload = witness_receipt_signing_payload(
        daemon_id=daemon_id,
        run_id=run_id,
        request_nonce=nonce,
        base_sha=base_sha,
        patch_sha256=PATCH_SHA256,
        command_sha256=COMMAND_SHA256,
        environment_digest=env_digest,
        stdout_sha256=stdout_sha,
        stderr_sha256=stderr_sha,
        security_acceptance=True,
        witness_outcome=outcome,
        problem_id=problem_id,
        metric_value=metric_value,
        metrics=metrics,
    )
    sig_hex = key.sign(payload).hex()
    draft = VerificationReceipt(
        receipt_id="0" * 64,
        attempt_id=attempt_id,
        problem_id=problem_id,
        verdict=Verdict.PASS,
        metric_value=metric_value,
        metrics=metrics,
        evidence_level=EvidenceLevel.LIMITED,
        sandbox_kind=SandboxKind.OPENSWARM_FIRECRACKER,
        security_acceptance=True,
        allow_unsandboxed_reason=None,
        stdout_sha256=stdout_sha,
        stderr_sha256=stderr_sha,
        duration_seconds=1.25,
        environment_digest=env_digest,
        replayed_from_base_sha=base_sha,
        verified_at=datetime(2026, 12, 24, 12, 5, tzinfo=UTC),
        failure_reason=None,
        patch_sha256=PATCH_SHA256,
        command_sha256=COMMAND_SHA256,
        daemon_id=daemon_id,
        run_id=run_id,
        request_nonce=nonce,
        signature_hex=sig_hex,
        signer_pubkey_hex=key.public_key_hex,
    )
    return draft.model_copy(update={"receipt_id": compute_receipt_id(draft)})


def _write_receipt_json(path: Path, payload: dict[str, Any]) -> Path:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _status_payload(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "hill_id": "arena-hill-alpha",
        "pack_lock_sha256": LOCK_SHA256,
        "active_frontier_score": 0.925,
        "verified_receipt_count": 7,
        "direction": "maximize",
        "pack_id": "arena-pack-v1",
        "visibility": "public",
    }
    base.update(overrides)
    return base


def _public_receipt_row(
    receipt: VerificationReceipt | None = None,
    *,
    marker: dict[str, object] | None = None,
    **overrides: object,
) -> dict[str, object]:
    rec = receipt if receipt is not None else _make_signed_receipt()
    row: dict[str, object] = json.loads(rec.model_dump_json())
    if marker is None:
        row["visibility"] = "public"
    else:
        row.update(marker)
    row.update(overrides)
    return row


def _compact_forged_row(
    receipt_id: str = "r" * 64,
    problem_id: str = "arena-hill-alpha",
    metric_value: float = 0.925,
    **overrides: object,
) -> dict[str, object]:
    base: dict[str, object] = {
        "receipt_id": receipt_id,
        "attempt_id": "a" * 64,
        "problem_id": problem_id,
        "verdict": "pass",
        "metric_value": metric_value,
        "security_acceptance": True,
        "patch_sha256": PATCH_SHA256,
        "signer_pubkey_hex": WITNESS_KEY.public_key_hex,
        "verified_at": "2026-12-24T12:05:00+00:00",
        "visibility": "public",
    }
    base.update(overrides)
    return base


class _StubServerHandle:
    def __init__(self, base_url: str, requests_seen: list[str]) -> None:
        self.base_url = base_url
        self.requests_seen = requests_seen


@pytest.fixture()
def stub_arena_server() -> Iterator[_StubServerHandle]:
    requests_seen: list[str] = []
    alpha_receipt = _make_signed_receipt(problem_id="arena-hill-alpha", metric_value=0.925)
    beta_receipt = _make_signed_receipt(
        problem_id="arena-hill-beta",
        metric_value=0.8,
        nonce="e" * 32,
        run_id="run-join-cli-2",
    )
    alpha_dict: dict[str, Any] = json.loads(alpha_receipt.model_dump_json())
    beta_dict: dict[str, Any] = json.loads(beta_receipt.model_dump_json())

    status_bytes = json.dumps(_status_payload()).encode("utf-8")
    receipts_json_bytes = json.dumps(
        {
            "visibility": "public",
            "receipts": [alpha_dict, beta_dict],
        }
    ).encode("utf-8")
    receipts_jsonl_bytes = (
        json.dumps(_public_receipt_row(alpha_receipt))
        + "\n"
        + json.dumps(_public_receipt_row(beta_receipt, marker={"public": True}))
        + "\n"
    ).encode("utf-8")
    poisoned_receipts_bytes = json.dumps(
        {
            "visibility": "public",
            "receipts": [
                alpha_dict,
                {**beta_dict, "held_out": True},
            ],
        }
    ).encode("utf-8")

    oversized_chunk = b"a" * 65_536

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            return

        def _send(
            self,
            status: int,
            body: bytes,
            *,
            headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            if headers:
                for key, value in headers.items():
                    self.send_header(key, value)
            self.end_headers()
            if body:
                self.wfile.write(body)

        def do_GET(self) -> None:
            requests_seen.append(self.path)
            if self.path == "/status":
                self._send(200, status_bytes)
            elif self.path == "/receipts":
                self._send(200, receipts_json_bytes)
            elif self.path == "/receipts.jsonl":
                self._send(200, receipts_jsonl_bytes)
            elif self.path == "/receipts-poisoned":
                self._send(200, poisoned_receipts_bytes)
            elif self.path in ("/redirect-301", "/redirect-302", "/redirect-307", "/redirect-308"):
                code = int(self.path.rsplit("-", 1)[1])
                self._send(code, b"", headers={"Location": "/status"})
            elif self.path == "/oversized-header":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(join_cli.MAX_PAYLOAD_BYTES + 1))
                self.send_header("Connection", "close")
                self.end_headers()
            elif self.path == "/oversized-stream":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Connection", "close")
                self.end_headers()
                sent = 0
                target = join_cli.MAX_PAYLOAD_BYTES + 1024
                while sent < target:
                    try:
                        self.wfile.write(oversized_chunk)
                        self.wfile.flush()
                    except OSError:
                        return
                    sent += len(oversized_chunk)
            elif self.path == "/truncated":
                # Declares more bytes than actually sent, even though the prefix is valid JSON.
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(status_bytes) + 64))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(status_bytes)
                self.wfile.flush()
            elif self.path == "/bad-content-length":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", "-10")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(status_bytes)
            elif self.path == "/duplicate-content-length":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(status_bytes)))
                self.send_header("Content-Length", str(len(status_bytes)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(status_bytes)
            elif self.path == "/huge-content-length":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", "9" * 5000)
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(status_bytes)
            elif self.path == "/slow-drip-body":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(status_bytes)))
                self.send_header("Connection", "close")
                self.end_headers()
                # Drip 1 byte every 35ms (~5+ seconds total), keeping socket active.
                for byte in status_bytes:
                    try:
                        self.wfile.write(bytes([byte]))
                        self.wfile.flush()
                    except OSError:
                        return
                    time.sleep(0.035)
            elif self.path == "/slow-drip-headers":
                raw_header = (
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: application/json\r\n"
                    b"Connection: close\r\n"
                    b"X-Pad: " + (b"a" * 80) + b"\r\n\r\n"
                )
                for byte in raw_header:
                    try:
                        self.connection.sendall(bytes([byte]))
                    except OSError:
                        return
                    time.sleep(0.035)
            elif self.path == "/server-error":
                self._send(500, b'{"error":"internal"}')
            else:
                self._send(404, b'{"error":"not found"}')

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield _StubServerHandle(f"http://127.0.0.1:{server.server_port}", requests_seen)
        finally:
            server.shutdown()
            thread.join()


# ---------------------------------------------------------------------------
# verify-receipt: cryptographic + content-ID + isolation + pin + signed scope
# ---------------------------------------------------------------------------


def test_verify_receipt_valid_signed_passes_text_and_json_with_signed_scope(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    receipt = _make_signed_receipt()
    receipt_path = tmp_path / "receipt.json"
    receipt_path.write_text(receipt.model_dump_json() + "\n", encoding="utf-8")
    key_path = tmp_path / "witness.pub"
    key_path.write_text(WITNESS_KEY.public_key_hex + "\n", encoding="utf-8")

    rc = join_cli.main(
        [
            "verify-receipt",
            "--receipt",
            str(receipt_path),
            "--public-key",
            WITNESS_KEY.public_key_hex,
            "--problem-id",
            receipt.problem_id,
            "--patch-sha256",
            PATCH_SHA256,
        ]
    )
    out = capsys.readouterr()
    assert rc == 0
    assert out.err == ""
    assert f"PASS receipt_id={receipt.receipt_id}" in out.out
    assert f"signer={WITNESS_KEY.public_key_hex}" in out.out
    assert "signed_fields:" in out.out
    assert "unsigned_fields" in out.out
    assert "attempt_id" in out.out
    assert "verified_at" in out.out

    rc_json = join_cli.main(
        [
            "verify-receipt",
            "--receipt",
            str(receipt_path),
            "--public-key-file",
            str(key_path),
            "--problem-id",
            receipt.problem_id,
            "--patch-sha256",
            PATCH_SHA256,
            "--json",
        ]
    )
    out_json = capsys.readouterr()
    assert rc_json == 0
    data = json.loads(out_json.out)
    assert data["verified"] is True
    assert data["receipt_id"] == receipt.receipt_id
    assert data["problem_id"] == receipt.problem_id
    assert data["patch_sha256"] == PATCH_SHA256
    assert data["security_acceptance"] is True
    assert data["errors"] == []
    assert all(data["checks"].values())
    # P2-5: explicit signed_fields / unsigned_fields partition
    assert "problem_id" in data["signed_fields"]
    assert "metric_value" in data["signed_fields"]
    assert "patch_sha256" in data["signed_fields"]
    assert "security_acceptance" in data["signed_fields"]
    assert "attempt_id" in data["unsigned_fields"]
    assert "verified_at" in data["unsigned_fields"]
    assert "attempt_id" not in data["signed_fields"]
    assert "verified_at" not in data["signed_fields"]
    signed_set = set(join_cli.WITNESS_SIGNED_RECEIPT_FIELDS)
    unsigned_set = set(join_cli.WITNESS_UNSIGNED_RECEIPT_FIELDS)
    assert signed_set.isdisjoint(unsigned_set)
    assert signed_set | unsigned_set == set(VerificationReceipt.model_fields.keys())


def test_verify_receipt_rejects_tampered_metric_with_and_without_rehashed_id(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    receipt = _make_signed_receipt()
    raw: dict[str, Any] = json.loads(receipt.model_dump_json())
    raw["metric_value"] = 999.0
    raw["metrics"] = {"score": 999.0}
    tampered_path = _write_receipt_json(tmp_path / "tampered_metric.json", raw)

    rc = join_cli.main(
        [
            "verify-receipt",
            "--receipt",
            str(tampered_path),
            "--public-key",
            WITNESS_KEY.public_key_hex,
            "--json",
        ]
    )
    data = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert data["verified"] is False
    assert data["checks"]["content_id_matches"] is False
    assert data["checks"]["ed25519_signature"] is False

    # Even if an attacker recomputes receipt_id, the Ed25519 signature must still fail.
    rehashed = receipt.model_copy(update={"metric_value": 999.0, "metrics": {"score": 999.0}})
    rehashed = rehashed.model_copy(update={"receipt_id": compute_receipt_id(rehashed)})
    rehashed_path = tmp_path / "tampered_rehashed.json"
    rehashed_path.write_text(rehashed.model_dump_json() + "\n", encoding="utf-8")

    rc2 = join_cli.main(
        [
            "verify-receipt",
            "--receipt",
            str(rehashed_path),
            "--public-key",
            WITNESS_KEY.public_key_hex,
            "--json",
        ]
    )
    data2 = json.loads(capsys.readouterr().out)
    assert rc2 == 1
    assert data2["verified"] is False
    assert data2["checks"]["content_id_matches"] is True
    assert data2["checks"]["ed25519_signature"] is False


def test_verify_receipt_rejects_tampered_patch_signature_and_hostile_attestation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    receipt = _make_signed_receipt()

    # 1. Tampered patch_sha256 (even with recomputed receipt_id)
    bad_patch = receipt.model_copy(update={"patch_sha256": "f" * 64})
    bad_patch = bad_patch.model_copy(update={"receipt_id": compute_receipt_id(bad_patch)})
    bad_patch_path = tmp_path / "bad_patch.json"
    bad_patch_path.write_text(bad_patch.model_dump_json() + "\n", encoding="utf-8")
    assert (
        join_cli.main(
            [
                "verify-receipt",
                "--receipt",
                str(bad_patch_path),
                "--public-key",
                WITNESS_KEY.public_key_hex,
                "--json",
            ]
        )
        == 1
    )
    assert json.loads(capsys.readouterr().out)["checks"]["ed25519_signature"] is False

    # 2. Tampered Ed25519 signature (1-bit flip)
    assert receipt.signature_hex is not None
    sig_bytes = bytearray.fromhex(receipt.signature_hex)
    sig_bytes[0] ^= 0x01
    bad_sig = receipt.model_copy(update={"signature_hex": sig_bytes.hex()})
    bad_sig = bad_sig.model_copy(update={"receipt_id": compute_receipt_id(bad_sig)})
    bad_sig_path = tmp_path / "bad_sig.json"
    bad_sig_path.write_text(bad_sig.model_dump_json() + "\n", encoding="utf-8")
    assert (
        join_cli.main(
            [
                "verify-receipt",
                "--receipt",
                str(bad_sig_path),
                "--public-key",
                WITNESS_KEY.public_key_hex,
                "--json",
            ]
        )
        == 1
    )
    assert json.loads(capsys.readouterr().out)["checks"]["ed25519_signature"] is False

    # 3. Tampered hostile mutant attestation signature
    assert receipt.hostile_attestations is not None
    mutant = receipt.hostile_attestations[0]
    m_sig = bytearray.fromhex(mutant.signature_hex)
    m_sig[-1] ^= 0x80
    bad_mutant = mutant.model_copy(update={"signature_hex": m_sig.hex()})
    bad_hostile = receipt.model_copy(update={"hostile_attestations": (bad_mutant,)})
    bad_hostile = bad_hostile.model_copy(update={"receipt_id": compute_receipt_id(bad_hostile)})
    bad_hostile_path = tmp_path / "bad_hostile.json"
    bad_hostile_path.write_text(bad_hostile.model_dump_json() + "\n", encoding="utf-8")
    assert (
        join_cli.main(
            [
                "verify-receipt",
                "--receipt",
                str(bad_hostile_path),
                "--public-key",
                WITNESS_KEY.public_key_hex,
                "--json",
            ]
        )
        == 1
    )
    assert json.loads(capsys.readouterr().out)["checks"]["ed25519_signature"] is False


def test_verify_receipt_rejects_unsigned_wrong_key_and_unsandboxed_receipts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. Unsigned receipt
    unsigned = _make_signed_receipt(signed=False)
    unsigned_path = tmp_path / "unsigned.json"
    unsigned_path.write_text(unsigned.model_dump_json() + "\n", encoding="utf-8")
    assert (
        join_cli.main(
            [
                "verify-receipt",
                "--receipt",
                str(unsigned_path),
                "--public-key",
                WITNESS_KEY.public_key_hex,
                "--json",
            ]
        )
        == 1
    )
    unsigned_res = json.loads(capsys.readouterr().out)
    assert unsigned_res["verified"] is False
    assert unsigned_res["checks"]["signed_fields_present"] is False
    assert unsigned_res["checks"]["ed25519_signature"] is False

    # 2. Signed by a different untrusted key
    wrong_key_receipt = _make_signed_receipt(key=OTHER_KEY)
    wrong_key_path = tmp_path / "wrong_key.json"
    wrong_key_path.write_text(wrong_key_receipt.model_dump_json() + "\n", encoding="utf-8")
    assert (
        join_cli.main(
            [
                "verify-receipt",
                "--receipt",
                str(wrong_key_path),
                "--public-key",
                WITNESS_KEY.public_key_hex,
                "--json",
            ]
        )
        == 1
    )
    wrong_key_res = json.loads(capsys.readouterr().out)
    assert wrong_key_res["verified"] is False
    assert wrong_key_res["checks"]["pubkey_pinned"] is False
    assert wrong_key_res["checks"]["ed25519_signature"] is False

    # 3. Local unsandboxed receipt (security_acceptance=False, allow_unsandboxed_reason set)
    local_receipt = _make_signed_receipt(
        security_acceptance=False,
        sandbox_kind=SandboxKind.LOCAL_PROCESS,
        allow_unsandboxed_reason="local dev only",
        hostile=(),
    )
    local_path = tmp_path / "local.json"
    local_path.write_text(local_receipt.model_dump_json() + "\n", encoding="utf-8")
    assert (
        join_cli.main(
            [
                "verify-receipt",
                "--receipt",
                str(local_path),
                "--public-key",
                WITNESS_KEY.public_key_hex,
                "--json",
            ]
        )
        == 1
    )
    local_res = json.loads(capsys.readouterr().out)
    assert local_res["verified"] is False
    assert local_res["checks"]["security_acceptance"] is False
    assert local_res["checks"]["sandboxed"] is False

    # 4. Signed Firecracker receipt carrying a non-null allow_unsandboxed_reason
    fc_unsandboxed = _make_signed_receipt(allow_unsandboxed_reason="dev override")
    fc_unsandboxed_path = tmp_path / "fc_unsandboxed.json"
    fc_unsandboxed_path.write_text(fc_unsandboxed.model_dump_json() + "\n", encoding="utf-8")
    assert (
        join_cli.main(
            [
                "verify-receipt",
                "--receipt",
                str(fc_unsandboxed_path),
                "--public-key",
                WITNESS_KEY.public_key_hex,
                "--json",
            ]
        )
        == 1
    )
    fc_res = json.loads(capsys.readouterr().out)
    assert fc_res["verified"] is False
    assert fc_res["checks"]["sandboxed"] is False


def test_verify_receipt_rejects_problem_id_and_patch_pin_mismatch_and_duplicate_keys(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    receipt = _make_signed_receipt()
    receipt_path = tmp_path / "receipt.json"
    receipt_path.write_text(receipt.model_dump_json() + "\n", encoding="utf-8")

    # Wrong problem_id pin
    rc_prob = join_cli.main(
        [
            "verify-receipt",
            "--receipt",
            str(receipt_path),
            "--public-key",
            WITNESS_KEY.public_key_hex,
            "--problem-id",
            "other-problem",
            "--json",
        ]
    )
    res_prob = json.loads(capsys.readouterr().out)
    assert rc_prob == 1
    assert res_prob["verified"] is False
    assert res_prob["checks"]["problem_id_pin"] is False

    # Wrong patch_sha256 pin
    rc_patch = join_cli.main(
        [
            "verify-receipt",
            "--receipt",
            str(receipt_path),
            "--public-key",
            WITNESS_KEY.public_key_hex,
            "--patch-sha256",
            "0" * 64,
            "--json",
        ]
    )
    res_patch = json.loads(capsys.readouterr().out)
    assert rc_patch == 1
    assert res_patch["verified"] is False
    assert res_patch["checks"]["patch_sha256_pin"] is False

    # Duplicate JSON key smuggling
    dup_path = tmp_path / "dup.json"
    raw_text = receipt.model_dump_json()
    dup_path.write_text(raw_text[:-1] + ',"metric_value":99.0}\n', encoding="utf-8")
    rc_dup = join_cli.main(
        [
            "verify-receipt",
            "--receipt",
            str(dup_path),
            "--public-key",
            WITNESS_KEY.public_key_hex,
            "--json",
        ]
    )
    res_dup = json.loads(capsys.readouterr().out)
    assert rc_dup == 1
    assert res_dup["verified"] is False
    assert any("duplicate JSON key" in err for err in res_dup["errors"])


# ---------------------------------------------------------------------------
# status subcommand: local snapshot + loopback HTTP + fail-closed allowlist firewall
# ---------------------------------------------------------------------------


def test_status_from_local_snapshot_text_and_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    snap = tmp_path / "status.json"
    snap.write_text(json.dumps(_status_payload()), encoding="utf-8")

    rc = join_cli.main(["status", "--snapshot", str(snap)])
    out = capsys.readouterr()
    assert rc == 0
    assert out.err == ""
    assert "hill_id: arena-hill-alpha" in out.out
    assert f"pack_lock_sha256: {LOCK_SHA256}" in out.out
    assert "active_frontier_score: 0.925" in out.out
    assert "verified_receipt_count: 7" in out.out

    rc_json = join_cli.main(["status", "--snapshot", str(snap), "--json"])
    data = json.loads(capsys.readouterr().out)
    assert rc_json == 0
    assert data["ok"] is True
    assert data["hill_id"] == "arena-hill-alpha"
    assert data["pack_lock_sha256"] == LOCK_SHA256
    assert data["active_frontier_score"] == 0.925
    assert data["verified_receipt_count"] == 7
    assert data["source_kind"] == "snapshot"


def test_status_from_loopback_http_ignores_proxy_env_vars(
    stub_arena_server: _StubServerHandle,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for var in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.setenv(var, "http://127.0.0.1:1")
    monkeypatch.setenv("no_proxy", "")
    monkeypatch.setenv("NO_PROXY", "")

    rc = join_cli.main(["status", "--url", f"{stub_arena_server.base_url}/status", "--json"])
    data = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert data["ok"] is True
    assert data["source_kind"] == "url"
    assert data["hill_id"] == "arena-hill-alpha"
    assert data["verified_receipt_count"] == 7
    assert stub_arena_server.requests_seen == ["/status"]


def test_status_requires_explicit_public_marker_and_rejects_unknown_keys(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Missing any public marker must be REFUSED fail-closed (P1-2).
    unmarked = _status_payload()
    unmarked.pop("visibility")
    snap_unmarked = tmp_path / "unmarked_status.json"
    snap_unmarked.write_text(json.dumps(unmarked), encoding="utf-8")
    rc = join_cli.main(["status", "--snapshot", str(snap_unmarked), "--json"])
    data = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert data["ok"] is False
    assert "public" in data["error"].lower()

    # Unknown camelCase / alternate keys must be REFUSED fail-closed even when visibility="public".
    for bad_extra in (
        {"neverTrain": True},
        {"forkQuarantined": True},
        {"held_out_repo": "repo-x"},
        {"split_name": "held_out"},
        {"evaluation_split": "held_out"},
        {"unknown_extra_field": "benign"},
        {"split": "held_out"},
        {"hill_id": "gym_eval"},
        {"hill_id": "gym-eval"},
        {"hill_id": "swarmlab-gym-x"},
        {"hill_id": "swarmlabGymEval"},
        {"hill_id": "dafny-repair-13-fib-iter"},
        {"tags": ["open_arena", "swarmlab-gym-x"]},
        {"tags": [["gym_eval"]]},
    ):
        snap = tmp_path / "bad_status.json"
        snap.write_text(json.dumps(_status_payload(**bad_extra)), encoding="utf-8")
        rc_bad = join_cli.main(["status", "--snapshot", str(snap), "--json"])
        bad_data = json.loads(capsys.readouterr().out)
        assert rc_bad == 1, f"expected refusal for {bad_extra!r}"
        assert bad_data["ok"] is False


# ---------------------------------------------------------------------------
# receipts subcommand: P1-1 cryptographic enforcement + P1-2 allowlist firewall
# ---------------------------------------------------------------------------


def test_receipts_requires_pinned_public_key_flag(tmp_path: Path) -> None:
    signed = _make_signed_receipt()
    snap = tmp_path / "receipts.json"
    snap.write_text(
        json.dumps({"visibility": "public", "receipts": [json.loads(signed.model_dump_json())]}),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as exc_info:
        join_cli.main(["receipts", "--snapshot", str(snap), "--json"])
    assert exc_info.value.code == 2


def test_receipts_from_jsonl_and_http_with_pinned_key_filters_and_json_mode(
    tmp_path: Path,
    stub_arena_server: _StubServerHandle,
    capsys: pytest.CaptureFixture[str],
) -> None:
    alpha = _make_signed_receipt(problem_id="arena-hill-alpha", metric_value=0.925)
    beta = _make_signed_receipt(
        problem_id="arena-hill-beta",
        metric_value=0.8,
        nonce="e" * 32,
        run_id="run-join-cli-2",
    )
    key_path = tmp_path / "witness.pub"
    key_path.write_text(WITNESS_KEY.public_key_hex + "\n", encoding="utf-8")

    jsonl_path = tmp_path / "receipts.jsonl"
    jsonl_path.write_text(
        json.dumps(_public_receipt_row(alpha, marker={"visibility": "public"}))
        + "\n"
        + json.dumps({"public": True, "receipt": json.loads(beta.model_dump_json())})
        + "\n",
        encoding="utf-8",
    )

    rc = join_cli.main(
        [
            "receipts",
            "--snapshot",
            str(jsonl_path),
            "--public-key-file",
            str(key_path),
            "--problem-id",
            "arena-hill-alpha",
            "--json",
        ]
    )
    data = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert data["ok"] is True
    assert data["count"] == 1
    assert data["total_verified"] == 1
    assert data["receipts"][0]["receipt_id"] == alpha.receipt_id

    rc_http = join_cli.main(
        [
            "receipts",
            "--url",
            f"{stub_arena_server.base_url}/receipts",
            "--public-key",
            WITNESS_KEY.public_key_hex,
            "--limit",
            "1",
        ]
    )
    out_http = capsys.readouterr()
    assert rc_http == 0
    assert out_http.err == ""
    lines = [line for line in out_http.out.splitlines() if line.strip()]
    assert len(lines) == 1
    assert "arena-hill-alpha" in lines[0]

    rc_jsonl_http = join_cli.main(
        [
            "receipts",
            "--url",
            f"{stub_arena_server.base_url}/receipts.jsonl",
            "--public-key",
            WITNESS_KEY.public_key_hex,
            "--json",
        ]
    )
    data_jsonl = json.loads(capsys.readouterr().out)
    assert rc_jsonl_http == 0
    assert data_jsonl["count"] == 2
    assert data_jsonl["total_verified"] == 2

    # Explicitly public empty envelope returns 0 verified receipts cleanly.
    empty_env = tmp_path / "empty_public.json"
    empty_env.write_text(json.dumps({"visibility": "public", "receipts": []}), encoding="utf-8")
    rc_empty = join_cli.main(
        [
            "receipts",
            "--snapshot",
            str(empty_env),
            "--public-key",
            WITNESS_KEY.public_key_hex,
        ]
    )
    assert rc_empty == 0
    assert "no verified Arena receipts found" in capsys.readouterr().out


def test_receipts_fails_closed_on_forged_unsigned_tampered_wrong_key_compact_and_downgraded(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """P1-1 regression: every forged, unsigned, tampered, compact, or stripped row fails closed."""
    valid = _make_signed_receipt(problem_id="arena-hill-alpha")
    valid_dict: dict[str, Any] = json.loads(valid.model_dump_json())

    # 1. Unsigned full receipt
    unsigned = _make_signed_receipt(problem_id="arena-hill-beta", signed=False)
    unsigned_dict: dict[str, Any] = json.loads(unsigned.model_dump_json())

    # 2. Zero-signature receipt (with recomputed content receipt_id)
    zero_sig = valid.model_copy(update={"signature_hex": "0" * 128})
    zero_sig = zero_sig.model_copy(update={"receipt_id": compute_receipt_id(zero_sig)})
    zero_sig_dict: dict[str, Any] = json.loads(zero_sig.model_dump_json())

    # 3. Rehashed-tampered receipt (metric altered + receipt_id recomputed)
    rehashed = valid.model_copy(update={"metric_value": 999.0, "metrics": {"score": 999.0}})
    rehashed = rehashed.model_copy(update={"receipt_id": compute_receipt_id(rehashed)})
    rehashed_dict: dict[str, Any] = json.loads(rehashed.model_dump_json())

    # 4. Signed by wrong/untrusted key
    wrong_key = _make_signed_receipt(problem_id="arena-hill-beta", key=OTHER_KEY)
    wrong_key_dict: dict[str, Any] = json.loads(wrong_key.model_dump_json())

    # 5. Invented compact summary row
    compact_dict = _compact_forged_row(receipt_id="f" * 64, problem_id="arena-hill-beta")

    # 6. Stripped-field downgrade row (full receipt missing stdout_sha256 & sandbox_kind)
    stripped_dict = dict(valid_dict)
    stripped_dict.pop("stdout_sha256")
    stripped_dict.pop("sandbox_kind")

    # 7. Unsandboxed Firecracker override
    unsandboxed = _make_signed_receipt(
        problem_id="arena-hill-beta", allow_unsandboxed_reason="dev override"
    )
    unsandboxed_dict: dict[str, Any] = json.loads(unsandboxed.model_dump_json())

    # 8. Local process receipt (security_acceptance=False)
    local_rec = _make_signed_receipt(
        problem_id="arena-hill-beta",
        security_acceptance=False,
        sandbox_kind=SandboxKind.LOCAL_PROCESS,
        allow_unsandboxed_reason="local",
        hostile=(),
    )
    local_dict: dict[str, Any] = json.loads(local_rec.model_dump_json())

    bad_cases: list[tuple[str, dict[str, Any]]] = [
        ("unsigned", unsigned_dict),
        ("zero_sig", zero_sig_dict),
        ("rehashed_tampered", rehashed_dict),
        ("wrong_key", wrong_key_dict),
        ("invented_compact", compact_dict),
        ("stripped_downgrade", stripped_dict),
        ("unsandboxed_override", unsandboxed_dict),
        ("local_process", local_dict),
    ]

    for label, bad_row in bad_cases:
        snap = tmp_path / f"bad_{label}.json"
        snap.write_text(
            json.dumps({"visibility": "public", "receipts": [valid_dict, bad_row]}),
            encoding="utf-8",
        )
        # Even filtering to arena-hill-alpha and --limit 1 must still FAIL CLOSED!
        rc = join_cli.main(
            [
                "receipts",
                "--snapshot",
                str(snap),
                "--public-key",
                WITNESS_KEY.public_key_hex,
                "--problem-id",
                "arena-hill-alpha",
                "--limit",
                "1",
                "--json",
            ]
        )
        data = json.loads(capsys.readouterr().out)
        assert rc == 1, f"{label} should have failed closed"
        assert data["ok"] is False
        assert "receipts" not in data
        assert "total_verified" not in data


@pytest.mark.parametrize(
    "poison_fields",
    [
        {"held_out": True},
        {"never_train": True},
        {"neverTrain": True},
        {"forkQuarantined": True},
        {"held_out_repo": "repo-1"},
        {"split_name": "held_out"},
        {"evaluation_split": "held_out"},
        {"split": "held_out"},
        {"split": "held_out_repo"},
        {"split": "held_out_harness"},
        {"split": "gym"},
        {"visibility": "private"},
        {"visibility": "non-public"},
        {"visibility": "non_public"},
        {"public": False},
        {"is_public": False},
        {"quarantined": True},
        {"fork_quarantined": True},
        {"status": "quarantined"},
        {"track": "gym"},
        {"tags": ["open_arena", "held_out"]},
        {"tags": ["never_train"]},
        {"tags": ["quarantined"]},
        {"tags": ["gym_eval"]},
        {"tags": ["gym-eval"]},
        {"tags": ["swarmlab-gym-x"]},
        {"metadata": {"never_train": True}},
        {"metadata": {"split": "held_out"}},
        {"extra_unlisted_field": "x"},
    ],
)
def test_receipts_refuses_held_out_gym_unknown_and_quarantined_rows_fail_closed(
    tmp_path: Path,
    poison_fields: dict[str, object],
    capsys: pytest.CaptureFixture[str],
) -> None:
    good_row = _public_receipt_row(_make_signed_receipt(problem_id="arena-hill-alpha"))
    poison_row = _public_receipt_row(
        _make_signed_receipt(problem_id="arena-hill-other", nonce="f" * 32, run_id="run-2")
    )
    poison_row.update(poison_fields)
    snap = tmp_path / "mixed.jsonl"
    snap.write_text(
        json.dumps(good_row) + "\n" + json.dumps(poison_row) + "\n",
        encoding="utf-8",
    )

    rc = join_cli.main(
        [
            "receipts",
            "--snapshot",
            str(snap),
            "--public-key",
            WITNESS_KEY.public_key_hex,
            "--problem-id",
            "arena-hill-alpha",
            "--limit",
            "1",
            "--json",
        ]
    )
    data = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert data["ok"] is False
    assert "receipts" not in data


def test_receipts_refuses_missing_public_marker_gym_variants_and_nested_lists(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """P1-2 regression: missing public marker, gym token variants, and nested lists fail closed."""
    valid = _make_signed_receipt()
    valid_dict: dict[str, Any] = json.loads(valid.model_dump_json())

    # 1. Envelope missing explicit public marker
    unmarked_env = tmp_path / "unmarked_env.json"
    unmarked_env.write_text(json.dumps({"receipts": [valid_dict]}), encoding="utf-8")
    assert (
        join_cli.main(
            [
                "receipts",
                "--snapshot",
                str(unmarked_env),
                "--public-key",
                WITNESS_KEY.public_key_hex,
                "--json",
            ]
        )
        == 1
    )
    assert json.loads(capsys.readouterr().out)["ok"] is False

    # 2. JSON array / JSONL row missing explicit public marker
    unmarked_arr = tmp_path / "unmarked_arr.json"
    unmarked_arr.write_text(json.dumps([valid_dict]), encoding="utf-8")
    assert (
        join_cli.main(
            [
                "receipts",
                "--snapshot",
                str(unmarked_arr),
                "--public-key",
                WITNESS_KEY.public_key_hex,
                "--json",
            ]
        )
        == 1
    )
    assert json.loads(capsys.readouterr().out)["ok"] is False

    # 3. Gym token variants in problem_id even when validly signed by pinned Witness key
    for gym_pid in ("gym_eval", "gym-eval", "swarmlab-gym-x", "swarmlabGymEval", "gym:private"):
        gym_rec = _make_raw_signed_receipt(problem_id=gym_pid)
        gym_snap = tmp_path / "gym_rec.json"
        gym_snap.write_text(
            json.dumps(
                {"visibility": "public", "receipts": [json.loads(gym_rec.model_dump_json())]}
            ),
            encoding="utf-8",
        )
        rc = join_cli.main(
            [
                "receipts",
                "--snapshot",
                str(gym_snap),
                "--public-key",
                WITNESS_KEY.public_key_hex,
                "--json",
            ]
        )
        res = json.loads(capsys.readouterr().out)
        assert rc == 1, f"expected refusal for gym problem_id={gym_pid!r}"
        assert res["ok"] is False

    # 4. Known repo held-out problem IDs refused even without --public-manifest
    for held_out_pid in (
        "dafny-repair-13-fib-iter",
        "lean4-proof-08-list-reverse-involutive",
        "scaled-dot-attn-tile",
        "nearest",
        "pointer",
    ):
        ho_rec = _make_raw_signed_receipt(problem_id=held_out_pid)
        ho_snap = tmp_path / "ho_rec.json"
        ho_snap.write_text(
            json.dumps(
                {"visibility": "public", "receipts": [json.loads(ho_rec.model_dump_json())]}
            ),
            encoding="utf-8",
        )
        rc = join_cli.main(
            [
                "receipts",
                "--snapshot",
                str(ho_snap),
                "--public-key",
                WITNESS_KEY.public_key_hex,
                "--json",
            ]
        )
        res = json.loads(capsys.readouterr().out)
        assert rc == 1, f"expected refusal for repo held-out problem_id={held_out_pid!r}"
        assert res["ok"] is False
        assert "held-out" in res["error"].lower()

    # 5. Recursive container walker catches lists-inside-lists and strings in lists directly
    for nested_bad in (
        {"visibility": "public", "nested": [["gym_eval"]]},
        {"visibility": "public", "nested": [[["swarmlab-gym-x"]]]},
        {"visibility": "public", "nested": ["neverTrain"]},
        {"visibility": "public", "nested": [{"forkQuarantined": False}]},
        {"visibility": "public", "nested": [{"public": False}]},
    ):
        with pytest.raises(join_cli.FirewallViolationError):
            join_cli.assert_public_arena_record(nested_bad)


def test_public_manifest_allowlists_public_and_blocks_unlisted_or_held_out(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """P1-2 regression: --public-manifest allowlisting on status, receipts, and verify-receipt."""
    manifest_path = tmp_path / "public_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "public": True,
                "public_problem_ids": ["arena-hill-alpha"],
                "held_out_problem_ids": ["arena-secret-hold"],
                "pack_lock_sha256": LOCK_SHA256,
            }
        ),
        encoding="utf-8",
    )

    alpha = _make_signed_receipt(problem_id="arena-hill-alpha")
    beta = _make_signed_receipt(problem_id="arena-hill-beta", nonce="f" * 32, run_id="run-beta")

    # Allowed status passes; unlisted hill_id fails; mismatched pack_lock_sha256 fails.
    ok_status = tmp_path / "ok_status.json"
    ok_status.write_text(json.dumps(_status_payload()), encoding="utf-8")
    assert (
        join_cli.main(
            [
                "status",
                "--snapshot",
                str(ok_status),
                "--public-manifest",
                str(manifest_path),
                "--json",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["ok"] is True

    unlisted_status = tmp_path / "unlisted_status.json"
    unlisted_status.write_text(
        json.dumps(_status_payload(hill_id="arena-hill-beta")), encoding="utf-8"
    )
    assert (
        join_cli.main(
            [
                "status",
                "--snapshot",
                str(unlisted_status),
                "--public-manifest",
                str(manifest_path),
                "--json",
            ]
        )
        == 1
    )
    assert "not allowlisted" in json.loads(capsys.readouterr().out)["error"]

    wrong_lock_status = tmp_path / "wrong_lock.json"
    wrong_lock_status.write_text(
        json.dumps(_status_payload(pack_lock_sha256="b" * 64)), encoding="utf-8"
    )
    assert (
        join_cli.main(
            [
                "status",
                "--snapshot",
                str(wrong_lock_status),
                "--public-manifest",
                str(manifest_path),
                "--json",
            ]
        )
        == 1
    )
    assert "pack_lock_sha256" in json.loads(capsys.readouterr().out)["error"]

    # Receipts: allowlisted passes, unlisted fails closed.
    ok_rec_snap = tmp_path / "ok_recs.json"
    ok_rec_snap.write_text(
        json.dumps({"visibility": "public", "receipts": [json.loads(alpha.model_dump_json())]}),
        encoding="utf-8",
    )
    assert (
        join_cli.main(
            [
                "receipts",
                "--snapshot",
                str(ok_rec_snap),
                "--public-key",
                WITNESS_KEY.public_key_hex,
                "--public-manifest",
                str(manifest_path),
                "--json",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["count"] == 1

    unlisted_rec_snap = tmp_path / "unlisted_recs.json"
    unlisted_rec_snap.write_text(
        json.dumps({"visibility": "public", "receipts": [json.loads(beta.model_dump_json())]}),
        encoding="utf-8",
    )
    assert (
        join_cli.main(
            [
                "receipts",
                "--snapshot",
                str(unlisted_rec_snap),
                "--public-key",
                WITNESS_KEY.public_key_hex,
                "--public-manifest",
                str(manifest_path),
                "--json",
            ]
        )
        == 1
    )
    assert json.loads(capsys.readouterr().out)["ok"] is False

    # verify-receipt with real repo manifests:
    # 1) cpu-perf-regression-v1/manifest.json refuses held-out task 'nearest'
    cpu_manifest = REPO_ROOT / "problems" / "cpu-perf-regression-v1" / "manifest.json"
    nearest_rec = _make_raw_signed_receipt(problem_id="nearest")
    nearest_path = tmp_path / "nearest.json"
    nearest_path.write_text(nearest_rec.model_dump_json() + "\n", encoding="utf-8")
    assert (
        join_cli.main(
            [
                "verify-receipt",
                "--receipt",
                str(nearest_path),
                "--public-key",
                WITNESS_KEY.public_key_hex,
                "--public-manifest",
                str(cpu_manifest),
                "--json",
            ]
        )
        == 1
    )
    nearest_res = json.loads(capsys.readouterr().out)
    assert nearest_res["verified"] is False
    assert nearest_res["checks"]["public_manifest"] is False

    # 2) yukon-proximity-prize/manifest.json: raw unmarked track manifest fails closed,
    #    while explicit pack-level public classification allows its track problem_id and
    #    rejects unlisted problem IDs.
    yukon_manifest = REPO_ROOT / "problems" / "yukon-proximity-prize" / "manifest.json"
    yukon_rec = _make_signed_receipt(
        problem_id="yukon-proximity-prize-irs-reduction-threshold-lower"
    )
    yukon_path = tmp_path / "yukon.json"
    yukon_path.write_text(yukon_rec.model_dump_json() + "\n", encoding="utf-8")
    assert (
        join_cli.main(
            [
                "verify-receipt",
                "--receipt",
                str(yukon_path),
                "--public-key",
                WITNESS_KEY.public_key_hex,
                "--public-manifest",
                str(yukon_manifest),
                "--json",
            ]
        )
        == 1
    )
    raw_yukon_res = json.loads(capsys.readouterr().out)
    assert raw_yukon_res["verified"] is False

    yukon_public_data = json.loads(yukon_manifest.read_text(encoding="utf-8"))
    yukon_public_data["visibility"] = "public"
    yukon_public_manifest = tmp_path / "yukon_public_manifest.json"
    yukon_public_manifest.write_text(json.dumps(yukon_public_data), encoding="utf-8")
    assert (
        join_cli.main(
            [
                "verify-receipt",
                "--receipt",
                str(yukon_path),
                "--public-key",
                WITNESS_KEY.public_key_hex,
                "--public-manifest",
                str(yukon_public_manifest),
                "--json",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["verified"] is True

    unlisted_yukon_rec = _make_signed_receipt(problem_id="yukon-unlisted-track")
    unlisted_yukon_path = tmp_path / "yukon_unlisted.json"
    unlisted_yukon_path.write_text(unlisted_yukon_rec.model_dump_json() + "\n", encoding="utf-8")
    assert (
        join_cli.main(
            [
                "verify-receipt",
                "--receipt",
                str(unlisted_yukon_path),
                "--public-key",
                WITNESS_KEY.public_key_hex,
                "--public-manifest",
                str(yukon_public_manifest),
                "--json",
            ]
        )
        == 1
    )
    assert json.loads(capsys.readouterr().out)["checks"]["public_manifest"] is False

    # Symlink manifest refused
    link_manifest = tmp_path / "manifest_link.json"
    link_manifest.symlink_to(manifest_path)
    assert (
        join_cli.main(
            [
                "status",
                "--snapshot",
                str(ok_status),
                "--public-manifest",
                str(link_manifest),
                "--json",
            ]
        )
        == 1
    )
    assert "symlink" in json.loads(capsys.readouterr().out)["error"].lower()


def test_receipts_refuses_poisoned_remote_endpoint(
    stub_arena_server: _StubServerHandle,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc_remote = join_cli.main(
        [
            "receipts",
            "--url",
            f"{stub_arena_server.base_url}/receipts-poisoned",
            "--public-key",
            WITNESS_KEY.public_key_hex,
            "--json",
        ]
    )
    assert rc_remote == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False


# ---------------------------------------------------------------------------
# P2-1: JSON error contract (huge ints, 1e999, CanonicalizationError, non-ASCII pins)
# ---------------------------------------------------------------------------


def test_json_error_contract_handles_huge_ints_1e999_canonicalization_and_non_ascii(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    huge_int_literal = "9" * 401

    # 1. Huge 401-digit integer in status active_frontier_score -> clean JSON error, no OverflowError
    huge_status = tmp_path / "huge_status.json"
    huge_status.write_text(
        '{"visibility":"public","hill_id":"arena-hill-alpha",'
        f'"pack_lock_sha256":"{LOCK_SHA256}",'
        f'"active_frontier_score":{huge_int_literal},"verified_receipt_count":1}}\n',
        encoding="utf-8",
    )
    rc_hs = join_cli.main(["status", "--snapshot", str(huge_status), "--json"])
    hs_data = json.loads(capsys.readouterr().out)
    assert rc_hs == 1
    assert hs_data["ok"] is False
    assert "overflow" in hs_data["error"].lower() or "finite" in hs_data["error"].lower()

    # 2. 1e999 in status -> clean JSON error, no uncaught exception
    inf_status = tmp_path / "inf_status.json"
    inf_status.write_text(
        '{"visibility":"public","hill_id":"arena-hill-alpha",'
        f'"pack_lock_sha256":"{LOCK_SHA256}",'
        '"active_frontier_score":1e999,"verified_receipt_count":1}\n',
        encoding="utf-8",
    )
    rc_is = join_cli.main(["status", "--snapshot", str(inf_status), "--json"])
    is_data = json.loads(capsys.readouterr().out)
    assert rc_is == 1
    assert is_data["ok"] is False
    assert "non-finite" in is_data["error"].lower()

    # 3. 401-digit integer and 1e999 in verify-receipt and receipts
    base_rec = _make_signed_receipt()
    base_json = base_rec.model_dump_json()
    huge_rec_text = base_json.replace('"metric_value":0.925', f'"metric_value":{huge_int_literal}')
    huge_rec_path = tmp_path / "huge_rec.json"
    huge_rec_path.write_text(huge_rec_text + "\n", encoding="utf-8")

    rc_vr_huge = join_cli.main(
        [
            "verify-receipt",
            "--receipt",
            str(huge_rec_path),
            "--public-key",
            WITNESS_KEY.public_key_hex,
            "--json",
        ]
    )
    vr_huge = json.loads(capsys.readouterr().out)
    assert rc_vr_huge == 1
    assert vr_huge["verified"] is False
    assert vr_huge["errors"]

    huge_recs_path = tmp_path / "huge_recs.json"
    huge_recs_path.write_text(
        '{"visibility":"public","receipts":[' + huge_rec_text + "]}\n", encoding="utf-8"
    )
    rc_rs_huge = join_cli.main(
        [
            "receipts",
            "--snapshot",
            str(huge_recs_path),
            "--public-key",
            WITNESS_KEY.public_key_hex,
            "--json",
        ]
    )
    assert rc_rs_huge == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False

    inf_rec_text = base_json.replace('"metric_value":0.925', '"metric_value":1e999')
    inf_rec_path = tmp_path / "inf_rec.json"
    inf_rec_path.write_text(inf_rec_text + "\n", encoding="utf-8")
    rc_vr_inf = join_cli.main(
        [
            "verify-receipt",
            "--receipt",
            str(inf_rec_path),
            "--public-key",
            WITNESS_KEY.public_key_hex,
            "--json",
        ]
    )
    vr_inf = json.loads(capsys.readouterr().out)
    assert rc_vr_inf == 1
    assert vr_inf["verified"] is False
    assert any("non-finite" in err.lower() for err in vr_inf["errors"])

    inf_recs_path = tmp_path / "inf_recs.json"
    inf_recs_path.write_text(
        '{"visibility":"public","receipts":[' + inf_rec_text + "]}\n", encoding="utf-8"
    )
    rc_rs_inf = join_cli.main(
        [
            "receipts",
            "--snapshot",
            str(inf_recs_path),
            "--public-key",
            WITNESS_KEY.public_key_hex,
            "--json",
        ]
    )
    assert rc_rs_inf == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False

    # 4. CanonicalizationError normalized cleanly in verify-receipt and receipts
    valid_path = tmp_path / "valid.json"
    valid_path.write_text(base_json + "\n", encoding="utf-8")
    valid_env = tmp_path / "valid_env.json"
    valid_env.write_text(
        '{"visibility":"public","receipts":[' + base_json + "]}\n", encoding="utf-8"
    )

    def _boom_canon(_receipt: VerificationReceipt) -> bool:
        raise CanonicalizationError("synthetic canonicalization failure")

    with monkeypatch.context() as mp:
        mp.setattr(join_cli, "receipt_id_matches_content", _boom_canon)
        rc_ce1 = join_cli.main(
            [
                "verify-receipt",
                "--receipt",
                str(valid_path),
                "--public-key",
                WITNESS_KEY.public_key_hex,
                "--json",
            ]
        )
        ce1 = json.loads(capsys.readouterr().out)
        assert rc_ce1 == 1
        assert ce1["verified"] is False
        assert any("canonicalization" in err.lower() for err in ce1["errors"])

        rc_ce2 = join_cli.main(
            [
                "receipts",
                "--snapshot",
                str(valid_env),
                "--public-key",
                WITNESS_KEY.public_key_hex,
                "--json",
            ]
        )
        ce2 = json.loads(capsys.readouterr().out)
        assert rc_ce2 == 1
        assert ce2["ok"] is False
        assert "canonicalization" in ce2["error"].lower()

    # 5. Non-ASCII --problem-id and --patch-sha256 never raise TypeError in hmac.compare_digest
    rc_nonascii = join_cli.main(
        [
            "verify-receipt",
            "--receipt",
            str(valid_path),
            "--public-key",
            WITNESS_KEY.public_key_hex,
            "--problem-id",
            "arena-café-αβγ",
            "--json",
        ]
    )
    na_data = json.loads(capsys.readouterr().out)
    assert rc_nonascii == 1
    assert na_data["verified"] is False
    assert na_data["checks"]["problem_id_pin"] is False

    rc_nonascii_patch = join_cli.main(
        [
            "verify-receipt",
            "--receipt",
            str(valid_path),
            "--public-key",
            WITNESS_KEY.public_key_hex,
            "--patch-sha256",
            "café" * 16,
            "--json",
        ]
    )
    nap_data = json.loads(capsys.readouterr().out)
    assert rc_nonascii_patch == 1
    assert nap_data["verified"] is False


# ---------------------------------------------------------------------------
# P2-4: terminal / row injection prevention on displayed fields
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "evil_problem_id",
    [
        "arena-hill\x1b[31m-evil",
        "arena-hill\nforged\trow",
        "arena-hill\rfake",
        "arena-hill\tcolumn",
        "arena-hill-trailing\n",
        "arena-hill\x9b31m",
    ],
)
def test_terminal_and_row_injection_refused_in_receipts_and_verify_receipt(
    tmp_path: Path,
    evil_problem_id: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """P2-4 regression: control chars / ANSI escapes / newlines refused before human output."""
    evil_rec = _make_raw_signed_receipt(problem_id=evil_problem_id)
    rec_path = tmp_path / "evil_rec.json"
    rec_path.write_text(evil_rec.model_dump_json() + "\n", encoding="utf-8")

    # 1. receipts subcommand (human table mode) must fail closed and emit zero table rows
    env_path = tmp_path / "evil_env.json"
    env_path.write_text(
        json.dumps({"visibility": "public", "receipts": [json.loads(evil_rec.model_dump_json())]}),
        encoding="utf-8",
    )
    rc_list = join_cli.main(
        [
            "receipts",
            "--snapshot",
            str(env_path),
            "--public-key",
            WITNESS_KEY.public_key_hex,
        ]
    )
    list_out = capsys.readouterr()
    assert rc_list == 1
    assert list_out.out == ""
    assert "control characters" in list_out.err.lower()
    assert "\x1b" not in list_out.err

    # 2. verify-receipt subcommand must fail closed and never emit PASS or raw ANSI escapes
    rc_verify = join_cli.main(
        [
            "verify-receipt",
            "--receipt",
            str(rec_path),
            "--public-key",
            WITNESS_KEY.public_key_hex,
            "--json",
        ]
    )
    v_data = json.loads(capsys.readouterr().out)
    assert rc_verify == 1
    assert v_data["verified"] is False
    assert v_data["checks"]["printable_fields"] is False
    assert v_data["problem_id"] is None


# ---------------------------------------------------------------------------
# Security controls: symlinks, unsafe URLs, redirects, oversized, P2-2 truncated, P2-3 deadline
# ---------------------------------------------------------------------------


def test_symlink_refusal_across_all_subcommands(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    real_status = real_dir / "status.json"
    real_status.write_text(json.dumps(_status_payload()), encoding="utf-8")
    signed = _make_signed_receipt()
    real_receipts = real_dir / "receipts.json"
    real_receipts.write_text(
        json.dumps({"visibility": "public", "receipts": [json.loads(signed.model_dump_json())]}),
        encoding="utf-8",
    )
    real_receipt = real_dir / "receipt.json"
    real_receipt.write_text(signed.model_dump_json(), encoding="utf-8")
    real_key = real_dir / "witness.pub"
    real_key.write_text(WITNESS_KEY.public_key_hex + "\n", encoding="utf-8")

    # Direct file symlinks
    link_status = tmp_path / "status_link.json"
    link_status.symlink_to(real_status)
    link_receipts = tmp_path / "receipts_link.json"
    link_receipts.symlink_to(real_receipts)
    link_receipt = tmp_path / "receipt_link.json"
    link_receipt.symlink_to(real_receipt)
    link_key = tmp_path / "key_link.pub"
    link_key.symlink_to(real_key)

    # Ancestor directory symlink
    link_dir = tmp_path / "dir_link"
    link_dir.symlink_to(real_dir)

    assert join_cli.main(["status", "--snapshot", str(link_status)]) == 1
    assert "symlink" in capsys.readouterr().err.lower()

    assert join_cli.main(["status", "--snapshot", str(link_dir / "status.json")]) == 1
    assert "symlink" in capsys.readouterr().err.lower()

    assert (
        join_cli.main(
            [
                "receipts",
                "--snapshot",
                str(link_receipts),
                "--public-key",
                WITNESS_KEY.public_key_hex,
            ]
        )
        == 1
    )
    assert "symlink" in capsys.readouterr().err.lower()

    assert (
        join_cli.main(
            [
                "receipts",
                "--snapshot",
                str(real_receipts),
                "--public-key-file",
                str(link_key),
            ]
        )
        == 1
    )
    assert "symlink" in capsys.readouterr().err.lower()

    assert (
        join_cli.main(
            [
                "verify-receipt",
                "--receipt",
                str(link_receipt),
                "--public-key",
                WITNESS_KEY.public_key_hex,
            ]
        )
        == 1
    )
    assert "symlink" in capsys.readouterr().err.lower()

    assert (
        join_cli.main(
            [
                "verify-receipt",
                "--receipt",
                str(real_receipt),
                "--public-key-file",
                str(link_key),
            ]
        )
        == 1
    )
    assert "symlink" in capsys.readouterr().err.lower()


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "http://example.com/status",
        "http://169.254.169.254/latest/meta-data",
        "http://10.0.0.1/status",
        "http://127.0.0.2/status",
        "http://[::ffff:127.0.0.1]:8080/status",
        "http://2130706433/status",
        "http://127.1/status",
        "https://169.254.169.254/status",
        "https://10.0.0.1/status",
        "https://0.0.0.0/status",
        "file:///etc/passwd",
        "ftp://127.0.0.1/status",
        "http://user:pass@127.0.0.1:8080/status",
        "https://token@example.com/status",
        "http://127.0.0.1:8080/status\r\nX-Evil: 1",
        "http://127.0.0.1:8080/status\x00",
        "http://127.0.0.1:8080/status#frag",
        "http://127.0.0.1:8080/status\\evil",
        "http://127.0.0.1:0/status",
        "http://127.0.0.1:/status",
    ],
)
def test_validate_readonly_url_refuses_unsafe_urls(bad_url: str) -> None:
    with pytest.raises(join_cli.UnsafeUrlError):
        join_cli.validate_readonly_url(bad_url)


def test_validate_readonly_url_allows_https_and_loopback() -> None:
    ep_https = join_cli.validate_readonly_url("https://arena.example.com/v1/status?hill=alpha")
    assert ep_https.scheme == "https"
    assert ep_https.host == "arena.example.com"
    assert ep_https.port == 443
    assert ep_https.target == "/v1/status?hill=alpha"
    assert ep_https.is_loopback is False

    ep_v4 = join_cli.validate_readonly_url("http://127.0.0.1:8765/status")
    assert ep_v4.scheme == "http"
    assert ep_v4.is_loopback is True

    ep_v6 = join_cli.validate_readonly_url("http://[::1]:8765/status")
    assert ep_v6.scheme == "http"
    assert ep_v6.host == "::1"
    assert ep_v6.is_loopback is True


@pytest.mark.parametrize(
    "path", ["/redirect-301", "/redirect-302", "/redirect-307", "/redirect-308"]
)
def test_http_refuses_redirects_without_following(
    stub_arena_server: _StubServerHandle,
    path: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = join_cli.main(["status", "--url", f"{stub_arena_server.base_url}{path}", "--json"])
    data = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert data["ok"] is False
    assert "redirect" in data["error"].lower()
    assert stub_arena_server.requests_seen == [path]


def test_http_refuses_oversized_truncated_and_bad_content_length_responses(
    stub_arena_server: _StubServerHandle, capsys: pytest.CaptureFixture[str]
) -> None:
    rc_hdr = join_cli.main(
        ["status", "--url", f"{stub_arena_server.base_url}/oversized-header", "--json"]
    )
    data_hdr = json.loads(capsys.readouterr().out)
    assert rc_hdr == 1
    assert data_hdr["ok"] is False
    assert "maximum allowed size" in data_hdr["error"]

    rc_stream = join_cli.main(
        ["status", "--url", f"{stub_arena_server.base_url}/oversized-stream", "--json"]
    )
    data_stream = json.loads(capsys.readouterr().out)
    assert rc_stream == 1
    assert data_stream["ok"] is False
    assert "maximum allowed size" in data_stream["error"]

    # P2-2: truncated body vs declared Content-Length fails closed even when prefix is valid JSON
    rc_trunc = join_cli.main(
        ["status", "--url", f"{stub_arena_server.base_url}/truncated", "--json"]
    )
    data_trunc = json.loads(capsys.readouterr().out)
    assert rc_trunc == 1
    assert data_trunc["ok"] is False
    assert "truncated" in data_trunc["error"].lower()

    # Negative / duplicate Content-Length headers fail closed
    rc_bad_cl = join_cli.main(
        ["status", "--url", f"{stub_arena_server.base_url}/bad-content-length", "--json"]
    )
    assert rc_bad_cl == 1
    assert "content-length" in json.loads(capsys.readouterr().out)["error"].lower()

    rc_dup_cl = join_cli.main(
        ["status", "--url", f"{stub_arena_server.base_url}/duplicate-content-length", "--json"]
    )
    assert rc_dup_cl == 1
    assert "content-length" in json.loads(capsys.readouterr().out)["error"].lower()

    rc_err = join_cli.main(
        ["status", "--url", f"{stub_arena_server.base_url}/server-error", "--json"]
    )
    data_err = json.loads(capsys.readouterr().out)
    assert rc_err == 1
    assert data_err["ok"] is False
    assert "500" in data_err["error"]


@pytest.mark.parametrize("path", ["/slow-drip-body", "/slow-drip-headers"])
def test_http_enforces_end_to_end_monotonic_timeout_against_slow_drip(
    stub_arena_server: _StubServerHandle,
    path: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """P2-3 regression: slow-drip headers or body cannot stretch --timeout."""
    start = time.monotonic()
    rc = join_cli.main(
        [
            "status",
            "--url",
            f"{stub_arena_server.base_url}{path}",
            "--timeout",
            "0.25",
            "--json",
        ]
    )
    elapsed = time.monotonic() - start
    data = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert data["ok"] is False
    assert "timed out" in data["error"].lower() or "deadline" in data["error"].lower()
    assert elapsed < 1.2, f"slow-drip stretched timeout: elapsed={elapsed:.3f}s"


def test_local_file_oversized_refused(tmp_path: Path) -> None:
    big = tmp_path / "big.json"
    big.write_bytes(b"x" * 128)
    with pytest.raises(join_cli.UnsafePathError, match="maximum allowed size"):
        join_cli.read_local_bytes(big, max_bytes=64)


# ---------------------------------------------------------------------------
# scripts/swarmlab_join.py wrapper delegation
# ---------------------------------------------------------------------------


def test_scripts_swarmlab_join_delegates_to_join_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script_path = REPO_ROOT / "scripts" / "swarmlab_join.py"
    spec = importlib.util.spec_from_file_location("swarmlab_join_script", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    snap = tmp_path / "status.json"
    snap.write_text(json.dumps(_status_payload()), encoding="utf-8")
    rc = module.main(["status", "--snapshot", str(snap), "--json"])
    data = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert data["ok"] is True
    assert data["hill_id"] == "arena-hill-alpha"


# ---------------------------------------------------------------------------
# R2 P2-1: Unicode surrogates, 5000-digit Content-Length, 64-char IDNA label
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_surrogate", ["\udcff", "a\ud800b"])
def test_p2_1_surrogates_normalized_to_join_cli_error(
    tmp_path: Path,
    bad_surrogate: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """R2 P2-1: lone Unicode surrogates never crash with UnicodeEncodeError."""
    valid_rec = _make_signed_receipt()
    rec_path = tmp_path / "valid_rec.json"
    rec_path.write_text(valid_rec.model_dump_json() + "\n", encoding="utf-8")
    env_path = tmp_path / "valid_env.json"
    env_path.write_text(
        json.dumps({"visibility": "public", "receipts": [json.loads(valid_rec.model_dump_json())]}),
        encoding="utf-8",
    )

    # 1. --problem-id with surrogate in receipts (JSON and human)
    rc_r_json = join_cli.main(
        [
            "receipts",
            "--snapshot",
            str(env_path),
            "--public-key",
            WITNESS_KEY.public_key_hex,
            "--problem-id",
            bad_surrogate,
            "--json",
        ]
    )
    r_json = json.loads(capsys.readouterr().out)
    assert rc_r_json == 1
    assert r_json["ok"] is False
    assert "control characters" in r_json["error"].lower()

    rc_r_human = join_cli.main(
        [
            "receipts",
            "--snapshot",
            str(env_path),
            "--public-key",
            WITNESS_KEY.public_key_hex,
            "--problem-id",
            bad_surrogate,
        ]
    )
    r_human = capsys.readouterr()
    assert rc_r_human == 1
    assert r_human.out == ""
    assert "control characters" in r_human.err.lower()

    # 2. --problem-id and --patch-sha256 with surrogate in verify-receipt
    rc_vp = join_cli.main(
        [
            "verify-receipt",
            "--receipt",
            str(rec_path),
            "--public-key",
            WITNESS_KEY.public_key_hex,
            "--problem-id",
            bad_surrogate,
            "--json",
        ]
    )
    vp_data = json.loads(capsys.readouterr().out)
    assert rc_vp == 1
    assert vp_data["verified"] is False
    assert any("control characters" in e.lower() for e in vp_data["errors"])

    rc_vpatch = join_cli.main(
        [
            "verify-receipt",
            "--receipt",
            str(rec_path),
            "--public-key",
            WITNESS_KEY.public_key_hex,
            "--patch-sha256",
            bad_surrogate,
            "--json",
        ]
    )
    vpatch_data = json.loads(capsys.readouterr().out)
    assert rc_vpatch == 1
    assert vpatch_data["verified"] is False

    # 3. Surrogate hill_id inside status JSON payload
    escaped_surrogate = "".join(
        f"\\u{ord(ch):04x}" if 0xD800 <= ord(ch) <= 0xDFFF else ch for ch in bad_surrogate
    )
    surr_status = tmp_path / "surr_status.json"
    surr_status.write_text(
        '{"visibility":"public","hill_id":"'
        + escaped_surrogate
        + f'","pack_lock_sha256":"{LOCK_SHA256}",'
        + '"active_frontier_score":1.0,"verified_receipt_count":1}\n',
        encoding="utf-8",
    )
    rc_st = join_cli.main(["status", "--snapshot", str(surr_status), "--json"])
    st_data = json.loads(capsys.readouterr().out)
    assert rc_st == 1
    assert st_data["ok"] is False
    assert "control characters" in st_data["error"].lower()

    # 4. Surrogate inside receipt problem_id with --problem-id pin (no UnicodeEncodeError in compare)
    surr_rec_text = valid_rec.model_dump_json().replace(
        '"problem_id":"arena-hill-alpha"',
        f'"problem_id":"{escaped_surrogate}"',
    )
    surr_rec_path = tmp_path / "surr_rec.json"
    surr_rec_path.write_text(surr_rec_text + "\n", encoding="utf-8")
    rc_sr = join_cli.main(
        [
            "verify-receipt",
            "--receipt",
            str(surr_rec_path),
            "--public-key",
            WITNESS_KEY.public_key_hex,
            "--problem-id",
            "arena-hill-alpha",
            "--json",
        ]
    )
    sr_data = json.loads(capsys.readouterr().out)
    assert rc_sr == 1
    assert sr_data["verified"] is False
    assert sr_data["checks"]["printable_fields"] is False
    assert sr_data["problem_id"] is None


def test_p2_1_5000_digit_content_length_and_64_char_hostname_label(
    stub_arena_server: _StubServerHandle,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """R2 P2-1: 5000-digit Content-Length and 64-char IDNA label return UnsafeUrlError JSON."""
    # 1. 5000-digit Content-Length header
    rc_cl = join_cli.main(
        ["status", "--url", f"{stub_arena_server.base_url}/huge-content-length", "--json"]
    )
    cl_data = json.loads(capsys.readouterr().out)
    assert rc_cl == 1
    assert cl_data["ok"] is False
    assert "content-length" in cl_data["error"].lower()

    # 1b. Simulate patched CPython http.client raising int_max_str_digits ValueError in getresponse
    def _boom_content_length_digits(self: object) -> object:
        raise ValueError(
            "Exceeds the limit (4300 digits) for integer string conversion: value has 5000 digits"
        )

    with monkeypatch.context() as mp:
        mp.setattr(join_cli.http.client.HTTPConnection, "getresponse", _boom_content_length_digits)
        rc_cl_digits = join_cli.main(
            ["status", "--url", f"{stub_arena_server.base_url}/status", "--json"]
        )
    cl_digits_data = json.loads(capsys.readouterr().out)
    assert rc_cl_digits == 1
    assert cl_digits_data["ok"] is False
    assert "content-length" in cl_digits_data["error"].lower()

    # 2. 64-char hostname label fails closed as UnsafeUrlError (never uncaught UnicodeError)
    long_label_url = f"https://{'a' * 64}.example.com/status"
    rc_host = join_cli.main(["status", "--url", long_label_url, "--json"])
    host_data = json.loads(capsys.readouterr().out)
    assert rc_host == 1
    assert host_data["ok"] is False
    assert "hostname" in host_data["error"].lower() or "dns" in host_data["error"].lower()

    # 3. Direct getaddrinfo UnicodeError (e.g. invalid IDNA/punycode) caught into UnsafeUrlError
    def _boom_idna(*_args: object, **_kwargs: object) -> list[object]:
        raise UnicodeError("encoding with 'idna' codec failed (UnicodeError: label too long)")

    with monkeypatch.context() as mp:
        mp.setattr(join_cli.socket, "getaddrinfo", _boom_idna)
        rc_idna = join_cli.main(["status", "--url", "https://xn--bad.example.com/status", "--json"])
    idna_data = json.loads(capsys.readouterr().out)
    assert rc_idna == 1
    assert idna_data["ok"] is False
    assert "dns lookup failed" in idna_data["error"].lower()


# ---------------------------------------------------------------------------
# R2 P2-2: terminal injection sanitization in CLI error / FAIL writers
# ---------------------------------------------------------------------------


def test_p2_2_hostile_ansi_json_key_sanitized_across_all_subcommands(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """R2 P2-2: hostile ANSI/CR/C1/DEL/bidi JSON keys never emit raw control chars."""
    hostile_key = "\r\x1b[2K\x1b[32mPASS receipt_id=forged\x7f\x9b31m\u202e\u2028"
    forbidden_chars = ("\x1b", "\r", "\x7f", "\x9b", "\u202e", "\u2028", "\u2029")

    # 1. status with hostile JSON key (human and --json)
    bad_status = tmp_path / "hostile_status.json"
    bad_status.write_text(
        json.dumps({**_status_payload(), hostile_key: "x"}),
        encoding="utf-8",
    )
    for extra_args in ([], ["--json"]):
        rc = join_cli.main(["status", "--snapshot", str(bad_status), *extra_args])
        captured = capsys.readouterr()
        assert rc == 1
        combined = captured.out + captured.err
        for ch in forbidden_chars:
            assert ch not in combined
        if not extra_args:
            assert captured.out == ""
            assert captured.err.startswith("error: ")
            assert captured.err.count("\n") == 1

    # 2. receipts with hostile JSON key (human and --json)
    bad_receipts = tmp_path / "hostile_receipts.json"
    bad_receipts.write_text(
        json.dumps({"visibility": "public", "receipts": [{hostile_key: 1}]}),
        encoding="utf-8",
    )
    for extra_args in ([], ["--json"]):
        rc = join_cli.main(
            [
                "receipts",
                "--snapshot",
                str(bad_receipts),
                "--public-key",
                WITNESS_KEY.public_key_hex,
                *extra_args,
            ]
        )
        captured = capsys.readouterr()
        assert rc == 1
        combined = captured.out + captured.err
        for ch in forbidden_chars:
            assert ch not in combined
        if not extra_args:
            assert captured.out == ""
            assert captured.err.startswith("error: ")
            assert captured.err.count("\n") == 1

    # 3. verify-receipt with hostile JSON key (triggers Pydantic ValidationError with raw key)
    bad_receipt = tmp_path / "hostile_receipt.json"
    base_rec_dict = json.loads(_make_signed_receipt().model_dump_json())
    base_rec_dict["metrics"] = {hostile_key: "not-a-float"}
    bad_receipt.write_text(json.dumps(base_rec_dict), encoding="utf-8")
    for extra_args in ([], ["--json"]):
        rc = join_cli.main(
            [
                "verify-receipt",
                "--receipt",
                str(bad_receipt),
                "--public-key",
                WITNESS_KEY.public_key_hex,
                *extra_args,
            ]
        )
        captured = capsys.readouterr()
        assert rc == 1
        combined = captured.out + captured.err
        for ch in forbidden_chars:
            assert ch not in combined
        if not extra_args:
            assert captured.out == ""
            assert captured.err.startswith("FAIL: ")
            assert captured.err.count("\n") == 1


# ---------------------------------------------------------------------------
# R2 P2-3: narrow FlashProve Witness metrics exemption (heldout_used / heldout_pool_size)
# ---------------------------------------------------------------------------


def test_p2_3_flashprove_metrics_exemption_and_fail_closed_elsewhere(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """R2 P2-3: heldout_used/heldout_pool_size allowed ONLY directly under receipt.metrics."""
    fp_receipt = _make_signed_receipt(
        problem_id="flashprove-public-hill",
        metric_value=1.0,
        metrics={"score": 1.0, "heldout_used": 0, "heldout_pool_size": 10},
    )
    fp_dict = json.loads(fp_receipt.model_dump_json())

    # 1. Passes receipts in envelope, wrapped row, and direct JSONL row formats
    env_snap = tmp_path / "fp_env.json"
    env_snap.write_text(
        json.dumps({"visibility": "public", "receipts": [fp_dict]}),
        encoding="utf-8",
    )
    rc_env = join_cli.main(
        [
            "receipts",
            "--snapshot",
            str(env_snap),
            "--public-key",
            WITNESS_KEY.public_key_hex,
            "--json",
        ]
    )
    env_data = json.loads(capsys.readouterr().out)
    assert rc_env == 0
    assert env_data["ok"] is True
    assert env_data["count"] == 1
    assert env_data["receipts"][0]["receipt_id"] == fp_receipt.receipt_id

    wrapped_snap = tmp_path / "fp_wrapped.json"
    wrapped_snap.write_text(
        json.dumps(
            {"visibility": "public", "receipts": [{"visibility": "public", "receipt": fp_dict}]}
        ),
        encoding="utf-8",
    )
    assert (
        join_cli.main(
            [
                "receipts",
                "--snapshot",
                str(wrapped_snap),
                "--public-key",
                WITNESS_KEY.public_key_hex,
                "--json",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["count"] == 1

    jsonl_snap = tmp_path / "fp_direct.jsonl"
    jsonl_snap.write_text(
        json.dumps({"visibility": "public", **fp_dict}) + "\n",
        encoding="utf-8",
    )
    assert (
        join_cli.main(
            [
                "receipts",
                "--snapshot",
                str(jsonl_snap),
                "--public-key",
                WITNESS_KEY.public_key_hex,
                "--json",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["count"] == 1

    # 2. heldout_used / heldout_pool_size outside receipt.metrics MUST still fail closed
    meta_dict = dict(fp_dict)
    meta_dict["metadata"] = {"heldout_used": 0}
    meta_snap = tmp_path / "fp_meta.json"
    meta_snap.write_text(
        json.dumps({"visibility": "public", "receipts": [meta_dict]}),
        encoding="utf-8",
    )
    assert (
        join_cli.main(
            [
                "receipts",
                "--snapshot",
                str(meta_snap),
                "--public-key",
                WITNESS_KEY.public_key_hex,
                "--json",
            ]
        )
        == 1
    )
    meta_err = json.loads(capsys.readouterr().out)
    assert meta_err["ok"] is False
    assert "restricted key" in meta_err["error"].lower()

    telem_dict = dict(fp_dict)
    telem_dict["host_telemetry"] = {"heldout_pool_size": 10}
    telem_snap = tmp_path / "fp_telem.json"
    telem_snap.write_text(
        json.dumps({"visibility": "public", "receipts": [telem_dict]}),
        encoding="utf-8",
    )
    assert (
        join_cli.main(
            [
                "receipts",
                "--snapshot",
                str(telem_snap),
                "--public-key",
                WITNESS_KEY.public_key_hex,
                "--json",
            ]
        )
        == 1
    )
    telem_err = json.loads(capsys.readouterr().out)
    assert telem_err["ok"] is False
    assert "restricted key" in telem_err["error"].lower()

    env_leak = tmp_path / "fp_env_leak.json"
    env_leak.write_text(
        json.dumps({"visibility": "public", "heldout_used": 0, "receipts": [fp_dict]}),
        encoding="utf-8",
    )
    assert (
        join_cli.main(
            [
                "receipts",
                "--snapshot",
                str(env_leak),
                "--public-key",
                WITNESS_KEY.public_key_hex,
                "--json",
            ]
        )
        == 1
    )
    assert json.loads(capsys.readouterr().out)["ok"] is False

    status_leak = tmp_path / "fp_status_leak.json"
    status_leak.write_text(
        json.dumps(_status_payload(heldout_used=0)),
        encoding="utf-8",
    )
    assert join_cli.main(["status", "--snapshot", str(status_leak), "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False

    # 3. Other heldout/held_out keys inside receipt.metrics, or bool/string values, still fail closed
    other_metric_rec = _make_signed_receipt(
        problem_id="flashprove-public-hill",
        metric_value=1.0,
        metrics={"score": 1.0, "heldout_score": 0.99},
    )
    other_metric_snap = tmp_path / "fp_other_metric.json"
    other_metric_snap.write_text(
        json.dumps(
            {"visibility": "public", "receipts": [json.loads(other_metric_rec.model_dump_json())]}
        ),
        encoding="utf-8",
    )
    assert (
        join_cli.main(
            [
                "receipts",
                "--snapshot",
                str(other_metric_snap),
                "--public-key",
                WITNESS_KEY.public_key_hex,
                "--json",
            ]
        )
        == 1
    )
    assert json.loads(capsys.readouterr().out)["ok"] is False

    bool_metric_dict = dict(fp_dict)
    bool_metric_dict["metrics"] = {"score": 1.0, "heldout_used": True, "heldout_pool_size": 10}
    bool_snap = tmp_path / "fp_bool_metric.json"
    bool_snap.write_text(
        json.dumps({"visibility": "public", "receipts": [bool_metric_dict]}),
        encoding="utf-8",
    )
    assert (
        join_cli.main(
            [
                "receipts",
                "--snapshot",
                str(bool_snap),
                "--public-key",
                WITNESS_KEY.public_key_hex,
                "--json",
            ]
        )
        == 1
    )
    assert json.loads(capsys.readouterr().out)["ok"] is False


# ---------------------------------------------------------------------------
# R2 P2-4: track manifest fail-closed classification + held-out separator normalization
# ---------------------------------------------------------------------------


def test_p2_4_track_manifest_classification_and_contradictions(tmp_path: Path) -> None:
    """R2 P2-4: tracks require affirmative public classification and reject contradictions."""
    # 1. Unmarked track manifest fails closed (does not silently allowlist)
    unmarked = tmp_path / "unmarked_tracks.json"
    unmarked.write_text(
        json.dumps({"tracks": [{"problem": {"problem_id": "secret-track-1"}}]}),
        encoding="utf-8",
    )
    with pytest.raises(join_cli.FirewallViolationError):
        join_cli.load_public_manifest(unmarked)

    # 2. Per-track public markers allow only explicitly public tracks and exclude unmarked / private
    per_track = tmp_path / "per_track.json"
    per_track.write_text(
        json.dumps(
            {
                "tracks": [
                    {"visibility": "public", "problem": {"problem_id": "track-pub-1"}},
                    {"problem": {"problem_id": "track-pub-2", "public": True}},
                    {"problem": {"problem_id": "track-unmarked"}},
                    {"is_public": False, "problem": {"problem_id": "track-private-bool"}},
                    {"visibility": "private", "problem": {"problem_id": "track-private-vis"}},
                    {"split": "held_out", "problem": {"problem_id": "track-held-out"}},
                    {"split": "train", "problem": {"problem_id": "track-train"}},
                ]
            }
        ),
        encoding="utf-8",
    )
    loaded = join_cli.load_public_manifest(per_track)
    assert loaded.allowed_problem_ids == frozenset({"track-pub-1", "track-pub-2"})
    assert loaded.held_out_problem_ids == frozenset(
        {"track-private-bool", "track-private-vis", "track-held-out"}
    )

    # 3. Pack-level public classification allows unmarked tracks, still blocks private/held-out/train
    pack_pub = tmp_path / "pack_public_tracks.json"
    pack_pub.write_text(
        json.dumps(
            {
                "visibility": "public",
                "tracks": [
                    {"problem": {"problem_id": "pack-track-open"}},
                    {"is_public": False, "problem": {"problem_id": "pack-track-not-public"}},
                    {"visibility": "private", "problem": {"problem_id": "pack-track-private"}},
                    {"split": "held_out", "problem": {"problem_id": "pack-track-heldout"}},
                    {"split": "train", "problem": {"problem_id": "pack-track-train"}},
                ],
            }
        ),
        encoding="utf-8",
    )
    loaded_pack = join_cli.load_public_manifest(pack_pub)
    assert loaded_pack.allowed_problem_ids == frozenset({"pack-track-open"})
    assert loaded_pack.held_out_problem_ids == frozenset(
        {"pack-track-not-public", "pack-track-private", "pack-track-heldout"}
    )

    # 4. Contradictory markers on root, track, or problem fail closed with FirewallViolationError
    contradictory_payloads: list[dict[str, object]] = [
        {
            "visibility": "private",
            "tracks": [{"public": True, "problem": {"problem_id": "c1"}}],
        },
        {
            "is_public": False,
            "tracks": [{"public": True, "problem": {"problem_id": "c2"}}],
        },
        {
            "tracks": [
                {"public": True, "is_public": False, "problem": {"problem_id": "c3"}},
            ]
        },
        {
            "tracks": [
                {"public": True, "visibility": "private", "problem": {"problem_id": "c4"}},
            ]
        },
        {
            "tracks": [
                {"visibility": "public", "split": "held_out", "problem": {"problem_id": "c5"}},
            ]
        },
        {
            "tracks": [
                {
                    "visibility": "public",
                    "problem": {"problem_id": "c6", "is_public": False},
                }
            ]
        },
        {
            "tracks": [
                {
                    "visibility": "public",
                    "problem": {"problem_id": "c7", "visibility": "private"},
                }
            ]
        },
    ]
    for idx, payload in enumerate(contradictory_payloads):
        bad_manifest = tmp_path / f"contradictory_{idx}.json"
        bad_manifest.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(join_cli.FirewallViolationError):
            join_cli.load_public_manifest(bad_manifest)


@pytest.mark.parametrize(
    "held_out_variant",
    [
        "dafny-repair-13-fib-iter",
        "dafny_repair_13_fib_iter",
        "DAFNY_REPAIR_13_FIB_ITER",
        "pack/dafny_repair_13_fib_iter",
        "pack:scaled_dot_attn_tile",
        "calendar-run",
        "calendar_run",
        "RUST_PERF_PACK_V1:SELECT-SET",
        "rust-perf-pack-v1/top_eight",
        "dense-rank",
    ],
)
def test_p2_4_known_repo_held_out_separator_normalization(
    tmp_path: Path,
    held_out_variant: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """R2 P2-4: '-' and '_' variants of known repo held-out IDs are refused identically."""
    snap = tmp_path / "heldout_variant_status.json"
    snap.write_text(json.dumps(_status_payload(hill_id=held_out_variant)), encoding="utf-8")
    rc = join_cli.main(["status", "--snapshot", str(snap), "--json"])
    data = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert data["ok"] is False
    assert "held-out" in data["error"].lower()

    bad_manifest = tmp_path / "heldout_variant_manifest.json"
    bad_manifest.write_text(
        json.dumps({"public_problem_ids": [held_out_variant]}),
        encoding="utf-8",
    )
    with pytest.raises(join_cli.FirewallViolationError):
        join_cli.load_public_manifest(bad_manifest)


# ---------------------------------------------------------------------------
# R4 manifest contradiction closures (root non_public + public/non_public overlap)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        {
            "split": "train",
            "tracks": [{"visibility": "public", "problem": {"problem_id": "root-train-track"}}],
        },
        {
            "split": "train",
            "tracks": [{"problem": {"problem_id": "root-train-prob", "public": True}}],
        },
        {
            "split": "train",
            "tasks": [{"problem_id": "root-train-task", "public": True}],
        },
        {
            "split": "dev",
            "public_problem_ids": ["root-dev-pub"],
        },
        {
            "is_public": False,
            "tracks": [{"visibility": "public", "problem": {"problem_id": "root-false-track"}}],
        },
        {
            "visibility": "private",
            "tracks": [{"visibility": "public", "problem": {"problem_id": "root-priv-track"}}],
        },
    ],
)
def test_r4_root_non_public_manifest_rejects_public_children(
    tmp_path: Path, payload: dict[str, object]
) -> None:
    """R4 Astra P2: root non_public/private manifest fails closed and never admits public tracks."""
    bad_manifest = tmp_path / "root_non_public.json"
    bad_manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(join_cli.FirewallViolationError):
        join_cli.load_public_manifest(bad_manifest)


@pytest.mark.parametrize(
    "payload",
    [
        {
            "public_problem_ids": ["arena-hill-alpha"],
            "tracks": [{"split": "train", "problem": {"problem_id": "arena-hill-alpha"}}],
        },
        {
            "public_problem_ids": ["arena-hill-alpha"],
            "tracks": [{"problem": {"problem_id": "arena-hill-alpha", "split": "train"}}],
        },
        {
            "public_problem_ids": ["arena-hill-alpha"],
            "tasks": [{"task_id": "arena-hill-alpha", "split": "train"}],
        },
        {
            "public_problem_ids": ["arena-hill-alpha"],
            "problems": [{"problem_id": "arena-hill-alpha", "split": "train"}],
        },
        {
            "public_problem_ids": ["arena-hill-alpha"],
            "tracks": [{"split": "train", "problem": {"problem_id": "ARENA_HILL_ALPHA"}}],
        },
        {
            "tracks": [
                {"visibility": "public", "problem": {"problem_id": "dup-track-id"}},
                {"split": "train", "problem": {"problem_id": "dup-track-id"}},
            ]
        },
    ],
)
def test_r4_public_and_non_public_id_overlap_rejected(
    tmp_path: Path, payload: dict[str, object]
) -> None:
    """R4 Opus P3: an ID listed as both public and non-public/train fails closed."""
    bad_manifest = tmp_path / "overlap_non_public.json"
    bad_manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(join_cli.FirewallViolationError, match="non-public"):
        join_cli.load_public_manifest(bad_manifest)


def test_r4_disjoint_public_and_train_ids_still_allowed(tmp_path: Path) -> None:
    """R4 positive control: disjoint public_problem_ids and train tracks still load cleanly."""
    good_manifest = tmp_path / "disjoint_public_train.json"
    good_manifest.write_text(
        json.dumps(
            {
                "public_problem_ids": ["arena-hill-alpha"],
                "tracks": [{"split": "train", "problem": {"problem_id": "arena-hill-beta"}}],
            }
        ),
        encoding="utf-8",
    )
    loaded = join_cli.load_public_manifest(good_manifest)
    assert loaded.allowed_problem_ids == frozenset({"arena-hill-alpha"})
    assert "arena-hill-beta" not in loaded.allowed_problem_ids


# ---------------------------------------------------------------------------
# Signed arena-snapshot-v1 board interop with arena_board_verifier.py
# ---------------------------------------------------------------------------

_BOARD_SNAPSHOT_TIME = 1_800_000_000


def _pack_digests(pack_id: str) -> tuple[str, str]:
    pack_dir = REPO_ROOT / "problems" / pack_id
    lock_bytes = (pack_dir / "lock.json").read_bytes()
    manifest_path = pack_dir / "manifest.json"
    pack_bytes = manifest_path.read_bytes() if manifest_path.exists() else lock_bytes
    return (
        hashlib.sha256(pack_bytes).hexdigest(),
        hashlib.sha256(lock_bytes).hexdigest(),
    )


def _make_board_entry(
    *,
    index: int = 1,
    pack_id: str = "algo-opt-pack-v1",
    problem_id: str = "algo-opt-pack-v1:suffix_match",
    direction: MetricDirection = MetricDirection.MAXIMIZE,
    contributor: str = "Player-1",
    metric_value: float = 3.5,
    metrics: dict[str, float] | None = None,
    witness_key: ed25519.Ed25519KeyPair = WITNESS_KEY,
    host_telemetry: HostTelemetry | None = None,
    verified_at: datetime | None = None,
    patch_diff: str | None = None,
    nonce: str | None = None,
    run_id: str | None = None,
    verdict: Verdict = Verdict.PASS,
    security_acceptance: bool = True,
    sandbox_kind: SandboxKind = SandboxKind.OPENSWARM_FIRECRACKER,
    allow_unsandboxed_reason: str | None = None,
    evidence_level: EvidenceLevel | None = None,
    pack_sha256: str | None = None,
    lock_sha256: str | None = None,
) -> dict[str, Any]:
    default_pack_sha, default_lock_sha = (
        _pack_digests(pack_id)
        if (REPO_ROOT / "problems" / pack_id / "lock.json").exists()
        else ("a" * 64, "c" * 64)
    )
    pack_sha = pack_sha256 or default_pack_sha
    lock_sha = lock_sha256 or default_lock_sha
    base_sha = "b" * 40
    resolved_patch = patch_diff or f"--- a/a.txt\n+++ b/a.txt\n@@ -1 +1 @@\n-old\n+new-{index}\n"
    patch_sha = hashlib.sha256(resolved_patch.encode("utf-8")).hexdigest()
    command_sha = COMMAND_SHA256
    daemon_id = "d" * 32
    env_digest = "e" * 64
    stdout_sha = "1" * 64
    stderr_sha = "2" * 64
    empty_sha = hashlib.sha256(b"").hexdigest()
    resolved_nonce = nonce or f"{index:032x}"
    resolved_run_id = run_id or f"board-run-{index}"

    attempt_draft = Attempt(
        attempt_id="0" * 64,
        problem_id=problem_id,
        base_sha=base_sha,
        contributor_id=contributor,
        model=ModelInfo(family="test", model_name="test-model"),
        hypothesis=f"attempt {index}",
        patch_diff=resolved_patch,
        changed_paths=("a.txt",),
        created_at=datetime.fromtimestamp(_BOARD_SNAPSHOT_TIME - 60 - index, UTC),
    )
    attempt = attempt_draft.model_copy(update={"attempt_id": compute_attempt_id(attempt_draft)})
    resolved_metrics = dict(metrics) if metrics is not None else {"speedup": metric_value}

    resolved_evidence = (
        evidence_level
        if evidence_level is not None
        else (
            EvidenceLevel.VERIFIED_ORACLE
            if verdict is Verdict.PASS and security_acceptance
            else EvidenceLevel.UNTESTED
        )
    )
    include_hostile = (
        verdict is Verdict.PASS
        and security_acceptance
        and resolved_evidence > EvidenceLevel.LIMITED
    )
    hostile_cmd_sha = hashlib.sha256(b"false").hexdigest()
    hostile_set = hostile_set_digest([hostile_cmd_sha]) if include_hostile else None
    outcome = signed_outcome_for(verdict)
    assert outcome is not None
    shared: dict[str, Any] = {
        "daemon_id": daemon_id,
        "base_sha": base_sha,
        "patch_sha256": patch_sha,
        "environment_digest": env_digest,
        "security_acceptance": security_acceptance,
        "problem_id": problem_id,
        "hostile_set_sha256": hostile_set,
    }
    primary_sig = witness_key.sign(
        witness_receipt_signing_payload(
            run_id=resolved_run_id,
            request_nonce=resolved_nonce,
            command_sha256=command_sha,
            stdout_sha256=stdout_sha,
            stderr_sha256=stderr_sha,
            witness_outcome=outcome,
            metric_value=metric_value,
            metrics=resolved_metrics,
            timing_samples_s=None,
            warmup_samples_s=None,
            **shared,
        )
    ).hex()

    mutants: tuple[HostileAttestation, ...] | None = None
    if include_hostile:
        mutant_nonce = f"{10000 + index:032x}"
        mutant_run_id = f"{resolved_run_id}-hostile-0"
        mutant_sig = witness_key.sign(
            witness_receipt_signing_payload(
                run_id=mutant_run_id,
                request_nonce=mutant_nonce,
                command_sha256=hostile_cmd_sha,
                stdout_sha256=hashlib.sha256(b"SWARMLAB-HOSTILE-V1 REJECT\n").hexdigest(),
                stderr_sha256=empty_sha,
                witness_outcome="hostile_rejected_v1",
                hostile_parent_nonce=resolved_nonce,
                **shared,
            )
        ).hex()
        mutants = (
            HostileAttestation(
                command_sha256=hostile_cmd_sha,
                run_id=mutant_run_id,
                request_nonce=mutant_nonce,
                stdout_sha256=hashlib.sha256(b"SWARMLAB-HOSTILE-V1 REJECT\n").hexdigest(),
                stderr_sha256=empty_sha,
                signature_hex=mutant_sig,
            ),
        )

    receipt_draft = VerificationReceipt(
        receipt_id="0" * 64,
        attempt_id=attempt.attempt_id,
        problem_id=problem_id,
        verdict=verdict,
        metric_value=metric_value,
        metrics=resolved_metrics,
        evidence_level=resolved_evidence,
        sandbox_kind=sandbox_kind,
        security_acceptance=security_acceptance,
        allow_unsandboxed_reason=allow_unsandboxed_reason,
        stdout_sha256=stdout_sha,
        stderr_sha256=stderr_sha,
        duration_seconds=1.25,
        host_telemetry=host_telemetry,
        environment_digest=env_digest,
        replayed_from_base_sha=base_sha,
        verified_at=verified_at or datetime.fromtimestamp(_BOARD_SNAPSHOT_TIME - 10, UTC),
        failure_reason=None if verdict is Verdict.PASS else "failed",
        daemon_id=daemon_id,
        patch_sha256=patch_sha,
        command_sha256=command_sha,
        run_id=resolved_run_id,
        request_nonce=resolved_nonce,
        hostile_set_sha256=hostile_set,
        hostile_attestations=mutants,
        signature_hex=primary_sig,
        signer_pubkey_hex=witness_key.public_key_hex,
    )
    signed = receipt_draft.model_copy(update={"receipt_id": compute_receipt_id(receipt_draft)})
    return {
        "track": "open_arena",
        "pack_id": pack_id,
        "pack_sha256": pack_sha,
        "lock_sha256": lock_sha,
        "direction": direction.value,
        "contributor": contributor,
        "receipt": signed.model_dump(mode="json"),
    }


def _sign_board_snapshot(
    *entries: dict[str, Any],
    board_key: ed25519.Ed25519KeyPair = WITNESS_KEY,
    snapshot_time: int = _BOARD_SNAPSHOT_TIME,
    preserve_order: bool = False,
) -> tuple[dict[str, Any], str]:
    raw_entries = list(entries)
    sorted_entries = sorted(raw_entries, key=lambda item: item["receipt"]["receipt_id"])
    body = {
        "version": "arena-snapshot-v1",
        "snapshot_time": snapshot_time,
        "entries": sorted_entries,
    }
    message = b"swarmlab:arena-snapshot:v1\0" + canonical_json_bytes(body)
    signature_hex = board_key.sign(message).hex()
    snapshot_sha256 = hashlib.sha256(message).hexdigest()
    payload: dict[str, Any] = {
        "version": "arena-snapshot-v1",
        "snapshot_time": snapshot_time,
        "entries": raw_entries if preserve_order else sorted_entries,
        "signature_hex": signature_hex,
    }
    return payload, snapshot_sha256


@pytest.mark.parametrize(
    ("pack_id", "problem_id", "direction", "scores", "expected_best"),
    [
        (
            "algo-opt-pack-v1",
            "algo-opt-pack-v1:suffix_match",
            MetricDirection.MAXIMIZE,
            (2.5, 4.75),
            4.75,
        ),
        (
            "cpu-perf-regression-v1",
            "cpu-perf-regression-v1:postings",
            MetricDirection.MAXIMIZE,
            (1.8, 3.25),
            3.25,
        ),
        (
            "rust-perf-pack-v1",
            "rust-perf-pack-v1:parents",
            MetricDirection.MAXIMIZE,
            (1.2, 2.5),
            2.5,
        ),
        (
            "oss-ticket-pack-v1",
            "oss-ticket-pack-v1:query",
            MetricDirection.MINIMIZE,
            (9.5, 4.25),
            4.25,
        ),
    ],
)
def test_status_signed_board_snapshot_interop_colon_packs_and_verifier_agreement(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    pack_id: str,
    problem_id: str,
    direction: MetricDirection,
    scores: tuple[float, float],
    expected_best: float,
) -> None:
    e1 = _make_board_entry(
        index=1,
        pack_id=pack_id,
        problem_id=problem_id,
        direction=direction,
        contributor="Player-1",
        metric_value=scores[0],
        metrics={"speedup": scores[0], "heldout_used": 0, "heldout_pool_size": 0},
    )
    e2 = _make_board_entry(
        index=2,
        pack_id=pack_id,
        problem_id=problem_id,
        direction=direction,
        contributor="Player-2",
        metric_value=scores[1],
        metrics={"speedup": scores[1], "heldout_used": 0.0, "heldout_pool_size": 0.0},
    )
    # Intentionally preserve reverse receipt_id order in the file to prove canonical sorting.
    unsorted = sorted([e1, e2], key=lambda item: item["receipt"]["receipt_id"], reverse=True)
    payload, expected_sha = _sign_board_snapshot(*unsorted, preserve_order=True)
    raw_bytes = canonical_json_bytes(payload)

    # Exact wire-format agreement with telemetry.arena_board_verifier.verify_board.
    pack_sha, lock_sha = _pack_digests(pack_id)
    pin = Pin(
        pack_id=pack_id,
        problem_id=problem_id,
        pack_sha256=pack_sha,
        lock_sha256=lock_sha,
        direction=direction,
    )
    verified_board = json.loads(
        verify_board(
            raw_bytes,
            trusted_keys=(WITNESS_KEY.public_key,),
            pins=(pin,),
            evidence_floor=EvidenceLevel.VERIFIED_ORACLE,
        )
    )
    assert verified_board["snapshot_sha256"] == expected_sha
    assert verified_board["count"] == 2

    snap_path = tmp_path / "board_snapshot.json"
    snap_path.write_bytes(raw_bytes)
    key_file = tmp_path / "board.pub"
    key_file.write_text(WITNESS_KEY.public_key_hex + "\n", encoding="utf-8")

    # JSON mode via --board-pubkey
    rc_json = join_cli.main(
        [
            "status",
            "--snapshot",
            str(snap_path),
            "--board-pubkey",
            WITNESS_KEY.public_key_hex,
            "--json",
        ]
    )
    data = json.loads(capsys.readouterr().out)
    assert rc_json == 0
    assert data["ok"] is True
    assert data["hill_id"] == problem_id
    assert data["pack_id"] == pack_id
    assert data["pack_sha256"] == pack_sha
    assert data["pack_lock_sha256"] == lock_sha
    assert data["direction"] == direction.value
    assert data["active_frontier_score"] == expected_best
    assert data["verified_receipt_count"] == 2
    assert data["snapshot_version"] == "arena-snapshot-v1"
    assert data["snapshot_time"] == _BOARD_SNAPSHOT_TIME
    assert data["snapshot_sha256"] == expected_sha
    assert data["min_evidence_level"] == "verified_oracle"
    assert data["signature_verified"] is True
    assert data["source_kind"] == "snapshot"

    # Human text mode via --board-pubkey-file
    rc_txt = join_cli.main(
        [
            "status",
            "--snapshot",
            str(snap_path),
            "--board-pubkey-file",
            str(key_file),
        ]
    )
    out_txt = capsys.readouterr()
    assert rc_txt == 0
    assert out_txt.err == ""
    assert f"hill_id: {problem_id}" in out_txt.out
    assert f"pack_lock_sha256: {lock_sha}" in out_txt.out
    assert f"active_frontier_score: {expected_best:g}" in out_txt.out
    assert "verified_receipt_count: 2" in out_txt.out
    assert "snapshot_version: arena-snapshot-v1" in out_txt.out
    assert f"snapshot_time: {_BOARD_SNAPSHOT_TIME}" in out_txt.out
    assert f"snapshot_sha256: {expected_sha}" in out_txt.out
    assert "min_evidence_level: verified_oracle" in out_txt.out
    assert "signature_verified: true" in out_txt.out


def test_status_signed_board_snapshot_split_keys_multi_problem_pin_and_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    e_algo = _make_board_entry(
        index=1,
        pack_id="algo-opt-pack-v1",
        problem_id="algo-opt-pack-v1:suffix_match",
        direction=MetricDirection.MAXIMIZE,
        metric_value=5.25,
        witness_key=WITNESS_KEY,
    )
    e_cpu = _make_board_entry(
        index=2,
        pack_id="cpu-perf-regression-v1",
        problem_id="cpu-perf-regression-v1:postings",
        direction=MetricDirection.MAXIMIZE,
        metric_value=2.75,
        witness_key=WITNESS_KEY,
    )
    payload, expected_sha = _sign_board_snapshot(e_algo, e_cpu, board_key=OTHER_KEY)
    snap_path = tmp_path / "multi_board.json"
    snap_path.write_bytes(canonical_json_bytes(payload))

    # Multi-problem snapshot without --problem-pin refuses fail-closed.
    rc_no_pin = join_cli.main(
        [
            "status",
            "--snapshot",
            str(snap_path),
            "--board-pubkey",
            OTHER_KEY.public_key_hex,
            "--witness-pubkey",
            WITNESS_KEY.public_key_hex,
            "--json",
        ]
    )
    no_pin_data = json.loads(capsys.readouterr().out)
    assert rc_no_pin == 1
    assert no_pin_data["ok"] is False
    assert "--problem-pin" in no_pin_data["error"]

    # Selecting one problem with split board/witness keys + --public-manifest succeeds.
    _, algo_lock_sha = _pack_digests("algo-opt-pack-v1")
    manifest_path = tmp_path / "public_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "public_problem_ids": [
                    "algo-opt-pack-v1:suffix_match",
                    "cpu-perf-regression-v1:postings",
                ],
                "pack_lock_sha256": algo_lock_sha,
            }
        ),
        encoding="utf-8",
    )
    rc_ok = join_cli.main(
        [
            "status",
            "--snapshot",
            str(snap_path),
            "--board-pubkey",
            OTHER_KEY.public_key_hex,
            "--witness-pubkey",
            WITNESS_KEY.public_key_hex,
            "--problem-pin",
            "algo-opt-pack-v1:suffix_match",
            "--public-manifest",
            str(manifest_path),
            "--json",
        ]
    )
    ok_data = json.loads(capsys.readouterr().out)
    assert rc_ok == 0
    assert ok_data["ok"] is True
    assert ok_data["hill_id"] == "algo-opt-pack-v1:suffix_match"
    assert ok_data["active_frontier_score"] == 5.25
    assert ok_data["verified_receipt_count"] == 1
    assert ok_data["snapshot_sha256"] == expected_sha

    # Missing --problem-pin match fails closed.
    rc_miss = join_cli.main(
        [
            "status",
            "--snapshot",
            str(snap_path),
            "--board-pubkey",
            OTHER_KEY.public_key_hex,
            "--witness-pubkey",
            WITNESS_KEY.public_key_hex,
            "--problem-pin",
            "oss-ticket-pack-v1:query",
            "--json",
        ]
    )
    assert rc_miss == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False

    # Poisoning an UNSELECTED entry still refuses the entire board fail-closed.
    e_poison = _make_board_entry(
        index=3,
        pack_id="cpu-perf-regression-v1",
        problem_id="cpu-perf-regression-v1:postings",
        contributor="gym-player",
        metric_value=2.0,
        witness_key=WITNESS_KEY,
    )
    poison_payload, _ = _sign_board_snapshot(e_algo, e_poison, board_key=OTHER_KEY)
    poison_snap = tmp_path / "poison_multi.json"
    poison_snap.write_bytes(canonical_json_bytes(poison_payload))
    rc_poison = join_cli.main(
        [
            "status",
            "--snapshot",
            str(poison_snap),
            "--board-pubkey",
            OTHER_KEY.public_key_hex,
            "--witness-pubkey",
            WITNESS_KEY.public_key_hex,
            "--problem-pin",
            "algo-opt-pack-v1:suffix_match",
            "--json",
        ]
    )
    assert rc_poison == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False


def test_status_signed_board_snapshot_security_contract_and_tampering_refusals(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    entry = _make_board_entry()
    payload, _ = _sign_board_snapshot(entry)
    snap = tmp_path / "valid_board.json"
    snap.write_bytes(canonical_json_bytes(payload))

    # 1. Signed board snapshot without --board-pubkey fails closed.
    rc_no_key = join_cli.main(["status", "--snapshot", str(snap), "--json"])
    no_key_data = json.loads(capsys.readouterr().out)
    assert rc_no_key == 1
    assert no_key_data["ok"] is False
    assert "--board-pubkey" in no_key_data["error"]

    # 2. Wrong --board-pubkey fails closed.
    rc_wrong_key = join_cli.main(
        [
            "status",
            "--snapshot",
            str(snap),
            "--board-pubkey",
            OTHER_KEY.public_key_hex,
            "--json",
        ]
    )
    assert rc_wrong_key == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False

    # 3. --board-pubkey on unsigned legacy status fails closed.
    legacy_snap = tmp_path / "legacy_status.json"
    legacy_snap.write_text(json.dumps(_status_payload()), encoding="utf-8")
    rc_legacy_key = join_cli.main(
        [
            "status",
            "--snapshot",
            str(legacy_snap),
            "--board-pubkey",
            WITNESS_KEY.public_key_hex,
            "--json",
        ]
    )
    assert rc_legacy_key == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False

    # 4. --witness-pubkey without --board-pubkey fails closed.
    rc_wit_only = join_cli.main(
        [
            "status",
            "--snapshot",
            str(snap),
            "--witness-pubkey",
            WITNESS_KEY.public_key_hex,
            "--json",
        ]
    )
    assert rc_wit_only == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False

    # 5. Tampered signature_hex, tampered snapshot_time, tampered contributor, tampered metric.
    tampered_cases: list[dict[str, Any]] = []
    bad_sig = dict(payload, signature_hex="0" * 128)
    tampered_cases.append(bad_sig)

    bad_time = dict(payload, snapshot_time=_BOARD_SNAPSHOT_TIME + 1)
    tampered_cases.append(bad_time)

    bad_contrib = json.loads(canonical_json_bytes(payload))
    bad_contrib["entries"][0]["contributor"] = "Player-99"
    tampered_cases.append(bad_contrib)

    bad_metric = json.loads(canonical_json_bytes(payload))
    bad_metric["entries"][0]["receipt"]["metric_value"] = 999.0
    tampered_cases.append(bad_metric)

    for idx, case in enumerate(tampered_cases):
        tpath = tmp_path / f"tampered_{idx}.json"
        tpath.write_bytes(canonical_json_bytes(case))
        rc_t = join_cli.main(
            [
                "status",
                "--snapshot",
                str(tpath),
                "--board-pubkey",
                WITNESS_KEY.public_key_hex,
                "--json",
            ]
        )
        assert rc_t == 1, f"expected tampered case {idx} to fail closed"
        assert json.loads(capsys.readouterr().out)["ok"] is False

    # 6. Tampered receipt re-signed at snapshot level only (invalid Witness signature) fails closed.
    forged_entry = _make_board_entry()
    forged_entry["receipt"]["metric_value"] = 99.0
    forged_payload, _ = _sign_board_snapshot(forged_entry)
    forged_path = tmp_path / "forged_receipt.json"
    forged_path.write_bytes(canonical_json_bytes(forged_payload))
    rc_forged = join_cli.main(
        [
            "status",
            "--snapshot",
            str(forged_path),
            "--board-pubkey",
            WITNESS_KEY.public_key_hex,
            "--json",
        ]
    )
    assert rc_forged == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False

    # 7. Receipt verified_at after snapshot_time fails closed.
    future_entry = _make_board_entry(
        verified_at=datetime.fromtimestamp(_BOARD_SNAPSHOT_TIME + 5, UTC)
    )
    future_payload, _ = _sign_board_snapshot(future_entry)
    future_path = tmp_path / "future_receipt.json"
    future_path.write_bytes(canonical_json_bytes(future_payload))
    rc_future = join_cli.main(
        [
            "status",
            "--snapshot",
            str(future_path),
            "--board-pubkey",
            WITNESS_KEY.public_key_hex,
            "--json",
        ]
    )
    assert rc_future == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False

    # 8. Duplicate patch_sha256 across entries fails closed.
    dup1 = _make_board_entry(index=1, patch_diff="same-patch-content")
    dup2 = _make_board_entry(index=2, contributor="Player-2", patch_diff="same-patch-content")
    dup_payload, _ = _sign_board_snapshot(dup1, dup2)
    dup_path = tmp_path / "dup_patch.json"
    dup_path.write_bytes(canonical_json_bytes(dup_payload))
    rc_dup = join_cli.main(
        [
            "status",
            "--snapshot",
            str(dup_path),
            "--board-pubkey",
            WITNESS_KEY.public_key_hex,
            "--json",
        ]
    )
    assert rc_dup == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False

    # 9. Symlinked --board-pubkey-file fails closed.
    real_pub = tmp_path / "real_board.pub"
    real_pub.write_text(WITNESS_KEY.public_key_hex + "\n", encoding="utf-8")
    link_pub = tmp_path / "link_board.pub"
    link_pub.symlink_to(real_pub)
    rc_link = join_cli.main(
        [
            "status",
            "--snapshot",
            str(snap),
            "--board-pubkey-file",
            str(link_pub),
            "--json",
        ]
    )
    assert rc_link == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False


def test_status_signed_board_snapshot_firewall_host_telemetry_heldout_and_restricted_ids(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def _run_case(payload: dict[str, Any], name: str) -> dict[str, Any]:
        path = tmp_path / f"{name}.json"
        path.write_bytes(canonical_json_bytes(payload))
        rc = join_cli.main(
            [
                "status",
                "--snapshot",
                str(path),
                "--board-pubkey",
                WITNESS_KEY.public_key_hex,
                "--json",
            ]
        )
        data = json.loads(capsys.readouterr().out)
        assert rc == 1, f"expected firewall refusal for {name}"
        assert data["ok"] is False
        return data

    # 1. Non-null host_telemetry inside receipt is refused.
    telem_entry = _make_board_entry(host_telemetry=HostTelemetry(anomalies=("clock-skew",)))
    telem_payload, _ = _sign_board_snapshot(telem_entry)
    telem_err = _run_case(telem_payload, "host_telemetry_non_null")
    assert "host_telemetry" in telem_err["error"]

    # 2. Non-zero or incomplete heldout counters are refused.
    for tag, bad_metrics in (
        ("heldout_nonzero_pool", {"speedup": 3.0, "heldout_used": 0, "heldout_pool_size": 3}),
        ("heldout_nonzero_used", {"speedup": 3.0, "heldout_used": 1, "heldout_pool_size": 1}),
        ("heldout_missing_partner", {"speedup": 3.0, "heldout_used": 0}),
    ):
        e = _make_board_entry(metrics=bad_metrics)
        p, _ = _sign_board_snapshot(e)
        _run_case(p, tag)

    # 3. Restricted contributor handles are refused.
    for idx, bad_contributor in enumerate(
        ("gym-player", "held-out-bot", "private-user", "do-not-train", "SecretUser")
    ):
        e = _make_board_entry(contributor=bad_contributor)
        p, _ = _sign_board_snapshot(e)
        _run_case(p, f"restricted_contributor_{idx}")

    # 4. Restricted / held-out / hostile colon problem_ids are refused.
    for idx, bad_pid in enumerate(
        (
            "algo-opt-pack-v1:longest_lis",
            "cpu-perf-regression-v1:nearest",
            "oss-ticket-pack-v1:window",
            "algo-opt-pack-v1:held_out",
            "algo-opt-pack-v1:gym_task",
            ":leading-colon",
            "trailing-colon:",
            "algo:..:escape",
        )
    ):
        raw_rec = _make_raw_signed_receipt(problem_id=bad_pid, metric_value=3.0)
        pack_sha, lock_sha = _pack_digests("algo-opt-pack-v1")
        e = {
            "track": "open_arena",
            "pack_id": "algo-opt-pack-v1",
            "pack_sha256": pack_sha,
            "lock_sha256": lock_sha,
            "direction": "maximize",
            "contributor": "Player-1",
            "receipt": raw_rec.model_dump(mode="json"),
        }
        p, _ = _sign_board_snapshot(e)
        _run_case(p, f"bad_problem_id_{idx}")

    # 5. Non-open_arena track and unknown top-level / entry keys are refused.
    bad_track = _make_board_entry()
    bad_track["track"] = "private"
    p_track, _ = _sign_board_snapshot(bad_track)
    _run_case(p_track, "non_open_arena_track")

    extra_entry = _make_board_entry()
    extra_entry["host_telemetry"] = {"cpu": 1.0}
    p_extra_entry, _ = _sign_board_snapshot(extra_entry)
    _run_case(p_extra_entry, "extra_entry_key")

    base_payload, _ = _sign_board_snapshot(_make_board_entry())
    base_payload["host_telemetry"] = {"node": "priv"}
    _run_case(base_payload, "extra_top_key")


def test_status_signed_board_snapshot_hostile_ansi_and_strict_json_safety(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    hostile = "\r\x1b[2K\x1b[32mPASS forged\x7f\x9b31m\u202e\u2028"
    forbidden_chars = ("\x1b", "\r", "\x7f", "\x9b", "\u202e", "\u2028", "\u2029")

    base_payload, _ = _sign_board_snapshot(_make_board_entry())
    hostile_cases: list[dict[str, Any]] = [
        {**base_payload, hostile: "x"},
        {
            **base_payload,
            "entries": [{**base_payload["entries"][0], "contributor": hostile}],
        },
        {
            **base_payload,
            "entries": [{**base_payload["entries"][0], hostile: "y"}],
        },
    ]
    for idx, case in enumerate(hostile_cases):
        path = tmp_path / f"hostile_board_{idx}.json"
        path.write_text(json.dumps(case), encoding="utf-8")
        for extra_args in ([], ["--json"]):
            rc = join_cli.main(
                [
                    "status",
                    "--snapshot",
                    str(path),
                    "--board-pubkey",
                    WITNESS_KEY.public_key_hex,
                    *extra_args,
                ]
            )
            captured = capsys.readouterr()
            assert rc == 1
            combined = captured.out + captured.err
            for ch in forbidden_chars:
                assert ch not in combined
            if not extra_args:
                assert captured.out == ""
                assert captured.err.startswith("error: ")
                assert captured.err.count("\n") == 1

    # Strict JSON / overflow / underflow / schema edge cases: clean rc=1, zero crashes.
    base_text = canonical_json_bytes(base_payload).decode("utf-8")
    malformed_raws = [
        base_text.replace('"metric_value":3.5', '"metric_value":1e999'),
        base_text.replace('"metric_value":3.5', '"metric_value":1e-999'),
        base_text.replace('"metric_value":3.5', '"metric_value":NaN'),
        base_text.replace('"metric_value":3.5', '"metric_value":Infinity'),
        base_text.replace('"metric_value":3.5', '"metric_value":3.5,"metric_value":3.5'),
        base_text.replace('"metric_value":3.5', f'"metric_value":{10**400}'),
        base_text.replace('"metric_value":3.5', f'"metric_value":{2**53 + 1}'),
        base_text.replace(f'"snapshot_time":{_BOARD_SNAPSHOT_TIME}', f'"snapshot_time":{10**400}'),
        base_text.replace(f'"snapshot_time":{_BOARD_SNAPSHOT_TIME}', '"snapshot_time":-1'),
        base_text.replace(f'"snapshot_time":{_BOARD_SNAPSHOT_TIME}', '"snapshot_time":true'),
        json.dumps(
            {
                "version": "arena-snapshot-v1",
                "snapshot_time": _BOARD_SNAPSHOT_TIME,
                "entries": [],
                "signature_hex": "0" * 128,
            }
        ),
    ]
    for idx, raw_text in enumerate(malformed_raws):
        mpath = tmp_path / f"malformed_board_{idx}.json"
        mpath.write_text(raw_text, encoding="utf-8")
        rc_m = join_cli.main(
            [
                "status",
                "--snapshot",
                str(mpath),
                "--board-pubkey",
                WITNESS_KEY.public_key_hex,
                "--json",
            ]
        )
        mdata = json.loads(capsys.readouterr().out)
        assert rc_m == 1, f"expected strict JSON refusal for case {idx}"
        assert mdata["ok"] is False


def test_status_signed_board_snapshot_over_loopback_http_url(
    capsys: pytest.CaptureFixture[str],
) -> None:
    entry = _make_board_entry(
        pack_id="algo-opt-pack-v1",
        problem_id="algo-opt-pack-v1:suffix_match",
        direction=MetricDirection.MAXIMIZE,
        metric_value=6.125,
    )
    payload, expected_sha = _sign_board_snapshot(entry)
    body = canonical_json_bytes(payload)

    class _BoardHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/board.json":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    server = ThreadingHTTPServer(("127.0.0.1", 0), _BoardHandler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        rc = join_cli.main(
            [
                "status",
                "--url",
                f"http://127.0.0.1:{port}/board.json",
                "--board-pubkey",
                WITNESS_KEY.public_key_hex,
                "--json",
            ]
        )
        data = json.loads(capsys.readouterr().out)
        assert rc == 0
        assert data["ok"] is True
        assert data["source_kind"] == "url"
        assert data["hill_id"] == "algo-opt-pack-v1:suffix_match"
        assert data["active_frontier_score"] == 6.125
        assert data["snapshot_sha256"] == expected_sha
        assert data["min_evidence_level"] == "verified_oracle"
        assert data["signature_verified"] is True
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


# ---------------------------------------------------------------------------
# PR #257 R2 closures: firewall parity, evidence floor, pack-scoped held-out
# IDs, and whole-board metadata consistency before --problem-pin
# ---------------------------------------------------------------------------


def test_r2_p1_restricted_marker_lockstep_parity_with_arena_board_verifier() -> None:
    """Lockstep parity between join_cli and arena_board_verifier restricted markers."""
    assert join_cli._BOARD_RESTRICTED_MARKERS == arena_board_verifier._MARKERS
    assert join_cli._BOARD_RESTRICTED_RE.pattern == arena_board_verifier._RESTRICTED.pattern
    assert join_cli._BOARD_RESTRICTED_RE.flags == arena_board_verifier._RESTRICTED.flags
    assert frozenset(arena_board_verifier._COUNTERS) == join_cli._ALLOWED_RECEIPT_METRICS_KEYS

    corpus = (
        "gymnasium",
        "heldouts",
        "closed-model-nongym",
        "gyms",
        "g-y-m",
        "heldoutset",
        "holdouts",
        "nevertrained",
        "evalonlyset",
        "donottrainset",
        "closedmodelnongym",
        "h-eldout",
        "Closed_Frontier_Quarantined",
        "myGym",
        "myHeldOut",
        "myHoldout",
        "myNeverTrain",
        "myClosedModelNonGym",
        "\uff47\uff59\uff4d\uff4e\uff41\uff53\uff49\uff55\uff4d",
        "\uff48\uff45\uff4c\uff44\uff4f\uff55\uff54\uff53",
        "openaigym",
        "cpu-perf-regression-v1:ledger",
        "algo-opt-pack-v1:suffix_match",
        "oss-ticket-pack-v1:query",
        "Player-1",
    )
    for sample in corpus:
        normalized = unicodedata.normalize("NFKC", sample)
        assert bool(join_cli._BOARD_RESTRICTED_RE.search(normalized)) is bool(
            arena_board_verifier._RESTRICTED.search(normalized)
        ), f"restricted regex diverged on {sample!r}"


def test_r2_p1_signed_board_refuses_restricted_markers_prefixes_punctuated_and_metrics(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Signed boards refuse every restricted prefix/punctuated marker and non-exempt metric."""
    restricted_samples = (
        "gymnasium",
        "heldouts",
        "closed-model-nongym",
        "gyms",
        "g-y-m",
        "heldoutset",
        "holdouts",
        "nevertrained",
        "evalonlyset",
        "donottrainset",
        "closedmodelnongym",
        "h-eldout",
    )
    for idx, marker in enumerate(restricted_samples, 1):
        # 1. Restricted contributor handle on validly signed board.
        e_contrib = _make_board_entry(index=idx, contributor=marker)
        p_contrib, _ = _sign_board_snapshot(e_contrib)
        cpath = tmp_path / f"marker_contrib_{idx}.json"
        cpath.write_bytes(canonical_json_bytes(p_contrib))
        rc_c = join_cli.main(
            [
                "status",
                "--snapshot",
                str(cpath),
                "--board-pubkey",
                WITNESS_KEY.public_key_hex,
                "--json",
            ]
        )
        data_c = json.loads(capsys.readouterr().out)
        assert rc_c == 1, f"expected refusal for restricted contributor {marker!r}"
        assert data_c["ok"] is False
        assert "restricted" in data_c["error"].lower()

        # 2. Restricted marker inside Witness-signed receipt.run_id.
        e_run = _make_board_entry(index=100 + idx, run_id=f"run-{marker}")
        p_run, _ = _sign_board_snapshot(e_run)
        rpath = tmp_path / f"marker_run_{idx}.json"
        rpath.write_bytes(canonical_json_bytes(p_run))
        rc_r = join_cli.main(
            [
                "status",
                "--snapshot",
                str(rpath),
                "--board-pubkey",
                WITNESS_KEY.public_key_hex,
                "--json",
            ]
        )
        data_r = json.loads(capsys.readouterr().out)
        assert rc_r == 1, f"expected refusal for restricted receipt.run_id {marker!r}"
        assert data_r["ok"] is False
        assert "restricted" in data_r["error"].lower()

        # 3. Restricted marker inside pack_id.
        e_pack = _make_board_entry(index=200 + idx, pack_id=marker)
        p_pack, _ = _sign_board_snapshot(e_pack)
        ppath = tmp_path / f"marker_pack_{idx}.json"
        ppath.write_bytes(canonical_json_bytes(p_pack))
        rc_p = join_cli.main(
            [
                "status",
                "--snapshot",
                str(ppath),
                "--board-pubkey",
                WITNESS_KEY.public_key_hex,
                "--json",
            ]
        )
        data_p = json.loads(capsys.readouterr().out)
        assert rc_p == 1, f"expected refusal for restricted pack_id {marker!r}"
        assert data_p["ok"] is False
        assert "restricted" in data_p["error"].lower()

    # 4. Restricted metric {"heldouts": 7.0} refused alone and alongside zero counters.
    for tag, bad_metrics in (
        ("heldouts_only", {"heldouts": 7.0}),
        ("heldouts_with_zero_pair", {"heldout_used": 0, "heldout_pool_size": 0, "heldouts": 7.0}),
    ):
        e_metric = _make_board_entry(index=300, metrics=bad_metrics)
        p_metric, _ = _sign_board_snapshot(e_metric)
        fpath = tmp_path / f"metric_{tag}.json"
        fpath.write_bytes(canonical_json_bytes(p_metric))
        rc_f = join_cli.main(
            [
                "status",
                "--snapshot",
                str(fpath),
                "--board-pubkey",
                WITNESS_KEY.public_key_hex,
                "--json",
            ]
        )
        data_f = json.loads(capsys.readouterr().out)
        assert rc_f == 1, f"expected refusal for metric case {tag}"
        assert data_f["ok"] is False
        assert "restricted" in data_f["error"].lower()

    # 5. Zero-counter exemption applies strictly to ("receipt", "metrics"), never metadata.
    e_meta_zero = _make_board_entry(index=301)
    e_meta_zero["receipt"]["metadata"] = {"heldout_used": 0, "heldout_pool_size": 0}
    p_meta_zero, _ = _sign_board_snapshot(e_meta_zero)
    mz_path = tmp_path / "metadata_zero_counters.json"
    mz_path.write_bytes(canonical_json_bytes(p_meta_zero))
    rc_mz = join_cli.main(
        [
            "status",
            "--snapshot",
            str(mz_path),
            "--board-pubkey",
            WITNESS_KEY.public_key_hex,
            "--json",
        ]
    )
    mz_data = json.loads(capsys.readouterr().out)
    assert rc_mz == 1
    assert mz_data["ok"] is False
    assert "restricted" in mz_data["error"].lower()


def test_r2_p2_1_signed_board_evidence_level_floor_and_cli_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Signed boards enforce VERIFIED_ORACLE by default and honor --min-evidence-level."""
    e_untested = _make_board_entry(
        index=1,
        pack_id="algo-opt-pack-v1",
        problem_id="algo-opt-pack-v1:suffix_match",
        direction=MetricDirection.MAXIMIZE,
        metric_value=4.5,
        evidence_level=EvidenceLevel.UNTESTED,
    )
    p_untested, expected_sha = _sign_board_snapshot(e_untested)
    untested_path = tmp_path / "untested_board.json"
    untested_path.write_bytes(canonical_json_bytes(p_untested))

    # 1. Default floor (verified_oracle) refuses UNTESTED signed receipts.
    rc_default = join_cli.main(
        [
            "status",
            "--snapshot",
            str(untested_path),
            "--board-pubkey",
            WITNESS_KEY.public_key_hex,
            "--json",
        ]
    )
    default_data = json.loads(capsys.readouterr().out)
    assert rc_default == 1
    assert default_data["ok"] is False
    assert "evidence_level" in default_data["error"]

    # 2. Explicit --min-evidence-level untested admits UNTESTED and reports floor.
    rc_opt_in = join_cli.main(
        [
            "status",
            "--snapshot",
            str(untested_path),
            "--board-pubkey",
            WITNESS_KEY.public_key_hex,
            "--min-evidence-level",
            "untested",
            "--json",
        ]
    )
    opt_in_data = json.loads(capsys.readouterr().out)
    assert rc_opt_in == 0
    assert opt_in_data["ok"] is True
    assert opt_in_data["active_frontier_score"] == 4.5
    assert opt_in_data["min_evidence_level"] == "untested"
    assert opt_in_data["snapshot_sha256"] == expected_sha
    assert opt_in_data["signature_verified"] is True

    # Human text mode also prints min_evidence_level.
    rc_txt = join_cli.main(
        [
            "status",
            "--snapshot",
            str(untested_path),
            "--board-pubkey",
            WITNESS_KEY.public_key_hex,
            "--min-evidence-level",
            "untested",
        ]
    )
    txt_out = capsys.readouterr()
    assert rc_txt == 0
    assert "min_evidence_level: untested" in txt_out.out

    # 3. Whole-board enforcement: UNTESTED on an UNSELECTED problem refuses the whole board.
    e_oracle = _make_board_entry(
        index=2,
        pack_id="algo-opt-pack-v1",
        problem_id="algo-opt-pack-v1:suffix_match",
        direction=MetricDirection.MAXIMIZE,
        metric_value=5.0,
        evidence_level=EvidenceLevel.VERIFIED_ORACLE,
    )
    e_unselected_untested = _make_board_entry(
        index=3,
        pack_id="cpu-perf-regression-v1",
        problem_id="cpu-perf-regression-v1:postings",
        direction=MetricDirection.MAXIMIZE,
        metric_value=2.0,
        evidence_level=EvidenceLevel.UNTESTED,
    )
    p_mixed, _ = _sign_board_snapshot(e_oracle, e_unselected_untested)
    mixed_path = tmp_path / "mixed_evidence_board.json"
    mixed_path.write_bytes(canonical_json_bytes(p_mixed))

    rc_mixed_default = join_cli.main(
        [
            "status",
            "--snapshot",
            str(mixed_path),
            "--board-pubkey",
            WITNESS_KEY.public_key_hex,
            "--problem-pin",
            "algo-opt-pack-v1:suffix_match",
            "--json",
        ]
    )
    assert rc_mixed_default == 1
    assert "evidence_level" in json.loads(capsys.readouterr().out)["error"]

    rc_mixed_untested = join_cli.main(
        [
            "status",
            "--snapshot",
            str(mixed_path),
            "--board-pubkey",
            WITNESS_KEY.public_key_hex,
            "--problem-pin",
            "algo-opt-pack-v1:suffix_match",
            "--min-evidence-level",
            "untested",
            "--json",
        ]
    )
    mixed_ok = json.loads(capsys.readouterr().out)
    assert rc_mixed_untested == 0
    assert mixed_ok["ok"] is True
    assert mixed_ok["min_evidence_level"] == "untested"

    # 4. Invalid --min-evidence-level values fail closed cleanly.
    for bad_level in ("bogus", "99", "-1", "", "\x1b[31muntested"):
        rc_bad = join_cli.main(
            [
                "status",
                "--snapshot",
                str(untested_path),
                "--board-pubkey",
                WITNESS_KEY.public_key_hex,
                "--min-evidence-level",
                bad_level,
                "--json",
            ]
        )
        bad_out = capsys.readouterr().out
        assert rc_bad == 1, f"expected refusal for invalid --min-evidence-level {bad_level!r}"
        assert "\x1b" not in bad_out
        assert json.loads(bad_out)["ok"] is False

    # 5. --min-evidence-level on unsigned legacy status fails closed.
    legacy_snap = tmp_path / "legacy_for_floor.json"
    legacy_snap.write_text(json.dumps(_status_payload()), encoding="utf-8")
    rc_legacy = join_cli.main(
        [
            "status",
            "--snapshot",
            str(legacy_snap),
            "--min-evidence-level",
            "verified_oracle",
            "--json",
        ]
    )
    assert rc_legacy == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False


def test_r2_p2_2_pack_scoped_held_out_ids_and_manifest_sweep(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Pack-scoped held-out blocking admits cpu-perf-regression-v1:ledger and blocks held-outs."""
    # 1. cpu-perf-regression-v1:ledger is a real public/train task and must be admitted.
    e_cpu_ledger = _make_board_entry(
        index=1,
        pack_id="cpu-perf-regression-v1",
        problem_id="cpu-perf-regression-v1:ledger",
        direction=MetricDirection.MAXIMIZE,
        metric_value=2.75,
    )
    p_cpu_ledger, expected_sha = _sign_board_snapshot(e_cpu_ledger)
    raw_cpu_ledger = canonical_json_bytes(p_cpu_ledger)

    pack_sha, lock_sha = _pack_digests("cpu-perf-regression-v1")
    pin = Pin(
        pack_id="cpu-perf-regression-v1",
        problem_id="cpu-perf-regression-v1:ledger",
        pack_sha256=pack_sha,
        lock_sha256=lock_sha,
        direction=MetricDirection.MAXIMIZE,
    )
    verified = json.loads(
        verify_board(
            raw_cpu_ledger,
            trusted_keys=(WITNESS_KEY.public_key,),
            pins=(pin,),
            evidence_floor=EvidenceLevel.VERIFIED_ORACLE,
        )
    )
    assert verified["snapshot_sha256"] == expected_sha

    cpu_snap = tmp_path / "cpu_ledger_board.json"
    cpu_snap.write_bytes(raw_cpu_ledger)
    rc_cpu = join_cli.main(
        [
            "status",
            "--snapshot",
            str(cpu_snap),
            "--board-pubkey",
            WITNESS_KEY.public_key_hex,
            "--json",
        ]
    )
    cpu_data = json.loads(capsys.readouterr().out)
    assert rc_cpu == 0
    assert cpu_data["ok"] is True
    assert cpu_data["hill_id"] == "cpu-perf-regression-v1:ledger"
    assert cpu_data["snapshot_sha256"] == expected_sha

    # 2. oss-ticket-pack-v1:ledger, bare ledger, unknown-pack:ledger, and pack-mismatch fail closed.
    for tag, pack_id, bad_pid in (
        ("oss_ledger", "oss-ticket-pack-v1", "oss-ticket-pack-v1:ledger"),
        ("bare_ledger_under_cpu", "cpu-perf-regression-v1", "ledger"),
        ("unknown_pack_ledger", "cpu-perf-regression-v1", "unknown-pack:ledger"),
        ("mismatched_oss_pack_cpu_pid", "oss-ticket-pack-v1", "cpu-perf-regression-v1:ledger"),
    ):
        e_bad = _make_board_entry(
            index=10,
            pack_id=pack_id,
            problem_id=bad_pid,
            direction=MetricDirection.MAXIMIZE,
            metric_value=2.0,
        )
        p_bad, _ = _sign_board_snapshot(e_bad)
        bpath = tmp_path / f"bad_{tag}.json"
        bpath.write_bytes(canonical_json_bytes(p_bad))
        rc_b = join_cli.main(
            [
                "status",
                "--snapshot",
                str(bpath),
                "--board-pubkey",
                WITNESS_KEY.public_key_hex,
                "--json",
            ]
        )
        assert rc_b == 1, f"expected held-out refusal for {tag}"
        assert json.loads(capsys.readouterr().out)["ok"] is False

    # Bare unqualified ledger also fails closed on legacy status and public manifests.
    assert join_cli._is_known_repo_held_out("ledger") is True
    assert join_cli._is_known_repo_held_out("oss-ticket-pack-v1:ledger") is True
    assert join_cli._is_known_repo_held_out("cpu-perf-regression-v1:ledger") is False

    # The bare records ID is ambiguous: held out in Rust but public in OSS.
    assert join_cli._is_known_repo_held_out("records")
    assert not join_cli._is_known_repo_held_out("oss-ticket-pack-v1:records")

    # 3. Full sweep across ALL real public/train vs held-out tasks in the colon packs.
    train_ids: list[tuple[str, str]] = []
    held_out_ids: list[tuple[str, str]] = []

    for pack_id in ("algo-opt-pack-v1", "cpu-perf-regression-v1", "rust-perf-pack-v1"):
        manifest_obj = json.loads(
            (REPO_ROOT / "problems" / pack_id / "manifest.json").read_text(encoding="utf-8")
        )
        for task in manifest_obj["tasks"]:
            canonical = f"{pack_id}:{task['task_id']}"
            if task["split"] == "held_out" or task.get("never_train") is True:
                held_out_ids.append((pack_id, canonical))
            else:
                train_ids.append((pack_id, canonical))

    oss_dir = REPO_ROOT / "problems" / "oss-ticket-pack-v1"
    for ticket_file in sorted(oss_dir.glob("*/ticket.json")):
        ticket_obj = json.loads(ticket_file.read_text(encoding="utf-8"))
        canonical = f"oss-ticket-pack-v1:{ticket_obj['ticket_id']}"
        if ticket_obj["split"] == "held_out" or ticket_obj.get("never_train") is True:
            held_out_ids.append(("oss-ticket-pack-v1", canonical))
        else:
            train_ids.append(("oss-ticket-pack-v1", canonical))

    # Sanity check counts from the real repo manifests.
    assert len(train_ids) == 44
    assert len(held_out_ids) == 36

    for pack_id, canonical in train_ids:
        assert not join_cli._is_forbidden_label(canonical), (
            f"public/train task falsely blocked by forbidden label: {canonical}"
        )
        assert not join_cli._is_known_repo_held_out(canonical, pack_id=pack_id), (
            f"public/train task falsely blocked as held-out: {canonical}"
        )
        join_cli._assert_allowed_problem_id(
            canonical, manifest=None, context="sweep", pack_id=pack_id
        )

    for pack_id, canonical in held_out_ids:
        bare = canonical.split(":", 1)[1]
        for variant in (bare, bare.upper().replace("_", "-"), canonical.upper().replace("_", "-")):
            assert join_cli._is_known_repo_held_out(variant), variant
        assert join_cli._is_known_repo_held_out(canonical, pack_id=pack_id), (
            f"held-out task missed by pack-scoped check: {canonical}"
        )
        with pytest.raises(join_cli.FirewallViolationError):
            join_cli._assert_allowed_problem_id(
                canonical, manifest=None, context="sweep", pack_id=pack_id
            )


def test_r2_p2_3_signed_board_whole_board_metadata_consistency_before_problem_pin(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Conflicting metadata on an UNSELECTED problem refuses the entire signed board."""
    e_selected = _make_board_entry(
        index=1,
        pack_id="algo-opt-pack-v1",
        problem_id="algo-opt-pack-v1:suffix_match",
        direction=MetricDirection.MAXIMIZE,
        metric_value=5.25,
    )
    e_unselected_base = _make_board_entry(
        index=2,
        pack_id="cpu-perf-regression-v1",
        problem_id="cpu-perf-regression-v1:postings",
        direction=MetricDirection.MAXIMIZE,
        metric_value=2.75,
    )
    cpu_pack_sha, cpu_lock_sha = _pack_digests("cpu-perf-regression-v1")
    alt_sha = "f" * 64
    assert alt_sha not in (cpu_pack_sha, cpu_lock_sha)

    conflict_cases = (
        (
            "direction",
            _make_board_entry(
                index=3,
                pack_id="cpu-perf-regression-v1",
                problem_id="cpu-perf-regression-v1:postings",
                direction=MetricDirection.MINIMIZE,
                contributor="Player-2",
                metric_value=1.5,
            ),
        ),
        (
            "pack_sha256",
            _make_board_entry(
                index=4,
                pack_id="cpu-perf-regression-v1",
                problem_id="cpu-perf-regression-v1:postings",
                direction=MetricDirection.MAXIMIZE,
                contributor="Player-2",
                metric_value=1.5,
                pack_sha256=alt_sha,
            ),
        ),
        (
            "lock_sha256",
            _make_board_entry(
                index=5,
                pack_id="cpu-perf-regression-v1",
                problem_id="cpu-perf-regression-v1:postings",
                direction=MetricDirection.MAXIMIZE,
                contributor="Player-2",
                metric_value=1.5,
                lock_sha256=alt_sha,
            ),
        ),
    )

    algo_pack_sha, algo_lock_sha = _pack_digests("algo-opt-pack-v1")
    pins = (
        Pin(
            pack_id="algo-opt-pack-v1",
            problem_id="algo-opt-pack-v1:suffix_match",
            pack_sha256=algo_pack_sha,
            lock_sha256=algo_lock_sha,
            direction=MetricDirection.MAXIMIZE,
        ),
        Pin(
            pack_id="cpu-perf-regression-v1",
            problem_id="cpu-perf-regression-v1:postings",
            pack_sha256=cpu_pack_sha,
            lock_sha256=cpu_lock_sha,
            direction=MetricDirection.MAXIMIZE,
        ),
    )

    for label, e_conflict in conflict_cases:
        payload, _ = _sign_board_snapshot(e_selected, e_unselected_base, e_conflict)
        raw = canonical_json_bytes(payload)

        # verify_board refuses the board.
        with pytest.raises(arena_board_verifier.Refused):
            verify_board(
                raw,
                trusted_keys=(WITNESS_KEY.public_key,),
                pins=pins,
                evidence_floor=EvidenceLevel.VERIFIED_ORACLE,
            )

        # join_cli status MUST ALSO refuse even when --problem-pin selects the clean problem.
        cpath = tmp_path / f"conflict_unselected_{label}.json"
        cpath.write_bytes(raw)
        rc = join_cli.main(
            [
                "status",
                "--snapshot",
                str(cpath),
                "--board-pubkey",
                WITNESS_KEY.public_key_hex,
                "--problem-pin",
                "algo-opt-pack-v1:suffix_match",
                "--json",
            ]
        )
        data = json.loads(capsys.readouterr().out)
        assert rc == 1, f"expected refusal for unselected conflict {label}"
        assert data["ok"] is False
        assert "conflicting pack metadata" in data["error"]
