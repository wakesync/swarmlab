"""Offline unit tests for the read-only Phase 3 Arena Join CLI and Witness receipt verifier."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import threading
from collections.abc import Iterator
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from swarmlab.cluster import ed25519
from swarmlab.contracts import (
    Attempt,
    EvidenceLevel,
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
from swarmlab.mcp import join_cli
from witness_signing import sign_receipt

WITNESS_KEY = ed25519.keypair_from_seed(b"\x11" * 32)
OTHER_KEY = ed25519.keypair_from_seed(b"\x22" * 32)
PATCH_TEXT = "--- a/a.txt\n+++ b/a.txt\n@@ -1 +1 @@\n-old\n+new\n"
PATCH_SHA256 = hashlib.sha256(PATCH_TEXT.encode("utf-8")).hexdigest()
LOCK_SHA256 = "a" * 64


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
    hostile: tuple[str, ...] = ("false",),
    signed: bool = True,
) -> VerificationReceipt:
    problem = _make_problem(problem_id)
    attempt = _make_attempt(problem)
    level = (
        EvidenceLevel.VERIFIED_ORACLE
        if (verdict is Verdict.PASS and security_acceptance and hostile)
        else (EvidenceLevel.LIMITED if verdict is Verdict.PASS else EvidenceLevel.UNTESTED)
    )
    draft = VerificationReceipt(
        receipt_id="0" * 64,
        attempt_id=attempt.attempt_id,
        problem_id=problem.problem_id,
        verdict=verdict,
        metric_value=metric_value,
        metrics={"score": metric_value} if metric_value is not None else {},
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
        nonce="c" * 32,
        run_id="run-join-cli-1",
        hostile=hostile,
    )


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


def _compact_receipt_row(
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
        "sandbox_kind": "openswarm_firecracker",
        "patch_sha256": PATCH_SHA256,
        "signer_pubkey_hex": WITNESS_KEY.public_key_hex,
        "verified_at": "2026-12-24T12:05:00+00:00",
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
    valid_receipt = _make_signed_receipt()
    valid_receipt_dict = json.loads(valid_receipt.model_dump_json())

    status_bytes = json.dumps(_status_payload()).encode("utf-8")
    receipts_json_bytes = json.dumps(
        {
            "visibility": "public",
            "receipts": [
                valid_receipt_dict,
                _compact_receipt_row(
                    receipt_id="f" * 64, problem_id="arena-hill-beta", metric_value=0.8
                ),
            ],
        }
    ).encode("utf-8")
    receipts_jsonl_bytes = (
        json.dumps(valid_receipt_dict)
        + "\n"
        + json.dumps(_compact_receipt_row(receipt_id="9" * 64, metric_value=0.95))
        + "\n"
    ).encode("utf-8")
    poisoned_receipts_bytes = json.dumps(
        {
            "receipts": [
                _compact_receipt_row(receipt_id="d" * 64),
                _compact_receipt_row(receipt_id="e" * 64, held_out=True),
            ]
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
# verify-receipt: cryptographic + content-ID + isolation + pin verification
# ---------------------------------------------------------------------------


def test_verify_receipt_valid_signed_passes_text_and_json(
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
# status subcommand: local snapshot + loopback HTTP + firewall + JSON mode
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


def test_status_refuses_held_out_or_quarantined_payload(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    snap = tmp_path / "heldout_status.json"
    snap.write_text(json.dumps(_status_payload(split="held_out")), encoding="utf-8")

    rc = join_cli.main(["status", "--snapshot", str(snap), "--json"])
    data = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert data["ok"] is False
    assert "non-public split" in data["error"]


# ---------------------------------------------------------------------------
# receipts subcommand & strict Gym / held-out / quarantine firewall
# ---------------------------------------------------------------------------


def test_receipts_from_jsonl_and_http_with_filters_and_json_mode(
    tmp_path: Path,
    stub_arena_server: _StubServerHandle,
    capsys: pytest.CaptureFixture[str],
) -> None:
    signed = _make_signed_receipt()
    jsonl_path = tmp_path / "receipts.jsonl"
    jsonl_path.write_text(
        signed.model_dump_json()
        + "\n"
        + json.dumps(
            _compact_receipt_row(
                receipt_id="f" * 64, problem_id="arena-hill-beta", metric_value=0.8
            )
        )
        + "\n",
        encoding="utf-8",
    )

    rc = join_cli.main(
        ["receipts", "--snapshot", str(jsonl_path), "--problem-id", "arena-hill-alpha", "--json"]
    )
    data = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert data["ok"] is True
    assert data["count"] == 1
    assert data["total_verified"] == 1
    assert data["receipts"][0]["receipt_id"] == signed.receipt_id

    rc_http = join_cli.main(
        ["receipts", "--url", f"{stub_arena_server.base_url}/receipts", "--limit", "1"]
    )
    out_http = capsys.readouterr()
    assert rc_http == 0
    assert out_http.err == ""
    lines = [line for line in out_http.out.splitlines() if line.strip()]
    assert len(lines) == 1
    assert "arena-hill-alpha" in lines[0]

    rc_jsonl_http = join_cli.main(
        ["receipts", "--url", f"{stub_arena_server.base_url}/receipts.jsonl", "--json"]
    )
    data_jsonl = json.loads(capsys.readouterr().out)
    assert rc_jsonl_http == 0
    assert data_jsonl["count"] == 2


@pytest.mark.parametrize(
    "poison_fields",
    [
        {"held_out": True},
        {"never_train": True},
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
        {"metadata": {"never_train": True}},
        {"metadata": {"split": "held_out"}},
        {"problem_id": "gym:private-bench"},
    ],
)
def test_receipts_refuses_held_out_gym_non_public_and_quarantined_rows_fail_closed(
    tmp_path: Path,
    poison_fields: dict[str, object],
    capsys: pytest.CaptureFixture[str],
) -> None:
    good_row = _compact_receipt_row(receipt_id="1" * 64, problem_id="arena-hill-alpha")
    poison_row = _compact_receipt_row(receipt_id="2" * 64, problem_id="arena-hill-other")
    poison_row.update(poison_fields)
    snap = tmp_path / "mixed.jsonl"
    snap.write_text(
        json.dumps(good_row) + "\n" + json.dumps(poison_row) + "\n",
        encoding="utf-8",
    )

    # Even when filtering to the clean problem_id and --limit 1, the firewall must fail closed!
    rc = join_cli.main(
        [
            "receipts",
            "--snapshot",
            str(snap),
            "--problem-id",
            "arena-hill-alpha",
            "--limit",
            "1",
            "--json",
        ]
    )
    out = capsys.readouterr()
    data = json.loads(out.out)
    assert rc == 1
    assert data["ok"] is False
    assert "receipts" not in data


def test_receipts_refuses_poisoned_remote_endpoint_and_unaccepted_rows(
    tmp_path: Path,
    stub_arena_server: _StubServerHandle,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc_remote = join_cli.main(
        ["receipts", "--url", f"{stub_arena_server.base_url}/receipts-poisoned", "--json"]
    )
    assert rc_remote == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False

    unaccepted = tmp_path / "unaccepted.json"
    unaccepted.write_text(
        json.dumps([_compact_receipt_row(security_acceptance=False)]),
        encoding="utf-8",
    )
    rc_local = join_cli.main(["receipts", "--snapshot", str(unaccepted), "--json"])
    assert rc_local == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False


# ---------------------------------------------------------------------------
# Security controls: symlinks, unsafe URLs, redirects, oversized responses
# ---------------------------------------------------------------------------


def test_symlink_refusal_across_all_subcommands(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    real_status = real_dir / "status.json"
    real_status.write_text(json.dumps(_status_payload()), encoding="utf-8")
    real_receipts = real_dir / "receipts.json"
    real_receipts.write_text(json.dumps([_compact_receipt_row()]), encoding="utf-8")
    signed = _make_signed_receipt()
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

    assert join_cli.main(["receipts", "--snapshot", str(link_receipts)]) == 1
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


def test_http_refuses_oversized_responses_and_error_statuses(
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

    rc_err = join_cli.main(
        ["status", "--url", f"{stub_arena_server.base_url}/server-error", "--json"]
    )
    data_err = json.loads(capsys.readouterr().out)
    assert rc_err == 1
    assert data_err["ok"] is False
    assert "500" in data_err["error"]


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
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "swarmlab_join.py"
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
