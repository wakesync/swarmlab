"""Offline MC-10 wire, privacy and interoperability checks."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import traceback
from pathlib import Path
from typing import Any

import pytest

from swarmlab.contracts import ed25519
from swarmlab.contracts.public_receipt import (
    MAX_PUBLIC_RECEIPT_BYTES,
    PinnedKeyring,
    PinnedPublicKey,
    PublicWitnessReceipt,
    canonical_public_receipt_bytes,
    project_from_witness_fields,
    public_receipt_signing_bytes,
    sign_public_witness_receipt,
    verify_public_witness_receipt,
)

# RFC 8032 section 7.1, vector 1. Never use this public fixture seed in production.
SEED = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
PIN = PinnedPublicKey(
    key_id="witness-01",
    public_key_hex="d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
    status="active",
)
RING = PinnedKeyring(keys=(PIN,))
IDS = dict(
    node_alias="node-03",
    fact_id="fp2-indexer-node-03",
    attempt_public_id="60f7f2e0b526",
    key_id=PIN.key_id,
)
FACTS: dict[str, Any] = dict(
    base_sha="a" * 40,
    patch_sha256="b" * 64,
    verify_cmd_sha256="c" * 64,
    witness_outcome="pass",
    exit_code=0,
    timed_out=False,
    issued_at="2026-12-30T12:00:00Z",
    request_nonce="rerun-01",
    security_acceptance=True,
    firecracker_rc=0,
    network_mode="none",
    rootfs_read_only=True,
    guest_uid=1000,
    network_interfaces=0,
    daemon_id="daemon-private",
    node="private.example",
)


@pytest.fixture(scope="module")
def receipt() -> PublicWitnessReceipt:
    body = project_from_witness_fields(FACTS, **IDS)
    return sign_public_witness_receipt(body, seed=SEED, key_id=PIN.key_id)


def test_golden(receipt: PublicWitnessReceipt) -> None:
    raw = canonical_public_receipt_bytes(receipt)
    assert (
        hashlib.sha256(raw).hexdigest()
        == "2741779ffcac886029abae45b5031dbb569488558c65561f1688200c9f4751bf"
    )
    assert b"private" not in raw and b"daemon" not in raw
    assert json.loads(raw)["schema"] == "swarmlab.public_receipt.v1"
    assert (
        hashlib.sha256(public_receipt_signing_bytes(receipt)).hexdigest()
        == "bedff8532778f984b2204571a79640fff0e9352d565173ba785e84c5f1a969c9"
    )
    assert receipt.signature_hex == (
        "ea3fe7198d4429c3d5395fe1df19eeb9a8722a98dc33edd87cb27f41ecbdae60"
        "06ea3a738e8335b20504bf0e0b99f535f267bec970c708726ef3515d998c1e0b"
    )
    for wire in (raw, receipt, receipt.model_dump_json(indent=2)):
        result = verify_public_witness_receipt(
            wire, RING, require_pass=True, expected_request_nonce="rerun-01"
        )
        assert result.key_pinned and result.browser_verifiable and result.checked_by == "publisher"
    with pytest.raises(ValueError, match="nonce"):
        verify_public_witness_receipt(raw, RING, expected_request_nonce="rerun-02")


@pytest.mark.parametrize(
    ("name", "value"),
    dict(
        node_alias="node-02",
        attempt_public_id="60f7f2e0b527",
        fact_id="fp2-indexer-node-02",
        base_sha="b" + "a" * 39,
        patch_sha256="c" + "b" * 63,
        verify_cmd_sha256="b" + "c" * 63,
        outcome="fail",
        issued_at="2026-12-30T12:00:01Z",
        request_nonce="rerun-02",
        dvr_manifest_sha256="d" * 64,
        key_id="witness-02",
    ).items(),
)
def test_binding(receipt: PublicWitnessReceipt, name: str, value: str) -> None:
    ring = (
        PinnedKeyring(keys=(PIN.model_copy(update={"key_id": "witness-02"}),))
        if name == "key_id"
        else RING
    )
    with pytest.raises(ValueError, match="signature"):
        verify_public_witness_receipt(receipt.model_copy(update={name: value}), ring)


def test_policy(receipt: PublicWitnessReceipt) -> None:
    fields = receipt.model_dump(exclude={"signature_hex"})
    fields["sealed_sandbox"] = False
    with pytest.raises(ValueError):
        sign_public_witness_receipt(fields, seed=SEED, key_id=PIN.key_id)
    with pytest.raises(ValueError):
        verify_public_witness_receipt(receipt.model_copy(update=fields), RING, require_sealed=False)
    fields["outcome"] = "fail"
    failed = sign_public_witness_receipt(fields, seed=SEED, key_id=PIN.key_id)
    verify_public_witness_receipt(failed, RING, require_sealed=False)
    with pytest.raises(ValueError, match="signature"):
        verify_public_witness_receipt(failed.model_copy(update={"sealed_sandbox": True}), RING)
    with pytest.raises(ValueError, match="policy"):
        verify_public_witness_receipt(failed, RING)
    with pytest.raises(ValueError, match="policy"):
        verify_public_witness_receipt(failed, RING, require_pass=True, require_sealed=False)


def test_pins(receipt: PublicWitnessReceipt) -> None:
    wrong = PIN.model_copy(update={"public_key_hex": ed25519.public_key_from_seed(bytes(32)).hex()})
    alias = PIN.model_copy(update={"key_id": "other"})
    for pin in (wrong, alias, PIN.model_copy(update={"status": "revoked"})):
        with pytest.raises(ValueError):
            verify_public_witness_receipt(receipt, PinnedKeyring(keys=(pin,)))
    for pin in (wrong, alias, PIN):
        with pytest.raises(ValueError, match="duplicate"):
            PinnedKeyring(keys=(PIN, pin))
    for invalid in ("0" * 64, "a" * 63, "A" * 64, "f" * 64):
        with pytest.raises(ValueError):
            PinnedPublicKey(key_id="example", public_key_hex=invalid, status="active")


def test_json(receipt: PublicWitnessReceipt) -> None:
    raw = canonical_public_receipt_bytes(receipt)
    for wire in (
        b'{"outcome":"pass",' + raw[1:],
        b" " * MAX_PUBLIC_RECEIPT_BYTES + raw,
        b"\xff",
        b"[" * 1200,
        raw.replace(b'"schema"', b'"schema_id"'),
        raw.replace(b'"dvr_manifest_sha256":null,', b""),
    ):
        with pytest.raises(ValueError):
            verify_public_witness_receipt(wire, RING)
    for number in (b"NaN", b"Infinity", b"-Infinity", b"1e999"):
        with pytest.raises(ValueError):
            verify_public_witness_receipt(raw.replace(b"null", number), RING)


@pytest.mark.parametrize(
    ("name", "bad"),
    [
        ("node_alias", "node-00"),
        ("node_alias", "node-100"),
        ("issued_at", "2026-02-30T00:00:00Z"),
        ("issued_at", "2026-12-30T12:00:00"),
        ("request_nonce", ""),
        ("request_nonce", "a" * 129),
        ("sealed_sandbox", 1),
        ("signature_hex", "a" * 127),
        ("signature_hex", "A" * 128),
        ("signature_hex", "0" * 128),
        ("patch_sha256", "B" * 64),
        ("base_sha", "abc"),
        ("schema", "other"),
    ],
)
def test_invalid(receipt: PublicWitnessReceipt, name: str, bad: object) -> None:
    with pytest.raises(ValueError):
        verify_public_witness_receipt({**receipt.model_dump(), name: bad}, RING)


@pytest.mark.parametrize(
    ("name", "bad"),
    [
        ("security_acceptance", 1),
        ("firecracker_rc", 1),
        ("firecracker_rc", False),
        ("network_mode", "host"),
        ("rootfs_read_only", False),
        ("guest_uid", 0),
        ("guest_uid", True),
        ("network_interfaces", 1),
        ("network_interfaces", False),
    ],
)
def test_isolation(name: str, bad: object) -> None:
    for value in (bad, None):
        with pytest.raises(ValueError):
            project_from_witness_fields({**FACTS, name: value}, **IDS)


@pytest.mark.parametrize("name", ["witness_outcome", "exit_code", "timed_out"])
def test_missing_result(name: str) -> None:
    fields = {**FACTS, "outcome": "pass"}
    del fields[name]
    with pytest.raises(ValueError, match="Witness result"):
        project_from_witness_fields(fields, **IDS)


@pytest.mark.parametrize(
    "change",
    [
        {"exit_code": 1},
        {"exit_code": False},
        {"exit_code": 0.0},
        {"timed_out": True},
        {"timed_out": 0},
        {"witness_outcome": b"pass"},
        {"witness_outcome": "timeout"},
        {"witness_outcome": "hostile_rejected_v1"},
        {"witness_outcome": "unknown"},
        {"hostile_parent_nonce": "parent"},
        {"hostile_parent_nonce": ""},
    ],
)
def test_invalid_result(change: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="Witness result"):
        project_from_witness_fields({**FACTS, **change}, **IDS)


@pytest.mark.parametrize("code", [0, 1])
def test_witness_failure_cannot_be_overridden(code: int) -> None:
    fields = dict(FACTS, witness_outcome="fail", exit_code=code, outcome="pass")
    assert project_from_witness_fields(fields, **IDS).outcome == "fail"


@pytest.mark.parametrize("name", ["daemon_id", "node", "run_id"])
def test_private_attempt_id(name: str) -> None:
    with pytest.raises(ValueError, match="private identifier"):
        project_from_witness_fields({**FACTS, name: IDS["attempt_public_id"]}, **IDS)


def test_nested_duplicate_rejected_before_schema_validation() -> None:
    with pytest.raises(ValueError, match=r"^invalid receipt JSON$"):
        verify_public_witness_receipt('{"nested":{"a":null,"a":true}}', RING)


@pytest.mark.parametrize("wire", [b"canary\xff", '{"canary":', "canary\ud800"])
def test_parse_error_privacy(wire: bytes | str) -> None:
    with pytest.raises(ValueError, match=r"^invalid receipt JSON$") as caught:
        verify_public_witness_receipt(wire, RING)
    exc = caught.value
    assert type(exc) is ValueError
    assert exc.__context__ is None and exc.__cause__ is None
    assert "canary" not in repr(exc) and not vars(exc)


def test_canaries(receipt: PublicWitnessReceipt, monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected(*args: object) -> None:
        pytest.fail("unsafe input reached Ed25519")

    monkeypatch.setattr(ed25519, "sign", unexpected)
    monkeypatch.setattr(ed25519, "verify", unexpected)
    for secret in (
        "192.0.2.42",
        "2001:db8::1",
        "robot-" + "swarm-3",
        "host.internal",
        "/" + "home/alice/private",
        "sk" + "-proj-canary123456",
        "daemon-abc123",
    ):
        for name in (*receipt.model_dump(), secret, "daemon_id"):
            fields = receipt.model_dump(exclude={"signature_hex"})
            fields[name] = secret
            with pytest.raises(ValueError) as signing:
                sign_public_witness_receipt(fields, seed=SEED, key_id=fields["key_id"])
            with pytest.raises(ValueError) as checking:
                verify_public_witness_receipt(
                    json.dumps({"signature_hex": receipt.signature_hex, **fields}), RING
                )
            for exc in (signing, checking):
                assert secret not in "".join(traceback.format_exception(exc.value))


def test_noble(receipt: PublicWitnessReceipt) -> None:
    # Parity for honestly generated signatures only: Python's cofactorless and
    # Noble's cofactored verification equations can differ on torsion inputs.
    configured = os.environ.get("SWARMLAB_NOBLE_ED25519_JS")
    modules = Path(__file__).resolve().parents[1] / ".smithers" / "node_modules"
    if not configured and not os.environ.get("CI") and not modules.exists():
        pytest.skip("Install Smithers dependencies or set SWARMLAB_NOBLE_ED25519_JS")
    module = Path(configured) if configured else modules / "@noble/curves/ed25519.js"
    module = module.resolve(strict=True)
    script = r"""
    import assert from 'node:assert/strict';
    import {readFileSync} from 'node:fs';
    const {ed25519} = await import(process.argv[1]);
    const {receipt, message, pin} = JSON.parse(readFileSync(0,'utf8'));
    const {signature_hex, ...body} = receipt;
    const canonical = JSON.stringify(body, Object.keys(body).sort());
    const bytes = new TextEncoder().encode('swarmlab.public_receipt.v1\n'+canonical);
    assert.equal(Buffer.from(bytes).toString('hex'), message);
    const check = () => ed25519.verify(Buffer.from(signature_hex,'hex'),bytes,Buffer.from(pin,'hex'),{zip215:false});
    assert(check());
    bytes[0] ^= 1;
    assert(!check());
    """
    subprocess.run(
        ["node", "--input-type=module", "-e", script, module.as_uri()],
        input=json.dumps(
            dict(
                receipt=receipt.model_dump(),
                message=public_receipt_signing_bytes(receipt).hex(),
                pin=PIN.public_key_hex,
            )
        ),
        text=True,
        check=True,
        timeout=15,
    )


def test_alias_binding_and_rotation(receipt: PublicWitnessReceipt) -> None:
    bound = PIN.model_copy(update={"node_alias": receipt.node_alias})
    other = PinnedPublicKey(
        key_id="other",
        public_key_hex=ed25519.public_key_from_seed(bytes(32)).hex(),
        status="active",
        node_alias=receipt.node_alias,
    )
    with pytest.raises(ValueError, match="duplicate active signer alias"):
        PinnedKeyring(keys=(bound, other))
    with pytest.raises(ValueError, match=r"^signer alias mismatch$"):
        verify_public_witness_receipt(receipt, PinnedKeyring(keys=(PIN, other)))
    ring = PinnedKeyring(keys=(bound, other.model_copy(update={"status": "revoked"})))
    assert verify_public_witness_receipt(receipt, ring).key_pinned
    wrong = bound.model_copy(update={"node_alias": "node-02"})
    with pytest.raises(ValueError, match=r"^signer alias mismatch$") as caught:
        verify_public_witness_receipt(receipt, PinnedKeyring(keys=(wrong,)))
    assert type(caught.value) is ValueError


def test_expected_nonce_privacy(receipt: PublicWitnessReceipt) -> None:
    canary = "refused-binding-canary"
    with pytest.raises(ValueError, match=r"^unexpected request nonce$") as caught:
        verify_public_witness_receipt(receipt, RING, expected_request_nonce=canary)
    assert canary not in repr(caught.value)
