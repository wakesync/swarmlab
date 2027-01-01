"""Synthetic signed exhibit and independently supplied public policy."""

import json
from pathlib import Path

import pytest

from swarmlab.contracts.public_receipt import canonical_public_receipt_bytes
from test_public_exhibit_receipt_wiring import OTHER_SEED, RING, _exhibit, _receipt, _write_bundle
from test_public_receipts_20261231 import verifier


@pytest.mark.parametrize(
    "case",
    [
        "valid",
        "wrong-key",
        "revoked",
        "missing-alias",
        "duplicate-policy",
        "bad-threshold",
        "alias",
        "threshold",
        "empty",
        "missing",
        "nonce",
        "duplicate",
        "extra",
        "noncanonical",
        "signature",
        "unsealed",
        "fact_id",
        "base_sha",
        "verify_cmd_sha256",
        "patch_sha256",
        "attempt_public_id",
        "dvr_manifest_sha256",
    ],
)
def test_v1(tmp_path: Path, case: str) -> None:
    first = _receipt(sealed_sandbox=False, outcome="fail") if case == "unsealed" else _receipt()
    second = _receipt(
        seed=OTHER_SEED,
        key_id="witness-02",
        node_alias="node-05",
        request_nonce="rerun-01" if case == "duplicate" else "rerun-02",
    )
    wires = [canonical_public_receipt_bytes(r) for r in (first, second)]
    if case == "noncanonical":
        wires[0] += b"\n"
    if case == "signature":
        wires[0] = wires[0].replace(first.signature_hex.encode(), b"0" * 128)
    if case == "missing":
        wires.pop()
    if case == "extra":
        wires.append(canonical_public_receipt_bytes(_receipt(request_nonce="rerun-03")))
    root = _write_bundle(tmp_path / "bundle", _exhibit("node-04", "node-05"), wires)
    keys = RING.model_dump(mode="json")
    keys["keys"][0]["node_alias"] = "node-06" if case == "alias" else "node-04"
    keys["keys"][1]["node_alias"] = "node-05"
    if case == "revoked":
        keys["keys"][0]["status"] = "revoked"
    if case == "missing-alias":
        keys["keys"][0].pop("node_alias")
    pins = tmp_path / "pins"
    pins.write_text(json.dumps(keys))
    policy = first.model_dump(
        include={
            "fact_id",
            "base_sha",
            "verify_cmd_sha256",
            "patch_sha256",
            "attempt_public_id",
            "dvr_manifest_sha256",
        }
    )
    if case in policy:
        policy[case] = "unexpected"
    requests = {"rerun-01": first.key_id, "rerun-02": second.key_id}
    if case == "wrong-key":
        requests = {"rerun-01": second.key_id, "rerun-02": first.key_id}
    if case == "nonce":
        requests["rerun-03"] = requests.pop("rerun-02")
    policy.update(
        requests={} if case == "empty" else requests,
        min_distinct_signers=3 if case == "threshold" else 2,
    )
    manifest = tmp_path / "expected"
    if case == "bad-threshold":
        policy["min_distinct_signers"] = True
    text = json.dumps(policy)
    if case == "duplicate-policy":
        text = text.replace("{", '{"fact_id":"other",', 1)
    manifest.write_text(text)
    argv = ["v1", "--root", str(root), "--pins", str(pins), "--manifest", str(manifest)]
    assert verifier.main(argv) == (0 if case == "valid" else 1)
