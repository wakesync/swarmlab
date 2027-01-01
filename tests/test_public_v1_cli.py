"""Synthetic signed exhibit and independently supplied public policy."""

import json
import os
from pathlib import Path

import pytest

from swarmlab.contracts import ed25519
from swarmlab.contracts.public_receipt import (
    canonical_public_receipt_bytes,
    public_receipt_signing_bytes,
)
from swarmlab.dashboard import DvrSource, export_public_exhibit
from swarmlab.telemetry import flusher
from test_public_exhibit_receipt_wiring import (
    OTHER_SEED,
    RING,
    SEED,
    _exhibit,
    _receipt,
    _write_bundle,
)
from test_public_mission_export import _flush_dvr
from test_public_receipts_20261231 import verifier


@pytest.mark.parametrize(
    "case",
    [
        "valid",
        "failed",
        "unknown-key",
        "empty-directory",
        "stage-count",
        "private-bundle",
        "private-policy",
        "duplicate-pins",
        "extra-pins",
        "non-list-pins",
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
def test_v1(tmp_path: Path, case: str, capsys: pytest.CaptureFixture[str]) -> None:
    argv = _inputs(tmp_path, case)
    if case == "valid":
        assert verifier.main(argv) == 0
    else:
        _refused(argv, capsys)


def _refused(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    assert verifier.main(argv) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "FAILED: V1 receipt or policy rejected\n"


def _inputs(tmp_path: Path, case: str) -> list[str]:
    first = _receipt(
        sealed_sandbox=True,
        outcome="fail" if case == "failed" else "pass",
        key_id="witness-03" if case == "unknown-key" else "witness-01",
    )
    second = _receipt(
        seed=OTHER_SEED,
        key_id="witness-02",
        node_alias="node-05",
        request_nonce="rerun-01" if case == "duplicate" else "rerun-02",
    )
    wires = [canonical_public_receipt_bytes(r) for r in (first, second)]
    if case == "unsealed":
        # The normal signer rejects unsealed passes at schema validation. Sign the
        # wire directly so neither a failed outcome nor a bad signature explains refusal.
        unsealed = first.model_copy(update={"sealed_sandbox": False})
        fields = unsealed.model_dump(by_alias=True)
        fields["signature_hex"] = ed25519.sign(SEED, public_receipt_signing_bytes(unsealed)).hex()
        wires[0] = json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()
    if case == "noncanonical":
        wires[0] += b"\n"
    if case == "signature":
        wires[0] = wires[0].replace(first.signature_hex.encode(), b"0" * 128)
    if case == "missing":
        wires.pop()
    if case == "extra":
        wires.append(canonical_public_receipt_bytes(_receipt(request_nonce="rerun-03")))
    if case == "empty-directory":
        wires.clear()
    if case == "private-bundle":
        wires[0] = b'{"private-bundle-marker":true}'
    exhibit = _exhibit("node-04") if case == "stage-count" else _exhibit("node-04", "node-05")
    root = _write_bundle(tmp_path / "bundle", exhibit, wires)
    keys = RING.model_dump(mode="json")
    keys["keys"][0]["node_alias"] = "node-06" if case == "alias" else "node-04"
    keys["keys"][1]["node_alias"] = "node-05"
    if case == "revoked":
        keys["keys"][0]["status"] = "revoked"
    if case == "missing-alias":
        keys["keys"][0].pop("node_alias")
    pins = tmp_path / "pins"
    if case == "extra-pins":
        keys["private-pins-marker"] = True
    if case == "non-list-pins":
        keys["keys"] = "private-pins-marker"
    pins_text = json.dumps(keys)
    if case == "duplicate-pins":
        pins_text = pins_text.replace("{", '{"keys":[],', 1)
    pins.write_text(pins_text)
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
    if case == "private-policy":
        policy["fact_id"] = ["private-policy-marker"]
    text = json.dumps(policy)
    if case == "duplicate-policy":
        text = text.replace("{", '{"fact_id":"other",', 1)
    manifest.write_text(text)
    return ["v1", "--root", str(root), "--pins", str(pins), "--manifest", str(manifest)]


def test_mode_required() -> None:
    with pytest.raises(SystemExit) as exc:
        verifier.main([])
    assert exc.value.code == 2


@pytest.mark.parametrize("flag", ["--manifest", "--pins"])
@pytest.mark.parametrize("kind", ["inside", "linked-parent", "symlink", "oversized", "fifo"])
def test_policy_files(
    tmp_path: Path, flag: str, kind: str, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = _inputs(tmp_path, "valid")
    index = argv.index(flag) + 1
    path = Path(argv[index])
    root = tmp_path / "bundle"
    if kind in {"inside", "linked-parent"}:
        path.rename(root / path.name)
        parent = root
        if kind == "linked-parent":
            parent = tmp_path / "linked"
            parent.symlink_to(root, target_is_directory=True)
        argv[index] = str(parent / path.name)
        with pytest.raises(verifier.ReceiptError, match="policy inside exhibit"):
            verifier._policy_file(Path(argv[index]), root)
    elif kind == "symlink":
        target = path.rename(tmp_path / "target")
        path.symlink_to(target)
    elif kind == "oversized":
        path.write_bytes(path.read_bytes().ljust(verifier.MAX_FILE_BYTES + 1))
    else:
        path.unlink()
        os.mkfifo(path)
    _refused(argv, capsys)


def test_replay(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run_id, digest, vocabulary = _flush_dvr(tmp_path / "dvr")
    receipt = _receipt(dvr_manifest_sha256=digest)
    root = tmp_path / "replay"
    export_public_exhibit(
        _exhibit(dvr_manifest_sha256=digest),
        root,
        dvr=DvrSource(flusher, tmp_path / "dvr", run_id),
        vocabulary=vocabulary,
        receipts=(receipt,),
        keyring=RING,
    )
    argv = _inputs(tmp_path, "valid")
    argv[argv.index("--root") + 1] = str(root)
    manifest = tmp_path / "expected"
    policy = json.loads(manifest.read_text())
    policy.update(
        requests={receipt.request_nonce: receipt.key_id},
        min_distinct_signers=1,
        dvr_manifest_sha256=digest,
    )
    manifest.write_text(json.dumps(policy))
    assert verifier.main(argv) == 0
    capsys.readouterr()
    policy["dvr_manifest_sha256"] = None
    manifest.write_text(json.dumps(policy))
    _refused(argv, capsys)
