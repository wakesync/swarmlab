"""The public receipts of 2026-12-31 and their verifier."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from swarmlab.contracts import ed25519
from swarmlab.contracts.mission_control import scan_public_payload
from swarmlab.contracts.models import (
    witness_envelope_signing_payload,
    witness_receipt_signing_payload,
)
from swarmlab.contracts.witness_output import observe_verifier_output
from swarmlab.harness._secret_guard import detect_credential

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "verify_public_receipts.py"
# Public fixture seed. Never use it in production.
SEED = bytes(range(32))


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("verify_public_receipts", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


verifier: Any = _load_script()


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _sign(envelope: dict[str, Any]) -> None:
    """Sign a complete envelope with the fixture key, as the Witness does."""
    run = envelope["runner"]
    observed = observe_verifier_output(
        run["stdout"],
        exit_code=run["exit_code"],
        timed_out=run["timed_out"],
        command=verifier.COMMAND,
        problem_id=envelope["problem_id"],
        metric_key=verifier.METRIC,
        parse_mode="json_stdout",
        stderr=run["stderr"],
        firecracker_rc=run["firecracker_rc"],
    )
    shared: dict[str, Any] = {
        key: envelope[key]
        for key in (
            "daemon" + "_id",
            "request_nonce",
            "base_sha",
            "patch_sha256",
            "environment_digest",
            "security_acceptance",
            "problem_id",
        )
    }
    shared |= {
        "run_id": run["run_id"],
        "stdout_sha256": _sha(run["stdout"]),
        "stderr_sha256": _sha(run["stderr"]),
    }
    receipt = witness_receipt_signing_payload(
        **shared,
        command_sha256=envelope["verify_cmd_sha256"],
        witness_outcome=observed.outcome,
        metric_value=observed.metric_value,
        metrics=observed.metrics,
        timing_samples_s=observed.timing_samples_s,
        warmup_samples_s=observed.warmup_samples_s,
    )
    wire = witness_envelope_signing_payload(
        **shared,
        node=envelope["node"],
        verify_cmd_sha256=envelope["verify_cmd_sha256"],
        exit_code=run["exit_code"],
        timed_out=run["timed_out"],
        network_mode=run["network_mode"],
        rootfs_read_only=run["rootfs_read_only"],
        guest_uid=run["guest_uid"],
        network_interfaces=run["network_interfaces"],
        firecracker_rc=run["firecracker_rc"],
        receipt_payload_sha256=hashlib.sha256(receipt).hexdigest(),
        mirror_tree_sha256=envelope["mirror_tree_sha256"],
        metric_value=envelope["signed_metric_value"],
    )
    envelope["signature_hex"] = ed25519.sign(SEED, receipt).hex()
    envelope["envelope_signature_hex"] = ed25519.sign(SEED, wire).hex()


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    return Path(shutil.copytree(verifier.RECEIPTS, tmp_path / "receipts"))


@pytest.fixture
def signed(tree: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """The real envelopes, signed again with a fixture key and made-up private names."""
    key = ed25519.public_key_from_seed(SEED).hex()
    monkeypatch.setattr(verifier, "WITNESS_KEYS", dict.fromkeys(verifier.WITNESS_KEYS, key))
    identities: dict[str, Any] = {}
    for name in verifier.expected_envelopes():
        path = tree / "fp2-envelopes" / name
        document = json.loads(path.read_text())
        identities[name] = {
            "envelope": {"node": "fixture-host", "daemon" + "_id": "0" * 32},
            "runner": {"run_id": "vm-fixture"},
        }
        envelope = verifier.complete(document, identities[name], key)
        _sign(envelope)
        for field in ("signature_hex", "envelope_signature_hex"):
            document["envelope"][field] = envelope[field]
        path.write_text(json.dumps(document))
    identity_file = tree.parent / "identity.json"
    identity_file.write_text(json.dumps(identities))
    return tree, identity_file


def test_published_receipts_pass_and_say_what_was_not_checked(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert verifier.main(["legacy"]) == 0
    out = capsys.readouterr().out
    assert "0 findings" in out
    assert "17 consistent" in out
    assert "2.0168x paired, 2.2375x unpaired" in out
    assert "FP2 evidence tier: LIMITED" in out
    assert "Signatures: NOT CHECKED" in out


def test_signatures_verify_and_altered_copies_are_refused(signed: tuple[Path, Path]) -> None:
    report = verifier.verify(*signed)
    assert (report.envelopes, report.signatures, report.tampers_refused) == (17, 34, 68)


def test_published_signatures_need_the_real_names(tree: Path, signed: tuple[Path, Path]) -> None:
    shutil.rmtree(tree)
    shutil.copytree(verifier.RECEIPTS, tree)
    with pytest.raises(verifier.ReceiptError, match="no valid signature"):
        verifier.verify(tree, signed[1])


@pytest.mark.parametrize("field", ["signature_hex", "envelope_signature_hex"])
def test_altered_signature_is_refused(signed: tuple[Path, Path], field: str) -> None:
    path = signed[0] / "fp2-envelopes" / "06-candidate-3b99d116.json"
    document = json.loads(path.read_text())
    value = document["envelope"][field]
    document["envelope"][field] = ("0" if value[0] != "0" else "1") + value[1:]
    path.write_text(json.dumps(document))
    with pytest.raises(verifier.ReceiptError, match="no valid signature"):
        verifier.verify(*signed)


def test_identity_file_cannot_replace_a_published_value(signed: tuple[Path, Path]) -> None:
    identities = json.loads(signed[1].read_text())
    identities["00-baseline.json"]["envelope"]["signed_metric_value"] = 1.0
    signed[1].write_text(json.dumps(identities))
    with pytest.raises(verifier.ReceiptError, match="replaces a published value"):
        verifier.verify(*signed)


def _metric(document: dict[str, Any]) -> None:
    document["envelope"]["signed_metric_value"] /= 2


def _output(document: dict[str, Any]) -> None:
    run = document["envelope"]["runner"]
    run["stdout"] = run["stdout"].replace('"verify_wall_s":0', '"verify_wall_s":1')


def _patch(document: dict[str, Any]) -> None:
    document["envelope"]["patch_sha256"] = "0" * 64


def _network(document: dict[str, Any]) -> None:
    document["envelope"]["runner"]["network_mode"] = "host"


def _hostile(document: dict[str, Any]) -> None:
    document["envelope"]["hostile_attestations"] = []


@pytest.mark.parametrize("alter", [_metric, _output, _patch, _network, _hostile])
def test_altered_content_is_refused_without_signatures(
    tree: Path, alter: Callable[[dict[str, Any]], None]
) -> None:
    path = tree / "fp2-envelopes" / "06-candidate-3b99d116.json"
    document = json.loads(path.read_text())
    before = json.dumps(document)
    alter(document)
    assert json.dumps(document) != before
    path.write_text(json.dumps(document))
    with pytest.raises(verifier.ReceiptError):
        verifier.verify(tree)


@pytest.mark.parametrize("key", ["hostile_attestations", "Hostile_Attestations", "surfaceCHostile"])
@pytest.mark.parametrize("level", ["document", "envelope", "runner"])
def test_hostile_fields_are_refused_at_every_level(tree: Path, level: str, key: str) -> None:
    path = tree / "fp2-envelopes" / "06-candidate-3b99d116.json"
    document = json.loads(path.read_text())
    levels = {
        "document": document,
        "envelope": document["envelope"],
        "runner": document["envelope"]["runner"],
    }
    levels[level][key] = []
    path.write_text(json.dumps(document))
    with pytest.raises(verifier.ReceiptError, match="hostile replay fields"):
        verifier.verify(tree)


def test_missing_envelope_is_refused(tree: Path) -> None:
    (tree / "fp2-envelopes" / "06b-candidate-a9740a9c.json").unlink()
    with pytest.raises(verifier.ReceiptError, match="unexpected envelope files"):
        verifier.verify(tree)


@pytest.mark.parametrize("name", verifier.REPORTS)
def test_missing_report_is_refused(tree: Path, name: str) -> None:
    (tree / name).unlink()
    with pytest.raises(verifier.ReceiptError, match="unexpected report files"):
        verifier.verify(tree)


def test_index_links_every_report() -> None:
    index = (verifier.RECEIPTS / "README.md").read_text(encoding="utf-8")
    for name in verifier.REPORTS:
        assert name == "README.md" or f"]({name})" in index, name


@pytest.mark.parametrize("name", verifier.REPORTS)
def test_private_text_in_any_report_is_refused(tree: Path, name: str) -> None:
    with (tree / name).open("a", encoding="utf-8") as report:
        report.write("\nhost 10." + "77.0.3\n")
    with pytest.raises(verifier.ReceiptError, match="privacy scan found"):
        verifier.verify(tree)


def test_noise_cannot_be_called_a_win(monkeypatch: pytest.MonkeyPatch) -> None:
    pairs = [*verifier.PAIRS[:-1], verifier.PAIRS[-1]._replace(confirmed=True)]
    monkeypatch.setattr(verifier, "PAIRS", pairs)
    with pytest.raises(verifier.ReceiptError, match="wave 06b"):
        verifier.verify(verifier.RECEIPTS)


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("PAIRED_SPEEDUP", "2.0167", "the paired speedup is wrong"),
        ("UNPAIRED_SPEEDUP", "2.2376", "the unpaired speedup is wrong"),
    ],
)
def test_speedups_are_recomputed(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str, message: str
) -> None:
    monkeypatch.setattr(verifier, name, value)
    with pytest.raises(verifier.ReceiptError, match=message):
        verifier.verify(verifier.RECEIPTS)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("multiply to 2.0168x", "multiply to 2.0167x"),
        ("a factor of 2.2375", "a factor of 2.3"),
        ("**Evidence tier: `LIMITED`.**", "**Evidence tier: `VERIFIED_ORACLE`.**"),
    ],
)
def test_fp2_report_must_state_speedups_and_tier(tree: Path, old: str, new: str) -> None:
    path = tree / verifier.FP2_REPORT
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1
    path.write_text(text.replace(old, new), encoding="utf-8")
    with pytest.raises(verifier.ReceiptError, match="missing statement"):
        verifier.verify(tree)


@pytest.mark.parametrize("caveat", verifier.WITHHELD_SIGNATURE_CAVEATS)
def test_fp2_report_must_disclose_withheld_signatures(caveat: str) -> None:
    text = (verifier.RECEIPTS / verifier.FP2_REPORT).read_text(encoding="utf-8")
    verifier.check_fp2_report(text)
    assert text.count(caveat) == 1
    with pytest.raises(verifier.ReceiptError, match="missing statement"):
        verifier.check_fp2_report(text.replace(caveat, ""))


@pytest.mark.parametrize(
    "text",
    [
        "host 10." + "77.0.3",
        "see /" + "home/someone/file",
        "node robot" + "-swarm-3",
        "a \N{EM DASH} b",
        "mail someone@" + "example.com",
    ],
)
def test_private_text_is_refused_and_not_repeated(
    tree: Path, text: str, capsys: pytest.CaptureFixture[str]
) -> None:
    (tree / "extra.md").write_text(text, encoding="utf-8")
    assert verifier.main(["legacy", "--root", str(tree)]) == 1
    assert text not in capsys.readouterr().err


def test_documented_scores_match_the_envelopes() -> None:
    text = (verifier.RECEIPTS / "fp2-witness-6wave-climb.md").read_text()
    for name in verifier.expected_envelopes():
        document = json.loads((verifier.RECEIPTS / "fp2-envelopes" / name).read_text())
        bench = json.loads(document["envelope"]["runner"]["stdout"])
        low, high = bench["verify_wall_min_s"], bench["verify_wall_max_s"]
        assert f"{bench['verify_wall_s']:.6f}" in text, name
        assert f"[{low:.6f}, {high:.6f}]" in text, name


@pytest.mark.parametrize("name", ["README.md", "scripts/verify_public_receipts.py"])
def test_linked_files_are_public_safe(name: str) -> None:
    text = (ROOT / name).read_text(encoding="utf-8")
    assert scan_public_payload(text) == ()
    assert detect_credential(text) is None


def test_extra_top_level_file_and_nested_dir_are_refused(tree: Path) -> None:
    extra = tree / "notes.txt"
    extra.write_text("clean text\n", encoding="utf-8")
    with pytest.raises(verifier.ReceiptError, match="unexpected report files"):
        verifier.verify(tree)
    extra.unlink()

    nested = tree / "extra-dir"
    nested.mkdir()
    (nested / "child.txt").write_text("clean\n", encoding="utf-8")
    with pytest.raises(verifier.ReceiptError, match="unexpected report files"):
        verifier.verify(tree)


def test_wrong_entry_types_are_refused(tree: Path) -> None:
    readme = tree / "README.md"
    readme.unlink()
    readme.mkdir()
    with pytest.raises(verifier.ReceiptError, match="expected a regular file"):
        verifier.verify(tree)


def test_nested_dir_inside_envelopes_is_refused(tree: Path) -> None:
    nested = tree / "fp2-envelopes" / "nested"
    nested.mkdir()
    (nested / "00.json").write_text("{}", encoding="utf-8")
    with pytest.raises(verifier.ReceiptError, match="unexpected envelope files"):
        verifier.verify(tree)


def test_envelope_replaced_with_directory_is_refused(tree: Path) -> None:
    env = tree / "fp2-envelopes" / "00-baseline.json"
    env.unlink()
    env.mkdir()
    with pytest.raises(verifier.ReceiptError, match="expected a regular file"):
        verifier.verify(tree)


def test_fifo_and_symlink_are_refused(tree: Path) -> None:
    link = tree / "link.md"
    link.symlink_to(tree / "README.md")
    with pytest.raises(verifier.ReceiptError, match="symlinks are not allowed"):
        verifier.verify(tree)
    link.unlink()

    fifo = tree / "pipe.txt"
    os.mkfifo(fifo)
    with pytest.raises(verifier.ReceiptError, match="non-regular file not allowed"):
        verifier.verify(tree)


def test_io_file_count_and_byte_limits_are_enforced(
    tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(verifier, "MAX_FILES", 2)
    with pytest.raises(verifier.ReceiptError, match="exceeds 2 files"):
        verifier.verify(tree)
    monkeypatch.undo()

    monkeypatch.setattr(verifier, "MAX_FILE_BYTES", 64)
    with pytest.raises(verifier.ReceiptError, match="exceeds 64 byte limit"):
        verifier.verify(tree)
    monkeypatch.undo()

    monkeypatch.setattr(verifier, "MAX_TOTAL_BYTES", 1024)
    with pytest.raises(verifier.ReceiptError, match="exceeds 1024 bytes"):
        verifier.verify(tree)
