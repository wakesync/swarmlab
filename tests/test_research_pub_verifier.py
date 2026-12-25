"""Signed SRPS bundles, including real core Witness proof chains."""

import hashlib
import json
import os
import runpy
import sys
from pathlib import Path
from typing import Any

import pytest

from swarmlab.contracts import canonical_json_bytes
from swarmlab.contracts.ed25519 import keypair_from_seed
from swarmlab.telemetry.research_pub_verifier import (
    MANIFEST,
    WITNESS,
    verify_publication,
    write_certificate,
)
from test_arena_board_verifier import KEY, _entry

type Obj = dict[str, Any]
PUB = keypair_from_seed(bytes([42]) * 32)
NOW = "2026-12-24T00:00:00Z"
CLI = Path(__file__).resolve().parents[1] / "scripts/verify_research_pub.py"


@pytest.fixture
def data() -> Obj:
    return {
        "corpus_manifest.json": [
            dict(
                source_id="s",
                source_kind="paper",
                canonical_locator="doi:10.1/example",
                content_sha256="a" * 64,
                retrieved_at_utc=NOW,
                evidence_tier="animal",
            )
        ],
        "anti_slop_audit.json": [
            dict(
                source_id="s",
                phantom_citations_found=0,
                stat_inconsistency_flags=[],
                ablation_present=True,
                replication_status="unverified",
                slop_verdict="pass",
            )
        ],
        "claim_graph.json": [
            dict(
                claim_id="c",
                statement="Measured improvement",
                status="supported",
                highest_evidence_tier="animal",
                supporting_source_ids=["s"],
                contradicting_source_ids=[],
                confounders=[],
                boundary_conditions=[],
            )
        ],
        "dead_end_ledger.json": [
            dict(hypothesis_id="h", reason_killed="No effect", source_ids=["s"])
        ],
        "report.md": "# Findings",
    }


def build(root: Path, data: Obj, track: str = "empirical", model: str = "gpt-oss-20b") -> None:
    files: Obj = {}
    for name, value in data.items():
        raw = (
            value
            if isinstance(value, bytes)
            else value.encode()
            if isinstance(value, str)
            else canonical_json_bytes(value)
        )
        (root / name).write_bytes(raw)
        files[name] = dict(sha256=hashlib.sha256(raw).hexdigest(), size_bytes=len(raw))
    m: Obj = dict(
        schema="swarmlab.research_pub.v1",
        publication_id="p",
        publisher_id="lab",
        topic="tests",
        track_class=track,
        created_at_utc=NOW,
        publisher_pubkey_hex=PUB.public_key.hex(),
        files=files,
        models=[model],
    )
    m["signature_hex"] = PUB.sign(canonical_json_bytes(m)).hex()
    (root / MANIFEST).write_bytes(canonical_json_bytes(m))


def check(root: Path) -> Obj:
    return verify_publication(
        root, PUB.public_key, witness_keys=(KEY.public_key,), open_weight_only=True
    )


@pytest.mark.parametrize("track", ["empirical", "hybrid", "executable"])
def test_tracks(tmp_path: Path, data: Obj, track: str) -> None:
    if track != "empirical":
        receipt: Obj = _entry(metrics={"verify_wall_s": 7.5})["receipt"]
        data[WITNESS] = [receipt]
        claim = data["claim_graph.json"][0]
        if track == "hybrid":
            data["claim_graph.json"].append(dict(claim, claim_id="d", track_class="empirical"))
        claim.update(track_class="executable", witness_receipt_ids=[receipt["receipt_id"]])
    build(tmp_path, data, track)
    result = check(tmp_path)
    assert result["verdict"] == "VERIFIED_PUBLICATION", result
    assert result == check(tmp_path)
    if track != "empirical":
        assert verify_publication(tmp_path, PUB.public_key)["verdict"] == "REFUSED"
        data[WITNESS][0]["signature_hex"] = "0" * 128
        build(tmp_path, data, track)
        assert check(tmp_path)["verdict"] == "REFUSED"


@pytest.mark.parametrize(
    ("file", "field", "value"),
    [
        ("claim_graph", "supporting_source_ids", ["absent"]),
        ("claim_graph", "supporting_source_ids", []),
        ("claim_graph", "highest_evidence_tier", "meta_analysis"),
        ("claim_graph", "statement", "password=SuperSecretExample123"),
        ("claim_graph", "extra", 0),
        ("anti_slop_audit", "slop_verdict", "reject"),
        ("anti_slop_audit", "phantom_citations_found", False),
        ("corpus_manifest", "retrieved_at_utc", "2026-02-30T01:00:00Z"),
        ("corpus_manifest", "content_sha256", "bad"),
        ("dead_end_ledger", "source_ids", ["missing"]),
        ("dead_end_ledger", "receipt_ids", ["unknown"]),
    ],
)
def test_records(tmp_path: Path, data: Obj, file: str, field: str, value: Any) -> None:
    data[file + ".json"][0][field] = value
    build(tmp_path, data)
    assert check(tmp_path)["verdict"] == "REFUSED"


def test_contradiction(tmp_path: Path, data: Obj) -> None:
    for name in ("corpus_manifest.json", "anti_slop_audit.json"):
        data[name].append(dict(data[name][0], source_id="other"))
    claim = data["claim_graph.json"][0]
    claim["contradicting_source_ids"] = ["other"]
    build(tmp_path, data)
    assert check(tmp_path)["verdict"] == "REFUSED"
    claim["acknowledged_source_ids"] = ["other"]
    build(tmp_path, data)
    assert check(tmp_path)["verdict"] == "VERIFIED_PUBLICATION"


def test_policy(tmp_path: Path, data: Obj) -> None:
    build(tmp_path, data, "executable")
    assert check(tmp_path)["findings"][0]["code"] == "missing_receipt"
    build(tmp_path, data, model="gpt-4")
    assert check(tmp_path)["findings"][0]["code"] == "model_policy"
    data["anti_slop_audit.json"] = []
    build(tmp_path, data)
    assert check(tmp_path)["findings"][0]["code"] == "audit_coverage"


@pytest.mark.parametrize("raw", [b'[{"x":0,"x":1}]', b"[NaN]", b"[Infinity]", b"[1e999]"])
def test_json(tmp_path: Path, data: Obj, raw: bytes) -> None:
    data["dead_end_ledger.json"] = raw
    build(tmp_path, data)
    assert check(tmp_path)["verdict"] == "REFUSED"


def test_integrity(tmp_path: Path, data: Obj) -> None:
    build(tmp_path, data)
    assert check(tmp_path / ".." / tmp_path.name)["verdict"] == "REFUSED"
    assert verify_publication(tmp_path, KEY.public_key)["verdict"] == "REFUSED"
    m = tmp_path / MANIFEST
    m.write_bytes(m.read_bytes().replace(b'"tests"', b'"other"'))
    assert check(tmp_path)["findings"][0]["code"] == "invalid_signature"
    build(tmp_path, data)
    report = tmp_path / "report.md"
    report.write_bytes(b"x" * report.stat().st_size)
    assert check(tmp_path)["findings"][0]["code"] == "integrity_mismatch"
    report.unlink()
    assert check(tmp_path)["verdict"] == "INCOMPLETE"
    report.symlink_to(m)
    assert check(tmp_path)["verdict"] == "REFUSED"
    report.unlink()
    os.mkfifo(report)
    assert check(tmp_path)["verdict"] == "REFUSED"


def test_secret(tmp_path: Path, data: Obj) -> None:
    data["report.md"] = "password=SuperSecretExample123"
    build(tmp_path, data)
    result = check(tmp_path)
    assert result["findings"][0]["code"] == "credential_detected"
    assert "SuperSecret" not in str(result)


def test_cli(
    tmp_path: Path, data: Obj, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir("/")
    monkeypatch.setattr(sys, "path", sys.path.copy())

    def run(*args: str) -> int:
        monkeypatch.setattr(sys, "argv", [str(CLI), *args])
        with pytest.raises(SystemExit) as exit_info:
            runpy.run_path(str(CLI), run_name="__main__")
        return int(str(exit_info.value.code))

    assert run("--help") == 0
    assert run("--bad=SensitiveCanary") == 4
    assert "SensitiveCanary" not in capsys.readouterr().err
    root = tmp_path / "bundle"
    root.mkdir()
    build(root, data)
    out = tmp_path / "out"
    args = (str(root), "--publisher-pubkey-hex", PUB.public_key.hex(), "--output", str(out))
    assert run(*args) == 0
    cert = out / "certificate.json"
    original = cert.read_bytes()
    assert json.loads(original)["verdict"] == "VERIFIED_PUBLICATION"
    assert "VERIFIED_PUBLICATION" in (out / "certificate.md").read_text()
    assert run(*args) == 4
    assert cert.read_bytes() == original
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileExistsError):
        write_certificate(empty, check(root))
    assert not list(empty.iterdir())
    (root / "report.md").write_text("altered")
    assert run(*args[:-1], str(tmp_path / "bad")) == 1
    (root / "report.md").unlink()
    assert run(*args[:-1], str(tmp_path / "missing")) == 2
