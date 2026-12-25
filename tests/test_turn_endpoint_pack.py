"""The pinned turn pack is a scorer fixture, not a real benchmark dataset."""

from __future__ import annotations

import hashlib
import json
import os
import runpy
import shutil
import subprocess
import sys
from collections.abc import Callable
from fractions import Fraction
from functools import cache
from pathlib import Path
from typing import Any

import pytest

from swarmlab.adapters import turn_endpoint as adapter
from swarmlab.contracts import MetricDirection

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/spec_lock.py"
PACK = Path("problems/turn-endpoint-v1")
type Document = dict[str, Any]


@cache
def checker() -> Callable[..., list[str]]:
    saved = sys.path.copy()
    try:
        return runpy.run_path(str(SCRIPT))["check_all_problem_locks"]
    finally:
        sys.path[:] = saved


def audit(root: Path, *, required: bool = False) -> list[str]:
    return checker()(root, require_pinned_packs=required)


def encode(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


@pytest.fixture
def pack(tmp_path: Path) -> Path:
    directory = shutil.copytree(ROOT / PACK, tmp_path / PACK)
    for path in directory.iterdir():
        path.chmod(0o644)
    assert audit(tmp_path) == []
    return directory


def test_fixture_matches_live_scorer(pack: Path) -> None:
    raw = (pack / "manifest.json").read_bytes()
    assert json.loads((pack / "lock.json").read_bytes()) == {
        "manifest.json": hashlib.sha256(raw).hexdigest()
    }
    manifest = json.loads(raw)
    assert manifest["rows_origin"] == "synthetic_fixture"
    assert "provenance" not in manifest
    assert manifest["scorer_provenance"] == adapter.PROVENANCE == "public_benchmark"
    assert manifest["tpr_floor"] == str(adapter.TPR_FLOOR) == "9/10"
    assert manifest["direction"] == MetricDirection.MINIMIZE
    assert manifest["metric"] == "fpr_at_tpr_floor.fpr"
    rows, features = adapter.synthetic_examples()
    assert manifest["rows"] == [
        {k: v for k, v in vars(row).items() if v is not None} for row in rows
    ]
    predictions = [
        dict(
            example_id=r.example_id, score=int(features[r.feature_digest_sha256] >= Fraction(1, 2))
        )
        for r in rows
    ]
    report = adapter.score_raw(encode(manifest["rows"]), encode(predictions))
    assert report["verdict"] == "SCORED"
    assert report["metrics"]["fpr_at_tpr_floor"]["tpr_floor"] == manifest["tpr_floor"]
    assert report["scorer_self_test"]["passed"]
    assert (
        manifest["hostile_mutants"]
        == [
            case["name"]
            for case in report["scorer_self_test"]["cases"]
            if case["verdict"] == "REFUSED"
        ]
        == ["always_end", "never_end", "label_reader", "id_reader"]
    )


@pytest.mark.parametrize(
    "change",
    [
        "add",
        "remove",
        "repeat",
        "reorder",
        "id",
        "digest",
        "label",
        "split",
        "row_extra",
        "metric",
        "direction",
        "tpr_floor",
        "scorer_provenance",
        "rows_origin",
        "old_key",
        "both_keys",
        "no_scorer_provenance",
        "no_rows_origin",
        "hostile_mutants",
        "extra",
    ],
)
def test_manifest_drift(pack: Path, change: str) -> None:
    path = pack / "manifest.json"
    doc: Document = json.loads(path.read_bytes())
    rows = doc["rows"]
    row = rows[0]
    match change:
        case "add":
            rows.append(dict(row, example_id="added", feature_digest_sha256="a" * 64))
        case "remove":
            rows.pop()
        case "repeat":
            rows[1] = row
        case "reorder":
            rows.reverse()
        case "id":
            row["example_id"] += "x"
        case "digest":
            row["feature_digest_sha256"] = "b" * 64
        case "label":
            row["label"] ^= 1
        case "split":
            row["split"] = "validation"
        case "old_key":
            doc["provenance"] = doc.pop("scorer_provenance")
        case "both_keys":
            doc["provenance"] = doc["scorer_provenance"]
        case "no_scorer_provenance":
            del doc["scorer_provenance"]
        case "no_rows_origin":
            del doc["rows_origin"]
        case "row_extra":
            row["extra"] = 0
        case _:
            doc[change] = {
                "metric": "roc_auc",
                "direction": "maximize",
                "tpr_floor": "4/5",
                "hostile_mutants": list[str](),
            }.get(change, "changed")
    path.write_bytes(encode(doc))
    assert audit(pack.parents[1]) == [f"{PACK}/lock.json: turn endpoint manifest drift"]


def test_matching_relock_cannot_move_pin(pack: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Even changing the adapter, the manifest and the lock together is insufficient.
    monkeypatch.setattr(adapter, "PROVENANCE", "changed")
    path = pack / "manifest.json"
    doc = json.loads(path.read_bytes())
    doc["scorer_provenance"] = adapter.PROVENANCE
    path.write_bytes(encode(doc))
    assert audit(pack.parents[1]) == [f"{PACK}/lock.json: turn endpoint manifest drift"]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    (pack / "lock.json").write_bytes(encode({"manifest.json": digest}))
    assert audit(pack.parents[1]) == [f"{PACK}/lock.json: turn endpoint lock drift"]


@pytest.mark.parametrize("name", ["manifest.json", "lock.json"])
@pytest.mark.parametrize(
    "fault", ["missing", "symlink", "fifo", "directory", "oversize", "duplicate", "binary", "extra"]
)
def test_unsafe_or_malformed_file(pack: Path, name: str, fault: str) -> None:
    path = pack / name
    raw = path.read_bytes()
    match fault:
        case "missing":
            path.unlink()
        case "symlink":
            path.unlink()
            path.symlink_to(ROOT / PACK / name)
        case "fifo":
            path.unlink()
            os.mkfifo(path)
        case "directory":
            path.unlink()
            path.mkdir()
        case "oversize":
            path.write_bytes(b" " * (1024 * 1024 + 1))
        case "duplicate":
            key, value = next(iter(json.loads(raw).items()))
            path.write_bytes(json.dumps({key: value}).encode()[:-1] + b"," + raw[1:])
        case "binary":
            path.write_bytes(b"RIFF\x00\xff")
        case "extra":
            path.write_bytes(encode(dict(json.loads(raw), extra=True)))
        case _:
            pytest.fail("unknown file fault")
    assert len(audit(pack.parents[1])) == 1


@pytest.mark.parametrize(
    "name", ["audio.wav", "blob.bin", "problem.json", ".hidden", "link", "dir"]
)
def test_closed_directory(pack: Path, name: str) -> None:
    path = pack / name
    if name == "link":
        path.symlink_to(pack / "manifest.json")
    elif name == "dir":
        path.mkdir()
    else:
        path.write_bytes(b"RIFF\x00\xff" if name.endswith(("wav", "bin")) else b"{}")
    errors = audit(pack.parents[1])
    assert errors == [f"{PACK}/lock.json: unexpected turn endpoint pack entry"]


def test_pack_required_and_cannot_be_symlink(pack: Path, tmp_path: Path) -> None:
    shutil.rmtree(pack)
    assert f"{PACK}: missing required pinned problem pack" in audit(tmp_path, required=True)
    pack.symlink_to(ROOT / PACK)
    assert len(audit(tmp_path)) == 1


@pytest.mark.parametrize(
    "attribute,value",
    [("TPR_FLOOR", Fraction(4, 5)), ("TPR_FLOOR", Fraction(89, 100)), ("PROVENANCE", "changed")],
)
def test_adapter_constants(
    pack: Path, monkeypatch: pytest.MonkeyPatch, attribute: str, value: object
) -> None:
    monkeypatch.setattr(adapter, attribute, value)
    assert len(audit(pack.parents[1])) == 1


def test_missing_adapter_symbol(pack: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(adapter, "synthetic_examples")
    assert audit(pack.parents[1]) == [f"{PACK}/lock.json: turn endpoint scorer contract drift"]


@pytest.mark.parametrize(
    "fault",
    ["metric", "direction", "floor", "mutant", "self_test", "verdict", "at_floor", "below_floor"],
)
def test_live_report_drift(pack: Path, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    original: Callable[..., Document] = adapter.score_raw

    def changed(dataset: bytes, predictions: bytes) -> Document:
        report = original(dataset, predictions)
        metric = report["metrics"]["fpr_at_tpr_floor"]
        match fault:
            case "metric":
                del metric["fpr"]
            case "direction":
                metric["fpr"]["exact"] = str(1 - int(metric["fpr"]["exact"]))
            case "at_floor":
                metric["fpr"]["exact"] = "1"
            case "below_floor":
                metric["fpr"]["exact"] = "0"
            case "verdict":
                report["verdict"] = "REFUSED"
            case "floor":
                metric["tpr_floor"] = "1/2"
            case "mutant":
                report["scorer_self_test"]["cases"][0]["name"] = "renamed"
            case "self_test":
                report["scorer_self_test"]["passed"] = False
            case _:
                pytest.fail("unknown scorer fault")
        return report

    monkeypatch.setattr(adapter, "score_raw", changed)
    assert len(audit(pack.parents[1])) == 1


@pytest.mark.parametrize("args", [[], ["--help"]])
def test_cli_from_root(args: list[str]) -> None:
    result = subprocess.run(
        [sys.executable, "-B", str(SCRIPT), *args],
        cwd="/",
        capture_output=True,
        env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert bool(result.stdout) == bool(args)
