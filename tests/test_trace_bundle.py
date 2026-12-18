import gzip
import hashlib
import json
from pathlib import Path

import pytest

from swarmlab.cli import _datasets, main
from swarmlab.contracts import (
    LedgerStore,
    Verdict,
    canonical_json_bytes,
    canonical_sha256,
    compute_receipt_id,
    compute_trajectory_id,
)
from swarmlab.harness.scrub import scrub_text
from swarmlab.telemetry import DetailLevel, EventKind, TelemetryStore
from swarmlab.telemetry.trace_bundle import INDEX, build_trace
from test_contracts_ledger import _attempt, _problem, _receipt, _trajectory

TOKENS = (
    "sk-" + "Z" * 40,
    "Bearer " + "A" * 32,
    "10.77.1.2",
    "/" + "home" + "/private-user/file",
    "literal-sensitive-example",
)


def seed(root: Path) -> None:
    ledger = LedgerStore(root / "ledger")
    ledger.save_problem(_problem())
    dirty = " ".join(TOKENS)
    for verdict in (Verdict.PASS, Verdict.FAIL):
        a = _attempt("alice", verdict.value, patch="+" + verdict.value + " " + dirty)
        ledger.save_attempt(a)
        r = _receipt(a, verdict, 1.0, 1).model_copy(update={"allow_unsandboxed_reason": dirty})
        r = r.model_copy(update={"receipt_id": compute_receipt_id(r)})
        ledger.save_receipt(r)
        t = _trajectory(a, verdict).model_copy(
            update={"receipt_id": r.receipt_id, "reward_scalar": 1.2}
        )
        ledger.save_trajectory(t.model_copy(update={"trajectory_id": compute_trajectory_id(t)}))
    with TelemetryStore(root / "db") as store:
        for kind in (EventKind.BOARD_POST, EventKind.FRONTIER_UPDATE):
            store.append("run-1", kind=kind, tick=1, ts_ms=1, payload={"note": dirty})


def release(root: Path) -> Path:
    seed(root)
    out = root / "release"
    build_trace(
        root / "ledger",
        out,
        "run-1",
        DetailLevel.FULL,
        root / "db",
        None,
        TOKENS[-1:],
        scrub_text,
        _datasets,
    )
    return out


@pytest.mark.parametrize("level", ["full", "summary_only"])
def test_release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, level: str) -> None:
    seed(tmp_path)
    monkeypatch.setenv("SYNTHETIC", TOKENS[-1])
    out = tmp_path / "out"
    args = [
        "traces",
        "bundle",
        "--run-id",
        "run-1",
        "--ledger",
        str(tmp_path / "ledger"),
        "--out",
        str(out),
        "--detail-level",
        level,
        "--telemetry-db",
        str(tmp_path / "db"),
        "--extra-secret-env",
        "SYNTHETIC",
    ]
    assert main(args) == 0
    assert main(["traces", "verify", "--bundle", str(out)]) == 0
    assert json.loads((out / INDEX).read_bytes())["counts"] == dict(
        rlvr=2, sft=1, dpo=1, patches=1, receipts=2
    )
    assert len(json.loads((out / "lineage.json").read_bytes())["events"]) == 2
    for f in out.rglob("*"):
        if f.is_file():
            text = gzip.decompress(f.read_bytes()).decode() if f.suffix == ".gz" else f.read_text()
            assert not any(t in text for t in TOKENS)
    assert main(args) != 0


@pytest.mark.parametrize("kind", ["extra", "tamper", "digest", "traversal", "leak", "link"])
def test_reject(tmp_path: Path, kind: str) -> None:
    root = release(tmp_path)
    index = root / INDEX
    m = json.loads(index.read_bytes())
    if kind == "extra":
        (root / "unknown").touch()
    elif kind == "tamper":
        (root / "datasets/rlvr.jsonl").write_text("x")
    elif kind == "link":
        (root / "link").symlink_to(index)
    else:
        if kind == "leak":
            body = TOKENS[2].encode()
            (root / "README.md").write_bytes(body)
            m["files"]["README.md"] = {
                "bytes": len(body),
                "sha256": hashlib.sha256(body).hexdigest(),
            }
        elif kind == "traversal":
            m["files"]["../outside"] = m["files"]["README.md"]
        m.pop("manifest_sha256")
        m["manifest_sha256"] = "0" * 64 if kind == "digest" else canonical_sha256(m)
        index.write_bytes(canonical_json_bytes(m))
    assert main(["traces", "verify", "--bundle", str(root)]) != 0


def test_bad_receipt_is_atomic(tmp_path: Path) -> None:
    seed(tmp_path)
    receipt = next((tmp_path / "ledger" / "receipts").rglob("*.json"))
    record = json.loads(receipt.read_bytes())
    record["metric_value"] = 400
    receipt.write_bytes(canonical_json_bytes(record))
    before = set(tmp_path.iterdir())
    assert (
        main(
            [
                "traces",
                "bundle",
                "--ledger",
                str(tmp_path / "ledger"),
                "--out",
                str(tmp_path / "out"),
                "--run-id",
                "run-1",
            ]
        )
        != 0
    )
    assert set(tmp_path.iterdir()) == before


def test_ledger_only_filter(tmp_path: Path) -> None:
    seed(tmp_path)
    out = tmp_path / "out"
    assert (
        main(
            [
                "traces",
                "bundle",
                "--ledger",
                str(tmp_path / "ledger"),
                "--out",
                str(out),
                "--run-id",
                "run-1",
                "--problem-id",
                "not-in-ledger",
            ]
        )
        == 0
    )
    assert not (out / "dvr").exists()
    assert not (out / "datasets/rlvr.jsonl").read_bytes()
    assert main(["traces", "verify", "--bundle", str(out)]) == 0
