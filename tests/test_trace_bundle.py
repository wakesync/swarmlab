import gzip
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from swarmlab.cli import _datasets, main
from swarmlab.contracts import (
    LedgerStore,
    MetricDirection,
    TrajectoryRecord,
    Verdict,
    canonical_json_bytes,
    canonical_sha256,
    compute_receipt_id,
    compute_trajectory_id,
)
from swarmlab.contracts.preferences import preference_lines
from swarmlab.harness.scrub import scrub_text
from swarmlab.telemetry import DetailLevel, EventKind, TelemetryStore
from swarmlab.telemetry.trace_bundle import INDEX, EmptySelection, build_trace, verify_trace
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
        all_problems=True,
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
        "--all-problems",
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
    assert yaml.safe_load((out / "README.md").read_text().split("---")[1])["license"] == "mit"
    if level == "full":
        assert json.loads((out / INDEX).read_bytes())["counts"] == dict(
            rlvr_rows=2, sft_rows=1, dpo_pairs=1, patches=1, receipts=2, lineage_nodes=2
        )
    assert len(json.loads((out / "lineage.json").read_bytes())["events"]) == 2
    for f in out.rglob("*"):
        if f.is_file():
            text = gzip.decompress(f.read_bytes()).decode() if f.suffix == ".gz" else f.read_text()
            assert not any(t in text for t in TOKENS)
    assert main(args) != 0


@pytest.mark.parametrize(
    "kind", ["extra", "tamper", "digest", "traversal", "absolute", "leak", "link"]
)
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
        elif kind == "absolute":
            m["files"]["/outside"] = m["files"]["README.md"]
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
                "--all-problems",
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


def test_ledger_only_filter(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    seed(tmp_path)
    out = tmp_path / "out"
    assert (
        main(
            [
                "traces",
                "bundle",
                "--allow-empty",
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
    with pytest.raises(EmptySelection, match="allow_empty=True"):
        verify_trace(out, scrub_text)
    for args in (["traces", "verify", "--bundle", str(out)], publish_args(out)):
        assert main(args) != 0
        assert "--allow-empty" in capsys.readouterr().err
        assert main([*args, "--allow-empty"]) == 0


def publish_args(root: Path) -> list[str]:
    return [
        "traces",
        "publish",
        "--bundle",
        str(root),
        "--dry-run",
        "--bucket",
        "example",
        "--endpoint",
        "https://" + "a" * 32 + ".r2.cloudflarestorage.com",
    ]


def test_publish_secret(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = publish_args(release(tmp_path))
    assert main(args) == 0
    monkeypatch.setenv("CUSTOM", "toy-problem")
    assert main([*args, "--extra-secret-env", "CUSTOM"]) != 0


def resign(root: Path) -> None:
    index = root / INDEX
    manifest = json.loads(index.read_bytes())
    manifest.pop("manifest_sha256")
    manifest["files"] = {
        p.relative_to(root).as_posix(): dict(
            bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest()
        )
        for p in root.rglob("*")
        if p.is_file() and p != index
    }
    manifest["manifest_sha256"] = canonical_sha256(manifest)
    index.write_bytes(canonical_json_bytes(manifest))


@pytest.mark.parametrize(
    "kind",
    [
        "count",
        "orphan",
        "receipt",
        "secret",
        "sft",
        "lineage",
        "card",
        "patch",
        "swap",
        "fabricated",
        "drop",
        "extra",
    ],
)
def test_resigned(tmp_path: Path, kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    root = release(tmp_path)
    monkeypatch.setenv("CUSTOM", TOKENS[-1])
    if kind == "count":
        m = json.loads((root / INDEX).read_bytes())
        m["counts"]["rlvr_rows"] += 1
        (root / INDEX).write_bytes(canonical_json_bytes(m))
    elif kind == "card":
        (root / "README.md").write_text("unrelated text")
    elif kind in {"patch", "swap", "fabricated", "drop", "extra"}:
        path = root / "datasets/dpo.jsonl"
        pair = json.loads(path.read_bytes())
        if kind == "fabricated":
            pair["chosen_trajectory_id"] = "f" * 64
        elif kind in {"patch", "swap"}:
            for field in (
                ["patch"] if kind == "patch" else ["patch", "trajectory_id", "metric", "verdict"]
            ):
                a, b = "chosen_" + field, "rejected_" + field
                pair[a], pair[b] = pair[b], pair[a]
        path.write_text(
            (json.dumps(pair, sort_keys=True) + "\n") * {"drop": 0, "extra": 2}.get(kind, 1)
        )
    elif kind == "orphan":
        (root / "patches" / ("a" * 64 + ".diff")).touch()
    elif kind == "receipt":
        next((root / "receipts").iterdir()).unlink()
    elif kind == "secret":
        (root / "README.md").write_text(TOKENS[-1])
    elif kind == "sft":
        (root / "datasets/sft.jsonl").write_bytes((root / "datasets/rlvr.jsonl").read_bytes())
    else:
        lineage = json.loads((root / "lineage.json").read_bytes())
        lineage["trajectories"][0]["attempt_id"] = "a" * 64
        (root / "lineage.json").write_bytes(canonical_json_bytes(lineage))
    resign(root)
    assert main(["traces", "verify", "--bundle", str(root), "--extra-secret-env", "CUSTOM"]) != 0


def test_scope(tmp_path: Path) -> None:
    seed(tmp_path)
    ledger = LedgerStore(tmp_path / "ledger")
    ledger.save_problem(_problem(problem_id="second"))
    a = _attempt("bob", "example", problem_id="second")
    ledger.save_attempt(a)
    ledger.save_trajectory(_trajectory(a, Verdict.FAIL))
    out = tmp_path / "out"
    args = [
        "traces",
        "bundle",
        "--ledger",
        str(tmp_path / "ledger"),
        "--run-id",
        "run-1",
        "--out",
        str(out),
    ]
    assert main(args) != 0
    assert main([*args, "--problem-id", "absent"]) != 0
    assert (
        main(
            [
                *args,
                "--all-problems",
                "--detail-level",
                "summary_only",
                "--dvr-detail-level",
                "full",
            ]
        )
        != 0
    )
    out.mkdir()
    assert main([*args, "--all-problems"]) != 0
    out.rmdir()
    assert main([*args, "--all-problems"]) == 0
    assert json.loads((out / INDEX).read_bytes())["counts"]["lineage_nodes"] == 3
    other = tmp_path / "other"
    assert main([*args[:-1], str(other), "--all-problems"]) == 0
    assert (out / INDEX).read_bytes() == (other / INDEX).read_bytes()
    (out / "README.md").unlink()
    assert main(["traces", "verify", "--bundle", str(out)]) != 0


@pytest.mark.parametrize(
    "path", ["datasets/rlvr.jsonl", "patches/example.diff", "receipts/example.json"]
)
def test_summary(tmp_path: Path, path: str) -> None:
    seed(tmp_path)
    root = tmp_path / "summary"
    assert (
        main(
            [
                "traces",
                "bundle",
                "--ledger",
                str(tmp_path / "ledger"),
                "--run-id",
                "run-1",
                "--out",
                str(root),
                "--problem-id",
                "toy-problem",
                "--detail-level",
                "summary_only",
            ]
        )
        == 0
    )
    assert {p.name for p in root.iterdir()} == {INDEX, "README.md", "lineage.json"}
    assert (
        json.loads((root / INDEX).read_bytes())["ledger_scope"]["problem_id"]
        == hashlib.sha256(b"toy-problem").hexdigest()
    )
    nodes = json.loads((root / "lineage.json").read_bytes())["trajectories"]
    for row, node in zip(LedgerStore(tmp_path / "ledger").list_trajectories(), nodes, strict=True):
        for key in ("attempt_id", "receipt_id", "trajectory_id", "problem_id"):
            assert node[key] == hashlib.sha256(getattr(row, key).encode()).hexdigest()
        assert not {"steps", "patch_diff"} & node.keys()
    (root / path).parent.mkdir()
    (root / path).touch()
    resign(root)
    assert main(["traces", "verify", "--bundle", str(root)]) != 0


def test_mixed_detail(tmp_path: Path) -> None:
    seed(tmp_path)
    out = tmp_path / "mixed"
    m = build_trace(
        tmp_path / "ledger",
        out,
        "run-1",
        DetailLevel.FULL,
        tmp_path / "db",
        "toy-problem",
        TOKENS[-1:],
        scrub_text,
        _datasets,
        dvr_level=DetailLevel.SUMMARY_ONLY,
    )
    assert m.dvr_detail_level == DetailLevel.SUMMARY_ONLY and m.dataset_detail_level == "full"
    assert (out / "datasets/rlvr.jsonl").stat().st_size > 0
    assert main(["traces", "verify", "--bundle", str(out)]) == 0


def test_offline_direction_trust_boundary(tmp_path: Path) -> None:
    seed(tmp_path)
    ledger = LedgerStore(tmp_path / "ledger")
    attempt = _attempt("alice", "second-pass", patch="+second")
    ledger.save_attempt(attempt)
    receipt = _receipt(attempt, Verdict.PASS, 2.0, 2)
    ledger.save_receipt(receipt)
    row = _trajectory(attempt).model_copy(
        update={"receipt_id": receipt.receipt_id, "metric_value": 2.0}
    )
    ledger.save_trajectory(row.model_copy(update={"trajectory_id": compute_trajectory_id(row)}))
    root = tmp_path / "release"
    build_trace(
        tmp_path / "ledger",
        root,
        "run-1",
        DetailLevel.FULL,
        None,
        None,
        TOKENS[-1:],
        scrub_text,
        _datasets,
        all_problems=True,
    )
    trusted = {"toy-problem": MetricDirection.MINIMIZE}
    verify_trace(root, scrub_text, expected_directions=trusted)
    index = root / INDEX
    manifest = json.loads(index.read_bytes())
    flipped = {"toy-problem": MetricDirection.MAXIMIZE}
    manifest["directions"] = flipped
    index.write_bytes(canonical_json_bytes(manifest))
    rows = [
        TrajectoryRecord.model_validate_json(line)
        for line in (root / "datasets/rlvr.jsonl").read_bytes().splitlines()
    ]
    dpo = root / "datasets/dpo.jsonl"
    rebuilt = b"".join(line.encode() + b"\n" for line in preference_lines(rows, flipped))
    assert rebuilt != dpo.read_bytes()
    dpo.write_bytes(rebuilt)
    resign(root)
    verify_trace(root, scrub_text)
    with pytest.raises(ValueError, match="direction mismatch"):
        verify_trace(root, scrub_text, expected_directions=trusted)


def test_reasoning_identity_and_bundle(tmp_path: Path) -> None:
    from swarmlab.contracts import ToolStep
    from swarmlab.harness.trajectories import TrajectoryExporter

    seed(tmp_path)
    store = LedgerStore(tmp_path / "ledger")
    winner = next(t for t in store.list_trajectories() if t.verdict == Verdict.PASS)
    step = ToolStep(step_index=0, tool_name="llm.turn", input_summary="", output_summary="{}")
    assert step.model_dump() == dict(
        step_index=0,
        tool_name="llm.turn",
        input_summary="",
        output_summary="{}",
        exit_code=None,
        duration_ms=0,
    )

    def variant(note: str | None) -> TrajectoryRecord:
        row = winner.model_copy(
            update={"steps": (step.model_copy(update={"reasoning_content": note}),)}
        )
        return row.model_copy(update={"trajectory_id": compute_trajectory_id(row)})

    assert (
        variant(None).trajectory_id == variant("").trajectory_id != variant("inspect").trajectory_id
    )
    store.save_trajectory(variant("inspect"))
    out = tmp_path / "full"
    build_trace(
        tmp_path / "ledger",
        out,
        "run-1",
        DetailLevel.FULL,
        None,
        None,
        TOKENS[-1:],
        scrub_text,
        _datasets,
        all_problems=True,
    )
    _, data = verify_trace(out, scrub_text, TOKENS[-1:])
    for name in ("rlvr", "sft", "dpo"):
        assert b'"reasoning_content": "inspect"' in data[f"datasets/{name}.jsonl"]
    secret = "hf_" + "Z" * 24
    target = tmp_path / "unsafe.jsonl"
    TrajectoryExporter.export_rlvr_jsonl([variant(secret)], target)
    assert secret not in target.read_text()
