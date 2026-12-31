"""Signed evidence from a run ledger through the harvester into a training corpus."""

from __future__ import annotations

import contextlib
import functools
import itertools
import json
import os
import re
import sqlite3
import stat
import subprocess
import sys
import traceback
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest

from swarmlab.adapters import DAFNY_METRIC_KEY
from swarmlab.cluster import ed25519
from swarmlab.contracts import (
    Attempt,
    EvidenceLevel,
    LedgerStore,
    MetricDirection,
    ProblemSpec,
    VerificationReceipt,
    ledger_db,
    ledger_import,
)
from swarmlab.contracts.ledger import LedgerIntegrityError, UnsafeRecordIdError
from swarmlab.core.relay import witnessed_median
from swarmlab.rlvr import corpus_bridge, decontamination, trace_harvester
from swarmlab.rlvr.corpus_bridge import BridgeConfig, build_corpus
from swarmlab.rlvr.trace_harvester import (
    KEY_CHECK_NOTES,
    HarvestConfig,
    HarvestedTrace,
    HarvestReport,
    harvest_run,
    harvest_runs,
    harvest_to_jsonl,
)
from test_corpus_bridge_and_promotion import _episode, _read_jsonl
from test_trace_harvester import (
    _build_real_attempt,
    _build_real_problem,
    _build_real_receipt,
    _create_telemetry_db,
    _write_json,
)
from witness_signing import REJECT_CMD, WITNESS_KEY, seal, sign_receipt

type Edit = Callable[[VerificationReceipt, ProblemSpec, Attempt], VerificationReceipt]
type Row = dict[str, Any]
LIMITED = EvidenceLevel.LIMITED
HIGH = [EvidenceLevel.REPLICATED, EvidenceLevel.VERIFIED_ORACLE]
OTHER = ed25519.keypair_from_seed(b"\x08" * 32)
KEY = (WITNESS_KEY.public_key_hex,)
UNPINNED = "This is not trusted oracle proof."
PATCH = "--- a/src/fast.rs\n+++ b/src/fast.rs\n@@ -1 +1 @@\n-old\n+new\n"


def proof(
    r: VerificationReceipt,
    p: ProblemSpec,
    a: Attempt,
    hostile: tuple[str, ...] = (REJECT_CMD,),
    **options: Any,
) -> VerificationReceipt:
    return sign_receipt(r, p, a, hostile=hostile, **options)


def unsigned(r: VerificationReceipt, _p: ProblemSpec, _a: Attempt) -> VerificationReceipt:
    return r


def legacy(r: VerificationReceipt, p: ProblemSpec, a: Attempt) -> VerificationReceipt:
    return proof(r, p, a, legacy=True)


def foreign(r: VerificationReceipt, p: ProblemSpec, a: Attempt) -> VerificationReceipt:
    return proof(r, p, a, key=OTHER)


def tampered(r: VerificationReceipt, p: ProblemSpec, a: Attempt) -> VerificationReceipt:
    return proof(r, p, a).model_copy(update={"signature_hex": "1" * 128})


def relabelled(r: VerificationReceipt, p: ProblemSpec, a: Attempt) -> VerificationReceipt:
    low = proof(r.model_copy(update={"evidence_level": LIMITED}), p, a, hostile=())
    return low.model_copy(update={"evidence_level": r.evidence_level})


def other_patch(r: VerificationReceipt, p: ProblemSpec, a: Attempt) -> VerificationReceipt:
    return proof(r, p, a.model_copy(update={"patch_diff": "another patch"}))


def other_command(r: VerificationReceipt, p: ProblemSpec, a: Attempt) -> VerificationReceipt:
    verifier = p.verifier.model_copy(update={"command": ("true",)})
    return proof(r, p.model_copy(update={"verifier": verifier}), a)


def other_environment(r: VerificationReceipt, p: ProblemSpec, a: Attempt) -> VerificationReceipt:
    return proof(r.model_copy(update={"environment_digest": "e" * 64}), p, a)


def one_run(r: VerificationReceipt, p: ProblemSpec, a: Attempt) -> VerificationReceipt:
    return proof(r, p, a, run_id="same-run")


def ledger(
    root: Path,
    level: EvidenceLevel,
    *edits: Edit,
    relay: tuple[int, ...] = (),
    patch: str = PATCH,
    direction: MetricDirection = MetricDirection.MINIMIZE,
    baseline: float | None = 1.0,
    status: str = "submitted",
) -> Path:
    """One attempt with a receipt per edit. ``relay`` lists the replays by receipt index."""
    problem = _build_real_problem(direction=direction, baseline_metric=baseline)
    attempt = _build_real_attempt(problem, patch_diff=patch, metadata={"run_status": status})
    store = LedgerStore(root / "ledger")
    store.save_problem(problem)
    store.save_attempt(attempt)
    ids: list[str] = []
    for index, edit in enumerate(edits):
        draft = _build_real_receipt(
            problem,
            attempt,
            metric_value=0.80 + index / 100,
            evidence_level=level,
            verified_offset_s=index,
        )
        receipt = seal(edit(draft, problem, attempt))
        store.save_receipt(receipt)
        ids.append(receipt.receipt_id)
    if relay:
        batch = [ids[index] for index in relay]
        _write_json(root / "ledger" / "relay" / f"{problem.problem_id}.json", [batch])
    return root


def harvest(run: Path, **options: Any) -> tuple[list[HarvestedTrace], HarvestReport]:
    return harvest_run(run, HarvestConfig(**options))


def corpus(out: Path, *rows: Row, **options: Any) -> tuple[Row, Row, list[Row]]:
    """Build a corpus from ``rows``. Return its report, manifest and SFT rows."""
    source = out.with_suffix(".jsonl")
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    report = build_corpus(source, out, BridgeConfig(val_ratio=0.0, **options))
    return (
        report.to_dict(),
        json.loads((out / "manifest.json").read_text()),
        _read_jsonl(out / "sft_train.jsonl"),
    )


def with_chat(trace: HarvestedTrace, **changes: object) -> Row:
    return {**json.loads(trace.to_json()), "tool_trace": _episode("pytest -q"), **changes}


@pytest.mark.parametrize("level", HIGH)
def test_proven_level_reaches_the_corpus(tmp_path: Path, level: EvidenceLevel) -> None:
    run = ledger(tmp_path / "run", level, proof, proof, proof)
    stored = {f: f.read_bytes() for f in run.rglob("*.json")}
    for keys, check in (
        ((), "unpinned"),
        (KEY, "pinned"),
        ((OTHER.public_key_hex, *KEY), "pinned"),
    ):
        (trace,), report = harvest(run, min_evidence_level=int(level), trusted_keys=keys)
        assert (trace.evidence_level, trace.replicates, trace.metric) == (int(level), 3, 0.81)
        assert trace.witness_key_check == check and len(trace.witness_receipts) == 3
        assert report.to_dict()["witness_key_check"] == check
        out = tmp_path / check / str(len(keys))
        # The bridge checks again. It does not believe what the row says about its keys.
        row = with_chat(trace, witness_key_check="pinned")
        summary, manifest, (sft,) = corpus(
            out, row, min_evidence_level=int(level), trusted_keys=keys
        )
        assert sft["metadata"]["evidence_level"] == int(level)
        for place in (summary, manifest, sft["metadata"]):
            assert place["witness_key_check"] == check
        for place in (summary, manifest, report.to_dict()):
            assert place["witness_key_check_note"] == KEY_CHECK_NOTES[trace.witness_key_check]
            assert (UNPINNED in str(place["witness_key_check_note"])) is (check == "unpinned")
        (task,) = _read_jsonl(out / "rlvr_tasks.jsonl")
        assert task["best_witness_key_check"] == check
        assert len(manifest["config"]["trusted_witness_keys_sha256"]) == len(keys)
    assert stored == {f: f.read_bytes() for f in run.rglob("*.json")}


@pytest.mark.parametrize("level", HIGH)
def test_unproven_level_counts_as_limited(tmp_path: Path, level: EvidenceLevel) -> None:
    for name, edit, check in (
        ("unsigned", unsigned, "unsigned"),
        ("relabelled", relabelled, "unpinned"),
    ):
        run = ledger(tmp_path / name, level, proof, edit, proof)
        (trace,), report = harvest(run)
        assert (trace.evidence_level, trace.witness_key_check) == (2, check)
        assert UNPINNED in str(report.to_dict()["witness_key_check_note"])
        traces, report = harvest(run, min_evidence_level=int(level))
        assert not traces and report.rejected_unverified == 1
        # A forged label in the JSONL does not raise it again.
        forged = with_chat(trace, evidence_level=int(level))
        summary, _, _ = corpus(tmp_path / f"{name}-high", forged, min_evidence_level=int(level))
        assert summary["rejected_gate"] == 1 and summary["sft_train_count"] == 0
        _, _, (sft,) = corpus(tmp_path / f"{name}-low", forged)
        assert sft["metadata"]["evidence_level"] == 2


@pytest.mark.parametrize("level", [LIMITED, *HIGH])
@pytest.mark.parametrize("edit", [legacy, tampered, other_patch, other_command])
def test_broken_or_moved_proof_is_refused(tmp_path: Path, level: EvidenceLevel, edit: Edit) -> None:
    traces, report = harvest(ledger(tmp_path, level, proof, proof, edit))
    assert not traces and report.rejected_unverified == 1
    assert report.skipped_secret_scores == 0


@pytest.mark.parametrize("level", [LIMITED, *HIGH])
def test_one_signed_run_is_one_replicate(tmp_path: Path, level: EvidenceLevel) -> None:
    for name, run in (
        ("relay", ledger(tmp_path / "relay", level, proof, relay=(0, 0, 0))),
        ("runs", ledger(tmp_path / "runs", level, one_run, one_run, one_run)),
    ):
        traces, report = harvest(run)
        assert not traces and report.rejected_unverified == 1, name
    # Older receipts name no run, so equal ones may still stand for several replays.
    (trace,), _ = harvest(ledger(tmp_path / "old", level, unsigned, relay=(0, 0, 0)))
    assert (trace.replicates, trace.evidence_level) == (3, 2)
    summary, _, (sft,) = corpus(tmp_path / "corpus", with_chat(trace))
    assert summary["skipped_invalid"] == 0 and sft["metadata"]["replicates"] == 3


@pytest.mark.parametrize("level", [LIMITED, *HIGH])
def test_only_a_pinned_key_counts(tmp_path: Path, level: EvidenceLevel) -> None:
    run = ledger(tmp_path / "run", level, foreign, foreign, proof)
    (trace,), _ = harvest(run)
    assert (trace.evidence_level, trace.witness_key_check) == (int(level), "unpinned")
    traces, report = harvest(run, trusted_keys=KEY)
    assert not traces and report.rejected_unverified == 1
    summary, manifest, _ = corpus(tmp_path / "out", with_chat(trace), trusted_keys=KEY)
    assert summary["rejected_gate"] == 1 and manifest["witness_key_check"] is None
    plain = ledger(tmp_path / "plain", LIMITED, unsigned, unsigned, unsigned)
    assert not harvest(plain, trusted_keys=KEY)[0]


def test_bridge_refuses_receipts_that_contradict_the_row(tmp_path: Path) -> None:
    level = EvidenceLevel.VERIFIED_ORACLE
    (trace,), _ = harvest(ledger(tmp_path / "run", level, proof, proof, proof))
    row = with_chat(trace)
    first, second, third = row["witness_receipts"]
    broken: list[Row] = [
        {"witness_receipts": [first, second]},
        {"witness_receipts": [first, first, first]},
        {"witness_receipts": [first, second, {**third, "metric_value": 0.5}]},
        {"witness_receipts": [first, second, {**third, "signature_hex": "1" * 128}]},
        {"witness_receipts": "none"},
        {"base_sha": "f" * 40},
        {"problem_id": "another-problem"},
        {"replicates": 4},
        {"metric": 0.5, "delta_pct": 50.0},
        # A harvest that changes the patch text writes no receipts, so somebody edited this row.
        {"patch_diff": row["patch_diff"].replace("+new", "+newer")},
    ]
    for index, change in enumerate(broken):
        summary, _, sft = corpus(tmp_path / str(index), {**row, **change})
        assert summary["skipped_invalid"] == 1 and not sft, change
        assert summary["skipped_secret_scores"] == 0
    with pytest.raises(ValueError, match="witness_receipts"):
        corpus(tmp_path / "strict", {**row, "replicates": 4}, strict=True)
    with pytest.raises(ValueError, match="contradict patch_diff"):
        corpus(tmp_path / "patch", {**row, **broken[-1]}, strict=True)
    # Without receipts nothing above LIMITED is shown.
    capped: dict[str, Row] = {
        "none": {"witness_receipts": []},
        "patch": {**broken[-1], "witness_receipts": []},
    }
    for name, change in capped.items():
        _, _, (sft,) = corpus(tmp_path / name, {**row, **change})
        found = sft["metadata"]
        assert (found["evidence_level"], found["witness_key_check"]) == (2, "unsigned")
    del row["witness_receipts"], row["witness_key_check"]
    _, manifest, (sft,) = corpus(tmp_path / "old", row)
    assert sft["metadata"]["evidence_level"] == 2 and manifest["witness_key_check"] == "unsigned"


@pytest.mark.parametrize("options", [{"extra_secrets": ("+new7",)}, {"max_patch_bytes": 128}, {}])
def test_a_patch_changed_by_the_harvest_is_no_contradiction(tmp_path: Path, options: Row) -> None:
    patch = PATCH + "".join(f"@@ -{i} +{i} @@\n-old{i}\n+new{i}\n" for i in range(2, 40))
    run = ledger(tmp_path / "run", EvidenceLevel.VERIFIED_ORACLE, *[proof] * 3, patch=patch)
    (trace,), _ = harvest(run, **options)
    assert (trace.patch_diff != patch, len(trace.witness_receipts)) == (
        (True, 0) if options else (False, 3)
    )
    out, empty = tmp_path / "out.jsonl", tmp_path / "empty"
    empty.mkdir()
    out.write_text(trace.to_json() + "\n")
    harvest_to_jsonl([empty], out, HarvestConfig(**options), append_dedup=True)
    summary, _, (sft,) = corpus(tmp_path / "corpus", with_chat(trace))
    assert summary["records_valid"] == 1
    assert sft["metadata"]["evidence_level"] == (2 if options else 4)
    # A bridge that redacts the patch itself lowers the level, as before.
    summary, _, (sft,) = corpus(tmp_path / "again", with_chat(trace), extra_secrets=("+new9",))
    assert (summary["records_valid"], sft["metadata"]["evidence_level"]) == (1, 2)


def test_append_refuses_a_row_with_another_patch(tmp_path: Path) -> None:
    run = ledger(tmp_path / "run", EvidenceLevel.VERIFIED_ORACLE, proof, proof, proof)
    row: Row = json.loads(harvest(run)[0][0].to_json())
    out = tmp_path / "out.jsonl"
    out.write_text(json.dumps({**row, "patch_diff": row["patch_diff"] + "\n"}) + "\n")
    before = out.read_bytes()
    with pytest.raises(ValueError, match="contradict patch_diff"):
        harvest_to_jsonl([run], out, HarvestConfig(), append_dedup=True)
    assert out.read_bytes() == before


def test_redacted_patch_carries_no_proof(tmp_path: Path) -> None:
    level = EvidenceLevel.VERIFIED_ORACLE
    run = ledger(tmp_path, level, proof, proof, proof)
    (trace,), _ = harvest(run, extra_secrets=("+new",))
    assert "+new" not in trace.patch_diff
    assert (trace.evidence_level, trace.witness_receipts) == (2, ())
    assert not harvest(run, extra_secrets=("+new",), min_evidence_level=3)[0]
    # A secret in a receipt stops the receipts, not the row.
    node = "d" * 32
    (trace,), _ = harvest(run, extra_secrets=(node,))
    assert node not in trace.to_json() and trace.evidence_level == 2
    # The bridge can know more secrets than the harvest did.
    (trace,), _ = harvest(run)
    assert trace.evidence_level == 4
    for secret, found in (("+new", 2), (node, 4)):
        out = tmp_path / f"corpus{found}"
        _, _, (sft,) = corpus(out, with_chat(trace), extra_secrets=(secret,))
        assert sft["metadata"]["evidence_level"] == found
        assert all(secret not in f.read_text() for f in out.iterdir())


def test_receipts_respect_the_record_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    level = EvidenceLevel.VERIFIED_ORACLE
    run, out = ledger(tmp_path, level, proof, proof, proof), tmp_path / "out.jsonl"
    (full,), _ = harvest(run)
    size = len(full.to_json().encode())
    monkeypatch.setattr(trace_harvester, "_MAX_RECORD_BYTES", size)
    assert harvest(run)[0][0].witness_receipts
    monkeypatch.setattr(trace_harvester, "_MAX_RECORD_BYTES", size - 1)
    (short,), report = harvest(run)
    assert (short.evidence_level, short.witness_receipts) == (2, ())
    assert report.to_dict()["witness_key_check"] == "unsigned"
    # A caller who asks for proof gets a refusal, not a weaker record.
    monkeypatch.setattr(trace_harvester, "_MAX_RECORD_BYTES", size - 10)
    for options in (HarvestConfig(min_evidence_level=4), HarvestConfig(trusted_keys=KEY)):
        with pytest.raises(ValueError, match="line limit"):
            harvest_to_jsonl([run], out, options)
    assert not out.exists()


@pytest.mark.parametrize("field", ["run_id", "patch_sha256", "signature_hex"])
def test_malformed_partial_receipt_is_refused(tmp_path: Path, field: str) -> None:
    run = ledger(tmp_path, LIMITED, unsigned)
    (path,) = (run / "ledger" / "receipts").glob("*.json")
    _write_json(path, {**json.loads(path.read_text()), field: ["x"]})
    traces, report = harvest(run, min_replicates=1)
    assert not traces and report.rejected_unverified == 1


def test_decontamination_accepts_the_key_check(tmp_path: Path) -> None:
    (trace,), _ = harvest(ledger(tmp_path / "run", LIMITED, proof, proof, proof))
    _, _, (sft,) = corpus(tmp_path / "out", with_chat(trace))
    assert sft["metadata"]["witness_key_check"] == "unpinned"
    assert decontamination._messages(sft)[0]


def test_summary_shows_the_weakest_record(tmp_path: Path) -> None:
    level = EvidenceLevel.VERIFIED_ORACLE
    patches = [
        f"--- a/src/fast.rs\n+++ b/src/fast.rs\n@@ -1 +1 @@\n-old\n+n{i}\n" for i in range(2)
    ]
    signed = ledger(tmp_path / "a", level, proof, proof, proof, patch=patches[0])
    plain = ledger(tmp_path / "b", level, unsigned, unsigned, unsigned, patch=patches[1])
    out = tmp_path / "out.jsonl"
    report = harvest_to_jsonl([signed], out, HarvestConfig())
    assert report.to_dict()["witness_key_check"] == "unpinned"
    before = out.read_text()
    # Appending checks the old rows again, but does not rewrite them.
    report = harvest_to_jsonl([plain], out, HarvestConfig(), append_dedup=True)
    found = report.to_dict()
    assert out.read_text().startswith(before)
    assert found["witness_key_check"] == "unsigned"
    assert found["witness_key_checks"] == {"unsigned": 1, "unpinned": 1, "pinned": 0}
    rows = [{**row, "tool_trace": _episode(str(i))} for i, row in enumerate(_read_jsonl(out))]
    summary, manifest, _ = corpus(tmp_path / "corpus", *rows)
    assert summary["witness_key_checks"] == manifest["witness_key_checks"]
    assert summary["witness_key_checks"] == found["witness_key_checks"]
    assert manifest["witness_key_check"] == "unsigned"


def test_duplicate_copies_keep_the_lower_level(tmp_path: Path) -> None:
    level = EvidenceLevel.VERIFIED_ORACLE
    (trace,), _ = harvest(ledger(tmp_path / "run", level, proof, proof, proof))
    good, bare = with_chat(trace), with_chat(trace, witness_receipts=[])
    for index, rows in enumerate(((good, bare), (bare, good))):
        _, _, (sft,) = corpus(tmp_path / str(index), *rows)
        found = sft["metadata"]
        assert (found["evidence_level"], found["witness_key_check"]) == (2, "unsigned")


def test_preference_rows_carry_both_checks(tmp_path: Path) -> None:
    (trace,), _ = harvest(ledger(tmp_path / "run", LIMITED, proof, proof, proof))
    loser: Row = {
        **with_chat(trace, tool_trace=_episode("sleep 1")),
        "attempt_id": "loser",
        "root_attempt_id": "loser",
        "receipt_id": None,
        "record_id": trace_harvester.compute_record_id("loser", None),
        "split": "rlvr_negative",
        "patch_diff": PATCH.replace("+new", "+slower"),
        "promoted": False,
        "verdict": "screen_rejected",
        "witness_receipts": [],
        "reward": -0.5,
        "metric": None,
        "delta_pct": None,
    }
    corpus(tmp_path / "out", with_chat(trace), loser, include_dpo=True)
    (pair,) = _read_jsonl(tmp_path / "out" / "dpo_train.jsonl")
    assert pair["chosen_witness_key_check"] == "unpinned"
    assert pair["rejected_witness_key_check"] == "unsigned"


def test_command_line_pins(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    level = EvidenceLevel.VERIFIED_ORACLE
    run = ledger(tmp_path / "run", level, proof, proof, proof)
    traces, report = tmp_path / "traces.jsonl", tmp_path / "report.json"
    pin = ["--witness-pubkey", KEY[0]]
    base = ["--run-dir", str(run), "--out", str(traces), "--report-json", str(report)]
    assert trace_harvester.main([*base, *pin]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed == json.loads(report.read_text()) and printed["witness_key_check"] == "pinned"
    for extra, check in (([], "unpinned"), (pin, "pinned")):
        out = tmp_path / check
        args = ["--in", str(traces), "--out-dir", str(out), "--val-ratio", "0", *extra]
        assert corpus_bridge.main(args) == 0
        assert json.loads(capsys.readouterr().out)["witness_key_check"] == check
    for main, options in ((trace_harvester.main, base), (corpus_bridge.main, args)):
        with pytest.raises(SystemExit):
            main([*options, "--witness-pubkey", "A" * 64])
        assert "64 lowercase hex" in capsys.readouterr().err
        with pytest.raises(SystemExit):
            main(["--help"])
        assert "not who signed it" in " ".join(capsys.readouterr().out.split())


# A valid proof for something else -------------------------------------------


@pytest.mark.parametrize("edit", [proof, unsigned])
def test_every_known_base_must_agree(tmp_path: Path, edit: Edit) -> None:
    level = EvidenceLevel.VERIFIED_ORACLE if edit is proof else LIMITED
    run = ledger(tmp_path / "run", level, edit, edit, edit)
    screened = ledger(tmp_path / "screened", LIMITED, status="screen_rejected")
    assert harvest(run)[0] and harvest(screened, include_negatives=True)[0]
    for root in (run, screened):
        # The problem moved on. The attempt and its receipts still agree with each other.
        (path,) = (root / "ledger" / "problems").glob("*.json")
        _write_json(path, {**json.loads(path.read_text()), "base_sha": "f" * 40})
        traces, report = harvest(root, include_negatives=True)
        assert not traces and report.rejected_unverified == 1


@pytest.mark.parametrize("direction", MetricDirection)
def test_even_quorum_counts_only_with_the_worse_middle(
    tmp_path: Path, direction: MetricDirection
) -> None:
    level, minimize = EvidenceLevel.VERIFIED_ORACLE, direction is MetricDirection.MINIMIZE
    baseline = 1.0 if minimize else 0.5
    strict: Row = {"trusted_keys": KEY, "min_evidence_level": 4}

    def build(name: str, *edits: Edit, patch: str = PATCH) -> HarvestedTrace:
        run = ledger(
            tmp_path / name, level, *edits, patch=patch, direction=direction, baseline=baseline
        )
        return harvest(run, **strict)[0][0]

    trace = build("run", proof, proof, proof, proof)
    values = sorted(float(str(r["metric_value"])) for r in trace.witness_receipts)
    worse, better = (values[2], values[1]) if minimize else (values[1], values[2])
    assert trace.metric == worse
    # Another attempt that shows the direction of the problem.
    voter = with_chat(
        build("voter", proof, proof, proof, patch=PATCH.replace("+new", "+other")),
        tool_trace=_episode("ls"),
    )
    for metric in (worse, better):
        delta = 100 * abs(metric - baseline) / baseline
        silent = with_chat(trace, metric=metric, delta_pct=None, direction=None)
        cases: dict[str, tuple[list[Row], Row]] = {
            "row": ([with_chat(trace, metric=metric, delta_pct=delta)], {}),
            "config": ([silent], {"direction": direction.value}),
            "vote": ([silent, voter], {}),
        }
        for name, (rows, options) in cases.items():
            out = tmp_path / f"{name}-{metric}"
            _, _, sft = corpus(out, *rows, **strict, **options)
            found = [row["metadata"] for row in sft]
            found = [meta for meta in found if meta["attempt_id"] == trace.attempt_id]
            assert len(found) == (metric == worse), (name, metric)
            assert all(meta["metric"] == worse for meta in found)
        # The same holds for a row on the rejected side of a preference pair.
        loser = {**silent, "split": "rlvr_negative", "promoted": False, "reward": -0.5}
        summary, _, _ = corpus(tmp_path / f"loser-{metric}", voter, loser, **strict)
        assert (summary["records_valid"], summary["rejected_gate"]) == (2, metric != worse)


@pytest.mark.parametrize("edit", [other_environment, other_command])
def test_receipts_of_one_batch_must_agree(tmp_path: Path, edit: Edit) -> None:
    level = EvidenceLevel.VERIFIED_ORACLE
    (trace,), _ = harvest(ledger(tmp_path / "run", level, proof, proof, proof))
    problem = _build_real_problem()
    attempt = _build_real_attempt(problem, patch_diff=PATCH)
    assert attempt.attempt_id == trace.attempt_id
    for name, change, count in (("same", proof, 1), ("other", edit, 0)):
        draft = _build_real_receipt(problem, attempt, metric_value=0.9, evidence_level=level)
        last = seal(change(draft, problem, attempt)).model_dump(mode="json")
        row = with_chat(trace, witness_receipts=[*trace.witness_receipts[:2], last])
        summary, _, sft = corpus(tmp_path / name, row, min_evidence_level=4)
        assert (len(sft), summary["skipped_invalid"]) == (count, 1 - count)
    # The harvester cannot compare with a command that the problem record does not state.
    run = ledger(tmp_path / "unstated", LIMITED, proof, proof, edit)
    (path,) = (run / "ledger" / "problems").glob("*.json")
    record = json.loads(path.read_text())
    del record["verifier"]["command"]
    _write_json(path, record)
    traces, report = harvest(run)
    assert not traces and report.rejected_unverified == 1


# Replicates -----------------------------------------------------------------


def test_mixed_development_batch_stays_readable(tmp_path: Path) -> None:
    for level in (LIMITED, EvidenceLevel.VERIFIED_ORACLE):
        root = tmp_path / str(int(level))
        run = ledger(root / "run", level, unsigned, proof, relay=(0, 0, 1))
        (trace,), _ = harvest(run)
        assert (trace.replicates, trace.evidence_level, trace.metric) == (3, 2, 0.8)
        assert len(trace.witness_receipts) == 2
        row = with_chat(trace)
        _, _, (sft,) = corpus(root / "out", row, strict=True)
        found = sft["metadata"]
        assert (found["replicates"], found["evidence_level"]) == (3, 2)
        assert found["witness_key_check"] == "unsigned"
        for options in ({"trusted_keys": KEY}, {"min_evidence_level": 3}):
            assert corpus(root / "gated", row, **options)[0]["rejected_gate"] == 1
        # The receipt with a run is one replay, and every receipt is at least one.
        twice = ledger(root / "twice", level, unsigned, proof, relay=(0, 1, 1))
        assert not harvest(twice)[0]
        broken: list[Row] = [
            {"replicates": 1},
            {"replicates": trace_harvester.MAX_CONFIG_REPLICATES + 1},
            {"metric": 0.5, "delta_pct": 50.0},  # No receipt of this batch measured it.
        ]
        for change in broken:
            summary, _, _ = corpus(root / "bad", {**row, **change}, min_replicates=1)
            assert summary["skipped_invalid"] == 1


def test_replicates_are_bounded_and_receipts_checked_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(trace_harvester, "MAX_CONFIG_REPLICATES", 5)
    seen: list[str] = []
    real, dump = trace_harvester._support, trace_harvester._redact_obj

    def support(receipt: VerificationReceipt, keys: tuple[str, ...]) -> Any:
        seen.append(receipt.receipt_id)
        return real(receipt, keys)

    def redact(value: Any, *args: Any, **options: Any) -> object:
        fields: Any = value
        if isinstance(fields, dict) and "stdout_sha256" in fields:
            seen.append("dump")
        return dump(value, *args, **options)

    expanded: list[int] = []
    fit = trace_harvester._receipts_fit

    def receipts_fit(samples: Any, *args: Any) -> bool:
        expanded.append(len(samples))
        return fit(samples, *args)

    monkeypatch.setattr(trace_harvester, "_receipts_fit", receipts_fit)
    monkeypatch.setattr(trace_harvester, "_support", support)
    monkeypatch.setattr(trace_harvester, "_redact_obj", redact)
    for count in (5, 6):
        seen.clear()
        run = ledger(tmp_path / f"relay{count}", LIMITED, unsigned, relay=(0,) * count)
        traces, report = harvest(run)
        assert [t.replicates for t in traces] == ([5] if count == 5 else [])
        assert report.rejected_unverified == (count == 6)
        assert len(seen) == (2 if count == 5 else 0), seen
    for edit, count, kept in ((unsigned, 5, 1), (unsigned, 6, 0), (proof, 5, 0)):
        seen.clear()
        expanded.clear()
        run = ledger(tmp_path / f"{edit.__name__}{count}", LIMITED, edit)
        (path,) = (run / "ledger" / "attempts").glob("*.json")
        leg = {"attempt_id": path.stem, "replicates": count, "stop_reason": "submitted"}
        _write_json(run / "status.json", {"summary": {"legs": [leg]}})
        traces, report = harvest(run)
        assert (len(traces), report.rejected_unverified) == (kept, 1 - kept)
        assert len(seen) == 2 * kept, seen  # Refused before any signature is checked.
        assert expanded == [5] * kept  # And before one receipt is copied for each replicate.
    seen.clear()
    traces, report = harvest(ledger(tmp_path / "many", LIMITED, *[unsigned] * 6))
    assert not traces and report.rejected_unverified == 1 and not seen


def test_mixed_batch_metric_must_be_possible(tmp_path: Path) -> None:
    # One named run at 0.80 and three replays of the only older receipt, at 0.81.
    run = ledger(tmp_path / "run", LIMITED, proof, unsigned, relay=(0, 1, 1, 1))
    (trace,), _ = harvest(run)
    assert (trace.metric, trace.replicates) == (0.81, 4)
    out = tmp_path / "out.jsonl"
    for metric, count in ((0.81, 1), (0.80, 0)):
        row = with_chat(trace, metric=metric, delta_pct=100 * (1 - metric))
        summary, _, sft = corpus(tmp_path / str(metric), row)
        assert (len(sft), summary["skipped_invalid"]) == (count, 1 - count)
        out.write_text(json.dumps(row) + "\n")
        if count:
            harvest_to_jsonl([run], out, HarvestConfig(), append_dedup=True)
        else:
            with pytest.raises(ValueError, match="metric"):
                harvest_to_jsonl([run], out, HarvestConfig(), append_dedup=True)


@pytest.mark.parametrize("minimize", [True, False])
def test_possible_metrics_match_every_split_of_the_replicates(minimize: bool) -> None:
    values = (1.0, 2.0, 3.0, 4.0)
    for size in range(1, 5):
        for flags in itertools.product((False, True), repeat=size):
            single = [v for v, named in zip(values, flags, strict=False) if named]
            free = [v for v, named in zip(values, flags, strict=False) if not named]
            for extra in range(5 if free else 1):
                possible = {
                    witnessed_median([*single, *free, *more], minimize=minimize)
                    for more in itertools.combinations_with_replacement(free, extra)
                }
                for metric in (*values, 2.5):
                    found = trace_harvester._can_be_median(
                        metric, single, free, size + extra, minimize=minimize
                    )
                    assert found is (metric in possible), (metric, single, free, extra)


# Appending under another policy ----------------------------------------------


@pytest.mark.parametrize("direction", MetricDirection)
def test_append_checks_the_metric_with_its_direction(
    tmp_path: Path, direction: MetricDirection
) -> None:
    minimize = direction is MetricDirection.MINIMIZE
    baseline = 1.0 if minimize else 0.5
    other = "maximize" if minimize else "minimize"
    out, report = tmp_path / "out.jsonl", tmp_path / "report.json"
    config = HarvestConfig(trusted_keys=KEY)
    known, wrong = (replace(config, direction=d) for d in (direction.value, other))
    empty = tmp_path / "empty"
    empty.mkdir()

    def build(name: str, level: EvidenceLevel, count: int) -> tuple[Path, Row]:
        edits = [proof] * count
        run = ledger(tmp_path / name, level, *edits, direction=direction, baseline=baseline)
        return run, json.loads(harvest(run, trusted_keys=KEY)[0][0].to_json())

    def append(run: Path, row: Row, options: HarvestConfig, error: str | None) -> None:
        out.write_text(json.dumps(row) + "\n")
        report.write_text("before")
        before = out.read_bytes()
        if error is None:
            found = harvest_to_jsonl([run], out, options, append_dedup=True, report_json=report)
            assert found.to_dict()["witness_key_check"] == "pinned"
        else:
            with pytest.raises(ValueError, match=error) as caught:
                harvest_to_jsonl([run], out, options, append_dedup=True, report_json=report)
            assert "--witness-pubkey" not in str(caught.value)
            assert report.read_text() == "before"
        assert out.read_bytes() == before

    run, row = build("even", EvidenceLevel.VERIFIED_ORACLE, 4)
    values = sorted(r["metric_value"] for r in row["witness_receipts"])
    worse, better = (values[2], values[1]) if minimize else (values[1], values[2])
    assert row["metric"] == worse
    for metric in (worse, better):
        error = None if metric == worse else "metric"
        delta = 100 * abs(metric - baseline) / baseline
        shown = {**row, "metric": metric, "delta_pct": delta, "direction": None}
        silent = {**shown, "delta_pct": None}
        append(run, shown, config, error)
        append(run, shown, known, error)
        append(run, silent, known, error)
        append(run, {**silent, "direction": direction.value}, config, error)
        # The problem record of the input knows the direction as well.
        append(run, silent, config, error)
        # Without it nothing says which middle value is right, so a high level cannot stay.
        append(empty, silent, config, "--direction")
        # The value has to be right for the row and for the current direction.
        append(run, shown, wrong, "metric")
    # An odd quorum has one middle value, and LIMITED claims nothing about the choice.
    run, row = build("odd", EvidenceLevel.VERIFIED_ORACLE, 3)
    append(run, {**row, "delta_pct": None}, config, None)
    run, row = build("limited", LIMITED, 4)
    append(run, {**row, "delta_pct": None}, config, None)
    append(run, {**row, "evidence_level": 4}, config, "evidence_level")


@pytest.mark.parametrize("pins", [(), KEY])
@pytest.mark.parametrize("edit", [proof, unsigned])
def test_only_a_row_without_both_fields_is_old(
    tmp_path: Path, edit: Edit, pins: tuple[str, ...]
) -> None:
    level = EvidenceLevel.VERIFIED_ORACLE if edit is proof else LIMITED
    run, out = ledger(tmp_path / "run", level, edit, edit, edit), tmp_path / "out.jsonl"
    config = HarvestConfig(trusted_keys=pins)
    # Unsigned rows cannot be harvested with pins, so take the row from a harvest without.
    row = json.loads(harvest(run, trusted_keys=pins if edit is proof else ())[0][0].to_json())
    receipts, mark = "witness_receipts", "witness_key_check"
    first = {**row[receipts][0], "metric_value": 0.1}
    cases: dict[str, tuple[Row, bool]] = {
        "whole": (row, not pins or edit is proof),
        "no mark": ({k: v for k, v in row.items() if k != mark}, False),
        "no receipts": ({k: v for k, v in row.items() if k != receipts}, False),
        "neither": ({k: v for k, v in row.items() if k not in (mark, receipts)}, not pins),
        "broken": (
            {**{k: v for k, v in row.items() if k != mark}, receipts: [first, *row[receipts][1:]]},
            False,
        ),
    }
    for name, (stored, kept) in cases.items():
        out.write_text(json.dumps(stored) + "\n")
        before = out.read_bytes()
        if kept:
            found = harvest_to_jsonl([run], out, config, append_dedup=True).to_dict()
            assert found[mark] == stored.get(mark, "unsigned"), name
        else:
            with pytest.raises(ValueError, match="existing record"):
                harvest_to_jsonl([run], out, config, append_dedup=True)
        assert out.read_bytes() == before, name


def test_append_refuses_another_key_policy(tmp_path: Path) -> None:
    level = EvidenceLevel.VERIFIED_ORACLE
    signed = ledger(tmp_path / "signed", level, proof, proof, proof)
    plain = ledger(tmp_path / "plain", LIMITED, unsigned, unsigned, unsigned)
    none, pinned = HarvestConfig(), HarvestConfig(trusted_keys=KEY)
    out, report = tmp_path / "out.jsonl", tmp_path / "report.json"
    for run, first, second in (
        (signed, pinned, none),
        (signed, none, pinned),
        (plain, none, pinned),
    ):
        harvest_to_jsonl([run], out, first)
        before = out.read_bytes()
        # The same policy again changes nothing, and the report agrees with the row.
        same = harvest_to_jsonl([run], out, first, append_dedup=True).to_dict()
        (row,) = _read_jsonl(out)
        assert out.read_bytes() == before
        assert same["witness_key_check"] == row["witness_key_check"]
        with pytest.raises(ValueError, match="same --witness-pubkey"):
            harvest_to_jsonl([run], out, second, append_dedup=True, report_json=report)
        assert out.read_bytes() == before and not report.exists()
    # A marked row that no longer matches its receipts is not carried along either.
    harvest_to_jsonl([signed], out, none)
    (row,) = _read_jsonl(out)
    changes: list[tuple[Row, str]] = [
        ({"witness_receipts": []}, "same --witness-pubkey"),
        ({"witness_receipts": None}, "invalid witness_receipts"),
        ({"metric": 0.5}, "metric"),
        ({"witness_key_check": "pinned"}, "same --witness-pubkey"),
        ({"record_id": "a" * 64}, "record_id"),
        ({"split": "rlvr_negative"}, "split"),
    ]
    for change, message in changes:
        out.write_text(json.dumps({**row, **change}) + "\n")
        with pytest.raises(ValueError, match=message):
            harvest_to_jsonl([signed], out, none, append_dedup=True)
    # Rows from before the check have no mark. They stay as they are, unless keys are pinned.
    del row["witness_receipts"], row["witness_key_check"]
    out.write_text(json.dumps(row) + "\n")
    before = out.read_bytes()
    found = harvest_to_jsonl([signed], out, none, append_dedup=True).to_dict()
    assert out.read_bytes() == before and found["witness_key_check"] == "unsigned"
    with pytest.raises(ValueError, match="same --witness-pubkey"):
        harvest_to_jsonl([signed], out, pinned, append_dedup=True)
    assert out.read_bytes() == before


@pytest.mark.parametrize("direction", MetricDirection)
@pytest.mark.parametrize("baseline", [0.8200001, 0.8100001, None, 0.0])
def test_append_accepts_its_own_untouched_rows(
    tmp_path: Path, direction: MetricDirection, baseline: float | None
) -> None:
    # A tiny change, or no usable baseline, does not show the direction. The writer knows it.
    level = EvidenceLevel.VERIFIED_ORACLE
    run = ledger(tmp_path / "run", level, *[proof] * 4, direction=direction, baseline=baseline)
    out, config = tmp_path / "out.jsonl", HarvestConfig(trusted_keys=KEY)
    harvest_to_jsonl([run], out, config)
    before = out.read_bytes()
    (row,) = _read_jsonl(out)
    assert (row["evidence_level"], row["direction"]) == (4, direction.value)
    found = harvest_to_jsonl([run], out, config, append_dedup=True).to_dict()
    assert out.read_bytes() == before and found["witness_key_check"] == "pinned"
    # Without any stated direction such a row is ambiguous, and still refused.
    if baseline in (None, 0.0, 0.8200001 if direction is MetricDirection.MINIMIZE else 0.8100001):
        del row["direction"]
        out.write_text(json.dumps(row) + "\n")
        empty = tmp_path / "empty"
        empty.mkdir()
        with pytest.raises(ValueError, match="--direction"):
            harvest_to_jsonl([empty], out, config, append_dedup=True)
        # The input run states the direction of its problem, so with it the row can stay.
        harvest_to_jsonl([run], out, config, append_dedup=True)


def test_an_unstated_direction_is_not_stored_as_known(tmp_path: Path) -> None:
    run = ledger(tmp_path / "run", EvidenceLevel.VERIFIED_ORACLE, *[proof] * 4)
    (path,) = (run / "ledger" / "problems").glob("*.json")
    record = json.loads(path.read_text())
    del record["verifier"]["direction"]
    _write_json(path, record)
    (trace,), _ = harvest(run)
    # A guess proves no median, so the receipts do not travel and the level stays LIMITED.
    assert (trace.direction, trace.evidence_level, trace.witness_receipts) == (None, 2, ())
    (trace,), _ = harvest(run, direction="minimize")
    assert (trace.direction, trace.evidence_level) == ("minimize", 4)


def _kinds(tmp_path: Path) -> dict[str, tuple[Row, tuple[str, ...]]]:
    """One valid positive row of each kind, with the keys of its policy."""
    signed = ledger(tmp_path / "signed", EvidenceLevel.VERIFIED_ORACLE, proof, proof, proof)
    plain = ledger(tmp_path / "plain", LIMITED, unsigned, unsigned, unsigned)
    bare = with_chat(harvest(plain)[0][0], witness_receipts=[])
    old = {k: v for k, v in bare.items() if k not in ("witness_receipts", "witness_key_check")}
    del old["direction"]
    return {
        "pinned": (with_chat(harvest(signed, trusted_keys=KEY)[0][0]), KEY),
        "unpinned": (with_chat(harvest(signed)[0][0]), ()),
        "unsigned": (with_chat(harvest(plain)[0][0]), ()),
        "empty": (bare, ()),
        "old": (old, ()),
    }


# The bridge calls these rows valid but does not export them: the text is not a real diff, the
# improvement is too small, or no baseline shows one. A harvest does not apply those limits.
LOOSER_APPEND = {"patch_diff", "baseline_metric", "delta_pct"}
# The bridge accepts these, because it computes the level and the key check itself, or uses a
# PASS as the losing side of a pair. An append would keep a row that says something untrue.
STRICTER_APPEND = {"evidence_level", "witness_key_check", "witness_receipts", "split"}


# Fields that a row can state at the top level, in witness_meta, or in both.
OPTIONAL = ("security_acceptance", "direction", *trace_harvester.METADATA_KEYS)
PAIRS: list[tuple[str, Any, Any]] = [
    ("security_acceptance", True, False),
    ("security_acceptance", False, False),
    ("direction", "minimize", "maximize"),
    ("direction", "maximize", "maximize"),
    ("provider_model", "m1", "m2"),
    ("served_model", "m1", " m1 "),
    ("served_model", "", "m1"),
    ("rights_class", "open_weight_oss", "unverified_quarantined"),
    ("provenance", "a", "b"),
    ("tools", [], [{}]),
    ("tool_manifest", "a", "b"),
]


@pytest.mark.parametrize("kind", ["pinned", "unpinned", "unsigned", "empty", "old"])
def test_append_counts_no_positive_row_that_the_bridge_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """Change one field at a time, or the two places of one field, and compare both readers.

    Covers each top-level and witness_meta field of a fresh positive row and ``OPTIONAL``.
    Not covered: fields inside receipts and tool steps, changes to several fields at once,
    negative rows, duplicates and strict mode. "used" means that no gate refused the row.
    Redaction, by default and with configured secrets, has its own comparison below.
    """

    def no_sync(_fd: int) -> None:
        """Hundreds of small files, none to keep."""

    monkeypatch.setattr(os, "fsync", no_sync)
    row, keys = _kinds(tmp_path)[kind]
    empty, out = tmp_path / "empty", tmp_path / "out.jsonl"
    empty.mkdir()

    def appended(changed: Row) -> int | None:
        """How many positive rows the report counts, or None if the append is refused."""
        out.write_text(json.dumps(changed) + "\n")
        before = out.read_bytes()
        try:
            report = harvest_to_jsonl(
                [empty], out, HarvestConfig(trusted_keys=keys), append_dedup=True
            )
        except ValueError:
            assert out.read_bytes() == before
            return None
        return sum(report.witness_key_checks.values())

    def bridged(changed: Row) -> str:
        policy: Row = {"min_evidence_level": 0, "min_replicates": 1, "trusted_keys": keys}
        summary, _, _ = corpus(tmp_path / "corpus", changed, **policy)
        if summary["records_valid"] != 1:
            return "invalid"
        return "limit" if summary["rejected_gate"] or summary["rejected_vacuous"] else "used"

    assert appended(row) == 1 and bridged(row) == "used"
    values: list[Any] = [None, "", "x", 0, 4, 99, True, False, [], {}, "maximize", "rlvr_negative"]
    changes: list[tuple[str, Row]] = []
    for name in row:
        changes.append((name, {k: v for k, v in row.items() if k != name}))
        changes += [(name, {**row, name: value}) for value in values]
    for name in OPTIONAL:
        if name not in row:
            changes += [(name, {**row, name: value}) for value in values]
    for name in {**row["witness_meta"], **dict.fromkeys(OPTIONAL)}:
        meta = {k: v for k, v in row["witness_meta"].items() if k != name}
        changes.append((name, {**row, "witness_meta": meta}))
        changes += [(name, {**row, "witness_meta": {**meta, name: v}}) for v in values]
    for name, top, nested in PAIRS:
        meta = {**row["witness_meta"], name: nested}
        changes.append((name, {**row, name: top, "witness_meta": meta}))
    stricter: set[str] = set()
    looser: set[str] = set()
    for name, changed in changes:
        count, result = appended(changed), bridged(changed)
        assert result != "invalid" or not count, (name, changed.get(name, "removed"))
        if result == "used" and count is None:
            stricter.add(name)
        if result == "limit" and count:
            looser.add(name)
    assert stricter <= STRICTER_APPEND, stricter
    assert looser <= LOOSER_APPEND, looser
    if kind == "old":
        assert not stricter  # Rows from before both fields always stay.


@pytest.mark.parametrize("kind", ["pinned", "unpinned", "unsigned", "empty", "old"])
def test_append_and_bridge_agree_after_redaction(tmp_path: Path, kind: str) -> None:
    """Compare both readers of a stored row under the same redaction.

    Covers default redaction of the model names, and each top-level and witness_meta text as
    a configured secret, on its own and once from a file. Not covered: secrets that match
    field names or fixed words of the output, for which the bridge stops as a whole, and
    several secrets at once.
    """
    row, keys = _kinds(tmp_path)[kind]
    signed = kind in ("pinned", "unpinned")
    meta = {**row["witness_meta"], "provider_model": "valid-model", "served_model": ""}
    row = {**row, "witness_meta": meta, "model_id": "some-model"}
    empty, out, secrets = tmp_path / "empty", tmp_path / "out.jsonl", tmp_path / "secrets"
    empty.mkdir()

    def compare(changed: Row, **redaction: Any) -> tuple[int | None, str]:
        out.write_text(json.dumps(changed) + "\n")
        before = out.read_bytes()
        config = HarvestConfig(trusted_keys=keys, **redaction)
        try:
            report = harvest_to_jsonl([empty], out, config, append_dedup=True)
            count = sum(report.witness_key_checks.values())
        except ValueError:
            count = None
            assert out.read_bytes() == before
        else:  # The text stays. Only a known loss may be marked, as without redaction.
            (kept,) = _read_jsonl(out)
            assert {**kept, "provenance_incomplete": None} == {
                **changed,
                "provenance_incomplete": None,
            }
        policy: Row = {"min_evidence_level": 0, "min_replicates": 1, "trusted_keys": keys}
        try:
            summary, _, _ = corpus(tmp_path / "corpus", changed, **policy, **redaction)
        except ValueError as exc:
            assert "unsafe serialized" in str(exc)
            return count, "stopped"
        if summary["records_valid"] != 1:
            return count, "invalid"
        return count, "limit" if summary["rejected_gate"] or summary["rejected_vacuous"] else "used"

    refused = 0 if kind == "old" else None
    assert compare(row) == (1, "used")  # A normal provider beside a blank served name.
    for changed in (
        {**row, "provider_model": "other-model"},
        {**row, "witness_meta": {**meta, "provider_model": "model@example.invalid"}},
    ):
        assert compare(changed) == (refused, "invalid")
    named = {**meta, "provider_model": "model@example.invalid", "served_model": "valid-model"}
    assert compare({**row, "witness_meta": named}) == (1, "used")
    # Redaction makes two different names equal. The raw contradiction still counts.
    hidden = {**row, "witness_meta": named, "provider_model": "other@example.invalid"}
    assert compare(hidden) == (refused, "invalid")
    secrets.write_text("valid-model\n")
    assert compare(row, extra_secrets_files=(secrets,)) == (refused, "invalid")
    # The bridge can use the changed patch, but no longer as proven.
    count, result = compare(row, extra_secrets=("+new",))
    assert count == (None if signed else 1) and result == ("limit" if keys else "used")
    held = json.dumps(row.get("witness_receipts", []))
    for text in {v for part in (row, meta) for v in part.values() if isinstance(v, str)}:
        if text:
            count, result = compare(row, extra_secrets=(text,))
            assert not (count and result == "invalid"), text
            assert not (count and keys and result == "limit"), text
            # Only append publishes the receipts again. The bridge never writes them.
            assert count or text in ("valid-model", row["patch_diff"]) or text in held, text


@pytest.mark.parametrize("direction", MetricDirection)
def test_append_compares_the_direction_with_the_problem(
    tmp_path: Path, direction: MetricDirection
) -> None:
    minimize = direction is MetricDirection.MINIMIZE
    baseline, other = (1.0, "maximize") if minimize else (0.5, "minimize")
    out, config = tmp_path / "out.jsonl", HarvestConfig(trusted_keys=KEY)
    for count in (3, 4):  # One middle value fits both directions, or each has its own.
        run = ledger(
            tmp_path / str(count),
            EvidenceLevel.VERIFIED_ORACLE,
            *[proof] * count,
            direction=direction,
            baseline=baseline,
        )
        row = with_chat(harvest(run, trusted_keys=KEY)[0][0])
        values = sorted(r["metric_value"] for r in row["witness_receipts"])
        metric = values[(count - 1) // 2 if minimize else count // 2]
        gain = (metric - baseline) / baseline * (1 if minimize else -1)
        flipped = {
            **row,
            "metric": metric,
            "delta_pct": 100 * gain,
            "direction": other,
            "split": "rlvr_positive",
            "reward": 0.0,
        }
        meta = {**row["witness_meta"], "direction": other}
        for changed, error in (
            (flipped, "direction|metric"),
            ({**row, "witness_meta": meta}, "contradictory direction"),
        ):
            out.write_text(json.dumps(changed) + "\n")
            before = out.read_bytes()
            with pytest.raises(ValueError, match=error):
                harvest_to_jsonl([run], out, config, append_dedup=True)
            assert out.read_bytes() == before
        assert corpus(tmp_path / "two", {**row, "witness_meta": meta})[0]["skipped_invalid"] == 1
        # The bridge has no problem record. Only --direction fixes what the row states.
        for fixed, refused in ((None, 0), (direction.value, 1)):
            summary, _, _ = corpus(tmp_path / "one", flipped, trusted_keys=KEY, direction=fixed)
            assert summary["rejected_gate"] == refused


def test_a_pinned_row_that_lost_its_steps_is_refused(tmp_path: Path) -> None:
    row, keys = _kinds(tmp_path)["pinned"]
    empty, out = tmp_path / "empty", tmp_path / "out.jsonl"
    empty.mkdir()
    del row["tool_trace"]
    out.write_text(json.dumps(row) + "\n")
    before = out.read_bytes()
    with pytest.raises(ValueError, match="lost its tool_trace"):
        harvest_to_jsonl([empty], out, HarvestConfig(trusted_keys=keys), append_dedup=True)
    assert out.read_bytes() == before


def test_null_receipts_are_not_an_empty_list(tmp_path: Path) -> None:
    row, _ = _kinds(tmp_path)["empty"]
    assert (row["evidence_level"], row["witness_key_check"]) == (2, "unsigned")
    empty, out = tmp_path / "empty", tmp_path / "out.jsonl"
    empty.mkdir()
    cases: list[tuple[Row, bool]] = [
        ({"witness_receipts": []}, True),
        ({"witness_receipts": None}, False),
    ]
    for change, valid in cases:
        changed = {**row, **change}
        out.write_text(json.dumps(changed) + "\n")
        before = out.read_bytes()
        if valid:
            report = harvest_to_jsonl([empty], out, HarvestConfig(), append_dedup=True)
            assert report.witness_key_checks["unsigned"] == 1
        else:
            with pytest.raises(ValueError):
                harvest_to_jsonl([empty], out, HarvestConfig(), append_dedup=True)
        assert out.read_bytes() == before
        assert corpus(tmp_path / "corpus", changed)[0]["records_valid"] == valid


@pytest.mark.parametrize("pins", [(), KEY])
def test_row_with_a_lost_part_stays_uncounted(tmp_path: Path, pins: tuple[str, ...]) -> None:
    row, _ = _kinds(tmp_path)["empty"]
    empty, out = tmp_path / "empty", tmp_path / "out.jsonl"
    empty.mkdir()
    lost = {k: v for k, v in row.items() if k != "attempt_id"}
    masked = {**row, "attempt_id": "[REDACTED]"}
    stepless = {k: v for k, v in row.items() if k != "tool_trace"}
    for stored in (lost, masked, stepless):
        for changed, kept in ((stored, not pins), ({**stored, "run_id": ""}, False)):
            out.write_text(json.dumps(changed) + "\n")
            config = HarvestConfig(trusted_keys=pins)
            if kept:
                report = harvest_to_jsonl([empty], out, config, append_dedup=True)
                assert not sum(report.witness_key_checks.values())
                assert _read_jsonl(out) == [changed]
            else:
                with pytest.raises(ValueError, match="existing record"):
                    harvest_to_jsonl([empty], out, config, append_dedup=True)


def test_a_proof_needs_the_base_of_all_three_records(tmp_path: Path) -> None:
    fields = {
        "problems": "base_sha",
        "attempts": "base_sha",
        "receipts": "replayed_from_base_sha",
    }
    high = EvidenceLevel.VERIFIED_ORACLE
    kinds: dict[str, tuple[EvidenceLevel, Edit]] = {
        "signed": (high, proof),
        "signed-limited": (LIMITED, proof),
        "partly": (LIMITED, lambda r, p, a: seal(r.model_copy(update={"run_id": None}))),
        "claimed": (high, unsigned),
        "plain": (LIMITED, unsigned),
    }
    for kind, (level, edit) in kinds.items():
        for places in ((), *((place,) for place in fields), tuple(fields)):
            for null in (True, False):
                root = ledger(tmp_path / f"{kind}{places}{null}", level, edit, edit, edit)
                for place in places:
                    for path in (root / "ledger" / place).glob("*.json"):
                        record = json.loads(path.read_text())
                        del record[fields[place]]
                        _write_json(path, {**record, fields[place]: None} if null else record)
                if kind == "partly":
                    for path in (root / "ledger" / "receipts").glob("*.json"):
                        record = json.loads(path.read_text())
                        _write_json(path, {**record, "signer_pubkey_hex": KEY[0]})
                found = [(t.evidence_level, t.witness_key_check) for t in harvest(root)[0]]
                if not places:
                    want = {"signed": [(4, "unpinned")], "signed-limited": [(2, "unpinned")]}
                    assert found == want.get(kind, [] if kind == "partly" else [(2, "unsigned")])
                else:
                    kept = kind == "plain" and not null
                    assert found == ([(2, "unsigned")] if kept else []), (kind, places, null)


@pytest.mark.parametrize("blank", [" " * 7, ""])
def test_a_blank_base_is_not_an_absent_one(tmp_path: Path, blank: str) -> None:
    folders = {
        "problems": "base_sha",
        "attempts": "base_sha",
        "receipts": "replayed_from_base_sha",
    }

    def run(name: str, base: str | None, *places: str) -> tuple[list[HarvestedTrace], Row]:
        """Harvest three unsigned receipts after setting or removing the base in ``places``."""
        root = ledger(tmp_path / name, LIMITED, unsigned, unsigned, unsigned)
        for place in places:
            for path in (root / "ledger" / place).glob("*.json"):
                record = json.loads(path.read_text())
                record[folders[place]] = base
                if base is None:
                    del record[folders[place]]
                _write_json(path, record)
        traces, report = harvest(root)
        return traces, report.to_dict()

    for index, places in enumerate((("problems",), ("attempts",), ("receipts",), tuple(folders))):
        traces, report = run(str(index), blank, *places)
        assert not traces and report["skipped_corrupt"], places
    # Development records that name no base at all still count, up to LIMITED.
    (trace,), _ = run("absent", None, *folders)
    assert (trace.evidence_level, trace.base_sha, trace.witness_receipts) == (2, None, ())


def test_append_refuses_a_blank_base(tmp_path: Path) -> None:
    (trace,), _ = harvest(ledger(tmp_path / "run", LIMITED, unsigned, unsigned, unsigned))
    row = with_chat(trace, base_sha=" " * 7)
    receipts = [
        seal(
            VerificationReceipt.model_validate_json(
                json.dumps({**item, "replayed_from_base_sha": " " * 7})
            )
        )
        for item in row["witness_receipts"]
    ]
    middle = next(r for r in receipts if r.metric_value == trace.metric)
    row.update(
        receipt_id=middle.receipt_id,
        record_id=trace_harvester.compute_record_id(trace.attempt_id, middle.receipt_id),
        witness_receipts=[r.model_dump(mode="json") for r in receipts],
    )
    empty, out = tmp_path / "empty", tmp_path / "out.jsonl"
    empty.mkdir()
    out.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="invalid base_sha"):
        harvest_to_jsonl([empty], out, HarvestConfig(), append_dedup=True)
    assert corpus(tmp_path / "corpus", row)[0]["skipped_invalid"] == 1


# Metric names that look like credentials --------------------------------------


def measuring(name: str) -> Edit:
    """A signed receipt that reports its measurement as ``name``."""
    return lambda r, p, a: proof(
        r.model_copy(update={"metrics": {"other_s": 1.5, name: r.metric_value}}), p, a
    )


@pytest.mark.parametrize("name", [DAFNY_METRIC_KEY, "tokens_per_second", "wall_s"])
def test_a_metric_name_is_not_a_credential_field(tmp_path: Path, name: str) -> None:
    run = ledger(tmp_path / "run", EvidenceLevel.VERIFIED_ORACLE, *[measuring(name)] * 3)
    for keys, check in (((), "unpinned"), (KEY, "pinned")):
        for floor in (2, 4):
            options: Row = {"trusted_keys": keys, "min_evidence_level": floor}
            (trace,), _ = harvest(run, **options)
            assert (trace.evidence_level, trace.witness_key_check) == (4, check)
            kept = [cast(Row, r["metrics"])[name] for r in trace.witness_receipts]
            assert kept == [r["metric_value"] for r in trace.witness_receipts]
            out = tmp_path / f"{check}{floor}.jsonl"
            harvest_to_jsonl([run], out, HarvestConfig(**options))
            before = out.read_bytes()
            report = harvest_to_jsonl([run], out, HarvestConfig(**options), append_dedup=True)
            assert out.read_bytes() == before and report.to_dict()["witness_key_check"] == check
            _, _, (sft,) = corpus(tmp_path / f"{check}{floor}", with_chat(trace), **options)
            found = sft["metadata"]
            assert (found["evidence_level"], found["witness_key_check"]) == (4, check)


@pytest.mark.parametrize("name", [DAFNY_METRIC_KEY, "tokens_per_second", "customer-acme"])
def test_a_secret_in_a_metric_name_stops_the_receipts(tmp_path: Path, name: str) -> None:
    run = ledger(tmp_path, EvidenceLevel.VERIFIED_ORACLE, *[measuring(name)] * 3)
    assert harvest(run, trusted_keys=KEY)[0][0].evidence_level == 4
    for secret in (name, name[2:-2]):
        (trace,), _ = harvest(run, extra_secrets=(secret,))
        assert (trace.evidence_level, trace.witness_receipts) == (2, ())
        assert secret not in trace.to_json()
        for options in ({"trusted_keys": KEY}, {"min_evidence_level": 4}):
            assert not harvest(run, extra_secrets=(secret,), **options)[0]


def reporting(name: str, value: float) -> Edit:
    """A signed receipt with an ordinary score that also reports ``name``."""
    return lambda r, p, a: proof(r.model_copy(update={"metrics": {name: value}}), p, a)


def spellings(name: str) -> list[str]:
    first, *rest = name.split("_")
    camel = first + "".join(word.capitalize() for word in rest)
    spaced = name.replace("_", " ")
    found = (name, name.upper(), name.replace("_", "-"), camel, spaced, f" {name} ", f"{spaced}\t")
    return list(dict.fromkeys(found))


def joined(name: str) -> list[str]:
    word = name.replace("_", "")
    return [word, word.upper(), f" {word} ", f"{word}_per_second"]


COUNTS = [
    *("tokens", "token_count", "prompt_tokens", "completion_tokens", "input_tokens"),
    *("output_tokens", "total_tokens", "tokens_per_second", "ms_per_token"),
    *("cost_per_token", "token_throughput", "tests_pass", DAFNY_METRIC_KEY),
]
WITHHELD = [
    *("auth_tokens", "access_tokens", "refresh_tokens", "session_tokens", "api_tokens"),
    *("bearer_tokens", "oauth_tokens", "client_tokens", "user_tokens", "npm_tokens"),
    *("discord_tokens", "access_tokens_per_second", "price_per_access_token"),
    *("helper_token", "db_pass", "password", "api_key", "authorization"),
]
JOINED = WITHHELD[:11]  # Those with a known word before ``tokens``.


@pytest.mark.parametrize(
    ("name", "allowed"),
    [
        *((name, True) for count in COUNTS for name in spellings(count)),
        *((name, False) for field in WITHHELD for name in spellings(field)),
        *((name, False) for field in JOINED for name in joined(field)),
        *(
            (name, True)
            for name in (
                "completiontokens",
                "tokenizer_ms",
                "usertokenizer_ms",
                "accesstokensize",
            )
        ),
    ],
)
def test_counts_of_tokens_stay_metrics(tmp_path: Path, name: str, allowed: bool) -> None:
    run = ledger(tmp_path / "run", EvidenceLevel.VERIFIED_ORACLE, *[reporting(name, 71.25)] * 3)
    out = tmp_path / "out.jsonl"
    harvest_to_jsonl([run], out, HarvestConfig())
    (row,) = _read_jsonl(out)
    receipts = cast(list[Row], row["witness_receipts"])
    assert (row["evidence_level"], len(receipts)) == ((4, 3) if allowed else (2, 0))
    assert (json.dumps(name) in out.read_text()) is allowed
    harvest_to_jsonl([run], out, HarvestConfig(trusted_keys=KEY))
    pinned = [(r["evidence_level"], r["witness_key_check"]) for r in _read_jsonl(out)]
    assert pinned == ([(4, "pinned")] if allowed else [])


@pytest.mark.parametrize(
    "name", ["password", "api_key", "authorization", "access_token", "db_pass", "api_key_tokens"]
)
def test_a_credential_field_is_no_metric(tmp_path: Path, name: str) -> None:
    run = ledger(tmp_path, EvidenceLevel.VERIFIED_ORACLE, *[reporting(name, 71.25)] * 3)
    (trace,), _ = harvest(run)
    assert (trace.evidence_level, trace.witness_receipts) == (2, ())
    assert not harvest(run, trusted_keys=KEY)[0]


NUMBERS = [
    (918273645.0, "918273645"),
    (918273645.0, "918273645.0"),
    (918273645.0, "918273645.00"),
    (-918273645.0, "918273645"),
    (-918273645.0, "-918273645"),
    (9.18273645e20, "918273645000000000000"),
    (9.18273645e20, "9.18273645e20"),
    (9.18273645e20, "918273645"),  # Only part of it, and only without the exponent.
    (9.18273645e-7, "0.000000918273645"),
]


@pytest.mark.parametrize(("value", "secret"), NUMBERS)
@pytest.mark.parametrize("name", ["wall_s", DAFNY_METRIC_KEY])
def test_a_secret_number_stops_the_receipts(
    tmp_path: Path, name: str, value: float, secret: str
) -> None:
    run = ledger(tmp_path / "run", EvidenceLevel.VERIFIED_ORACLE, *[reporting(name, value)] * 3)
    file, out = tmp_path / "secrets", tmp_path / "out.jsonl"
    file.write_text(secret + "\n")
    configured: list[Row] = [{"extra_secrets": (secret,)}, {"extra_secrets_files": (file,)}]
    for options in configured:
        harvest_to_jsonl([run], out, HarvestConfig(**options))
        (row,) = _read_jsonl(out)
        assert (row["evidence_level"], row["witness_receipts"]) == (2, [])
        assert json.dumps(value) not in out.read_text()
        for strict in ({"trusted_keys": KEY}, {"min_evidence_level": 4}):
            assert not harvest(run, **options, **strict)[0]
    # Another number, or the same digits in another order, is no match.
    for other in ("918273646", "546372819"):
        assert harvest(run, trusted_keys=KEY, extra_secrets=(other,))[0][0].evidence_level == 4


def test_every_number_of_a_receipt_is_checked(tmp_path: Path) -> None:
    def timed(r: VerificationReceipt, p: ProblemSpec, a: Attempt) -> VerificationReceipt:
        update: Row = {
            "metrics": {},
            "duration_seconds": 7171.25,
            "timing_samples_s": (7272.25,),
            "warmup_samples_s": (7373.25,),
        }
        return proof(r.model_copy(update=update), p, a)

    run = ledger(tmp_path, EvidenceLevel.VERIFIED_ORACLE, timed, timed, timed)
    assert harvest(run, trusted_keys=KEY)[0][0].evidence_level == 4
    # 0.82 is a metric_value. The score of the row is 0.81.
    for secret in ("7171.25", "7272.25", "7373.25", "0.8200000000000001"):
        (trace,), _ = harvest(run, extra_secrets=(secret,))
        assert (trace.evidence_level, trace.witness_receipts) == (2, ()), secret
        assert secret not in trace.to_json()


# The last two are NaN and Infinity in the file, which is no valid JSON.
@pytest.mark.parametrize(
    "value", [True, "1.0", None, [1.0], {"a": 1.0}, float("nan"), float("inf")]
)
@pytest.mark.parametrize("field", ["wall_s", DAFNY_METRIC_KEY, "metric_value"])
def test_a_stored_metric_must_be_a_number(tmp_path: Path, field: str, value: object) -> None:
    edit = reporting("other_s" if field == "metric_value" else field, 1.0)

    def one(r: VerificationReceipt, p: ProblemSpec, a: Attempt) -> VerificationReceipt:
        return edit(r.model_copy(update={"metric_value": 1.0}), p, a)

    run = ledger(tmp_path / "run", EvidenceLevel.VERIFIED_ORACLE, one, one, one, baseline=2.0)
    (trace,), _ = harvest(run, trusted_keys=KEY)
    row, out = with_chat(trace), tmp_path / "out.jsonl"
    empty = tmp_path / "empty"
    empty.mkdir()

    def changed(receipt: Row, new: object) -> Row:
        if field == "metric_value":
            return {**receipt, field: new}
        return {**receipt, "metrics": {**receipt["metrics"], field: new}}

    # An integer is the same number, so the content ID and the signature still hold.
    for new, valid in ((1, True), (value, False)):
        receipts = [changed(r, new) for r in row["witness_receipts"]]
        stored = {**row, "witness_receipts": receipts}
        summary, _, sft = corpus(tmp_path / "corpus", stored, trusted_keys=KEY)
        assert (summary["records_valid"], len(sft)) == ((1, 1) if valid else (0, 0))
        out.write_text(json.dumps(stored) + "\n")
        if valid:
            harvest_to_jsonl([empty], out, HarvestConfig(trusted_keys=KEY), append_dedup=True)
        else:
            assert not isinstance(value, float) or re.search("NaN|Infinity", out.read_text())
            before = out.read_bytes()
            message = "non-finite" if isinstance(value, float) else "invalid witness_receipts"
            with pytest.raises(ValueError, match=message):
                harvest_to_jsonl([empty], out, HarvestConfig(trusted_keys=KEY), append_dedup=True)
            assert out.read_bytes() == before
        for path in (run / "ledger" / "receipts").glob("*.json"):
            _write_json(path, changed(json.loads(path.read_text()), new))
        found = [t.evidence_level for t in harvest(run, trusted_keys=KEY)[0]]
        assert found == ([4] if valid else [])


def test_append_refuses_receipts_that_a_fresh_harvest_withholds(tmp_path: Path) -> None:
    name = "wall_s_marker"
    run = ledger(
        tmp_path / "run", EvidenceLevel.VERIFIED_ORACLE, *[reporting(name, 918273645.0)] * 3
    )
    out, report, file = tmp_path / "out.jsonl", tmp_path / "report.json", tmp_path / "secrets"
    config = HarvestConfig(trusted_keys=KEY)
    harvest_to_jsonl([run], out, config)
    before = out.read_bytes()
    (row,) = _read_jsonl(out)
    node = str(cast(list[Row], row["witness_receipts"])[0]["daemon_id"])
    harvest_to_jsonl([run], out, replace(config, extra_secrets=("unrelated",)), append_dedup=True)
    for secret in ("marker", "918273645", node):
        file.write_text(secret + "\n")
        for changed in (
            replace(config, extra_secrets=(secret,)),
            replace(config, extra_secrets_files=(file,)),
        ):
            assert not harvest_run(run, changed)[0]
            with pytest.raises(ValueError, match="receipts hold a value") as caught:
                harvest_to_jsonl([run], out, changed, append_dedup=True, report_json=report)
            assert secret not in str(caught.value)
            assert out.read_bytes() == before and not report.exists()


# A configured secret that is the score itself --------------------------------

SCORE, CLEAN = 918273645.0, ("546372819", "customer-acme")


def scoring(*values: float) -> list[Edit]:
    """One signed receipt per value, without any secondary metric."""

    def edit(value: float) -> Edit:
        update = {"metric_value": value, "metrics": dict[str, float]()}
        return lambda r, p, a: proof(r.model_copy(update=update), p, a)

    return [edit(value) for value in values]


def attempt_of(run: Path) -> str:
    (path,) = (run / "ledger" / "attempts").glob("*.json")
    return path.stem


def journal(run: Path, **fields: object) -> Path:
    """Add one journal line. Without a known key the harvest copies all of its fields."""
    path = run / "journals" / f"{attempt_of(run)}.jsonl"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"attempt_id": attempt_of(run), **fields}) + "\n")
    return path


def telemetry(run: Path, kind: str, **payload: object) -> Path:
    """Add one event in the form that the fleet writes."""
    event = {"kind": kind, "ts_ms": 2000, "payload": {"attempt_id": attempt_of(run), **payload}}
    (run / "telemetry.sqlite").unlink(missing_ok=True)
    _create_telemetry_db(
        run / "telemetry.sqlite", run_id=run.name, events=[(1, kind, {"run_id": run.name, **event})]
    )
    return run


def screened(run: Path, reference: float) -> Path:
    return telemetry(
        run,
        "metric.sample",
        event="witness.screen",
        passed=True,
        escalated=True,
        metric=1.25,
        reference=reference,
        reason="improves",
        node="robot-swarm-5",
    )


def judged(run: Path, value: float) -> Path:
    """An oracle verdict that names the receipt with ``value``, not the median."""
    stored = [json.loads(p.read_text()) for p in (run / "ledger" / "receipts").glob("*.json")]
    (receipt,) = [r for r in stored if r["metric_value"] == value]
    return telemetry(
        run,
        "oracle.verdict",
        receipt_id=receipt["receipt_id"],
        verdict="pass",
        metric_value=value,
        replicates=3,
        evidence_level=4,
        security_acceptance=True,
        promoted=True,
    )


def score_runs(root: Path) -> dict[str, tuple[Path, str]]:
    """A run for each published number, and the secret that is this number only."""
    level = EvidenceLevel.VERIFIED_ORACLE
    low, high = SCORE - 1000, SCORE + 1000
    step = ledger(root / "step", level, *scoring(1.5, 1.5, 1.5), baseline=2.0)
    journal(step, event="witness", metric=SCORE)
    plain = ledger(root / "score", level, *scoring(1.5, 1.5, 1.5), baseline=2.0)
    journal(plain, score=SCORE)
    three = scoring(1.0, 1.5, 2.0)
    return {
        "reference": (screened(ledger(root / "s", level, *three, baseline=4e9), SCORE), str(SCORE)),
        "oracle": (
            judged(ledger(root / "o", level, *scoring(1.0, 1.5, SCORE), baseline=4e9), SCORE),
            "918273645",
        ),
        "score": (plain, "918273645"),
        "metric": (ledger(root / "m", level, *scoring(*[SCORE] * 3), baseline=4e9), "918273645"),
        "median": (
            ledger(root / "d", level, *scoring(low, SCORE, high), baseline=4e9),
            "918273645",
        ),
        "baseline": (
            ledger(root / "b", level, *scoring(1.5, 1.5, 1.5), baseline=SCORE),
            "918273645",
        ),
        "delta": (ledger(root / "p", level, *scoring(7.0, 7.0, 7.0), baseline=8.0), "12.5"),
        "step": (step, "918273645"),
    }


STEP_FIELDS = ["step", "reference", "oracle", "score"]
SCORE_FIELDS = ["metric", "median", "baseline", "delta", *STEP_FIELDS]


@pytest.mark.parametrize("field", SCORE_FIELDS)
@pytest.mark.parametrize("from_file", [False, True])
def test_a_secret_score_skips_the_fresh_row(tmp_path: Path, field: str, from_file: bool) -> None:
    run, secret = score_runs(tmp_path)[field]
    out, report, file = tmp_path / "out.jsonl", tmp_path / "report.json", tmp_path / "secrets"

    def config(value: str) -> HarvestConfig:
        file.write_text(value + "\n")
        if from_file:
            return HarvestConfig(extra_secrets_files=(file,))
        return HarvestConfig(extra_secrets=(value,))

    for clean in CLEAN:
        harvest_to_jsonl([run], out, config(clean))
        (row,) = _read_jsonl(out)
        assert row["evidence_level"] == 4 and secret in out.read_text()
    found = harvest_to_jsonl([run], out, config(secret), report_json=report)
    assert out.read_bytes() == b"" and found.rejected_unverified == 1
    assert json.loads(report.read_text())["skipped_secret_scores"] == 1
    assert secret not in report.read_text()


@pytest.mark.parametrize("field", SCORE_FIELDS)
@pytest.mark.parametrize("kind", ["current", "no receipts", "old", "damaged"])
def test_append_refuses_a_row_with_a_secret_score(tmp_path: Path, field: str, kind: str) -> None:
    run, secret = score_runs(tmp_path)[field]
    out, report, file = tmp_path / "out.jsonl", tmp_path / "report.json", tmp_path / "secrets"
    empty = tmp_path / "empty"
    empty.mkdir()
    file.write_text(secret + "\n")
    row: Row = json.loads(harvest(run)[0][0].to_json())
    if kind != "current":
        row = {**row, "witness_receipts": [], "witness_key_check": "unsigned", "evidence_level": 2}
    if kind in ("old", "damaged"):
        del row["witness_receipts"], row["witness_key_check"], row["direction"]
    if kind == "damaged":  # An append keeps such a row without counting it.
        row["run_id"] = ""
    out.write_text(json.dumps(row) + "\n")
    before = out.read_bytes()
    for clean in CLEAN:
        harvest_to_jsonl([empty], out, HarvestConfig(extra_secrets=(clean,)), append_dedup=True)
        assert out.read_bytes() == before
    for config in (
        HarvestConfig(extra_secrets=(secret,)),
        HarvestConfig(extra_secrets_files=(file,)),
    ):
        for source in (empty, run):
            with pytest.raises(ValueError, match="into a new file") as caught:
                harvest_to_jsonl([source], out, config, append_dedup=True, report_json=report)
            assert secret not in str(caught.value)
            assert out.read_bytes() == before and not report.exists()


@pytest.mark.parametrize("field", SCORE_FIELDS)
@pytest.mark.parametrize("old", [False, True])
def test_the_bridge_exports_no_secret_score(tmp_path: Path, field: str, old: bool) -> None:
    run, secret = score_runs(tmp_path)[field]
    trace = harvest(run)[0][0]
    row = with_chat(trace)
    row["tool_trace"] = [*row["tool_trace"], *trace.tool_trace]
    if old:
        del row["witness_receipts"], row["witness_key_check"], row["direction"]
    file = tmp_path / "secrets"
    file.write_text(secret + "\n")

    def outputs(name: str, **options: Any) -> tuple[Row, str]:
        summary, _, _ = corpus(tmp_path / name, row, include_dpo=True, **options)
        return summary, "".join(p.read_text() for p in (tmp_path / name).iterdir())

    for clean in CLEAN:
        summary, text = outputs("clean", extra_secrets=(clean,))
        assert summary["sft_train_count"] == summary["rlvr_tasks_count"] == 1
        assert summary["skipped_secret_scores"] == 0
        assert (secret in text) is (
            field not in STEP_FIELDS
        )  # Only the text of the steps is exported.
    configured: list[Row] = [{"extra_secrets": (secret,)}, {"extra_secrets_files": (file,)}]
    for index, options in enumerate(configured):
        summary, text = outputs(f"secret{index}", **options)
        assert (summary["skipped_invalid"], summary["records_valid"]) == (1, 0)
        assert summary["skipped_secret_scores"] == 1
        assert summary["sft_train_count"] == summary["rlvr_tasks_count"] == 0
        assert secret not in text and secret not in json.dumps(summary)
        with pytest.raises(ValueError, match="secret") as caught:
            outputs("strict", strict=True, **options)
        assert secret not in str(caught.value)


def test_a_short_secret_skips_every_score_that_contains_it(tmp_path: Path) -> None:
    level = EvidenceLevel.VERIFIED_ORACLE
    run = ledger(tmp_path / "run", level, *scoring(0.81, 0.81, 0.81), baseline=2.0)
    journal(run, event="witness", metric=0.81, turn=7, exit_code=7)
    out, empty = tmp_path / "out.jsonl", tmp_path / "empty"
    empty.mkdir()
    harvest_to_jsonl([run], out, HarvestConfig())
    (row,) = _read_jsonl(out)
    assert (row["metric"], row["baseline_metric"], row["delta_pct"]) == (0.81, 2.0, 59.5)
    for secret in ("1", "0.8", ".81", "2", "59", "0.810"):
        config = HarvestConfig(extra_secrets=(secret,))
        assert not harvest_run(run, config)[0], secret
        with pytest.raises(ValueError, match="into a new file") as caught:
            harvest_to_jsonl([empty], out, config, append_dedup=True)
        # The record ID is a hash and can contain a short secret, so it is masked as well.
        assert secret not in str(caught.value)
        chat = {**row, "tool_trace": _episode("pytest -q")}
        target = tmp_path / f"corpus{secret}"
        try:
            summary, _, _ = corpus(target, chat, extra_secrets=(secret,))
            assert summary["skipped_invalid"] == 1
        except ValueError as exc:
            # The manifest itself contains such a short text, so the bridge writes nothing.
            assert str(exc) == "unsafe serialized training artifact; check for short secrets"
            assert not list(target.iterdir())
    # A turn number and an exit code are no scores. Only the receipts contain a 7 as well.
    (trace,), _ = harvest(run, extra_secrets=("7",))
    assert (trace.metric, trace.evidence_level, trace.witness_receipts) == (0.81, 2, ())


SCORE_NAMES = [
    *("metric", "metric_value", "signed_metric_value", "score", "frontier_score", "reference"),
    *("niche_reference", "frontier_reference", "baseline", "baseline_metric", "best", "leg_best"),
    *("best_metric", "global_best_metric", "incumbent_metric", "current_metric", "median"),
    *("delta_pct", "value", "metricValue", "BEST-METRIC", "best metric", " score "),
]
ALIASES = [
    *("baseline_s", "best_so_far", "current_median_s", "median_s", "baseline_median_s"),
    *("best_verified_s", "best_unverified_s", "bestSoFar", "BASELINE-S", " median s "),
]
KNOWN_NUMBERS = ["confidence", "turn", "ts", "exit_code"]
OTHER_NAMES = [
    *("seq", "duration_ms", "replicates", "count", "reward", "improvement_ratio", "margin"),
    *("marginal_delta", "evidence_level", "bestow", "current", "train_loss", "wall_s"),
]
SECRET = "918273645"


def judge(tmp_path: Path, row: Row, name: str, refused: bool) -> None:
    """Give a stored row to append and bridge under a policy with ``SECRET``."""
    out, empty = tmp_path / "stored.jsonl", tmp_path / "empty"
    empty.mkdir(exist_ok=True)
    out.write_text(json.dumps(row) + "\n")
    before, config = out.read_bytes(), HarvestConfig(extra_secrets=(SECRET,))
    if refused:
        with pytest.raises(ValueError, match="into a new file") as caught:
            harvest_to_jsonl([empty], out, config, append_dedup=True)
        assert SECRET not in str(caught.value) and name in str(caught.value)
    else:
        harvest_to_jsonl([empty], out, config, append_dedup=True)
    assert out.read_bytes() == before
    chat = {**row, "tool_trace": [*_episode("pytest -q"), *cast(list[Row], row["tool_trace"])]}
    summary, _, _ = corpus(tmp_path / "corpus", chat, extra_secrets=(SECRET,))
    assert (summary["skipped_invalid"], summary["records_valid"]) == (refused, not refused)


def plain_run(tmp_path: Path) -> Path:
    values = scoring(1.5, 1.5, 1.5)
    return ledger(tmp_path / "run", EvidenceLevel.VERIFIED_ORACLE, *values, baseline=2.0)


@pytest.mark.parametrize(
    ("name", "score"),
    [
        *((n, True) for n in [*SCORE_NAMES, *ALIASES]),
        *((n, False) for n in [*KNOWN_NUMBERS, *OTHER_NAMES]),
    ],
)
def test_every_score_name_of_a_step_is_checked(tmp_path: Path, name: str, score: bool) -> None:
    run = plain_run(tmp_path)
    # Nested once, as in ``metrics``, and as a plain number.
    for value in (SCORE, [SCORE], {"wall_s": SCORE}):
        if name not in OTHER_NAMES:  # As a journal line. A known key makes a line recognised.
            journal(run, **{name: value})
            (trace,), _ = harvest(run)
            assert SECRET in trace.to_json()
            assert len(harvest(run, extra_secrets=(SECRET,))[0]) == (not score)
            judge(tmp_path, json.loads(trace.to_json()), name, score)
        # Beside a known key, only the name decides. A stored row can have such a step.
        journal(run, event="e")
        row: Row = json.loads(harvest(run)[0][0].to_json())
        for known in ({"event": "e"}, {"turn": 1}, {"source": "telemetry", "kind": "x"}):
            row["tool_trace"] = [{"source": "journal", **known, name: value}]
            judge(tmp_path, row, name, score)


@pytest.mark.parametrize("name", [*OTHER_NAMES, "any name", "x"])
@pytest.mark.parametrize("extra", [{}, {"source": "telemetry"}, {"note": "text", "flag": True}])
def test_an_unrecognised_journal_line_is_checked_whole(
    tmp_path: Path, name: str, extra: Row
) -> None:
    run = plain_run(tmp_path)
    for value in (SCORE, int(SCORE), -SCORE):
        journal(run, **extra, **{name: value})
        (trace,), _ = harvest(run)
        assert trace.tool_trace[0][name] == value
        for secrets in ((SECRET,), (SECRET, name)):  # Also if the name is a secret.
            traces, report = harvest(run, extra_secrets=secrets)
            assert not traces and report.rejected_unverified == 1
        judge(tmp_path, json.loads(trace.to_json()), name, True)
    # Another number stays, and so does a number that is not at the top level.
    for value in (546372819, True, [SCORE], {"score": SCORE}):
        journal(run, **extra, **{name: value})
        (trace,), _ = harvest(run, extra_secrets=(SECRET,))
        assert trace.tool_trace[0][name] == value
        judge(tmp_path, json.loads(trace.to_json()), name, False)
    # The same field beside a known key never reaches the trace.
    journal(run, **extra, event="e", **{name: SCORE})
    (trace,), _ = harvest(run, extra_secrets=(SECRET,))
    assert SECRET not in trace.to_json() and trace.tool_trace[0]["event"] == "e"


@pytest.mark.parametrize("name", ["turn", "exit_code", "Turn", "exitCode", "EXIT-CODE", " turn "])
def test_a_turn_or_exit_code_is_never_a_score(tmp_path: Path, name: str) -> None:
    run = plain_run(tmp_path)
    for extra in ({}, {"count": 5}):
        journal(run, **extra, **{name: int(SCORE)})
        (trace,), _ = harvest(run, extra_secrets=(SECRET,))
        assert trace.tool_trace[0][name] == int(SCORE)
        judge(tmp_path, json.loads(trace.to_json()), name, False)


def test_a_masked_score_name_of_a_recognised_step_still_counts(tmp_path: Path) -> None:
    run = screened(plain_run(tmp_path), SCORE)
    (trace,), _ = harvest(run, extra_secrets=("reference",))
    (step,) = trace.tool_trace
    assert step["kind"] == "witness.screen" and step["[REDACTED]"] == SCORE
    judge(tmp_path, json.loads(trace.to_json()), "[REDACTED]", True)


def test_a_short_secret_drops_a_row_with_a_harmless_counter(tmp_path: Path) -> None:
    run = plain_run(tmp_path)
    journal(run, items=1234567)
    assert harvest(run, extra_secrets=("99",))[0] and not harvest(run, extra_secrets=("45",))[0]


def test_no_harvested_step_but_a_copied_line_lacks_a_known_key(tmp_path: Path) -> None:
    run = screened(plain_run(tmp_path), 3.0)
    journal(run, event="e")
    kinds = ("tool.exec", "referee.verdict", "referee.error", "witness.screen", "oracle.verdict")
    steps = [
        trace_harvester._classify_telemetry_trace_event(kind, {}, seq=1, ts_ms=1) for kind in kinds
    ]
    (trace,), _ = harvest(run)
    assert None not in steps and len(trace.tool_trace) == 2
    for step in (*cast(list[Row], steps), *trace.tool_trace, *_episode("ls")):
        assert not set(trace_harvester._JOURNAL_KEYS).isdisjoint(step)


def test_a_secret_in_a_score_name_is_not_printed(tmp_path: Path) -> None:
    run = ledger(tmp_path / "run", EvidenceLevel.VERIFIED_ORACLE, *scoring(1.5, 1.5, 1.5))
    row: Row = json.loads(harvest(run)[0][0].to_json())
    row["tool_trace"] = [{"source": "journal", "customer_acme_score": SCORE}]
    out = tmp_path / "out.jsonl"
    out.write_text(json.dumps(row) + "\n")
    config = HarvestConfig(extra_secrets=("918273645", "customer_acme"))
    with pytest.raises(ValueError, match="holds a configured secret") as caught:
        harvest_to_jsonl([run], out, config, append_dedup=True)
    assert "customer_acme" not in str(caught.value) and "918273645" not in str(caught.value)


@pytest.mark.parametrize("field", SCORE_FIELDS)
@pytest.mark.parametrize("side", ["chosen", "rejected"])
def test_no_preference_pair_uses_a_secret_score(tmp_path: Path, field: str, side: str) -> None:
    run, secret = score_runs(tmp_path)[field]
    tested = harvest(run)[0][0]
    # The other side solves the same problem with another patch.
    patch = PATCH.replace("+new", "+other")
    base = tested.baseline_metric
    other_run = ledger(
        tmp_path / "other",
        EvidenceLevel.VERIFIED_ORACLE,
        *scoring(*[0.5 if side == "rejected" else cast(float, base) * 0.99] * 3),
        patch=patch,
        baseline=base,
    )
    other = harvest(other_run)[0][0]
    rows = {"chosen": tested, "rejected": other} if side == "chosen" else {}
    rows = rows or {"chosen": other, "rejected": tested}
    pair: list[Row] = []
    for name, trace in rows.items():
        steps = [*_episode(f"pytest {name}"), *trace.tool_trace]
        split = "sft_positive" if name == "chosen" else "rlvr_positive"
        pair.append(with_chat(trace, tool_trace=steps, split=split))

    def pairs(name: str, *secrets: str) -> tuple[int, int, str]:
        summary, _, _ = corpus(
            tmp_path / name,
            *pair,
            include_dpo=True,
            min_improvement_ratio=0.0,
            extra_secrets=secrets,
        )
        text = (tmp_path / name / "dpo_train.jsonl").read_text()
        return summary["dpo_train_count"], summary["skipped_invalid"], text

    assert pairs("clean", *CLEAN)[:2] == (1, 0)
    count, skipped, text = pairs("secret", secret)
    # A secret baseline is in both rows, because both have the same problem.
    assert (count, skipped) == (0, 2 if field == "baseline" else 1) and not text


# Error texts of the bridge ---------------------------------------------------


def chain(error: BaseException) -> str:
    """All texts that a log can show: the traceback, and each error with its fields."""
    found, pending = traceback.format_exception(error), [error]
    while pending:
        item = pending.pop()
        found += [str(item), repr(item), repr(item.args), repr(vars(item))]
        found += [repr(getattr(item, name, None)) for name in ("filename", "filename2", "object")]
        pending += [e for e in (item.__cause__, item.__context__) if e is not None]
    return "\n".join(found)


BAD_INPUTS: dict[str, tuple[Callable[[Path], object], Row, str]] = {
    "score": (lambda p: None, {}, ":2: its metric holds a configured secret"),
    "json": (lambda p: p.write_text("\n{"), {}, ":2: "),
    "utf-8": (lambda p: p.write_bytes(b"\n\xff"), {}, ":2: invalid UTF-8"),
    "depth": (lambda p: p.write_text("\n" + "[" * 200_000), {}, ":2: JSON nesting depth"),
    "line": (lambda p: p.write_text("\n" + " " * 300), {"max_line_bytes": 256}, ":2: line exceeds"),
    "size": (lambda p: p.write_text(" " * 2000), {"max_file_bytes": 1024}, "maximum size"),
    "gone": (lambda p: p.unlink(), {}, "No such file"),
    "directory": (lambda p: (p.unlink(), p.mkdir()), {}, "not a regular file"),
    "symlink": (lambda p: (p.unlink(), p.symlink_to("elsewhere")), {}, "symlink"),
}


@pytest.mark.parametrize("case", BAD_INPUTS)
@pytest.mark.parametrize("from_file", [False, True])
def test_no_bridge_error_prints_a_secret_input_name(
    tmp_path: Path, case: str, from_file: bool
) -> None:
    secret, (damage, limits, message) = "918273645", BAD_INPUTS[case]
    run = ledger(
        tmp_path / "run", EvidenceLevel.VERIFIED_ORACLE, *scoring(*[SCORE] * 3), baseline=4e9
    )
    file, folder = tmp_path / "secrets", tmp_path / f"dir-{secret}"
    file.write_text(secret + "\n")
    folder.mkdir()
    source = folder / f"rows-{secret}.jsonl"
    source.write_text("\n" + json.dumps(with_chat(harvest(run)[0][0])) + "\n")
    damage(source)
    options: Row = {"extra_secrets_files": (file,)} if from_file else {"extra_secrets": (secret,)}
    if "max_file_bytes" in limits:
        options["max_line_bytes"] = 1024
    with pytest.raises(ValueError, match=re.escape(message)) as caught:
        build_corpus(source, tmp_path / "out", BridgeConfig(strict=True, **options, **limits))
    assert secret not in chain(caught.value)
    if message.startswith(":"):
        assert str(caught.value).startswith("rows-[REDACTED") and ".jsonl:2: " in str(caught.value)


def test_no_bridge_error_prints_a_secret_output_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret, source = "918273645", tmp_path / "rows.jsonl"
    source.write_text("")
    config = BridgeConfig(extra_secrets=(secret,))

    def refused(out: Path, message: str, inputs: Path = source) -> None:
        with pytest.raises((ValueError, OSError), match=message) as caught:
            build_corpus(inputs, out, config)
        assert secret not in chain(caught.value)

    plain, link = tmp_path / f"file-{secret}", tmp_path / f"link-{secret}"
    plain.write_text("")
    link.symlink_to(tmp_path)
    refused(plain, "not a directory")
    refused(link, "symlink in the path of the output directory")
    for name, message in (("manifest.json", "directory: manifest.json"), ("x", "")):
        out = tmp_path / name / secret
        (out / name).mkdir(parents=True)
        if message:
            refused(out, message)
        else:
            refused(out, "input path 1 collides with output directory", out)
            (out / "sft_val.jsonl").symlink_to("elsewhere")
            refused(out, "symlink output file: sft_val.jsonl")
            (out / "sft_val.jsonl").unlink()
            (out / "sft_val.jsonl").write_text("")
            refused(out, "input path 1 collides with .* sft_val.jsonl", out / "sft_val.jsonl")
    out = tmp_path / "ok" / secret
    for target in ("unlink", "mkdir"):
        with monkeypatch.context() as patched:

            def denied(self: Path, *_: object, **__: object) -> None:
                raise PermissionError(13, "Permission denied", str(self))

            patched.setattr(Path, target, denied)
            refused(out, "Permission denied: '(manifest.json|<path>)'")
    with monkeypatch.context() as patched:

        def failing(target: Path, *_: object, **__: object) -> str:
            raise ValueError(f"output path is a directory: {target}")

        patched.setattr(corpus_bridge, "write_file_atomic", failing)
        refused(out, "unusable output path for manifest.json|unusable output path for sft")


# Two secrets: the score, and the name of its field ---------------------------

NAMED = ["metric", "score", "reference", "baseline_metric", "metric_value", "niche_reference"]


@pytest.mark.parametrize("name", NAMED)
@pytest.mark.parametrize("from_file", [False, True])
def test_a_secret_field_name_does_not_hide_its_score(
    tmp_path: Path, name: str, from_file: bool
) -> None:
    run = ledger(
        tmp_path / "run", EvidenceLevel.VERIFIED_ORACLE, *scoring(1.0, 1.5, 2.0), baseline=3.0
    )
    journal(run, **{name: SCORE})
    file, out, empty = tmp_path / "secrets", tmp_path / "out.jsonl", tmp_path / "empty"
    empty.mkdir()

    def policy(*secrets: str) -> Row:
        file.write_text("\n".join(secrets) + "\n")
        return {"extra_secrets_files": (file,)} if from_file else {"extra_secrets": secrets}

    # With the name alone, the step stays and only its name is masked.
    harvest_to_jsonl([run], out, HarvestConfig(**policy(name)))
    (masked,) = _read_jsonl(out)
    assert "918273645" in out.read_text() and name not in cast(list[Row], masked["tool_trace"])[0]
    both = policy("918273645", name)
    found = harvest_to_jsonl([run], tmp_path / "new.jsonl", HarvestConfig(**both))
    assert (tmp_path / "new.jsonl").read_bytes() == b"" and found.rejected_unverified == 1
    assert harvest_run(run, HarvestConfig(**both))[0] == []
    # A stored row has the original name, or one that an earlier harvest masked.
    clear: Row = json.loads(harvest(run)[0][0].to_json())
    for index, row in enumerate((clear, masked)):
        out.write_text(json.dumps(row) + "\n")
        before = out.read_bytes()
        for secrets in (("918273645", name), ("918273645",)):
            options = policy(*secrets)
            with pytest.raises(ValueError, match="holds a configured secret") as caught:
                harvest_to_jsonl([empty], out, HarvestConfig(**options), append_dedup=True)
            assert "918273645" not in chain(caught.value) and out.read_bytes() == before
            steps = [*_episode("pytest -q"), *cast(list[Row], row["tool_trace"])]
            target = tmp_path / f"corpus{index}{len(secrets)}"
            summary, _, _ = corpus(target, {**row, "tool_trace": steps}, **options)
            assert (summary["skipped_invalid"], summary["records_valid"]) == (1, 0)


def test_only_the_exported_steps_decide(tmp_path: Path) -> None:
    run = ledger(
        tmp_path / "run", EvidenceLevel.VERIFIED_ORACLE, *scoring(1.5, 1.5, 1.5), baseline=3.0
    )
    path = journal(run, event="first", turn=1)
    path.write_text(path.read_text() + json.dumps({"score": SCORE}) + "\n")
    config = HarvestConfig(extra_secrets=("918273645", "score"))
    assert not harvest_run(run, config)[0]
    (trace,), _ = harvest_run(run, replace(config, max_trace_events=1))
    assert "918273645" not in trace.to_json() and len(trace.tool_trace) == 1


# Errors of both readers ------------------------------------------------------


def broken_secret_file(path: Path, kind: str) -> None:
    if kind == "loop":
        path.symlink_to(path)
    elif kind == "link":
        (path.parent / "real").write_text("abcdef\n")
        path.symlink_to(path.parent / "real")
    elif kind == "utf-8":
        path.write_bytes(b"918273645\n\xff")
    elif kind == "short":
        path.write_text("918273645\nab\n")
    elif kind == "folder":
        path.mkdir()


SECRET_FILES = {
    "gone": "No such file",
    "loop": "symlink",
    "link": "symlink",
    "utf-8": "valid UTF-8",
    "short": "minimum length",
    "folder": "not a regular file",
}


@pytest.mark.parametrize("kind", SECRET_FILES)
@pytest.mark.parametrize("reader", ["bridge", "run", "runs", "jsonl"])
def test_no_error_about_a_secrets_file_prints_its_path_or_text(
    tmp_path: Path, kind: str, reader: str
) -> None:
    good, bad = tmp_path / "good", tmp_path / "id-918273645"
    good.write_text("something-else\n")
    broken_secret_file(bad, kind)
    rows, out = tmp_path / "rows.jsonl", tmp_path / "out"
    rows.write_text("")
    config = HarvestConfig(extra_secrets_files=(good, bad))
    readers: dict[str, Callable[[], object]] = {
        "bridge": lambda: build_corpus(
            rows, out, BridgeConfig(extra_secrets_files=(good, str(bad)))
        ),
        "run": lambda: harvest_run(tmp_path, config),
        "runs": lambda: harvest_runs([tmp_path], config),
        "jsonl": lambda: harvest_to_jsonl([tmp_path], out, config),
    }
    with pytest.raises(ValueError, match=f"secrets file 2: .*{SECRET_FILES[kind]}") as caught:
        readers[reader]()
    shown = chain(caught.value)
    assert "918273645" not in shown and str(tmp_path) not in str(caught.value)
    assert caught.value.__cause__ is caught.value.__context__ is None


@pytest.mark.parametrize("from_file", [False, True])
@pytest.mark.parametrize("strict", [False, True])
def test_a_symlink_loop_as_bridge_input_is_refused(
    tmp_path: Path, from_file: bool, strict: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    secret, file, out = "918273645", tmp_path / "secrets", tmp_path / "out"
    file.write_text(secret + "\n")
    # Since Python 3.13 resolve(strict=False) leaves the loop in the path. The bridge
    # must still report it via stat (ELOOP), before removing any previous outputs.
    loop = tmp_path / f"loop-{secret}"
    loop.symlink_to(loop)
    good = tmp_path / "rows.jsonl"
    good.write_text("")
    build_corpus(good, out, BridgeConfig())
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    options: Row = {"extra_secrets_files": (file,)} if from_file else {"extra_secrets": (secret,)}
    with pytest.raises(ValueError, match="symlink loop in the input path 2") as caught:
        build_corpus([good, loop], out, BridgeConfig(strict=strict, **options))
    assert secret not in chain(caught.value)
    # As with every collision, nothing was removed yet.
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    flag = ["--secrets-file", str(file)] if from_file else ["--extra-secret", secret]
    with pytest.raises(SystemExit) as exit_info:
        corpus_bridge.main(["--in", str(loop), "--out-dir", str(out), *flag])
    assert exit_info.value.code == 2 and "symlink loop" in capsys.readouterr().err


def test_a_symlink_loop_behind_a_missing_folder_removes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TMPDIR", raising=False)  # Below it, the parent step is refused first.
    rows, out, loop = tmp_path / "rows.jsonl", tmp_path / "out", tmp_path / "loop"
    rows.write_text("")
    build_corpus(rows, out)
    loop.symlink_to(tmp_path / "back")
    (tmp_path / "back").symlink_to(loop)
    for path in (loop / "rows.jsonl", tmp_path / "missing" / ".." / "loop"):
        with pytest.raises(ValueError, match="symlink loop in the input path 1"):
            build_corpus(path, out)
        assert (out / "manifest.json").is_file()


# Permissions of rebuilt outputs, and a TMPDIR that is a symlink ---------------


def modes(out: Path) -> dict[str, int]:
    return {path.name: stat.S_IMODE(path.lstat().st_mode) for path in out.iterdir()}


@pytest.mark.parametrize("empty", [False, True])
def test_a_rebuilt_corpus_keeps_its_permissions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty: bool
) -> None:
    run = ledger(tmp_path / "run", EvidenceLevel.VERIFIED_ORACLE, proof, proof, proof)
    row = with_chat(harvest(run)[0][0])
    out = tmp_path / "corpus"
    staged: list[int] = []
    original = os.open

    def record(path: Any, flags: int, mode: int = 0o777, **options: Any) -> int:
        if flags & os.O_CREAT and str(path).startswith(".pending-"):
            staged.append(mode)
        return original(path, flags, mode, **options)

    old = os.umask(0o022)
    try:
        assert len(corpus(out, row)[2]) == 1
        assert set(modes(out).values()) == {0o644}
        names = sorted(modes(out))
        wanted = dict(zip(names, itertools.cycle((0o600, 0o640, 0o400)), strict=False))
        for name, mode in wanted.items():
            (out / name).chmod(mode)
        with monkeypatch.context() as patched:
            patched.setattr(os, "open", record)
            rows = corpus(out, *([] if empty else [row]))[2]
        assert len(rows) == (0 if empty else 1)
        assert modes(out) == wanted
        # Never wider than private while the bytes are written.
        assert staged == [0o600] * len(names)
        # Only a file that was there has permissions to keep.
        (out / names[0]).unlink()
        corpus(out, row)
        assert modes(out) == {**wanted, names[0]: 0o644}
    finally:
        os.umask(old)


def test_a_new_corpus_follows_the_umask(tmp_path: Path) -> None:
    old = os.umask(0o077)
    try:
        corpus(tmp_path / "corpus")
    finally:
        os.umask(old)
    assert set(modes(tmp_path / "corpus").values()) == {0o600}


def test_a_linked_output_is_refused_and_lends_no_permissions(tmp_path: Path) -> None:
    out, private = tmp_path / "corpus", tmp_path / "private"
    corpus(out)
    private.write_text("untouched")
    private.chmod(0o600)
    before = modes(out)
    (out / "sft_val.jsonl").unlink()
    (out / "sft_val.jsonl").symlink_to(private)
    with pytest.raises(ValueError, match=r"refusing symlink output file: sft_val\.jsonl"):
        corpus(out)
    assert private.read_text() == "untouched" and modes(out).keys() == before.keys()


def test_a_failed_build_leaves_no_private_output_behind(tmp_path: Path) -> None:
    out, bad = tmp_path / "corpus", tmp_path / "bad.jsonl"
    corpus(out)
    for path in out.iterdir():
        path.chmod(0o600)
    bad.write_text("{\n")
    with pytest.raises(ValueError, match=r"bad\.jsonl:1"):
        build_corpus(bad, out, BridgeConfig(strict=True))
    assert not list(out.iterdir())


@pytest.fixture
def linked_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A ``TMPDIR`` that is a symlink, with a run, a secrets file and a link below it."""
    real, link = tmp_path / "real", tmp_path / "link"
    real.mkdir()
    link.symlink_to(real, target_is_directory=True)
    ledger(real / "run", EvidenceLevel.VERIFIED_ORACLE, proof, proof, proof)
    (real / "secrets").write_text("918273645\n")
    (real / "index").write_text("")
    (real / "inner").symlink_to(real, target_is_directory=True)
    monkeypatch.setenv("TMPDIR", str(link))
    return link


def test_both_readers_accept_a_linked_temporary_folder(
    linked_tmp: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tmp, real = linked_tmp, linked_tmp.resolve()
    rows, secrets = tmp / "rows.jsonl", (tmp / "secrets",)
    config = HarvestConfig(extra_secrets_files=secrets)
    options: Row = {"existing_index": tmp / "index", "report_json": tmp / "report.json"}
    assert harvest_to_jsonl([tmp / "run"], rows, config, **options).records_written == 1
    again = harvest_to_jsonl([tmp / "run"], rows, config, append_dedup=True, **options)
    assert again.duplicates_skipped == 1 and (real / "report.json").is_file()
    assert len(trace_harvester.load_existing_record_ids(rows)[0]) == 1
    assert len(harvest_run(tmp / "run", config)[0]) == 1
    assert len(harvest_runs([tmp / "run"], config)[0]) == 1
    build_corpus(rows, tmp / "corpus", BridgeConfig(extra_secrets_files=secrets))
    assert (real / "corpus" / "manifest.json").is_file()

    flag = ["--secrets-file", str(secrets[0])]
    new, out = str(tmp / "new.jsonl"), str(tmp / "cli")
    assert trace_harvester.main(["--run-dir", str(tmp / "run"), "--out", new, *flag]) == 0
    assert corpus_bridge.main(["--in", new, "--out-dir", out, *flag]) == 0
    assert (real / "cli" / "manifest.json").is_file()
    capsys.readouterr()


def test_the_temporary_folder_itself_can_be_a_run_or_an_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, link = tmp_path / "run", tmp_path / "link"
    ledger(run, EvidenceLevel.VERIFIED_ORACLE, proof, proof, proof)
    link.symlink_to(run, target_is_directory=True)
    rows = tmp_path / "rows.jsonl"
    with pytest.raises(ValueError, match="non-symlink directory"):
        harvest_run(link)
    monkeypatch.setenv("TMPDIR", str(link))
    assert harvest_to_jsonl([link], rows).records_written == 1
    build_corpus(rows, link)
    assert (run / "manifest.json").is_file()


@pytest.mark.parametrize("below", ["inner", "run/.."])
def test_a_link_or_parent_below_the_temporary_folder_is_refused(
    linked_tmp: Path, below: str
) -> None:
    tmp, bad = linked_tmp, linked_tmp / below
    rows, run = tmp / "rows.jsonl", tmp / "run"
    harvest_to_jsonl([run], rows)
    build_corpus(rows, tmp / "corpus")
    before = sorted(path.name for path in tmp.iterdir())
    index, secrets = bad / "index", (bad / "secrets",)
    calls: list[Callable[[], object]] = [
        lambda: harvest_to_jsonl([run], bad / "new.jsonl"),
        lambda: harvest_to_jsonl([run], tmp / "new.jsonl", report_json=bad / "report.json"),
        lambda: harvest_to_jsonl([run], tmp / "new.jsonl", existing_index=index),
        lambda: harvest_run(run, HarvestConfig(extra_secrets_files=secrets)),
        lambda: harvest_run(bad),
        lambda: trace_harvester.load_existing_record_ids(index),
        lambda: build_corpus(rows, bad / "new"),
        lambda: build_corpus(bad / "rows.jsonl", tmp / "new"),
        lambda: build_corpus(rows, tmp / "new", BridgeConfig(extra_secrets_files=secrets)),
    ]
    for call in calls:
        with pytest.raises((ValueError, OSError), match=r"symlink|traversal|secrets file 1"):
            call()
    assert sorted(path.name for path in tmp.iterdir()) == before


def test_a_loop_as_temporary_folder_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows, loop = tmp_path / "rows.jsonl", tmp_path / "loop"
    rows.write_text("")
    loop.symlink_to(loop)
    monkeypatch.setenv("TMPDIR", str(loop))
    calls: list[Callable[[], object]] = [
        lambda: build_corpus(rows, loop / "out"),
        lambda: build_corpus(loop / "rows.jsonl", tmp_path / "out"),
        lambda: harvest_run(loop / "run"),
        lambda: harvest_to_jsonl([tmp_path], loop / "new.jsonl"),
    ]
    for call in calls:
        # Python 3.13 passes on the text of the system instead of a RuntimeError.
        with pytest.raises(OSError, match=r"symlink loop|symbolic links"):
            call()


def test_a_parent_outside_the_temporary_folder_still_works(
    linked_tmp: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = linked_tmp.parent / "work"
    ledger(root / "run", EvidenceLevel.VERIFIED_ORACLE, proof, proof, proof)
    (root / "secrets").write_text("918273645\n")
    (root / "cwd").mkdir()
    monkeypatch.chdir(root / "cwd")
    for up in (Path(".."), root / "cwd" / ".."):
        rows, secrets = up / "rows.jsonl", (up / "secrets",)
        config = HarvestConfig(extra_secrets_files=secrets)
        report = harvest_to_jsonl([up / "run"], rows, config, report_json=up / "report.json")
        assert report.records_written == 1
        build_corpus(rows, up / "out", BridgeConfig(extra_secrets_files=secrets))
        assert (root / "out" / "manifest.json").is_file() and (root / "report.json").is_file()


@pytest.mark.parametrize("from_file", [False, True])
def test_bad_input_text_is_in_no_error(tmp_path: Path, from_file: bool) -> None:
    secret, file = "918273645", tmp_path / "secrets"
    file.write_text(secret + "\n")
    options: Row = {"extra_secrets_files": (file,)} if from_file else {"extra_secrets": (secret,)}
    text = b'\n{"note": "918273645 \xff"}\n'
    rows, out = tmp_path / f"rows-{secret}.jsonl", tmp_path / f"out-{secret}.jsonl"
    rows.write_bytes(text)
    out.write_bytes(text)
    run = ledger(tmp_path / f"run-{secret}", EvidenceLevel.VERIFIED_ORACLE, *scoring(1.5, 1.5, 1.5))
    steps = run / "ledger" / "trajectories" / f"steps-{secret}.jsonl"
    steps.parent.mkdir(exist_ok=True)
    config = HarvestConfig(**options)

    def refused(call: Callable[[], object], message: str) -> None:
        with pytest.raises(ValueError, match=message) as caught:
            call()
        assert secret not in chain(caught.value)

    bridge = BridgeConfig(strict=True, **options)
    refused(lambda: build_corpus(rows, tmp_path / "corpus", bridge), r":2: invalid UTF-8")
    refused(lambda: harvest_to_jsonl([run], out, config, append_dedup=True), ":2: invalid UTF-8")
    new = tmp_path / "new.jsonl"
    refused(lambda: harvest_to_jsonl([run], new, config, existing_index=rows), ":2: invalid UTF-8")
    steps.write_bytes(text)
    for call in (
        lambda: harvest_run(run, config),
        lambda: harvest_runs([run], config),
        lambda: harvest_to_jsonl([run], new, config),
    ):
        refused(call, ":2: invalid UTF-8")
    assert out.read_bytes() == text and not new.exists()


@pytest.mark.parametrize("from_file", [False, True])
def test_no_harvest_error_prints_a_secret_path(tmp_path: Path, from_file: bool) -> None:
    secret, file = "918273645", tmp_path / "secrets"
    file.write_text(secret + "\n")
    options: Row = {"extra_secrets_files": (file,)} if from_file else {"extra_secrets": (secret,)}
    config = HarvestConfig(**options)
    run = ledger(tmp_path / f"run-{secret}", EvidenceLevel.VERIFIED_ORACLE, *scoring(1.5, 1.5, 1.5))
    folder, link = tmp_path / f"dir-{secret}", tmp_path / f"link-{secret}"
    folder.mkdir()
    link.symlink_to(link)
    bad = tmp_path / f"bad-{secret}.jsonl"
    new = tmp_path / "new.jsonl"

    def refused(message: str, **changes: Any) -> None:
        call: Row = {"run_dirs": [run], "out_path": new, "config": config, **changes}
        with pytest.raises((ValueError, OSError), match=message) as caught:
            harvest_to_jsonl(**call)
        assert secret not in chain(caught.value)

    refused("non-symlink directory", run_dirs=[tmp_path / f"no-{secret}"])
    refused("symlink", out_path=link)
    refused("is a directory", out_path=folder)
    refused("symlink", report_json=link)
    refused("is a directory", report_json=folder)
    refused("symlink", existing_index=link)
    refused("not a regular file", existing_index=folder)
    for text, message in (
        ("{", "corrupt JSONL line 1"),
        ("[1]", "non-JSONL line 1"),
        ("{}", "SHA"),
    ):
        bad.write_text(text + "\n")
        refused(message, out_path=bad, append_dedup=True)
    (run / "telemetry.sqlite").symlink_to(link)
    refused("symlink telemetry database")


# The path in a successful bridge report --------------------------------------


@pytest.mark.parametrize("from_file", [False, True])
def test_the_bridge_report_masks_a_secret_output_path(
    tmp_path: Path, from_file: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    secret, file, rows = "918273645", tmp_path / "secrets", tmp_path / "rows.jsonl"
    file.write_text(secret + "\n")
    rows.write_text("")
    out, plain = tmp_path / f"out-{secret}", tmp_path / "plain"
    options: Row = {"extra_secrets_files": (file,)} if from_file else {"extra_secrets": (secret,)}
    report = build_corpus(rows, out, BridgeConfig(**options))
    assert secret not in repr(report) and secret not in json.dumps(report.to_dict())
    assert report.manifest_path.endswith("manifest.json") and (out / "manifest.json").is_file()
    flag = ["--secrets-file", str(file)] if from_file else ["--extra-secret", secret]
    for target in (out, plain):
        assert corpus_bridge.main(["--in", str(rows), "--out-dir", str(target), *flag]) == 0
        shown = capsys.readouterr()
        assert secret not in shown.out + shown.err
        path = json.loads(shown.out)["manifest_path"]
        # Without a secret in it, the path stays exact.
        assert target is out or path == str(plain / "manifest.json")


# Each inner check on its own: the outer one hides it in the tests above ------


def test_original_step_names_are_checked_before_redaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = ledger(tmp_path / "run", EvidenceLevel.VERIFIED_ORACLE, *scoring(1.5, 1.5, 1.5))
    journal(run, score=SCORE)
    projected: list[object] = []
    original = trace_harvester._redact_trace_entries

    def project(steps: Any, entries: Any, *rest: Any) -> Any:
        projected.extend(entries)
        return original(steps, entries, *rest)

    monkeypatch.setattr(trace_harvester, "_redact_trace_entries", project)
    assert harvest(run, extra_secrets=("unrelated",))[0] and projected
    projected.clear()
    traces, report = harvest(run, extra_secrets=("918273645", "score"))
    assert not traces and report.rejected_unverified == 1 and not projected


def test_score_errors_are_safe_without_the_outer_wrapper(tmp_path: Path) -> None:
    secrets = ("918273645", "customer_acme")
    row: Row = {"tool_trace": [{"customer_acme_score": SCORE}]}
    with pytest.raises(ValueError, match="holds a configured secret") as caught:
        trace_harvester.require_publishable_score(row, secrets)
    assert not any(secret in chain(caught.value) for secret in secrets)
    stored = {"record_id": "ab918273645cd", "metric": SCORE}
    with pytest.raises(ValueError, match="into a new file") as caught:
        trace_harvester._check_retained_row(stored, HarvestConfig(extra_secrets=secrets), {})
    assert "918273645" not in chain(caught.value)


@pytest.mark.parametrize("kind", ["gone", "folder", "link"])
def test_open_errors_are_safe_without_the_outer_wrapper(tmp_path: Path, kind: str) -> None:
    path = tmp_path / "rows-918273645"
    broken_secret_file(path, kind)
    with pytest.raises(ValueError, match="input file rows-X") as caught:
        corpus_bridge._open_input_stream_nofollow(path, "rows-X", max_bytes=1024)
    assert "918273645" not in chain(caught.value)


def test_an_input_name_is_masked_in_the_manifest(tmp_path: Path) -> None:
    rows, out = tmp_path / "rows-918273645.jsonl", tmp_path / "out"
    rows.write_text("")
    build_corpus(rows, out, BridgeConfig(extra_secrets=("918273645",)))
    (source,) = json.loads((out / "manifest.json").read_text())["inputs"]
    assert source["filename"] == "rows-[REDACTED].jsonl"


def test_a_path_that_is_no_unicode_is_in_no_error(tmp_path: Path) -> None:
    run = ledger(tmp_path / "run", EvidenceLevel.VERIFIED_ORACLE, *scoring(1.5, 1.5, 1.5))
    config, path = (
        HarvestConfig(extra_secrets=("918273645",)),
        tmp_path / "out-918273645-\ud800.jsonl",  # Not in the line that the traceback quotes.
    )
    with pytest.raises(ValueError, match="invalid Unicode") as caught:
        harvest_to_jsonl([run], path, config)
    assert "918273645" not in chain(caught.value)


# Errors of a damaged or busy ledger database ---------------------------------


def ledger_db_run(root: Path, *rows: tuple[str, tuple[object, ...]]) -> Path:
    """A run with a real SQLite ledger that holds only ``rows``."""
    (root / "ledger").mkdir(parents=True)
    with contextlib.closing(sqlite3.connect(root / "ledger" / ledger_db.DB_NAME)) as db:
        for statement in ledger_db.SCHEMA:
            db.execute(statement)
        db.execute("INSERT INTO meta VALUES ('schema', '1')")
        for statement, values in rows:
            db.execute(statement, values)
        db.commit()
    return root


RECORD = "INSERT INTO records VALUES (?, ?, x'7b7d')"
BATCH = "INSERT INTO batches VALUES (1, 'publication', ?, 'attempt', ?, '{}')"
DAMAGED: dict[str, tuple[tuple[str, tuple[object, ...]], type[Exception], str]] = {
    "kind": ((RECORD, (f"legacy-{SECRET}", "a")), LedgerIntegrityError, "unknown record kind"),
    # The secret is only in the ValidationError that this error had as its cause.
    "cause": ((BATCH, ("problem", SECRET)), LedgerIntegrityError, "corrupt batch of problem$"),
    "problem": ((BATCH, (SECRET, "{")), LedgerIntegrityError, "corrupt batch of problem"),
    "id": ((RECORD, ("attempts", f"../{SECRET}")), UnsafeRecordIdError, "path separator"),
    "table": (("DROP TABLE records", ()), ledger_db.LedgerUnavailableError, "unavailable"),
    "text": (
        ("INSERT INTO records VALUES (CAST(? AS TEXT), 'a', x'')", (SECRET.encode() + b"\xff",)),
        ledger_db.LedgerUnavailableError,
        "unavailable",
    ),
    "schema": (("UPDATE meta SET value = ?", (SECRET,)), ledger_db.LedgerDatabaseError, "schema"),
}


def harvesters(run: Path, out: Path) -> list[Callable[[], object]]:
    config = HarvestConfig(extra_secrets=(SECRET,))
    return [
        lambda: harvest_run(run, config),
        lambda: harvest_runs([run], config),
        lambda: harvest_to_jsonl([run], out, config),
    ]


@pytest.mark.parametrize("case", DAMAGED)
def test_a_damaged_ledger_database_prints_no_secret(tmp_path: Path, case: str) -> None:
    row, kind, message = DAMAGED[case]
    run, out = ledger_db_run(tmp_path / f"run-{SECRET}", row), tmp_path / "out.jsonl"
    for call in harvesters(run, out):
        with pytest.raises(kind, match=message) as caught:
            call()
        assert type(caught.value) is kind and SECRET not in chain(caught.value)
        assert caught.value.__cause__ is caught.value.__context__ is None
    assert not out.exists()


def test_a_damaged_run_is_numbered_without_its_name(tmp_path: Path) -> None:
    runs = [ledger_db_run(tmp_path / name) for name in ("first", "second")]
    bad = ledger_db_run(tmp_path / SECRET, (BATCH, (SECRET, "{")))
    config = HarvestConfig(extra_secrets=(SECRET,))
    with pytest.raises(LedgerIntegrityError, match="run 3: corrupt batch of problem") as caught:
        harvest_runs([*runs, bad], config)
    assert SECRET not in chain(caught.value)
    (bad / "ledger" / ledger_db.DB_NAME).write_bytes(b"not a database")
    with pytest.raises(ledger_db.LedgerDatabaseError, match="run 2: invalid ledger database") as db:
        harvest_to_jsonl([runs[0], bad], tmp_path / "out", config)
    assert SECRET not in chain(db.value)


@pytest.mark.parametrize(
    ("secret", "prefix"), [(SECRET, "run 2: "), ("run 2", "[REDACTED]: ")], ids=["plain", "secret"]
)
@pytest.mark.parametrize("with_errno", [False, True])
def test_the_run_number_of_a_ledger_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_errno: bool, secret: str, prefix: str
) -> None:
    good, bad = (
        ledger_db_run(tmp_path / "good"),
        ledger_db_run(tmp_path / "bad", (BATCH, ("p", "{"))),
    )
    kind: type[Exception] = LedgerIntegrityError
    reason = "corrupt batch of problem"
    if with_errno:
        kind, reason = ledger_db.LedgerUnavailableError, "disk"
        real_view = trace_harvester.file_view

        def view(root: Path) -> contextlib.AbstractContextManager[Path]:
            if root.parent == bad:
                raise ledger_db.LedgerUnavailableError(5, reason)
            return real_view(root)

        monkeypatch.setattr(trace_harvester, "file_view", view)
    config, out = HarvestConfig(extra_secrets=(secret,)), tmp_path / "out"

    def shown(call: Callable[[], object]) -> str:
        with pytest.raises(kind) as caught:
            call()
        error = caught.value
        assert type(error) is kind and secret not in str(error)
        if isinstance(error, OSError):
            assert error.errno == 5 and str(error) == f"[Errno 5] {error.strerror}"
            return str(error.strerror)
        return str(error)

    # Only a position among several runs says something.
    assert shown(lambda: harvest_run(bad, config)) == reason
    assert shown(lambda: harvest_runs([bad], config)) == reason
    assert shown(lambda: harvest_to_jsonl([bad], out, config)) == reason
    assert shown(lambda: harvest_runs([good, bad], config)) == prefix + reason
    assert shown(lambda: harvest_to_jsonl([good, bad], out, config)) == prefix + reason
    assert not out.exists()


def test_a_corrupt_and_a_busy_ledger_stay_distinct(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, out = ledger_db_run(tmp_path / f"run-{SECRET}"), tmp_path / "out.jsonl"
    path = run / "ledger" / ledger_db.DB_NAME
    quick = functools.partial(ledger_db.transaction, timeout=0.01)
    monkeypatch.setattr(ledger_import, "transaction", quick)

    def refused(kind: type[Exception]) -> None:
        for call in harvesters(run, out):
            with pytest.raises(kind) as caught:
                call()
            assert type(caught.value) is kind and SECRET not in chain(caught.value)

    with contextlib.closing(sqlite3.connect(path, isolation_level=None)) as other:
        other.execute("BEGIN EXCLUSIVE")
        refused(ledger_db.SnapshotLockTimeoutError)
    path.write_bytes(b"x" * 4096)
    refused(ledger_db.LedgerDatabaseError)


@pytest.mark.parametrize(
    "error",
    [
        ledger_db.LedgerUnavailableError(5, f"disk {SECRET}", f"/data/{SECRET}"),
        ledger_db.SnapshotLockTimeoutError(11, f"busy {SECRET}"),
        PermissionError(13, f"denied {SECRET}", f"/data/{SECRET}"),
    ],
)
def test_an_errno_and_its_type_are_kept(error: OSError) -> None:
    def fail() -> None:
        raise error

    for names in (None, ("manifest.json",)):
        with pytest.raises(OSError, match=r"disk|busy|denied") as caught:
            trace_harvester.call_with_safe_errors(fail, (SECRET,), names)
        assert type(caught.value) is type(error) and caught.value.errno == error.errno
        assert SECRET not in str(caught.value) + repr(caught.value.args)
        assert SECRET not in str(caught.value.filename)


def test_a_programming_error_is_not_translated() -> None:
    error = TypeError("a bug")

    def fail() -> None:
        raise error

    with pytest.raises(TypeError) as caught:
        trace_harvester.call_with_safe_errors(fail, (SECRET,))
    assert caught.value is error


def test_the_bridge_cli_does_not_call_a_bug_a_usage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["--in", str(tmp_path), "--out-dir", str(tmp_path), "--extra-secret", SECRET]
    errors: list[Exception] = [
        RuntimeError(f"a bug with {SECRET}"),
        RecursionError(f"too deep {SECRET}"),
        OSError(5, f"disk {SECRET}"),
    ]

    def fail(*_: object) -> None:
        raise errors.pop(0)

    monkeypatch.setattr(corpus_bridge, "_build_corpus", fail)
    with pytest.raises(RuntimeError, match="a bug with") as caught:
        corpus_bridge.main(argv)
    assert SECRET not in str(caught.value) and caught.value.__context__ is None
    while errors:
        with pytest.raises(SystemExit) as stopped:
            corpus_bridge.main(argv)
        assert stopped.value.code == 2 and SECRET not in capsys.readouterr().err


# Each has the ASCII part STEM, which stays readable in every escaped or changed form.
STEM = "zqxv"
ODD_SECRETS = {
    "non-ascii": f"{STEM}\u00e9\u00df-key",
    "backslash": f"{STEM}\\x-key",
    "control": f"{STEM}\x07-key",
}
STOPS = (
    ("UPDATE meta SET value = '2'", ()),
    ("CREATE TABLE stops (seq, body)", ()),
)
NICHE = "INSERT INTO niches VALUES (?, 'text')"
STOP = "INSERT INTO stops VALUES (?, x'00')"
type DbRow = tuple[str, tuple[object, ...]]
PLACES: dict[str, tuple[Callable[[object], list[DbRow]], type[Exception], str]] = {
    "kind": (lambda v: [(RECORD, (v, "a"))], LedgerIntegrityError, "unknown record kind"),
    "record id": (lambda v: [(RECORD, ("attempts", v))], UnsafeRecordIdError, "record id "),
    "problem": (lambda v: [(BATCH, (v, "{"))], LedgerIntegrityError, "corrupt batch of problem"),
    "problem id": (lambda v: [(BATCH, (v, '["x"]'))], UnsafeRecordIdError, "record id "),
    "receipts": (lambda v: [(BATCH, ("p", v))], LedgerIntegrityError, "corrupt batch of problem"),
    "niche": (lambda v: [(NICHE, (v,))], LedgerIntegrityError, "a record or niche archive is not"),
    "stop": (
        lambda v: [*STOPS, (STOP, (v,))],
        ledger_db.LedgerDatabaseError,
        "invalid quorum stop record",
    ),
    "undecodable": (
        lambda v: [
            (
                "INSERT INTO records VALUES (CAST(? AS TEXT), 'a', x'')",
                ((v if isinstance(v, bytes) else str(v).encode()) + b"\xff",),
            )
        ],
        ledger_db.LedgerUnavailableError,
        "ledger database unavailable: Could not decode to UTF-8",
    ),
}


@pytest.mark.parametrize("place", PLACES)
@pytest.mark.parametrize("name", ODD_SECRETS)
@pytest.mark.parametrize("blob", [False, True])
@pytest.mark.parametrize("from_file", [False, True])
def test_no_form_of_a_stored_secret_is_in_a_ledger_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    place: str,
    name: str,
    blob: bool,
    from_file: bool,
) -> None:
    secret, (rows, kind, reason) = ODD_SECRETS[name], PLACES[place]
    run = ledger_db_run(tmp_path / "run", *rows(secret.encode() if blob else secret))
    file, out = tmp_path / "secrets", tmp_path / "out.jsonl"
    file.write_text(secret + "\n", encoding="utf-8")
    options: Row = {"extra_secrets_files": (file,)} if from_file else {"extra_secrets": (secret,)}
    config = HarvestConfig(**options)
    for call in (
        lambda: harvest_run(run, config),
        lambda: harvest_runs([run], config),
        lambda: harvest_to_jsonl([run], out, config),
    ):
        with pytest.raises(kind) as caught:
            call()
        assert type(caught.value) is kind and str(caught.value).startswith(reason)
        assert STEM not in chain(caught.value)
    flag = ["--secrets-file", str(file)] if from_file else ["--extra-secret", secret]
    ends: tuple[type[BaseException], ...] = (kind, SystemExit)
    usage = issubclass(kind, ValueError)
    with pytest.raises(ends) as stopped:
        trace_harvester.main(["--run-dir", str(run), "--out", str(out), *flag])
    shown = capsys.readouterr()
    assert STEM not in chain(stopped.value) + shown.out + shown.err
    assert reason in (shown.err if usage else str(stopped.value)) and not out.exists()
    assert isinstance(stopped.value, SystemExit) is usage


def test_the_harvester_cli_ends_with_a_safe_traceback(tmp_path: Path) -> None:
    secret = ODD_SECRETS["non-ascii"]
    run = ledger_db_run(tmp_path / "run", (RECORD, (secret.encode(), "a")))
    (tmp_path / "secrets").write_text(secret, encoding="utf-8")
    command = [sys.executable, "-B", "-m", "swarmlab.rlvr.trace_harvester", "--run-dir", str(run)]
    command += ["--out", str(tmp_path / "out"), "--secrets-file", str(tmp_path / "secrets")]
    done = subprocess.run(command, capture_output=True, text=True, timeout=60, check=False)
    assert done.returncode == 1 and STEM not in done.stdout + done.stderr
    assert done.stderr.startswith("Traceback")
    assert done.stderr.endswith("LedgerIntegrityError: unknown record kind\n")


@pytest.mark.parametrize(
    ("error", "shown"),
    [
        (LedgerIntegrityError(f"new text {STEM}"), "damaged or unreadable ledger"),
        (ledger_db.LedgerDatabaseError(STEM), "damaged or unreadable ledger"),
        (ledger_db.LedgerUnavailableError(STEM), "damaged or unreadable ledger"),
        (LedgerIntegrityError(f"record {STEM} declares id"), "damaged or unreadable ledger"),
        (
            LedgerIntegrityError(f"record {STEM} is not stored as bytes"),
            "a record or niche archive is not stored as bytes",
        ),
        (
            ledger_db.LedgerUnavailableError(f"ledger database unavailable: {STEM}"),
            "ledger database unavailable",
        ),
        (
            ledger_db.LedgerDatabaseError("invalid ledger database: file is not a database"),
            "invalid ledger database: file is not a database",
        ),
        (
            ledger_db.LedgerDatabaseError("unsupported ledger schema in /data/ledger.sqlite3"),
            "unsupported ledger schema in /data/ledger.sqlite3",
        ),
    ],
)
def test_only_known_reasons_of_a_ledger_error_are_shown(error: Exception, shown: str) -> None:
    def fail() -> None:
        raise error

    with pytest.raises(type(error)) as caught:
        trace_harvester.call_with_safe_errors(fail, ("unrelated",))
    assert str(caught.value) == shown
