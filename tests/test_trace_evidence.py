"""Signed evidence from a run ledger through the harvester into a training corpus."""

from __future__ import annotations

import itertools
import json
import os
import re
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
)
from swarmlab.core.relay import witnessed_median
from swarmlab.rlvr import corpus_bridge, decontamination, trace_harvester
from swarmlab.rlvr.corpus_bridge import BridgeConfig, build_corpus
from swarmlab.rlvr.trace_harvester import (
    KEY_CHECK_NOTES,
    HarvestConfig,
    HarvestedTrace,
    HarvestReport,
    harvest_run,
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
    ]
    for index, change in enumerate(broken):
        summary, _, sft = corpus(tmp_path / str(index), {**row, **change})
        assert summary["skipped_invalid"] == 1 and not sft, change
    with pytest.raises(ValueError, match="witness_receipts"):
        corpus(tmp_path / "strict", {**row, "replicates": 4}, strict=True)
    # Without receipts, or with another patch text, nothing above LIMITED is shown.
    patch = row["patch_diff"].replace("+new", "+newer")
    capped: dict[str, Row] = {
        "none": {"witness_receipts": []},
        "patch": {"patch_diff": patch},
    }
    for name, change in capped.items():
        _, _, (sft,) = corpus(tmp_path / name, {**row, **change})
        found = sft["metadata"]
        assert (found["evidence_level"], found["witness_key_check"]) == (2, "unsigned")
    del row["witness_receipts"], row["witness_key_check"]
    _, manifest, (sft,) = corpus(tmp_path / "old", row)
    assert sft["metadata"]["evidence_level"] == 2 and manifest["witness_key_check"] == "unsigned"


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
        assert (secret in text) is (
            field not in STEP_FIELDS
        )  # Only the text of the steps is exported.
    configured: list[Row] = [{"extra_secrets": (secret,)}, {"extra_secrets_files": (file,)}]
    for index, options in enumerate(configured):
        summary, text = outputs(f"secret{index}", **options)
        assert (summary["skipped_invalid"], summary["records_valid"]) == (1, 0)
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
            assert str(exc) == "unsafe serialized training artifact"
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
OTHER_NAMES = [
    *("confidence", "turn", "ts", "seq", "exit_code", "duration_ms", "replicates", "count"),
    *("reward", "improvement_ratio", "margin", "marginal_delta", "evidence_level", "bestow"),
]


@pytest.mark.parametrize(
    ("name", "score"), [*((n, True) for n in SCORE_NAMES), *((n, False) for n in OTHER_NAMES)]
)
def test_every_score_name_of_a_journal_is_checked(tmp_path: Path, name: str, score: bool) -> None:
    run = ledger(
        tmp_path / "run", EvidenceLevel.VERIFIED_ORACLE, *scoring(1.5, 1.5, 1.5), baseline=2.0
    )
    out, empty = tmp_path / "out.jsonl", tmp_path / "empty"
    empty.mkdir()
    # Nested once, as in ``metrics``, and as a plain number.
    for value in (SCORE, [SCORE], {"wall_s": SCORE}):
        journal(run, **{name: value})
        harvest_to_jsonl([run], out, HarvestConfig())
        before = out.read_bytes()
        assert b"918273645" in before
        config = HarvestConfig(extra_secrets=("918273645",))
        assert len(harvest_run(run, config)[0]) == (not score)
        chat = {**_read_jsonl(out)[0]}
        chat["tool_trace"] = [*_episode("pytest -q"), *cast(list[Row], chat["tool_trace"])]
        summary, _, _ = corpus(tmp_path / "corpus", chat, extra_secrets=("918273645",))
        assert summary["skipped_invalid"] == score
        if score:
            with pytest.raises(ValueError, match="into a new file") as caught:
                harvest_to_jsonl([empty], out, config, append_dedup=True)
            assert "918273645" not in str(caught.value) and name in str(caught.value)
        else:
            harvest_to_jsonl([empty], out, config, append_dedup=True)
        assert out.read_bytes() == before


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


def chain(error: BaseException | None) -> str:
    """All texts that a log can show: the error, its causes and its context."""
    found: list[str] = []
    while error is not None:
        found += [str(error), repr(error)]
        error = error.__cause__ or error.__context__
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
