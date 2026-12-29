"""Signed evidence from a run ledger through the harvester into a training corpus."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from swarmlab.cluster import ed25519
from swarmlab.contracts import (
    Attempt,
    EvidenceLevel,
    LedgerStore,
    ProblemSpec,
    VerificationReceipt,
)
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


def one_run(r: VerificationReceipt, p: ProblemSpec, a: Attempt) -> VerificationReceipt:
    return proof(r, p, a, run_id="same-run")


def ledger(
    root: Path, level: EvidenceLevel, *edits: Edit, relay: bool = False, patch: str = PATCH
) -> Path:
    """One attempt with a receipt per edit, or with one receipt that the relay repeats."""
    problem = _build_real_problem()
    attempt = _build_real_attempt(problem, patch_diff=patch)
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
        _write_json(root / "ledger" / "relay" / f"{problem.problem_id}.json", [ids * 3])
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
        ("relay", ledger(tmp_path / "relay", level, proof, relay=True)),
        ("runs", ledger(tmp_path / "runs", level, one_run, one_run, one_run)),
    ):
        traces, report = harvest(run)
        assert not traces and report.rejected_unverified == 1, name
    # Older receipts name no run, so equal ones may still stand for several replays.
    (trace,), _ = harvest(ledger(tmp_path / "old", level, unsigned, relay=True))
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
