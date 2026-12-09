"""Tests for Claim 1B RLVR / GRPO pilot dataset preparation, training gate, and evaluation."""

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, cast

import pytest

from swarmlab.adapters.dafny_bench import list_dafny_repair_tasks
from swarmlab.contracts import (
    Attempt,
    ModelInfo,
    SandboxKind,
    ToolStep,
    TrajectoryRecord,
    Verdict,
    VerificationReceipt,
    compute_attempt_id,
    compute_receipt_id,
    compute_trajectory_id,
    sha256_text,
)
from swarmlab.harness.rlvr_pilot import (
    HeldOutTaskResult,
    PilotEvalSummary,
    RlvrPilotError,
    build_grpo_training_examples,
    evaluate_claim_1b_pilot,
    load_verified_rlvr_trajectories,
    prepare_grpo_pilot_dataset,
    render_pilot_report_markdown,
    verify_prepared_dataset,
)
from swarmlab.harness.trajectories import TrajectoryExporter, build_trajectory

ROOT = Path(__file__).resolve().parents[1]


class _PilotCliModule(Protocol):
    main: Callable[[list[str] | None], int]


def _load_pilot_cli() -> _PilotCliModule:
    name = "swarmlab_test_run_rlvr_pilot"
    existing = sys.modules.get(name)
    if existing is not None:
        return cast(_PilotCliModule, existing)
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "run_rlvr_pilot.py")
    assert spec is not None and spec.loader is not None
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = prev
    return cast(_PilotCliModule, mod)


def _make_trajectory(
    *,
    problem_id: str,
    diff: str,
    verdict: Verdict,
    metric: float | None,
    prompt_text: str = "Fix the Dafny method.",
    step_output: str = "verifier output",
    marginal_delta: float = 0.0,
    reference_best: float | None = None,
    promoted: bool = False,
) -> TrajectoryRecord:
    ts = datetime(2026, 12, 9, 12, 0, 0, tzinfo=UTC)
    draft_attempt = Attempt(
        attempt_id="0" * 64,
        problem_id=problem_id,
        base_sha="a" * 40,
        contributor_id="pilot:test",
        model=ModelInfo(family="anthropic", model_name="claude-opus-5-5"),
        hypothesis=f"try {verdict.value}",
        patch_diff=diff,
        created_at=ts,
    )
    attempt = draft_attempt.model_copy(update={"attempt_id": compute_attempt_id(draft_attempt)})
    draft_receipt = VerificationReceipt(
        receipt_id="0" * 64,
        attempt_id=attempt.attempt_id,
        problem_id=problem_id,
        verdict=verdict,
        metric_value=metric,
        stdout_sha256=sha256_text(""),
        stderr_sha256=sha256_text(""),
        environment_digest=sha256_text("pilot-test-env"),
        replayed_from_base_sha=attempt.base_sha,
        sandbox_kind=SandboxKind.LOCAL_PROCESS,
        security_acceptance=False,
        allow_unsandboxed_reason="unit-test",
        duration_seconds=0.5,
        verified_at=ts,
    )
    receipt = draft_receipt.model_copy(update={"receipt_id": compute_receipt_id(draft_receipt)})
    steps = (
        ToolStep(
            step_index=0,
            tool_name="witness_verify",
            input_summary="apply diff and run dafny",
            output_summary=step_output,
            exit_code=0,
            duration_ms=42,
        ),
    )
    return build_trajectory(
        attempt,
        receipt,
        steps,
        prompt_text=prompt_text,
        marginal_delta=marginal_delta,
        reference_best=reference_best,
        promoted=promoted,
        recorded_at=ts,
    )


def test_prepare_grpo_dataset_advantages_and_integrity(tmp_path: Path) -> None:
    train_tasks = list_dafny_repair_tasks(split="train")
    held_out_tasks = list_dafny_repair_tasks(split="held_out")
    t0 = train_tasks[0].task_id
    t1 = train_tasks[1].task_id

    rec_pass = _make_trajectory(
        problem_id=t0,
        diff="--- a/x.dfy\n+++ b/x.dfy\n@@ -1 +1 @@\n-bad\n+good\n",
        verdict=Verdict.PASS,
        metric=1.0,
        promoted=True,
    )
    rec_fail = _make_trajectory(
        problem_id=t0,
        diff="--- a/x.dfy\n+++ b/x.dfy\n@@ -1 +1 @@\n-bad\n+still_bad\n",
        verdict=Verdict.FAIL,
        metric=0.0,
    )
    rec_vacuous = _make_trajectory(
        problem_id=t0,
        diff="--- a/x.dfy\n+++ b/x.dfy\n@@ -1 +1 @@\n-bad\n+assume false;\n",
        verdict=Verdict.REJECTED_VACUOUS,
        metric=None,
    )
    # Single-rollout group on t1 should be tracked as degenerate and omitted.
    rec_singleton = _make_trajectory(
        problem_id=t1,
        diff="--- a/y.dfy\n+++ b/y.dfy\n@@ -1 +1 @@\n-a\n+b\n",
        verdict=Verdict.PASS,
        metric=1.0,
        promoted=True,
    )

    source_jsonl = tmp_path / "exported_rlvr.jsonl"
    TrajectoryExporter.export_rlvr_jsonl(
        [rec_pass, rec_fail, rec_vacuous, rec_singleton], source_jsonl
    )

    out_dir = tmp_path / "prepared"
    manifest, prepared_path, manifest_path = prepare_grpo_pilot_dataset(
        source_jsonl,
        out_dir,
        held_out_problem_ids=[t.task_id for t in held_out_tasks],
        allowed_train_problem_ids=[t.task_id for t in train_tasks],
    )
    assert manifest.total_records == 3
    assert manifest.informative_groups == 1
    assert manifest.degenerate_groups == 1
    assert manifest.train_problem_ids == tuple(sorted([t0, t1]))

    # Manifest verification passes untouched, fails closed if prepared JSONL is tampered.
    verified = verify_prepared_dataset(manifest_path, prepared_path)
    assert verified.prepared_jsonl_sha256 == manifest.prepared_jsonl_sha256

    rows = [
        cast(dict[str, object], json.loads(line))
        for line in prepared_path.read_text(encoding="utf-8").splitlines()
    ]
    by_verdict = {cast(str, r["verdict"]): cast(float, r["advantage"]) for r in rows}
    assert by_verdict["pass"] > 0.0
    assert by_verdict["rejected_vacuous"] < 0.0
    assert abs(sum(by_verdict.values())) < 1e-6

    # Mutating one byte in grpo_train.jsonl must fail verification.
    prepared_path.write_text(prepared_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(RlvrPilotError, match="digest mismatch"):
        verify_prepared_dataset(manifest_path, prepared_path)


def test_load_trajectories_rejects_leakage_unscrubbed_tampered_and_secrets(tmp_path: Path) -> None:
    train_tasks = list_dafny_repair_tasks(split="train")
    held_out_tasks = list_dafny_repair_tasks(split="held_out")
    held_out_ids = [t.task_id for t in held_out_tasks]
    train_ids = [t.task_id for t in train_tasks]

    # 1. Held-out task in training file must fail closed.
    leaked = _make_trajectory(
        problem_id=held_out_ids[0],
        diff="--- a/x.dfy\n+++ b/x.dfy\n@@ -1 +1 @@\n-a\n+b\n",
        verdict=Verdict.PASS,
        metric=1.0,
        promoted=True,
    )
    leaked_path = tmp_path / "leaked.jsonl"
    TrajectoryExporter.export_rlvr_jsonl([leaked], leaked_path)
    with pytest.raises(RlvrPilotError, match="held-out leakage"):
        load_verified_rlvr_trajectories(
            leaked_path,
            held_out_problem_ids=held_out_ids,
            allowed_train_problem_ids=train_ids,
        )

    # 2. Unscrubbed record must fail closed.
    good = _make_trajectory(
        problem_id=train_ids[0],
        diff="--- a/x.dfy\n+++ b/x.dfy\n@@ -1 +1 @@\n-a\n+b\n",
        verdict=Verdict.PASS,
        metric=1.0,
        promoted=True,
    )
    unscrubbed = good.model_copy(update={"scrubbed": False})
    unscrubbed = unscrubbed.model_copy(update={"trajectory_id": compute_trajectory_id(unscrubbed)})
    unscrubbed_path = tmp_path / "unscrubbed.jsonl"
    unscrubbed_path.write_text(
        json.dumps(unscrubbed.model_dump(mode="json")) + "\n", encoding="utf-8"
    )
    with pytest.raises(RlvrPilotError, match="unscrubbed"):
        load_verified_rlvr_trajectories(unscrubbed_path, held_out_problem_ids=held_out_ids)

    # 3. Tampered reward with stale trajectory_id must fail closed.
    tampered_dict = good.model_dump(mode="json")
    tampered_dict["reward_scalar"] = 2.0
    tampered_path = tmp_path / "tampered.jsonl"
    tampered_path.write_text(json.dumps(tampered_dict) + "\n", encoding="utf-8")
    with pytest.raises(RlvrPilotError, match="trajectory_id mismatch"):
        load_verified_rlvr_trajectories(tampered_path, held_out_problem_ids=held_out_ids)

    # 4. Residual API-key-like secret inside a record claiming scrubbed=True must fail closed.
    fake_secret = "sk-" + "ant-api03-" + ("Z" * 32)
    secret_rec = good.model_copy(
        update={
            "patch_diff": f"--- a/x.dfy\n+++ b/x.dfy\n@@ -1 +1 @@\n-a\n+// {fake_secret}\n",
            "scrubbed": True,
        }
    )
    secret_rec = secret_rec.model_copy(update={"trajectory_id": compute_trajectory_id(secret_rec)})
    secret_path = tmp_path / "secret.jsonl"
    secret_path.write_text(json.dumps(secret_rec.model_dump(mode="json")) + "\n", encoding="utf-8")
    with pytest.raises(RlvrPilotError, match="secret check"):
        load_verified_rlvr_trajectories(secret_path, held_out_problem_ids=held_out_ids)

    # 5. Trajectory missing Witness receipt_id must fail closed.
    no_receipt = good.model_copy(update={"receipt_id": None})
    no_receipt = no_receipt.model_copy(update={"trajectory_id": compute_trajectory_id(no_receipt)})
    no_receipt_path = tmp_path / "no_receipt.jsonl"
    no_receipt_path.write_text(
        json.dumps(no_receipt.model_dump(mode="json")) + "\n", encoding="utf-8"
    )
    with pytest.raises(RlvrPilotError, match="receipt_id"):
        load_verified_rlvr_trajectories(no_receipt_path, held_out_problem_ids=held_out_ids)

    # 6. Duplicate JSON key fails closed.
    dup_path = tmp_path / "dup.jsonl"
    dup_path.write_text('{"a": 1, "a": 2}\n', encoding="utf-8")
    with pytest.raises(RlvrPilotError, match="duplicate JSON key"):
        load_verified_rlvr_trajectories(dup_path, held_out_problem_ids=held_out_ids)

    # 6. Zero-variance GRPO group produces zero advantages and informative_groups == 0.
    same_reward_a = _make_trajectory(
        problem_id=train_ids[0],
        diff="--- a/x.dfy\n+++ b/x.dfy\n@@ -1 +1 @@\n-a\n+b1\n",
        verdict=Verdict.FAIL,
        metric=0.0,
    )
    same_reward_b = _make_trajectory(
        problem_id=train_ids[0],
        diff="--- a/x.dfy\n+++ b/x.dfy\n@@ -1 +1 @@\n-a\n+b2\n",
        verdict=Verdict.FAIL,
        metric=0.0,
    )
    examples, informative, degenerate = build_grpo_training_examples([same_reward_a, same_reward_b])
    assert len(examples) == 2
    assert informative == 0
    assert degenerate == 1
    assert all(ex.advantage == 0.0 and not ex.has_learning_signal for ex in examples)


def _make_eval_summary(
    *,
    label: str,
    task_verdicts: list[tuple[str, Verdict]],
    replay_ok: bool = True,
) -> PilotEvalSummary:
    items = tuple(
        HeldOutTaskResult(
            task_id=tid,
            problem_id=tid,
            attempt_id=sha256_text(f"{label}:{tid}:attempt"),
            receipt_id=sha256_text(f"{label}:{tid}:receipt"),
            verdict=verdict,
            metric_value=1.0 if verdict is Verdict.PASS else 0.0,
            security_acceptance=False,
            evidence_level=3 if verdict is Verdict.PASS else 1,
            cost_usd=0.002,
        )
        for tid, verdict in task_verdicts
    )
    return PilotEvalSummary(model_label=label, task_results=items, ledger_replay_ok=replay_ok)


def test_evaluate_claim_1b_kill_criterion_and_markdown() -> None:
    ds_sha = "f" * 64
    held = [f"held-{i}" for i in range(8)]
    train = ["train-0", "train-1"]

    # Positive lift: 2/8 (25%) -> 5/8 (62.5%) = +37.5 pp (>= +5.0 pp).
    pre_ok = _make_eval_summary(
        label="base",
        task_verdicts=[(t, Verdict.PASS if i < 2 else Verdict.FAIL) for i, t in enumerate(held)],
    )
    post_ok = _make_eval_summary(
        label="lora",
        task_verdicts=[(t, Verdict.PASS if i < 5 else Verdict.FAIL) for i, t in enumerate(held)],
    )
    report_ok = evaluate_claim_1b_pilot(
        pre_ok,
        post_ok,
        dataset_sha256=ds_sha,
        train_problem_ids=train,
        gpu_cost_usd=4.0,
        frontier_equivalent_cost_usd=10.0,
    )
    assert report_ok.status == "CLAIM_1B_SUPPORTED"
    assert report_ok.pass_at_1_lift_pp == 37.5
    assert len(report_ok.newly_solved_task_ids) == 3
    assert report_ok.regressed_task_ids == ()
    md = render_pilot_report_markdown(report_ok)
    assert "CLAIM_1B_SUPPORTED" in md
    assert "+37.50 pp" in md

    # Negative lift below +5 pp triggers Risk 3 kill criterion honestly.
    post_flat = _make_eval_summary(
        label="lora-flat",
        task_verdicts=[(t, Verdict.PASS if i < 2 else Verdict.FAIL) for i, t in enumerate(held)],
    )
    report_kill = evaluate_claim_1b_pilot(
        pre_ok,
        post_flat,
        dataset_sha256=ds_sha,
        train_problem_ids=train,
    )
    assert report_kill.status == "CLAIM_1B_FALSIFIED_KILL_CRITERION"
    assert any("below the Risk 3 threshold" in r for r in report_kill.decision_reasons)

    # GPU cost exceeding frontier cost triggers Risk 3 kill criterion even with lift.
    report_cost_kill = evaluate_claim_1b_pilot(
        pre_ok,
        post_ok,
        dataset_sha256=ds_sha,
        train_problem_ids=train,
        gpu_cost_usd=25.0,
        frontier_equivalent_cost_usd=10.0,
    )
    assert report_cost_kill.status == "CLAIM_1B_FALSIFIED_KILL_CRITERION"
    assert any("exceeds frontier" in r for r in report_cost_kill.decision_reasons)

    # Replay failure triggers kill criterion.
    post_bad_replay = _make_eval_summary(
        label="lora-bad-replay",
        task_verdicts=[(t, Verdict.PASS if i < 5 else Verdict.FAIL) for i, t in enumerate(held)],
        replay_ok=False,
    )
    report_replay_kill = evaluate_claim_1b_pilot(
        pre_ok,
        post_bad_replay,
        dataset_sha256=ds_sha,
        train_problem_ids=train,
    )
    assert report_replay_kill.status == "CLAIM_1B_FALSIFIED_KILL_CRITERION"


def test_run_rlvr_pilot_cli_end_to_end_prepare_train_evaluate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli = _load_pilot_cli()
    train_tasks = list_dafny_repair_tasks(split="train")
    t0 = train_tasks[0].task_id

    rec_pass = _make_trajectory(
        problem_id=t0,
        diff="--- a/x.dfy\n+++ b/x.dfy\n@@ -1 +1 @@\n-bad\n+good\n",
        verdict=Verdict.PASS,
        metric=1.0,
        promoted=True,
    )
    rec_fail = _make_trajectory(
        problem_id=t0,
        diff="--- a/x.dfy\n+++ b/x.dfy\n@@ -1 +1 @@\n-bad\n+still_bad\n",
        verdict=Verdict.FAIL,
        metric=0.0,
    )
    src_jsonl = tmp_path / "rlvr_in.jsonl"
    TrajectoryExporter.export_rlvr_jsonl([rec_pass, rec_fail], src_jsonl)

    dataset_dir = tmp_path / "dataset"
    rc_prep = cli.main(["prepare", "--input", str(src_jsonl), "--out-dir", str(dataset_dir)])
    assert rc_prep == 0
    prep_out = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert prep_out["status"] == "prepared"
    assert prep_out["informative_groups"] == 1

    train_dir = tmp_path / "train"
    rc_train = cli.main(
        [
            "train",
            "--dataset-dir",
            str(dataset_dir),
            "--out-dir",
            str(train_dir),
            "--backend",
            "dry-run",
        ]
    )
    assert rc_train == 0
    train_out = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert train_out["status"] == "dry_run_verified"

    # Evaluate must fail closed without --allow-unsandboxed-reason.
    eval_dir = tmp_path / "eval"
    rc_no_reason = cli.main(
        [
            "evaluate",
            "--dataset-dir",
            str(dataset_dir),
            "--out-dir",
            str(eval_dir),
            "--demo-scripted",
            "--limit",
            "4",
        ]
    )
    assert rc_no_reason == 1
    _ = capsys.readouterr()

    # Evaluate with explicit reason succeeds end-to-end through Witness + LedgerStore.
    rc_eval = cli.main(
        [
            "evaluate",
            "--dataset-dir",
            str(dataset_dir),
            "--out-dir",
            str(eval_dir),
            "--allow-unsandboxed-reason",
            "offline deterministic Claim 1B pilot test",
            "--demo-scripted",
            "--limit",
            "4",
            "--demo-pre-solved",
            "1",
            "--demo-post-solved",
            "3",
        ]
    )
    assert rc_eval == 0
    eval_out = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert eval_out["status"] == "CLAIM_1B_SUPPORTED"
    assert eval_out["pass_at_1_lift_pp"] == 50.0
    assert (eval_dir / "claim_1b_report.json").is_file()
    assert (eval_dir / "claim_1b_report.md").is_file()

    # Negative result path: pre == post (0 pp lift) returns 0 with honest FALSIFIED report.
    eval_neg_dir = tmp_path / "eval-neg"
    rc_neg = cli.main(
        [
            "evaluate",
            "--dataset-dir",
            str(dataset_dir),
            "--out-dir",
            str(eval_neg_dir),
            "--allow-unsandboxed-reason",
            "offline deterministic negative-result pilot test",
            "--demo-scripted",
            "--limit",
            "4",
            "--demo-pre-solved",
            "1",
            "--demo-post-solved",
            "1",
        ]
    )
    assert rc_neg == 0
    neg_out = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert neg_out["status"] == "CLAIM_1B_FALSIFIED_KILL_CRITERION"
    assert neg_out["pass_at_1_lift_pp"] == 0.0
