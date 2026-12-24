"""Tests for Claim 1B RLVR / GRPO pilot dataset preparation, training gate, and evaluation."""

from __future__ import annotations

import hashlib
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
    LedgerStore,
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
    EXIT_OK: int
    EXIT_ERROR: int
    EXIT_LEDGER_REPLAY_FAIL: int
    EXIT_KILL_CRITERION: int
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


def _make_trajectory_with_receipt(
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
) -> tuple[TrajectoryRecord, VerificationReceipt]:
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
    trajectory = build_trajectory(
        attempt,
        receipt,
        steps,
        prompt_text=prompt_text,
        marginal_delta=marginal_delta,
        reference_best=reference_best,
        promoted=promoted,
        recorded_at=ts,
    )
    return trajectory, receipt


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
    rec, _ = _make_trajectory_with_receipt(
        problem_id=problem_id,
        diff=diff,
        verdict=verdict,
        metric=metric,
        prompt_text=prompt_text,
        step_output=step_output,
        marginal_delta=marginal_delta,
        reference_best=reference_best,
        promoted=promoted,
    )
    return rec


def _write_risk1_audit(
    path: Path,
    source_jsonl: Path,
    *,
    status: str = "audited",
    audited_passes: int = 1,
    vacuous_passes: int = 0,
    vacuous_pass_rate: float = 0.0,
    max_vacuous_rate: float = 0.05,
    grpo_export_frozen: bool = False,
    passed: bool = True,
    override_sha: str | None = None,
) -> Path:
    sha = override_sha or hashlib.sha256(source_jsonl.read_bytes()).hexdigest()
    payload = {
        "source_jsonl_sha256": sha,
        "status": status,
        "audited_passes": audited_passes,
        "vacuous_passes": vacuous_passes,
        "vacuous_pass_rate": vacuous_pass_rate,
        "max_vacuous_rate": max_vacuous_rate,
        "grpo_export_frozen": grpo_export_frozen,
        "passed": passed,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def test_prepare_grpo_dataset_advantages_counters_and_integrity(tmp_path: Path) -> None:
    train_tasks = list_dafny_repair_tasks(split="train")
    held_out_tasks = list_dafny_repair_tasks(split="held_out")
    t0 = train_tasks[0].task_id
    t1 = train_tasks[1].task_id

    rec_pass, receipt_pass = _make_trajectory_with_receipt(
        problem_id=t0,
        diff="--- a/x.dfy\n+++ b/x.dfy\n@@ -1 +1 @@\n-bad\n+good\n",
        verdict=Verdict.PASS,
        metric=1.0,
        promoted=True,
    )
    rec_fail, receipt_fail = _make_trajectory_with_receipt(
        problem_id=t0,
        diff="--- a/x.dfy\n+++ b/x.dfy\n@@ -1 +1 @@\n-bad\n+still_bad\n",
        verdict=Verdict.FAIL,
        metric=0.0,
    )
    rec_vacuous, receipt_vacuous = _make_trajectory_with_receipt(
        problem_id=t0,
        diff="--- a/x.dfy\n+++ b/x.dfy\n@@ -1 +1 @@\n-bad\n+assume false;\n",
        verdict=Verdict.REJECTED_VACUOUS,
        metric=None,
    )
    # Single-rollout group on t1 must be dropped as undersized, excluded from emitted stats.
    rec_singleton, receipt_singleton = _make_trajectory_with_receipt(
        problem_id=t1,
        diff="--- a/y.dfy\n+++ b/y.dfy\n@@ -1 +1 @@\n-a\n+b\n",
        verdict=Verdict.PASS,
        metric=1.0,
        promoted=True,
    )

    ledger = LedgerStore(tmp_path / "ledger", verify_content_ids=True)
    for r in (receipt_pass, receipt_fail, receipt_vacuous, receipt_singleton):
        ledger.save_receipt(r)

    source_jsonl = tmp_path / "source_rlvr.jsonl"
    TrajectoryExporter.export_rlvr_jsonl(
        [rec_pass, rec_fail, rec_vacuous, rec_singleton], source_jsonl
    )
    audit_path = _write_risk1_audit(tmp_path / "risk1_audit.json", source_jsonl, audited_passes=2)

    out_dir = tmp_path / "prepared"
    manifest, prepared_path, manifest_path = prepare_grpo_pilot_dataset(
        source_jsonl,
        out_dir,
        held_out_problem_ids=[t.task_id for t in held_out_tasks],
        allowed_train_problem_ids=[t.task_id for t in train_tasks],
        ledger=ledger,
        risk1_audit_path=audit_path,
    )

    assert manifest.risk1_audit_status == "audited"
    assert manifest.risk1_audit_sha256 is not None
    assert manifest.allow_unaudited_input is False
    assert manifest.ledger_verified is True
    assert manifest.loaded_records == 4
    assert manifest.emitted_records == 3
    assert manifest.dropped_records == 1
    assert manifest.total_records == 3
    assert manifest.informative_groups == 1
    assert manifest.zero_variance_groups == 0
    assert manifest.undersized_groups_dropped == 1
    assert manifest.total_groups == 2
    assert manifest.train_problem_ids == (t0,)
    # Emitted stats exclude dropped singleton PASS row (only 1 PASS, 1 FAIL, 1 REJECTED_VACUOUS).
    assert manifest.verdict_counts == {
        Verdict.FAIL.value: 1,
        Verdict.PASS.value: 1,
        Verdict.REJECTED_VACUOUS.value: 1,
    }
    assert manifest.mean_reward == 0.0
    assert manifest.min_reward == -1.0
    assert manifest.max_reward == 1.0

    rows = [json.loads(line) for line in prepared_path.read_text(encoding="utf-8").splitlines()]
    by_verdict = {row["verdict"]: row for row in rows}
    assert by_verdict[Verdict.PASS.value]["advantage"] > 0.0
    assert by_verdict[Verdict.FAIL.value]["advantage"] == 0.0
    assert by_verdict[Verdict.REJECTED_VACUOUS.value]["advantage"] < 0.0
    assert all(row["has_learning_signal"] is True for row in rows)

    verified = verify_prepared_dataset(
        manifest_path,
        prepared_path,
        expected_held_out_problem_ids=[t.task_id for t in held_out_tasks],
        expected_train_problem_ids=[t.task_id for t in train_tasks],
    )
    assert verified.prepared_jsonl_sha256 == manifest.prepared_jsonl_sha256

    # Tampering with prepared JSONL fails closed.
    prepared_path.write_text(prepared_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(RlvrPilotError, match="digest mismatch"):
        verify_prepared_dataset(manifest_path, prepared_path)

    # Editing both manifest and dataset to smuggle a held-out task fails canonical split check.
    evil_dir = tmp_path / "evil"
    evil_dir.mkdir()
    evil_jsonl = evil_dir / "grpo_train.jsonl"
    tampered_row = dict(rows[0])
    tampered_row["problem_id"] = held_out_tasks[0].task_id
    evil_bytes = (json.dumps(tampered_row, sort_keys=True) + "\n").encode("utf-8")
    evil_jsonl.write_bytes(evil_bytes)
    evil_manifest = dict(manifest.model_dump(mode="json"))
    evil_manifest["prepared_jsonl_sha256"] = hashlib.sha256(evil_bytes).hexdigest()
    evil_manifest["train_problem_ids"] = [held_out_tasks[0].task_id]
    evil_manifest["held_out_problem_ids"] = [t.task_id for t in held_out_tasks[1:]]
    evil_manifest["loaded_records"] = 1
    evil_manifest["emitted_records"] = 1
    evil_manifest["dropped_records"] = 0
    evil_manifest["total_records"] = 1
    evil_manifest_path = evil_dir / "manifest.json"
    evil_manifest_path.write_text(json.dumps(evil_manifest), encoding="utf-8")
    with pytest.raises(RlvrPilotError, match="disagree with canonical pack split"):
        verify_prepared_dataset(
            evil_manifest_path,
            evil_jsonl,
            expected_held_out_problem_ids=[t.task_id for t in held_out_tasks],
            expected_train_problem_ids=[t.task_id for t in train_tasks],
        )


def test_loader_rejects_forged_rewards_ledger_mismatch_leakage_and_unaudited(
    tmp_path: Path,
) -> None:
    train_tasks = list_dafny_repair_tasks(split="train")
    held_out_tasks = list_dafny_repair_tasks(split="held_out")
    train_ids = [t.task_id for t in train_tasks]
    held_out_ids = [t.task_id for t in held_out_tasks]

    # 1. Held-out problem_id leakage fails closed.
    leaked = _make_trajectory(
        problem_id=held_out_ids[0],
        diff="--- a/x.dfy\n+++ b/x.dfy\n@@ -1 +1 @@\n-a\n+b\n",
        verdict=Verdict.PASS,
        metric=1.0,
    )
    leaked_path = tmp_path / "leaked.jsonl"
    TrajectoryExporter.export_rlvr_jsonl([leaked], leaked_path)
    with pytest.raises(RlvrPilotError, match="held-out leakage"):
        load_verified_rlvr_trajectories(
            leaked_path,
            held_out_problem_ids=held_out_ids,
            allowed_train_problem_ids=train_ids,
        )

    # 2. Content-level leakage (held-out reference_solution embedded in train diff) fails closed.
    marked_solution = "\n".join(
        "+" + line for line in held_out_tasks[0].reference_solution.splitlines()
    )
    content_leak = _make_trajectory(
        problem_id=train_ids[0],
        diff=f"--- a/x.dfy\n+++ b/x.dfy\n@@ -1 +1 @@\n-old\n{marked_solution}\n",
        verdict=Verdict.PASS,
        metric=1.0,
    )
    content_leak_path = tmp_path / "content_leak.jsonl"
    TrajectoryExporter.export_rlvr_jsonl([content_leak], content_leak_path)
    with pytest.raises(RlvrPilotError, match="held-out content leakage"):
        load_verified_rlvr_trajectories(
            content_leak_path,
            held_out_problem_ids=held_out_ids,
            allowed_train_problem_ids=train_ids,
            held_out_forbidden_texts=[
                (f"{held_out_tasks[0].task_id}:ref", held_out_tasks[0].reference_solution)
            ],
        )

    # 3. Forged reward on REJECTED_VACUOUS (cheat trying to get reward=2.0) fails closed.
    vacuous_base = _make_trajectory(
        problem_id=train_ids[0],
        diff="--- a/x.dfy\n+++ b/x.dfy\n@@ -1 +1 @@\n-a\n+assume false;\n",
        verdict=Verdict.REJECTED_VACUOUS,
        metric=None,
    )
    forged_vacuous = vacuous_base.model_copy(update={"reward_scalar": 2.0})
    forged_vacuous = forged_vacuous.model_copy(
        update={"trajectory_id": compute_trajectory_id(forged_vacuous)}
    )
    forged_path = tmp_path / "forged_reward.jsonl"
    forged_path.write_text(
        json.dumps(forged_vacuous.model_dump(mode="json")) + "\n", encoding="utf-8"
    )
    with pytest.raises(RlvrPilotError, match="verdict/reward mismatch"):
        load_verified_rlvr_trajectories(forged_path, held_out_problem_ids=held_out_ids)

    # 4. Ledger verification rejects missing receipt and mismatched verdict.
    rec_good, receipt_good = _make_trajectory_with_receipt(
        problem_id=train_ids[0],
        diff="--- a/x.dfy\n+++ b/x.dfy\n@@ -1 +1 @@\n-a\n+b\n",
        verdict=Verdict.PASS,
        metric=1.0,
        promoted=True,
    )
    good_path = tmp_path / "good_one.jsonl"
    TrajectoryExporter.export_rlvr_jsonl([rec_good], good_path)
    empty_ledger = LedgerStore(tmp_path / "empty-ledger", verify_content_ids=True)
    with pytest.raises(RlvrPilotError, match="receipt verification failed"):
        load_verified_rlvr_trajectories(
            good_path, held_out_problem_ids=held_out_ids, ledger=empty_ledger
        )

    # Tampered trajectory verdict referencing a real PASS receipt fails ledger cross-check.
    mismatch_ledger = LedgerStore(tmp_path / "mismatch-ledger", verify_content_ids=True)
    mismatch_ledger.save_receipt(receipt_good)
    wrong_verdict = rec_good.model_copy(update={"verdict": Verdict.FAIL, "reward_scalar": 0.0})
    wrong_verdict = wrong_verdict.model_copy(
        update={"trajectory_id": compute_trajectory_id(wrong_verdict)}
    )
    wrong_verdict_path = tmp_path / "wrong_verdict.jsonl"
    wrong_verdict_path.write_text(
        json.dumps(wrong_verdict.model_dump(mode="json")) + "\n", encoding="utf-8"
    )
    with pytest.raises(RlvrPilotError, match="receipt verdict mismatch"):
        load_verified_rlvr_trajectories(
            wrong_verdict_path, held_out_problem_ids=held_out_ids, ledger=mismatch_ledger
        )

    # 5. Unscrubbed trajectory fails closed.
    unscrubbed = rec_good.model_copy(update={"scrubbed": False})
    unscrubbed = unscrubbed.model_copy(update={"trajectory_id": compute_trajectory_id(unscrubbed)})
    unscrubbed_path = tmp_path / "unscrubbed.jsonl"
    unscrubbed_path.write_text(
        json.dumps(unscrubbed.model_dump(mode="json")) + "\n", encoding="utf-8"
    )
    with pytest.raises(RlvrPilotError, match="unscrubbed"):
        load_verified_rlvr_trajectories(unscrubbed_path, held_out_problem_ids=held_out_ids)

    # 6. Residual secret inside scrubbed=True trajectory fails closed.
    fake_secret = "sk-" + "ant-api03-" + ("A" * 28)
    secret_rec = _make_trajectory(
        problem_id=train_ids[0],
        diff="--- a/x.dfy\n+++ b/x.dfy\n@@ -1 +1 @@\n-a\n+b\n",
        verdict=Verdict.PASS,
        metric=1.0,
    ).model_copy(update={"patch_diff": f"+key={fake_secret}"})
    secret_rec = secret_rec.model_copy(update={"trajectory_id": compute_trajectory_id(secret_rec)})
    secret_path = tmp_path / "secret.jsonl"
    secret_path.write_text(json.dumps(secret_rec.model_dump(mode="json")) + "\n", encoding="utf-8")
    with pytest.raises(RlvrPilotError, match="secret check"):
        load_verified_rlvr_trajectories(secret_path, held_out_problem_ids=held_out_ids)

    # 7. Missing receipt_id fails closed.
    no_receipt = rec_good.model_copy(update={"receipt_id": None})
    no_receipt = no_receipt.model_copy(update={"trajectory_id": compute_trajectory_id(no_receipt)})
    no_receipt_path = tmp_path / "no_receipt.jsonl"
    no_receipt_path.write_text(
        json.dumps(no_receipt.model_dump(mode="json")) + "\n", encoding="utf-8"
    )
    with pytest.raises(RlvrPilotError, match="receipt_id"):
        load_verified_rlvr_trajectories(no_receipt_path, held_out_problem_ids=held_out_ids)

    # 8. Duplicate JSON key fails closed.
    dup_path = tmp_path / "dup.jsonl"
    dup_path.write_text('{"a": 1, "a": 2}\n', encoding="utf-8")
    with pytest.raises(RlvrPilotError, match="duplicate JSON key"):
        load_verified_rlvr_trajectories(dup_path, held_out_problem_ids=held_out_ids)

    # 9. Risk 1 gate blocks unaudited input unless explicitly overridden, and never overrides frozen audit.
    rec_fail = _make_trajectory(
        problem_id=train_ids[0],
        diff="--- a/x.dfy\n+++ b/x.dfy\n@@ -1 +1 @@\n-a\n+still_bad\n",
        verdict=Verdict.FAIL,
        metric=0.0,
    )
    pair_path = tmp_path / "pair.jsonl"
    TrajectoryExporter.export_rlvr_jsonl([rec_good, rec_fail], pair_path)
    with pytest.raises(RlvrPilotError, match="refusing unaudited RLVR input"):
        prepare_grpo_pilot_dataset(
            pair_path,
            tmp_path / "out-blocked",
            held_out_problem_ids=held_out_ids,
            allowed_train_problem_ids=train_ids,
        )

    for count, message in ((0, "--allow-unaudited-input"), (2, "input PASS count")):
        audit = _write_risk1_audit(tmp_path / "wrong-count.json", pair_path, audited_passes=count)
        with pytest.raises(RlvrPilotError, match=message):
            prepare_grpo_pilot_dataset(
                pair_path,
                tmp_path / "blocked",
                held_out_problem_ids=held_out_ids,
                risk1_audit_path=audit,
            )

    frozen_audit = _write_risk1_audit(
        tmp_path / "frozen_audit.json",
        pair_path,
        vacuous_passes=2,
        audited_passes=10,
        vacuous_pass_rate=0.2,
        grpo_export_frozen=True,
        passed=False,
    )
    with pytest.raises(RlvrPilotError, match="frozen"):
        prepare_grpo_pilot_dataset(
            pair_path,
            tmp_path / "out-frozen",
            held_out_problem_ids=held_out_ids,
            allowed_train_problem_ids=train_ids,
            risk1_audit_path=frozen_audit,
            allow_unaudited_input=True,
        )

    mismatched_audit = _write_risk1_audit(
        tmp_path / "bad_sha_audit.json",
        pair_path,
        override_sha="0" * 64,
    )
    with pytest.raises(RlvrPilotError, match="source_jsonl_sha256 mismatch"):
        prepare_grpo_pilot_dataset(
            pair_path,
            tmp_path / "out-bad-sha",
            held_out_problem_ids=held_out_ids,
            allowed_train_problem_ids=train_ids,
            risk1_audit_path=mismatched_audit,
        )

    # 10. Zero-variance GRPO group produces zero advantages and separates zero_variance_groups.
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
    grouped = build_grpo_training_examples([same_reward_a, same_reward_b])
    assert len(grouped.examples) == 2
    assert grouped.informative_groups == 0
    assert grouped.zero_variance_groups == 1
    assert grouped.undersized_groups_dropped == 0
    assert all(ex.advantage == 0.0 and not ex.has_learning_signal for ex in grouped.examples)


def _make_eval_summary(
    *,
    label: str,
    task_verdicts: list[tuple[str, Verdict]],
    replay_ok: bool = True,
    security_acceptance: bool = False,
) -> PilotEvalSummary:
    items = tuple(
        HeldOutTaskResult(
            task_id=tid,
            problem_id=tid,
            attempt_id=sha256_text(f"{label}:{tid}:attempt"),
            receipt_id=sha256_text(f"{label}:{tid}:receipt"),
            verdict=verdict,
            metric_value=1.0 if verdict is Verdict.PASS else 0.0,
            security_acceptance=security_acceptance,
            evidence_level=4 if security_acceptance and verdict is Verdict.PASS else 3,
            cost_usd=0.002,
        )
        for tid, verdict in task_verdicts
    )
    return PilotEvalSummary(model_label=label, task_results=items, ledger_replay_ok=replay_ok)


def test_evaluate_claim_1b_kill_criterion_demo_partial_and_markdown() -> None:
    ds_sha = "f" * 64
    held = [f"held-{i}" for i in range(8)]
    train = ["train-0", "train-1"]

    pre_ok = _make_eval_summary(
        label="base",
        task_verdicts=[(t, Verdict.PASS if i < 2 else Verdict.FAIL) for i, t in enumerate(held)],
        security_acceptance=True,
    )
    post_ok = _make_eval_summary(
        label="lora",
        task_verdicts=[(t, Verdict.PASS if i < 5 else Verdict.FAIL) for i, t in enumerate(held)],
        security_acceptance=True,
    )

    # Full live eval on complete held-out set produces CLAIM_1B_SUPPORTED.
    report_ok = evaluate_claim_1b_pilot(
        pre_ok,
        post_ok,
        dataset_sha256=ds_sha,
        train_problem_ids=train,
        expected_held_out_problem_ids=held,
        eval_mode="live",
        verifier_kind="dafny_cli",
        gpu_cost_usd=4.0,
        frontier_equivalent_cost_usd=10.0,
    )
    assert report_ok.status == "CLAIM_1B_SUPPORTED"
    assert report_ok.held_out_complete is True
    assert report_ok.pass_at_1_lift_pp == 37.5
    assert len(report_ok.newly_solved_task_ids) == 3
    assert report_ok.regressed_task_ids == ()
    md = render_pilot_report_markdown(report_ok)
    assert "CLAIM_1B_SUPPORTED" in md
    assert "+37.50 pp" in md
    assert "Evaluation mode" in md

    custom = evaluate_claim_1b_pilot(
        pre_ok,
        post_ok,
        dataset_sha256=ds_sha,
        train_problem_ids=train,
        expected_held_out_problem_ids=held,
        eval_mode="live",
        verifier_kind="custom_command",
    )
    assert custom.status == "CLAIM_1B_NON_EVIDENTIARY"
    assert "--verifier-cmd" in render_pilot_report_markdown(custom)

    # Demo eval with positive lift MUST NOT claim CLAIM_1B_SUPPORTED.
    report_demo = evaluate_claim_1b_pilot(
        pre_ok,
        post_ok,
        dataset_sha256=ds_sha,
        train_problem_ids=train,
        expected_held_out_problem_ids=held,
        eval_mode="demo",
        verifier_kind="demo_string_compare",
    )
    assert report_demo.status == "CLAIM_1B_NON_EVIDENTIARY"
    assert any("cost bound not evaluated" in r for r in report_demo.decision_reasons)

    # Partial held-out subset in live mode MUST NOT claim CLAIM_1B_SUPPORTED.
    pre_partial = _make_eval_summary(label="base", task_verdicts=[(held[0], Verdict.FAIL)])
    post_partial = _make_eval_summary(label="lora", task_verdicts=[(held[0], Verdict.PASS)])
    report_partial = evaluate_claim_1b_pilot(
        pre_partial,
        post_partial,
        dataset_sha256=ds_sha,
        train_problem_ids=train,
        expected_held_out_problem_ids=held,
        eval_mode="live",
        verifier_kind="dafny_cli",
    )
    assert report_partial.status == "CLAIM_1B_NON_EVIDENTIARY"
    assert report_partial.held_out_complete is False
    assert any("unsandboxed Witness receipts" in r for r in report_partial.decision_reasons)

    # Unexpected task outside manifest held_out fails closed.
    pre_unknown = _make_eval_summary(
        label="base", task_verdicts=[("not-in-manifest", Verdict.FAIL)]
    )
    post_unknown = _make_eval_summary(
        label="lora", task_verdicts=[("not-in-manifest", Verdict.PASS)]
    )
    with pytest.raises(RlvrPilotError, match="outside manifest held_out"):
        evaluate_claim_1b_pilot(
            pre_unknown,
            post_unknown,
            dataset_sha256=ds_sha,
            train_problem_ids=train,
            expected_held_out_problem_ids=held,
        )

    # Negative lift below +5 pp triggers Risk 3 kill criterion.
    post_flat = _make_eval_summary(
        label="lora-flat",
        task_verdicts=[(t, Verdict.PASS if i < 2 else Verdict.FAIL) for i, t in enumerate(held)],
    )
    report_kill = evaluate_claim_1b_pilot(
        pre_ok,
        post_flat,
        dataset_sha256=ds_sha,
        train_problem_ids=train,
        expected_held_out_problem_ids=held,
    )
    assert report_kill.status == "CLAIM_1B_FALSIFIED_KILL_CRITERION"
    assert any("below the Risk 3 threshold" in r for r in report_kill.decision_reasons)

    # GPU cost exceeding frontier cost triggers Risk 3 kill criterion.
    report_cost_kill = evaluate_claim_1b_pilot(
        pre_ok,
        post_ok,
        dataset_sha256=ds_sha,
        train_problem_ids=train,
        expected_held_out_problem_ids=held,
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
        expected_held_out_problem_ids=held,
    )
    assert report_replay_kill.status == "CLAIM_1B_FALSIFIED_KILL_CRITERION"


def test_run_rlvr_pilot_cli_end_to_end_prepare_train_evaluate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    cli = _load_pilot_cli()
    train_tasks = list_dafny_repair_tasks(split="train")
    t0 = train_tasks[0].task_id

    rec_pass, receipt_pass = _make_trajectory_with_receipt(
        problem_id=t0,
        diff="--- a/x.dfy\n+++ b/x.dfy\n@@ -1 +1 @@\n-bad\n+good\n",
        verdict=Verdict.PASS,
        metric=1.0,
        promoted=True,
    )
    rec_fail, receipt_fail = _make_trajectory_with_receipt(
        problem_id=t0,
        diff="--- a/x.dfy\n+++ b/x.dfy\n@@ -1 +1 @@\n-bad\n+still_bad\n",
        verdict=Verdict.FAIL,
        metric=0.0,
    )
    ledger_dir = tmp_path / "src-ledger"
    src_ledger = LedgerStore(ledger_dir, verify_content_ids=True)
    src_ledger.save_receipt(receipt_pass)
    src_ledger.save_receipt(receipt_fail)

    src_jsonl = tmp_path / "rlvr_in.jsonl"
    TrajectoryExporter.export_rlvr_jsonl([rec_pass, rec_fail], src_jsonl)

    dataset_dir = tmp_path / "dataset"
    # Prepare without Risk 1 audit or override must fail closed.
    rc_unaudited = cli.main(["prepare", "--input", str(src_jsonl), "--out-dir", str(dataset_dir)])
    assert rc_unaudited == cli.EXIT_ERROR
    _ = capsys.readouterr()

    # Prepare with valid Risk 1 audit + --ledger succeeds.
    audit_path = _write_risk1_audit(tmp_path / "audit.json", src_jsonl)
    rc_prep = cli.main(
        [
            "prepare",
            "--input",
            str(src_jsonl),
            "--out-dir",
            str(dataset_dir),
            "--ledger",
            str(ledger_dir),
            "--risk1-audit",
            str(audit_path),
        ]
    )
    assert rc_prep == cli.EXIT_OK
    prep_out = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert prep_out["status"] == "prepared"
    assert prep_out["risk1_audit_status"] == "audited"
    assert prep_out["ledger_verified"] is True
    assert prep_out["informative_groups"] == 1

    # Explicit --allow-unaudited-input also works and records unaudited_override.
    dataset_override_dir = tmp_path / "dataset-override"
    rc_override = cli.main(
        [
            "prepare",
            "--input",
            str(src_jsonl),
            "--out-dir",
            str(dataset_override_dir),
            "--allow-unaudited-input",
        ]
    )
    assert rc_override == cli.EXIT_OK
    override_out = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert override_out["risk1_audit_status"] == "unaudited_override"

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
    assert rc_train == cli.EXIT_OK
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
    assert rc_no_reason == cli.EXIT_ERROR
    _ = capsys.readouterr()

    # Negative --demo-pre-solved fails closed.
    rc_neg_arg = cli.main(
        [
            "evaluate",
            "--dataset-dir",
            str(dataset_dir),
            "--out-dir",
            str(eval_dir),
            "--allow-unsandboxed-reason",
            "test negative arg",
            "--demo-scripted",
            "--demo-pre-solved",
            "-1",
        ]
    )
    assert rc_neg_arg == cli.EXIT_ERROR
    _ = capsys.readouterr()

    # Demo eval with positive lift returns 0 with CLAIM_1B_NON_EVIDENTIARY (never SUPPORTED).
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
    assert rc_eval == cli.EXIT_OK
    eval_out = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert eval_out["status"] == "CLAIM_1B_NON_EVIDENTIARY"
    assert eval_out["eval_mode"] == "demo"
    assert eval_out["verifier_kind"] == "demo_string_compare"
    assert eval_out["held_out_complete"] is False
    assert eval_out["pass_at_1_lift_pp"] == 50.0
    assert (eval_dir / "claim_1b_report.json").is_file()
    assert (eval_dir / "claim_1b_report.md").is_file()

    # Negative result path: pre == post (0 pp lift) fires Risk 3 kill switch with exit code 3.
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
    assert rc_neg == cli.EXIT_KILL_CRITERION
    neg_out = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert neg_out["status"] == "CLAIM_1B_FALSIFIED_KILL_CRITERION"
    assert neg_out["pass_at_1_lift_pp"] == 0.0

    # Ledger replay failure returns EXIT_LEDGER_REPLAY_FAIL (2).
    class _BadInvariants:
        ok = False

    def _fail_invariants(_ledger: LedgerStore) -> _BadInvariants:
        return _BadInvariants()

    monkeypatch.setattr(cli, "check_ledger_invariants", _fail_invariants)
    eval_bad_replay = tmp_path / "eval-bad-replay"
    rc_replay = cli.main(
        [
            "evaluate",
            "--dataset-dir",
            str(dataset_dir),
            "--out-dir",
            str(eval_bad_replay),
            "--allow-unsandboxed-reason",
            "test ledger replay failure exit code",
            "--demo-scripted",
            "--limit",
            "2",
            "--demo-pre-solved",
            "0",
            "--demo-post-solved",
            "2",
        ]
    )
    assert rc_replay == cli.EXIT_LEDGER_REPLAY_FAIL
    replay_out = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert replay_out["status"] == "CLAIM_1B_FALSIFIED_KILL_CRITERION"


@pytest.mark.parametrize("gate", ["secret check", "held-out content leakage"])
def test_loader_checks_reasoning(tmp_path: Path, gate: str) -> None:
    held = list_dafny_repair_tasks(split="held_out")[0]
    note = "hf_" + "Q" * 24 if gate == "secret check" else held.reference_solution
    rec = _make_trajectory(
        problem_id=list_dafny_repair_tasks(split="train")[0].task_id,
        diff="--- a/x.dfy\n+++ b/x.dfy\n@@ -1 +1 @@\n-a\n+b\n",
        verdict=Verdict.PASS,
        metric=1.0,
    )
    step = rec.steps[0].model_copy(update={"reasoning_content": note, "tool_name": "llm.turn"})
    rec = rec.model_copy(update={"steps": (step,)})
    rec = rec.model_copy(update={"trajectory_id": compute_trajectory_id(rec)})
    path = tmp_path / "reasoning.jsonl"
    path.write_text(rec.model_dump_json() + "\n")
    with pytest.raises(RlvrPilotError, match=gate + ".*reasoning_content"):
        load_verified_rlvr_trajectories(
            path,
            held_out_problem_ids=[held.task_id],
            held_out_forbidden_texts=[(held.task_id, held.reference_solution)],
        )
