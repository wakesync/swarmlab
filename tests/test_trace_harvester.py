"""Tests for the fail-closed SwarmLab RLVR / SFT trace harvester."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from pathlib import Path
from typing import cast

import pytest

from swarmlab.rlvr.trace_harvester import (
    SCHEMA_VERSION,
    HarvestConfig,
    HarvestedTrace,
    compute_record_id,
    harvest_run,
    harvest_runs,
    harvest_to_jsonl,
    main,
    redact_secrets,
)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _create_telemetry_db(
    db_path: Path,
    *,
    run_id: str,
    events: list[tuple[int, str, dict[str, object]]],
) -> None:
    con = sqlite3.connect(db_path)
    try:
        con.execute("CREATE TABLE runs (run_id TEXT PRIMARY KEY, next_seq INTEGER NOT NULL)")
        con.execute(
            """
            CREATE TABLE events (
                run_id TEXT NOT NULL,
                seq INTEGER NOT NULL,
                tick INTEGER NOT NULL,
                kind TEXT NOT NULL,
                event_json TEXT NOT NULL,
                event_sha256 TEXT NOT NULL,
                PRIMARY KEY (run_id, seq)
            )
            """
        )
        con.execute("INSERT INTO runs (run_id, next_seq) VALUES (?, ?)", (run_id, len(events) + 1))
        for seq, kind, payload in events:
            raw = json.dumps(payload, sort_keys=True)
            con.execute(
                "INSERT INTO events (run_id, seq, tick, kind, event_json, event_sha256) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (run_id, seq, seq, kind, raw, _sha256(raw)),
            )
        con.commit()
    finally:
        con.close()


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")


def _make_problem(
    run_dir: Path,
    *,
    problem_id: str = "fp2-proved-fast-cpu",
    direction: str = "minimize",
    baseline_metric: float | None = 0.95,
    base_sha: str = "9ceee97713fe8b4602481994976cd52176591d5b",
) -> None:
    _write_json(
        run_dir / "ledger" / "problems" / f"{problem_id}.json",
        {
            "problem_id": problem_id,
            "title": f"Problem {problem_id}",
            "description": "Synthetic test problem",
            "repo_url": "https://example.invalid/repo",
            "base_sha": base_sha,
            "allowed_paths": ["src/fast.rs"],
            "frozen_paths": ["tests/**"],
            "baseline_metric": baseline_metric,
            "verifier": {
                "command": ["python3", "verify.py"],
                "direction": direction,
                "metric_key": "wall_s",
                "parse_mode": "json_stdout",
                "timeout_seconds": 120,
            },
        },
    )


def _make_attempt(
    run_dir: Path,
    *,
    attempt_id: str,
    problem_id: str = "fp2-proved-fast-cpu",
    patch_diff: str = "diff --git a/src/fast.rs b/src/fast.rs\n--- a/src/fast.rs\n+++ b/src/fast.rs\n@@ -1 +1 @@\n-old\n+new\n",
    model_name: str = "auto-gpt-6.3-astra",
    base_sha: str = "9ceee97713fe8b4602481994976cd52176591d5b",
    metadata: dict[str, str] | None = None,
) -> None:
    _write_json(
        run_dir / "ledger" / "attempts" / f"{attempt_id}.json",
        {
            "attempt_id": attempt_id,
            "problem_id": problem_id,
            "parent_attempt_id": None,
            "base_sha": base_sha,
            "contributor_id": "fleet-test",
            "created_at": "2026-12-20T05:05:00+00:00",
            "hypothesis": "synthetic test patch",
            "model": {
                "family": "openai-compatible",
                "model_name": model_name,
                "inference_mode": "api",
            },
            "patch_diff": patch_diff,
            "changed_paths": ["src/fast.rs"],
            "metadata": metadata or {"run_status": "submitted"},
        },
    )


def _make_receipt(
    run_dir: Path,
    *,
    receipt_id: str,
    attempt_id: str,
    problem_id: str = "fp2-proved-fast-cpu",
    verdict: str = "pass",
    metric_value: float | None = 0.90,
    evidence_level: int = 2,
    security_acceptance: bool = True,
    verified_at: str = "2026-12-20T05:10:00+00:00",
    failure_reason: str | None = None,
) -> None:
    _write_json(
        run_dir / "ledger" / "receipts" / f"{receipt_id}.json",
        {
            "receipt_id": receipt_id,
            "attempt_id": attempt_id,
            "problem_id": problem_id,
            "verdict": verdict,
            "metric_value": metric_value,
            "metrics": {"wall_s": metric_value} if metric_value is not None else {},
            "evidence_level": evidence_level,
            "sandbox_kind": "openswarm_firecracker",
            "security_acceptance": security_acceptance,
            "allow_unsandboxed_reason": None,
            "stdout_sha256": "a" * 64,
            "stderr_sha256": "b" * 64,
            "duration_seconds": 12.5,
            "environment_digest": "c" * 64,
            "replayed_from_base_sha": "9ceee97713fe8b4602481994976cd52176591d5b",
            "verified_at": verified_at,
            "failure_reason": failure_reason,
        },
    )


def _make_trajectory(
    run_dir: Path,
    *,
    trajectory_id: str,
    attempt_id: str,
    receipt_id: str | None,
    steps: list[dict[str, object]],
    problem_id: str = "fp2-proved-fast-cpu",
    verdict: str = "pass",
    metric_value: float | None = 0.90,
) -> None:
    traj_path = run_dir / "ledger" / "trajectories" / f"{trajectory_id}.jsonl"
    traj_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "trajectory_id": trajectory_id,
        "attempt_id": attempt_id,
        "problem_id": problem_id,
        "base_sha": "9ceee97713fe8b4602481994976cd52176591d5b",
        "prompt_sha256": "d" * 64,
        "receipt_id": receipt_id,
        "model": {
            "family": "openai-compatible",
            "model_name": "auto-gpt-6.3-astra",
            "inference_mode": "api",
        },
        "steps": steps,
        "patch_diff": "diff --git a/src/fast.rs b/src/fast.rs\n+ok\n",
        "verdict": verdict,
        "metric_value": metric_value,
        "marginal_delta": 0.0,
        "reward_scalar": 0.5,
        "scrubbed": True,
        "recorded_at": "2026-12-20T05:11:00+00:00",
    }
    traj_path.write_text(json.dumps(record, sort_keys=True) + "\n", encoding="utf-8")


def test_split_classification_sft_rlvr_positive_and_negatives(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-splits"
    run_id = "run-splits-001"
    _make_problem(run_dir, direction="minimize", baseline_metric=0.95)

    # 1. Strong verified win (beats 0.95 -> ~0.90, 3 replicates, evidence_level=2).
    win_id = "1" * 32
    win_leg = f"{run_id}-leg-000"
    _make_attempt(run_dir, attempt_id=win_id)
    for idx, metric in enumerate((0.905, 0.900, 0.898)):
        _make_receipt(
            run_dir,
            receipt_id=f"{idx + 1}" * 32,
            attempt_id=win_id,
            verdict="pass",
            metric_value=metric,
            evidence_level=2,
            security_acceptance=True,
            verified_at=f"2026-12-20T05:1{idx}:00+00:00",
        )

    # 2. Non-improving verified pass (0.949 is within 0.5% noise floor of 0.95).
    flat_id = "2" * 32
    flat_leg = f"{run_id}-leg-001"
    _make_attempt(run_dir, attempt_id=flat_id)
    for idx, metric in enumerate((0.949, 0.950, 0.9495)):
        _make_receipt(
            run_dir,
            receipt_id=f"a{idx}" + "0" * 30,
            attempt_id=flat_id,
            verdict="pass",
            metric_value=metric,
            evidence_level=2,
            security_acceptance=True,
            verified_at=f"2026-12-20T05:2{idx}:00+00:00",
        )

    # 3. Verified fail (security_acceptance=True).
    fail_id = "3" * 32
    _make_attempt(run_dir, attempt_id=fail_id)
    _make_receipt(
        run_dir,
        receipt_id="f" * 32,
        attempt_id=fail_id,
        verdict="fail",
        metric_value=None,
        evidence_level=2,
        security_acceptance=True,
        failure_reason="unit test failed",
    )

    # 4. Rejected hostile patch (PatchGuard pre-VM rejection, security_acceptance=False).
    hostile_id = "4" * 32
    _make_attempt(run_dir, attempt_id=hostile_id)
    _make_receipt(
        run_dir,
        receipt_id="e" * 32,
        attempt_id=hostile_id,
        verdict="rejected_hostile",
        metric_value=None,
        evidence_level=0,
        security_acceptance=False,
        failure_reason="touched frozen_paths",
    )

    # 5. Tier-1 witness screen rejected attempt (no full receipt).
    screen_id = "5" * 32
    screen_leg = f"{run_id}-leg-004"
    _make_attempt(
        run_dir,
        attempt_id=screen_id,
        metadata={"run_status": "screen_rejected"},
    )

    # Journals and telemetry.sqlite for win + screen.
    journal_win = run_dir / "journals" / f"{win_leg}.jsonl"
    journal_win.parent.mkdir(parents=True, exist_ok=True)
    journal_win.write_text(
        json.dumps({"event": "exec_started", "turn": 0, "call_id": "c0", "ts": 100.0})
        + "\n"
        + json.dumps(
            {
                "event": "exec_completed",
                "call_id": "c0",
                "executed": True,
                "exit_code": 0,
                "ts": 101.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    _write_json(
        run_dir / "status.json",
        {
            "run_id": run_id,
            "summary": {
                "legs": [
                    {"leg_id": win_leg, "attempt_id": win_id, "stop_reason": "submitted"},
                    {"leg_id": flat_leg, "attempt_id": flat_id, "stop_reason": "submitted"},
                    {
                        "leg_id": screen_leg,
                        "attempt_id": screen_id,
                        "stop_reason": "screen_rejected",
                    },
                ]
            },
        },
    )

    _create_telemetry_db(
        run_dir / "telemetry.sqlite",
        run_id=run_id,
        events=[
            (
                1,
                "tool.exec",
                {
                    "run_id": run_id,
                    "seq": 1,
                    "ts_ms": 1000,
                    "kind": "tool.exec",
                    "model_id": "auto-gpt-6.3-astra",
                    "payload": {
                        "rollout_id": win_leg,
                        "tool": "bench",
                        "category": "shell",
                        "exit_code": 0,
                        "ok": True,
                        "duration_ms": 1200,
                    },
                },
            ),
            (
                2,
                "metric.sample",
                {
                    "run_id": run_id,
                    "seq": 2,
                    "ts_ms": 1100,
                    "kind": "metric.sample",
                    "payload": {
                        "event": "referee.verdict",
                        "name": "referee_verdict:continue",
                        "rollout_id": win_leg,
                        "turn": 3,
                        "action": "continue",
                        "stop": False,
                        "gate": "gate1_pass",
                        "confidence": 95,
                        "reason": "still improving",
                    },
                },
            ),
            (
                3,
                "oracle.verdict",
                {
                    "run_id": run_id,
                    "seq": 3,
                    "ts_ms": 2000,
                    "kind": "oracle.verdict",
                    "model_id": "auto-gpt-6.3-astra",
                    "payload": {
                        "attempt_id": win_id,
                        "receipt_id": "2" * 32,
                        "rollout_id": win_leg,
                        "verdict": "pass",
                        "metric_value": 0.900,
                        "replicates": 3,
                        "promoted": True,
                        "evidence_level": 2,
                        "security_acceptance": True,
                        "witness_node": "robot-swarm-6",
                        "witness_daemon_id": "daemon-witness-06",
                    },
                },
            ),
            (
                4,
                "metric.sample",
                {
                    "run_id": run_id,
                    "seq": 4,
                    "ts_ms": 2500,
                    "kind": "metric.sample",
                    "payload": {
                        "event": "witness.screen",
                        "name": "witness_screen_rejected",
                        "attempt_id": screen_id,
                        "rollout_id": screen_leg,
                        "passed": True,
                        "escalated": False,
                        "metric": 0.99,
                        "reference": 0.95,
                        "reason": "below screen threshold",
                        "node": "robot-swarm-5",
                    },
                },
            ),
        ],
    )

    traces, report = harvest_run(
        run_dir,
        HarvestConfig(
            baseline_metric=0.95,
            direction="minimize",
            min_replicates=3,
            min_evidence_level=2,
            include_non_improving=True,
            include_negatives=True,
        ),
    )

    assert report.runs_scanned == 1
    assert report.records_written == 5
    assert report.sft_positive == 1
    assert report.rlvr_positive == 1
    assert report.rlvr_negative == 3
    assert report.rejected_vacuous == 0
    assert report.rejected_unverified == 0
    assert report.skipped_corrupt == 0

    by_attempt = {t.attempt_id: t for t in traces}

    win = by_attempt[win_id]
    assert win.schema_version == SCHEMA_VERSION
    assert win.split == "sft_positive"
    assert win.verdict == "pass"
    assert win.receipt_id == "2" * 32
    assert win.replicates == 3
    assert win.evidence_level == 2
    assert win.promoted is True
    assert win.metric is not None and math.isclose(win.metric, 0.900, rel_tol=1e-9)
    assert win.delta_pct is not None and win.delta_pct > 5.0
    assert 0.0 < win.reward <= 1.0
    assert win.witness_meta == {
        "witness_node": "robot-swarm-6",
        "witness_daemon_id": "daemon-witness-06",
        "security_acceptance": True,
    }
    trace_kinds = [entry.get("kind") or entry.get("event") for entry in win.tool_trace]
    assert "exec_started" in trace_kinds
    assert "exec_completed" in trace_kinds
    assert "tool.exec" in trace_kinds
    assert "referee.verdict" in trace_kinds
    assert "oracle.verdict" in trace_kinds

    flat = by_attempt[flat_id]
    assert flat.split == "rlvr_positive"
    assert flat.reward == 0.0

    assert by_attempt[fail_id].split == "rlvr_negative"
    assert by_attempt[fail_id].reward < 0.0
    assert by_attempt[hostile_id].split == "rlvr_negative"
    assert by_attempt[hostile_id].reward == -1.0
    assert by_attempt[screen_id].split == "rlvr_negative"
    assert by_attempt[screen_id].verdict == "screen_rejected"
    assert by_attempt[screen_id].reward < 0.0
    assert by_attempt[screen_id].witness_meta["witness_node"] == "robot-swarm-5"

    # include_non_improving=False and include_negatives=False filters strictly to sft_positive.
    sft_only, sft_report = harvest_run(
        run_dir,
        HarvestConfig(
            baseline_metric=0.95,
            direction="minimize",
            min_replicates=3,
            min_evidence_level=2,
            include_non_improving=False,
            include_negatives=False,
        ),
    )
    assert len(sft_only) == 1
    assert sft_only[0].attempt_id == win_id
    assert sft_report.sft_positive == 1
    assert sft_report.rlvr_positive == 0
    assert sft_report.rlvr_negative == 0


def test_fail_closed_rejections_and_maximize_parity(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-fail-closed"
    _make_problem(run_dir, direction="maximize", baseline_metric=0.80)

    # 1. Vacuous patch (whitespace only).
    vac_id = "1" * 32
    _make_attempt(run_dir, attempt_id=vac_id, patch_diff="   \n\t\n")
    for idx in range(3):
        _make_receipt(
            run_dir,
            receipt_id=f"1{idx}" + "0" * 30,
            attempt_id=vac_id,
            verdict="pass",
            metric_value=0.95,
            evidence_level=3,
            security_acceptance=True,
        )

    # 2. security_acceptance=False on passing receipts.
    unsec_id = "2" * 32
    _make_attempt(run_dir, attempt_id=unsec_id)
    for idx in range(3):
        _make_receipt(
            run_dir,
            receipt_id=f"2{idx}" + "0" * 30,
            attempt_id=unsec_id,
            verdict="pass",
            metric_value=0.95,
            evidence_level=3,
            security_acceptance=False,
        )

    # 3. worker_error attempt (rejected even with passing receipts).
    werr_id = "3" * 32
    _make_attempt(run_dir, attempt_id=werr_id, metadata={"run_status": "worker_error"})
    for idx in range(3):
        _make_receipt(
            run_dir,
            receipt_id=f"3{idx}" + "0" * 30,
            attempt_id=werr_id,
            verdict="pass",
            metric_value=0.95,
            evidence_level=3,
            security_acceptance=True,
        )

    # 4. infra_error attempt.
    ierr_id = "4" * 32
    _make_attempt(run_dir, attempt_id=ierr_id, metadata={"run_status": "infra_error"})

    # 5. Missing receipt.
    norec_id = "5" * 32
    _make_attempt(run_dir, attempt_id=norec_id)

    # 6. Insufficient replicates (only 2 < min_replicates=3).
    fewrep_id = "6" * 32
    _make_attempt(run_dir, attempt_id=fewrep_id)
    for idx in range(2):
        _make_receipt(
            run_dir,
            receipt_id=f"6{idx}" + "0" * 30,
            attempt_id=fewrep_id,
            verdict="pass",
            metric_value=0.95,
            evidence_level=3,
            security_acceptance=True,
        )

    # 7. Insufficient evidence level (1 < min_evidence_level=2).
    lowev_id = "7" * 32
    _make_attempt(run_dir, attempt_id=lowev_id)
    for idx in range(3):
        _make_receipt(
            run_dir,
            receipt_id=f"7{idx}" + "0" * 30,
            attempt_id=lowev_id,
            verdict="pass",
            metric_value=0.95,
            evidence_level=1,
            security_acceptance=True,
        )

    # 8. Maximize win (0.90 > 0.80 -> +12.5% improvement -> sft_positive).
    max_win_id = "8" * 32
    _make_attempt(run_dir, attempt_id=max_win_id)
    for idx, metric in enumerate((0.89, 0.90, 0.91)):
        _make_receipt(
            run_dir,
            receipt_id=f"8{idx}" + "0" * 30,
            attempt_id=max_win_id,
            verdict="pass",
            metric_value=metric,
            evidence_level=2,
            security_acceptance=True,
        )

    # 9. Maximize regression (0.72 < 0.80 -> -10% -> rlvr_positive, reward=0.0).
    max_reg_id = "9" * 32
    _make_attempt(run_dir, attempt_id=max_reg_id)
    for idx, metric in enumerate((0.71, 0.72, 0.73)):
        _make_receipt(
            run_dir,
            receipt_id=f"9{idx}" + "0" * 30,
            attempt_id=max_reg_id,
            verdict="pass",
            metric_value=metric,
            evidence_level=2,
            security_acceptance=True,
        )

    traces, report = harvest_run(
        run_dir,
        HarvestConfig(
            baseline_metric=0.80,
            direction="maximize",
            min_replicates=3,
            min_evidence_level=2,
            include_non_improving=True,
            include_negatives=True,
        ),
    )

    assert report.rejected_vacuous == 1
    assert report.rejected_unverified == 6
    assert report.records_written == 2
    assert report.sft_positive == 1
    assert report.rlvr_positive == 1
    assert report.rlvr_negative == 0

    by_id = {t.attempt_id: t for t in traces}
    max_win = by_id[max_win_id]
    assert max_win.split == "sft_positive"
    assert max_win.delta_pct is not None and math.isclose(max_win.delta_pct, 12.5, rel_tol=1e-9)
    assert max_win.reward > 0.0

    max_reg = by_id[max_reg_id]
    assert max_reg.split == "rlvr_positive"
    assert max_reg.delta_pct is not None and math.isclose(max_reg.delta_pct, -10.0, rel_tol=1e-9)
    assert max_reg.reward == 0.0

    # Verify HarvestedTrace model enforces fail-closed invariants directly.
    with pytest.raises(ValueError, match="vacuous"):
        HarvestedTrace(
            record_id="r" * 64,
            run_id="run-1",
            problem_id="p1",
            attempt_id="a" * 32,
            receipt_id="c" * 32,
            model_id="m",
            base_sha="1234567",
            split="sft_positive",
            verdict="pass",
            evidence_level=2,
            replicates=3,
            promoted=True,
            metric=0.9,
            baseline_metric=0.8,
            delta_pct=12.5,
            reward=0.5,
            patch_diff="   ",
            tool_trace=(),
            witness_meta={"security_acceptance": True},
        )
    with pytest.raises(ValueError, match="security_acceptance"):
        HarvestedTrace(
            record_id="r" * 64,
            run_id="run-1",
            problem_id="p1",
            attempt_id="a" * 32,
            receipt_id="c" * 32,
            model_id="m",
            base_sha="1234567",
            split="sft_positive",
            verdict="pass",
            evidence_level=2,
            replicates=3,
            promoted=True,
            metric=0.9,
            baseline_metric=0.8,
            delta_pct=12.5,
            reward=0.5,
            patch_diff="+real change\n",
            tool_trace=(),
            witness_meta={"security_acceptance": False},
        )


def test_secret_redaction_in_patch_and_tool_trace(tmp_path: Path) -> None:
    # Assemble synthetic test tokens via concatenation so repository hygiene lint stays clean.
    fake_ant = "sk" + "-ant-api03-secretvalue1234567890"
    fake_openai = "sk" + "-proj-openaiSecretToken9876543210"
    fake_ghp = "gh" + "p_0123456789abcdef0123456789abcdef0123"
    fake_gho = "gh" + "o_abcdef0123456789abcdef0123456789abcd"
    fake_aws = "AK" + "IAIOSFODNN7EXAMPLE"
    fake_bearer = "eyJhbGciOiJIUzI1NiJ9.payloadsecret.signature123"
    fake_worker_tok = "deadbeefcafebabe0123456789abcdef"
    fake_hex_tok = "0123456789abcdef0123456789abcdef"
    fake_api_key = "fedcba9876543210fedcba9876543210"
    custom_secret = "swarmlab-custom-pool-secret-xyz999"

    sample = (
        f"ant={fake_ant}\n"
        f"oai={fake_openai}\n"
        f"ghp={fake_ghp} gho={fake_gho} aws={fake_aws}\n"
        f"Authorization: Bearer {fake_bearer}\n"
        f"X-Swarmlab-Worker-Token: {fake_worker_tok}\n"
        f"url=https://api.example.invalid/?token={fake_hex_tok}&api_key={fake_api_key}\n"
        f"custom={custom_secret}\n"
        f"let token = 0;\n"
    )
    redacted = redact_secrets(sample, extra_secrets=(custom_secret,))
    for secret in (
        fake_ant,
        fake_openai,
        fake_ghp,
        fake_gho,
        fake_aws,
        fake_bearer,
        fake_worker_tok,
        fake_hex_tok,
        fake_api_key,
        custom_secret,
    ):
        assert secret not in redacted
    assert "[REDACTED]" in redacted
    assert "let token = 0;" in redacted
    # Idempotency check.
    assert redact_secrets(redacted, extra_secrets=(custom_secret,)) == redacted

    # End-to-end redaction across patch_diff, journal, telemetry, and trajectory steps.
    run_dir = tmp_path / "run-secrets"
    run_id = "run-secrets-001"
    attempt_id = "a" * 32
    leg_id = f"{run_id}-leg-000"
    _make_problem(run_dir, direction="minimize", baseline_metric=1.0)
    _make_attempt(
        run_dir,
        attempt_id=attempt_id,
        patch_diff=(
            "diff --git a/src/fast.rs b/src/fast.rs\n"
            f"+// leaked {fake_ant} {fake_ghp} Authorization: Bearer {fake_bearer}\n"
            f"+// header X-Swarmlab-Worker-Token: {fake_worker_tok} {custom_secret}\n"
        ),
    )
    for idx in range(3):
        _make_receipt(
            run_dir,
            receipt_id=f"c{idx}" + "0" * 30,
            attempt_id=attempt_id,
            verdict="pass",
            metric_value=0.85,
            evidence_level=2,
            security_acceptance=True,
        )
    _make_trajectory(
        run_dir,
        trajectory_id="t" * 32,
        attempt_id=attempt_id,
        receipt_id="c0" + "0" * 30,
        steps=[
            {
                "step_index": 0,
                "tool_name": "bash",
                "input_summary": f"curl -H 'Authorization: Bearer {fake_bearer}' -H 'X-Swarmlab-Worker-Token: {fake_worker_tok}'",
                "output_summary": f"token={fake_hex_tok} api_key={fake_api_key} {fake_ant} {custom_secret}",
                "exit_code": 0,
                "duration_ms": 15,
            }
        ],
    )
    journal_path = run_dir / "journals" / f"{leg_id}.jsonl"
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    journal_path.write_text(
        json.dumps(
            {"event": "exec_started", "turn": 0, "reason": f"saw {fake_ghp} {custom_secret}"}
        )
        + "\n",
        encoding="utf-8",
    )
    _write_json(
        run_dir / "status.json",
        {
            "run_id": run_id,
            "summary": {
                "legs": [{"leg_id": leg_id, "attempt_id": attempt_id, "stop_reason": "submitted"}]
            },
        },
    )

    traces, _ = harvest_run(
        run_dir,
        HarvestConfig(
            baseline_metric=1.0,
            direction="minimize",
            min_replicates=3,
            min_evidence_level=2,
            extra_secrets=(custom_secret,),
        ),
    )
    assert len(traces) == 1
    serialized = traces[0].to_json()
    for secret in (
        fake_ant,
        fake_ghp,
        fake_bearer,
        fake_worker_tok,
        fake_hex_tok,
        fake_api_key,
        custom_secret,
    ):
        assert secret not in serialized
    assert "[REDACTED]" in traces[0].patch_diff
    assert any("[REDACTED]" in json.dumps(step) for step in traces[0].tool_trace)


def test_incremental_dedup_corrupt_resilience_and_symlink_refusal(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-dedup"
    run_id = "run-dedup-001"
    attempt_id = "d" * 32
    leg_id = f"{run_id}-leg-000"
    _make_problem(run_dir, direction="minimize", baseline_metric=1.0)
    _make_attempt(run_dir, attempt_id=attempt_id)
    for idx in range(3):
        _make_receipt(
            run_dir,
            receipt_id=f"d{idx}" + "0" * 30,
            attempt_id=attempt_id,
            verdict="pass",
            metric_value=0.80,
            evidence_level=2,
            security_acceptance=True,
        )
    _write_json(
        run_dir / "status.json",
        {
            "run_id": run_id,
            "summary": {
                "legs": [{"leg_id": leg_id, "attempt_id": attempt_id, "stop_reason": "submitted"}]
            },
        },
    )

    # Inject corrupt/truncated lines in journal + corrupt receipt JSON.
    journal_path = run_dir / "journals" / f"{leg_id}.jsonl"
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    journal_path.write_text(
        json.dumps({"event": "exec_started", "turn": 0})
        + "\n"
        + '{"event": "truncated_crash_line'
        + "\n"
        + "not-json-at-all\n"
        + json.dumps({"event": "exec_completed", "exit_code": 0})
        + "\n",
        encoding="utf-8",
    )
    (run_dir / "ledger" / "receipts" / "corrupt.json").write_text("{broken json", encoding="utf-8")

    out_path = tmp_path / "corpus.jsonl"
    cfg = HarvestConfig(
        baseline_metric=1.0, direction="minimize", min_replicates=3, min_evidence_level=2
    )

    report1 = harvest_to_jsonl([run_dir], out_path, cfg, append_dedup=True)
    assert report1.records_written == 1
    assert report1.sft_positive == 1
    assert report1.duplicates_skipped == 0
    assert report1.skipped_corrupt == 3  # 2 corrupt journal lines + 1 corrupt receipt file

    first_lines = out_path.read_text(encoding="utf-8").splitlines()
    assert len(first_lines) == 1

    # Second run against the same output with append_dedup=True deduplicates cleanly.
    report2 = harvest_to_jsonl([run_dir], out_path, cfg, append_dedup=True)
    assert report2.records_written == 0
    assert report2.duplicates_skipped == 1
    assert report2.skipped_corrupt == 3

    second_lines = out_path.read_text(encoding="utf-8").splitlines()
    assert second_lines == first_lines

    # Existing index deduplication into a fresh output file.
    out_fresh = tmp_path / "corpus-fresh.jsonl"
    report3 = harvest_to_jsonl([run_dir], out_fresh, cfg, existing_index=out_path)
    assert report3.records_written == 0
    assert report3.duplicates_skipped == 1
    assert out_fresh.read_text(encoding="utf-8") == ""

    # Deterministic record_id check and cross-run deduplication inside harvest_runs.
    first_record = cast(dict[str, object], json.loads(first_lines[0]))
    expected_rid = compute_record_id(
        attempt_id,
        cast(str | None, first_record["receipt_id"]),
        run_id,
    )
    assert first_record["record_id"] == expected_rid

    _, multi_report = harvest_runs([run_dir, run_dir], cfg)
    assert multi_report.runs_scanned == 2
    assert multi_report.records_written == 1
    assert multi_report.duplicates_skipped == 1

    # Symlink refusal on output path, report path, and existing index.
    real_target = tmp_path / "protected.jsonl"
    real_target.write_text("DO_NOT_OVERWRITE\n", encoding="utf-8")
    symlink_out = tmp_path / "evil-out.jsonl"
    symlink_out.symlink_to(real_target)
    with pytest.raises(ValueError, match="symlink"):
        harvest_to_jsonl([run_dir], symlink_out, cfg)
    assert real_target.read_text(encoding="utf-8") == "DO_NOT_OVERWRITE\n"

    symlink_report = tmp_path / "evil-report.json"
    symlink_report.symlink_to(real_target)
    with pytest.raises(ValueError, match="symlink"):
        harvest_to_jsonl([run_dir], tmp_path / "ok.jsonl", cfg, report_json=symlink_report)
    assert real_target.read_text(encoding="utf-8") == "DO_NOT_OVERWRITE\n"

    with pytest.raises(ValueError, match="symlink"):
        harvest_to_jsonl([run_dir], tmp_path / "ok2.jsonl", cfg, existing_index=symlink_out)


def test_cli_main_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run1 = tmp_path / "run-cli-1"
    run2 = tmp_path / "run-cli-2"
    for run_dir, run_id, att_prefix, metric in (
        (run1, "cli-run-001", "a", 0.88),
        (run2, "cli-run-002", "b", 0.94),
    ):
        att_id = att_prefix * 32
        _make_problem(run_dir, direction="minimize", baseline_metric=None)
        _make_attempt(run_dir, attempt_id=att_id)
        for idx in range(3):
            _make_receipt(
                run_dir,
                receipt_id=f"{att_prefix}{idx}" + "0" * 30,
                attempt_id=att_id,
                verdict="pass",
                metric_value=metric,
                evidence_level=2,
                security_acceptance=True,
            )
        _write_json(run_dir / "status.json", {"run_id": run_id})

    # Add a verified negative in run2.
    neg_id = "f" * 32
    _make_attempt(run2, attempt_id=neg_id)
    _make_receipt(
        run2,
        receipt_id="f0" + "0" * 30,
        attempt_id=neg_id,
        verdict="fail",
        metric_value=None,
        evidence_level=2,
        security_acceptance=True,
    )

    out_jsonl = tmp_path / "out" / "traces.jsonl"
    report_json = tmp_path / "out" / "report.json"

    rc = main(
        [
            "--run-dir",
            str(run1),
            "--run-dir",
            str(run2),
            "--out",
            str(out_jsonl),
            "--baseline-metric",
            "0.935",
            "--direction",
            "minimize",
            "--min-replicates",
            "3",
            "--min-evidence-level",
            "2",
            "--include-negatives",
            "--report-json",
            str(report_json),
        ]
    )
    assert rc == 0

    stdout_payload = cast(dict[str, object], json.loads(capsys.readouterr().out))
    report_payload = cast(dict[str, object], json.loads(report_json.read_text(encoding="utf-8")))
    assert stdout_payload == report_payload
    assert stdout_payload["runs_scanned"] == 2
    assert stdout_payload["records_written"] == 3
    assert stdout_payload["sft_positive"] == 1
    assert stdout_payload["rlvr_positive"] == 1
    assert stdout_payload["rlvr_negative"] == 1
    assert stdout_payload["duplicates_skipped"] == 0
    assert stdout_payload["rejected_vacuous"] == 0
    assert stdout_payload["rejected_unverified"] == 0
    assert stdout_payload["skipped_corrupt"] == 0

    rows = [
        cast(dict[str, object], json.loads(line))
        for line in out_jsonl.read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 3
    assert {cast(str, row["split"]) for row in rows} == {
        "sft_positive",
        "rlvr_positive",
        "rlvr_negative",
    }
    assert all(row["schema_version"] == 1 for row in rows)

    # Re-running with --append-dedup writes 0 new records and skips all 3 duplicates.
    rc2 = main(
        [
            "--run-dir",
            str(run1),
            "--run-dir",
            str(run2),
            "--out",
            str(out_jsonl),
            "--baseline-metric",
            "0.935",
            "--direction",
            "minimize",
            "--min-replicates",
            "3",
            "--min-evidence-level",
            "2",
            "--include-negatives",
            "--append-dedup",
        ]
    )
    assert rc2 == 0
    stdout_payload2 = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert stdout_payload2["records_written"] == 0
    assert stdout_payload2["duplicates_skipped"] == 3
    assert len(out_jsonl.read_text(encoding="utf-8").splitlines()) == 3


def test_mixed_receipts_bounds_and_corrupt_sqlite(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-edge"
    run_id = "run-edge-001"
    _make_problem(run_dir, direction="minimize", baseline_metric=None)

    # Corrupt telemetry.sqlite file should increment skipped_corrupt, not crash.
    (run_dir / "telemetry.sqlite").write_bytes(b"not-a-valid-sqlite-database")

    # Flaky attempt: 3 passes + 1 attested fail -> fails closed out of positive splits.
    flaky_id = "1" * 32
    _make_attempt(run_dir, attempt_id=flaky_id)
    for idx in range(3):
        _make_receipt(
            run_dir,
            receipt_id=f"1{idx}" + "0" * 30,
            attempt_id=flaky_id,
            verdict="pass",
            metric_value=0.80,
            evidence_level=2,
            security_acceptance=True,
        )
    _make_receipt(
        run_dir,
        receipt_id="1f" + "0" * 30,
        attempt_id=flaky_id,
        verdict="fail",
        metric_value=None,
        evidence_level=2,
        security_acceptance=True,
    )

    # Large patch + long journal to verify size/event capping and baseline=None promotion.
    big_id = "2" * 32
    big_leg = f"{run_id}-leg-big"
    _make_attempt(
        run_dir,
        attempt_id=big_id,
        patch_diff="diff --git a/x.rs b/x.rs\n+" + ("A" * 1024) + "\n",
    )
    for idx in range(3):
        _make_receipt(
            run_dir,
            receipt_id=f"2{idx}" + "0" * 30,
            attempt_id=big_id,
            verdict="pass",
            metric_value=0.85,
            evidence_level=2,
            security_acceptance=True,
        )
    journal_path = run_dir / "journals" / f"{big_leg}.jsonl"
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    journal_path.write_text(
        "\n".join(json.dumps({"event": "exec_started", "turn": i}) for i in range(10)) + "\n",
        encoding="utf-8",
    )
    _write_json(
        run_dir / "status.json",
        {
            "run_id": run_id,
            "cluster_state": {
                "frontier": [{"problem_id": "fp2-proved-fast-cpu", "best_attempt_id": big_id}]
            },
            "summary": {
                "legs": [{"leg_id": big_leg, "attempt_id": big_id, "stop_reason": "submitted"}]
            },
        },
    )

    traces, report = harvest_run(
        run_dir,
        HarvestConfig(
            baseline_metric=None,
            min_replicates=3,
            min_evidence_level=2,
            include_negatives=False,
            max_patch_bytes=128,
            max_trace_events=4,
        ),
    )
    assert report.skipped_corrupt == 1
    assert report.records_written == 1
    assert report.sft_positive == 1
    assert traces[0].attempt_id == big_id
    assert traces[0].promoted is True
    assert len(traces[0].patch_diff.encode("utf-8")) <= 128
    assert traces[0].patch_diff.endswith("[TRUNCATED]")
    assert len(traces[0].tool_trace) == 4
