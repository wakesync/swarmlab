"""Tests for the fail-closed SwarmLab RLVR / SFT trace harvester."""

from __future__ import annotations

import contextlib
import gc
import hashlib
import json
import math
import sqlite3
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from itertools import pairwise, permutations
from pathlib import Path
from statistics import median
from typing import Any, cast

import pytest

from swarmlab.contracts import (
    Attempt,
    EvidenceLevel,
    LedgerStore,
    MetricDirection,
    ModelInfo,
    ProblemSpec,
    SandboxKind,
    Verdict,
    VerificationReceipt,
    VerifierSpec,
    compute_attempt_id,
    compute_receipt_id,
)
from swarmlab.rlvr.corpus_bridge import build_corpus
from swarmlab.rlvr.trace_harvester import (
    SCHEMA_VERSION,
    HarvestConfig,
    HarvestedTrace,
    _load_telemetry,
    _MutableCounters,
    compute_record_id,
    harvest_run,
    harvest_runs,
    harvest_to_jsonl,
    load_existing_record_ids,
    main,
    redact_secrets,
)
from swarmlab.telemetry import EventKind, TelemetryStore


def _cpu_pair(scan: Callable[[str], object], small: str, large: str) -> tuple[float, float]:
    """Median CPU seconds over three interleaved runs of ``scan`` on each input.

    Cyclic GC is paused because a full collection walks every object the test process
    holds. That cost depends on which tests ran earlier, not on the size of the input.
    """
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        scan(small)  # Warm caches.
        times: tuple[list[float], list[float]] = ([], [])
        for _ in range(3):
            for text, bucket in zip((small, large), times, strict=True):
                start = time.process_time()
                scan(text)
                bucket.append(time.process_time() - start)
        return median(times[0]), median(times[1])
    finally:
        if was_enabled:
            gc.enable()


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
    path.chmod(0o644)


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
    parent_attempt_id: str | None = None,
    problem_id: str = "fp2-proved-fast-cpu",
    patch_diff: str = "diff --git a/src/fast.rs b/src/fast.rs\n--- a/src/fast.rs\n+++ b/src/fast.rs\n@@ -1 +1 @@\n-old\n+new\n",
    model_name: str = "qwen3-coder",
    base_sha: str = "9ceee97713fe8b4602481994976cd52176591d5b",
    metadata: dict[str, str] | None = None,
) -> None:
    _write_json(
        run_dir / "ledger" / "attempts" / f"{attempt_id}.json",
        {
            "attempt_id": attempt_id,
            "problem_id": problem_id,
            "parent_attempt_id": parent_attempt_id,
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
            "metadata": {
                **(
                    {
                        "rights_class": "open_weight_oss",
                        "served_model": "qwen",
                        "provider_model": "qwen",
                    }
                    if model_name
                    else {}
                ),
                **(metadata or {"run_status": "submitted"}),
            },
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
            "model_name": "qwen3-coder",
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
    traj_path.chmod(0o644)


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
                    "model_id": "qwen3-coder",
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
                    "model_id": "qwen3-coder",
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
        "served_model": "qwen",
        "provider_model": "qwen",
        "rights_class": "open_weight_oss",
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
    assert redacted == "[REDACTED]"
    assert redact_secrets("let token = 0;") == "let token = 0;"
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
    journal_path = run_dir / "journals" / "unrelated.jsonl"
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

    # Unreadable telemetry cannot be ignored.
    (run_dir / "telemetry.sqlite").write_bytes(b"not-a-valid-sqlite-database")
    with pytest.raises(ValueError, match="telemetry"):
        harvest_run(run_dir, HarvestConfig())
    (run_dir / "telemetry.sqlite").unlink()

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
    assert report.skipped_corrupt == 0
    assert report.records_written == 1
    assert report.sft_positive == 1
    assert traces[0].attempt_id == big_id
    assert traces[0].promoted is True
    assert len(traces[0].patch_diff.encode("utf-8")) <= 128
    assert traces[0].patch_diff.endswith("[TRUNCATED]")
    assert len(traces[0].tool_trace) == 4


def _build_real_problem(
    *,
    problem_id: str = "real-writer-bench",
    direction: MetricDirection = MetricDirection.MINIMIZE,
    baseline_metric: float | None = 1.0,
    base_sha: str = "9ceee97713fe8b4602481994976cd52176591d5b",
) -> ProblemSpec:
    return ProblemSpec(
        problem_id=problem_id,
        title=f"Problem {problem_id}",
        description="Real-writer integration test problem",
        repo_url="https://example.invalid/repo",
        base_sha=base_sha,
        allowed_paths=("src/fast.rs",),
        frozen_paths=("tests/**",),
        verifier=VerifierSpec(
            command=("python3", "verify.py"),
            timeout_seconds=120,
            metric_key="wall_s",
            direction=direction,
            parse_mode="json_stdout",
        ),
        baseline_metric=baseline_metric,
    )


def _build_real_attempt(
    problem: ProblemSpec,
    *,
    patch_diff: str = "diff --git a/src/fast.rs b/src/fast.rs\n--- a/src/fast.rs\n+++ b/src/fast.rs\n@@ -1 +1 @@\n-old\n+new\n",
    created_offset_s: int = 0,
    metadata: dict[str, str] | None = None,
) -> Attempt:
    draft = Attempt(
        attempt_id="0" * 64,
        problem_id=problem.problem_id,
        base_sha=problem.base_sha,
        contributor_id="fleet-real-test",
        model=ModelInfo(
            family="openai-compatible",
            model_name="qwen3-coder",
            inference_mode="api",
        ),
        hypothesis="real-writer integration patch",
        patch_diff=patch_diff,
        changed_paths=("src/fast.rs",),
        created_at=datetime(2026, 12, 20, 6, 0, 0, tzinfo=UTC)
        + timedelta(seconds=created_offset_s),
        metadata=metadata or {"run_status": "submitted"},
    )
    return draft.model_copy(update={"attempt_id": compute_attempt_id(draft)})


def _build_real_receipt(
    problem: ProblemSpec,
    attempt: Attempt,
    *,
    verdict: Verdict = Verdict.PASS,
    metric_value: float | None = 0.85,
    evidence_level: EvidenceLevel = EvidenceLevel.LIMITED,
    security_acceptance: bool = True,
    sandbox_kind: SandboxKind = SandboxKind.OPENSWARM_FIRECRACKER,
    verified_offset_s: int = 0,
    duration_seconds: float = 10.0,
    environment_digest: str = "c" * 64,
    replayed_from_base_sha: str | None = None,
) -> VerificationReceipt:
    draft = VerificationReceipt(
        receipt_id="0" * 64,
        attempt_id=attempt.attempt_id,
        problem_id=problem.problem_id,
        verdict=verdict,
        metric_value=metric_value,
        metrics={"wall_s": metric_value} if metric_value is not None else {},
        evidence_level=evidence_level,
        sandbox_kind=sandbox_kind,
        security_acceptance=security_acceptance,
        allow_unsandboxed_reason=(
            "unit test" if sandbox_kind is SandboxKind.LOCAL_PROCESS else None
        ),
        stdout_sha256="a" * 64,
        stderr_sha256="b" * 64,
        duration_seconds=duration_seconds,
        environment_digest=environment_digest,
        replayed_from_base_sha=replayed_from_base_sha or problem.base_sha,
        verified_at=datetime(2026, 12, 20, 6, 5, 0, tzinfo=UTC)
        + timedelta(seconds=verified_offset_s),
    )
    return draft.model_copy(update={"receipt_id": compute_receipt_id(draft)})


def test_real_writers_deterministic_replicates_relay_and_telemetry(tmp_path: Path) -> None:
    # 1. Deterministic 3-replicate witness stored as ONE receipt file on disk,
    #    referenced 3 times in ledger/relay/<problem_id>.json and attested in TelemetryStore.
    run_relay = tmp_path / "run-det-relay"
    run_id = "run-det-relay-001"
    problem = _build_real_problem(baseline_metric=1.0)
    attempt = _build_real_attempt(problem)
    r1 = _build_real_receipt(problem, attempt, metric_value=0.85, verified_offset_s=0)
    r2 = _build_real_receipt(
        problem, attempt, metric_value=0.85, verified_offset_s=15, duration_seconds=11.2
    )
    r3 = _build_real_receipt(
        problem, attempt, metric_value=0.85, verified_offset_s=30, duration_seconds=9.8
    )
    # Content-addressed deterministic receipts share one receipt_id and one file on disk.
    assert r1.receipt_id == r2.receipt_id == r3.receipt_id

    store = LedgerStore(run_relay / "ledger")
    store.save_problem(problem)
    store.save_attempt(attempt)
    store.save_receipt(r1)
    assert len(list((run_relay / "ledger" / "receipts").glob("*.json"))) == 1

    _write_json(
        run_relay / "ledger" / "relay" / f"{problem.problem_id}.json",
        [[r1.receipt_id, r2.receipt_id, r3.receipt_id]],
    )
    _write_json(run_relay / "status.json", {"run_id": run_id})
    with TelemetryStore(run_relay / "telemetry.sqlite") as tel:
        tel.append(
            run_id,
            kind=EventKind.ORACLE_VERDICT,
            tick=1,
            ts_ms=1000,
            model_id="qwen3-coder",
            payload={
                "attempt_id": attempt.attempt_id,
                "receipt_id": r1.receipt_id,
                "rollout_id": f"{run_id}-leg-000",
                "verdict": "pass",
                "metric_value": 0.85,
                "replicates": 3,
                "promoted": True,
                "evidence_level": int(EvidenceLevel.LIMITED),
                "security_acceptance": True,
                "witness_node": "witness-01",
            },
        )
        tel.append(
            run_id,
            kind=EventKind.LEG_COMPLETED,
            tick=2,
            ts_ms=2000,
            model_id="qwen3-coder",
            payload={
                "attempt_id": attempt.attempt_id,
                "leg_id": f"{run_id}-leg-000",
                "stop_reason": "submitted",
                "replicates": 3,
                "promoted": True,
            },
        )

    traces, report = harvest_run(run_relay, HarvestConfig(min_replicates=3, min_evidence_level=2))
    assert report.records_written == 1
    assert report.sft_positive == 1
    assert traces[0].replicates == 3
    assert traces[0].receipt_id == r1.receipt_id
    assert traces[0].metric == 0.85

    # 2. Single receipt file on disk WITHOUT relay/<problem_id>.json, attested via telemetry.
    run_tel = tmp_path / "run-det-tel"
    store2 = LedgerStore(run_tel / "ledger")
    store2.save_problem(problem)
    store2.save_attempt(attempt)
    store2.save_receipt(r1)
    _write_json(run_tel / "status.json", {"run_id": "run-det-tel-001"})
    with TelemetryStore(run_tel / "telemetry.sqlite") as tel:
        tel.append(
            "run-det-tel-001",
            kind=EventKind.ORACLE_VERDICT,
            tick=1,
            ts_ms=1000,
            payload={
                "attempt_id": attempt.attempt_id,
                "receipt_id": r1.receipt_id,
                "rollout_id": "run-det-tel-001-leg-000",
                "verdict": "pass",
                "metric_value": 0.85,
                "replicates": 3,
                "promoted": True,
                "evidence_level": int(EvidenceLevel.LIMITED),
                "security_acceptance": True,
            },
        )

    traces2, report2 = harvest_run(run_tel, HarvestConfig(min_replicates=3, min_evidence_level=2))
    assert report2.records_written == 1
    assert report2.sft_positive == 1
    assert traces2[0].replicates == 3

    # 3. Never inflate replicates when a receipt in the relay batch is missing or fails security.
    run_bad_relay = tmp_path / "run-bad-relay"
    store3 = LedgerStore(run_bad_relay / "ledger")
    store3.save_problem(problem)
    att_missing = _build_real_attempt(problem, created_offset_s=1)
    rec_ok = _build_real_receipt(problem, att_missing, metric_value=0.80)
    store3.save_attempt(att_missing)
    store3.save_receipt(rec_ok)

    att_unsec = _build_real_attempt(problem, created_offset_s=2)
    rec_unsec = _build_real_receipt(
        problem,
        att_unsec,
        metric_value=0.80,
        security_acceptance=False,
        sandbox_kind=SandboxKind.DOCKER,
    )
    store3.save_attempt(att_unsec)
    store3.save_receipt(rec_unsec)

    _write_json(
        run_bad_relay / "ledger" / "relay" / f"{problem.problem_id}.json",
        [
            [rec_ok.receipt_id, "f" * 64, rec_ok.receipt_id],
            [rec_unsec.receipt_id, rec_unsec.receipt_id, rec_unsec.receipt_id],
        ],
    )
    bad_traces, bad_report = harvest_run(
        run_bad_relay,
        HarvestConfig(min_replicates=3, min_evidence_level=2, include_negatives=True),
    )
    assert bad_traces == []
    assert bad_report.records_written == 0
    assert bad_report.rejected_unverified == 2
    assert bad_report.skipped_corrupt >= 1


def test_conservative_witnessed_median_even_quorum(tmp_path: Path) -> None:
    # Minimize: baseline=0.95, noise_floor=0.005 (threshold 0.94525).
    # 4 receipts: [0.90, 0.94, 0.95, 0.96].
    # Averaged median = 0.945 (would pass sft_positive); conservative witnessed_median = 0.95 (rejects sft_positive).
    run_min = tmp_path / "run-even-min"
    _make_problem(run_min, direction="minimize", baseline_metric=0.95)
    min_att = "a" * 32
    _make_attempt(run_min, attempt_id=min_att)
    for idx, val in enumerate((0.90, 0.94, 0.95, 0.96)):
        _make_receipt(
            run_min,
            receipt_id=f"a{idx}" + "0" * 30,
            attempt_id=min_att,
            verdict="pass",
            metric_value=val,
            evidence_level=2,
            security_acceptance=True,
        )

    min_traces, min_report = harvest_run(
        run_min,
        HarvestConfig(
            noise_floor_ratio=0.005,
            min_replicates=4,
            min_evidence_level=2,
            include_non_improving=True,
        ),
    )
    assert min_report.sft_positive == 0
    assert min_report.rlvr_positive == 1
    assert len(min_traces) == 1
    assert min_traces[0].split == "rlvr_positive"
    assert min_traces[0].metric == 0.95
    assert min_traces[0].replicates == 4

    # Maximize: baseline=0.80, noise_floor=0.005 (threshold 0.804).
    # 4 receipts: [0.79, 0.80, 0.81, 0.90].
    # Averaged median = 0.805 (would pass sft_positive); conservative witnessed_median = 0.80 (rejects sft_positive).
    run_max = tmp_path / "run-even-max"
    _make_problem(run_max, direction="maximize", baseline_metric=0.80)
    max_att = "b" * 32
    _make_attempt(run_max, attempt_id=max_att)
    for idx, val in enumerate((0.79, 0.80, 0.81, 0.90)):
        _make_receipt(
            run_max,
            receipt_id=f"b{idx}" + "0" * 30,
            attempt_id=max_att,
            verdict="pass",
            metric_value=val,
            evidence_level=2,
            security_acceptance=True,
        )

    max_traces, max_report = harvest_run(
        run_max,
        HarvestConfig(
            noise_floor_ratio=0.005,
            min_replicates=4,
            min_evidence_level=2,
            include_non_improving=True,
        ),
    )
    assert max_report.sft_positive == 0
    assert max_report.rlvr_positive == 1
    assert len(max_traces) == 1
    assert max_traces[0].split == "rlvr_positive"
    assert max_traces[0].metric == 0.80
    assert max_traces[0].replicates == 4


def test_receipt_attribution_replicate_consistency_and_provenance(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-attrib"
    _make_problem(run_dir, problem_id="prob-a", direction="minimize", baseline_metric=1.0)
    _make_problem(run_dir, problem_id="prob-b", direction="minimize", baseline_metric=1.0)

    # 1. Cross-problem receipt mismatch (attempt belongs to prob-a, receipts belong to prob-b).
    att_cross = "1" * 32
    _make_attempt(run_dir, attempt_id=att_cross, problem_id="prob-a")
    for idx in range(3):
        _make_receipt(
            run_dir,
            receipt_id=f"1{idx}" + "0" * 30,
            attempt_id=att_cross,
            problem_id="prob-b",
            verdict="pass",
            metric_value=0.80,
            evidence_level=2,
            security_acceptance=True,
        )

    # 2. Inconsistent replicate set: 3 qualifying PASS + 1 unsecure PASS -> disqualified.
    att_inconsistent_sec = "2" * 32
    _make_attempt(run_dir, attempt_id=att_inconsistent_sec, problem_id="prob-a")
    for idx in range(3):
        _make_receipt(
            run_dir,
            receipt_id=f"2{idx}" + "0" * 30,
            attempt_id=att_inconsistent_sec,
            problem_id="prob-a",
            verdict="pass",
            metric_value=0.80,
            evidence_level=2,
            security_acceptance=True,
        )
    _make_receipt(
        run_dir,
        receipt_id="29" + "0" * 30,
        attempt_id=att_inconsistent_sec,
        problem_id="prob-a",
        verdict="pass",
        metric_value=0.80,
        evidence_level=2,
        security_acceptance=False,
    )

    # 3. 3 qualifying PASS + 1 malformed receipt referencing same attempt_id -> disqualified.
    att_corrupt_rep = "3" * 32
    _make_attempt(run_dir, attempt_id=att_corrupt_rep, problem_id="prob-a")
    for idx in range(3):
        _make_receipt(
            run_dir,
            receipt_id=f"3{idx}" + "0" * 30,
            attempt_id=att_corrupt_rep,
            problem_id="prob-a",
            verdict="pass",
            metric_value=0.80,
            evidence_level=2,
            security_acceptance=True,
        )
    _write_json(
        run_dir / "ledger" / "receipts" / f"39{'0' * 30}.json",
        {
            "receipt_id": "39" + "0" * 30,
            "attempt_id": att_corrupt_rep,
            "problem_id": "prob-a",
            "verdict": "pass",
            "evidence_level": 2,
            "security_acceptance": "not-a-bool",
        },
    )

    # 4. Inconsistent environment_digest across passing replicates -> disqualified.
    att_env_mismatch = "4" * 32
    _make_attempt(run_dir, attempt_id=att_env_mismatch, problem_id="prob-a")
    for idx, env_dig in enumerate(("c" * 64, "c" * 64, "d" * 64)):
        _write_json(
            run_dir / "ledger" / "receipts" / f"4{idx}{'0' * 30}.json",
            {
                "receipt_id": f"4{idx}" + "0" * 30,
                "attempt_id": att_env_mismatch,
                "problem_id": "prob-a",
                "verdict": "pass",
                "metric_value": 0.80,
                "evidence_level": 2,
                "security_acceptance": True,
                "environment_digest": env_dig,
                "replayed_from_base_sha": "9ceee97713fe8b4602481994976cd52176591d5b",
                "verified_at": "2026-12-20T05:10:00+00:00",
            },
        )

    # 5. replayed_from_base_sha disagrees with attempt.base_sha -> disqualified.
    att_sha_mismatch = "5" * 32
    _make_attempt(run_dir, attempt_id=att_sha_mismatch, problem_id="prob-a")
    for idx in range(3):
        _write_json(
            run_dir / "ledger" / "receipts" / f"5{idx}{'0' * 30}.json",
            {
                "receipt_id": f"5{idx}" + "0" * 30,
                "attempt_id": att_sha_mismatch,
                "problem_id": "prob-a",
                "verdict": "pass",
                "metric_value": 0.80,
                "evidence_level": 2,
                "security_acceptance": True,
                "environment_digest": "c" * 64,
                "replayed_from_base_sha": "1111111111111111111111111111111111111111",
                "verified_at": "2026-12-20T05:10:00+00:00",
            },
        )

    traces, report = harvest_run(
        run_dir,
        HarvestConfig(min_replicates=3, min_evidence_level=2, include_negatives=True),
    )
    assert traces == []
    assert report.records_written == 0
    assert report.rejected_unverified == 5
    assert report.skipped_corrupt >= 4


def test_error_precedence_and_mixed_contradictory_receipts_with_negatives(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-mixed-neg"
    _make_problem(run_dir, direction="minimize", baseline_metric=1.0)

    # 1. Mixed pass + fail (flaky) with include_negatives=True -> emit NEITHER split.
    att_pass_fail = "1" * 32
    _make_attempt(run_dir, attempt_id=att_pass_fail)
    for idx in range(3):
        _make_receipt(
            run_dir,
            receipt_id=f"1{idx}" + "0" * 30,
            attempt_id=att_pass_fail,
            verdict="pass",
            metric_value=0.80,
        )
    _make_receipt(
        run_dir,
        receipt_id="1f" + "0" * 30,
        attempt_id=att_pass_fail,
        verdict="fail",
        metric_value=None,
    )

    # 2. Mixed error + fail -> error precedence rejects completely.
    att_err_fail = "2" * 32
    _make_attempt(run_dir, attempt_id=att_err_fail)
    _make_receipt(
        run_dir,
        receipt_id="20" + "0" * 30,
        attempt_id=att_err_fail,
        verdict="error",
        metric_value=None,
    )
    _make_receipt(
        run_dir,
        receipt_id="21" + "0" * 30,
        attempt_id=att_err_fail,
        verdict="fail",
        metric_value=None,
    )

    # 3. Mixed error + rejected_hostile -> error precedence rejects completely.
    att_err_hostile = "3" * 32
    _make_attempt(run_dir, attempt_id=att_err_hostile)
    _make_receipt(
        run_dir,
        receipt_id="30" + "0" * 30,
        attempt_id=att_err_hostile,
        verdict="error",
        metric_value=None,
    )
    _make_receipt(
        run_dir,
        receipt_id="31" + "0" * 30,
        attempt_id=att_err_hostile,
        verdict="rejected_hostile",
        metric_value=None,
        evidence_level=0,
        security_acceptance=False,
    )

    # 4. TIMEOUT receipt -> treated as infra/error, never emitted as rlvr_negative.
    att_timeout = "4" * 32
    _make_attempt(run_dir, attempt_id=att_timeout)
    _make_receipt(
        run_dir,
        receipt_id="40" + "0" * 30,
        attempt_id=att_timeout,
        verdict="timeout",
        metric_value=None,
    )

    # 5. screen_rejected combined with a conflicting receipt -> rejected cleanly.
    att_screen_conflict = "5" * 32
    _make_attempt(
        run_dir,
        attempt_id=att_screen_conflict,
        metadata={"run_status": "screen_rejected"},
    )
    _make_receipt(
        run_dir,
        receipt_id="50" + "0" * 30,
        attempt_id=att_screen_conflict,
        verdict="fail",
        metric_value=None,
    )

    # 6. worker_error combined with rejected_hostile -> rejected cleanly.
    att_worker_err = "6" * 32
    _make_attempt(
        run_dir,
        attempt_id=att_worker_err,
        metadata={"run_status": "worker_error"},
    )
    _make_receipt(
        run_dir,
        receipt_id="60" + "0" * 30,
        attempt_id=att_worker_err,
        verdict="rejected_hostile",
        metric_value=None,
        evidence_level=0,
        security_acceptance=False,
    )

    traces, report = harvest_run(
        run_dir,
        HarvestConfig(min_replicates=3, min_evidence_level=2, include_negatives=True),
    )
    assert traces == []
    assert report.records_written == 0
    assert report.sft_positive == 0
    assert report.rlvr_positive == 0
    assert report.rlvr_negative == 0
    assert report.rejected_unverified == 6


def test_strict_rollout_and_run_attribution(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-ambig-rollout"
    run_id = "run-ambig-001"
    problem = _build_real_problem(baseline_metric=1.0)
    att1 = _build_real_attempt(problem, created_offset_s=1)
    att2 = _build_real_attempt(problem, created_offset_s=2)
    att_clean = _build_real_attempt(problem, created_offset_s=3)

    store = LedgerStore(run_dir / "ledger")
    store.save_problem(problem)
    relay_batches: list[list[str]] = []
    for att in (att1, att2, att_clean):
        store.save_attempt(att)
        rec = _build_real_receipt(problem, att, metric_value=0.80)
        store.save_receipt(rec)
        relay_batches.append([rec.receipt_id, rec.receipt_id, rec.receipt_id])
    _write_json(run_dir / "ledger" / "relay" / f"{problem.problem_id}.json", relay_batches)
    _write_json(run_dir / "status.json", {"run_id": run_id})

    shared_rollout = f"{run_id}-leg-shared"
    clean_rollout = f"{run_id}-leg-clean"
    with TelemetryStore(run_dir / "telemetry.sqlite") as tel:
        # Shared rollout mapped to BOTH att1 and att2 -> ambiguous!
        tel.append(
            run_id,
            kind=EventKind.TOOL_EXEC,
            tick=1,
            ts_ms=1000,
            payload={"rollout_id": shared_rollout, "tool": "shared_tool", "ok": True},
        )
        tel.append(
            run_id,
            kind=EventKind.LEG_COMPLETED,
            tick=2,
            ts_ms=1100,
            payload={"rollout_id": shared_rollout, "attempt_id": att1.attempt_id, "replicates": 3},
        )
        tel.append(
            run_id,
            kind=EventKind.LEG_COMPLETED,
            tick=3,
            ts_ms=1200,
            payload={"rollout_id": shared_rollout, "attempt_id": att2.attempt_id, "replicates": 3},
        )
        # Clean rollout owned uniquely by att_clean in run_id.
        tel.append(
            run_id,
            kind=EventKind.TOOL_EXEC,
            tick=4,
            ts_ms=1300,
            payload={"rollout_id": clean_rollout, "tool": "clean_tool", "ok": True},
        )
        tel.append(
            run_id,
            kind=EventKind.LEG_COMPLETED,
            tick=5,
            ts_ms=1400,
            payload={
                "rollout_id": clean_rollout,
                "attempt_id": att_clean.attempt_id,
                "replicates": 3,
            },
        )
        # Cross-run rollout_id reuse: same rollout_id appears under a second run_id -> ambiguous.
        tel.append(
            "foreign-run-999",
            kind=EventKind.TOOL_EXEC,
            tick=1,
            ts_ms=1500,
            payload={"rollout_id": shared_rollout, "tool": "foreign_run_tool", "ok": True},
        )

    # Journal for shared_rollout must NOT attach to att1 or att2.
    journals_dir = run_dir / "journals"
    journals_dir.mkdir(parents=True, exist_ok=True)
    (journals_dir / f"{shared_rollout}.jsonl").write_text(
        json.dumps({"event": "exec_started", "tool": "leaked_journal_step"}) + "\n",
        encoding="utf-8",
    )
    # Journal for clean_rollout has one valid line and one foreign-attempt line.
    (journals_dir / f"{clean_rollout}.jsonl").write_text(
        json.dumps(
            {
                "event": "exec_started",
                "run_id": run_id,
                "rollout_id": clean_rollout,
                "attempt_id": att_clean.attempt_id,
                "tool": "owned_journal_step",
            }
        )
        + "\n"
        + json.dumps(
            {
                "event": "exec_started",
                "run_id": run_id,
                "rollout_id": clean_rollout,
                "attempt_id": att1.attempt_id,
                "tool": "foreign_attempt_step",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    traces, report = harvest_run(run_dir, HarvestConfig(min_replicates=3, min_evidence_level=2))
    assert report.skipped_corrupt >= 2
    by_att = {t.attempt_id: t for t in traces}
    assert by_att[att1.attempt_id].tool_trace == ()
    assert by_att[att2.attempt_id].tool_trace == ()
    clean_tools = [step.get("tool") for step in by_att[att_clean.attempt_id].tool_trace]
    assert "owned_journal_step" in clean_tools
    assert "clean_tool" in clean_tools
    assert "foreign_attempt_step" not in clean_tools
    assert "leaked_journal_step" not in clean_tools


def test_invalid_vs_absent_problem_metric_metadata(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-bad-meta"

    # 1. Invalid direction value must fail closed (never silently default to minimize).
    _write_json(
        run_dir / "ledger" / "problems" / "prob-bad-dir.json",
        {
            "problem_id": "prob-bad-dir",
            "base_sha": "9ceee97713fe8b4602481994976cd52176591d5b",
            "baseline_metric": 1.0,
            "verifier": {"direction": "sideways"},
        },
    )
    att_bad_dir = "1" * 32
    _make_attempt(run_dir, attempt_id=att_bad_dir, problem_id="prob-bad-dir")
    for idx in range(3):
        _make_receipt(
            run_dir,
            receipt_id=f"1{idx}" + "0" * 30,
            attempt_id=att_bad_dir,
            problem_id="prob-bad-dir",
            metric_value=0.50,
        )

    # 2. Malformed baseline_metric (bool, str, NaN) must fail closed even if promoted=True.
    for tag, raw_baseline in (("bool", "true"), ("str", '"0.95"'), ("nan", "NaN")):
        pid = f"prob-bad-base-{tag}"
        pfile = run_dir / "ledger" / "problems" / f"{pid}.json"
        pfile.parent.mkdir(parents=True, exist_ok=True)
        pfile.write_text(
            f'{{"problem_id": "{pid}", "base_sha": "9ceee97713fe8b4602481994976cd52176591d5b", '
            f'"baseline_metric": {raw_baseline}, "verifier": {{"direction": "minimize"}}}}\n',
            encoding="utf-8",
        )
        aid = f"{tag[0]}{tag[1]}" + "0" * 30
        _make_attempt(run_dir, attempt_id=aid, problem_id=pid)
        for idx in range(3):
            _make_receipt(
                run_dir,
                receipt_id=f"{tag[0]}{idx}" + "0" * 30,
                attempt_id=aid,
                problem_id=pid,
                metric_value=0.50,
            )

    # 3. Genuinely absent baseline_metric (null) + frontier promotion still emits sft_positive.
    _make_problem(
        run_dir, problem_id="prob-absent-base", direction="minimize", baseline_metric=None
    )
    att_ok = "9" * 32
    _make_attempt(run_dir, attempt_id=att_ok, problem_id="prob-absent-base")
    for idx in range(3):
        _make_receipt(
            run_dir,
            receipt_id=f"9{idx}" + "0" * 30,
            attempt_id=att_ok,
            problem_id="prob-absent-base",
            metric_value=0.50,
        )
    _write_json(
        run_dir / "status.json",
        {
            "run_id": "run-bad-meta-001",
            "cluster_state": {
                "frontier": [
                    {"problem_id": "prob-bad-base-bool", "best_attempt_id": "bo" + "0" * 30},
                    {"problem_id": "prob-absent-base", "best_attempt_id": att_ok},
                ]
            },
        },
    )

    traces, report = harvest_run(run_dir, HarvestConfig(min_replicates=3, min_evidence_level=2))
    assert report.skipped_corrupt == 4
    assert report.rejected_unverified == 4
    assert report.records_written == 1
    assert traces[0].attempt_id == att_ok
    assert traces[0].split == "sft_positive"


def test_trajectory_budget_and_structured_redaction() -> None:
    import swarmlab.rlvr.trace_harvester as h

    steps: list[dict[str, object]] = [
        {
            "source": "trajectory",
            "tool": "llm.turn",
            "output_summary": r'{"arguments":{"\u0061pi_key":"private-value","cmd":"export password=x"}}',
        }
    ]

    def harvest() -> tuple[dict[str, object], ...]:
        return h._build_tool_trace(
            run_id="r",
            attempt_id="a",
            problem_id="p",
            rollout_id=None,
            is_ambiguous_attempt=False,
            ambiguous_rollouts=set(),
            journals={"a": [h._JournalEntry("r", None, "a", {"source": "journal"})]},
            telemetry=h._TelemetryIndex(),
            trajectory_steps={("a", "p"): steps},
            config=HarvestConfig(max_trace_events=1),
            counters=h._MutableCounters(),
        )

    (step,) = harvest()
    assert not step.get("trajectory_clipped")
    assert json.loads(str(step["output_summary"]))["arguments"] == {
        "api_key": "[REDACTED]",
        "cmd": "[REDACTED]",
    }
    steps.append({"source": "trajectory", "tool": "finish"})
    assert harvest()[0]["trajectory_clipped"]


def test_secret_redaction_patterns_and_extra_secret_idempotency() -> None:
    fake_home = "/ho" + "me/alice/keys/id_rsa"
    sample = (
        "OPENAI_API_KEY=oai_secret_value_123\n"
        "SWARMLAB_WORKER_TOKEN=sw_worker_tok_987\n"
        "ANTHROPIC_API_KEY=ant_key_456\n"
        "CUSTOM_SERVICE_TOKEN=svc_tok_abc\n"
        "DB_SECRET=topsecret_db_val\n"
        "PG_PASSWORD=pg_pass_val\n"
        "SERVICE_API_KEY=svc_api_val\n"
        "x-api-key: hdr_x_api_val\n"
        "api-key: hdr_api_val\n"
        "X-Swarmlab-Control-Token: ctrl_tok_val\n"
        "X-Swarmlab-Worker-Token: wrk_tok_val\n"
        "Authorization: Basic dXNlcjpwYXNz\n"
        '{"password": "json_pw_val", "api_key": "json_key_val", '
        '"token": "json_tok_val", "secret": "json_sec_val"}\n'
        "postgres://dbuser:dbpass99@db.internal:5432/prod\n"
        "https://botuser:botpass88@api.example.invalid/v1\n"
        f"path={fake_home} email=alice@example.com\n"
        "let token = 0;\n"
    )
    redacted = redact_secrets(sample)
    for leaked in (
        "oai_secret_value_123",
        "sw_worker_tok_987",
        "ant_key_456",
        "svc_tok_abc",
        "topsecret_db_val",
        "pg_pass_val",
        "svc_api_val",
        "hdr_x_api_val",
        "hdr_api_val",
        "ctrl_tok_val",
        "wrk_tok_val",
        "dXNlcjpwYXNz",
        "json_pw_val",
        "json_key_val",
        "json_tok_val",
        "json_sec_val",
        "dbpass99",
        "botpass88",
        "alice",
    ):
        assert leaked not in redacted
    # Each line is caught on its own, not just because a neighbour blanked the field.
    for line in sample.splitlines():
        if line.startswith(("path=", "let token")):
            assert "alice" not in redact_secrets(line)
        else:
            assert redact_secrets(line) == "[REDACTED]", line
    assert redact_secrets("let token = 0;") == "let token = 0;"
    assert redact_secrets(redacted) == redacted

    # True idempotency when extra_secrets are substrings of "[REDACTED]" or blank.
    extras = ("RED", "ACT", "REDACTED", "", "   ")
    text = "alpha RED beta ACT gamma [REDACTED] delta"
    once = redact_secrets(text, extra_secrets=extras)
    twice = redact_secrets(once, extra_secrets=extras)
    assert once == "alpha [REDACTED] beta [REDACTED] gamma [REDACTED] delta"
    assert twice == once
    assert "[[" not in once


def test_cross_run_dedup_index_validation_sqlite_wal_append_corrupt_and_cli_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Cross-run shared-ledger dedup: different run_ids, same (attempt_id, receipt_id).
    problem = _build_real_problem(baseline_metric=1.0)
    attempt = _build_real_attempt(problem)
    receipt = _build_real_receipt(problem, attempt, metric_value=0.80)

    run_a = tmp_path / "run-alpha"
    run_b = tmp_path / "run-beta"
    for rdir, rid in ((run_a, "run-alpha-001"), (run_b, "run-beta-002")):
        st = LedgerStore(rdir / "ledger")
        st.save_problem(problem)
        st.save_attempt(attempt)
        st.save_receipt(receipt)
        _write_json(
            rdir / "ledger" / "relay" / f"{problem.problem_id}.json",
            [[receipt.receipt_id, receipt.receipt_id, receipt.receipt_id]],
        )
        _write_json(rdir / "status.json", {"run_id": rid})

    traces, report = harvest_runs([run_a, run_b], HarvestConfig(min_replicates=3))
    assert report.runs_scanned == 2
    assert report.records_written == 1
    assert report.duplicates_skipped == 1
    assert traces[0].record_id == compute_record_id(attempt.attempt_id, receipt.receipt_id)

    # 2. JSONL record_id validation in load_existing_record_ids matches 64-hex SHA-256 format.
    idx_file = tmp_path / "index.jsonl"
    valid_rid = compute_record_id(attempt.attempt_id, receipt.receipt_id)
    idx_file.write_text(
        json.dumps({"record_id": valid_rid})
        + "\n"
        + json.dumps({"record_id": "not-a-64-hex-sha256"})
        + "\n"
        + "not-a-64-hex-plaintext\n",
        encoding="utf-8",
    )
    ids, lines, corrupt_cnt = load_existing_record_ids(idx_file)
    assert ids == {valid_rid}
    assert len(lines) == 1
    assert corrupt_cnt == 2

    # 3. --append-dedup refuses to silently drop corrupt lines from existing --out.
    corrupt_out = tmp_path / "existing-corrupt.jsonl"
    original_content = json.dumps({"record_id": valid_rid}) + "\n{truncated-corrupt-line\n"
    corrupt_out.write_text(original_content, encoding="utf-8")
    with pytest.raises(ValueError, match="corrupt JSONL line"):
        harvest_to_jsonl([run_a], corrupt_out, HarvestConfig(min_replicates=3), append_dedup=True)
    assert corrupt_out.read_text(encoding="utf-8") == original_content

    # 4. SQLite WAL: active WAL reads cleanly in mode=ro; refuses symlink and refuses
    #    falling back to immutable=1 when -wal exists and mode=ro fails.
    wal_run = tmp_path / "run-wal"
    st_w = LedgerStore(wal_run / "ledger")
    st_w.save_problem(problem)
    st_w.save_attempt(attempt)
    st_w.save_receipt(receipt)
    _write_json(
        wal_run / "ledger" / "relay" / f"{problem.problem_id}.json",
        [[receipt.receipt_id, receipt.receipt_id, receipt.receipt_id]],
    )
    _write_json(wal_run / "status.json", {"run_id": "run-wal-001"})
    tel = TelemetryStore(wal_run / "telemetry.sqlite")
    try:
        tel.append(
            "run-wal-001",
            kind=EventKind.ORACLE_VERDICT,
            tick=1,
            ts_ms=1000,
            payload={
                "attempt_id": attempt.attempt_id,
                "receipt_id": receipt.receipt_id,
                "rollout_id": "run-wal-001-leg-000",
                "verdict": "pass",
                "metric_value": 0.80,
                "replicates": 3,
                "promoted": True,
                "evidence_level": int(EvidenceLevel.LIMITED),
                "security_acceptance": True,
                "witness_node": "wal-witness-node",
            },
        )
        # While TelemetryStore connection is still open, WAL sidecar holds uncheckpointed rows.
        assert (wal_run / "telemetry.sqlite-wal").exists()
        wal_traces, wal_report = harvest_run(wal_run, HarvestConfig(min_replicates=3))
        assert wal_report.records_written == 1
        assert wal_traces[0].witness_meta["witness_node"] == "wal-witness-node"

        # Simulate mode=ro failing while -wal exists -> must refuse immutable=1 fallback.
        real_connect = sqlite3.connect

        def _fail_ro(database: str, *args: object, **kwargs: object) -> sqlite3.Connection:
            if "mode=ro" in database and "immutable=1" not in database:
                raise sqlite3.OperationalError("readonly directory")
            return real_connect(database, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(sqlite3, "connect", _fail_ro)
        with pytest.raises(ValueError, match="uncheckpointed SQLite WAL"):
            harvest_run(wal_run, HarvestConfig(min_replicates=3))
        monkeypatch.setattr(sqlite3, "connect", real_connect)
    finally:
        tel.close()

    # Symlink telemetry.sqlite is refused strictly.
    sym_run = tmp_path / "run-sym-db"
    sym_run.mkdir(parents=True)
    (sym_run / "telemetry.sqlite").symlink_to(wal_run / "telemetry.sqlite")
    with pytest.raises(ValueError, match="symlink"):
        harvest_run(sym_run, HarvestConfig(min_replicates=3))

    # 5. CLI error handling (no raw tracebacks) and --max-trace-field-chars flag.
    with pytest.raises(SystemExit) as missing_exc:
        main(["--run-dir", str(tmp_path / "does-not-exist"), "--out", str(tmp_path / "x.jsonl")])
    assert missing_exc.value.code == 2
    assert "does-not-exist" in capsys.readouterr().err

    with pytest.raises(SystemExit) as bad_cfg_exc:
        main(
            [
                "--run-dir",
                str(run_a),
                "--out",
                str(tmp_path / "x.jsonl"),
                "--max-trace-field-chars",
                "10",
            ]
        )
    assert bad_cfg_exc.value.code == 2
    assert "max_trace_field_chars" in capsys.readouterr().err

    # Verify --max-trace-field-chars actually truncates long fields in tool_trace.
    jpath = run_a / "journals" / f"{attempt.attempt_id}.jsonl"
    jpath.parent.mkdir(parents=True, exist_ok=True)
    jpath.write_text(
        json.dumps({"event": "exec_started", "detail": "X" * 200}) + "\n",
        encoding="utf-8",
    )
    out_trunc = tmp_path / "out-trunc.jsonl"
    rc = main(
        [
            "--run-dir",
            str(run_a),
            "--out",
            str(out_trunc),
            "--min-replicates",
            "3",
            "--max-trace-field-chars",
            "64",
        ]
    )
    assert rc == 0
    _ = capsys.readouterr()
    rec_row = cast(dict[str, object], json.loads(out_trunc.read_text(encoding="utf-8").strip()))
    trace_steps = cast(list[dict[str, object]], rec_row["tool_trace"])
    assert len(trace_steps) == 1
    detail_str = cast(str, trace_steps[0]["detail"])
    assert len(detail_str) <= 64
    assert detail_str.endswith("[TRUNCATED]")


def test_conflicting_duplicate_leg_and_screen_telemetry_fail_closed(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-conflicting-dup-telemetry"
    store = LedgerStore(run_dir / "ledger")
    problem = _build_real_problem(problem_id="prob-conflict-tel", baseline_metric=1.0)
    store.save_problem(problem)

    att_leg = _build_real_attempt(problem, created_offset_s=1)
    store.save_attempt(att_leg)
    rec_leg = _build_real_receipt(problem, att_leg, metric_value=0.90)
    store.save_receipt(rec_leg)

    att_screen = _build_real_attempt(
        problem,
        patch_diff=(
            "diff --git a/src/fast.rs b/src/fast.rs\n"
            "--- a/src/fast.rs\n"
            "+++ b/src/fast.rs\n"
            "@@ -1 +1 @@\n"
            "-old2\n"
            "+new2\n"
        ),
        created_offset_s=2,
    )
    store.save_attempt(att_screen)
    rec_screen = _build_real_receipt(problem, att_screen, metric_value=0.88)
    store.save_receipt(rec_screen)
    _write_json(
        run_dir / "ledger" / "relay" / f"{problem.problem_id}.json",
        [[rec_leg.receipt_id] * 3, [rec_screen.receipt_id] * 3],
    )

    run_id = "run-conflict-dup-1"
    _write_json(run_dir / "status.json", {"run_id": run_id})
    with TelemetryStore(run_dir / "telemetry.sqlite") as tel:
        # Conflicting duplicate leg.completed: worker_error overwritten by ok.
        tel.append(
            run_id,
            kind=EventKind.LEG_COMPLETED,
            tick=1,
            ts_ms=100,
            payload={
                "rollout_id": "r-leg",
                "attempt_id": att_leg.attempt_id,
                "stop_reason": "worker_error",
                "replicates": 1,
            },
        )
        tel.append(
            run_id,
            kind=EventKind.LEG_COMPLETED,
            tick=2,
            ts_ms=200,
            payload={
                "rollout_id": "r-leg",
                "attempt_id": att_leg.attempt_id,
                "stop_reason": "ok",
                "replicates": 3,
            },
        )
        # Conflicting duplicate witness.screen: escalated=False overwritten by escalated=True.
        tel.append(
            run_id,
            kind=EventKind.TOOL_EXEC,
            tick=1,
            ts_ms=300,
            payload={
                "event": "witness.screen",
                "rollout_id": "r-scr",
                "attempt_id": att_screen.attempt_id,
                "passed": False,
                "escalated": False,
                "reason": "below_reference",
            },
        )
        tel.append(
            run_id,
            kind=EventKind.TOOL_EXEC,
            tick=2,
            ts_ms=400,
            payload={
                "event": "witness.screen",
                "rollout_id": "r-scr",
                "attempt_id": att_screen.attempt_id,
                "passed": True,
                "escalated": True,
                "reason": "ok",
            },
        )

    traces, report = harvest_run(
        run_dir,
        HarvestConfig(min_replicates=3, min_evidence_level=2, include_negatives=True),
    )
    assert traces == []
    assert report.records_written == 0
    assert report.skipped_corrupt >= 2
    assert report.rejected_unverified == 2


def test_screen_rejected_with_pass_receipts_fails_closed(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-screen-reject-plus-pass"
    store = LedgerStore(run_dir / "ledger")
    problem = _build_real_problem(problem_id="prob-screen-contradict", baseline_metric=1.0)
    store.save_problem(problem)

    attempt = _build_real_attempt(problem)
    store.save_attempt(attempt)
    receipt = _build_real_receipt(problem, attempt, metric_value=0.90)
    store.save_receipt(receipt)
    _write_json(
        run_dir / "ledger" / "relay" / f"{problem.problem_id}.json",
        [[receipt.receipt_id] * 3],
    )

    run_id = "run-screen-contradict-1"
    _write_json(run_dir / "status.json", {"run_id": run_id})
    with TelemetryStore(run_dir / "telemetry.sqlite") as tel:
        tel.append(
            run_id,
            kind=EventKind.TOOL_EXEC,
            tick=1,
            ts_ms=100,
            payload={
                "event": "witness.screen",
                "rollout_id": "r-scr-pass",
                "attempt_id": attempt.attempt_id,
                "passed": False,
                "escalated": False,
                "reason": "screen_failed",
            },
        )

    traces, report = harvest_run(
        run_dir,
        HarvestConfig(min_replicates=3, min_evidence_level=2, include_negatives=True),
    )
    assert traces == []
    assert report.records_written == 0
    assert report.sft_positive == 0
    assert report.rlvr_positive == 0
    assert report.rlvr_negative == 0
    assert report.rejected_unverified == 1


def test_explicit_null_direction_fails_closed(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-null-direction"
    _write_json(
        run_dir / "ledger" / "problems" / "prob-null-dir.json",
        {
            "problem_id": "prob-null-dir",
            "base_sha": "9ceee97713fe8b4602481994976cd52176591d5b",
            "baseline_metric": 1.0,
            "verifier": {"direction": None},
        },
    )
    _write_json(
        run_dir / "ledger" / "attempts" / "att-null-dir.json",
        {
            "attempt_id": "att-null-dir",
            "problem_id": "prob-null-dir",
            "patch_diff": (
                "diff --git a/src/fast.rs b/src/fast.rs\n"
                "--- a/src/fast.rs\n"
                "+++ b/src/fast.rs\n"
                "@@ -1 +1 @@\n"
                "-old\n"
                "+new\n"
            ),
            "metadata": {},
        },
    )
    _write_json(
        run_dir / "ledger" / "receipts" / "rec-null-dir.json",
        {
            "receipt_id": "rec-null-dir",
            "attempt_id": "att-null-dir",
            "problem_id": "prob-null-dir",
            "verdict": "pass",
            "metric_value": 0.85,
            "evidence_level": 2,
            "security_acceptance": True,
            "verified_at": "2026-12-20T05:00:00Z",
        },
    )
    _write_json(
        run_dir / "ledger" / "relay" / "prob-null-dir.json",
        [["rec-null-dir"] * 3],
    )

    traces, report = harvest_run(
        run_dir,
        HarvestConfig(min_replicates=3, min_evidence_level=2, include_negatives=True),
    )
    assert traces == []
    assert report.records_written == 0
    assert report.skipped_corrupt >= 1
    assert report.rejected_unverified == 1


def test_r5_niche_selected_does_not_taint_earlier_attempt(tmp_path: Path) -> None:
    """niche.selected referencing an archived attempt in a later run is not conflicting ownership."""
    run_dir = tmp_path / "run-niche-ref"
    problem_id = "prob-niche"
    attempt_id = "n" * 32
    _make_problem(run_dir, problem_id=problem_id, direction="minimize", baseline_metric=1.0)
    _make_attempt(
        run_dir,
        attempt_id=attempt_id,
        metadata={"served_model": "actual"},
        problem_id=problem_id,
        model_name="",
        patch_diff="diff --git a/src/a.rs b/src/a.rs\n--- a/src/a.rs\n+++ b/src/a.rs\n@@ -1 +1 @@\n-x\n+y\n",
    )
    for idx in range(3):
        _make_receipt(
            run_dir,
            receipt_id=f"d{idx}" + "0" * 30,
            attempt_id=attempt_id,
            problem_id=problem_id,
            verdict="pass",
            metric_value=0.80,
            evidence_level=2,
            security_acceptance=True,
        )
    with TelemetryStore(run_dir / "telemetry.sqlite") as tel:
        tel.append(
            "fleet-run-1",
            kind=EventKind.ORACLE_VERDICT,
            tick=1,
            ts_ms=1000,
            model_id="tier:frontier",
            payload={
                "attempt_id": attempt_id,
                "rollout_id": "fleet-run-1-leg-0",
                "served_model": "actual",
                "rights_class": None,
                "provenance": "first",
                "metadata": {"rights_class": "open_weight_oss", "provenance": "second"},
                "verdict": "pass",
                "metric_value": 0.80,
                "replicates": 3,
            },
        )
        tel.append(
            "fleet-run-1",
            kind=EventKind.LEG_COMPLETED,
            tick=2,
            ts_ms=1100,
            model_id="tier:frontier",
            payload={
                "attempt_id": attempt_id,
                "leg_id": "fleet-run-1-leg-0",
                "stop_reason": "finish",
                "replicates": 3,
            },
        )
        # Later runs pick this attempt from the persistent MAP-Elites niche archive.
        tel.append(
            "fleet-run-2",
            kind=EventKind.METRIC_SAMPLE,
            tick=1,
            ts_ms=2000,
            payload={
                "event": "niche.selected",
                "name": "niche_selected",
                "attempt_id": attempt_id,
                "problem_id": problem_id,
                "niche_key": "src/a.rs",
                "rollout_id": "fleet-run-1-leg-0",
                "served_model": "unrelated",
            },
        )
        tel.append(
            "fleet-run-3",
            kind=EventKind.METRIC_SAMPLE,
            tick=1,
            ts_ms=3000,
            payload={
                "event": "niche.error",
                "name": "niche_error",
                "operation": "select",
                "attempt_id": attempt_id,
                "problem_id": problem_id,
            },
        )
    traces, report = harvest_run(run_dir, HarvestConfig(min_replicates=3, min_evidence_level=2))
    assert report.skipped_corrupt == 0
    assert report.sft_positive == 1
    assert len(traces) == 1
    assert traces[0].model_id == "tier:frontier"
    assert "provenance" not in traces[0].witness_meta
    assert traces[0].witness_meta["served_model"] == "actual"
    assert traces[0].witness_meta["rights_class"] == "open_weight_oss"


def test_r5_ancestor_symlink_output_and_secrets_file_refusal(tmp_path: Path) -> None:
    """harvest_to_jsonl refuses symlinked ancestor directories and symlinked secrets files."""
    run_dir = tmp_path / "run-anc"
    _make_problem(run_dir, direction="minimize", baseline_metric=1.0)
    _make_attempt(run_dir, attempt_id="b" * 32)
    for idx in range(3):
        _make_receipt(run_dir, receipt_id=f"e{idx}" + "0" * 30, attempt_id="b" * 32)

    real_dir = tmp_path / "real_out"
    real_dir.mkdir()
    sym_parent = tmp_path / "sym_parent"
    sym_parent.symlink_to(real_dir)
    with pytest.raises(ValueError, match="symlink"):
        harvest_to_jsonl([run_dir], sym_parent / "sub" / "harvest.jsonl")

    real_sec = tmp_path / "real_secrets.txt"
    real_sec.write_text("CANARY_FROM_FILE_8821\n", encoding="utf-8")
    sym_sec = tmp_path / "sym_secrets.txt"
    sym_sec.symlink_to(real_sec)
    with pytest.raises(ValueError, match="symlink"):
        harvest_to_jsonl(
            [run_dir],
            tmp_path / "ok.jsonl",
            HarvestConfig(extra_secrets_files=(sym_sec,)),
        )


def test_r5_scaling_large_patch_and_adversarial_inputs(tmp_path: Path) -> None:
    """Redaction and 2 MiB patch harvesting scale linearly without quadratic stalls."""
    import time

    from swarmlab.harness.scrub import scrub_text
    from swarmlab.rlvr._secret_guard import detect_credential

    payloads = [
        "-a" * 32_768,
        "-a" * 1_048_576,
        "eyJ" + "a." * 32_000,
        "eyJ" + "a." * 500_000,
        ("-----BEGIN " + "PRIVATE KEY----- ") * 2_000,
        ("-----END " + "PRIVATE KEY----- ") + ("-----BEGIN " + "PRIVATE KEY----- ") * 5_000,
    ]
    start = time.monotonic()
    for text in payloads:
        _ = redact_secrets(text)
        _ = detect_credential(text)
        _ = scrub_text(text)
    elapsed = time.monotonic() - start
    assert elapsed < 3.0, f"expected linear-time redaction/scrub, took {elapsed:.2f}s"

    # 2 MiB patch in harvest_to_jsonl stays fast and bounded.
    run_dir = tmp_path / "run-2mb-patch"
    _make_problem(run_dir, direction="minimize", baseline_metric=1.0)
    big_patch = "diff --git a/a.rs b/a.rs\n--- a/a.rs\n+++ b/a.rs\n@@ -1 +1 @@\n+" + (
        "-a" * 1_048_576
    )
    _make_attempt(run_dir, attempt_id="f" * 32, patch_diff=big_patch)
    for idx in range(3):
        _make_receipt(run_dir, receipt_id=f"f{idx}" + "0" * 30, attempt_id="f" * 32)
    t0 = time.monotonic()
    out_file = tmp_path / "big_harvest.jsonl"
    report = harvest_to_jsonl([run_dir], out_file)
    assert report.sft_positive == 1
    assert time.monotonic() - t0 < 2.0


def test_r6_secrets_file_no_path_leak_utf8_and_min_len(tmp_path: Path) -> None:
    """--secrets-file errors never leak path/values and reject invalid UTF-8 or <4-char entries."""
    from swarmlab.rlvr._secret_guard import load_secrets_from_files

    priv_dir = tmp_path / "private_vault_9911"
    priv_dir.mkdir()
    real_sec = priv_dir / "real_creds.txt"
    real_sec.write_text("CANARY_FROM_FILE_9911\n", encoding="utf-8")

    # Direct symlink refusal must not echo path or dir name.
    sym_file = priv_dir / "link_creds.txt"
    sym_file.symlink_to(real_sec)
    with pytest.raises(ValueError) as exc_sym:
        load_secrets_from_files([sym_file])
    assert "private_vault_9911" not in str(exc_sym.value)
    assert "link_creds.txt" not in str(exc_sym.value)
    assert "symlink" in str(exc_sym.value).lower()

    # Ancestor symlink refusal must not echo path either.
    sym_dir = tmp_path / "sym_vault_9911"
    sym_dir.symlink_to(priv_dir)
    with pytest.raises(ValueError) as exc_anc:
        load_secrets_from_files([sym_dir / "real_creds.txt"])
    assert "sym_vault_9911" not in str(exc_anc.value)
    assert "real_creds.txt" not in str(exc_anc.value)

    # Non-UTF-8 secrets file raises clean ValueError without raw codec offset/bytes.
    bad_utf8 = priv_dir / "bad_utf8.txt"
    bad_utf8.write_bytes(b"CANARY_SECRET\xff\xfe\n")
    with pytest.raises(ValueError, match="valid UTF-8"):
        load_secrets_from_files([bad_utf8])

    # Overly short entries (<4 chars) rejected cleanly without echoing the entry.
    short_sec = priv_dir / "short.txt"
    short_sec.write_text("RED\n", encoding="utf-8")
    with pytest.raises(ValueError, match="minimum length") as exc_short:
        load_secrets_from_files([short_sec])
    assert "RED" not in str(exc_short.value)


def test_r6_linear_scaling_repeated_assignments_and_urls() -> None:
    """Blocker 6: repeated assignments and long URLs run in linear O(N) time without stalls."""
    from swarmlab.rlvr._secret_guard import detect_credential

    # Exact R5 Blocker 6 reproducers that previously stalled ~49s at 64 KiB.
    # CPU time excludes time descheduled by other CI shards.
    t0 = time.process_time()
    for text in (
        "token=" * 10_922,
        "token = a.b, " * 5_000,
        "https://" + ("a" * 100_000) + "@10.0.0.1/repo",
        "https://" + ("a" * 100_000),
    ):
        assert detect_credential(redact_secrets(text)) is None
    elapsed_64k = time.process_time() - t0
    assert elapsed_64k < 0.5, f"expected linear-time guard, took {elapsed_64k:.3f}s"

    # Linear ratio check: 4x input length must stay well below quadratic 16x growth.
    small = "token = a.b, " * 2_000
    large = "token = a.b, " * 8_000
    dt_small, dt_large = _cpu_pair(
        lambda text: (detect_credential(text), redact_secrets(text)), small, large
    )
    assert dt_large < 0.25 and dt_large < 10.0 * dt_small


def test_r7_linear_scaling_cli_flags() -> None:
    """R7 Blocker 2: _has_cli_credential scales linearly on all 64 KiB adversarial CLI inputs."""
    from swarmlab.rlvr._secret_guard import detect_credential

    builders: tuple[tuple[str, Callable[[int], str], bool], ...] = (
        ("curl_repeat", lambda k: "curl " * k + "-u a:b", True),
        ("curl_x_repeat", lambda k: "curl x " * k + " -u : --user", True),
        ("curl_empty_user", lambda k: "curl -u ; " * k, False),
        ("mysql_repeat", lambda k: "mysql " * k + "-psecret", True),
        ("git_u_repeat", lambda k: "git " + "-u a:b " * k, False),
        ("semi_u_repeat", lambda k: ";" * (k * 8) + " -u a:b" * k, True),
    )

    # 64 KiB reproducer counts (4x larger than the 16 KiB baseline).
    counts_64k = {
        "curl_repeat": 13_107,
        "curl_x_repeat": 9_360,
        "curl_empty_user": 6_500,
        "mysql_repeat": 10_922,
        "git_u_repeat": 9_362,
        "semi_u_repeat": 4_369,  # 15 bytes per repetition
    }

    t_all = time.process_time()
    for name, fn, expect_detect in builders:
        k_large = counts_64k[name]
        k_small = k_large // 4
        small = fn(k_small)
        large = fn(k_large)

        dt_small, dt_large = _cpu_pair(
            lambda text: (detect_credential(text), redact_secrets(text)), small, large
        )
        det = detect_credential(large)
        red = redact_secrets(large)

        if expect_detect:
            assert det == "cli_flag", f"{name}: expected cli_flag, got {det!r}"
        else:
            assert det is None, f"{name}: unexpected detection {det!r}"
        assert detect_credential(red) is None, f"{name}: redaction left credential"
        assert redact_secrets(red) == red, f"{name}: second pass not stable"
        # Quadratic 4x input growth would yield ~16x CPU time.
        assert dt_large < 1.5 and dt_large < 10.0 * dt_small, (
            f"{name}: non-linear scaling dt_small={dt_small:.4f}s dt_large={dt_large:.4f}s"
        )

    assert time.process_time() - t_all < 3.0


@pytest.mark.parametrize(
    "unit",
    ["curl -u ; ", "curl -u \n", "curl --user ; ", "mysql -p ; ", "redis-cli -a ; "],
)
def test_empty_cli_flags_scale_linearly_to_256_kib(unit: str) -> None:
    """Empty credential flags never return early, so every segment is scanned."""
    from swarmlab.rlvr._secret_guard import detect_credential

    texts = [unit * (kib * 1024 // len(unit)) for kib in (16, 64, 256)]
    for small, large in pairwise(texts):
        for scan in (detect_credential, redact_secrets):
            dt_small, dt_large = _cpu_pair(scan, small, large)
            assert dt_large < 10.0 * dt_small, (
                f"{unit!r}: non-linear scaling dt_small={dt_small:.4f}s dt_large={dt_large:.4f}s"
            )
    assert detect_credential(texts[-1]) is None
    # A real credential after 256 KiB of empty flags is still found and redacted.
    leaky = texts[-1] + "\ncurl -u alice:hunter2hunter2 https://example.com"
    assert detect_credential(leaky) == "cli_flag"
    assert redact_secrets(leaky) == "[REDACTED]"


def test_cpu_pair_still_exposes_quadratic_growth() -> None:
    """The noise filtering must not hide a scan that really is quadratic."""

    def quadratic(text: str) -> int:
        return sum(text.count("b", i) for i in range(len(text)))

    dt_small, dt_large = _cpu_pair(quadratic, "a" * 4_000, "a" * 16_000)
    assert dt_large > 10.0 * dt_small


def test_r8_harvester_carries_lineage_including_unexported_ancestors(tmp_path: Path) -> None:
    """R8 Blocker 1a: harvested records carry parent/root/lineage even across unexported ancestors."""
    run_dir = tmp_path / "run-lineage"
    _make_problem(run_dir, direction="minimize", baseline_metric=1.0)

    # Root attempt is unverified (no receipts) so it will NOT be exported,
    # yet its descendants must still resolve root_attempt_id and lineage_attempt_ids to it.
    unexported_root = "1" * 32
    parent_id = "2" * 32
    child_id = "3" * 32
    standalone_root = "4" * 32
    ext_ancestor = "9" * 32
    ext_child = "5" * 32

    _make_attempt(run_dir, attempt_id=unexported_root, parent_attempt_id=None)
    _make_attempt(run_dir, attempt_id=parent_id, parent_attempt_id=unexported_root)
    _make_attempt(run_dir, attempt_id=child_id, parent_attempt_id=parent_id)
    _make_attempt(run_dir, attempt_id=standalone_root, parent_attempt_id=None)
    _make_attempt(run_dir, attempt_id=ext_child, parent_attempt_id=ext_ancestor)

    # Malformed non-string parent_attempt_id fails closed as skipped_corrupt.
    _write_json(
        run_dir / "ledger" / "attempts" / ("6" * 32 + ".json"),
        {
            "attempt_id": "6" * 32,
            "problem_id": "fp2-proved-fast-cpu",
            "parent_attempt_id": 12345,
            "base_sha": "9ceee97713fe8b4602481994976cd52176591d5b",
            "patch_diff": "diff --git a/x b/x\n+1\n",
            "metadata": {"run_status": "submitted"},
        },
    )

    for prefix, aid in (
        ("p", parent_id),
        ("c", child_id),
        ("s", standalone_root),
        ("e", ext_child),
    ):
        for idx in range(3):
            _make_receipt(
                run_dir,
                receipt_id=f"{prefix}{idx}" + "0" * 30,
                attempt_id=aid,
                metric_value=0.90,
            )

    traces, report = harvest_run(run_dir)
    assert report.sft_positive == 4
    assert report.rejected_unverified == 1  # unexported_root
    assert report.skipped_corrupt == 1  # malformed parent_attempt_id

    by_aid = {t.attempt_id: t for t in traces}
    assert unexported_root not in by_aid
    assert by_aid[parent_id].parent_attempt_id == unexported_root
    assert by_aid[parent_id].root_attempt_id == unexported_root
    assert by_aid[parent_id].lineage_attempt_ids == (unexported_root,)

    assert by_aid[child_id].parent_attempt_id == parent_id
    assert by_aid[child_id].root_attempt_id == unexported_root
    assert by_aid[child_id].lineage_attempt_ids == (parent_id, unexported_root)

    assert by_aid[standalone_root].parent_attempt_id is None
    assert by_aid[standalone_root].root_attempt_id == standalone_root
    assert by_aid[standalone_root].lineage_attempt_ids == ()

    assert by_aid[ext_child].parent_attempt_id == ext_ancestor
    assert by_aid[ext_child].root_attempt_id == ext_ancestor
    assert by_aid[ext_child].lineage_attempt_ids == (ext_ancestor,)


def _quarantine_run(run: Path, aid: str = "blocked_attempt", *, negative: bool = False) -> None:
    _make_problem(run)
    _make_attempt(
        run,
        attempt_id=aid,
        metadata={"rollout_id": "shared"},
        patch_diff="diff --git a/x b/x\n@@ -1 +1 @@\n-old\n+privatebody\n",
    )
    _make_receipt(
        run,
        attempt_id=aid,
        receipt_id=aid + "proof",
        verdict="fail" if negative else "pass",
        metric_value=None if negative else 0.9,
    )


@pytest.mark.parametrize(
    "source",
    [
        "attempt",
        "tags",
        "labels",
        "metadata",
        "witness_meta",
        "rights_class",
        "receipt",
        "receipt_first",
        "receipt_last",
        "trajectory",
        "step",
        "status",
        "oracle.verdict",
        "leg.completed",
        "witness.screen",
        "event",
        "ambiguous",
        "journal",
        "negative",
    ],
)
def test_harvest_quarantine_sources(tmp_path: Path, source: str) -> None:
    run = tmp_path / "run"
    aid = "blocked_attempt"
    _quarantine_run(run, negative=source == "negative")
    cfg = HarvestConfig(min_replicates=1, include_negatives=True)
    out = tmp_path / "harvest.jsonl"
    assert harvest_to_jsonl([run], out, cfg).records_written == 1
    marker = "closed_model_non_gym"
    tag: dict[str, object] = {"labels": [{"nested": {" CLOSED_MODEL_NON_GYM ": True}}]}
    owner: dict[str, object] = {"attempt_id": aid, "rollout_id": "shared"}
    if source.startswith("receipt"):
        path = run / "ledger/receipts" / f"{aid}proof.json"
        if source != "receipt":
            path = path.with_name("a.json" if source == "receipt_first" else "z.json")
        raw = json.loads((run / "ledger/receipts" / f"{aid}proof.json").read_text())
        _write_json(path, {**raw, **tag})
    elif source in ("trajectory", "step"):
        _make_trajectory(
            run,
            trajectory_id="t",
            attempt_id=aid,
            receipt_id=aid + "proof",
            steps=[{"tool_name": "bash", **tag}] if source == "step" else [],
        )
        path = run / "ledger/trajectories/t.jsonl"
        if source == "trajectory":
            _write_json(path, {**json.loads(path.read_text()), **tag})
    elif source == "status":
        _write_json(
            run / "status.json",
            {"summary": {"legs": [{"leg_id": "shared", "attempt_id": aid, **tag}]}},
        )
    elif source == "journal":
        _write_json(run / "journals/shared.jsonl", tag)
    elif source in ("oracle.verdict", "leg.completed", "witness.screen", "event", "ambiguous"):
        if source == "ambiguous":
            _quarantine_run(run, "blocked_other")
        event: dict[str, object] = {"payload": {**owner, **tag}}
        if source in ("event", "ambiguous"):
            event = {**tag, "payload": {"rollout_id": "shared"}}
        _create_telemetry_db(run / "telemetry.sqlite", run_id="run", events=[(1, source, event)])
    else:
        path = run / "ledger/attempts" / f"{aid}.json"
        raw = json.loads(path.read_text())
        if source in ("attempt", "negative"):
            raw[marker] = True
        elif source == "rights_class":
            raw[source] = " CLOSED_FRONTIER_QUARANTINED "
        else:
            raw[source] = [marker] if source == "tags" else tag
        _write_json(path, raw)
    traces, report = harvest_run(run, cfg)
    assert not traces
    expected = 2 if source == "ambiguous" else 1
    assert report.to_dict()["quarantined"] == expected
    summary = tmp_path / "report.json"
    result = harvest_to_jsonl([run], out, cfg, append_dedup=True, report_json=summary)
    assert result.records_written == 0 and not out.read_bytes()
    assert json.loads(summary.read_text())["quarantined"] == expected
    corpus = tmp_path / "corpus"
    build_corpus(out, corpus)
    for file in [out, summary, *corpus.iterdir()]:
        text = file.read_text()
        assert "blocked_" not in text and "privatebody" not in text
        assert compute_record_id(aid, aid + "proof") not in text


def test_harvest_quarantine_prior_and_cross_run(tmp_path: Path) -> None:
    cfg = HarvestConfig(min_replicates=1)
    clean, tagged = tmp_path / "clean", tmp_path / "tagged"
    for run in (clean, tagged):
        _quarantine_run(run)
    _write_json(tagged / "journals/shared.jsonl", {"tags": ["closed_model_non_gym"]})
    for dirs in ([clean, tagged], [tagged, clean]):
        traces, report = harvest_runs(dirs, cfg)
        assert not traces and report.records_written == 0
        assert report.to_dict()["quarantined"] == 1
    out = tmp_path / "out"
    harvest_to_jsonl([clean], out, cfg)
    row = json.loads(out.read_text())
    out.write_text(out.read_text() + json.dumps({**row, "tags": ["closed_model_non_gym"]}) + "\n")
    report = harvest_to_jsonl([clean], out, cfg, append_dedup=True)
    assert not out.read_bytes() and report.to_dict()["quarantined"] == 1


def test_harvest_quarantine_clean_bytes(tmp_path: Path) -> None:
    run = tmp_path / "clean-run"
    _make_problem(run)
    _make_attempt(run, attempt_id="winner")
    _make_receipt(run, attempt_id="winner", receipt_id="proof")
    out = tmp_path / "out"
    cfg = HarvestConfig(min_replicates=1)
    harvest_to_jsonl([run], out, cfg)
    # Pin the exact bytes, then the earlier versions after removing only the later fields.
    assert (
        hashlib.sha256(out.read_bytes()).hexdigest()
        == "14007195731572b160e2b4b99ff506994ad48382ea6913fe577de7855b5b3652"
    )
    row = json.loads(out.read_text())
    # This partial receipt cannot be checked later, so it does not travel with the row.
    assert row.pop("witness_receipts") == [] and row.pop("witness_key_check") == "unsigned"
    assert row.pop("direction") == "minimize"
    assert (
        _sha256(json.dumps(row, sort_keys=True) + "\n")
        == "928a8d24797a04fd36cb27d25980c0bcdec6564a23f052ec3443684af98c2c3a"
    )
    assert row.pop("trajectory_steps_dropped") is False
    assert row.pop("provenance_incomplete") is False
    assert row.pop("ancestor_evidence_incomplete") is False
    assert (
        _sha256(json.dumps(row, sort_keys=True) + "\n")
        == "6d4d3106a5555fc4c61248cae99f7083a5ecaa70f9e7aafeca4087c1a971a17b"
    )
    _write_json(
        run / "journals/winner.jsonl",
        {"detail": "discuss closed_model_non_gym here", "closed_model_non_gym": False},
    )
    assert harvest_to_jsonl([run], out, cfg).records_written == 1


def test_quarantine_append_legacy_record_id_only(tmp_path: Path) -> None:
    run = tmp_path / "run"
    _quarantine_run(run)
    _write_json(run / "journals/shared.jsonl", {"tags": ["closed_model_non_gym"]})
    out = tmp_path / "out"
    _write_json(
        out,
        {
            "record_id": compute_record_id("blocked_attempt", "blocked_attemptproof"),
            "patch_diff": "privatebody",
        },
    )
    harvest_to_jsonl([run], out, HarvestConfig(min_replicates=1), append_dedup=True)
    assert not out.read_bytes()


def test_quarantine_lineage_and_ambiguous_telemetry(tmp_path: Path) -> None:
    run = tmp_path / "run"
    _make_problem(run)
    for aid in ("parent", "other", "child"):
        _make_attempt(run, attempt_id=aid, parent_attempt_id="parent" if aid == "child" else None)
        _make_receipt(run, attempt_id=aid, receipt_id=aid + "proof")
    with TelemetryStore(run / "telemetry.sqlite") as telemetry:
        for aid in ("parent", "other"):
            telemetry.append(
                "run",
                kind=EventKind.LEG_COMPLETED,
                tick=1,
                ts_ms=1000,
                payload={"attempt_id": aid, "rollout_id": "shared"},
            )
        telemetry.append(
            "run",
            kind=EventKind.METRIC_SAMPLE,
            tick=2,
            ts_ms=2000,
            payload={
                "rollout_id": "shared",
                "metadata": {"rights_class": "closed_frontier_quarantined"},
            },
        )
    traces, report = harvest_run(run, HarvestConfig(min_replicates=1))
    assert not traces
    assert report.quarantined == 2
    assert report.quarantined_descendants == 1


def test_quarantine_ambiguous_run_and_redacted_append(tmp_path: Path) -> None:
    run = tmp_path / "run"
    _quarantine_run(run)
    cfg = HarvestConfig(min_replicates=1, extra_secrets=("blocked_attempt",))
    out = tmp_path / "prior"
    assert harvest_to_jsonl([run], out, cfg).records_written == 1
    event: dict[str, object] = {
        "run_id": "conflicting",
        "payload": {"rollout_id": "shared", "tags": ["closed_model_non_gym"]},
    }
    _create_telemetry_db(
        run / "telemetry.sqlite", run_id="run", events=[(1, "metric.sample", event)]
    )
    report = harvest_to_jsonl([run], out, cfg, append_dedup=True)
    assert not out.read_bytes()
    assert report.quarantined == 1


def test_quarantine_redacted_attempt_and_seen_ids(tmp_path: Path) -> None:
    run = tmp_path / "run"
    _quarantine_run(run)
    _write_json(run / "journals/shared.jsonl", {"tags": ["closed_model_non_gym"]})
    _make_attempt(run, attempt_id="retained")
    _make_receipt(run, attempt_id="retained", receipt_id="good")
    cfg = HarvestConfig(min_replicates=1, extra_secrets=("attempt",))
    seen = {"old"}
    traces, report = harvest_run(run, cfg, seen_record_ids=seen)
    assert [trace.attempt_id for trace in traces] == ["retained"]
    assert report.quarantined == 1
    assert seen == {"old", compute_record_id("retained", "good")}


def test_quarantine_run_local_rollout_and_niche_reference(tmp_path: Path) -> None:
    restricted, other = tmp_path / "restricted", tmp_path / "other"
    _quarantine_run(restricted)
    _quarantine_run(other, "unrelated")
    _make_attempt(restricted, attempt_id="seed")
    _make_receipt(restricted, attempt_id="seed", receipt_id="seedproof")
    _write_json(restricted / "journals/shared.jsonl", {"tags": ["closed_model_non_gym"]})
    event: dict[str, object] = {"payload": {"attempt_id": "seed", "rollout_id": "shared"}}
    _create_telemetry_db(
        restricted / "telemetry.sqlite", run_id="restricted", events=[(1, "niche.selected", event)]
    )
    traces, report = harvest_runs([restricted, other], HarvestConfig(min_replicates=1))
    assert [trace.attempt_id for trace in traces] == ["seed", "unrelated"]
    assert report.quarantined == 1


@pytest.mark.parametrize("key", ["tag", "tags", "label", "labels"])
@pytest.mark.parametrize(
    "value", ["open, CLOSED_MODEL_NON_GYM ", '["open", "closed_frontier_quarantined"]']
)
def test_quarantine_string_metadata(tmp_path: Path, key: str, value: str) -> None:
    run = tmp_path / "run"
    _make_problem(run)
    for aid, metadata in [("tagged", {key: value}), ("text", {"notes": value})]:
        _make_attempt(run, attempt_id=aid, metadata=metadata)
        _make_receipt(run, attempt_id=aid, receipt_id=aid + "proof")
    traces, report = harvest_run(run, HarvestConfig(min_replicates=1))
    assert [trace.attempt_id for trace in traces] == ["text"] and report.quarantined == 1


@pytest.mark.parametrize("append", [False, True])
def test_quarantine_existing_index_other_receipt(tmp_path: Path, append: bool) -> None:
    run = tmp_path / "run"
    _quarantine_run(run)
    cfg = HarvestConfig(min_replicates=1)
    out = tmp_path / "out"
    if append:
        harvest_to_jsonl([run], out, cfg)
    index = tmp_path / "index"
    _write_json(
        index,
        {
            "record_id": compute_record_id("blocked_attempt", "other"),
            "attempt_id": "blocked_attempt",
            "tags": ["closed_model_non_gym"],
        },
    )
    report = harvest_to_jsonl([run], out, cfg, existing_index=index, append_dedup=append)
    assert not out.read_bytes() and report.quarantined == 1


@pytest.mark.parametrize("kind", ["attempts", "receipts", "trajectories"])
def test_quarantine_duplicate_ledger_fields(tmp_path: Path, kind: str) -> None:
    run = tmp_path / "run"
    _quarantine_run(run)
    _make_trajectory(
        run,
        trajectory_id="traj",
        attempt_id="blocked_attempt",
        receipt_id="blocked_attemptproof",
        steps=[],
    )
    path = next((run / "ledger" / kind).iterdir())
    path.write_text(
        '{"rights_class":"closed_frontier_quarantined","rights_class":"open_weight_oss",'
        + path.read_text()[1:]
    )
    with pytest.raises(ValueError, match="duplicate field"):
        harvest_run(run, HarvestConfig(min_replicates=1))


def test_quarantine_live_router_normalization(tmp_path: Path) -> None:
    from swarmlab.harness.live_agent import _router_fields

    fields = _router_fields({"rights_class": "closed_model_non_gym"}, (), ())
    assert fields == {"rights_class": "unverified_quarantined"}
    run = tmp_path / "run"
    _make_problem(run)
    _make_attempt(run, attempt_id="raw", metadata=fields)
    _make_receipt(run, attempt_id="raw", receipt_id="proof")
    out = tmp_path / "rows"
    cfg = HarvestConfig(min_replicates=1)
    report = harvest_to_jsonl([run], out, cfg)
    assert not out.read_bytes() and report.quarantined == 1
    _make_attempt(run, attempt_id="raw")
    assert harvest_to_jsonl([run], out, cfg).records_written == 1
    row = json.loads(out.read_text())
    row["witness_meta"].update(fields)
    _write_json(out, row)
    bridge = build_corpus(out, tmp_path / "corpus")
    assert bridge.quarantined == 1 and bridge.records_valid == 0
    assert all(not path.read_bytes() for path in (tmp_path / "corpus").glob("*.jsonl"))


@pytest.mark.parametrize("reverse", [False, True])
def test_quarantine_cross_run_descendants(tmp_path: Path, reverse: bool) -> None:
    first, second = tmp_path / "a", tmp_path / "b"
    for run in (first, second):
        _make_problem(run)
    for aid, parent in [
        ("root", None),
        ("tagged", "root"),
        ("sibling", "root"),
        ("middle", "tagged"),
        ("positive", "middle"),
        ("negative", "positive"),
    ]:
        run = first if aid in ("root", "tagged", "sibling") else second
        _make_attempt(
            run,
            attempt_id=aid,
            parent_attempt_id=parent,
            metadata={"rights_class": "unverified_quarantined"} if aid == "tagged" else None,
        )
        if aid != "middle":
            _make_receipt(
                run,
                attempt_id=aid,
                receipt_id=aid + "proof",
                verdict="fail" if aid == "negative" else "pass",
                metric_value=None if aid == "negative" else 0.9,
            )
    cfg = HarvestConfig(min_replicates=1, include_negatives=True)
    runs = [second, first] if reverse else [first, second]
    traces, report = harvest_runs(runs, cfg)
    assert {t.attempt_id for t in traces} == {"root", "sibling"}
    assert report.quarantined == 1 and report.quarantined_descendants == 3
    assert report.records_written == report.sft_positive == 2 and report.rlvr_negative == 0
    assert report.to_dict()["quarantined_descendants"] == 3
    assert report.to_dict()["quarantined_descendants_by_problem"] == {"fp2-proved-fast-cpu": 3}
    assert report.rejected_vacuous == report.rejected_unverified == 0


@pytest.mark.parametrize("source", ["index", "output"])
@pytest.mark.parametrize("field", ["parent_attempt_id", "root_attempt_id", "lineage_attempt_ids"])
def test_quarantine_prior_only_lineage(tmp_path: Path, source: str, field: str) -> None:
    run = tmp_path / "run"
    _make_problem(run)
    _make_attempt(run, attempt_id="leaf", parent_attempt_id="prior_child")
    _make_receipt(run, attempt_id="leaf", receipt_id="leafproof")
    out = tmp_path / "out"
    index = tmp_path / "index" if source == "index" else None
    parent = {
        "record_id": compute_record_id("ancestor", None),
        "attempt_id": "ancestor",
        "tags": ["closed_model_non_gym"],
    }
    prior = {
        "record_id": compute_record_id("prior_child", None),
        "attempt_id": "prior_child",
        field: ["ancestor"] if field == "lineage_attempt_ids" else "ancestor",
    }
    out.write_text(json.dumps(prior) + "\n")
    if index:
        _write_json(index, parent)
    else:
        out.write_text(out.read_text() + json.dumps(parent) + "\n")
    report = harvest_to_jsonl(
        [run], out, HarvestConfig(min_replicates=1), existing_index=index, append_dedup=True
    )
    assert not out.read_bytes()
    assert report.quarantined == 1 and report.quarantined_descendants == 2


def test_quarantine_prior_seed_alias_and_direct_precedence(tmp_path: Path) -> None:
    run = tmp_path / "run"
    _make_problem(run)
    for aid in ("seeded", "direct"):
        _make_attempt(
            run,
            attempt_id=aid,
            metadata={"tags": "closed_model_non_gym"} if aid == "direct" else None,
        )
        _make_receipt(run, attempt_id=aid, receipt_id=aid + "proof")
    _write_json(
        run / "status.json",
        {
            "summary": {
                "legs": [
                    {
                        "attempt_id": "seeded",
                        "leg_id": "first",
                        "seed_attempt_id": "old_[REDACTED]",
                    },
                    {"attempt_id": "direct", "leg_id": "second", "parent_attempt_id": "seeded"},
                ]
            }
        },
    )
    index = tmp_path / "index"
    _write_json(
        index,
        {
            "attempt_id": "old_private",
            "record_id": compute_record_id("old_private", None),
            "labels": ["closed_model_non_gym"],
        },
    )
    out = tmp_path / "out"
    report = harvest_to_jsonl(
        [run],
        out,
        HarvestConfig(min_replicates=1, extra_secrets=("private",)),
        existing_index=index,
    )
    assert not out.read_bytes()
    assert report.quarantined == 2 and report.quarantined_descendants == 1


def test_quarantine_append_legacy_middle_from_chain(tmp_path: Path) -> None:
    run = tmp_path / "run"
    _make_problem(run)
    out = tmp_path / "out"
    prior = [
        {"record_id": compute_record_id(aid, None), "attempt_id": aid}
        for aid in ("T", "mid", "leaf")
    ]
    out.write_text(
        "\n".join(
            map(json.dumps, [prior[0], prior[1], {**prior[2], "lineage_attempt_ids": ["mid", "T"]}])
        )
    )
    _make_attempt(run, attempt_id="T", metadata={"rights_class": "closed_frontier_quarantined"})
    report = harvest_to_jsonl([run], out, append_dedup=True)
    assert not out.read_bytes() and report.quarantined_descendants == 2


@pytest.mark.parametrize(
    "label", ['["closed_model_non_gym"', "x" * 65537], ids=["broken", "oversize"]
)
def test_quarantine_uninspectable_label(tmp_path: Path, label: str) -> None:
    run = tmp_path / "run"
    _make_problem(run)
    _make_attempt(run, attempt_id="T", metadata={"tags": label})
    _make_receipt(run, attempt_id="T", receipt_id="proof")
    traces, report = harvest_run(run, HarvestConfig(min_replicates=1))
    assert not traces and report.quarantined == 1


@pytest.mark.parametrize("source", ["journal", "telemetry"])
def test_quarantine_duplicate_event_fields(tmp_path: Path, source: str) -> None:
    run = tmp_path / "run"
    _quarantine_run(run)
    event = '{"rollout_id":"shared","rights_class":"unverified_quarantined","rights_class":"open_weight_oss"}'
    if source == "journal":
        (run / "journals").mkdir()
        (run / "journals/shared.jsonl").write_text("\n" + event)
    else:
        path = run / "telemetry.sqlite"
        _create_telemetry_db(path, run_id="run", events=[(1, "metric.sample", {})])
        con = sqlite3.connect(path)
        try:
            con.execute("UPDATE events SET event_json=?", ('{"payload":' + event + "}",))
            con.commit()
        finally:
            con.close()
    with pytest.raises(ValueError, match="duplicate field") as error:
        harvest_run(run, HarvestConfig(min_replicates=1))
    expected = "shared.jsonl:2:" if source == "journal" else "telemetry.sqlite:1:"
    assert str(error.value) == expected + " duplicate field"


def test_quarantine_whitespace_and_absent_parent(tmp_path: Path) -> None:
    run = tmp_path / "run"
    _make_problem(run)
    _make_attempt(run, attempt_id=" T ", metadata={"tags": "closed_model_non_gym"})
    for aid, parent in [("T", None), (" mid ", " T "), ("leaf", "mid"), ("other", "missing")]:
        _make_attempt(run, attempt_id=aid, parent_attempt_id=parent)
        _make_receipt(run, attempt_id=aid, receipt_id=aid + "proof")
    traces, report = harvest_run(run, HarvestConfig(min_replicates=1))
    assert [trace.attempt_id for trace in traces] == ["other"]
    assert report.quarantined == 1 and report.quarantined_descendants == 2
    assert report.to_dict()["unknown_parents"] == 1


def test_quarantine_index_orphan_blocks_owner_and_child(tmp_path: Path) -> None:
    run = tmp_path / "run"
    _make_problem(run)
    for aid, parent in [("T", None), ("child", "T")]:
        _make_attempt(run, attempt_id=aid, parent_attempt_id=parent)
        _make_receipt(run, attempt_id=aid, receipt_id=aid + "new")
    index = tmp_path / "index"
    row = {"record_id": compute_record_id("T", "old"), "receipt_id": "old"}
    index.write_text(json.dumps({**row, "tags": ["closed_model_non_gym"]}))
    report = harvest_to_jsonl(
        [run], tmp_path / "out", HarvestConfig(min_replicates=1), existing_index=index
    )
    assert report.records_written == 0
    assert report.quarantined == report.quarantined_descendants == 1


def test_quarantine_index_duplicate_field_aborts(tmp_path: Path) -> None:
    run = tmp_path / "run"
    _make_problem(run)
    index = tmp_path / "index"
    index.write_text('{"attempt_id":"T","tags":"closed_model_non_gym","tags":"x"}')
    with pytest.raises(ValueError, match="index:1: duplicate field"):
        harvest_to_jsonl([run], tmp_path / "out", existing_index=index)


@pytest.mark.parametrize("orphan", [False, True])
def test_quarantine_redacted_prior_owner(tmp_path: Path, orphan: bool) -> None:
    run = tmp_path / "run"
    _make_problem(run)
    for aid, parent in [("T_priv", None), ("mid_priv", "T_priv"), ("leaf", "mid_priv")]:
        _make_attempt(run, attempt_id=aid, parent_attempt_id=parent)
        _make_receipt(run, attempt_id=aid, receipt_id=aid + "new")
    config = HarvestConfig(min_replicates=1, extra_secrets=("priv",))
    traces, _ = harvest_run(run, config)
    safe = next(t.attempt_id for t in traces if t.attempt_id.startswith("T_"))
    row = {"record_id": compute_record_id(safe, "old"), "receipt_id": "old"}
    if not orphan:
        row["attempt_id"] = safe
    index = tmp_path / "index"
    index.write_text(json.dumps({**row, "tags": ["closed_model_non_gym"]}))
    report = harvest_to_jsonl([run], tmp_path / "out", config, existing_index=index)
    assert report.records_written == 0
    assert report.quarantined == 1 and report.quarantined_descendants == 2


def test_quarantine_problem_conflicts_and_counter_redaction(tmp_path: Path) -> None:
    run = tmp_path / "run"
    _make_problem(run)
    _make_attempt(run, attempt_id="parent_private", metadata={"tags": "closed_model_non_gym"})
    index = tmp_path / "index"
    rows = [
        {
            "record_id": compute_record_id(aid, problem),
            "attempt_id": aid,
            "problem_id": problem,
            "parent_attempt_id": "parent_[REDACTED]",
        }
        for aid, problem in [
            ("conflict", "p1"),
            ("conflict", "p2"),
            ("desc_private", "problem_private"),
        ]
    ]
    index.write_text("\n".join(map(json.dumps, rows)))
    summary = tmp_path / "report"
    report = harvest_to_jsonl(
        [run],
        tmp_path / "out",
        HarvestConfig(extra_secrets=("private",)),
        existing_index=index,
        report_json=summary,
    )
    assert report.unknown_parents == 0 and report.quarantined == 1
    assert report.quarantined_descendants_by_problem == {"unknown": 1, "problem_[REDACTED]": 1}
    assert "private" not in summary.read_text()


def test_quarantine_index_recovery_limit_location(tmp_path: Path) -> None:
    from swarmlab.rlvr.trace_harvester import QuarantineLimitError

    index = tmp_path / "index.jsonl"
    row = {
        "attempt_id": "child",
        "record_id": "b" * 64,
        "lineage_attempt_ids": [f"p{i}" for i in range(1000)],
    }
    rows = [json.dumps(row)] + [
        json.dumps({"record_id": "a" * 64, "receipt_id": f"r{i}", "tags": "closed_model_non_gym"})
        for i in range(1001)
    ]
    index.write_text("\n".join(rows))
    with pytest.raises(QuarantineLimitError) as error:
        harvest_to_jsonl([], tmp_path / "out", existing_index=index)
    assert (
        str(error.value) == "index.jsonl:1002: quarantine owner recovery exceeds inspection limit"
    )


@pytest.mark.parametrize(
    "case",
    [
        "claude",
        "missing",
        "truncated",
        "symlink",
        "journal",
        "trajectory",
        "top",
        "turn",
        "duplicate",
    ],
)
def test_quarantine_evidence_without_valid_trajectory(tmp_path: Path, case: str) -> None:
    run = tmp_path / "run"
    _make_problem(run)
    _make_attempt(run, attempt_id="parent")
    _make_attempt(run, attempt_id="child", parent_attempt_id="parent")
    _make_receipt(run, attempt_id="child", receipt_id="proof")
    ledger = run / "ledger"
    parent = ledger / "attempts/parent.json"
    doc = json.loads(parent.read_text())
    marker = {"attempt_id": "parent", "model": "claude-3"}
    if case in ("missing", "claude"):
        doc["metadata"] = {}
        doc["model"] = "claude-3" if case == "claude" else None
        _write_json(parent, doc)
    elif case == "truncated":
        parent.write_text("{")
    elif case == "symlink":
        parent.unlink()
        parent.symlink_to(tmp_path / "missing")
    elif case == "journal":
        (run / "journals").mkdir()
        (run / "journals/parent.jsonl").write_text("{")
    elif case == "trajectory":
        path = ledger / "trajectories/any.jsonl"
        path.parent.mkdir()
        path.write_text(json.dumps({**marker, "text": "x\u2028y\u0085z"}, ensure_ascii=False))
    else:
        path = ledger / "transcripts" / ("a" * 64 + ".json")
        _write_json(
            path,
            marker
            if case == "top"
            else {
                "attempt_id": "parent",
                "transcript": {"turn_provenance": [{"provider_model": "claude"}]},
            },
        )
        if case == "duplicate":
            path.write_text('{"x":1,"x":2}')
            with pytest.raises(ValueError, match="duplicate field"):
                harvest_run(run, HarvestConfig(min_replicates=1))
            return
    traces, report = harvest_run(run, HarvestConfig(min_replicates=1))
    assert not traces and report.quarantined_descendants == 1


@pytest.mark.parametrize("source", ["status", "receipt", "telemetry", "journal"])
def test_quarantine_alias_only_in_evidence(tmp_path: Path, source: str) -> None:
    run = tmp_path / "run"
    _make_problem(run)
    marker = {"attempt_id": "private", "model": "claude"}
    if source == "status":
        _write_json(run / "status.json", {"summary": {"legs": [marker]}})
    elif source == "receipt":
        _write_json(run / "ledger/receipts/r.json", marker)
    elif source == "telemetry":
        _create_telemetry_db(
            run / "telemetry.sqlite",
            run_id="run",
            events=[(1, "metric.sample", {"payload": marker})],
        )
    else:
        _write_json(run / "journals/j.jsonl", marker)
    out = tmp_path / "out"
    _write_json(
        out, {"attempt_id": "[REDACTED]", "record_id": compute_record_id("[REDACTED]", None)}
    )
    harvest_to_jsonl([run], out, HarvestConfig(extra_secrets=("private",)), append_dedup=True)
    assert not out.read_bytes()


def test_quarantine_append_receipt_only_descendant(tmp_path: Path) -> None:
    run = tmp_path / "run"
    _make_problem(run)
    _make_attempt(run, attempt_id="parent", model_name="claude")
    _make_attempt(run, attempt_id="child", parent_attempt_id="parent")
    _make_receipt(run, attempt_id="child", receipt_id="proof")
    out = tmp_path / "out"
    _write_json(out, {"receipt_id": "proof", "record_id": compute_record_id("child", "proof")})
    harvest_to_jsonl([run], out, HarvestConfig(min_replicates=1), append_dedup=True)
    assert not out.read_bytes()


@pytest.mark.parametrize(
    "doc",
    [
        {},
        {"model": "claude-3"},
        {"rights_class": "closed_frontier_quarantined"},
        {"attempt_id": ""},
        {"attempt_id": "other", "model": "claude-opus-5-6"},
        {"attempt_id": "other"},
    ],
)
def test_parent_file_identity_fails_closed(tmp_path: Path, doc: dict[str, object]) -> None:
    _make_problem(tmp_path)
    _write_json(tmp_path / "ledger/attempts/parent.json", doc)
    _make_attempt(tmp_path, attempt_id="child", parent_attempt_id="parent")
    _make_receipt(tmp_path, attempt_id="child", receipt_id="proof")
    traces, report = harvest_run(tmp_path, HarvestConfig(min_replicates=1))
    assert not traces and report.quarantined_descendants == 1


def test_missing_receipt_id_blocks_prior_owner(tmp_path: Path) -> None:
    run = tmp_path / "run"
    _make_problem(run)
    _write_json(run / "ledger/receipts/proof.json", {})
    out = tmp_path / "out"
    _write_json(out, {"receipt_id": "proof", "record_id": compute_record_id("child", "proof")})
    harvest_to_jsonl([run], out, HarvestConfig(), append_dedup=True)
    assert not out.read_bytes()


def test_uncertain_parent_and_child_share_redaction(tmp_path: Path) -> None:
    _make_problem(tmp_path)
    _make_attempt(tmp_path, attempt_id="sec_parent", model_name="")
    _make_attempt(tmp_path, attempt_id="sec_child", parent_attempt_id="sec_parent")
    _make_receipt(tmp_path, attempt_id="sec_child", receipt_id="proof")
    traces, _ = harvest_run(
        tmp_path, HarvestConfig(min_replicates=1, extra_secrets=("sec_parent", "sec_child"))
    )
    assert not traces


def test_mismatched_receipt_blocks_family(tmp_path: Path) -> None:
    _make_problem(tmp_path)
    _make_attempt(tmp_path, attempt_id="parent")
    _make_attempt(tmp_path, attempt_id="child", parent_attempt_id="parent")
    _make_receipt(tmp_path, attempt_id="parent", receipt_id="other")
    _make_receipt(tmp_path, attempt_id="child", receipt_id="childproof")
    config = HarvestConfig(min_replicates=1)
    assert len(harvest_run(tmp_path, config)[0]) == 2
    receipt = tmp_path / "ledger/receipts/other.json"
    receipt.rename(receipt.with_name("proof.json"))
    assert not harvest_run(tmp_path, config)[0]


def _evidence_episode(run: Path, case: str = "clean") -> Path:
    _make_problem(run)
    _make_attempt(run, attempt_id="old")
    _make_receipt(run, attempt_id="old", receipt_id="proof")
    tid = _sha256("old")
    prompt = "x" * 15988 if case == "prompt" else "task"
    output = "x" * 16000 if case == "16000" else "ok"
    name = "fake" if case == "unknown" else "bash"
    fn = {"name": name, "arguments": "{}"}
    assistant: dict[str, object] = {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "call", "function": fn}],
    }
    messages: list[dict[str, object]] = [
        {"role": "system", "content": "Use tools."},
        {"role": "user", "content": prompt},
        assistant,
        {"role": "tool", "tool_call_id": "call", "content": output},
    ]
    if case in ("nocall", "json"):
        assistant.pop("tool_calls")
        assistant["content"] = "Checking" if case == "nocall" else '{"tool":"bash"}'
        messages[3] = {"role": "user", "content": "No tool call found."}
    elif case == "resume":
        messages.insert(2, {"role": "user", "content": "Interrupted commands"})
    steps: list[dict[str, object]] = [
        {"tool_name": "prompt", "input_summary": "Use tools.\n\n" + prompt},
        {"tool_name": "llm.turn", "output_summary": json.dumps(assistant)},
        {
            "tool_name": "unknown_tool" if case == "unknown" else "bash",
            "input_summary": "{}",
            "output_summary": output,
        },
    ]
    _make_trajectory(run, trajectory_id=tid, attempt_id="old", receipt_id="proof", steps=steps)
    path = run / "ledger/transcripts" / f"{tid}.json"
    _write_json(
        path,
        {
            "trajectory_id": tid,
            "problem_id": "fp2-proved-fast-cpu",
            "attempt_id": "old",
            "receipt_id": "proof",
            "transcript": {
                "messages": messages,
                "turn_provenance": [
                    {
                        "served_model": "qwen",
                        "provider_model": "qwen",
                        "rights_class": "open_weight_oss",
                    }
                ],
            },
        },
    )
    return path


@pytest.mark.parametrize(
    "case", ["clean", "nocall", "json", "unknown", "resume", "16000", "prompt"]
)
def test_evidence_healthy_transcript_mismatch(tmp_path: Path, case: str) -> None:
    _evidence_episode(tmp_path, case)
    (trace,), report = harvest_run(tmp_path, HarvestConfig(min_replicates=1))
    assert report.unverified_transcripts == int(case != "clean")
    assert trace.trajectory_steps_dropped is False and trace.provenance_incomplete is False
    if case != "clean":
        assert trace.tool_trace[0]["observation_error"] == "transcript_mismatch"


@pytest.mark.parametrize(
    "case",
    [
        "broken",
        "empty",
        "noid",
        "wrong_problem",
        "missing_steps",
        "partial",
        "nonobject",
        "anonymous",
        "blank",
        "scalar",
    ],
)
def test_evidence_trajectory_loss(tmp_path: Path, case: str) -> None:
    _evidence_episode(tmp_path, "nocall")
    _make_attempt(tmp_path, attempt_id="other")
    _make_receipt(tmp_path, attempt_id="other", receipt_id="second")
    path = next((tmp_path / "ledger/trajectories").glob("*.jsonl"))
    original = path.read_text()
    record = json.loads(original)
    record["steps"][1]["input_summary"] = "model=claude finish_reason=stop"
    if case == "empty":
        record["steps"] = [{**record["steps"][1], "tool_name": " "}]
    elif case == "noid":
        record.pop("problem_id")
    elif case == "wrong_problem":
        record["problem_id"] = "other"
    elif case == "missing_steps":
        record.pop("steps")
    elif case == "partial":
        record["steps"].append({})
        record["receipt_id"] = "foreign"
    elif case == "nonobject":
        record["steps"] = [None]
    elif case == "anonymous":
        record.pop("attempt_id")
    elif case == "blank":
        record["attempt_id"] = " "
    elif case == "scalar":
        record = 7
    raw = json.dumps(record)
    path.write_text(original + (raw[:-1] if case == "broken" else raw) + "\n" + original)
    cfg = HarvestConfig(min_replicates=1)
    if case in ("broken", "anonymous", "blank", "scalar"):
        reason = "unreadable trajectory" if case == "broken" else "missing attempt identity"
        with pytest.raises(ValueError, match=reason) as error:
            harvest_run(tmp_path, cfg)
        assert f"{path.name}:2:" in str(error.value)
        return
    (old, other), _ = harvest_run(tmp_path, cfg)
    assert old.trajectory_steps_dropped is True and old.provenance_incomplete is False
    assert other.trajectory_steps_dropped is False


@pytest.mark.parametrize("key", ["served_model", "provider_model"])
@pytest.mark.parametrize("source", ["receipt", "attempt", "status", "event", "payload", "turn"])
def test_evidence_conflicts(tmp_path: Path, key: str, source: str) -> None:
    path = _evidence_episode(tmp_path)
    conflict = {key: "mistral"}
    if source == "turn":
        doc = json.loads(path.read_text())
        doc["transcript"]["turn_provenance"].insert(0, conflict)
        _write_json(path, doc)
    elif source in ("receipt", "attempt"):
        path = next((tmp_path / "ledger" / (source + "s")).glob("*.json"))
        _write_json(path, {**json.loads(path.read_text()), **conflict})
    else:
        leg = {"attempt_id": "old", "leg_id": "roll"}
        _write_json(
            tmp_path / "status.json",
            {"summary": {"legs": [{**leg, **(conflict if source == "status" else {})}]}},
        )
        event: dict[str, object] = {"payload": {"rollout_id": "roll"}}
        if source == "event":
            event.update(conflict)
        elif source == "payload":
            event["payload"] = {"attempt_id": "old", "metadata": conflict}
        _create_telemetry_db(
            tmp_path / "telemetry.sqlite",
            run_id="run",
            events=[
                (1, "metric.sample", event),
                (2, "metric.sample", {"payload": {**leg, key: "qwen"}}),
            ],
        )
    (trace,), _ = harvest_run(tmp_path, HarvestConfig(min_replicates=1))
    assert trace.provenance_incomplete is True and trace.trajectory_steps_dropped is False
    if source in ("event", "receipt"):
        assert key not in trace.witness_meta


@pytest.mark.parametrize("key", ["served_model", "provider_model"])
@pytest.mark.parametrize("source", ["missing", "matching", "conflicting", "closed"])
def test_telemetry_turn_can_restrict_but_not_supply_a_name(
    tmp_path: Path, key: str, source: str
) -> None:
    _make_problem(tmp_path)
    other = "provider_model" if key == "served_model" else "served_model"
    metadata = {other: "qwen", "rights_class": "open_weight_oss"}
    if source != "missing":
        metadata[key] = "qwen"
    _make_attempt(tmp_path, attempt_id="old", model_name="", metadata=metadata)
    _make_receipt(tmp_path, attempt_id="old", receipt_id="proof")
    name = {"conflicting": "mistral", "closed": "claude"}.get(source, "qwen")
    turn = {"attempt_id": "old", "rollout_id": "roll", key: name, other: "qwen"}
    _create_telemetry_db(
        tmp_path / "telemetry.sqlite",
        run_id="run",
        events=[(1, "llm.turn", {"payload": turn})],
    )
    traces, _ = harvest_run(tmp_path, HarvestConfig(min_replicates=1))
    if source == "closed":
        assert not traces
        return
    (trace,) = traces
    assert trace.witness_meta[other] == "qwen"
    if source == "matching":
        assert trace.witness_meta[key] == "qwen"
    else:
        assert key not in trace.witness_meta
    assert trace.provenance_incomplete is (source == "conflicting")


@pytest.mark.parametrize("key", ["served_model", "provider_model", "rights_class"])
def test_evidence_turn_only(tmp_path: Path, key: str) -> None:
    path = _evidence_episode(tmp_path)
    _make_attempt(tmp_path, attempt_id="old", model_name="")
    # No conflicting second value: the sole claim is absent from the projection.
    _write_json(
        path,
        {
            "transcript": {
                "turn_provenance": [{key: "open_weight_oss" if key == "rights_class" else "qwen"}]
            }
        },
    )
    (trace,), _ = harvest_run(tmp_path, HarvestConfig(min_replicates=1))
    assert key not in trace.witness_meta and trace.provenance_incomplete is True


@pytest.mark.parametrize("case", ["transcript", "conflict"])
def test_evidence_closed_still_quarantines_family(tmp_path: Path, case: str) -> None:
    path = _evidence_episode(tmp_path)
    _make_attempt(tmp_path, attempt_id="child", parent_attempt_id="old")
    _make_receipt(tmp_path, attempt_id="child", receipt_id="childproof")
    doc = json.loads(path.read_text())
    doc["transcript"]["turn_provenance"] = [{"provider_model": "claude"}, {}]
    _write_json(path, doc)
    if case == "conflict":
        _make_attempt(
            tmp_path, attempt_id="old", metadata={"rights_class": "closed_frontier_quarantined"}
        )
        receipt = tmp_path / "ledger/receipts/proof.json"
        _write_json(receipt, {**json.loads(receipt.read_text()), "rights_class": "open_weight_oss"})
    traces, report = harvest_run(tmp_path, HarvestConfig(min_replicates=1))
    assert not traces and report.quarantined == report.quarantined_descendants == 1


def test_evidence_survives_dedup_and_append(tmp_path: Path) -> None:
    clean, damaged = tmp_path / "clean", tmp_path / "damaged"
    _evidence_episode(clean)
    _evidence_episode(damaged)
    _write_json(damaged / "ledger/trajectories/extra.jsonl", {"attempt_id": "old"})
    _write_json(
        damaged / "ledger/transcripts/extra.json",
        {"attempt_id": "old", "transcript": {"turn_provenance": [{"provider_model": "mistral"}]}},
    )
    cfg = HarvestConfig(min_replicates=1)
    (trace,), _ = harvest_runs([clean, damaged], cfg)
    assert trace.trajectory_steps_dropped and trace.provenance_incomplete
    out = tmp_path / "traces.jsonl"
    harvest_to_jsonl([clean], out, cfg)
    for run in (damaged, clean):
        harvest_to_jsonl([run], out, cfg, append_dedup=True)
        assert json.loads(out.read_text()) == trace.to_dict()


def test_evidence_rollout_only_conflict_without_transcript(tmp_path: Path) -> None:
    _make_problem(tmp_path)
    _make_attempt(tmp_path, attempt_id="old", metadata={"rollout_id": "roll"})
    _make_receipt(tmp_path, attempt_id="old", receipt_id="proof")
    event: dict[str, object] = {"payload": {"rollout_id": "roll", "served_model": "mistral"}}
    _create_telemetry_db(
        tmp_path / "telemetry.sqlite", run_id="run", events=[(1, "metric.sample", event)]
    )
    (trace,), _ = harvest_run(tmp_path, HarvestConfig(min_replicates=1))
    assert "served_model" not in trace.witness_meta and trace.provenance_incomplete is True


@pytest.mark.parametrize("turns", [{}, [None], [{"provider_model": ["qwen"]}]])
def test_evidence_malformed_turns(tmp_path: Path, turns: object) -> None:
    path = _evidence_episode(tmp_path)
    doc = json.loads(path.read_text())
    doc["transcript"]["turn_provenance"] = turns
    _write_json(path, doc)
    (trace,), _ = harvest_run(tmp_path, HarvestConfig(min_replicates=1))
    assert trace.provenance_incomplete is True


@pytest.mark.parametrize(
    "case", ["deleted", "empty", "zero", "truncated", "shape", "timeout", "wrong_owner"]
)
def test_evidence_transcript_without_steps(tmp_path: Path, case: str) -> None:
    transcript = _evidence_episode(tmp_path)
    trajectory = next((tmp_path / "ledger/trajectories").glob("*.jsonl"))
    if case in ("zero", "timeout"):
        _write_json(trajectory, {**json.loads(trajectory.read_text()), "steps": []})
        if case == "timeout":
            transcript.unlink()
    elif case == "empty":
        trajectory.write_text("")
    elif case == "wrong_owner":
        _write_json(trajectory, {**json.loads(trajectory.read_text()), "attempt_id": "other"})
    else:
        trajectory.unlink()
        trajectory.parent.rmdir()
        if case == "truncated":
            transcript.write_text("{")
            with pytest.raises(
                ValueError, match="transcript without trajectory or attempt identity"
            ):
                harvest_run(tmp_path)
            return
        if case == "shape":
            _write_json(transcript, {"attempt_id": "old", "transcript": []})
    (trace,), _ = harvest_run(tmp_path, HarvestConfig(min_replicates=1))
    assert trace.trajectory_steps_dropped is (case != "timeout")
    assert trace.provenance_incomplete is (case == "shape")


@pytest.mark.parametrize("case", ["extra", "identical", "redaction", "limit", "late"])
def test_evidence_duplicate_projection(tmp_path: Path, case: str) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    transcript = _evidence_episode(a)
    _evidence_episode(b)
    cfg = HarvestConfig(min_replicates=1)
    if case == "extra":
        _make_trajectory(
            b,
            trajectory_id="extra",
            attempt_id="old",
            receipt_id="proof",
            steps=[{"tool_name": "llm.turn", "input_summary": "model=claude"}],
        )
    elif case == "late":
        transcript.unlink()
        next((a / "ledger/trajectories").glob("*.jsonl")).unlink()
    (trace,), report = harvest_runs([a, b], cfg)
    assert report.duplicates_skipped == 1
    assert trace.trajectory_steps_dropped is (case in ("extra", "late"))
    out = tmp_path / "output"
    harvest_to_jsonl([a], out, cfg)
    if case == "limit":
        cfg = replace(cfg, max_trace_events=1)
    elif case == "redaction":
        cfg = replace(cfg, extra_secrets=("task",))
    harvest_to_jsonl([b], out, cfg, append_dedup=True)
    assert json.loads(out.read_text())["trajectory_steps_dropped"] is (case != "identical")


@pytest.mark.parametrize("exported", [True, False])
@pytest.mark.parametrize("loss", ["trajectory", "provenance", "none"])
def test_evidence_ancestor_and_legacy_append(tmp_path: Path, exported: bool, loss: str) -> None:
    path = _evidence_episode(tmp_path)
    if not exported:
        _make_receipt(tmp_path, attempt_id="old", receipt_id="proof", verdict="fail")
    _make_attempt(tmp_path, attempt_id="middle", parent_attempt_id="old")
    _make_attempt(tmp_path, attempt_id="child", parent_attempt_id="middle")
    _make_receipt(tmp_path, attempt_id="child", receipt_id="childproof")
    cfg = HarvestConfig(min_replicates=1)
    out = tmp_path / "output"
    harvest_to_jsonl([tmp_path], out, cfg)
    flags = {"trajectory_steps_dropped", "provenance_incomplete", "ancestor_evidence_incomplete"}
    legacy = [
        {k: v for k, v in json.loads(line).items() if k not in flags}
        for line in out.read_text().splitlines()
    ]
    out.write_text("".join(json.dumps(row) + "\n" for row in legacy))
    if loss == "trajectory":
        _write_json(tmp_path / "ledger/trajectories/extra.jsonl", {"attempt_id": "old"})
    elif loss == "provenance":
        doc = json.loads(path.read_text())
        doc["transcript"]["turn_provenance"].append({"provider_model": "mystery"})
        _write_json(path, doc)
    traces, _ = harvest_run(tmp_path, cfg)
    assert len(traces) == 1 + int(exported)
    child = traces[0]
    assert child.attempt_id == "child" and child.lineage_attempt_ids == ("middle", "old")
    assert not child.trajectory_steps_dropped and not child.provenance_incomplete
    assert child.ancestor_evidence_incomplete is (loss != "none")
    if exported:
        assert traces[1].ancestor_evidence_incomplete is False
    harvest_to_jsonl([tmp_path], out, cfg, append_dedup=True)
    for line, trace in zip(out.read_text().splitlines(), traces, strict=True):
        prior = json.loads(line)
        for key in flags:
            if trace.to_dict()[key]:
                assert prior[key] is True
            else:
                assert key not in prior


@pytest.mark.parametrize("case", ["legs", "leg", "event", "payload", "summary"])
def test_evidence_malformed_owner_containers(tmp_path: Path, case: str) -> None:
    _evidence_episode(tmp_path)
    marker = {"attempt_id": "old", "provider_model": "claude"}
    if case in ("legs", "leg", "summary"):
        summary = (
            [marker] if case == "summary" else {"legs": marker if case == "legs" else [[marker]]}
        )
        _write_json(tmp_path / "status.json", {"summary": summary})
        reason = "malformed status.json"
    else:
        event = [marker] if case == "event" else {"payload": [marker]}
        _create_telemetry_db(
            tmp_path / "telemetry.sqlite",
            run_id="run",
            events=[(1, "metric.sample", cast(dict[str, object], event))],
        )
        reason = "malformed telemetry event"
    with pytest.raises(ValueError, match=reason):
        harvest_run(tmp_path, HarvestConfig(min_replicates=1))


@pytest.mark.parametrize(
    "case",
    [
        "escalate",
        "spelling",
        "unknown",
        "denied",
        "wrong_last",
        "closed",
        "nested_only",
        "nested_conflict",
        "nested_match",
        "nested_closed",
        "metadata_list",
        "metadata_number",
    ],
)
def test_evidence_open_escalation(tmp_path: Path, case: str) -> None:
    path = _evidence_episode(tmp_path)
    doc = json.loads(path.read_text())
    first: dict[str, object] = {
        "served_model": "qwen3-coder",
        "provider_model": "qwen/qwen3-coder",
        "rights_class": "open_weight_oss",
    }
    last = {
        "served_model": "qwen3-235b",
        "provider_model": "qwen/qwen3-235b",
        "rights_class": "open_weight_oss",
    }
    if case == "spelling":
        last.update(served_model="qwen3-coder", provider_model="qwen/qwen3-coder:free")
    if case == "unknown":
        first["provider_model"] = "unknown"
    if case == "denied":
        first["provider_model_verified"] = False
    if case == "closed":
        first["provider_model"] = "claude"
    if case == "metadata_list":
        first["metadata"] = ["mystery"]
    if case == "nested_only":
        first = {"metadata": first}
    if case == "nested_match":
        first["metadata"] = dict(first)
    if case in ("nested_conflict", "nested_closed"):
        first = {
            **last,
            "metadata": {"provider_model": "mystery" if case == "nested_conflict" else "claude"},
        }
    if case != "wrong_last":
        _make_attempt(tmp_path, attempt_id="old", metadata=last)
    doc["transcript"]["turn_provenance"] = [first, last]
    if case == "metadata_number":
        doc["transcript"]["turn_provenance"] = [{**last, "metadata": {"provider_model": 7}}]
    _write_json(path, doc)
    traces, report = harvest_run(tmp_path, HarvestConfig(min_replicates=1))
    if case in ("closed", "nested_closed"):
        assert not traces and report.quarantined == 1
    else:
        assert traces[0].provenance_incomplete is (
            case not in ("escalate", "spelling", "nested_match")
        )


def test_evidence_redacted_id_and_prior_flags(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    path = _evidence_episode(a)
    _write_json(a / "ledger/trajectories/extra.jsonl", {"attempt_id": "old"})
    doc = json.loads(path.read_text())
    doc["transcript"]["turn_provenance"].append({"provider_model": "mistral"})
    _write_json(path, doc)
    cfg = HarvestConfig(min_replicates=1)
    (trace,), _ = harvest_run(a, replace(cfg, extra_secrets=("old",)))
    assert (
        trace.attempt_id != "old" and trace.trajectory_steps_dropped and trace.provenance_incomplete
    )
    for key in (
        "trajectory_steps_dropped",
        "provenance_incomplete",
        "ancestor_evidence_incomplete",
    ):
        with pytest.raises(ValueError, match="trace evidence flags"):
            replace(trace, **{key: cast(bool, 1)})
    out = tmp_path / "out"
    harvest_to_jsonl([a], out, cfg)
    _make_problem(b)
    _make_attempt(b, attempt_id="old")
    _make_receipt(b, attempt_id="old", receipt_id="new")
    harvest_to_jsonl([b], out, cfg, append_dedup=True)
    rows = list(map(json.loads, out.read_text().splitlines()))
    assert len(rows) == 2 and rows[1]["receipt_id"] == "new"
    assert rows[1]["trajectory_steps_dropped"] is True and rows[1]["provenance_incomplete"] is True


def test_evidence_prior_witness_and_stringified_metadata(tmp_path: Path) -> None:
    _make_problem(tmp_path)
    _make_attempt(tmp_path, attempt_id="old", metadata={"provider_model": "mistral"})
    _make_receipt(tmp_path, attempt_id="old", receipt_id="proof")
    cfg = HarvestConfig(min_replicates=1)
    out = tmp_path / "out"
    harvest_to_jsonl([tmp_path], out, cfg)
    assert json.loads(out.read_text())["provenance_incomplete"] is False
    _make_attempt(tmp_path, attempt_id="old")
    harvest_to_jsonl([tmp_path], out, cfg, append_dedup=True)
    assert json.loads(out.read_text())["provenance_incomplete"] is True
    path = tmp_path / "ledger/attempts/old.json"
    doc = json.loads(path.read_text())
    doc["metadata"]["provider_model"] = ["mistral"]
    _write_json(path, doc)
    receipt = tmp_path / "ledger/receipts/proof.json"
    _write_json(receipt, {**json.loads(receipt.read_text()), "provider_model": "qwen"})
    (trace,), _ = harvest_run(tmp_path, cfg)
    assert "provider_model" not in trace.witness_meta and trace.provenance_incomplete


def test_evidence_index_cannot_mask_append_divergence(tmp_path: Path) -> None:
    _evidence_episode(tmp_path)
    cfg = HarvestConfig(min_replicates=1)
    index, out = tmp_path / "index", tmp_path / "out"
    harvest_to_jsonl([tmp_path], index, cfg)
    prior = json.loads(index.read_text())
    prior.pop("tool_trace")
    prior.pop("trajectory_steps_dropped")
    _write_json(out, prior)
    harvest_to_jsonl([tmp_path], out, cfg, existing_index=index, append_dedup=True)
    assert json.loads(out.read_text())["trajectory_steps_dropped"] is True


def test_evidence_prior_ancestor_flag_reaches_later_descendant(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    _evidence_episode(a)
    _make_attempt(a, attempt_id="middle", parent_attempt_id="old")
    _make_receipt(a, attempt_id="middle", receipt_id="middleproof")
    _write_json(a / "ledger/trajectories/extra.jsonl", {"attempt_id": "old"})
    cfg = HarvestConfig(min_replicates=1)
    out = tmp_path / "output"
    harvest_to_jsonl([a], out, cfg)
    middle = json.loads(out.read_text().splitlines()[0])
    assert middle["attempt_id"] == "middle" and middle["ancestor_evidence_incomplete"] is True
    _write_json(out, middle)
    _make_problem(b)
    _make_attempt(b, attempt_id="child", parent_attempt_id="middle")
    _make_receipt(b, attempt_id="child", receipt_id="childproof")
    harvest_to_jsonl([b], out, cfg, append_dedup=True)
    child = json.loads(out.read_text().splitlines()[1])
    assert child["ancestor_evidence_incomplete"] is True
    assert child["trajectory_steps_dropped"] is False and child["provenance_incomplete"] is False


def _extra_turn(run: Path) -> None:
    _make_trajectory(
        run,
        trajectory_id="extra",
        attempt_id="old",
        receipt_id="proof",
        steps=[{"tool_name": "llm.turn", "input_summary": "model=claude"}],
    )


def _add_child(run: Path) -> None:
    _make_attempt(run, attempt_id="leaf", parent_attempt_id="old")
    _make_receipt(run, attempt_id="leaf", receipt_id="childproof")


@pytest.mark.parametrize(
    "gate",
    ["fail", "missing", "evidence", "replicates", "infra", "vacuous", "nonimproving", "identical"],
)
@pytest.mark.parametrize("redact", [False, True])
def test_evidence_gate_rejected_copy(tmp_path: Path, gate: str, redact: bool) -> None:
    clean, rejected = tmp_path / "clean", tmp_path / "rejected"
    _evidence_episode(clean)
    _add_child(clean)
    _evidence_episode(rejected)
    cfg = HarvestConfig(min_replicates=1, extra_secrets=("old",) if redact else ())
    if gate != "identical":
        _extra_turn(rejected)
    if gate == "fail":
        _make_receipt(rejected, attempt_id="old", receipt_id="proof", verdict="fail")
    elif gate in ("missing", "identical"):
        (rejected / "ledger/receipts/proof.json").unlink()
    elif gate == "evidence":
        _make_receipt(rejected, attempt_id="old", receipt_id="proof", evidence_level=0)
    elif gate == "replicates":
        cfg = replace(cfg, min_replicates=2)
        for aid in ("old", "leaf"):
            _make_receipt(clean, attempt_id=aid, receipt_id="second" + aid)
    elif gate == "infra":
        _make_attempt(rejected, attempt_id="old", metadata={"run_status": "worker_error"})
    elif gate == "vacuous":
        _make_attempt(rejected, attempt_id="old", patch_diff=" ")
    elif gate == "nonimproving":
        cfg = replace(cfg, include_non_improving=False)
        _make_receipt(rejected, attempt_id="old", receipt_id="proof", metric_value=1.0)
    assert not harvest_run(rejected, cfg)[0]
    for runs in ([clean, rejected], [rejected, clean]):
        (leaf, old), _ = harvest_runs(runs, cfg)
        assert old.trajectory_steps_dropped is (gate != "identical")
        assert leaf.ancestor_evidence_incomplete is (gate != "identical")
        assert not leaf.trajectory_steps_dropped and not old.provenance_incomplete
    out = tmp_path / "out"
    harvest_to_jsonl([clean], out, cfg)
    harvest_to_jsonl([rejected], out, cfg, append_dedup=True)
    assert [json.loads(line) for line in out.read_text().splitlines()] == [
        leaf.to_dict(),
        old.to_dict(),
    ]
    assert "claude" not in out.read_text()


@pytest.mark.parametrize("settings", ["redaction", "size", "transcript"])
def test_evidence_gated_append_settings(tmp_path: Path, settings: str) -> None:
    path = _evidence_episode(tmp_path)
    cfg = HarvestConfig(min_replicates=1)
    out = tmp_path / "out"
    harvest_to_jsonl([tmp_path], out, cfg)
    (tmp_path / "ledger/receipts/proof.json").unlink()
    if settings == "size":
        cfg = replace(cfg, max_trace_events=1)
    elif settings == "redaction":
        cfg = replace(cfg, extra_secrets=("task",))
    else:
        path.unlink()
    harvest_to_jsonl([tmp_path], out, cfg, append_dedup=True)
    # Losing transcript verification metadata alone does not lose a turn.
    assert json.loads(out.read_text())["trajectory_steps_dropped"] is (settings != "transcript")


@pytest.mark.parametrize("case", ["external", "id_only", "append_without_parent", "index_subset"])
def test_evidence_index_parent_trajectory(tmp_path: Path, case: str) -> None:
    run = tmp_path / "run"
    _evidence_episode(run)
    cfg = HarvestConfig(min_replicates=1)
    index, out = tmp_path / "index", tmp_path / "out"
    harvest_to_jsonl([run], index, cfg)
    if case == "id_only":
        row = json.loads(index.read_text())
        row.pop("tool_trace")
        _write_json(index, row)
    else:
        _extra_turn(run)
    if case in ("append_without_parent", "index_subset"):
        harvest_to_jsonl([run], out, cfg)
        if case == "append_without_parent":
            # The extra turn is in the unwritten index, not in the retained row.
            index, out = out, index
        run = tmp_path / "child_only"
        _make_problem(run)
    _add_child(run)
    harvest_to_jsonl([run], out, cfg, existing_index=index, append_dedup=True)
    rows = {row["attempt_id"]: row for row in map(json.loads, out.read_text().splitlines())}
    assert rows["leaf"]["ancestor_evidence_incomplete"] is (
        case in ("external", "append_without_parent")
    )
    if case in ("append_without_parent", "index_subset"):
        assert rows["old"]["trajectory_steps_dropped"] is (case != "index_subset")
    else:
        assert set(rows) == {"leaf"}


def test_evidence_telemetry_noise_and_null_legs(tmp_path: Path) -> None:
    _evidence_episode(tmp_path)
    _make_attempt(tmp_path, attempt_id="old", metadata={"rollout_id": "roll"})
    cfg = HarvestConfig(min_replicates=1)
    out = tmp_path / "out"
    harvest_to_jsonl([tmp_path], out, cfg)
    before = out.read_bytes()
    _write_json(tmp_path / "status.json", {"summary": {"legs": None}})
    _create_telemetry_db(
        tmp_path / "telemetry.sqlite",
        run_id="run",
        events=[
            (
                1,
                "tool.exec",
                {"payload": {"attempt_id": "old", "rollout_id": "roll", "tool": "bash"}},
            )
        ],
    )
    (trace,), _ = harvest_run(tmp_path, cfg)
    assert any(step["source"] == "telemetry" for step in trace.tool_trace)
    harvest_to_jsonl([tmp_path], out, cfg, append_dedup=True)
    assert out.read_bytes() == before


@pytest.mark.parametrize("mode", ["full", "ids", "memory", "both_written"])
def test_evidence_other_receipt_skipped_by_index(tmp_path: Path, mode: str) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    _evidence_episode(a)
    _add_child(a)
    _evidence_episode(b)
    (b / "ledger/receipts/proof.json").unlink()
    _make_receipt(b, attempt_id="old", receipt_id="other")
    _extra_turn(b)
    cfg = HarvestConfig(min_replicates=1)
    index, out = tmp_path / "index", tmp_path / "out"
    rid = compute_record_id("old", "other")
    if mode == "full":
        harvest_to_jsonl([b], index, cfg)
    elif mode == "ids":
        index.write_text(rid + "\n")
        index.chmod(0o644)
    for runs in ([a, b], [b, a]):
        if mode in ("memory", "both_written"):
            traces, _ = harvest_runs(
                runs, cfg, existing_record_ids=[rid] if mode == "memory" else []
            )
            rows = [trace.to_dict() for trace in traces]
        else:
            harvest_to_jsonl(runs, out, cfg, existing_index=index)
            rows = list(map(json.loads, out.read_text().splitlines()))
        assert len(rows) == (3 if mode == "both_written" else 2)
        assert ("model=claude" in json.dumps(rows)) is (mode == "both_written")
        for row in rows:
            assert row["trajectory_steps_dropped"] is (
                row["attempt_id"] == "old" and mode != "both_written"
            )
            assert row["ancestor_evidence_incomplete"] is (
                row["attempt_id"] == "leaf" and mode != "both_written"
            )


@pytest.mark.parametrize("extra", [True, False])
def test_evidence_append_new_id_mask(tmp_path: Path, extra: bool) -> None:
    path = _evidence_episode(tmp_path)
    _add_child(tmp_path)
    # The newly masked owner also occurs inside the action and tool input.
    trajectory = next((tmp_path / "ledger/trajectories").glob("*.jsonl"))
    record = json.loads(trajectory.read_text())
    doc = json.loads(path.read_text())
    action = doc["transcript"]["messages"][2]
    args = json.dumps({"cmd": "echo old"})
    action["tool_calls"][0]["function"]["arguments"] = args
    record["steps"][1]["output_summary"] = json.dumps(action)
    record["steps"][2]["input_summary"] = args
    _write_json(path, doc)
    _write_json(trajectory, record)
    cfg = HarvestConfig(min_replicates=1)
    out = tmp_path / "out"
    harvest_to_jsonl([tmp_path], out, cfg)
    before = out.read_bytes()
    (tmp_path / "ledger/receipts/proof.json").unlink()
    if extra:
        _extra_turn(tmp_path)
    harvest_to_jsonl([tmp_path], out, replace(cfg, extra_secrets=("old",)), append_dedup=True)
    leaf, old = map(json.loads, out.read_text().splitlines())
    assert old["trajectory_steps_dropped"] is extra
    assert leaf["ancestor_evidence_incomplete"] is extra
    if not extra:
        assert out.read_bytes() == before


@pytest.mark.parametrize("extra", [True, False])
def test_evidence_unwritten_parents_and_metadata_alias(tmp_path: Path, extra: bool) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    for run in (a, b):
        _evidence_episode(run)
        (run / "ledger/receipts/proof.json").unlink()
    _add_child(a)
    if extra:
        _extra_turn(b)
    cfg = HarvestConfig(min_replicates=1, extra_secrets=("old",))
    for runs in ([a, b], [b, a]):
        (leaf,), _ = harvest_runs(runs, cfg)
        assert leaf.ancestor_evidence_incomplete is extra
        assert not leaf.trajectory_steps_dropped


@pytest.mark.parametrize("gated", [True, False])
@pytest.mark.parametrize("missing", ["transcript", "records_only", "same_step_twice", "reasoning"])
def test_evidence_omitted_step_coverage(tmp_path: Path, gated: bool, missing: str) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    transcript = _evidence_episode(a)
    doc = json.loads(transcript.read_text())
    doc["transcript"]["messages"][1]["content"] += (
        "\nTurn 1/2.  Tokens used: 1; spent: 2 microdollars; tool output cap per call: 3 bytes."
    )
    _write_json(transcript, doc)
    _add_child(a)
    _evidence_episode(b).unlink()
    if gated:
        (b / "ledger/receipts/proof.json").unlink()
    trajectory = next((b / "ledger/trajectories").glob("*.jsonl"))
    if missing == "records_only":
        trajectory.unlink()
    elif missing in ("same_step_twice", "reasoning"):
        record = json.loads(trajectory.read_text())
        if missing == "same_step_twice":
            record["steps"].append(record["steps"][1])
        else:
            record["steps"][1]["reasoning_content"] = "another turn"
        _write_json(trajectory, record)
    (leaf, old), _ = harvest_runs([a, b], HarvestConfig(min_replicates=1))
    assert old.tool_trace[0]["prompt_complete"] is True
    assert old.trajectory_steps_dropped is (missing in ("same_step_twice", "reasoning"))
    assert leaf.ancestor_evidence_incomplete is old.trajectory_steps_dropped


def test_evidence_written_copies_not_reprocessed_as_rejected(tmp_path: Path) -> None:
    from unittest.mock import patch

    import swarmlab.rlvr.trace_harvester as h

    a, b = tmp_path / "a", tmp_path / "b"
    _evidence_episode(a)
    _make_problem(b)
    _make_attempt(b, attempt_id="old")
    _make_receipt(b, attempt_id="old", receipt_id="other")
    _make_trajectory(
        b,
        trajectory_id="new",
        attempt_id="old",
        receipt_id="other",
        steps=[{"tool_name": "bash", "input_summary": "another action"}],
    )
    with patch.object(h, "_redact_trace_entries", wraps=h._redact_trace_entries) as project:
        traces, _ = harvest_runs([a, b], HarvestConfig(min_replicates=1))
    assert project.call_count == len(traces) == 2
    assert all(not trace.trajectory_steps_dropped for trace in traces)


def _coverage_copy(run: Path, *, receipt: str | None = None, change: str = "") -> Path:
    _evidence_episode(run).unlink()
    (run / "ledger/receipts/proof.json").unlink()
    if receipt is not None:
        _make_receipt(run, attempt_id="old", receipt_id=receipt)
    path = next((run / "ledger/trajectories").glob("*.jsonl"))
    record = json.loads(path.read_text())
    record["receipt_id"] = receipt or "proof"
    steps = cast(list[dict[str, object]], record["steps"])
    if change == "output":
        steps[2]["output_summary"] = "other"
    elif change == "repeat":
        steps.append(steps[2])
    elif change == "short":
        steps.pop()
    elif change == "extra":
        steps.append({"tool_name": "bash", "input_summary": "more"})
    elif change == "empty":
        steps.clear()
    _write_json(path, record)
    return run


@pytest.mark.parametrize(
    ("case", "lost"),
    [("output", True), ("repeat", True), ("extra", True), ("subset", False)],
)
def test_evidence_step_coverage_across_copies(tmp_path: Path, case: str, lost: bool) -> None:
    written = _coverage_copy(tmp_path / "a", receipt="proof")
    _add_child(written)
    runs = [written, _coverage_copy(tmp_path / "b", change=case)]
    if case == "repeat":
        runs.append(_coverage_copy(tmp_path / "c", receipt="other"))
    elif case in ("extra", "subset"):
        runs.append(_coverage_copy(tmp_path / "c", change="short"))
    for order in permutations(runs):
        traces, _ = harvest_runs(order, HarvestConfig(min_replicates=1))
        assert len(traces) == (3 if case == "repeat" else 2)
        for trace in traces:
            assert trace.trajectory_steps_dropped is (lost and trace.attempt_id == "old")
            assert trace.ancestor_evidence_incomplete is (lost and trace.attempt_id == "leaf")


@pytest.mark.parametrize("where", ["append", "index"])
def test_evidence_row_without_attempt_id(tmp_path: Path, where: str) -> None:
    run, prior = tmp_path / "run", tmp_path / "prior"
    _evidence_episode(run)
    cfg = HarvestConfig(min_replicates=1)
    harvest_to_jsonl([run], prior, cfg)
    row = json.loads(prior.read_text())
    row.pop("attempt_id")
    _write_json(prior, row)
    _extra_turn(run)
    _add_child(run)
    out = prior if where == "append" else tmp_path / "out"
    harvest_to_jsonl(
        [run],
        out,
        cfg,
        append_dedup=where == "append",
        existing_index=prior if where == "index" else None,
    )
    rows = list(map(json.loads, out.read_text().splitlines()))
    assert rows[-1]["attempt_id"] == "leaf" and rows[-1]["ancestor_evidence_incomplete"] is True
    if where == "append":
        assert rows[0]["trajectory_steps_dropped"] is True


@pytest.mark.parametrize("ids_only", [False, True])
def test_evidence_indexed_parent_two_receipts(tmp_path: Path, ids_only: bool) -> None:
    a = _coverage_copy(tmp_path / "a", receipt="proof")
    b = _coverage_copy(tmp_path / "b", receipt="other", change="empty")
    cfg = HarvestConfig(min_replicates=1)
    index, out = tmp_path / "index", tmp_path / "out"
    harvest_to_jsonl([a, b], index, cfg)
    if ids_only:
        index.write_text(
            "".join(json.loads(line)["record_id"] + "\n" for line in index.read_text().splitlines())
        )
    index.chmod(0o644)
    child = tmp_path / "child"
    _make_problem(child)
    _add_child(child)
    rejected = _coverage_copy(tmp_path / "rejected", change="empty")
    for runs in ([child], [a, b, child], [a, rejected, child]):
        harvest_to_jsonl(runs, out, cfg, existing_index=index)
        leaf = json.loads(out.read_text())
        assert leaf["attempt_id"] == "leaf" and leaf["ancestor_evidence_incomplete"] is False


@pytest.mark.parametrize("extra", [False, True])
def test_evidence_id_only_index_cannot_attest_closed_turn(tmp_path: Path, extra: bool) -> None:
    run, index, out = tmp_path / "run", tmp_path / "index", tmp_path / "out"
    _evidence_episode(run)
    index.write_text(compute_record_id("old", "proof") + "\n")
    index.chmod(0o644)
    if extra:
        _extra_turn(run)
    _add_child(run)
    harvest_to_jsonl([run], out, HarvestConfig(min_replicates=1), existing_index=index)
    leaf = json.loads(out.read_text())
    assert leaf["attempt_id"] == "leaf" and leaf["ancestor_evidence_incomplete"] is extra


@pytest.mark.parametrize("case", ["unnamed", "unknown", "repeat", "same"])
def test_evidence_full_index_is_the_reference(tmp_path: Path, case: str) -> None:
    index, out = tmp_path / "index", tmp_path / "out"
    a = _coverage_copy(tmp_path / "a", receipt="proof")
    b = _coverage_copy(tmp_path / "b", receipt="other")
    cfg = HarvestConfig(min_replicates=1)
    harvest_to_jsonl([a, b], index, cfg)
    # Neither the skipped copy nor a second indexed row may cover the change.
    run = _coverage_copy(
        tmp_path / "run", receipt="proof", change="repeat" if case == "repeat" else ""
    )
    if case in ("unnamed", "unknown"):
        step: dict[str, object] = {"tool_name": "llm.turn"}
        if case == "unknown":
            step["input_summary"] = "model=mystery finish_reason=stop"
        _make_trajectory(
            run, trajectory_id="extra", attempt_id="old", receipt_id="proof", steps=[step]
        )
    _add_child(run)
    harvest_to_jsonl([run], out, cfg, existing_index=index)
    leaf = json.loads(out.read_text())
    assert leaf["attempt_id"] == "leaf"
    assert leaf["ancestor_evidence_incomplete"] is (case != "same")


def test_evidence_id_only_index_open_turn(tmp_path: Path) -> None:
    run, index, out = tmp_path / "run", tmp_path / "index", tmp_path / "out"
    _evidence_episode(run)
    _make_trajectory(
        run,
        trajectory_id="extra",
        attempt_id="old",
        receipt_id="proof",
        steps=[
            {"tool_name": "llm.turn", "input_summary": "model=qwen3-coder finish_reason=max_tokens"}
        ],
    )
    _add_child(run)
    index.write_text(compute_record_id("old", "proof") + "\n")
    index.chmod(0o644)
    harvest_to_jsonl([run], out, HarvestConfig(min_replicates=1), existing_index=index)
    leaf = json.loads(out.read_text())
    assert leaf["attempt_id"] == "leaf" and leaf["ancestor_evidence_incomplete"] is False


def _long_run(run: Path, count: int, *, last: str = "model=qwen3-coder") -> Path:
    """A parent with ``count`` steps and a child. Only the last step can differ."""
    _make_problem(run)
    _make_attempt(run, attempt_id="old")
    _make_receipt(run, attempt_id="old", receipt_id="proof")
    steps: list[dict[str, object]] = [
        {"tool_name": "bash", "input_summary": f"step {index}"} for index in range(count - 1)
    ]
    steps.append({"tool_name": "llm.turn", "input_summary": last})
    _make_trajectory(run, trajectory_id="long", attempt_id="old", receipt_id="proof", steps=steps)
    _add_child(run)
    return run


@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("count", [256, 257])
def test_evidence_event_cap(tmp_path: Path, gated: bool, count: int) -> None:
    run = _long_run(tmp_path / "run", count)
    if gated:
        (run / "ledger/receipts/proof.json").unlink()
    cfg = HarvestConfig(min_replicates=1)
    assert cfg.max_trace_events == 256
    traces = {trace.attempt_id: trace for trace in harvest_run(run, cfg)[0]}
    clipped = count > 256
    assert set(traces) == ({"leaf"} if gated else {"leaf", "old"})
    assert traces["leaf"].ancestor_evidence_incomplete is clipped
    assert traces["leaf"].trajectory_steps_dropped is False
    if not gated:
        assert traces["old"].trajectory_steps_dropped is clipped
        assert traces["old"].tool_trace[0].get("trajectory_clipped", False) is clipped
        assert len(traces["old"].tool_trace) == 256


@pytest.mark.parametrize("gated", [False, True])
def test_evidence_copies_differ_past_event_cap(tmp_path: Path, gated: bool) -> None:
    # Both projections are the same 256 steps, so comparing them shows nothing.
    a = _long_run(tmp_path / "a", 257)
    b = _long_run(tmp_path / "b", 257, last="model=claude finish_reason=stop")
    if gated:
        (b / "ledger/receipts/proof.json").unlink()
    cfg = HarvestConfig(min_replicates=1)
    for runs in ([a, b], [b, a]):
        (leaf, old), _ = harvest_runs(runs, cfg)
        assert old.trajectory_steps_dropped and leaf.ancestor_evidence_incomplete
    out = tmp_path / "out"
    harvest_to_jsonl([a], out, cfg)
    # Rows written before the flags existed must gain them on append.
    rows = list(map(json.loads, out.read_text().splitlines()))
    for row in rows:
        row.pop("trajectory_steps_dropped")
        row.pop("ancestor_evidence_incomplete")
    out.write_text("".join(json.dumps(row) + "\n" for row in rows))
    harvest_to_jsonl([b], out, cfg, append_dedup=True)
    prior_leaf, prior_old = map(json.loads, out.read_text().splitlines())
    assert prior_old["trajectory_steps_dropped"] is True
    assert prior_leaf["ancestor_evidence_incomplete"] is True
    assert "claude" not in out.read_text()


def test_evidence_clipped_legacy_row_reaches_descendant(tmp_path: Path) -> None:
    # Only the clip marker says that this older parent row lost steps.
    a, child, out = tmp_path / "a", tmp_path / "child", tmp_path / "out"
    cfg = HarvestConfig(min_replicates=1)
    harvest_to_jsonl([_long_run(a, 257)], out, cfg)
    old = json.loads(out.read_text().splitlines()[1])
    old.pop("trajectory_steps_dropped")
    _write_json(out, old)
    _make_problem(child)
    _add_child(child)
    harvest_to_jsonl([child], out, cfg, append_dedup=True)
    old, leaf = map(json.loads, out.read_text().splitlines())
    assert old["trajectory_steps_dropped"] is True
    assert leaf["ancestor_evidence_incomplete"] is True


@pytest.mark.parametrize("masked_first", [False, True])
def test_evidence_ancestor_flag_survives_id_mask_change(tmp_path: Path, masked_first: bool) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    _evidence_episode(a)
    _add_child(a)
    _write_json(a / "ledger/trajectories/extra.jsonl", {"attempt_id": "old"})
    # The retry no longer has the damaged parent ledger.
    _make_problem(b)
    _make_attempt(b, attempt_id="leaf")
    _make_receipt(b, attempt_id="leaf", receipt_id="retry")
    plain = HarvestConfig(min_replicates=1)
    masked = replace(plain, extra_secrets=("leaf",))
    out = tmp_path / "out"
    harvest_to_jsonl([a], out, masked if masked_first else plain)
    (prior,) = [
        row
        for row in map(json.loads, out.read_text().splitlines())
        if row["receipt_id"] == "childproof"
    ]
    assert prior["ancestor_evidence_incomplete"] is True
    _write_json(out, prior)
    # Masked again, or masked for the first time.
    harvest_to_jsonl([b], out, masked, append_dedup=True)
    kept, retry = map(json.loads, out.read_text().splitlines())
    assert retry["receipt_id"] == "retry" and retry["attempt_id"] != "leaf"
    assert kept["ancestor_evidence_incomplete"] is retry["ancestor_evidence_incomplete"] is True


def test_evidence_alias_backfills_preserved_raw_row(tmp_path: Path) -> None:
    run, out = tmp_path / "run", tmp_path / "out"
    _evidence_episode(run)
    _add_child(run)
    cfg = HarvestConfig(min_replicates=1)
    harvest_to_jsonl([run], out, cfg)
    _write_json(run / "ledger/trajectories/extra.jsonl", {"attempt_id": "old"})
    harvest_to_jsonl([run], out, replace(cfg, extra_secrets=("leaf",)), append_dedup=True)
    rows = list(map(json.loads, out.read_text().splitlines()))
    assert rows[0]["attempt_id"] == "leaf"
    assert all(
        row["ancestor_evidence_incomplete"] is (row["receipt_id"] == "childproof") for row in rows
    )


@pytest.mark.parametrize("damaged", ["raw", "safe"])
@pytest.mark.parametrize("field", ["dropped", "incomplete_ancestors"])
def test_evidence_damage_crosses_parent_spelling(damaged: str, field: str) -> None:
    import swarmlab.rlvr.trace_harvester as h

    safe = redact_secrets("old", ("old",))
    spelling = {"raw": "old", "safe": safe}
    quarantine = h._Quarantine()
    # The child names the other spelling of its damaged parent.
    parent = spelling["safe" if damaged == "raw" else "raw"]
    quarantine.lineage.observe({"attempt_id": "leaf", "parent_attempt_id": parent}, source="ledger")
    quarantine.attempts.update(("old", "leaf"))
    getattr(quarantine, field).add(spelling[damaged])
    quarantine.resolve(("old",))
    quarantine.resolve_ancestors([])
    assert "leaf" in quarantine.incomplete_ancestors
    if field == "incomplete_ancestors":
        assert {"old", safe} <= quarantine.incomplete_ancestors
    else:
        assert not {"old", safe} & quarantine.incomplete_ancestors


@pytest.mark.parametrize("where", ["append", "index"])
@pytest.mark.parametrize("loss", ["steps", "ancestor", "witness", "none"])
def test_evidence_ownerless_row_losses_propagate(tmp_path: Path, where: str, loss: str) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    prior = tmp_path / "prior"
    cfg = HarvestConfig(min_replicates=1)
    _evidence_episode(a)
    harvest_to_jsonl([a], prior, cfg)
    row = json.loads(prior.read_text())
    row.pop("attempt_id")
    if loss == "steps":
        row["trajectory_steps_dropped"] = True
    elif loss == "ancestor":
        row["ancestor_evidence_incomplete"] = True
    elif loss == "witness":
        row["witness_meta"].pop("provider_model")
    _write_json(prior, row)
    # Gate-rejected retry: only the receipt links the old row to its attempt.
    _evidence_episode(b)
    _make_receipt(b, attempt_id="old", receipt_id="proof", verdict="fail")
    _add_child(b)
    out = prior if where == "append" else tmp_path / "out"
    harvest_to_jsonl(
        [b],
        out,
        cfg,
        append_dedup=where == "append",
        existing_index=prior if where == "index" else None,
    )
    leaf = json.loads(out.read_text().splitlines()[-1])
    assert leaf["attempt_id"] == "leaf"
    assert leaf["ancestor_evidence_incomplete"] is (loss != "none")
    if loss in ("steps", "ancestor"):
        # A retry of the same attempt under a new receipt keeps the known loss.
        retry = tmp_path / "retry"
        _evidence_episode(retry)
        _make_receipt(retry, attempt_id="old", receipt_id="second")
        (retry / "ledger/receipts/proof.json").unlink()
        final = tmp_path / "final"
        _write_json(final, row)
        harvest_to_jsonl([b, retry], final, cfg, append_dedup=True)
        (new,) = [
            item
            for item in map(json.loads, final.read_text().splitlines())
            if item["receipt_id"] == "second"
        ]
        flag = "trajectory_steps_dropped" if loss == "steps" else "ancestor_evidence_incomplete"
        assert new[flag] is True


@pytest.mark.parametrize("gated", [False, True])
def test_evidence_ownerless_row_ancestor_backfill(tmp_path: Path, gated: bool) -> None:
    run, out = tmp_path / "run", tmp_path / "out"
    _evidence_episode(run)
    _add_child(run)
    cfg = HarvestConfig(min_replicates=1)
    harvest_to_jsonl([run], out, cfg)
    leaf = json.loads(out.read_text().splitlines()[0])
    assert leaf.pop("attempt_id") == "leaf"
    leaf.pop("ancestor_evidence_incomplete")
    _write_json(out, leaf)
    if gated:
        _make_receipt(run, attempt_id="leaf", receipt_id="childproof", verdict="fail")
    before = out.read_text()
    harvest_to_jsonl([run], out, cfg, append_dedup=True)
    assert out.read_text().splitlines()[0] == before.strip()
    _write_json(run / "ledger/trajectories/extra.jsonl", {"attempt_id": "old"})
    harvest_to_jsonl([run], out, cfg, append_dedup=True)
    kept = json.loads(out.read_text().splitlines()[0])
    assert "attempt_id" not in kept and kept["ancestor_evidence_incomplete"] is True


@pytest.mark.parametrize("where", ["append", "index"])
@pytest.mark.parametrize("damaged", [False, True])
@pytest.mark.parametrize(
    "links",
    [
        {"parent_attempt_id": "old"},
        {"root_attempt_id": "old"},
        {"lineage_attempt_ids": ["middle", "old"]},
    ],
)
def test_evidence_ownerless_row_keeps_its_ancestry(
    tmp_path: Path, where: str, damaged: bool, links: dict[str, object]
) -> None:
    run, prior = tmp_path / "run", tmp_path / "prior"
    cfg = HarvestConfig(min_replicates=1)
    _evidence_episode(run)
    _add_child(run)
    harvest_to_jsonl([run], prior, cfg)
    row = json.loads(prior.read_text().splitlines()[0])
    assert row["attempt_id"] == "leaf"
    for key in (
        "attempt_id",
        "parent_attempt_id",
        "root_attempt_id",
        "lineage_attempt_ids",
        "ancestor_evidence_incomplete",
    ):
        row.pop(key)
    _write_json(prior, {**row, **links})
    # The ledger supplies the owner through the receipt, but not its parent.
    _make_attempt(run, attempt_id="leaf")
    _make_attempt(run, attempt_id="grandchild", parent_attempt_id="leaf")
    _make_receipt(run, attempt_id="grandchild", receipt_id="grandproof")
    if damaged:
        _write_json(run / "ledger/trajectories/extra.jsonl", {"attempt_id": "old"})
    out = prior if where == "append" else tmp_path / "out"
    harvest_to_jsonl(
        [run],
        out,
        cfg,
        append_dedup=where == "append",
        existing_index=prior if where == "index" else None,
    )
    rows = {item["receipt_id"]: item for item in map(json.loads, out.read_text().splitlines())}
    assert rows["grandproof"]["ancestor_evidence_incomplete"] is damaged
    if where == "append":
        kept = rows["childproof"]
        assert "attempt_id" not in kept
        # A legacy row never gains a false flag.
        assert kept.get("ancestor_evidence_incomplete") is (True if damaged else None)


@pytest.mark.parametrize("where", ["append", "index"])
@pytest.mark.parametrize(
    ("masked", "parents", "unknown"),
    [
        (False, ["absent_priv"], 1),
        (False, ["old_priv"], 0),
        (True, ["absent_priv"], 1),
        (True, ["old_priv"], 0),
        # The raw and exported spelling name one ancestor.
        (True, ["absent_priv", "absent_[REDACTED]"], 1),
        (True, ["old_priv", "old_[REDACTED]"], 0),
    ],
)
def test_unknown_parents_counts_ancestry_of_ownerless_row(
    tmp_path: Path, where: str, masked: bool, parents: list[str], unknown: int
) -> None:
    run, prior = tmp_path / "run", tmp_path / "prior"
    cfg = HarvestConfig(min_replicates=1, extra_secrets=("priv",) if masked else ())
    _make_problem(run)
    for aid in ("old_priv", "leaf_priv"):
        _make_attempt(run, attempt_id=aid)
        _make_receipt(run, attempt_id=aid, receipt_id=aid[:4] + "proof")
    row = {
        "record_id": compute_record_id("leaf_priv", "leafproof"),
        "receipt_id": "leafproof",
        "lineage_attempt_ids": parents,
    }
    prior.write_text(json.dumps(row) + "\n")
    report = harvest_to_jsonl(
        [run],
        prior if where == "append" else tmp_path / "out",
        cfg,
        append_dedup=where == "append",
        existing_index=prior if where == "index" else None,
    )
    assert report.unknown_parents == unknown
    assert report.quarantined == report.quarantined_descendants == 0


@pytest.mark.parametrize(
    ("masked", "root"), [(False, "leaf_priv"), (True, "leaf_priv"), (True, "leaf_[REDACTED]")]
)
def test_unknown_parents_ignores_ownerless_row_naming_itself(
    tmp_path: Path, masked: bool, root: str
) -> None:
    run, index = tmp_path / "run", tmp_path / "index"
    cfg = HarvestConfig(min_replicates=1, extra_secrets=("priv",) if masked else ())
    _make_problem(run)
    # Only the receipt remains, so the owner is not a known attempt.
    _make_receipt(run, attempt_id="leaf_priv", receipt_id="leafproof")
    row = {
        "record_id": compute_record_id("leaf_priv", "leafproof"),
        "receipt_id": "leafproof",
        "root_attempt_id": root,
    }
    index.write_text(json.dumps(row))
    report = harvest_to_jsonl([run], tmp_path / "out", cfg, existing_index=index)
    assert report.unknown_parents == 0


@pytest.mark.parametrize("where", ["append", "index"])
@pytest.mark.parametrize("field", ["root_attempt_id", "lineage_attempt_ids"])
@pytest.mark.parametrize("hashed", ["leaf_privA", "leaf_[REDACTED]"])
@pytest.mark.parametrize(
    ("parents", "attempts", "unknown"),
    [
        (["leaf_privB"], [], 1),
        ([" leaf_privB "], [], 1),
        (["leaf_privB", "leaf_[REDACTED]"], [], 1),
        # Either spelling of the owner is the owner itself.
        (["leaf_privA"], [], 0),
        (["leaf_[REDACTED]"], [], 0),
        (["leaf_privA", "leaf_[REDACTED]"], [], 0),
        # The ancestor has a ledger row.
        (["leaf_privB"], ["leaf_privB"], 0),
    ],
)
def test_unknown_parents_keeps_ancestor_that_shares_owner_mask(
    tmp_path: Path,
    where: str,
    field: str,
    hashed: str,
    parents: list[str],
    attempts: list[str],
    unknown: int,
) -> None:
    run, prior, out = tmp_path / "run", tmp_path / "prior", tmp_path / "out"
    cfg = HarvestConfig(min_replicates=1, extra_secrets=("privA", "privB"))
    _make_problem(run)
    for aid in attempts:
        _make_attempt(run, attempt_id=aid)
    # Only the receipt remains, so the owner is not a known attempt.
    _make_receipt(run, attempt_id="leaf_privA", receipt_id="leafproof")
    row = {
        "record_id": compute_record_id(hashed, "leafproof"),
        "receipt_id": "leafproof",
        field: parents,
    }
    line = json.dumps(row, sort_keys=True) + "\n"
    prior.write_text(line)
    target, report_path = prior if where == "append" else out, tmp_path / "report"
    report = harvest_to_jsonl(
        [run],
        target,
        cfg,
        append_dedup=where == "append",
        existing_index=prior if where == "index" else None,
        report_json=report_path,
    )
    assert report.unknown_parents == unknown
    assert report.quarantined == report.quarantined_descendants == 0
    assert "priv" not in report_path.read_text()
    # The count changes no row and adds no loss flag.
    assert target.read_text() == (line if where == "append" else "")


def test_evidence_ownerless_row_names_raw_id_of_masked_parent(tmp_path: Path) -> None:
    run, child, out = tmp_path / "run", tmp_path / "child", tmp_path / "out"
    cfg = HarvestConfig(min_replicates=1)
    _evidence_episode(run)
    _add_child(run)
    harvest_to_jsonl([run], out, cfg)
    leaf, old = map(json.loads, out.read_text().splitlines())
    assert leaf.pop("attempt_id") == "leaf" and leaf["parent_attempt_id"] == "old"
    leaf.pop("ancestor_evidence_incomplete")
    # The damaged parent row has the masked ID. Only the older row has the raw one.
    old.pop("root_attempt_id")
    old.update(attempt_id=redact_secrets("old", ("old",)), trajectory_steps_dropped=True)
    out.write_text(json.dumps(leaf) + "\n" + json.dumps(old) + "\n")
    _make_problem(child)
    _make_attempt(child, attempt_id="leaf")
    _make_receipt(child, attempt_id="leaf", receipt_id="childproof")
    _make_attempt(child, attempt_id="grandchild", parent_attempt_id="leaf")
    _make_receipt(child, attempt_id="grandchild", receipt_id="grandproof")
    harvest_to_jsonl([child], out, replace(cfg, extra_secrets=("old",)), append_dedup=True)
    rows = {item["receipt_id"]: item for item in map(json.loads, out.read_text().splitlines())}
    assert rows["childproof"].get("ancestor_evidence_incomplete") is True
    assert rows["grandproof"]["ancestor_evidence_incomplete"] is True


@pytest.mark.parametrize("extra", [False, True])
def test_evidence_ownerless_row_covers_gated_steps(tmp_path: Path, extra: bool) -> None:
    run, out = tmp_path / "run", tmp_path / "out"
    _evidence_episode(run)
    cfg = HarvestConfig(min_replicates=1)
    harvest_to_jsonl([run], out, cfg)
    row = json.loads(out.read_text())
    row.pop("attempt_id")
    _write_json(out, row)
    if extra:
        _extra_turn(run)
    _make_receipt(run, attempt_id="old", receipt_id="proof", verdict="fail")
    _add_child(run)
    harvest_to_jsonl([run], out, cfg, append_dedup=True)
    old, leaf = map(json.loads, out.read_text().splitlines())
    assert old["trajectory_steps_dropped"] is extra
    assert leaf["attempt_id"] == "leaf" and leaf["ancestor_evidence_incomplete"] is extra


def test_evidence_ownerless_row_ignores_foreign_receipt_claim(tmp_path: Path) -> None:
    run, out = tmp_path / "run", tmp_path / "out"
    _evidence_episode(run)
    cfg = HarvestConfig(min_replicates=1)
    harvest_to_jsonl([run], out, cfg)
    row = json.loads(out.read_text())
    row.pop("attempt_id")
    row["trajectory_steps_dropped"] = True
    _write_json(out, row)
    _make_receipt(run, attempt_id="old", receipt_id="proof", verdict="fail")
    _make_attempt(run, attempt_id="other")
    _make_receipt(run, attempt_id="other", receipt_id="second")
    # This trajectory names a receipt of another attempt.
    _make_trajectory(
        run,
        trajectory_id="foreign",
        attempt_id="other",
        receipt_id="proof",
        steps=[{"tool_name": "bash", "input_summary": "own step"}],
    )
    harvest_to_jsonl([run], out, cfg, append_dedup=True)
    _, other = map(json.loads, out.read_text().splitlines())
    assert other["attempt_id"] == "other" and other["trajectory_steps_dropped"] is False


@pytest.mark.parametrize("complete", [False, True])
def test_evidence_raw_projection_kept_under_id_mask(tmp_path: Path, complete: bool) -> None:
    run, out = tmp_path / "run", tmp_path / "out"
    _evidence_episode(run)
    cfg = HarvestConfig(min_replicates=1)
    harvest_to_jsonl([run], out, cfg)
    if not complete:
        # The projection lacks a model name that the ledger metadata has. Keep
        # it at the top level, or the unattested parent would exclude its child.
        row = json.loads(out.read_text())
        row["provider_model"] = row["witness_meta"].pop("provider_model")
        _write_json(out, row)
    _make_receipt(run, attempt_id="old", receipt_id="proof", verdict="fail")
    _add_child(run)
    harvest_to_jsonl([run], out, replace(cfg, extra_secrets=("old",)), append_dedup=True)
    old, leaf = map(json.loads, out.read_text().splitlines())
    assert old["provenance_incomplete"] is (not complete)
    assert leaf["attempt_id"] == "leaf"
    assert leaf["ancestor_evidence_incomplete"] is (not complete)


@pytest.mark.parametrize("redact", [False, True])
def test_evidence_metadata_copies_ignore_run_order(tmp_path: Path, redact: bool) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    for run in (a, b):
        _evidence_episode(run)
        (run / "ledger/receipts/proof.json").unlink()
    _add_child(a)
    # The second copy of the same rejected parent names the same models outside
    # its metadata: no conflict, but nothing in that copy's projection.
    _make_attempt(b, attempt_id="old", model_name="")
    path = b / "ledger/attempts/old.json"
    identity = {
        "served_model": "qwen",
        "provider_model": "qwen",
        "rights_class": "open_weight_oss",
    }
    _write_json(path, {**json.loads(path.read_text()), **identity})
    cfg = HarvestConfig(min_replicates=1, extra_secrets=("old",) if redact else ())
    forward, _ = harvest_runs([a, b], cfg)
    backward, _ = harvest_runs([b, a], cfg)
    assert [trace.to_dict() for trace in forward] == [trace.to_dict() for trace in backward]
    assert [trace.ancestor_evidence_incomplete for trace in forward] == [True]
    (leaf,), _ = harvest_run(a, cfg)
    assert leaf.ancestor_evidence_incomplete is False


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_evidence_prior_update_refuses_non_finite(tmp_path: Path, value: float) -> None:
    run, out = tmp_path / "run", tmp_path / "out"
    _evidence_episode(run)
    cfg = HarvestConfig(min_replicates=1)
    harvest_to_jsonl([run], out, cfg)
    _write_json(out, {**json.loads(out.read_text()), "metric": value})
    before = out.read_bytes()
    _extra_turn(run)
    with pytest.raises(ValueError, match="JSON compliant"):
        harvest_to_jsonl([run], out, cfg, append_dedup=True)
    assert out.read_bytes() == before


# Lost telemetry: a lost event may have named a model that must not be trained on.

LIFE = "run.lifecycle"


def _stream(path: Path, run: str | None, numbers: Sequence[int], *phases: str) -> None:
    """Rows of one run. A phase that is no lifecycle phase is a model turn."""
    with contextlib.closing(sqlite3.connect(path)) as db, db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS events (run_id TEXT, seq INTEGER, kind TEXT, event_json TEXT)"
        )
        for seq, phase in zip(numbers, phases, strict=True):
            life = phase in ("started", "finished", "marked")
            payload: dict[str, object] = {"phase": phase} if life else {}
            if phase == "marked":
                payload = {"phase": "started", "gap_tracking": 1}
            event = {"payload": payload} | ({"run_id": run} if run else {})
            kind = LIFE if life else "llm.turn"
            db.execute("INSERT INTO events VALUES (?,?,?,?)", (run, seq, kind, json.dumps(event)))


@pytest.mark.parametrize(
    ("wanted", "a", "b", "fault"),
    [
        ("a", ([1], "started"), ([1, 2], "started", "finished"), "no finish"),
        ("a", ([1, 2], "started", "finished"), ([1], "started"), ""),
        ("a", ([1, 2], "started", "finished"), ([1, 3], "started", "finished"), ""),
        ("a", ([1, 3], "started", "finished"), ([1, 2], "started", "finished"), "missing"),
        ("a", ([2, 3], "started", "finished"), ([1], "turn"), "missing"),
        ("a", ([1, 2, 3], "started", "started", "finished"), ([1], "turn"), "restarted"),
        ("a", ([1, 2, 3], "started", "finished", "turn"), ([1], "turn"), "no finish"),
        (None, ([1, 2], "started", "finished"), ([1], "started"), "no finish"),
        # Without a start or a finish it claims nothing, but a gap is still a gap.
        ("a", ([1, 2], "turn", "turn"), ([1], "turn"), ""),
        ("a", ([1, 3], "turn", "turn"), ([1], "turn"), "missing"),
    ],
)
def test_each_wanted_run_must_be_whole(
    tmp_path: Path, wanted: str | None, a: Any, b: Any, fault: str
) -> None:
    for run, (numbers, *phases) in (("a", a), ("b", b)):
        _stream(tmp_path / "telemetry.sqlite", run, numbers, *phases)
    if fault:
        with pytest.raises(ValueError, match=f"telemetry_incomplete: .*{fault}"):
            _load_telemetry(tmp_path, _MutableCounters(), expected_run_id=wanted)
    else:
        assert not _load_telemetry(tmp_path, _MutableCounters(), expected_run_id=wanted).tracked


@pytest.mark.parametrize("numbers", [[1, 2], [1, 3]])
def test_rows_without_a_run_id_are_one_stream(tmp_path: Path, numbers: list[int]) -> None:
    _stream(tmp_path / "telemetry.sqlite", "a", [1, 2], "marked", "finished")
    _stream(tmp_path / "telemetry.sqlite", None, numbers, "turn", "turn")
    if numbers == [1, 2]:
        assert not _load_telemetry(tmp_path, _MutableCounters(), expected_run_id="a").tracked
    else:
        with pytest.raises(ValueError, match="events are missing"):
            _load_telemetry(tmp_path, _MutableCounters(), expected_run_id="a")


@pytest.mark.parametrize("lost", [False, True])
def test_a_lost_closed_model_turn_releases_no_training_data(tmp_path: Path, lost: bool) -> None:
    run = tmp_path / "run"
    _quarantine_run(run)
    turn: dict[str, Any] = {"rollout_id": "shared", "provider_model": "claude-3"}
    with TelemetryStore(run / "telemetry.sqlite") as store:
        for seq, (kind, payload) in enumerate(
            [(LIFE, {"phase": "started"}), ("llm.turn", turn), (LIFE, {"phase": "finished"})], 1
        ):
            if not (lost and seq == 2):
                store.append(
                    "run",
                    kind=kind,
                    tick=0,
                    ts_ms=seq,
                    payload=payload,
                    lost=int(lost and seq == 3),
                )
    if lost:
        with pytest.raises(ValueError, match="telemetry_incomplete"):
            harvest_run(run, HarvestConfig(min_replicates=1))
    else:
        traces, report = harvest_run(run, HarvestConfig(min_replicates=1))
        assert not traces and report.quarantined == 1


@pytest.mark.parametrize(("phase", "old"), [("marked", 0), ("started", 1), (None, 1)])
def test_the_report_counts_runs_without_gap_tracking(
    tmp_path: Path, phase: str | None, old: int
) -> None:
    run = tmp_path / "run"
    _quarantine_run(run)
    if phase:
        _stream(run / "telemetry.sqlite", "run", [1, 2], phase, "finished")
    _, report = harvest_run(run, HarvestConfig(min_replicates=1))
    assert report.runs_without_gap_tracking == old
    assert report.to_dict()["runs_without_gap_tracking"] == old
