"""Tests for swarmlab.rlvr.corpus_bridge and swarmlab.rsi.promotion_gate."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import pytest

from swarmlab.contracts import (
    Attempt,
    VerificationReceipt,
    compute_attempt_id,
    compute_receipt_id,
)
from swarmlab.rlvr.corpus_bridge import (
    BRIDGE_SCHEMA_VERSION,
    BridgeConfig,
    assign_dataset_split,
    build_corpus,
)
from swarmlab.rlvr.corpus_bridge import main as corpus_bridge_main
from swarmlab.rlvr.trace_harvester import (
    SCHEMA_VERSION,
    HarvestConfig,
    HarvestedTrace,
    compute_record_id,
    harvest_to_jsonl,
)
from swarmlab.rsi.bakeoff import (
    Job,
    Spec,
    _problem,
    execute,
    plan,
    report,
    write_report,
)
from swarmlab.rsi.promotion_gate import (
    PROMOTION_SCHEMA_VERSION,
    PromotionDecision,
    PromotionPolicy,
    apply_router_promotion,
    evaluate_promotion,
    load_strict_json_file,
)
from swarmlab.rsi.promotion_gate import main as promotion_gate_main
from swarmlab.telemetry import TelemetryStore

# Assemble test credential strings via concatenation so arch_lint hygiene stays clean.
_FAKE_ANTHROPIC_KEY = "sk" + "-ant-testsecretvalue1234567890abcdef"
_FAKE_GH_TOKEN = "gh" + "p_abcdefghijklmnopqrstuvwxyz123456"
_FAKE_CUSTOM_SECRET = "swarmlab-super-secret-canary-99182"


def _make_trace_dict(
    *,
    problem_id: str = "prob_alpha",
    attempt_id: str = "att_001",
    receipt_id: str | None = "rcpt_001",
    run_id: str = "run_001",
    model_id: str | None = "oss:qwen3-coder",
    base_sha: str | None = "a" * 40,
    split: str = "sft_positive",
    verdict: str = "pass",
    evidence_level: int = 2,
    replicates: int = 3,
    promoted: bool = True,
    security_acceptance: bool = True,
    metric: float | None = 85.0,
    baseline_metric: float | None = 100.0,
    delta_pct: float | None = 15.0,
    reward: float = 0.75,
    patch_diff: str = "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-x=1\n+x=2\n",
    tool_trace: list[dict[str, object]] | None = None,
    witness_meta: dict[str, object] | None = None,
    schema_version: int = SCHEMA_VERSION,
) -> dict[str, object]:
    rid = compute_record_id(attempt_id, receipt_id)
    meta: dict[str, object] = (
        dict(witness_meta)
        if witness_meta is not None
        else {
            "witness_node": "node-b",
            "witness_daemon_id": "daemon-b",
            "security_acceptance": security_acceptance,
        }
    )
    steps: list[dict[str, object]] = (
        list(tool_trace)
        if tool_trace is not None
        else [
            {
                "source": "trajectory",
                "kind": "tool_step",
                "step_index": 0,
                "tool": "run_tests",
                "input_summary": "pytest -q",
                "output_summary": "12 passed",
                "exit_code": 0,
                "duration_ms": 120,
            }
        ]
    )
    return {
        "schema_version": schema_version,
        "record_id": rid,
        "run_id": run_id,
        "problem_id": problem_id,
        "attempt_id": attempt_id,
        "receipt_id": receipt_id,
        "model_id": model_id,
        "base_sha": base_sha,
        "split": split,
        "verdict": verdict,
        "evidence_level": evidence_level,
        "replicates": replicates,
        "promoted": promoted,
        "metric": metric,
        "baseline_metric": baseline_metric,
        "delta_pct": delta_pct,
        "reward": reward,
        "patch_diff": patch_diff,
        "tool_trace": steps,
        "witness_meta": meta,
    }


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        return []
    return [cast(dict[str, object], json.loads(line)) for line in text.splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# Part 1: corpus_bridge tests
# ---------------------------------------------------------------------------


def test_corpus_bridge_end_to_end_sft_dpo_rlvr_and_manifest(tmp_path: Path) -> None:
    harvest_path = tmp_path / "harvest.jsonl"
    out_dir = tmp_path / "corpus"

    records = [
        _make_trace_dict(
            problem_id="prob_min",
            attempt_id="att_best",
            receipt_id="rcpt_best",
            split="sft_positive",
            metric=80.0,
            baseline_metric=100.0,
            delta_pct=20.0,
            reward=0.82,
            patch_diff="diff --git a/a.py b/a.py\n+return 80\n",
            model_id="oss:qwen-v1",
        ),
        _make_trace_dict(
            problem_id="prob_min",
            attempt_id="att_rlvr_pos",
            receipt_id="rcpt_rlvr_pos",
            split="rlvr_positive",
            promoted=False,
            metric=99.0,
            baseline_metric=100.0,
            delta_pct=1.0,
            reward=0.14,
            patch_diff="diff --git a/a.py b/a.py\n+return 99\n",
            model_id="oss:qwen-v1",
        ),
        _make_trace_dict(
            problem_id="prob_min",
            attempt_id="att_neg_fail",
            receipt_id="rcpt_neg_fail",
            split="rlvr_negative",
            verdict="fail",
            promoted=False,
            evidence_level=2,
            replicates=1,
            security_acceptance=True,
            metric=None,
            baseline_metric=100.0,
            delta_pct=None,
            reward=-0.5,
            patch_diff="diff --git a/a.py b/a.py\n+raise RuntimeError()\n",
            model_id="oss:qwen-v1",
        ),
        _make_trace_dict(
            problem_id="prob_max",
            attempt_id="att_max_win",
            receipt_id="rcpt_max_win",
            split="sft_positive",
            metric=130.0,
            baseline_metric=100.0,
            delta_pct=30.0,
            reward=0.9,
            patch_diff="diff --git a/b.py b/b.py\n+score = 130\n",
            model_id="oss:llama-v2",
        ),
        _make_trace_dict(
            problem_id="prob_max",
            attempt_id="att_max_neg",
            receipt_id=None,
            split="rlvr_negative",
            verdict="screen_rejected",
            promoted=False,
            evidence_level=0,
            replicates=0,
            security_acceptance=False,
            metric=None,
            baseline_metric=100.0,
            delta_pct=None,
            reward=-0.25,
            patch_diff="diff --git a/b.py b/b.py\n+bad()\n",
            model_id="oss:llama-v2",
        ),
    ]
    harvest_path.write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in records) + "\n",
        encoding="utf-8",
    )

    cfg = BridgeConfig(val_ratio=0.0)
    rep = build_corpus(harvest_path, out_dir, cfg)
    assert rep.schema_version == BRIDGE_SCHEMA_VERSION
    assert rep.records_read == 5
    assert rep.records_valid == 5
    assert rep.skipped_invalid == 0
    assert rep.sft_train_count == 2
    assert rep.sft_val_count == 0
    # prob_min: (att_best vs att_neg_fail) + (att_best vs att_rlvr_pos); prob_max: (att_max_win vs att_max_neg)
    assert rep.dpo_train_count == 3
    assert rep.dpo_val_count == 0
    assert rep.rlvr_tasks_count == 2

    sft_rows = _read_jsonl(out_dir / "sft_train.jsonl")
    assert len(sft_rows) == 2
    for row in sft_rows:
        msgs = cast(list[dict[str, str]], row["messages"])
        assert msgs[0]["role"] == "system"
        assert msgs[1]["role"] == "user"
        assert msgs[-1]["role"] == "assistant"
        assert all(m["role"] in {"system", "user", "assistant", "tool"} for m in msgs)
        meta = cast(dict[str, object], row["metadata"])
        for key in (
            "record_id",
            "problem_id",
            "attempt_id",
            "metric",
            "baseline_metric",
            "improvement_ratio",
            "model_id",
        ):
            assert key in meta

    dpo_rows = _read_jsonl(out_dir / "dpo_train.jsonl")
    assert len(dpo_rows) == 3
    for row in dpo_rows:
        for key in (
            "prompt",
            "chosen",
            "rejected",
            "problem_id",
            "chosen_record_id",
            "rejected_record_id",
            "margin",
        ):
            assert key in row
        assert float(cast(float, row["margin"])) > 0.0
        assert row["chosen"] != row["rejected"]

    tasks = {cast(str, row["problem_id"]): row for row in _read_jsonl(out_dir / "rlvr_tasks.jsonl")}
    assert tasks["prob_min"]["direction"] == "minimize"
    assert tasks["prob_min"]["best_metric"] == 80.0
    assert tasks["prob_max"]["direction"] == "maximize"
    assert tasks["prob_max"]["best_metric"] == 130.0

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == BRIDGE_SCHEMA_VERSION
    assert manifest["inputs"][0]["sha256"] == hashlib.sha256(harvest_path.read_bytes()).hexdigest()
    for fname, info in manifest["outputs"].items():
        actual_sha = hashlib.sha256((out_dir / fname).read_bytes()).hexdigest()
        assert info["sha256"] == actual_sha
    assert manifest["counts"]["by_model"] == {"oss:llama-v2": 1, "oss:qwen-v1": 1}


def test_corpus_bridge_fail_closed_invariants(tmp_path: Path) -> None:
    harvest_path = tmp_path / "mixed.jsonl"
    out_dir = tmp_path / "out"

    bad_records = [
        # 1. Vacuous empty patch_diff
        _make_trace_dict(attempt_id="vacuous", receipt_id="r_vac", patch_diff="   \n\t "),
        # 2. security_acceptance is False
        _make_trace_dict(attempt_id="no_sec", receipt_id="r_sec", security_acceptance=False),
        # 3. replicates < min_replicates (2 < 3)
        _make_trace_dict(attempt_id="low_rep", receipt_id="r_rep", replicates=2),
        # 4. evidence_level < min_evidence_level (1 < 2)
        _make_trace_dict(attempt_id="low_ev", receipt_id="r_ev", evidence_level=1),
        # 5. verdict != "pass"
        _make_trace_dict(attempt_id="not_pass", receipt_id="r_np", verdict="fail"),
        # 6. improvement_ratio below min_improvement_ratio (0.001 < 0.005)
        _make_trace_dict(
            attempt_id="tiny_gain",
            receipt_id="r_tiny",
            metric=99.9,
            baseline_metric=100.0,
            delta_pct=0.1,
        ),
        # 7. Missing receipt_id on positive split
        _make_trace_dict(attempt_id="no_rcpt", receipt_id=None),
        # 8. Valid negative so we verify none of the above enter DPO chosen
        _make_trace_dict(
            attempt_id="neg_1",
            receipt_id="r_neg",
            split="rlvr_negative",
            verdict="fail",
            promoted=False,
            replicates=1,
            metric=None,
            delta_pct=None,
            reward=-0.5,
            patch_diff="diff --git a/x b/x\n+bad\n",
        ),
    ]
    harvest_path.write_text(
        "\n".join(json.dumps(r) for r in bad_records) + "\n",
        encoding="utf-8",
    )

    rep = build_corpus(harvest_path, out_dir, BridgeConfig(val_ratio=0.0))
    assert rep.sft_train_count == 0
    assert rep.sft_val_count == 0
    assert rep.dpo_train_count == 0
    assert rep.dpo_val_count == 0
    assert rep.rlvr_tasks_count == 0
    assert rep.rejected_vacuous == 1
    assert rep.rejected_gate == 6


def test_corpus_bridge_strict_json_and_corrupt_handling(tmp_path: Path) -> None:
    harvest_path = tmp_path / "corrupt.jsonl"
    valid_line = json.dumps(_make_trace_dict(attempt_id="att_good", receipt_id="rcpt_good"))
    dup_key_line = '{"schema_version": 1, "record_id": "a", "record_id": "b"}'
    nan_line = json.dumps(_make_trace_dict(attempt_id="att_nan", receipt_id="rcpt_nan")).replace(
        "85.0", "NaN"
    )
    bad_schema_line = json.dumps(
        _make_trace_dict(attempt_id="att_v2", receipt_id="rcpt_v2", schema_version=99)
    )
    missing_sec_dict = _make_trace_dict(attempt_id="att_nosec", receipt_id="rcpt_nosec")
    cast(dict[str, object], missing_sec_dict["witness_meta"]).pop("security_acceptance")
    missing_sec_line = json.dumps(missing_sec_dict)

    harvest_path.write_text(
        "\n".join(
            [
                valid_line,
                valid_line,  # duplicate record_id
                dup_key_line,
                nan_line,
                bad_schema_line,
                missing_sec_line,
                "{truncated json",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Non-strict mode skips corrupt lines and counts them.
    rep = build_corpus(harvest_path, tmp_path / "out_nonstrict", BridgeConfig(val_ratio=0.0))
    assert rep.records_read == 7
    assert rep.records_valid == 1
    assert rep.duplicates_skipped == 1
    assert rep.skipped_invalid == 5
    assert rep.sft_train_count == 1

    # Strict mode fails closed on first corrupt line.
    with pytest.raises(ValueError, match="duplicate JSON key"):
        build_corpus(
            harvest_path,
            tmp_path / "out_strict",
            BridgeConfig(val_ratio=0.0, strict=True),
        )


def test_corpus_bridge_defensive_redaction_and_symlinks(tmp_path: Path) -> None:
    harvest_path = tmp_path / "leaks.jsonl"
    rec = _make_trace_dict(
        attempt_id="att_secret",
        receipt_id="rcpt_secret",
        patch_diff=(
            f"diff --git a/cfg.py b/cfg.py\n"
            f"+KEY = '{_FAKE_ANTHROPIC_KEY}'\n"
            f"+GH = '{_FAKE_GH_TOKEN}'\n"
            f"+CANARY = '{_FAKE_CUSTOM_SECRET}'\n"
        ),
        tool_trace=[
            {
                "tool": "shell",
                "input_summary": f"echo {_FAKE_CUSTOM_SECRET}",
                "output_summary": f"Authorization: Bearer {_FAKE_GH_TOKEN}",
            }
        ],
    )
    harvest_path.write_text(json.dumps(rec) + "\n", encoding="utf-8")

    out_dir = tmp_path / "redacted_out"
    build_corpus(
        harvest_path,
        out_dir,
        BridgeConfig(val_ratio=0.0, extra_secrets=(_FAKE_CUSTOM_SECRET,)),
    )
    for fname in ("sft_train.jsonl", "rlvr_tasks.jsonl", "manifest.json"):
        blob = (out_dir / fname).read_text(encoding="utf-8")
        assert _FAKE_ANTHROPIC_KEY not in blob
        assert _FAKE_GH_TOKEN not in blob
        assert _FAKE_CUSTOM_SECRET not in blob
    assert "[REDACTED]" in (out_dir / "sft_train.jsonl").read_text(encoding="utf-8")

    # Refuse symlink input file.
    link_in = tmp_path / "link_in.jsonl"
    link_in.symlink_to(harvest_path)
    with pytest.raises(ValueError, match="symlink"):
        build_corpus(link_in, tmp_path / "out2")

    # Refuse symlink output directory.
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    link_dir = tmp_path / "link_dir"
    link_dir.symlink_to(real_dir)
    with pytest.raises(ValueError, match="symlink"):
        build_corpus(harvest_path, link_dir)

    # Refuse symlink output file inside real output directory.
    out_file_link_dir = tmp_path / "out_file_link"
    out_file_link_dir.mkdir()
    outside = tmp_path / "outside.jsonl"
    outside.write_text("do not touch", encoding="utf-8")
    (out_file_link_dir / "sft_train.jsonl").symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        build_corpus(harvest_path, out_file_link_dir)
    assert outside.read_text(encoding="utf-8") == "do not touch"


def test_corpus_bridge_deterministic_split_and_dpo_cap(tmp_path: Path) -> None:
    # Verify exact SHA-256 split determinism across repeated runs and shuffled inputs.
    rows: list[dict[str, object]] = []
    for idx in range(20):
        rows.append(
            _make_trace_dict(
                problem_id="prob_cap",
                attempt_id=f"att_pos_{idx:02d}",
                receipt_id=f"rcpt_pos_{idx:02d}",
                split="sft_positive",
                metric=70.0 + idx * 0.5,
                baseline_metric=100.0,
                delta_pct=30.0 - idx * 0.5,
                reward=0.8,
                patch_diff=f"diff --git a/f.py b/f.py\n+v = {idx}\n",
            )
        )
    for idx in range(10):
        rows.append(
            _make_trace_dict(
                problem_id="prob_cap",
                attempt_id=f"att_neg_{idx:02d}",
                receipt_id=f"rcpt_neg_{idx:02d}",
                split="rlvr_negative",
                verdict="fail",
                promoted=False,
                replicates=1,
                metric=None,
                baseline_metric=100.0,
                delta_pct=None,
                reward=-0.5,
                patch_diff=f"diff --git a/f.py b/f.py\n+bad = {idx}\n",
            )
        )

    in_a = tmp_path / "a.jsonl"
    in_b = tmp_path / "b.jsonl"
    in_a.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    in_b.write_text("\n".join(json.dumps(r) for r in reversed(rows)) + "\n", encoding="utf-8")

    cfg = BridgeConfig(val_ratio=0.25, max_pairs_per_problem=12)
    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"
    rep_a = build_corpus(in_a, out_a, cfg)
    rep_b = build_corpus(in_b, out_b, cfg)

    assert rep_a.dpo_train_count + rep_a.dpo_val_count == 12
    assert rep_b.dpo_train_count == rep_a.dpo_train_count
    assert rep_b.dpo_val_count == rep_a.dpo_val_count
    assert rep_a.sft_train_count + rep_a.sft_val_count == 20
    assert rep_a.sft_val_count > 0 and rep_a.sft_train_count > 0

    for fname in (
        "sft_train.jsonl",
        "sft_val.jsonl",
        "dpo_train.jsonl",
        "dpo_val.jsonl",
        "rlvr_tasks.jsonl",
    ):
        assert (out_a / fname).read_bytes() == (out_b / fname).read_bytes()

    # Check direct split key formula matches sha256(f"{problem_id}\0{attempt_id}").
    sft_val = _read_jsonl(out_a / "sft_val.jsonl")
    for item in sft_val:
        meta = cast(dict[str, object], item["metadata"])
        pid = cast(str, meta["problem_id"])
        aid = cast(str, meta["attempt_id"])
        assert assign_dataset_split(pid, aid, val_ratio=0.25) == "val"


def test_corpus_bridge_integration_with_trace_harvester_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Build a real HarvestedTrace through trace_harvester.HarvestedTrace and run via CLI.
    trace = HarvestedTrace(
        record_id=compute_record_id("att_int_1", "rcpt_int_1"),
        run_id="run_int",
        problem_id="prob_int",
        attempt_id="att_int_1",
        receipt_id="rcpt_int_1",
        model_id="oss:qwen-int",
        base_sha="b" * 40,
        split="sft_positive",
        verdict="pass",
        evidence_level=3,
        replicates=3,
        promoted=True,
        metric=88.0,
        baseline_metric=100.0,
        delta_pct=12.0,
        reward=0.7,
        patch_diff="diff --git a/x.py b/x.py\n+return 88\n",
        tool_trace=({"tool": "pytest", "input_summary": "tests", "output_summary": "ok"},),
        witness_meta={
            "witness_node": "n1",
            "witness_daemon_id": "d1",
            "security_acceptance": True,
        },
    )
    in_path = tmp_path / "harvested.jsonl"
    in_path.write_text(trace.to_json() + "\n", encoding="utf-8")

    # Confirm harvest_to_jsonl imports cleanly alongside corpus_bridge.
    assert callable(harvest_to_jsonl) and HarvestConfig().min_replicates == 3

    out_dir = tmp_path / "cli_out"
    rc = corpus_bridge_main(
        [
            "--in",
            str(in_path),
            "--out-dir",
            str(out_dir),
            "--val-ratio",
            "0.0",
            "--min-replicates",
            "3",
            "--min-evidence-level",
            "2",
            "--min-improvement-ratio",
            "0.005",
            "--max-pairs-per-problem",
            "64",
            "--strict",
        ]
    )
    assert rc == 0
    stdout_obj = json.loads(capsys.readouterr().out)
    assert stdout_obj["sft_train_count"] == 1
    assert stdout_obj["rlvr_tasks_count"] == 1
    assert (out_dir / "manifest.json").is_file()


# ---------------------------------------------------------------------------
# Part 2: promotion_gate tests
# ---------------------------------------------------------------------------


def _synthetic_bakeoff_report(
    *,
    baseline_arm: str = "base",
    candidate_arm: str = "cand",
    pack_scores: dict[str, tuple[list[float], list[float]]],
    failed_cand_indices: set[tuple[str, int]] | None = None,
    candidate_extra_fields: dict[str, object] | None = None,
) -> dict[str, object]:
    """Construct a bakeoff.report()-compatible dictionary for unit tests."""
    failed = failed_cand_indices or set()
    pools: list[dict[str, object]] = []
    base_sum = 0.0
    cand_sum = 0.0
    cand_failed = 0
    for pack, (base_vals, cand_vals) in pack_scores.items():
        assert len(base_vals) == len(cand_vals)
        for seed, (bv, cv) in enumerate(zip(base_vals, cand_vals, strict=True)):
            pools.append(
                {
                    "run_id": f"pool-{baseline_arm}-{pack}-{seed}",
                    "arm": baseline_arm,
                    "pack": pack,
                    "seed": seed,
                    "budget": 2.0,
                    "valid": True,
                    "episodes": 1,
                    "submits": 1,
                    "solves": 1,
                    "verified_gains": 1,
                    "relative_improvement": bv,
                    "equiv_usd": 1.0,
                }
            )
            base_sum += bv
            is_failed = (pack, seed) in failed
            if is_failed:
                cand_failed += 1
                pools.append(
                    {
                        "run_id": f"pool-{candidate_arm}-{pack}-{seed}",
                        "arm": candidate_arm,
                        "pack": pack,
                        "seed": seed,
                        "budget": 2.0,
                        "valid": False,
                        "failure": "execution failed: worker_error",
                    }
                )
            else:
                cand_sum += cv
                pools.append(
                    {
                        "run_id": f"pool-{candidate_arm}-{pack}-{seed}",
                        "arm": candidate_arm,
                        "pack": pack,
                        "seed": seed,
                        "budget": 2.0,
                        "valid": True,
                        "episodes": 1,
                        "submits": 1,
                        "solves": 1,
                        "verified_gains": 1,
                        "relative_improvement": cv,
                        "equiv_usd": 1.0,
                    }
                )

    cand_arm_summary: dict[str, object] = {
        "episodes": len(pools) // 2 - cand_failed,
        "submits": len(pools) // 2 - cand_failed,
        "solves": len(pools) // 2 - cand_failed,
        "verified_gains": len(pools) // 2 - cand_failed,
        "turns": 10,
        "tokens": 1000,
        "vm_seconds": 10.0,
        "equiv_usd": float(max(1, len(pools) // 2 - cand_failed)),
        "cash_usd": 1.0,
        "estimated_charges": 0,
        "relative_improvement": cand_sum,
        "failed_pools": cand_failed,
        "solve_rate": 1.0,
        "submit_rate": 1.0,
        "improvement_per_100": 100.0 * cand_sum,
        "pareto": cand_failed == 0,
    }
    if candidate_extra_fields:
        cand_arm_summary.update(candidate_extra_fields)

    return {
        "control": baseline_arm,
        "alpha": 0.05,
        "min_nonzero_pairs": 5,
        "argv_differences": {},
        "arms": {
            baseline_arm: {
                "episodes": len(pools) // 2,
                "submits": len(pools) // 2,
                "solves": len(pools) // 2,
                "verified_gains": len(pools) // 2,
                "turns": 10,
                "tokens": 1000,
                "vm_seconds": 10.0,
                "equiv_usd": float(max(1, len(pools) // 2)),
                "cash_usd": 1.0,
                "estimated_charges": 0,
                "relative_improvement": base_sum,
                "failed_pools": 0,
                "solve_rate": 1.0,
                "submit_rate": 1.0,
                "improvement_per_100": 100.0 * base_sum,
                "pareto": False,
            },
            candidate_arm: cand_arm_summary,
        },
        "pools": pools,
        "comparisons": {},
        "policies": [],
    }


def test_promotion_gate_promote_and_holdout_checks() -> None:
    primary = _synthetic_bakeoff_report(
        pack_scores={
            "pack_a": ([0.10] * 8, [0.25] * 8),
            "pack_b": ([0.05] * 8, [0.15] * 8),
        }
    )
    holdout_ok = _synthetic_bakeoff_report(pack_scores={"holdout_1": ([0.10] * 6, [0.12] * 6)})
    policy = PromotionPolicy(
        baseline_arm="base",
        candidate_arm="cand",
        alpha=0.05,
        min_nonzero_pairs=5,
        min_relative_gain=0.05,
        max_holdout_regression_ratio=0.0,
        require_holdout=True,
    )
    decision = evaluate_promotion(primary, policy=policy, holdout_reports=(holdout_ok,))
    assert decision.schema_version == PROMOTION_SCHEMA_VERSION
    assert decision.verdict == "PROMOTE"
    assert decision.mean_delta is not None and decision.mean_delta > 0.1
    assert decision.p_value is not None and decision.p_value <= 0.05
    assert decision.nonzero_pairs == 8
    assert len(decision.holdout_report_sha256s) == 1
    assert len(decision.pack_summaries) == 3

    # Missing holdout when require_holdout=True -> REJECT.
    missing_h = evaluate_promotion(primary, policy=policy, holdout_reports=())
    assert missing_h.verdict == "REJECT"
    assert any("require_holdout" in r for r in missing_h.reasons)

    # Holdout regression on ONE pack masked by gain on another pack -> still REJECT!
    holdout_masked_reg = _synthetic_bakeoff_report(
        pack_scores={
            "holdout_win": ([0.10] * 6, [0.50] * 6),
            "holdout_reg": ([0.20] * 6, [0.18] * 6),
        }
    )
    reg_decision = evaluate_promotion(primary, policy=policy, holdout_reports=(holdout_masked_reg,))
    assert reg_decision.verdict == "REJECT"
    assert any("holdout_reg" in r and "regressed" in r for r in reg_decision.reasons)

    # Relaxing max_holdout_regression_ratio to 0.03 allows -0.02 regression.
    relaxed = PromotionPolicy(
        baseline_arm="base",
        candidate_arm="cand",
        max_holdout_regression_ratio=0.03,
        require_holdout=True,
    )
    assert (
        evaluate_promotion(primary, policy=relaxed, holdout_reports=(holdout_masked_reg,)).verdict
        == "PROMOTE"
    )


def test_promotion_gate_fail_closed_edge_cases() -> None:
    policy = PromotionPolicy(baseline_arm="base", candidate_arm="cand")

    # 1. Missing candidate arm -> REJECT.
    missing_arm = _synthetic_bakeoff_report(pack_scores={"p1": ([0.1] * 8, [0.2] * 8)})
    cast(dict[str, object], missing_arm["arms"]).pop("cand")
    assert evaluate_promotion(missing_arm, policy=policy).verdict == "REJECT"

    # 2. Non-finite metric -> REJECT.
    nan_report = _synthetic_bakeoff_report(
        pack_scores={"p1": ([0.1] * 8, [float("nan")] + [0.2] * 7)}
    )
    nan_decision = evaluate_promotion(nan_report, policy=policy)
    assert nan_decision.verdict == "REJECT"
    assert any("non-finite" in r for r in nan_decision.reasons)

    # 3. Insufficient nonzero pairs (4 < 5) -> INSUFFICIENT_DATA.
    too_few = _synthetic_bakeoff_report(pack_scores={"p1": ([0.1] * 4, [0.3] * 4)})
    insuff = evaluate_promotion(too_few, policy=policy)
    assert insuff.verdict == "INSUFFICIENT_DATA"

    # 4. High p-value (noisy mixed signs) -> REJECT.
    noisy = _synthetic_bakeoff_report(
        pack_scores={
            "p1": (
                [0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2],
                [0.25, 0.15, 0.24, 0.16, 0.23, 0.17, 0.22, 0.18],
            )
        }
    )
    noisy_decision = evaluate_promotion(noisy, policy=policy)
    assert noisy_decision.verdict == "REJECT"
    assert any("p_value" in r for r in noisy_decision.reasons)

    # 5. Significant win but below min_relative_gain -> REJECT.
    small_win = _synthetic_bakeoff_report(pack_scores={"p1": ([0.10] * 8, [0.12] * 8)})
    strict_gain = PromotionPolicy(baseline_arm="base", candidate_arm="cand", min_relative_gain=0.05)
    small_decision = evaluate_promotion(small_win, policy=strict_gain)
    assert small_decision.verdict == "REJECT"
    assert any("min_relative_gain" in r for r in small_decision.reasons)

    # 6. Candidate error rate > max_candidate_error_rate -> REJECT.
    errored = _synthetic_bakeoff_report(
        pack_scores={"p1": ([0.10] * 8, [0.30] * 8)},
        failed_cand_indices={("p1", 7)},  # 1/8 = 12.5% > 5%
    )
    err_decision = evaluate_promotion(errored, policy=policy)
    assert err_decision.verdict == "REJECT"
    assert any("error rate" in r for r in err_decision.reasons)

    # 7. Explicit error_rate field on candidate arm summary -> REJECT.
    explicit_err = _synthetic_bakeoff_report(
        pack_scores={"p1": ([0.10] * 8, [0.30] * 8)},
        candidate_extra_fields={"error_rate": 0.12},
    )
    assert evaluate_promotion(explicit_err, policy=policy).verdict == "REJECT"


def test_promotion_gate_native_bakeoff_integration(tmp_path: Path) -> None:
    """Exercise promotion_gate directly on a real report emitted by swarmlab.rsi.bakeoff.report()."""
    spec = Spec.model_validate(
        {
            "arms": [
                {"name": "base", "model": "oss:base"},
                {"name": "cand", "model": "oss:cand"},
            ],
            "packs": [
                {
                    "name": "pack1",
                    "problem": str(tmp_path / "pack1.json"),
                    "baseline": 100.0,
                    "direction": "minimize",
                    "evidence_floor": "limited",
                }
            ],
            "pools_per_arm": 8,
            "budget_per_arm_equiv_usd": 32.0,
        }
    )
    p = spec.packs[0]
    prob_doc: dict[str, Any] = {
        "problem_id": p.name,
        "title": "pack1",
        "description": "benchmark",
        "repo_url": "test",
        "base_sha": "a" * 40,
        "baseline_metric": p.baseline,
        "verifier": {"direction": p.direction, "command": ["check"], "metric_key": "x"},
    }
    Path(p.problem).write_text(json.dumps(prob_doc), encoding="utf-8")
    prob_digest = _problem(prob_doc, p)

    def _run_fake_pool(job: Job, metric: float) -> None:
        d = job.directory

        def fake_fleet(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
            for sub in ("attempts", "receipts", "problems", "transcripts", "relay"):
                (d / "ledger" / sub).mkdir(parents=True, exist_ok=True)
            (d / "router").mkdir(exist_ok=True)
            (d / "ledger/problems" / f"{job.pack}.json").write_text(json.dumps(prob_doc))
            ts = "2026-01-01T00:00:00Z"
            blank = "0" * 64
            attempt = Attempt.model_validate(
                {
                    "attempt_id": blank,
                    "problem_id": job.pack,
                    "base_sha": "a" * 40,
                    "contributor_id": "test",
                    "model": {"family": "test", "model_name": job.models[0]},
                    "hypothesis": job.run_id,
                    "patch_diff": f"diff --git a/x b/x\n+{job.run_id}\n",
                    "created_at": ts,
                }
            )
            aid = compute_attempt_id(attempt)
            (d / f"ledger/attempts/{aid}.json").write_text(
                attempt.model_copy(update={"attempt_id": aid}).model_dump_json()
            )
            receipt = VerificationReceipt.model_validate(
                {
                    "receipt_id": blank,
                    "attempt_id": aid,
                    "problem_id": job.pack,
                    "verdict": "pass",
                    "metric_value": metric,
                    "evidence_level": 2,
                    "sandbox_kind": "openswarm_firecracker",
                    "security_acceptance": True,
                    "stdout_sha256": blank,
                    "stderr_sha256": blank,
                    "duration_seconds": 1.0,
                    "environment_digest": blank,
                    "replayed_from_base_sha": attempt.base_sha,
                    "verified_at": ts,
                }
            )
            rid = compute_receipt_id(receipt)
            (d / f"ledger/receipts/{rid}.json").write_text(
                receipt.model_copy(update={"receipt_id": rid}).model_dump_json()
            )
            (d / f"ledger/relay/{job.pack}.json").write_text(json.dumps([[rid]]))
            (d / f"ledger/transcripts/{aid}.json").write_text(
                json.dumps(
                    {
                        "schema": "swarmlab.live-transcript.v2",
                        "trajectory_id": aid,
                        "attempt_id": aid,
                        "receipt_id": rid,
                        "problem_id": job.pack,
                        "replicates": 1,
                        "transcript": {
                            "witness_runs": [
                                {"run_id": f"w-{job.run_id}", "receipt_id": rid, "metric": metric}
                            ]
                        },
                    }
                )
            )
            (d / "status.json").write_text(
                json.dumps(
                    {
                        "run_id": job.run_id,
                        "episodes_target": 1,
                        "started_at": ts,
                        "updated_at": ts,
                        "summary": {
                            "episodes_finished": 1,
                            "submitted": 1,
                            "legs": [{"attempt_id": aid}],
                        },
                    }
                )
            )
            rollout = f"{job.run_id}-abcde012-000000"
            events: list[tuple[str, dict[str, Any]]] = [
                ("vm.lifecycle", {"phase": "started"}),
                ("llm.turn", {}),
                (
                    "oracle.verdict",
                    {
                        "attempt_id": aid,
                        "receipt_id": rid,
                        "verdict": "pass",
                        "metric_value": metric,
                        "security_acceptance": True,
                        "evidence_level": 2,
                        "replicates": 1,
                    },
                ),
                ("vm.lifecycle", {"phase": "deleted"}),
            ]
            with TelemetryStore(d / "telemetry.sqlite") as store:
                for idx, (kind, payload_data) in enumerate(events):
                    store.append(
                        job.run_id,
                        kind=kind,
                        tick=idx,
                        ts_ms=idx * 1000,
                        model_id=job.models[0],
                        vm_id=f"{rollout}-vm",
                        payload={"rollout_id": rollout, "problem_id": job.pack, **payload_data},
                    )
            (d / "router/events.jsonl").write_text(
                json.dumps(
                    {
                        "run_id": job.run_id,
                        "http": 200,
                        "prompt_tokens": 100,
                        "completion_tokens": 50,
                        "equiv_cost_usd": 0.5,
                        "paid_nusd": 500_000_000,
                    }
                )
                + "\n"
            )
            return subprocess.CompletedProcess(job.argv, 0)

        with patch("swarmlab.rsi.bakeoff.subprocess.run", side_effect=fake_fleet):
            assert execute(job, p, prob_digest)

    study_root = tmp_path / "study"
    for job in plan(spec, study_root):
        _run_fake_pool(job, metric=92.0 if job.arm == "base" else 75.0)

    bakeoff_result = report(spec, study_root)
    write_report(bakeoff_result, study_root)

    loaded, sha, _ = load_strict_json_file(study_root / "report.json")
    policy = PromotionPolicy(baseline_arm="base", candidate_arm="cand", min_relative_gain=0.10)
    decision = evaluate_promotion(loaded, policy=policy, primary_digest=sha)
    assert decision.verdict == "PROMOTE"
    assert decision.primary_report_sha256 == sha
    assert decision.nonzero_pairs == 8
    assert decision.p_value is not None and decision.p_value <= 0.05


def test_apply_router_promotion_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    router_cfg_path = tmp_path / "oss_backends.json"
    original_cfg = {
        "backends": {
            "qwen-base": {"url": "http://127.0.0.1:8001"},
            "qwen-ft-v2": {"url": "http://127.0.0.1:8002"},
            "oss:direct-id": {"url": "http://127.0.0.1:8003"},
        },
        "tiers": {
            "tier:oss-fast": ["oss:qwen-base", "oss:direct-id", "oss:qwen-base"],
        },
    }
    router_cfg_path.write_text(json.dumps(original_cfg, indent=2) + "\n", encoding="utf-8")

    primary = _synthetic_bakeoff_report(pack_scores={"p1": ([0.10] * 8, [0.30] * 8)})
    policy = PromotionPolicy(baseline_arm="base", candidate_arm="cand")
    promote_decision = evaluate_promotion(primary, policy=policy)
    assert promote_decision.verdict == "PROMOTE"

    # Refuse to mutate on REJECT or INSUFFICIENT_DATA.
    reject_decision = PromotionDecision(
        verdict="REJECT",
        baseline_arm="base",
        candidate_arm="cand",
        mean_delta=-0.1,
        p_value=1.0,
        nonzero_pairs=8,
        total_pairs=8,
        candidate_error_rate=0.0,
        reasons=("rejected",),
        pack_summaries=(),
        primary_report_sha256="0" * 64,
        holdout_report_sha256s=(),
        policy=policy.to_dict(),
    )
    with pytest.raises(ValueError, match="PROMOTE"):
        apply_router_promotion(
            router_cfg_path,
            tier_name="tier:oss-fast",
            candidate_backend_id="oss:qwen-ft-v2",
            decision=reject_decision,
        )

    # Refuse unknown backend.
    with pytest.raises(ValueError, match="not found in router config"):
        apply_router_promotion(
            router_cfg_path,
            tier_name="tier:oss-fast",
            candidate_backend_id="oss:nonexistent",
            decision=promote_decision,
        )

    # Refuse symlink router config.
    sym_cfg = tmp_path / "sym_router.json"
    sym_cfg.symlink_to(router_cfg_path)
    with pytest.raises(ValueError, match="symlink"):
        apply_router_promotion(
            sym_cfg,
            tier_name="tier:oss-fast",
            candidate_backend_id="oss:qwen-ft-v2",
            decision=promote_decision,
        )

    # Refuse duplicate keys in router config.
    dup_cfg = tmp_path / "dup_router.json"
    dup_cfg.write_text('{"backends": {}, "backends": {}, "tiers": {}}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        apply_router_promotion(
            dup_cfg,
            tier_name="tier:oss-fast",
            candidate_backend_id="oss:qwen-ft-v2",
            decision=promote_decision,
        )

    # Apply promotion via CLI with --apply-on-promote and verify backup + deduplicated tier order.
    report_path = tmp_path / "bakeoff.json"
    report_path.write_text(json.dumps(primary), encoding="utf-8")
    decision_out = tmp_path / "decision.json"
    backup_dir = tmp_path / "backups"

    rc = promotion_gate_main(
        [
            "--report",
            str(report_path),
            "--baseline-arm",
            "base",
            "--candidate-arm",
            "cand",
            "--out",
            str(decision_out),
            "--router-config",
            str(router_cfg_path),
            "--tier",
            "tier:oss-fast",
            "--candidate-backend",
            "oss:qwen-ft-v2",
            "--backup-dir",
            str(backup_dir),
            "--apply-on-promote",
        ]
    )
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["verdict"] == "PROMOTE"
    assert cli_out["router_promotion"]["updated_tier"] == [
        "oss:qwen-ft-v2",
        "oss:qwen-base",
        "oss:direct-id",
    ]
    backup_file = Path(cli_out["router_promotion"]["backup_path"])
    assert backup_file.is_file()
    assert json.loads(backup_file.read_text(encoding="utf-8")) == original_cfg

    updated_cfg = json.loads(router_cfg_path.read_text(encoding="utf-8"))
    assert updated_cfg["tiers"]["tier:oss-fast"] == [
        "oss:qwen-ft-v2",
        "oss:qwen-base",
        "oss:direct-id",
    ]
    assert json.loads(decision_out.read_text(encoding="utf-8"))["verdict"] == "PROMOTE"

    # CLI with REJECT verdict must NOT mutate router_config even when --apply-on-promote is passed.
    reg_report = _synthetic_bakeoff_report(pack_scores={"p1": ([0.30] * 8, [0.10] * 8)})
    reg_path = tmp_path / "reg.json"
    reg_path.write_text(json.dumps(reg_report), encoding="utf-8")
    before_bytes = router_cfg_path.read_bytes()
    rc_rej = promotion_gate_main(
        [
            "--report",
            str(reg_path),
            "--baseline-arm",
            "base",
            "--candidate-arm",
            "cand",
            "--router-config",
            str(router_cfg_path),
            "--tier",
            "tier:oss-fast",
            "--candidate-backend",
            "oss:direct-id",
            "--apply-on-promote",
        ]
    )
    assert rc_rej == 1
    assert router_cfg_path.read_bytes() == before_bytes


def test_corpus_bridge_size_bounds_and_cross_problem_isolation(tmp_path: Path) -> None:
    # Line size bound: skipped in non-strict, raises in strict.
    big_patch = "diff --git a/a.py b/a.py\n+" + ("x" * 2048) + "\n"
    rec_big = _make_trace_dict(attempt_id="att_big", receipt_id="rcpt_big", patch_diff=big_patch)
    rec_ok = _make_trace_dict(
        problem_id="prob_one",
        attempt_id="att_ok",
        receipt_id="rcpt_ok",
        metric=80.0,
        baseline_metric=100.0,
        delta_pct=20.0,
    )
    # Negative on a DIFFERENT problem must NEVER pair with prob_one.
    rec_other_neg = _make_trace_dict(
        problem_id="prob_two",
        attempt_id="att_other_neg",
        receipt_id="rcpt_other_neg",
        split="rlvr_negative",
        verdict="fail",
        promoted=False,
        replicates=1,
        metric=None,
        delta_pct=None,
        reward=-0.5,
        patch_diff="diff --git a/b.py b/b.py\n+bad\n",
    )
    # rlvr_positive that is BETTER than sft_positive must NEVER be DPO rejected.
    rec_better_rlvr = _make_trace_dict(
        problem_id="prob_one",
        attempt_id="att_better_rlvr",
        receipt_id="rcpt_better_rlvr",
        split="rlvr_positive",
        promoted=False,
        metric=70.0,
        baseline_metric=100.0,
        delta_pct=30.0,
        reward=0.85,
        patch_diff="diff --git a/a.py b/a.py\n+return 70\n",
    )
    in_path = tmp_path / "bounds.jsonl"
    in_path.write_text(
        "\n".join(json.dumps(r) for r in (rec_big, rec_ok, rec_other_neg, rec_better_rlvr)) + "\n",
        encoding="utf-8",
    )

    cfg = BridgeConfig(val_ratio=0.0, max_file_bytes=65_536, max_line_bytes=1024)
    rep = build_corpus(in_path, tmp_path / "out_bounds", cfg)
    assert rep.skipped_invalid == 1
    assert rep.sft_train_count == 1
    assert rep.dpo_train_count == 0

    with pytest.raises(ValueError, match="max_line_bytes"):
        build_corpus(
            in_path,
            tmp_path / "out_bounds_strict",
            BridgeConfig(val_ratio=0.0, max_file_bytes=65_536, max_line_bytes=1024, strict=True),
        )

    # File size bound fails closed immediately.
    with pytest.raises(ValueError, match="maximum size"):
        build_corpus(
            in_path,
            tmp_path / "out_file_limit",
            BridgeConfig(val_ratio=0.0, max_file_bytes=1024, max_line_bytes=512),
        )


def test_promotion_gate_policy_validation_and_comparison_fallback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(ValueError):
        PromotionPolicy(baseline_arm="a", candidate_arm="a")
    with pytest.raises(ValueError):
        PromotionPolicy(baseline_arm="a", candidate_arm="b", alpha=1.0)
    with pytest.raises(ValueError):
        PromotionPolicy(baseline_arm="a", candidate_arm="b", min_nonzero_pairs=0)
    with pytest.raises(ValueError):
        PromotionPolicy(baseline_arm="a", candidate_arm="b", max_candidate_error_rate=1.5)

    # Summarized report with comparisons only (no pools).
    summary_report: dict[str, object] = {
        "control": "base",
        "arms": {
            "base": {"relative_improvement": 0.8, "failed_pools": 0},
            "cand": {"relative_improvement": 2.0, "failed_pools": 0},
        },
        "pools": [],
        "comparisons": {
            "cand": {
                "mean_delta": 0.15,
                "nonzero": 8,
                "p_value": 0.00390625,
                "significant": True,
                "pairs": [
                    {"pack": "p1", "seed": i, "delta": 0.15, "outcome": "win"} for i in range(8)
                ],
                "failed_pairs": [],
                "pack_deltas": {"p1": [0.15] * 8},
            }
        },
    }
    policy = PromotionPolicy(baseline_arm="base", candidate_arm="cand", min_relative_gain=0.10)
    dec = evaluate_promotion(summary_report, policy=policy)
    assert dec.verdict == "PROMOTE"
    assert dec.nonzero_pairs == 8

    # CLI exit code 3 on INSUFFICIENT_DATA.
    insuff_report = _synthetic_bakeoff_report(pack_scores={"p1": ([0.1] * 3, [0.3] * 3)})
    insuff_path = tmp_path / "insuff.json"
    insuff_path.write_text(json.dumps(insuff_report), encoding="utf-8")
    rc = promotion_gate_main(
        [
            "--report",
            str(insuff_path),
            "--baseline-arm",
            "base",
            "--candidate-arm",
            "cand",
            "--min-nonzero-pairs",
            "5",
        ]
    )
    assert rc == 3
    payload = json.loads(capsys.readouterr().out)
    assert payload["verdict"] == "INSUFFICIENT_DATA"
